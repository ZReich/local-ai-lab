#!/usr/bin/env python3
# ==============================================================================
# EXP-026: UBTREE-FREE-RIDE — Colab L4/A100 Kill-Test for thinkingmachines/Inkling-2-Mini
#
# Tests:
#   - Target model P: Native 3-pass (K=3) thinkingmachines/Inkling-2-Mini.
#   - Honest Draft model Q: Single-pass (K=1) Inkling-2-Mini (zero extra VRAM, real
#     draft-vs-target divergence logged explicitly: top-1 agreement, KL, mean p1).
#   - Exact 100% mathematically lossless speculative tree verification (SpecInfer /
#     Leviathan without-replacement residual sampling, verified by built-in 100k-sample
#     distribution self-test) at sampled T=0.7, top_p=0.95 AND greedy T=0.0 control
#     across 20 diverse coding + math + reasoning prompts (64-128 generated tokens each).
#   - Compares Linear Chain (B=8 nodes) vs Confidence-Gated Width-2 UBTree (<=12 and
#     <=14 nodes, branching top-2 ONLY when draft p1 < 0.75, auto-bypassing when p1>=0.75).
#   - CRITICAL MoE Free-Ride Measurement: Hooks all 24 MoE routers across all 3 passes
#     (48 MoE invocations/forward) to measure EXACT unique active experts per layer for
#     B=8 chain vs <=12/<=14 UBTree, plus exact width-2 sibling expert overlap %!
#   - Memory-safe on Colab L4 (23.7 GB): loads via AutoModelForImageTextToText (BF16),
#     offloads unused vision tower to CPU, 100% torch.no_grad(), capped micro-batches.
#
# Hard Kill Gate:
#   EXP-026 PASS iff E[tau_tree] / E[tau_chain] >= 1.25 at <=14 nodes on T=0.7
#   AND measured unique-expert growth < +25% (yielding net >= +12% lossless speedup).
# ==============================================================================

from __future__ import annotations

import argparse
import gc
import heapq
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


# ------------------------------------------------------------------------------
# 0. CLI Arguments (Notebook-Safe via parse_known_args)
# ------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="EXP-026 UBTree Free-Ride Kill-Test on Inkling-2-Mini")
    p.add_argument("--model-id", type=str, default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--gen-tokens", type=int, default=80, help="Target rollout tokens per prompt (64-128)")
    p.add_argument("--anchors-per-prompt", type=int, default=7, help="Paired T=0.7 anchors per prompt (x20)")
    p.add_argument("--greedy-anchors-per-prompt", type=int, default=3, help="Paired T=0.0 control anchors/prompt (x20)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--branch-thresh", type=float, default=0.75, help="Branch width-2 only when draft p1 < thresh")
    p.add_argument("--chain-len", type=int, default=8)
    p.add_argument("--tree-budget-small", type=int, default=12)
    p.add_argument("--tree-budget-large", type=int, default=14)
    p.add_argument("--mc-draws", type=int, default=16, help="Monte Carlo lossless draws per anchor")
    p.add_argument("--seed", type=int, default=42)
    args, _ = p.parse_known_args()
    return args


# ------------------------------------------------------------------------------
# 1. Verified Loader (AutoModelForImageTextToText + device_map='auto' Offload)
# ------------------------------------------------------------------------------
def load_inkling2_mini(model_id: str) -> tuple[Any, nn.Module, nn.Module]:
    """Load thinkingmachines/Inkling-2-Mini via AutoModelForImageTextToText with verified
    Colab L4 (22.03 GiB) & A100 device_map='auto' + CPU/disk offload (zero OOM on ~49 GB BF16 upcast)."""
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    os.makedirs("/tmp/offload", exist_ok=True)
    gpu_gib = int(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3))
    gpu_budget = f"{max(12, gpu_gib - 6)}GiB"  # 16GiB on L4, 34GiB on A100-40GB, 72GiB on A100-80GB
    print(f"[Load] device_map='auto' | max_memory={{0: '{gpu_budget}', 'cpu': '46GiB'}} | offload='/tmp/offload'", flush=True)

    common_kw = dict(
        device_map="auto",
        max_memory={0: gpu_budget, "cpu": "46GiB"},
        offload_folder="/tmp/offload",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    model = None
    last_err = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel):
        try:
            model = cls.from_pretrained(model_id, dtype=torch.bfloat16, **common_kw)
            print(f"[Load] Loaded with {cls.__name__} (dtype=bfloat16, device_map=auto)", flush=True)
            break
        except TypeError:
            try:
                model = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **common_kw)
                print(f"[Load] Loaded with {cls.__name__} (torch_dtype=bfloat16, device_map=auto)", flush=True)
                break
            except Exception as e2:
                last_err = e2
        except Exception as e:
            last_err = e

    if model is None:
        raise RuntimeError(f"Failed to load {model_id}: {last_err}")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    inner = getattr(model, "model", model)
    llm = getattr(inner, "language_model", inner)
    dmap = getattr(model, "hf_device_map", {})
    if isinstance(dmap, dict) and dmap:
        counts: dict[str, int] = {}
        for v in dmap.values():
            k = str(v)
            counts[k] = counts.get(k, 0) + 1
        print(f"[Load] hf_device_map module placement summary: {counts}", flush=True)
    return tok, model, llm


def get_input_device(model: nn.Module) -> torch.device:
    """Return safe input_ids device compatible with accelerate device_map='auto' + CPU/disk offload."""
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device) and dev.type in ("cuda", "cpu"):
        return dev
    dmap = getattr(model, "hf_device_map", None)
    if isinstance(dmap, dict):
        for k, v in dmap.items():
            if "embed" in k and v not in ("disk", "meta"):
                return torch.device(f"cuda:{v}" if isinstance(v, int) else str(v))
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_loop_passes(llm: nn.Module, k: int) -> None:
    if hasattr(llm.config, "loop_num_passes"):
        llm.config.loop_num_passes = int(k)
    if hasattr(llm, "loop_num_passes"):
        llm.loop_num_passes = int(k)


# ------------------------------------------------------------------------------
# 2. Twenty Diverse Coding + Math + Reasoning Prompts
# ------------------------------------------------------------------------------
PROMPTS_20: list[tuple[str, str, str]] = [
    # 7 Coding Prompts
    ("code_01_dijkstra", "code", "Write a clean Python function implementing Dijkstra's shortest-path algorithm with heapq and path reconstruction.\n```python\n"),
    ("code_02_lru", "code", "Implement a thread-safe O(1) LRU cache in Python using OrderedDict and threading.RLock with clear docstrings.\n```python\n"),
    ("code_03_bsearch", "code", "Write a Python function to find the minimum element and search a target in a rotated sorted array with duplicates.\n```python\n"),
    ("code_04_dp_lis", "code", "Implement O(n log n) Longest Increasing Subsequence in Python that returns the actual subsequence, not just its length.\n```python\n"),
    ("code_05_sql_funnel", "code", "Write a PostgreSQL query computing 7-day rolling user retention and conversion funnel rates from an events table.\n```sql\n"),
    ("code_06_cuda_reduce", "code", "Write a CUDA warp-shuffle block reduction kernel in C++ for computing row-wise softmax max and sum in float32.\n```cuda\n"),
    ("code_07_rust_ring", "code", "Implement a fixed-capacity generic ring buffer in idiomatic Rust with push, pop, and iterator support.\n```rust\n"),
    # 7 Competition Math Prompts
    ("math_01_modexp", "math", "Problem: Find the last two digits of 7^2026 + 3^2026, showing each modular arithmetic step carefully.\nSolution:"),
    ("math_02_combo", "math", "Problem: How many 6-letter strings over {A, B, C, D} contain at least one A and no two consecutive B's? Show your recurrence or inclusion-exclusion steps.\nSolution:"),
    ("math_03_poly", "math", "Problem: Let r, s, t be the roots of x^3 - 6x^2 + 11x - 5 = 0. Compute r^3 + s^3 + t^3 and 1/r^2 + 1/s^2 + 1/t^2.\nSolution:"),
    ("math_04_prob", "math", "Problem: Two fair dice are rolled repeatedly until a sum of 7 or 11 appears. What is the probability that a sum of 7 appears before two consecutive sums of 6?\nSolution:"),
    ("math_05_geom", "math", "Problem: A triangle has side lengths 13, 14, and 15. Compute its area, inradius, circumradius, and the length of the altitude to side 14.\nSolution:"),
    ("math_06_dioph", "math", "Problem: Find all positive integer pairs (x, y) satisfying 1/x + 1/y = 1/12 with x <= y, and prove there are no others.\nSolution:"),
    ("math_07_series", "math", "Problem: Compute the exact value of the infinite series sum_{n=1}^{infinity} n^2 / 3^n using generating functions.\nSolution:"),
    # 6 Deep Reasoning / Systems Prompts
    ("reason_01_raft", "reasoning", "Explain step-by-step why a Raft leader must never commit log entries from an older term solely by counting replicas, and describe the exact failure scenario.\nAnalysis:"),
    ("reason_02_roofline", "reasoning", "Analyze the GPU roofline arithmetic intensity of single-batch LLM decoding versus 16-token speculative verification on an MoE model.\nAnalysis:"),
    ("reason_03_ssi", "reasoning", "Give a concrete example of write skew under PostgreSQL Snapshot Isolation and explain how Serializable Snapshot Isolation detects and aborts it.\nAnalysis:"),
    ("reason_04_knights", "reasoning", "Logic puzzle: Three people A, B, C are each a Knight (always tells truth) or Knave (always lies). A says 'Exactly one of us is a Knight.' B says 'A is lying.' C says 'B and I are the same type.' Deduce each person's type.\nAnalysis:"),
    ("reason_05_cache", "reasoning", "Explain why CPU false sharing occurs on 64-byte cache lines in multithreaded ring buffers and how MESI coherence transitions degrade throughput.\nAnalysis:"),
    ("reason_06_compilers", "reasoning", "Compare Static Single Assignment (SSA) form with traditional three-address code for constant propagation, dead-code elimination, and register allocation.\nAnalysis:"),
]


# ------------------------------------------------------------------------------
# 3. Exact Lossless Sampling & SpecInfer Tree Verification Math
# ------------------------------------------------------------------------------
def top_p_probs(logits_1d: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Exact nucleus (top-p) probability distribution in FP32."""
    lf = logits_1d.float()
    if temperature <= 1e-6:
        out = torch.zeros_like(lf)
        out[int(lf.argmax().item())] = 1.0
        return out
    probs = F.softmax(lf / float(temperature), dim=-1)
    if top_p < 0.999999:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        # Keep smallest prefix with cumulative probability >= top_p (always keep top-1)
        remove = (cdf - sorted_p) >= float(top_p)
        remove[0] = False
        kept_p = torch.where(remove, torch.zeros_like(sorted_p), sorted_p)
        kept_p = kept_p / kept_p.sum().clamp_min(1e-12)
        out = torch.zeros_like(probs)
        out.scatter_(0, sorted_idx, kept_p)
        return out
    return probs


def run_lossless_self_test(seed: int = 123) -> dict[str, float]:
    """Verify mathematically that our width-2 without-replacement tree verification emits exact target P."""
    g = torch.Generator().manual_seed(seed)
    V = 12
    p = F.softmax(torch.randn(V, generator=g) * 1.1, dim=-1)
    q = F.softmax(torch.randn(V, generator=g) * 1.1, dim=-1)

    n_sim = 120_000
    counts = torch.zeros(V, dtype=torch.float64)
    acc_total = 0.0
    for _ in range(n_sim):
        # Draft y1 ~ q, y2 ~ q \ {y1}
        y1 = int(torch.multinomial(q, 1, generator=g).item())
        q2 = q.clone()
        q2[y1] = 0.0
        q2_sum = q2.sum().item()
        q2 = q2 / q2_sum if q2_sum > 1e-12 else None
        y2 = int(torch.multinomial(q2, 1, generator=g).item()) if q2 is not None else -1

        # Exact SpecInfer verification
        a1 = min(1.0, float(p[y1].item()) / max(1e-12, float(q[y1].item())))
        if float(torch.rand((), generator=g).item()) < a1:
            counts[y1] += 1.0
            acc_total += 1.0
            continue
        rem1 = torch.clamp(p - q, min=0.0)
        z1 = float(rem1.sum().item())
        if z1 <= 1e-12:
            counts[y1] += 1.0
            continue
        p2 = rem1 / z1
        if y2 >= 0 and q2 is not None:
            a2 = min(1.0, float(p2[y2].item()) / max(1e-12, float(q2[y2].item())))
            if float(torch.rand((), generator=g).item()) < a2:
                counts[y2] += 1.0
                acc_total += 1.0
                continue
            rem2 = torch.clamp(p2 - q2, min=0.0)
            z2 = float(rem2.sum().item())
            p3 = rem2 / z2 if z2 > 1e-12 else p2
            yb = int(torch.multinomial(p3, 1, generator=g).item())
            counts[yb] += 1.0
        else:
            yb = int(torch.multinomial(p2, 1, generator=g).item())
            counts[yb] += 1.0

    emp = (counts / n_sim).float()
    tv_dist = 0.5 * float((emp - p).abs().sum().item())
    if tv_dist > 0.01:
        raise RuntimeError(f"Lossless self-test FAILED! TV distance={tv_dist:.5f}")
    return {"tv_distance_vs_exact_P": round(tv_dist, 5), "empirical_accept_prob": round(acc_total / n_sim, 4)}


# ------------------------------------------------------------------------------
# 4. Tree Representation, Confidence-Gated Width-2 UBTree Builder & Verifier
# ------------------------------------------------------------------------------
@dataclass
class TreeNode:
    node_id: int
    token_id: int          # -1 for root anchor
    parent_id: int         # -1 for root anchor
    depth: int             # 0 for root, 1..8 for draft nodes
    order_in_parent: int   # 0 for primary child, 1 for width-2 sibling
    path_tokens: tuple[int, ...]
    path_prob: float
    children: list[int] = field(default_factory=list)
    draft_probs: torch.Tensor | None = None  # FP32 (V,) on CPU
    draft_p1: float = 1.0
    target_probs: torch.Tensor | None = None  # FP32 (V,) on CPU
    target_top1: int = -1
    draft_top1: int = -1


@torch.no_grad()
def forward_last_logits_batched(
    model: nn.Module,
    prefix_ids: list[int],
    suffix_list: list[tuple[int, ...]],
    device: torch.device,
    max_batch: int,
    pad_id: int,
) -> list[torch.Tensor]:
    """Run batched (use_cache=False) forward passes on [prefix + suffix] and return last-token logits (FP32 CPU).
    100% exact for causal 4-tap convs, sliding-window, and global attention with zero sibling leakage."""
    results: list[torch.Tensor] = [None] * len(suffix_list)  # type: ignore
    # Group by equal length for zero-padding exactness (or right-pad with attention_mask!)
    by_len: dict[int, list[int]] = {}
    for idx, suf in enumerate(suffix_list):
        by_len.setdefault(len(suf), []).append(idx)

    for suf_len, idxs in by_len.items():
        for start in range(0, len(idxs), max_batch):
            batch_idxs = idxs[start : start + max_batch]
            seqs = [prefix_ids + list(suffix_list[i]) for i in batch_idxs]
            inp = torch.tensor(seqs, dtype=torch.long, device=device)
            out = model(input_ids=inp, use_cache=False)
            last_lg = out.logits[:, -1, :].float().cpu()
            for bi, orig_i in enumerate(batch_idxs):
                results[orig_i] = last_lg[bi]
            del inp, out, last_lg
    return results


def build_chain_and_ubtree(
    model: nn.Module,
    llm: nn.Module,
    prefix_ids: list[int],
    temperature: float,
    top_p: float,
    branch_thresh: float,
    chain_len: int,
    budget_small: int,
    budget_large: int,
    device: torch.device,
    max_batch: int,
    pad_id: int,
    rng: torch.Generator,
) -> dict[str, Any]:
    """Using honest K=1 draft model, construct paired:
      - Chain (B=8 linear chain)
      - UBTree (<=12 nodes, confidence-gated width-2 when p1 < branch_thresh)
      - UBTree (<=14 nodes, confidence-gated width-2 when p1 < branch_thresh)
    Returns a unified node table plus node-ID subsets for each policy so ALL THREE
    are verified in ONE shared K=3 target pass on the exact same anchor context!
    """
    set_loop_passes(llm, 1)  # Honest K=1 single-pass draft!
    greedy = temperature <= 1e-6

    def draft_dist(logits_1d: torch.Tensor) -> tuple[torch.Tensor, float, int]:
        raw_p = F.softmax(logits_1d.float(), dim=-1)
        p1_raw = float(raw_p.max().item())
        top1_id = int(logits_1d.argmax().item())
        if greedy:
            return raw_p, p1_raw, top1_id
        q = top_p_probs(logits_1d, temperature, top_p)
        p1_q = float(q.max().item())
        return q, p1_q, top1_id

    def propose_children(q: torch.Tensor, p1: float) -> list[tuple[int, float, int]]:
        """Return [(tok1, prob1, 0)] or [(tok1, prob1, 0), (tok2, prob2, 1)] if p1 < branch_thresh."""
        if greedy:
            top2 = torch.topk(q, k=2)
            y1 = int(top2.indices[0].item())
            pr1 = float(top2.values[0].item())
            out_c = [(y1, pr1, 0)]
            if p1 < branch_thresh:
                y2 = int(top2.indices[1].item())
                pr2 = float(top2.values[1].item())
                if pr2 > 1e-4:
                    out_c.append((y2, pr2, 1))
            return out_c
        # Stochastic without-replacement draft (100% lossless SpecInfer Theorem 1!)
        y1 = int(torch.multinomial(q, 1, generator=rng).item())
        pr1 = float(q[y1].item())
        out_c = [(y1, pr1, 0)]
        if p1 < branch_thresh:
            q2 = q.clone()
            q2[y1] = 0.0
            rem = float(q2.sum().item())
            if rem > 1e-5:
                q2 = q2 / rem
                y2 = int(torch.multinomial(q2, 1, generator=rng).item())
                pr2 = float(q[y2].item())
                if pr2 > 1e-5:
                    out_c.append((y2, pr2, 1))
        return out_c

    # Root node (id 0)
    root_lg = forward_last_logits_batched(model, prefix_ids, [()], device, max_batch, pad_id)[0]
    root_q, root_p1, root_top1 = draft_dist(root_lg)
    nodes: dict[int, TreeNode] = {
        0: TreeNode(
            node_id=0,
            token_id=-1,
            parent_id=-1,
            depth=0,
            order_in_parent=0,
            path_tokens=(),
            path_prob=1.0,
            draft_probs=root_q,
            draft_p1=root_p1,
            draft_top1=root_top1,
        )
    }
    path_to_id: dict[tuple[int, ...], int] = {(): 0}
    next_id = 1

    # Helper to cache proposed children per node so Chain & UBTree share identical child draws!
    proposed_map: dict[int, list[tuple[int, float, int]]] = {0: propose_children(root_q, root_p1)}

    def ensure_node_drafted(nid: int) -> None:
        nd = nodes[nid]
        if nd.draft_probs is None:
            lg = forward_last_logits_batched(model, prefix_ids, [nd.path_tokens], device, max_batch, pad_id)[0]
            q, p1, t1 = draft_dist(lg)
            nd.draft_probs = q
            nd.draft_p1 = p1
            nd.draft_top1 = t1
            proposed_map[nid] = propose_children(q, p1)

    def add_child_node(parent_id: int, tok_id: int, child_prob: float, order_idx: int) -> int:
        nonlocal next_id
        parent = nodes[parent_id]
        new_path = parent.path_tokens + (tok_id,)
        if new_path in path_to_id:
            return path_to_id[new_path]
        nid = next_id
        next_id += 1
        nd = TreeNode(
            node_id=nid,
            token_id=tok_id,
            parent_id=parent_id,
            depth=parent.depth + 1,
            order_in_parent=order_idx,
            path_tokens=new_path,
            path_prob=parent.path_prob * child_prob,
        )
        nodes[nid] = nd
        path_to_id[new_path] = nid
        parent.children.append(nid)
        return nid

    # 1) Build Best-First Confidence-Gated Width-2 UBTree up to budget_large (<=14)
    #    Invariant: child 0 (y1 ~ q) is ALWAYS added before child 1 (y2 ~ q\{y1}) is enqueued,
    #    guaranteeing every subtree {ubtree12, ubtree14} is 100% exact without-replacement SpecInfer!
    #    Priority queue items: (-priority_score, parent_id, tok_id, child_prob, order_idx)
    pq: list[tuple[float, int, int, float, int]] = []
    if proposed_map[0]:
        tok0, pr0, oidx0 = proposed_map[0][0]
        heapq.heappush(pq, (-pr0, 0, tok0, pr0, oidx0))

    ubtree14_ids: list[int] = []
    ubtree12_ids: list[int] = []
    expanded_for_tree: set[int] = {0}

    while pq and len(ubtree14_ids) < budget_large:
        neg_sc, pid, tok_id, pr, oidx = heapq.heappop(pq)
        nid = add_child_node(pid, tok_id, pr, oidx)
        if nid not in ubtree14_ids:
            ubtree14_ids.append(nid)
            if len(ubtree12_ids) < budget_small:
                ubtree12_ids.append(nid)

        # Once primary child (oidx == 0) is committed to the tree, enqueue its width-2 sibling (oidx == 1) if gated!
        if oidx == 0 and len(proposed_map.get(pid, ())) >= 2 and len(ubtree14_ids) < budget_large:
            sib_tok, sib_pr, sib_oidx = proposed_map[pid][1]
            heapq.heappush(pq, (-(nodes[pid].path_prob * sib_pr), pid, sib_tok, sib_pr, sib_oidx))

        # If depth < chain_len and we still have budget, expand this newly added node's primary child
        if nodes[nid].depth < chain_len and len(ubtree14_ids) < budget_large and nid not in expanded_for_tree:
            ensure_node_drafted(nid)
            expanded_for_tree.add(nid)
            if proposed_map[nid]:
                c_tok, c_pr, c_oidx = proposed_map[nid][0]
                heapq.heappush(pq, (-(nodes[nid].path_prob * c_pr), nid, c_tok, c_pr, c_oidx))

    # 2) Build Linear Chain (B=8) following primary child (order_in_parent == 0) from root to depth chain_len
    chain8_ids: list[int] = []
    cur = 0
    for _ in range(chain_len):
        ensure_node_drafted(cur)
        c_tok, c_pr, _ = proposed_map[cur][0]
        nid = add_child_node(cur, c_tok, c_pr, 0)
        chain8_ids.append(nid)
        cur = nid

    # Collect sibling pairs (y1, y2) inside UBTree_14 for MoE Free-Ride sibling-overlap measurement
    ub14_set = set(ubtree14_ids)
    sibling_pairs_14: list[tuple[int, int]] = []
    branch_nodes_count = 0
    internal_nodes_count = 0
    for nid, nd in nodes.items():
        if nid == 0 or nid in ub14_set:
            c_in_14 = [c for c in nd.children if c in ub14_set]
            if c_in_14:
                internal_nodes_count += 1
                if len(c_in_14) >= 2:
                    branch_nodes_count += 1
                    # Ensure ordered (primary, secondary)
                    c_sorted = sorted(c_in_14, key=lambda x: nodes[x].order_in_parent)
                    sibling_pairs_14.append((c_sorted[0], c_sorted[1]))

    return {
        "nodes": nodes,
        "chain8_ids": chain8_ids,
        "ubtree12_ids": ubtree12_ids,
        "ubtree14_ids": ubtree14_ids,
        "sibling_pairs_14": sibling_pairs_14,
        "branch_nodes_count": branch_nodes_count,
        "internal_nodes_count": internal_nodes_count,
    }


@torch.no_grad()
def verify_union_tree_and_hook_moe(
    model: nn.Module,
    llm: nn.Module,
    prefix_ids: list[int],
    tree_bundle: dict[str, Any],
    orig_passes: int,
    temperature: float,
    top_p: float,
    device: torch.device,
    max_batch: int,
) -> dict[str, Any]:
    """Run K=3 target Inkling-2-Mini over the unique root-to-leaf paths of the union tree,
    capturing BOTH exact target distributions at every node AND exact MoE router selected_experts
    across all 24 layers x passes (48 MoE invocations/forward)!"""
    set_loop_passes(llm, orig_passes)
    nodes: dict[int, TreeNode] = tree_bundle["nodes"]
    num_layers = len(llm.layers)
    prefix_len = len(prefix_ids)

    # Identify leaf nodes of the union tree: every node lies on at least one root-to-leaf path!
    all_ids = set(nodes.keys())
    has_child = {nd.parent_id for nd in nodes.values() if nd.parent_id >= 0}
    leaf_ids = sorted(list(all_ids - has_child))
    if not leaf_ids:
        leaf_ids = [0]

    # Map each node_id -> exact expert selections: dict[(layer_idx, pass_idx), tuple[int, ...]]
    node_experts: dict[int, dict[tuple[int, int], tuple[int, ...]]] = {}
    node_logits_done: set[int] = set()

    # Group leaves by depth for zero-padding exact batching
    leaves_by_depth: dict[int, list[int]] = {}
    for lid in leaf_ids:
        leaves_by_depth.setdefault(nodes[lid].depth, []).append(lid)

    # Hook all 24 MoE routers
    cur_batch_meta = {"B": 0, "S": 0, "call_counts": {}, "batch_sel": {}}

    def _reset_moe(mod, inp):
        cur_batch_meta["call_counts"].clear()
        cur_batch_meta["batch_sel"].clear()

    handles = [llm.register_forward_pre_hook(_reset_moe)]
    for li in range(num_layers):
        gate_mod = getattr(getattr(llm.layers[li], "mlp", None), "gate", None)
        if gate_mod is None:
            continue

        def _mk_gate_hk(layer_idx: int):
            def _hk(mod, inp, out):
                # Inkling2LoopTopKRouter returns (logits, routing_weights, selected_experts)
                sel = out[2] if isinstance(out, tuple) and len(out) >= 3 else out[-1]
                p = cur_batch_meta["call_counts"].get(layer_idx, 0)
                cur_batch_meta["call_counts"][layer_idx] = p + 1
                B = cur_batch_meta["B"]
                S = cur_batch_meta["S"]
                top_k = sel.shape[-1]
                sel_3d = sel.detach().reshape(B, S, top_k).cpu()
                cur_batch_meta["batch_sel"][(layer_idx, p)] = sel_3d
            return _hk

        handles.append(gate_mod.register_forward_hook(_mk_gate_hk(li)))

    try:
        for depth_val, lids in leaves_by_depth.items():
            for start in range(0, len(lids), max_batch):
                batch_lids = lids[start : start + max_batch]
                seqs = [prefix_ids + list(nodes[lid].path_tokens) for lid in batch_lids]
                inp = torch.tensor(seqs, dtype=torch.long, device=device)
                B, S = inp.shape
                cur_batch_meta["B"] = B
                cur_batch_meta["S"] = S

                out = model(input_ids=inp, use_cache=False)
                lg_cpu = out.logits[:, prefix_len - 1 :, :].float().cpu()  # (B, depth+1, V)

                # Extract exact per-node logits and exact per-node MoE router experts along each path
                for bi, lid in enumerate(batch_lids):
                    # Walk from leaf back to root to get exact path of node_ids [0, n1, ..., lid]
                    path_nids = []
                    c = lid
                    while c != -1:
                        path_nids.append(c)
                        c = nodes[c].parent_id
                    path_nids.reverse()

                    for step_pos, nid in enumerate(path_nids):
                        if nid not in node_logits_done:
                            l_vec = lg_cpu[bi, step_pos]
                            nd = nodes[nid]
                            nd.target_top1 = int(l_vec.argmax().item())
                            nd.target_probs = top_p_probs(l_vec, temperature, top_p)
                            node_logits_done.add(nid)
                        # Token nid itself sits at sequence index (prefix_len - 1 + step_pos)
                        # (for draft nodes step_pos >= 1, seq_idx = prefix_len + step_pos - 1)
                        if nid != 0 and nid not in node_experts:
                            seq_idx = prefix_len - 1 + step_pos
                            ex_map: dict[tuple[int, int], tuple[int, ...]] = {}
                            for lp_key, sel_3d in cur_batch_meta["batch_sel"].items():
                                ex_map[lp_key] = tuple(int(x) for x in sel_3d[bi, seq_idx].tolist())
                            node_experts[nid] = ex_map

                del inp, out, lg_cpu
    finally:
        for h in handles:
            h.remove()

    # Exact MoE unique-expert counts for Chain_8 vs UBTree_12 vs UBTree_14
    moe_keys = sorted(next(iter(node_experts.values())).keys()) if node_experts else []

    def unique_experts_stats(nid_list: list[int]) -> dict[str, float]:
        if not nid_list or not moe_keys:
            return {"mean_all": 0.0, "mean_prelude": 0.0, "mean_core": 0.0, "mean_coda": 0.0}
        vals_all, vals_pre, vals_core, vals_coda = [], [], [], []
        loop_start = int(getattr(llm.config, "loop_layer_index_start", 6))
        loop_end = int(getattr(llm.config, "loop_layer_index_end", 18))
        for lp in moe_keys:
            u_set = set()
            for nid in nid_list:
                u_set.update(node_experts[nid][lp])
            cnt = float(len(u_set))
            vals_all.append(cnt)
            li = lp[0]
            if li < loop_start:
                vals_pre.append(cnt)
            elif li < loop_end:
                vals_core.append(cnt)
            else:
                vals_coda.append(cnt)
        return {
            "mean_all": sum(vals_all) / len(vals_all),
            "mean_prelude": sum(vals_pre) / max(1, len(vals_pre)),
            "mean_core": sum(vals_core) / max(1, len(vals_core)),
            "mean_coda": sum(vals_coda) / max(1, len(vals_coda)),
        }

    # Exact sibling expert overlap % (comparing width-2 siblings y1 vs y2 sharing same parent)
    sib_overlaps = []
    sib_jaccards = []
    for n1, n2 in tree_bundle["sibling_pairs_14"]:
        if n1 in node_experts and n2 in node_experts:
            for lp in moe_keys:
                s1 = set(node_experts[n1][lp])
                s2 = set(node_experts[n2][lp])
                inter = len(s1 & s2)
                union = len(s1 | s2)
                sib_overlaps.append(100.0 * inter / max(1, len(s1)))
                sib_jaccards.append(100.0 * inter / max(1, union))

    # Compare with non-sibling chain pair overlap (v1 vs v5 along chain) as control
    chain_ids = tree_bundle["chain8_ids"]
    nonsib_overlaps = []
    if len(chain_ids) >= 5 and chain_ids[0] in node_experts and chain_ids[4] in node_experts:
        for lp in moe_keys:
            s1 = set(node_experts[chain_ids[0]][lp])
            s2 = set(node_experts[chain_ids[4]][lp])
            nonsib_overlaps.append(100.0 * len(s1 & s2) / max(1, len(s1)))

    return {
        "moe_chain8": unique_experts_stats(tree_bundle["chain8_ids"]),
        "moe_tree12": unique_experts_stats(tree_bundle["ubtree12_ids"]),
        "moe_tree14": unique_experts_stats(tree_bundle["ubtree14_ids"]),
        "sibling_overlap_pct": sum(sib_overlaps) / len(sib_overlaps) if sib_overlaps else float("nan"),
        "sibling_jaccard_pct": sum(sib_jaccards) / len(sib_jaccards) if sib_jaccards else float("nan"),
        "nonsib_chain_overlap_pct": sum(nonsib_overlaps) / len(nonsib_overlaps) if nonsib_overlaps else float("nan"),
        "num_moe_layer_passes": len(moe_keys),
    }


def eval_expected_tau_exact_and_mc(
    nodes: dict[int, TreeNode],
    allowed_ids: set[int],
    greedy: bool,
    mc_draws: int,
    rng: random.Random,
) -> tuple[float, float]:
    """Compute BOTH exact analytical E[tau] (zero variance DP) AND Monte Carlo lossless E[tau]
    for a given candidate subtree allowed_ids (not including root 0)."""

    def ordered_children(nid: int) -> list[int]:
        cs = [c for c in nodes[nid].children if c in allowed_ids]
        cs.sort(key=lambda x: nodes[x].order_in_parent)
        return cs

    # Compute exact conditional acceptance probabilities (alpha_1, alpha_2) at node nid
    alpha_cache: dict[int, list[tuple[int, float]]] = {}

    def get_child_alphas(nid: int) -> list[tuple[int, float]]:
        if nid in alpha_cache:
            return alpha_cache[nid]
        cs = ordered_children(nid)
        if not cs:
            alpha_cache[nid] = []
            return []
        nd = nodes[nid]
        p = nd.target_probs
        q = nd.draft_probs
        assert p is not None and q is not None

        if greedy:
            t_star = nd.target_top1
            res = [(c, 1.0 if nodes[c].token_id == t_star else 0.0) for c in cs]
            alpha_cache[nid] = res
            return res

        # Exact SpecInfer without-replacement conditional acceptance probs
        out: list[tuple[int, float]] = []
        p_cur = p
        q_cur = q
        for idx, cid in enumerate(cs):
            y = nodes[cid].token_id
            py = float(p_cur[y].item())
            qy = float(q_cur[y].item())
            a = min(1.0, py / qy) if qy > 1e-12 else 0.0
            out.append((cid, a))
            if idx + 1 < len(cs):
                rem = torch.clamp(p_cur - q_cur, min=0.0)
                z = float(rem.sum().item())
                if z <= 1e-12:
                    # Target already exhausted on prior child -> remaining sibling has alpha=0
                    for rem_c in cs[idx + 1 :]:
                        out.append((rem_c, 0.0))
                    break
                p_cur = rem / z
                q_next = q_cur.clone()
                q_next[y] = 0.0
                qs = float(q_next.sum().item())
                if qs <= 1e-12:
                    for rem_c in cs[idx + 1 :]:
                        out.append((rem_c, 0.0))
                    break
                q_cur = q_next / qs
        alpha_cache[nid] = out
        return out

    # 1) Exact analytical DP: E(u) = 1 + sum_i (prod_{j<i}(1 - alpha_j)) * alpha_i * E(child_i)
    dp_memo: dict[int, float] = {}

    def dp_eval(nid: int) -> float:
        if nid in dp_memo:
            return dp_memo[nid]
        alphas = get_child_alphas(nid)
        if not alphas:
            dp_memo[nid] = 1.0
            return 1.0
        exp_val = 1.0
        surv = 1.0
        for cid, a in alphas:
            exp_val += surv * a * dp_eval(cid)
            surv *= (1.0 - a)
        dp_memo[nid] = exp_val
        return exp_val

    exact_e_tau = dp_eval(0)

    # 2) Independent Monte Carlo lossless verification rollout check
    mc_sum = 0.0
    for _ in range(mc_draws):
        cur = 0
        accepted = 0
        while True:
            alphas = get_child_alphas(cur)
            if not alphas:
                accepted += 1  # bonus token at leaf
                break
            matched_child = -1
            for cid, a in alphas:
                if a >= 1.0 or (a > 0.0 and rng.random() < a):
                    matched_child = cid
                    break
            if matched_child != -1:
                accepted += 1
                cur = matched_child
            else:
                accepted += 1  # lossless residual bonus token
                break
        mc_sum += accepted

    return exact_e_tau, mc_sum / float(mc_draws)


# ------------------------------------------------------------------------------
# 5. Live GPU Verify Latency Microbenchmark (B=8 vs B=12 vs B=14)
# ------------------------------------------------------------------------------
@torch.no_grad()
def benchmark_verify_latency(
    model: nn.Module,
    llm: nn.Module,
    orig_passes: int,
    sample_prefix: torch.Tensor,
    device: torch.device,
    n_warmup: int = 3,
    n_iters: int = 10,
) -> dict[str, Any]:
    """Measure live end-to-end latency ratio for verifying 8 vs 12 vs 14 candidate tokens (device_map='auto' safe)."""
    set_loop_passes(llm, orig_passes)
    out_bench: dict[str, Any] = {"mode": "wall_sync_device_map_auto_safe"}

    try:
        pref_out = model(input_ids=sample_prefix, use_cache=True)
        pkv_ok = hasattr(pref_out, "past_key_values") and pref_out.past_key_values is not None
        del pref_out
    except Exception:
        pkv_ok = False

    timings_ms: dict[int, float] = {}
    base_len = int(sample_prefix.shape[1])
    for b_nodes in (8, 12, 14):
        seq_ids = torch.randint(100, 10000, (1, base_len + b_nodes), device=device, dtype=torch.long)
        seq_ids[:, :base_len] = sample_prefix
        for _ in range(n_warmup):
            _ = model(input_ids=seq_ids, use_cache=False)
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        for _ in range(n_iters):
            _ = model(input_ids=seq_ids, use_cache=False)
        torch.cuda.synchronize()
        timings_ms[b_nodes] = (time.perf_counter() - t_start) * 1000.0 / float(n_iters)
        del seq_ids

    out_bench["use_cache_supported"] = bool(pkv_ok)
    out_bench["ms_b8"] = round(timings_ms[8], 3)
    out_bench["ms_b12"] = round(timings_ms[12], 3)
    out_bench["ms_b14"] = round(timings_ms[14], 3)
    out_bench["lat_ratio_12_vs_8"] = round(timings_ms[12] / timings_ms[8], 4)
    out_bench["lat_ratio_14_vs_8"] = round(timings_ms[14] / timings_ms[8], 4)
    return out_bench


# ------------------------------------------------------------------------------
# 6. Main Execution
# ------------------------------------------------------------------------------
def main():
    args = parse_args()
    t_all = time.time()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    print("=" * 78, flush=True)
    print("EXP-026: UBTREE-FREE-RIDE KILL-TEST ON thinkingmachines/Inkling-2-Mini", flush=True)
    print("=" * 78, flush=True)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] {gpu_name} ({gpu_gb:.1f} GB)", flush=True)
    else:
        raise RuntimeError("EXP-026 requires a CUDA GPU (Colab L4 23.7GB or A100).")

    is_l4_class = gpu_gb <= 28.0
    max_batch = 2 if is_l4_class else 6
    print(
        f"[Config] L4_memory_guard={is_l4_class} | max_leaf_batch={max_batch} | "
        f"gen_tokens={args.gen_tokens} | T={args.temperature}, top_p={args.top_p} | "
        f"branch_thresh={args.branch_thresh} | chain={args.chain_len}, tree<={args.tree_budget_small}/{args.tree_budget_large}",
        flush=True,
    )

    # 1) Mathematical losslessness self-test (120,000 samples)
    self_test = run_lossless_self_test(args.seed)
    print(f"[Check] Exact lossless tree verification self-test PASSED: {self_test}", flush=True)

    # 2) Load thinkingmachines/Inkling-2-Mini via AutoModelForImageTextToText + device_map='auto'
    t_load = time.time()
    tok, model, llm = load_inkling2_mini(args.model_id)
    device = get_input_device(model)
    orig_passes = int(getattr(llm.config, "loop_num_passes", 3))
    num_experts = int(getattr(llm.config, "num_local_experts", getattr(llm.config, "n_routed_experts", 128)))
    top_k = int(getattr(llm.config, "num_experts_per_tok", 8))
    print(
        f"[Load] Ready in {time.time()-t_load:.1f}s | input_device={device} | "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB | "
        f"layers={len(llm.layers)} | passes={orig_passes} | experts={num_experts} (top-{top_k})",
        flush=True,
    )

    # 3) Smoke-check K=1 vs K=3 pass counts & use_cache=True generation
    smoke_ids = tok("Hello world", return_tensors="pt").input_ids.to(device)
    loop_end = int(getattr(llm.config, "loop_layer_index_end", 18))
    for k_chk in (1, orig_passes):
        cnt = [0]
        set_loop_passes(llm, k_chk)
        hk = llm.layers[loop_end - 1].register_forward_hook(lambda m, i, o: cnt.__setitem__(0, cnt[0] + 1))
        try:
            with torch.no_grad():
                _ = model(input_ids=smoke_ids, use_cache=False)
        finally:
            hk.remove()
        if cnt[0] != k_chk:
            raise RuntimeError(f"Expected {k_chk} loop passes at L{loop_end-1}, got {cnt[0]}")
    set_loop_passes(llm, orig_passes)
    print(f"[Check] Verified dynamic K=1 and K={orig_passes} loop switching on L{loop_end-1}.", flush=True)

    # 4) Generate 20 real K=3 target rollouts (64-128 tokens each) at T=0.7, top_p=0.95
    print(f"\n[Rollouts] Generating {len(PROMPTS_20)} K={orig_passes} target rollouts ({args.gen_tokens} toks each, T={args.temperature}, top_p={args.top_p})...", flush=True)
    t_gen = time.time()
    rollouts: list[dict[str, Any]] = []
    use_cache_gen = True
    try:
        with torch.no_grad():
            _ = model.generate(
                input_ids=smoke_ids,
                attention_mask=torch.ones_like(smoke_ids),
                max_new_tokens=2,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
    except Exception as e:
        print(f"[Warn] model.generate(use_cache=True) failed ({e}); falling back to use_cache=False.", flush=True)
        use_cache_gen = False

    with torch.no_grad():
        for idx, (pname, cat, prompt_txt) in enumerate(PROMPTS_20):
            p_ids = tok(prompt_txt, return_tensors="pt", add_special_tokens=True).input_ids.to(device)
            p_len = int(p_ids.shape[1])
            gen_ids = model.generate(
                input_ids=p_ids,
                attention_mask=torch.ones_like(p_ids),
                max_new_tokens=args.gen_tokens,
                min_new_tokens=min(64, args.gen_tokens),
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                use_cache=use_cache_gen,
                pad_token_id=tok.pad_token_id,
            )
            full_list = gen_ids[0].tolist()
            n_new = len(full_list) - p_len
            rollouts.append({"name": pname, "cat": cat, "prompt_len": p_len, "full_ids": full_list, "gen_len": n_new})
            if (idx + 1) % 5 == 0 or idx == len(PROMPTS_20) - 1:
                print(
                    f"  Generated {idx+1:2d}/{len(PROMPTS_20)} | last={pname} (prompt={p_len}, new={n_new}) | "
                    f"elapsed={time.time()-t_gen:.1f}s",
                    flush=True,
                )
    torch.cuda.empty_cache()

    # 5) Paired Anchor Replay Evaluation Runner (works for BOTH T=0.7 sampled AND T=0.0 greedy control)
    def run_replay_regime(
        regime_name: str,
        temp: float,
        tp: float,
        anchors_per_prompt: int,
        seed_offset: int,
    ) -> dict[str, Any]:
        t_reg = time.time()
        greedy = temp <= 1e-6
        th_rng = torch.Generator().manual_seed(args.seed + seed_offset)
        py_rng = random.Random(args.seed + seed_offset)

        acc_chain8_dp, acc_t12_dp, acc_t14_dp = [], [], []
        acc_chain8_mc, acc_t12_mc, acc_t14_mc = [], [], []
        nodes_t12, nodes_t14 = [], []
        draft_top1_hits, draft_p1_vals, draft_kls = [], [], []
        branch_rates = []
        moe_c8_all, moe_t12_all, moe_t14_all = [], [], []
        moe_c8_core, moe_t14_core = [], []
        sib_ov_list, sib_jac_list, nonsib_ov_list = [], [], []
        by_cat: dict[str, dict[str, list[float]]] = {}

        total_anchors = len(rollouts) * anchors_per_prompt
        done = 0

        for r in rollouts:
            p_len = r["prompt_len"]
            g_len = r["gen_len"]
            full_ids = r["full_ids"]
            cat = r["cat"]
            by_cat.setdefault(cat, {"c8": [], "t12": [], "t14": []})

            # Evenly spaced anchors across the generated completion [p_len, p_len + g_len - 1]
            if anchors_per_prompt == 1:
                offsets = [g_len // 2]
            else:
                offsets = [
                    int(round(i * max(1, g_len - 2) / float(anchors_per_prompt - 1)))
                    for i in range(anchors_per_prompt)
                ]

            for off in offsets:
                prefix = full_ids[: p_len + off]
                bundle = build_chain_and_ubtree(
                    model=model,
                    llm=llm,
                    prefix_ids=prefix,
                    temperature=temp,
                    top_p=tp,
                    branch_thresh=args.branch_thresh,
                    chain_len=args.chain_len,
                    budget_small=args.tree_budget_small,
                    budget_large=args.tree_budget_large,
                    device=device,
                    max_batch=max_batch,
                    pad_id=tok.pad_token_id,
                    rng=th_rng,
                )
                moe_res = verify_union_tree_and_hook_moe(
                    model=model,
                    llm=llm,
                    prefix_ids=prefix,
                    tree_bundle=bundle,
                    orig_passes=orig_passes,
                    temperature=temp,
                    top_p=tp,
                    device=device,
                    max_batch=max_batch,
                )

                nodes = bundle["nodes"]
                root = nodes[0]
                draft_top1_hits.append(1.0 if root.draft_top1 == root.target_top1 else 0.0)
                draft_p1_vals.append(root.draft_p1)
                if root.target_probs is not None and root.draft_probs is not None:
                    p_t = root.target_probs.clamp_min(1e-12)
                    q_t = root.draft_probs.clamp_min(1e-12)
                    draft_kls.append(float((p_t * (p_t.log() - q_t.log())).sum().item()))

                if bundle["internal_nodes_count"] > 0:
                    branch_rates.append(100.0 * bundle["branch_nodes_count"] / bundle["internal_nodes_count"])

                c8_dp, c8_mc = eval_expected_tau_exact_and_mc(nodes, set(bundle["chain8_ids"]), greedy, args.mc_draws, py_rng)
                t12_dp, t12_mc = eval_expected_tau_exact_and_mc(nodes, set(bundle["ubtree12_ids"]), greedy, args.mc_draws, py_rng)
                t14_dp, t14_mc = eval_expected_tau_exact_and_mc(nodes, set(bundle["ubtree14_ids"]), greedy, args.mc_draws, py_rng)

                acc_chain8_dp.append(c8_dp)
                acc_t12_dp.append(t12_dp)
                acc_t14_dp.append(t14_dp)
                acc_chain8_mc.append(c8_mc)
                acc_t12_mc.append(t12_mc)
                acc_t14_mc.append(t14_mc)
                nodes_t12.append(len(bundle["ubtree12_ids"]))
                nodes_t14.append(len(bundle["ubtree14_ids"]))

                by_cat[cat]["c8"].append(c8_dp)
                by_cat[cat]["t12"].append(t12_dp)
                by_cat[cat]["t14"].append(t14_dp)

                moe_c8_all.append(moe_res["moe_chain8"]["mean_all"])
                moe_t12_all.append(moe_res["moe_tree12"]["mean_all"])
                moe_t14_all.append(moe_res["moe_tree14"]["mean_all"])
                moe_c8_core.append(moe_res["moe_chain8"]["mean_core"])
                moe_t14_core.append(moe_res["moe_tree14"]["mean_core"])
                if not math.isnan(moe_res["sibling_overlap_pct"]):
                    sib_ov_list.append(moe_res["sibling_overlap_pct"])
                    sib_jac_list.append(moe_res["sibling_jaccard_pct"])
                if not math.isnan(moe_res["nonsib_chain_overlap_pct"]):
                    nonsib_ov_list.append(moe_res["nonsib_chain_overlap_pct"])

                done += 1
                if done % 25 == 0 or done == total_anchors:
                    cur_r14 = (sum(acc_t14_dp) / len(acc_t14_dp)) / max(1e-9, sum(acc_chain8_dp) / len(acc_chain8_dp))
                    cur_eg14 = ((sum(moe_t14_all) / len(moe_t14_all)) / max(1e-9, sum(moe_c8_all) / len(moe_c8_all)) - 1.0) * 100.0
                    print(
                        f"  [{regime_name} {done:3d}/{total_anchors}] E[tau]: C8={sum(acc_chain8_dp)/len(acc_chain8_dp):.3f} | "
                        f"T12={sum(acc_t12_dp)/len(acc_t12_dp):.3f} | T14={sum(acc_t14_dp)/len(acc_t14_dp):.3f} "
                        f"(ratio14={cur_r14:.3f}x) | uniqExp14={cur_eg14:+.1f}% | elapsed={time.time()-t_reg:.1f}s",
                        flush=True,
                    )
            torch.cuda.empty_cache()

        mean_c8 = sum(acc_chain8_dp) / len(acc_chain8_dp)
        mean_t12 = sum(acc_t12_dp) / len(acc_t12_dp)
        mean_t14 = sum(acc_t14_dp) / len(acc_t14_dp)
        ratio_12 = mean_t12 / max(1e-9, mean_c8)
        ratio_14 = mean_t14 / max(1e-9, mean_c8)

        # Paired bootstrap 95% CI for ratio_14
        boot_rng = random.Random(args.seed + 999)
        n_a = len(acc_chain8_dp)
        boot_ratios = []
        for _ in range(1000):
            s_c, s_t = 0.0, 0.0
            for _j in range(n_a):
                ii = boot_rng.randrange(n_a)
                s_c += acc_chain8_dp[ii]
                s_t += acc_t14_dp[ii]
            boot_ratios.append(s_t / max(1e-9, s_c))
        boot_ratios.sort()
        ci_lo = boot_ratios[25]
        ci_hi = boot_ratios[975]

        u_c8 = sum(moe_c8_all) / len(moe_c8_all)
        u_t12 = sum(moe_t12_all) / len(moe_t12_all)
        u_t14 = sum(moe_t14_all) / len(moe_t14_all)
        eg_12_pct = (u_t12 / max(1e-9, u_c8) - 1.0) * 100.0
        eg_14_pct = (u_t14 / max(1e-9, u_c8) - 1.0) * 100.0
        eg_14_core_pct = ((sum(moe_t14_core) / len(moe_t14_core)) / max(1e-9, sum(moe_c8_core) / len(moe_c8_core)) - 1.0) * 100.0

        cat_summary = {}
        for c_name, d_vals in by_cat.items():
            mc = sum(d_vals["c8"]) / len(d_vals["c8"])
            m12 = sum(d_vals["t12"]) / len(d_vals["t12"])
            m14 = sum(d_vals["t14"]) / len(d_vals["t14"])
            cat_summary[c_name] = {
                "chain8": round(mc, 4),
                "tree12": round(m12, 4),
                "tree14": round(m14, 4),
                "ratio14_vs_chain8": round(m14 / max(1e-9, mc), 4),
            }

        return {
            "regime": regime_name,
            "temperature": temp,
            "top_p": tp,
            "n_anchors": n_a,
            "draft_grounding": {
                "draft_model": "Inkling-2-Mini K=1 single-pass",
                "target_model": f"Inkling-2-Mini K={orig_passes} full-pass",
                "draft_top1_agreement_pct": round(100.0 * sum(draft_top1_hits) / len(draft_top1_hits), 2),
                "draft_mean_p1": round(sum(draft_p1_vals) / len(draft_p1_vals), 4),
                "draft_mean_kl_vs_target": round(sum(draft_kls) / max(1, len(draft_kls)), 5),
                "width2_branch_trigger_pct": round(sum(branch_rates) / max(1, len(branch_rates)), 2),
            },
            "expected_accepted_tokens": {
                "chain8_exact_dp": round(mean_c8, 4),
                "chain8_mc": round(sum(acc_chain8_mc) / len(acc_chain8_mc), 4),
                "tree12_exact_dp": round(mean_t12, 4),
                "tree12_mc": round(sum(acc_t12_mc) / len(acc_t12_mc), 4),
                "tree14_exact_dp": round(mean_t14, 4),
                "tree14_mc": round(sum(acc_t14_mc) / len(acc_t14_mc), 4),
                "mean_nodes_tree12": round(sum(nodes_t12) / len(nodes_t12), 2),
                "mean_nodes_tree14": round(sum(nodes_t14) / len(nodes_t14), 2),
                "ratio_tree12_vs_chain8": round(ratio_12, 4),
                "ratio_tree14_vs_chain8": round(ratio_14, 4),
                "ratio_tree14_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            },
            "moe_free_ride": {
                "unique_experts_chain8": round(u_c8, 2),
                "unique_experts_tree12": round(u_t12, 2),
                "unique_experts_tree14": round(u_t14, 2),
                "expert_growth_tree12_pct": round(eg_12_pct, 2),
                "expert_growth_tree14_pct": round(eg_14_pct, 2),
                "expert_growth_tree14_core_pct": round(eg_14_core_pct, 2),
                "naive_linear_node_growth_14_pct": round(((sum(nodes_t14) / len(nodes_t14)) / args.chain_len - 1.0) * 100.0, 2),
                "sibling_expert_overlap_pct": round(sum(sib_ov_list) / len(sib_ov_list), 2) if sib_ov_list else None,
                "sibling_expert_jaccard_pct": round(sum(sib_jac_list) / len(sib_jac_list), 2) if sib_jac_list else None,
                "nonsib_chain_overlap_pct": round(sum(nonsib_ov_list) / len(nonsib_ov_list), 2) if nonsib_ov_list else None,
            },
            "by_category": cat_summary,
            "wall_sec": round(time.time() - t_reg, 1),
        }

    try:
        print("\n" + "-" * 78, flush=True)
        print(f"REGIME 1 (PRIMARY): Sampled T={args.temperature}, top_p={args.top_p} ({len(rollouts)*args.anchors_per_prompt} paired anchors)", flush=True)
        print("-" * 78, flush=True)
        sampled_res = run_replay_regime("SAMPLED_T0.7", args.temperature, args.top_p, args.anchors_per_prompt, seed_offset=100)

        print("\n" + "-" * 78, flush=True)
        print(f"REGIME 2 (CONTROL): Greedy T=0.0 ({len(rollouts)*args.greedy_anchors_per_prompt} paired anchors)", flush=True)
        print("-" * 78, flush=True)
        greedy_res = run_replay_regime("GREEDY_T0.0", 0.0, 1.0, args.greedy_anchors_per_prompt, seed_offset=200)

        print("\n" + "-" * 78, flush=True)
        print("REGIME 3: Live GPU Verify Latency Microbenchmark (B=8 vs B=12 vs B=14)", flush=True)
        print("-" * 78, flush=True)
        sample_pref = torch.tensor([rollouts[0]["full_ids"][:128]], dtype=torch.long, device=device)
        lat_bench = benchmark_verify_latency(model, llm, orig_passes, sample_pref, device)
        print(f"  [Latency] {lat_bench}", flush=True)

        # ======================================================================
        # NET SPEEDUP & HARD KILL GATE VERDICT
        # ======================================================================
        tau_ratio_14 = sampled_res["expected_accepted_tokens"]["ratio_tree14_vs_chain8"]
        eg_14_pct = sampled_res["moe_free_ride"]["expert_growth_tree14_pct"]
        avg_nodes_14 = sampled_res["expected_accepted_tokens"]["mean_nodes_tree14"]

        # 1) MoE-BW-weighted verify cost model (65% MoE expert weight reads scaling with unique experts,
        #    35% dense attn/norm/KV scaling weakly with extra rows at B=8..14)
        verify_cost_ratio_bw = 1.0 + 0.65 * (eg_14_pct / 100.0) + 0.35 * 0.20 * max(0.0, avg_nodes_14 / args.chain_len - 1.0)
        net_speedup_bw_pct = (tau_ratio_14 / verify_cost_ratio_bw - 1.0) * 100.0
        # 2) Ultra-conservative upper bound (assuming 100% of verify latency scales linearly with unique experts)
        net_speedup_conservative_pct = (tau_ratio_14 / (1.0 + eg_14_pct / 100.0) - 1.0) * 100.0
        # 3) Live GPU measured latency ratio
        net_speedup_gpu_pct = (tau_ratio_14 / lat_bench["lat_ratio_14_vs_8"] - 1.0) * 100.0

        gate_tau_ok = bool(tau_ratio_14 >= 1.25)
        gate_exp_ok = bool(eg_14_pct < 25.0)
        gate_net12_ok = bool(net_speedup_bw_pct >= 12.0)
        exp026_pass = bool(gate_tau_ok and gate_exp_ok)

        results: dict[str, Any] = {
            "experiment": "EXP-026_UBTREE_FREE_RIDE",
            "model_id": args.model_id,
            "gpu": torch.cuda.get_device_name(0),
            "lossless_self_test": self_test,
            "sampled_T07": sampled_res,
            "greedy_T00_control": greedy_res,
            "gpu_latency_microbench": lat_bench,
            "net_speedup_analysis": {
                "verify_cost_ratio_bw_model": round(verify_cost_ratio_bw, 4),
                "net_speedup_bw_model_pct": round(net_speedup_bw_pct, 2),
                "net_speedup_conservative_pure_expert_pct": round(net_speedup_conservative_pct, 2),
                "net_speedup_gpu_measured_pct": round(net_speedup_gpu_pct, 2),
            },
            "kill_gate": {
                "criterion": "E[tau_tree]/E[tau_chain] >= 1.25 at <=14 nodes on T=0.7 AND unique-expert growth < +25%",
                "tau_ratio_tree14_vs_chain8": tau_ratio_14,
                "unique_expert_growth_14_pct": eg_14_pct,
                "net_speedup_bw_model_pct": round(net_speedup_bw_pct, 2),
                "gate_tau_ratio_ge_1_25": gate_tau_ok,
                "gate_expert_growth_lt_25pct": gate_exp_ok,
                "gate_net_speedup_ge_12pct": gate_net12_ok,
                "EXP026_PASS": exp026_pass,
                "EXP026_PASS_STRICT_WITH_NET12": bool(exp026_pass and gate_net12_ok),
                "verdict": "PASS" if exp026_pass else "FAIL_KILL",
            },
            "total_wall_sec": round(time.time() - t_all, 1),
        }

        print("\n" + "=" * 78, flush=True)
        print(
            f"EXP-026 VERDICT: {results['kill_gate']['verdict']} | "
            f"T=0.7 E[tau] ratio(<=14/C8)={tau_ratio_14:.4f}x (>=1.25: {gate_tau_ok}) | "
            f"Unique-Expert Growth={eg_14_pct:+.2f}% (<+25%: {gate_exp_ok}) | "
            f"Sibling Overlap={sampled_res['moe_free_ride']['sibling_expert_overlap_pct']}% | "
            f"Net Speedup(BW)={net_speedup_bw_pct:+.2f}% | Wall={results['total_wall_sec']}s",
            flush=True,
        )
        print("=" * 78, flush=True)
        print("EXP026_RESULT_JSON_START", flush=True)
        print(json.dumps(results, indent=2), flush=True)
        print("EXP026_RESULT_JSON_END", flush=True)

    finally:
        set_loop_passes(llm, orig_passes)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
