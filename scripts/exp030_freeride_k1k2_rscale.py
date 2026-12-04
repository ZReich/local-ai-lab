#!/usr/bin/env python3
# ==============================================================================
# EXP-030: RESIDUAL-ADAPTIVE-K + K1K2-RSCALE — Head-to-Head Kill-Test (3.0/4!)
#
# Zero training, <5 min on thinkingmachines/Inkling-2-Mini (full cuda:0 on 96 GiB
# or device_map="auto" on L4 24GB; also supports Qwen/Qwen3-30B-A3B).
#
# Part 1 — Live Patch 0091 `k2/p75` Rescue (B=8 Verify Chunks):
#   Compares across held-out MATH + Code + Needle-in-a-Haystack prompts:
#     (1) Native top-8 BF16 Oracle
#     (2) Live EXP-010 k2/p75 with NAIVE k1 renorm (sum = 1.0)
#     (3) EXP-010 k2/p75 with Decoupled k2-Mass Renorm only (arXiv:2609.04575)
#     (4) OUR EXP-010 k2/p75 with Decoupled k2-Mass Renorm + O(d) RScale (arXiv:2611.36514)
#   Gate 1: Cuts k2/p75 KL >= 40% vs naive k1 renorm!
#
# Part 2 — B=1 Adaptive-K Head-to-Head vs AdaMoE at exact iso-k_eff = 5.5:
#   Calibrates 1-pass layer residual ratios sigma_l = E[||MoE_l(x)|| / ||x||]
#   (only 4 bytes/layer: 96 B on 24L Inkling-2-Mini / 192 B on 48L Small!), then
#   compares at matched k_eff = 5.5 on held-out eval:
#     (1) Uniform AdaMoE (p_cum >= tau_ada)
#     (2) OUR Residual-Adaptive-K (w_j * sigma_l >= theta, pure routing ablation)
#     (3) OUR Residual-Adaptive-K (w_j * sigma_l >= theta + Decoupled k2 + O(d) RScale)
#   Gate 2: Cuts KL >= 25% vs AdaMoE at iso-k_eff = 5.5!
# ==============================================================================

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
import types
from collections import defaultdict
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


# ------------------------------------------------------------------------------
# 0. CLI Arguments (Notebook-Safe)
# ------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-030 Residual-Adaptive-K + k1/k2 RScale Kill-Test")
    p.add_argument("--model", "--model-id", dest="model", type=str, default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--chunk-b", type=int, default=8, help="Verify chunk size B for Part 1 Free-Ride k2/p75")
    p.add_argument("--fr-kmin", type=int, default=2, help="Free-Ride k_min (k2)")
    p.add_argument("--fr-pthresh", type=float, default=0.75, help="Free-Ride cumulative mass threshold (p75)")
    p.add_argument("--target-keff", type=float, default=5.5, help="Exact target k_eff for Part 2 Adaptive-K")
    p.add_argument("--adaptive-kmin", type=int, default=2, help="Minimum experts/token in Part 2 Adaptive-K")
    p.add_argument("--rscale-ridge", type=float, default=1e-2, help="Ridge regularization for O(d) RScale")
    p.add_argument(
        "--device-map",
        type=str,
        default="auto",
        choices=("auto", "cuda0"),
        help="'auto' uses full cuda:0 on >=68 GiB GPUs else accelerate device_map=auto+offload",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=str, default="")
    args, _ = p.parse_known_args()
    return args


# ------------------------------------------------------------------------------
# 1. Verified Loader
# ------------------------------------------------------------------------------
def load_model_and_tokenizer(model_id: str, device_map_mode: str = "auto") -> tuple[Any, nn.Module, nn.Module]:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if not torch.cuda.is_available():
        raise RuntimeError("EXP-030 requires a CUDA GPU (L4 24GB, A100, or RTX PRO 6000 96GB).")

    gpu_name = torch.cuda.get_device_name(0)
    gpu_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] {gpu_name} ({gpu_gib:.1f} GiB)", flush=True)

    use_full_cuda0 = (device_map_mode == "cuda0") or (gpu_gib >= 68.0)
    if use_full_cuda0:
        common_kw: dict[str, Any] = dict(device_map={"": "cuda:0"}, low_cpu_mem_usage=True, trust_remote_code=True)
        print(f"[Load] Full cuda:0 placement ({gpu_gib:.1f} GiB)", flush=True)
    else:
        os.makedirs("/tmp/offload_exp030", exist_ok=True)
        gpu_budget = f"{max(12, int(gpu_gib) - 6)}GiB"
        common_kw = dict(
            device_map="auto",
            max_memory={0: gpu_budget, "cpu": "46GiB"},
            offload_folder="/tmp/offload_exp030",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        print(f"[Load] device_map='auto' | max_memory={{0: '{gpu_budget}', 'cpu': '46GiB'}}", flush=True)

    is_inkling = "inkling" in model_id.lower()
    cls_order = (
        (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel)
        if is_inkling
        else (AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel)
    )

    model = None
    last_err = None
    for cls in cls_order:
        try:
            model = cls.from_pretrained(model_id, dtype=torch.bfloat16, **common_kw)
            print(f"[Load] Loaded {model_id} with {cls.__name__} (bfloat16)", flush=True)
            break
        except TypeError:
            try:
                model = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **common_kw)
                print(f"[Load] Loaded {model_id} with {cls.__name__} (torch_dtype=bfloat16)", flush=True)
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
    return tok, model, llm


def get_input_device(model: nn.Module) -> torch.device:
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device) and dev.type in ("cuda", "cpu"):
        return dev
    dmap = getattr(model, "hf_device_map", None)
    if isinstance(dmap, dict):
        for k, v in dmap.items():
            if "embed" in k and v not in ("disk", "meta"):
                return torch.device(f"cuda:{v}" if isinstance(v, int) else str(v))
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------
# 2. Disjoint Calibration & Held-Out Eval Sets (MATH + Code + Needle-Format)
# ------------------------------------------------------------------------------
CALIB_ITEMS: list[tuple[str, str, str, str]] = [
    (
        "cal_math",
        "math",
        "Problem: Compute 1 + 2 + 3 + ... + 50 using Gauss's pairing identity.\nSolution:",
        " Pairing k with (51 - k) yields 25 pairs each summing to 51, so the sum is 50 * 51 / 2 = 1275.",
    ),
    (
        "cal_code",
        "code",
        "Write a Python helper to merge two sorted lists into a single sorted list in O(n + m) time.\n```python\n",
        "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n"
        "    out, i, j = [], 0, 0\n"
        "    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n"
        "            out.append(a[i]); i += 1\n"
        "        else:\n"
        "            out.append(b[j]); j += 1\n"
        "    out.extend(a[i:]); out.extend(b[j:])\n"
        "    return out\n```",
    ),
    (
        "cal_needle",
        "needle",
        "Archive Log:\n"
        "Entry 101: Thermal nominal at 41.2 C across bus A. No fault flags raised.\n"
        "Entry 102: Firmware hash check passed for controller node 7.\n"
        "Entry 103: Calibration vault passcode for sector Orion-4 is KQ-7841-ZN.\n"
        "Entry 104: Routine telemetry sync completed in 14.2 ms over PCIe Gen5.\n"
        "Entry 105: Memory scrubber verified 64 GiB ECC pages with zero uncorrectable errors.\n"
        "Question: What is the exact calibration vault passcode for sector Orion-4?\nAnswer:",
        " The calibration vault passcode for sector Orion-4 is KQ-7841-ZN.",
    ),
    (
        "cal_sys",
        "systems",
        "Explain why GDDR7 memory bandwidth bounds single-batch MoE LLM decoding.\nExplanation:",
        " At batch size B=1, each active MoE expert matrix is streamed from DRAM for a single token vector, "
        "giving arithmetic intensity ~2 FLOPs/byte (far below the ~150 FLOPs/byte compute ridge point), "
        "so execution time is strictly proportional to active bytes read divided by sustained memory bandwidth.",
    ),
]


def _make_haystack(needle_line: str, pos_frac: float, n_distractors: int = 18) -> str:
    distractors = [
        f"Record {200 + i:03d}: Subsystem node-{(i * 7) % 19:02d} reported latency {11.4 + (i % 5) * 0.7:.1f} ms "
        f"with queue depth {4 + (i % 9)} and voltage {0.82 + (i % 4) * 0.01:.2f}V; checksum OK."
        for i in range(n_distractors)
    ]
    idx = max(1, min(len(distractors) - 1, int(round(pos_frac * len(distractors)))))
    distractors.insert(idx, needle_line)
    return "\n".join(distractors)


EVAL_ITEMS: list[tuple[str, str, str, str]] = [
    # 4 Held-Out MATH Prompts
    (
        "math_01_modexp",
        "math",
        "Problem: Find the remainder when 7^2026 is divided by 100.\nSolution:",
        " By Euler's totient theorem, gcd(7, 100) = 1 and 7^4 = 2401 == 1 (mod 100), so the order of 7 mod 100 is 4. "
        "Since 2026 = 4 * 506 + 2, we get 7^2026 == 7^2 = 49 (mod 100). Remainder: 49.",
    ),
    (
        "math_02_combo",
        "math",
        "Problem: How many 5-digit positive integers have strictly increasing digits from left to right?\nSolution:",
        " Zero cannot be included since it would be the leading digit. Choosing any 5 distinct digits from {1..9} "
        "determines a unique strictly increasing 5-digit integer, giving C(9, 5) = 126.",
    ),
    (
        "math_03_poly",
        "math",
        "Problem: Real numbers x and y satisfy x + y = 10 and x^2 + y^2 = 58. Compute x^3 + y^3.\nSolution:",
        " From (x + y)^2 = x^2 + 2xy + y^2 we obtain 100 = 58 + 2xy, so xy = 21. "
        "Therefore x^3 + y^3 = (x + y)(x^2 - xy + y^2) = 10 * (58 - 21) = 370.",
    ),
    (
        "math_04_geom",
        "math",
        "Problem: A triangle has side lengths 13, 14, and 15. Compute its area and inradius.\nSolution:",
        " Semiperimeter s = (13 + 14 + 15) / 2 = 21. By Heron's formula, "
        "Area = sqrt(21 * 8 * 7 * 6) = sqrt(7056) = 84, and inradius r = 84 / 21 = 4.",
    ),
    # 4 Held-Out CODE Prompts
    (
        "code_01_dijkstra",
        "code",
        "Write a clean Python function for Dijkstra's shortest path algorithm using heapq.\n```python\n",
        "import heapq\n\n"
        "def dijkstra(graph: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:\n"
        "    dist = {src: 0}\n"
        "    pq = [(0, src)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in graph.get(u, ()):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n```",
    ),
    (
        "code_02_lru",
        "code",
        "Implement an O(1) LRU cache in Python using collections.OrderedDict.\n```python\n",
        "from collections import OrderedDict\n\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.cap = capacity\n"
        "        self.od = OrderedDict()\n\n"
        "    def get(self, key: int) -> int:\n"
        "        if key not in self.od:\n"
        "            return -1\n"
        "        self.od.move_to_end(key)\n"
        "        return self.od[key]\n\n"
        "    def put(self, key: int, value: int) -> None:\n"
        "        if key in self.od:\n"
        "            self.od.move_to_end(key)\n"
        "        self.od[key] = value\n"
        "        if len(self.od) > self.cap:\n"
        "            self.od.popitem(last=False)\n```",
    ),
    (
        "code_03_bsearch",
        "code",
        "Write a Python function to search a target in a rotated sorted array in O(log n).\n```python\n",
        "def search_rotated(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[lo] <= nums[mid]:\n"
        "            if nums[lo] <= target < nums[mid]:\n"
        "                hi = mid - 1\n"
        "            else:\n"
        "                lo = mid + 1\n"
        "        else:\n"
        "            if nums[mid] < target <= nums[hi]:\n"
        "                lo = mid + 1\n"
        "            else:\n"
        "                hi = mid - 1\n"
        "    return -1\n```",
    ),
    (
        "code_04_edit_dist",
        "code",
        "Implement Levenshtein edit distance in Python using O(min(m, n)) space.\n```python\n",
        "def edit_distance(a: str, b: str) -> int:\n"
        "    if len(a) < len(b):\n"
        "        a, b = b, a\n"
        "    prev = list(range(len(b) + 1))\n"
        "    for i, ca in enumerate(a, 1):\n"
        "        curr = [i] + [0] * len(b)\n"
        "        for j, cb in enumerate(b, 1):\n"
        "            cost = 0 if ca == cb else 1\n"
        "            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)\n"
        "        prev = curr\n"
        "    return prev[-1]\n```",
    ),
    # 4 Held-Out Needle-in-a-Haystack Format Prompts (Exact Secret / Key-Value Retrieval!)
    (
        "needle_01_passkey",
        "needle",
        "Telemetry Digest:\n"
        + _make_haystack("CRITICAL OVERRIDE: The golden passkey for cluster Helios-9 is VXR-49201-M7.", 0.25)
        + "\nQuestion: Quote the exact golden passkey for cluster Helios-9.\nAnswer:",
        " The golden passkey for cluster Helios-9 is VXR-49201-M7.",
    ),
    (
        "needle_02_port",
        "needle",
        "Telemetry Digest:\n"
        + _make_haystack("NETWORK NOTICE: Production RoCE RDMA control plane listens on port 51847 with tag ALPHA-93.", 0.50)
        + "\nQuestion: What exact port and tag does the Production RoCE RDMA control plane use?\nAnswer:",
        " The Production RoCE RDMA control plane listens on port 51847 with tag ALPHA-93.",
    ),
    (
        "needle_03_serial",
        "needle",
        "Telemetry Digest:\n"
        + _make_haystack("HARDWARE AUDIT: Rack-14 NVSwitch board serial identifier is SN-8834-QPT-209.", 0.72)
        + "\nQuestion: What is the exact serial identifier of the Rack-14 NVSwitch board?\nAnswer:",
        " The serial identifier of the Rack-14 NVSwitch board is SN-8834-QPT-209.",
    ),
    (
        "needle_04_json_kv",
        "needle",
        "Telemetry Digest:\n"
        + _make_haystack('CONFIG_ENTRY: {"service": "exl3_router", "checksum": "9f4c2e8a", "threshold": 0.75}', 0.85)
        + '\nQuestion: Return the exact JSON checksum and threshold for service "exl3_router".\nAnswer:',
        ' For service "exl3_router", the checksum is "9f4c2e8a" and the threshold is 0.75.',
    ),
]


# ------------------------------------------------------------------------------
# 3. Unified MoE Helpers (Inkling-2-Mini & Qwen3-30B-A3B)
# ------------------------------------------------------------------------------
def discover_moe_layers(llm: nn.Module) -> list[int]:
    return [
        li
        for li, layer in enumerate(llm.layers)
        if getattr(layer, "mlp", None) is not None
        and hasattr(layer.mlp, "gate")
        and hasattr(layer.mlp, "experts")
    ]


def _expert_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if w.shape[1] == x.shape[-1]:
        return F.linear(x, w)
    if w.shape[0] == x.shape[-1]:
        return x @ w
    raise RuntimeError(f"Unexpected expert weight shape {tuple(w.shape)} for x shape {tuple(x.shape)}")


def _apply_fused_gate(experts: nn.Module, gate_up_out: torch.Tensor) -> torch.Tensor:
    if hasattr(experts, "_apply_gate"):
        return experts._apply_gate(gate_up_out)
    gate, up = gate_up_out.chunk(2, dim=-1)
    return F.silu(gate) * up


def _extract_gate_routing(mlp: nn.Module, gate_out: Any, top_k_default: int) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(gate_out, tuple) and len(gate_out) >= 3:
        rw, sel = gate_out[1], gate_out[2]
        return rw.reshape(-1, rw.shape[-1]), sel.reshape(-1, sel.shape[-1])
    logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
    probs = F.softmax(logits.float(), dim=-1)
    k = int(getattr(mlp, "top_k", top_k_default))
    rw, sel = torch.topk(probs, k=k, dim=-1)
    if bool(getattr(mlp, "norm_topk_prob", True)):
        rw = rw / rw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return rw.to(logits.dtype), sel


# ------------------------------------------------------------------------------
# 4. Routing Policies (Part 1: Free-Ride k2/p75; Part 2: AdaMoE vs w_j * sigma_l)
# ------------------------------------------------------------------------------
def apply_freeride_k2p75_policy(
    w_2d: torch.Tensor,
    idx_2d: torch.Tensor,
    chunk_b: int,
    k_min: int,
    p_thresh: float,
    renorm_mode: str,
    alpha_exp: float = 0.0,
) -> tuple[torch.Tensor, int, int, int]:
    """Apply exact Patch 0091 EXP-010 Free-Ride k2/p75 pruning on B-token verify chunks.
    Returns (new_weights_2d, kept_slots, total_slots, unique_experts_sum_across_chunks).
      - renorm_mode == 'naive_k1': divide kept weights by kept_mass M_r (sum == 1.0)
      - renorm_mode == 'decoupled_k2': divide kept weights by M_r ** alpha_exp (alpha=0 => raw k2 weights!)
    """
    n_tok, k = w_2d.shape
    wf = w_2d.float()
    new_w = torch.zeros_like(wf)
    kept_slots = 0
    unique_e_total = 0

    # Sort each row descending by router weight
    order = torch.argsort(wf, dim=-1, descending=True)
    w_sorted = torch.gather(wf, 1, order)
    idx_sorted = torch.gather(idx_2d, 1, order)

    for start in range(0, n_tok, chunk_b):
        end = min(n_tok, start + chunk_b)
        sub_idx = idx_sorted[start:end]  # (b, k)
        sub_w = w_sorted[start:end]      # (b, k)
        b = end - start

        # Expert frequency count across the B-token verify chunk
        flat_e = sub_idx.reshape(-1)
        # Count occurrences via bincount
        max_e = int(flat_e.max().item()) + 1 if flat_e.numel() > 0 else 1
        counts = torch.bincount(flat_e, minlength=max_e)
        is_shared = counts[sub_idx] >= 2  # (b, k): free-ride experts!

        # Build keep mask per token in chunk
        keep = is_shared.clone()
        # Always keep at least top k_min experts
        keep[:, : min(k_min, k)] = True

        # Ensure cumulative kept router mass >= p_thresh by adding highest-weight remaining slots
        for r in range(b):
            mass = float(sub_w[r][keep[r]].sum().item())
            if mass < p_thresh:
                for j in range(k):
                    if not keep[r, j]:
                        keep[r, j] = True
                        mass += float(sub_w[r, j].item())
                        if mass >= p_thresh:
                            break

        kept_w = torch.where(keep, sub_w, torch.zeros_like(sub_w))
        kept_mass = kept_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        if renorm_mode == "naive_k1":
            adj_w = kept_w / kept_mass
        elif renorm_mode == "decoupled_k2":
            if abs(alpha_exp) < 1e-6:
                adj_w = kept_w  # Pure decoupled k2 raw weights (arXiv:2609.04575)
            else:
                adj_w = kept_w / kept_mass.pow(alpha_exp)
        else:
            raise ValueError(f"Unknown renorm_mode={renorm_mode}")

        # Scatter back to original slot order
        orig_order = order[start:end]
        row_out = torch.zeros_like(sub_w)
        row_out.scatter_(1, orig_order, adj_w)
        new_w[start:end] = row_out

        kept_slots += int(keep.sum().item())
        kept_e = sub_idx[keep]
        unique_e_total += int(torch.unique(kept_e).numel()) if kept_e.numel() > 0 else 0

    return new_w.to(w_2d.dtype), kept_slots, n_tok * k, unique_e_total


def apply_adaptive_k_policy(
    w_2d: torch.Tensor,
    policy: str,
    threshold: float,
    sigma_l: float,
    k_min: int,
    renorm_mode: str = "naive_k1",
) -> tuple[torch.Tensor, int, int]:
    """B=1 Adaptive-K routing mask:
      - policy == 'adamoe': keep smallest prefix k >= k_min with cumsum(w_sorted) >= threshold (tau_ada)
      - policy == 'residual_w_sigma': keep all slots with w_j * sigma_l >= threshold (theta), min k_min!
    """
    n_tok, k = w_2d.shape
    wf = w_2d.float()
    order = torch.argsort(wf, dim=-1, descending=True)
    w_sorted = torch.gather(wf, 1, order)

    if policy == "adamoe":
        csum = torch.cumsum(w_sorted, dim=-1)
        prev_csum = csum - w_sorted
        keep = prev_csum < threshold
        keep[:, : min(k_min, k)] = True
    elif policy == "residual_w_sigma":
        # Direct residual-weighted expert importance score: w_j * sigma_l >= theta
        imp = w_sorted * float(sigma_l)
        keep = imp >= threshold
        keep[:, : min(k_min, k)] = True
    else:
        raise ValueError(f"Unknown adaptive policy={policy}")

    kept_w = torch.where(keep, w_sorted, torch.zeros_like(w_sorted))
    kept_mass = kept_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    if renorm_mode == "naive_k1":
        adj_w = kept_w / kept_mass
    elif renorm_mode == "decoupled_k2":
        adj_w = kept_w
    else:
        raise ValueError(f"Unknown renorm_mode={renorm_mode}")

    out_w = torch.zeros_like(wf)
    out_w.scatter_(1, order, adj_w)
    return out_w.to(w_2d.dtype), int(keep.sum().item()), n_tok * k


# ------------------------------------------------------------------------------
# 5. Reversible MoE Policy + RScale Execution Context
# ------------------------------------------------------------------------------
class MoERoutingPolicyContext:
    """Reversible context manager wrapping all MoE layers to apply:
      - 'native'             : exact BF16 top-8 (optionally collecting sigma_l & router weights)
      - 'freeride_naive'     : Patch 0091 k2/p75 + naive k1 renorm
      - 'freeride_decoupled' : Patch 0091 k2/p75 + decoupled k2 renorm (no RScale)
      - 'freeride_rscale'    : Patch 0091 k2/p75 + decoupled k2 renorm + O(d) RScale
      - 'adamoe'             : Uniform AdaMoE (p_cum >= tau_ada)
      - 'ours_wsigma'        : OUR w_j * sigma_l Residual-Adaptive-K (same renorm as AdaMoE)
      - 'ours_wsigma_rscale' : OUR w_j * sigma_l + decoupled k2 + O(d) RScale
    Also supports 'calib_rscale_...' mode to accumulate exact sufficient stats (sum y_p*y_f, sum y_p^2)
    in ONE pass on disjoint calibration items for closed-form O(d) RScale!
    """

    def __init__(
        self,
        llm: nn.Module,
        moe_layers: list[int],
        mode: str,
        top_k_default: int,
        chunk_b: int = 8,
        fr_kmin: int = 2,
        fr_pthresh: float = 0.75,
        adaptive_kmin: int = 2,
        tau_ada: float = 0.85,
        theta_wsigma: float = 0.02,
        sigma_by_layer: dict[int, float] | None = None,
        rscale_by_layer: dict[int, torch.Tensor] | None = None,
        collect_calib_stats: bool = False,
        collect_rscale_stats: bool = False,
        ref_outputs_by_call: dict[tuple[str, int, int], torch.Tensor] | None = None,
    ):
        self.llm = llm
        self.moe_layers = moe_layers
        self.mode = mode
        self.top_k_default = top_k_default
        self.chunk_b = chunk_b
        self.fr_kmin = fr_kmin
        self.fr_pthresh = fr_pthresh
        self.adaptive_kmin = adaptive_kmin
        self.tau_ada = tau_ada
        self.theta_wsigma = theta_wsigma
        self.sigma_by_layer = sigma_by_layer or {}
        self.rscale_by_layer = rscale_by_layer or {}
        self.collect_calib_stats = collect_calib_stats
        self.collect_rscale_stats = collect_rscale_stats
        self.ref_outputs_by_call = ref_outputs_by_call if ref_outputs_by_call is not None else {}

        self.current_item: str = ""
        self.call_counts: dict[int, int] = defaultdict(int)
        self.saved_forwards: list[tuple[nn.Module, bool, Any]] = []

        # Telemetry
        self.kept_slots: int = 0
        self.total_slots: int = 0
        self.total_tokens: int = 0
        self.unique_experts_sum: int = 0
        self.num_chunks_total: int = 0
        self.layer_kept_slots: dict[int, int] = defaultdict(int)
        self.layer_tokens: dict[int, int] = defaultdict(int)

        # Calibration accumulators
        self.sigma_ratio_sum: dict[int, float] = defaultdict(float)
        self.sigma_ratio_cnt: dict[int, int] = defaultdict(int)
        self.calib_router_weights: dict[int, list[torch.Tensor]] = defaultdict(list)

        # Closed-form O(d) RScale sufficient stats (FP64 on CPU)
        self.rscale_xy: dict[int, torch.Tensor] = {}
        self.rscale_xx: dict[int, torch.Tensor] = {}

    def start_item(self, name: str) -> None:
        self.current_item = name
        self.call_counts.clear()

    def _transform_weights(self, layer_idx: int, w_2d: torch.Tensor, idx_2d: torch.Tensor) -> torch.Tensor:
        n_tok, k = w_2d.shape
        self.total_tokens += n_tok
        self.layer_tokens[layer_idx] += n_tok

        if self.mode == "native":
            self.kept_slots += n_tok * k
            self.total_slots += n_tok * k
            self.layer_kept_slots[layer_idx] += n_tok * k
            # Track native unique experts per chunk_b
            for s in range(0, n_tok, self.chunk_b):
                sub = idx_2d[s : min(n_tok, s + self.chunk_b)]
                self.unique_experts_sum += int(torch.unique(sub).numel())
                self.num_chunks_total += 1
            return w_2d

        if self.mode in ("freeride_naive", "freeride_decoupled", "freeride_rscale"):
            rmode = "naive_k1" if self.mode == "freeride_naive" else "decoupled_k2"
            new_w, kept, tot, uniq = apply_freeride_k2p75_policy(
                w_2d, idx_2d, self.chunk_b, self.fr_kmin, self.fr_pthresh, renorm_mode=rmode, alpha_exp=0.0
            )
            self.kept_slots += kept
            self.total_slots += tot
            self.layer_kept_slots[layer_idx] += kept
            self.unique_experts_sum += uniq
            self.num_chunks_total += (n_tok + self.chunk_b - 1) // self.chunk_b
            return new_w

        if self.mode == "adamoe":
            new_w, kept, tot = apply_adaptive_k_policy(
                w_2d, "adamoe", self.tau_ada, 1.0, self.adaptive_kmin, renorm_mode="naive_k1"
            )
            self.kept_slots += kept
            self.total_slots += tot
            self.layer_kept_slots[layer_idx] += kept
            return new_w

        if self.mode in ("ours_wsigma", "ours_wsigma_rscale"):
            rmode = "naive_k1" if self.mode == "ours_wsigma" else "decoupled_k2"
            sig = self.sigma_by_layer.get(layer_idx, 1.0)
            new_w, kept, tot = apply_adaptive_k_policy(
                w_2d, "residual_w_sigma", self.theta_wsigma, sig, self.adaptive_kmin, renorm_mode=rmode
            )
            self.kept_slots += kept
            self.total_slots += tot
            self.layer_kept_slots[layer_idx] += kept
            return new_w

        raise ValueError(f"Unknown mode={self.mode}")

    def _post_moe_hook(self, layer_idx: int, x_in: torch.Tensor, y_out: torch.Tensor) -> torch.Tensor:
        pass_idx = self.call_counts[layer_idx]
        self.call_counts[layer_idx] = pass_idx + 1
        key = (self.current_item, layer_idx, pass_idx)

        if self.collect_calib_stats and self.mode == "native":
            # Measure exact layer residual ratio sigma_l = E[||MoE_l(x)|| / (||x|| + eps)]
            xn = x_in.detach().float().reshape(-1, x_in.shape[-1]).norm(dim=-1)
            yn = y_out.detach().float().reshape(-1, y_out.shape[-1]).norm(dim=-1)
            ratios = yn / (xn + 1e-6)
            self.sigma_ratio_sum[layer_idx] += float(ratios.sum().item())
            self.sigma_ratio_cnt[layer_idx] += int(ratios.numel())
            # Save exact native MoE output for closed-form RScale calibration
            self.ref_outputs_by_call[key] = y_out.detach().float().cpu().reshape(-1, y_out.shape[-1])

        if self.collect_rscale_stats and key in self.ref_outputs_by_call:
            yp = y_out.detach().float().cpu().reshape(-1, y_out.shape[-1]).double()
            yf = self.ref_outputs_by_call[key].double()
            if layer_idx not in self.rscale_xy:
                d = yp.shape[-1]
                self.rscale_xy[layer_idx] = torch.zeros(d, dtype=torch.float64)
                self.rscale_xx[layer_idx] = torch.zeros(d, dtype=torch.float64)
            self.rscale_xy[layer_idx] += (yp * yf).sum(dim=0)
            self.rscale_xx[layer_idx] += (yp * yp).sum(dim=0)

        if self.mode in ("freeride_rscale", "ours_wsigma_rscale") and layer_idx in self.rscale_by_layer:
            s_vec = self.rscale_by_layer[layer_idx].to(device=y_out.device, dtype=torch.float32)
            y_out = (y_out.float() * s_vec).to(y_out.dtype)
        return y_out

    def __enter__(self) -> "MoERoutingPolicyContext":
        ctx = self
        for li in self.moe_layers:
            mlp = self.llm.layers[li].mlp
            experts = mlp.experts
            is_fused = hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj")

            had_f = "forward" in mlp.__dict__
            orig_f = mlp.__dict__.get("forward", None)
            cls_f = type(mlp).forward
            self.saved_forwards.append((mlp, had_f, orig_f))

            if is_fused:
                def _mk_fused_mlp(layer_idx: int, base_fn):
                    def _wrapped_mlp(self_mlp, hidden_states, *args, **kwargs):
                        orig_shape = hidden_states.shape
                        x_2d = hidden_states.reshape(-1, orig_shape[-1])
                        gate_out = self_mlp.gate(x_2d)
                        w_2d, idx_2d = _extract_gate_routing(self_mlp, gate_out, ctx.top_k_default)
                        if ctx.collect_calib_stats and ctx.mode == "native":
                            ctx.calib_router_weights[layer_idx].append(w_2d.detach().float().cpu())
                        adj_w = ctx._transform_weights(layer_idx, w_2d, idx_2d)

                        # Call native fused experts (only skipping zeroed-weight slots cleanly!)
                        if ctx.mode == "native":
                            y = self_mlp.experts(x_2d, idx_2d, adj_w).view(orig_shape)
                        else:
                            # Exact masked expert execution (identical math, skipping zeroed weights)
                            final_h = torch.zeros_like(x_2d, dtype=torch.float32)
                            exp_mod = self_mlp.experts
                            num_e = int(getattr(exp_mod, "num_experts", exp_mod.gate_up_proj.shape[0]))
                            active_mask = adj_w > 0
                            masked_idx = torch.where(active_mask, idx_2d, torch.full_like(idx_2d, num_e))
                            expert_mask = F.one_hot(masked_idx, num_classes=num_e + 1).permute(2, 1, 0)
                            expert_hit = torch.greater(expert_mask[:num_e].sum(dim=(-1, -2)), 0).nonzero()
                            for e_t in expert_hit:
                                e_idx = int(e_t[0].item())
                                slot_pos, tok_idx = torch.where(expert_mask[e_idx])
                                cur_x = x_2d[tok_idx]
                                w_gu = exp_mod.gate_up_proj[e_idx].to(cur_x.device, cur_x.dtype)
                                w_dn = exp_mod.down_proj[e_idx].to(cur_x.device, cur_x.dtype)
                                h_mid = _apply_fused_gate(exp_mod, _expert_linear(cur_x, w_gu))
                                h_out = _expert_linear(h_mid, w_dn)
                                h_out = h_out * adj_w[tok_idx, slot_pos, None]
                                final_h.index_add_(0, tok_idx, h_out.to(final_h.dtype))
                            y = final_h.to(hidden_states.dtype).view(orig_shape)

                        y = ctx._post_moe_hook(layer_idx, hidden_states, y)
                        if "qwen" in type(self_mlp).__name__.lower():
                            router_logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
                            return y, router_logits
                        return y
                    return _wrapped_mlp

                mlp.forward = types.MethodType(_mk_fused_mlp(li, orig_f if had_f else cls_f), mlp)
            else:
                def _mk_unfused_mlp(layer_idx: int):
                    def _wrapped_mlp(self_mlp, hidden_states, *args, **kwargs):
                        orig_shape = hidden_states.shape
                        x_2d = hidden_states.reshape(-1, orig_shape[-1])
                        gate_out = self_mlp.gate(x_2d)
                        w_2d, idx_2d = _extract_gate_routing(self_mlp, gate_out, ctx.top_k_default)
                        if ctx.collect_calib_stats and ctx.mode == "native":
                            ctx.calib_router_weights[layer_idx].append(w_2d.detach().float().cpu())
                        adj_w = ctx._transform_weights(layer_idx, w_2d, idx_2d)

                        final_h = torch.zeros_like(x_2d, dtype=torch.float32)
                        num_e = len(self_mlp.experts)
                        active_mask = adj_w > 0
                        masked_idx = torch.where(active_mask, idx_2d, torch.full_like(idx_2d, num_e))
                        expert_mask = F.one_hot(masked_idx, num_classes=num_e + 1).permute(2, 1, 0)
                        expert_hit = torch.greater(expert_mask[:num_e].sum(dim=(-1, -2)), 0).nonzero()
                        for e_t in expert_hit:
                            e_idx = int(e_t[0].item())
                            slot_pos, tok_idx = torch.where(expert_mask[e_idx])
                            cur_x = x_2d[tok_idx]
                            h_out = self_mlp.experts[e_idx](cur_x)
                            h_out = h_out * adj_w[tok_idx, slot_pos, None]
                            final_h.index_add_(0, tok_idx, h_out.to(final_h.dtype))

                        y = final_h.to(hidden_states.dtype).view(orig_shape)
                        y = ctx._post_moe_hook(layer_idx, hidden_states, y)
                        router_logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
                        if "qwen" in type(self_mlp).__name__.lower():
                            return y, router_logits
                        return y
                    return _wrapped_mlp

                mlp.forward = types.MethodType(_mk_unfused_mlp(li), mlp)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        for mod, had_f, orig_f in self.saved_forwards:
            if had_f:
                mod.forward = orig_f
            elif "forward" in mod.__dict__:
                del mod.__dict__["forward"]
        self.saved_forwards.clear()
        return False

    def mean_keff(self) -> float:
        return self.kept_slots / max(1, self.total_tokens)

    def mean_unique_experts_per_chunk(self) -> float:
        return self.unique_experts_sum / max(1, self.num_chunks_total) if self.num_chunks_total else 0.0

    def compute_sigma_by_layer(self) -> dict[int, float]:
        return {
            li: self.sigma_ratio_sum[li] / max(1, self.sigma_ratio_cnt[li])
            for li in self.moe_layers
        }

    def solve_rscale_by_layer(self, ridge: float) -> dict[int, torch.Tensor]:
        """Closed-form O(d) ridge-shrunk per-channel RScale:
             beta_l = sum_c(xy_c) / sum_c(xx_c)          (optimal scalar prior)
             s_{l,c} = (xy_c + lambda * beta_l) / (xx_c + lambda)
        """
        rscale: dict[int, torch.Tensor] = {}
        for li in self.moe_layers:
            if li not in self.rscale_xy:
                continue
            xy = self.rscale_xy[li]
            xx = self.rscale_xx[li]
            beta = float(xy.sum().item() / max(1e-12, xx.sum().item()))
            lam = ridge * float(xx.mean().item() + 1e-8)
            s_vec = (xy + lam * beta) / (xx + lam).clamp_min(1e-12)
            s_vec = s_vec.clamp(0.50, 1.80).float()
            rscale[li] = s_vec
        return rscale


# ------------------------------------------------------------------------------
# 6. Binary-Search Calibration for Exact Iso-k_eff (AdaMoE vs w_j * sigma_l)
# ------------------------------------------------------------------------------
def calibrate_iso_keff_thresholds(
    calib_router_weights: dict[int, list[torch.Tensor]],
    sigma_by_layer: dict[int, float],
    target_keff: float,
    k_min: int,
) -> tuple[float, float, dict[str, float]]:
    """Binary-search tau_ada (AdaMoE) and theta_wsigma (OUR w_j * sigma_l) to match exact target_keff."""
    # Concatenate per-layer sorted weights on CPU
    sorted_by_layer: dict[int, torch.Tensor] = {}
    for li, tensors in calib_router_weights.items():
        w_all = torch.cat(tensors, dim=0)
        sorted_by_layer[li] = torch.sort(w_all, dim=-1, descending=True).values

    def eval_keff_adamoe(tau: float) -> float:
        kept, toks = 0, 0
        for w_s in sorted_by_layer.values():
            csum = torch.cumsum(w_s, dim=-1)
            keep = (csum - w_s) < tau
            keep[:, : min(k_min, w_s.shape[-1])] = True
            kept += int(keep.sum().item())
            toks += int(w_s.shape[0])
        return kept / max(1, toks)

    def eval_keff_wsigma(theta: float) -> float:
        kept, toks = 0, 0
        for li, w_s in sorted_by_layer.items():
            imp = w_s * float(sigma_by_layer[li])
            keep = imp >= theta
            keep[:, : min(k_min, w_s.shape[-1])] = True
            kept += int(keep.sum().item())
            toks += int(w_s.shape[0])
        return kept / max(1, toks)

    # Binary search tau_ada in [0.0, 1.0] (monotonically increasing keff)
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if eval_keff_adamoe(mid) < target_keff:
            lo = mid
        else:
            hi = mid
    tau_ada = 0.5 * (lo + hi)
    keff_ada_cal = eval_keff_adamoe(tau_ada)

    # Binary search theta_wsigma in [0.0, max_imp] (monotonically DECREASING keff!)
    max_imp = max(float((w_s * sigma_by_layer[li]).max().item()) for li, w_s in sorted_by_layer.items())
    lo, hi = 0.0, max_imp
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if eval_keff_wsigma(mid) > target_keff:
            lo = mid
        else:
            hi = mid
    theta_wsigma = 0.5 * (lo + hi)
    keff_ours_cal = eval_keff_wsigma(theta_wsigma)

    info = {
        "tau_ada": round(tau_ada, 6),
        "theta_wsigma": round(theta_wsigma, 6),
        "calib_keff_adamoe": round(keff_ada_cal, 4),
        "calib_keff_wsigma": round(keff_ours_cal, 4),
    }
    print(f"[Calib Iso-k_eff={target_keff}] {json.dumps(info)}", flush=True)
    return tau_ada, theta_wsigma, info


# ------------------------------------------------------------------------------
# 7. Held-Out Evaluation Runner
# ------------------------------------------------------------------------------
@torch.no_grad()
def run_eval_arm(
    arm_label: str,
    mode: str,
    model: nn.Module,
    llm: nn.Module,
    moe_layers: list[int],
    encoded_eval: list[dict[str, Any]],
    top_k_default: int,
    args: argparse.Namespace,
    oracle_logits: dict[str, torch.Tensor],
    sigma_by_layer: dict[int, float] | None = None,
    rscale_by_layer: dict[int, torch.Tensor] | None = None,
    tau_ada: float = 0.85,
    theta_wsigma: float = 0.02,
) -> dict[str, Any]:
    t0 = time.time()
    nll_sum, kl_sum, n_tok = 0.0, 0.0, 0
    domain_kl_sum: dict[str, float] = defaultdict(float)
    domain_tok: dict[str, int] = defaultdict(int)
    needle_top1_match = 0
    needle_top1_tot = 0

    with MoERoutingPolicyContext(
        llm=llm,
        moe_layers=moe_layers,
        mode=mode,
        top_k_default=top_k_default,
        chunk_b=args.chunk_b,
        fr_kmin=args.fr_kmin,
        fr_pthresh=args.fr_pthresh,
        adaptive_kmin=args.adaptive_kmin,
        tau_ada=tau_ada,
        theta_wsigma=theta_wsigma,
        sigma_by_layer=sigma_by_layer,
        rscale_by_layer=rscale_by_layer,
    ) as ctx:
        for it in encoded_eval:
            name = it["name"]
            domain = it["domain"]
            ids = it["ids"]
            p_len = it["p_len"]
            ctx.start_item(name)

            out = model(input_ids=ids, use_cache=False)
            lg = out.logits[:, p_len - 1 : -1, :].float().cpu()
            tgt = ids[:, p_len:].cpu()
            c_tok = int(tgt.numel())

            if mode == "native":
                oracle_logits[name] = lg

            nll_i = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum").item()
            nll_sum += nll_i
            n_tok += c_tok

            if mode != "native":
                ref_lg = oracle_logits[name]
                p_ref = F.softmax(ref_lg, dim=-1).clamp_min(1e-12)
                log_p_ref = F.log_softmax(ref_lg, dim=-1)
                log_p_q = F.log_softmax(lg, dim=-1)
                kl_i = float((p_ref * (log_p_ref - log_p_q)).sum(dim=-1).sum().item())
                kl_sum += kl_i
                domain_kl_sum[domain] += kl_i
                domain_tok[domain] += c_tok

                if domain == "needle":
                    pred_q = lg.argmax(dim=-1)
                    pred_r = ref_lg.argmax(dim=-1)
                    needle_top1_match += int((pred_q == pred_r).sum().item())
                    needle_top1_tot += c_tok
            del out, lg

        keff = ctx.mean_keff()
        uniq_chunk = ctx.mean_unique_experts_per_chunk()

    dt = time.time() - t0
    kl_mean = kl_sum / max(1, n_tok) if mode != "native" else 0.0
    return {
        "arm": arm_label,
        "mode": mode,
        "k_eff": round(keff, 4),
        "unique_experts_per_B8": round(uniq_chunk, 2),
        "kl_mean": round(kl_mean, 6),
        "kl_math": round(domain_kl_sum["math"] / max(1, domain_tok["math"]), 6) if domain_tok["math"] else 0.0,
        "kl_code": round(domain_kl_sum["code"] / max(1, domain_tok["code"]), 6) if domain_tok["code"] else 0.0,
        "kl_needle": round(domain_kl_sum["needle"] / max(1, domain_tok["needle"]), 6) if domain_tok["needle"] else 0.0,
        "needle_top1_match_pct": round(100.0 * needle_top1_match / max(1, needle_top1_tot), 2) if needle_top1_tot else 100.0,
        "nll": round(nll_sum / max(1, n_tok), 5),
        "ppl": round(math.exp(min(20.0, nll_sum / max(1, n_tok))), 4),
        "elapsed_s": round(dt, 2),
    }


def main() -> None:
    args = parse_args()
    t_all = time.time()
    torch.manual_seed(args.seed)

    print("=" * 88, flush=True)
    print("EXP-030: RESIDUAL-ADAPTIVE-K + K1K2-RSCALE KILL-TEST (PATCH 0091 RESCUE + B=1 SPARK)", flush=True)
    print("=" * 88, flush=True)

    tok, model, llm = load_model_and_tokenizer(args.model, args.device_map)
    device = get_input_device(model)
    moe_layers = discover_moe_layers(llm)
    if not moe_layers:
        raise RuntimeError(f"No MoE layers discovered in {args.model}")

    cfg = getattr(llm, "config", getattr(model, "config", None))
    num_experts = int(getattr(cfg, "num_local_experts", getattr(cfg, "num_experts", getattr(cfg, "n_routed_experts", 128))))
    top_k = int(getattr(cfg, "num_experts_per_tok", 8))
    hidden_dim = int(getattr(cfg, "hidden_size", 2304))

    def _encode_list(items: list[tuple[str, str, str, str]]) -> list[dict[str, Any]]:
        out_list = []
        for name, domain, prompt, comp in items:
            p_ids = tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids
            full_ids = tok(prompt + comp, return_tensors="pt", add_special_tokens=True).input_ids
            out_list.append({"name": name, "domain": domain, "ids": full_ids.to(device), "p_len": int(p_ids.shape[1])})
        return out_list

    encoded_calib = _encode_list(CALIB_ITEMS)
    encoded_eval = _encode_list(EVAL_ITEMS)
    print(
        f"[Setup] model={args.model} | MoE layers={len(moe_layers)} | E={num_experts}, top_k={top_k}, H={hidden_dim} | "
        f"calib={len(encoded_calib)} | eval={len(encoded_eval)} (MATH+Code+Needle)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 0: 1-Pass Calibration on Disjoint Split (sigma_l + Native Refs)
    # ------------------------------------------------------------------
    print("\n[Calib] Running 1-pass calibration for sigma_l & native MoE references ...", flush=True)
    calib_ref_outs: dict[tuple[str, int, int], torch.Tensor] = {}
    with torch.no_grad(), MoERoutingPolicyContext(
        llm=llm,
        moe_layers=moe_layers,
        mode="native",
        top_k_default=top_k,
        chunk_b=args.chunk_b,
        collect_calib_stats=True,
        ref_outputs_by_call=calib_ref_outs,
    ) as cal_ctx:
        for it in encoded_calib:
            cal_ctx.start_item(it["name"])
            _ = model(input_ids=it["ids"], use_cache=False)
        sigma_by_layer = cal_ctx.compute_sigma_by_layer()
        calib_router_weights = cal_ctx.calib_router_weights

    sigma_bytes = len(moe_layers) * 4  # FP32 scalar per layer (96 B on 24L, 192 B on 48L!)
    rscale_bytes_per_layer = hidden_dim * 2  # BF16 O(d) vector per layer
    sig_vals = [sigma_by_layer[li] for li in moe_layers]
    print(
        f"[Calib] sigma_l calibrated ({sigma_bytes} B metadata!) | "
        f"min={min(sig_vals):.4f}, median={sorted(sig_vals)[len(sig_vals)//2]:.4f}, max={max(sig_vals):.4f} "
        f"(spread={max(sig_vals)/max(1e-6, min(sig_vals)):.2f}x)",
        flush=True,
    )

    # 1-pass closed-form O(d) RScale calibration for Part 1 (k2/p75 decoupled)
    print("[Calib] Fitting 1-pass closed-form O(d) RScale for Part 1 (k2/p75 decoupled) ...", flush=True)
    with torch.no_grad(), MoERoutingPolicyContext(
        llm=llm,
        moe_layers=moe_layers,
        mode="freeride_decoupled",
        top_k_default=top_k,
        chunk_b=args.chunk_b,
        fr_kmin=args.fr_kmin,
        fr_pthresh=args.fr_pthresh,
        collect_rscale_stats=True,
        ref_outputs_by_call=calib_ref_outs,
    ) as rsc_p1_ctx:
        for it in encoded_calib:
            rsc_p1_ctx.start_item(it["name"])
            _ = model(input_ids=it["ids"], use_cache=False)
        rscale_part1 = rsc_p1_ctx.solve_rscale_by_layer(args.rscale_ridge)

    # Binary search exact iso-k_eff = 5.5 thresholds for Part 2
    tau_ada, theta_wsigma, iso_cal_info = calibrate_iso_keff_thresholds(
        calib_router_weights, sigma_by_layer, args.target_keff, args.adaptive_kmin
    )

    # 1-pass closed-form O(d) RScale calibration for Part 2 (ours w_j * sigma_l decoupled)
    print("[Calib] Fitting 1-pass closed-form O(d) RScale for Part 2 (w_j * sigma_l) ...", flush=True)
    with torch.no_grad(), MoERoutingPolicyContext(
        llm=llm,
        moe_layers=moe_layers,
        mode="ours_wsigma_rscale",
        top_k_default=top_k,
        adaptive_kmin=args.adaptive_kmin,
        theta_wsigma=theta_wsigma,
        sigma_by_layer=sigma_by_layer,
        rscale_by_layer={},  # identity during calibration capture
        collect_rscale_stats=True,
        ref_outputs_by_call=calib_ref_outs,
    ) as rsc_p2_ctx:
        for it in encoded_calib:
            rsc_p2_ctx.start_item(it["name"])
            _ = model(input_ids=it["ids"], use_cache=False)
        rscale_part2 = rsc_p2_ctx.solve_rscale_by_layer(args.rscale_ridge)

    # Free calibration reference tensors before eval
    calib_ref_outs.clear()
    calib_router_weights.clear()
    gc.collect()

    # ------------------------------------------------------------------
    # PART 1: Patch 0091 `k2/p75` Rescue (B=8 Verify Chunks)
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("PART 1: LIVE PATCH 0091 `k2/p75` RESCUE (B=8 VERIFY CHUNKS)")
    print("=" * 88, flush=True)

    oracle_logits: dict[str, torch.Tensor] = {}
    p1_results: dict[str, dict[str, Any]] = {}
    p1_specs = [
        ("Native top-8 (BF16 Oracle)", "native", None),
        ("Live EXP-010 k2/p75 + Naive k1 Renorm", "freeride_naive", None),
        ("EXP-010 k2/p75 + Decoupled k2 Only", "freeride_decoupled", None),
        ("OUR EXP-010 k2/p75 + Decoupled k2 + O(d) RScale", "freeride_rscale", rscale_part1),
    ]
    for label, mode, rsc in p1_specs:
        res = run_eval_arm(
            arm_label=label,
            mode=mode,
            model=model,
            llm=llm,
            moe_layers=moe_layers,
            encoded_eval=encoded_eval,
            top_k_default=top_k,
            args=args,
            oracle_logits=oracle_logits,
            rscale_by_layer=rsc,
        )
        p1_results[mode] = res
        print(
            f"  {label:<48} | k_eff={res['k_eff']:.2f} | U(B=8)={res['unique_experts_per_B8']:5.2f} | "
            f"KL={res['kl_mean']:.6f} (needle={res['kl_needle']:.5f}, match={res['needle_top1_match_pct']:5.1f}%) | "
            f"PPL={res['ppl']:.3f}",
            flush=True,
        )

    kl_p1_naive = p1_results["freeride_naive"]["kl_mean"]
    kl_p1_dec = p1_results["freeride_decoupled"]["kl_mean"]
    kl_p1_ours = p1_results["freeride_rscale"]["kl_mean"]
    p1_kl_cut_dec_pct = (1.0 - kl_p1_dec / max(1e-12, kl_p1_naive)) * 100.0
    p1_kl_cut_ours_pct = (1.0 - kl_p1_ours / max(1e-12, kl_p1_naive)) * 100.0
    p1_needle_cut_pct = (
        1.0 - p1_results["freeride_rscale"]["kl_needle"] / max(1e-12, p1_results["freeride_naive"]["kl_needle"])
    ) * 100.0
    part1_pass = bool(p1_kl_cut_ours_pct >= 40.0)

    # ------------------------------------------------------------------
    # PART 2: B=1 Adaptive-K Head-to-Head vs AdaMoE (Iso-k_eff = 5.5)
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print(f"PART 2: B=1 ADAPTIVE-K HEAD-TO-HEAD vs AdaMoE (TARGET ISO-k_eff = {args.target_keff:.2f})")
    print("=" * 88, flush=True)

    p2_results: dict[str, dict[str, Any]] = {}
    p2_specs = [
        ("Uniform AdaMoE (p_cum >= tau, naive renorm)", "adamoe", None),
        ("OUR Residual-Adaptive-K (w_j*sigma_l, naive renorm)", "ours_wsigma", None),
        ("OUR Residual-Adaptive-K (w_j*sigma_l + k2 + RScale)", "ours_wsigma_rscale", rscale_part2),
    ]
    for label, mode, rsc in p2_specs:
        res = run_eval_arm(
            arm_label=label,
            mode=mode,
            model=model,
            llm=llm,
            moe_layers=moe_layers,
            encoded_eval=encoded_eval,
            top_k_default=top_k,
            args=args,
            oracle_logits=oracle_logits,
            sigma_by_layer=sigma_by_layer,
            rscale_by_layer=rsc,
            tau_ada=tau_ada,
            theta_wsigma=theta_wsigma,
        )
        p2_results[mode] = res
        print(
            f"  {label:<52} | k_eff={res['k_eff']:.3f} | KL={res['kl_mean']:.6f} "
            f"(math={res['kl_math']:.5f}, code={res['kl_code']:.5f}, needle={res['kl_needle']:.5f}) | "
            f"PPL={res['ppl']:.3f}",
            flush=True,
        )

    kl_ada = p2_results["adamoe"]["kl_mean"]
    kl_ws_pure = p2_results["ours_wsigma"]["kl_mean"]
    kl_ws_full = p2_results["ours_wsigma_rscale"]["kl_mean"]
    p2_cut_pure_pct = (1.0 - kl_ws_pure / max(1e-12, kl_ada)) * 100.0
    p2_cut_full_pct = (1.0 - kl_ws_full / max(1e-12, kl_ada)) * 100.0
    part2_pass = bool(p2_cut_full_pct >= 25.0)
    exp030_pass = bool(part1_pass and part2_pass)

    # Clean Summary Tables
    print("\n" + "=" * 104)
    print("EXP-030 SUMMARY VERDICT")
    print("=" * 104)
    print(
        f"Part 1 (Patch 0091 k2/p75 Rescue): Naive KL={kl_p1_naive:.6f} -> Decoupled={kl_p1_dec:.6f} ({p1_kl_cut_dec_pct:+.1f}%) "
        f"-> Decoupled+RScale={kl_p1_ours:.6f} ({p1_kl_cut_ours_pct:+.1f}% overall, {p1_needle_cut_pct:+.1f}% needle) | "
        f"Gate >=40%: {'PASS' if part1_pass else 'FAIL'}"
    )
    print(
        f"Part 2 (B=1 Iso-k_eff~5.5 vs AdaMoE): AdaMoE KL={kl_ada:.6f} (k={p2_results['adamoe']['k_eff']:.3f}) -> "
        f"w_j*sigma_l pure={kl_ws_pure:.6f} ({p2_cut_pure_pct:+.1f}%, k={p2_results['ours_wsigma']['k_eff']:.3f}) -> "
        f"w_j*sigma_l+k2+RScale={kl_ws_full:.6f} ({p2_cut_full_pct:+.1f}%, k={p2_results['ours_wsigma_rscale']['k_eff']:.3f}) | "
        f"Gate >=25%: {'PASS' if part2_pass else 'FAIL'}"
    )
    print(f"OVERALL EXP030_PASS = {exp030_pass}", flush=True)

    verdict = {
        "experiment": "EXP-030_RESIDUAL_ADAPTIVE_K_K1K2_RSCALE",
        "model": args.model,
        "num_moe_layers": len(moe_layers),
        "num_experts": num_experts,
        "top_k": top_k,
        "metadata_bytes": {
            "sigma_l_bytes": sigma_bytes,
            "rscale_bf16_total_bytes": len(moe_layers) * rscale_bytes_per_layer,
        },
        "sigma_by_layer": {str(li): round(sigma_by_layer[li], 5) for li in moe_layers},
        "iso_keff_calibration": iso_cal_info,
        "part1_k2p75_rescue": {
            "arms": p1_results,
            "kl_cut_decoupled_only_pct": round(p1_kl_cut_dec_pct, 2),
            "kl_cut_decoupled_rscale_pct": round(p1_kl_cut_ours_pct, 2),
            "needle_kl_cut_pct": round(p1_needle_cut_pct, 2),
            "gate_pct": 40.0,
            "PART1_PASS": part1_pass,
        },
        "part2_adaptive_k_vs_adamoe": {
            "arms": p2_results,
            "kl_cut_pure_wsigma_pct": round(p2_cut_pure_pct, 2),
            "kl_cut_wsigma_k2_rscale_pct": round(p2_cut_full_pct, 2),
            "gate_pct": 25.0,
            "PART2_PASS": part2_pass,
        },
        "EXP030_PASS": exp030_pass,
        "total_elapsed_s": round(time.time() - t_all, 2),
    }

    print("\nEXP030_RESULT_JSON=" + json.dumps(verdict, indent=2), flush=True)

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(verdict, f, indent=2)


if __name__ == "__main__":
    main()
