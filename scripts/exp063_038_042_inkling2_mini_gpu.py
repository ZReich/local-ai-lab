#!/usr/bin/env python3
"""
Real-Weights sm_120 GPU Kill-Tests on thinkingmachines/Inkling-2-Mini (BF16):
  1. EXP-063 (H-Mend Tail-Layer Activation-Weighted Cholesky-SVD r=16 FP8 vs Unweighted SVD)
  2. EXP-038 (SLOT 0.09 ms Test-Time L2 Prompt Delta)
  3. EXP-042-Learned (Tiny Learned ||MoE(x)||_2 Predictor for Middle-Layer MoE Prefill Skip)

Runs on 1x 96 GiB RTX PRO 6000 Blackwell (sm_120, 300 W) inside vllm/vllm-openai:nightly.
Zero private IPs or paths; reproducible on any >=70 GiB CUDA GPU.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from collections import defaultdict
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


# ---------------------------------------------------------------------------
# Model Loading & Exact WHT128 + 2-bit Lloyd-Max Helpers
# ---------------------------------------------------------------------------

LLOYD_2B = (-1.51041761, -0.45278004, 0.45278004, 1.51041761)


def get_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def rht_quant_2bit(w: torch.Tensor, H: torch.Tensor, seed: int, group_size: int = 128) -> torch.Tensor:
    """Block-128 orthogonal Walsh-Hadamard + 2-bit Gaussian Lloyd-Max quantization."""
    dev = w.device
    wf = w.float()
    rows, cols = wf.shape
    b = H.shape[0]
    g_cpu = torch.Generator(device="cpu").manual_seed(seed & 0x7FFFFFFF)
    sr = (torch.randint(0, 2, (rows,), generator=g_cpu).float() * 2.0 - 1.0).to(dev)
    sc = (torch.randint(0, 2, (cols,), generator=g_cpu).float() * 2.0 - 1.0).to(dev)

    # Forward RHT along columns & rows (pad if needed)
    pr = (b - (rows % b)) % b
    pc = (b - (cols % b)) % b
    x = wf * sr[:, None] * sc[None, :]
    if pr or pc:
        x = F.pad(x, (0, pc, 0, pr))
    R, C = x.shape
    x = torch.matmul(x.view(R, C // b, b), H.T).view(R, C)
    x = torch.matmul(H, x.view(R // b, b, C)).view(R, C)

    # 2-bit Lloyd-Max per group_size
    flat = x.reshape(-1, group_size)
    std = flat.std(dim=-1, keepdim=True).clamp_min(1e-8)
    zn = flat / std
    cents = torch.tensor(LLOYD_2B, dtype=torch.float32, device=dev)
    idx = (zn.unsqueeze(-1) - cents).abs().argmin(dim=-1)
    q = (cents[idx] * std).view(R, C)

    # Inverse RHT
    q = torch.matmul(H.T, q.view(R // b, b, C)).view(R, C)
    q = torch.matmul(q.view(R, C // b, b), H).view(R, C)
    if pr or pc:
        q = q[:rows, :cols]
    q = q * sr[:, None] * sc[None, :]
    return q.to(w.dtype)


def quant_fp8_sim(t: torch.Tensor) -> torch.Tensor:
    """Round-trip through real FP8 E4M3 on Blackwell (or simulated if unsupported)."""
    if hasattr(torch, "float8_e4m3fn"):
        amax = t.float().abs().amax().clamp_min(1e-8)
        scale = 448.0 / amax
        q = (t.float() * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return (q.float() / scale).to(t.dtype)
    return t


def load_inkling_mini(model_id: str) -> tuple[Any, nn.Module, nn.Module]:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] {gpu_name} ({gpu_gib:.1f} GiB)", flush=True)
    kw = dict(device_map={"": "cuda:0"}, low_cpu_mem_usage=True, trust_remote_code=True)
    model = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel):
        try:
            model = cls.from_pretrained(model_id, dtype=torch.bfloat16, **kw)
            print(f"[Load] {model_id} via {cls.__name__} (BF16 on cuda:0)", flush=True)
            break
        except TypeError:
            model = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kw)
            print(f"[Load] {model_id} via {cls.__name__} (torch_dtype=BF16)", flush=True)
            break
        except Exception:
            continue
    assert model is not None
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    inner = getattr(model, "model", model)
    llm = getattr(inner, "language_model", inner)
    return tok, model, llm


# ---------------------------------------------------------------------------
# Disjoint Calibration & Held-Out Eval Corpora (Math + Code + Reasoning)
# ---------------------------------------------------------------------------

CALIB_TEXTS = [
    "Problem: Compute sum_{k=1}^{20} k^2. Solution: Using n(n+1)(2n+1)/6 = 20*21*41/6 = 2870. Therefore the sum is 2870.",
    "Problem: Solve 3x + 7 == 1 (mod 11). Solution: 3x == -6 == 5 (mod 11). Since 3*4=12==1, x == 20 == 9 (mod 11).",
    "```python\ndef merge_sort(a):\n    if len(a) <= 1: return a\n    m = len(a) // 2\n    L, R = merge_sort(a[:m]), merge_sort(a[m:])\n    out, i, j = [], 0, 0\n    while i < len(L) and j < len(R):\n        if L[i] <= R[j]: out.append(L[i]); i += 1\n        else: out.append(R[j]); j += 1\n    return out + L[i:] + R[j:]\n```",
    "```python\nimport heapq\ndef dijkstra(g, s):\n    dist = {s: 0}\n    pq = [(0, s)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 10**18): continue\n        for v, w in g.get(u, ()):\n            if d + w < dist.get(v, 10**18):\n                dist[v] = d + w\n                heapq.heappush(pq, (d + w, v))\n    return dist\n```",
    "In a Mixture-of-Experts transformer, each token selects top-k routed experts via a gating network. Balancing active memory bandwidth across PCIe Gen5 and GDDR7 requires fusing small elementwise ops and minimizing synchronization barriers.",
    "Problem: How many subsets of {1..8} have size 3? Solution: C(8,3) = 8*7*6/6 = 56. If element 1 must be included, we pick 2 from 7 giving C(7,2) = 21.",
    "```python\nclass UnionFind:\n    def __init__(self, n):\n        self.p = list(range(n))\n        self.r = [0] * n\n    def find(self, x):\n        while self.p[x] != x:\n            self.p[x] = self.p[self.p[x]]\n            x = self.p[x]\n        return x\n    def union(self, a, b):\n        ra, rb = self.find(a), self.find(b)\n        if ra == rb: return False\n        if self.r[ra] < self.r[rb]: ra, rb = rb, ra\n        self.p[rb] = ra\n        if self.r[ra] == self.r[rb]: self.r[ra] += 1\n        return True\n```",
    "Problem: A fair 6-sided die is rolled twice. Probability that sum >= 10: outcomes (4,6),(5,5),(5,6),(6,4),(6,5),(6,6) give 6/36 = 1/6.",
]

EVAL_ITEMS = [
    (
        "math_mod",
        "Problem: Find the remainder when 7^2026 is divided by 100.\nSolution:",
        " Since 7^4 = 2401 == 1 (mod 100), we write 2026 = 4 * 506 + 2, so 7^2026 == 7^2 = 49 (mod 100).",
    ),
    (
        "math_poly",
        "Problem: Real numbers x, y satisfy x + y = 10 and x^2 + y^2 = 58. Compute x^3 + y^3.\nSolution:",
        " From (x + y)^2 = x^2 + 2xy + y^2 we get xy = 21, hence x^3 + y^3 = (x + y)(x^2 - xy + y^2) = 10 * 37 = 370.",
    ),
    (
        "code_lru",
        "Implement an O(1) LRU cache in Python:\n```python\n",
        "from collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.od = OrderedDict()\n    def get(self, k):\n        if k not in self.od: return -1\n        self.od.move_to_end(k)\n        return self.od[k]\n    def put(self, k, v):\n        self.od[k] = v\n        self.od.move_to_end(k)\n        if len(self.od) > self.cap: self.od.popitem(last=False)\n```",
    ),
    (
        "code_bsearch",
        "Write binary search on a sorted list in Python:\n```python\n",
        "def bsearch(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target: return mid\n        if nums[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1\n```",
    ),
    (
        "code_topo",
        "Write Kahn's topological sort with a min-heap in Python:\n```python\n",
        "import heapq\ndef lex_topo(n, edges):\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in set(edges):\n        adj[u].append(v); indeg[v] += 1\n    h = [i for i in range(n) if indeg[i] == 0]\n    heapq.heapify(h)\n    out = []\n    while h:\n        u = heapq.heappop(h); out.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0: heapq.heappush(h, v)\n    return out if len(out) == n else []\n```",
    ),
    (
        "math_geom",
        "Problem: A triangle has sides 13, 14, 15. Compute area and inradius.\nSolution:",
        " Semiperimeter s = 21. By Heron's formula Area = sqrt(21*8*7*6) = 84, and inradius r = Area / s = 84 / 21 = 4.",
    ),
]


def eval_logits_metrics(
    model: nn.Module,
    tok: Any,
    items: list[tuple[str, str, str]],
    oracle_logits: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    dev = torch.device("cuda:0")
    out_logits: dict[str, torch.Tensor] = {}
    nll_sum, tok_cnt = 0.0, 0
    kl_sum, top1_ok, kl_cnt = 0.0, 0, 0

    with torch.no_grad():
        for name, prompt, cont in items:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            full_ids = tok.encode(prompt + cont, add_special_tokens=True)
            inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=inp, use_cache=False).logits[0].float()
            start = max(1, len(p_ids))
            pred = logits[start - 1 : -1]  # (T, V)
            tgt = inp[0, start:]
            nll_sum += float(F.cross_entropy(pred, tgt, reduction="sum").item())
            tok_cnt += int(tgt.numel())

            if oracle_logits is None:
                out_logits[name] = pred.cpu()
            else:
                ref = oracle_logits[name].to(dev)
                p_ref = F.softmax(ref, dim=-1)
                log_p_ref = F.log_softmax(ref, dim=-1)
                log_p_cur = F.log_softmax(pred, dim=-1)
                kl = (p_ref * (log_p_ref - log_p_cur)).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                top1_ok += int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                kl_cnt += int(kl.numel())

    ppl = math.exp(nll_sum / max(1, tok_cnt))
    metrics = {
        "nll": nll_sum / max(1, tok_cnt),
        "ppl": ppl,
        "kl": (kl_sum / max(1, kl_cnt)) if oracle_logits is not None else 0.0,
        "top1": (top1_ok / max(1, kl_cnt)) if oracle_logits is not None else 1.0,
    }
    return metrics, out_logits


# ---------------------------------------------------------------------------
# TEST 1: EXP-063 (H-Mend Tail-Layer Activation-Weighted Cholesky-SVD r=16 FP8)
# ---------------------------------------------------------------------------

def run_exp063_hmend(model: nn.Module, llm: nn.Module, tok: Any, oracle_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ TEST 1: EXP-063 (H-MEND TAIL-6 REAL WEIGHTS) ================", flush=True)
    dev = torch.device("cuda:0")
    n_layers = len(llm.layers)
    tail_layers = list(range(max(0, n_layers - 6), n_layers))
    # Verify which tail layers have MoE experts
    moe_tail = [li for li in tail_layers if hasattr(llm.layers[li].mlp, "experts")]
    print(f"[EXP-063] Target tail MoE layers: {moe_tail}", flush=True)

    # Step 1: Collect real per-expert intermediate SwiGLU inputs x_e (before down_proj) on CALIB_TEXTS
    cov_sum: dict[tuple[int, int], torch.Tensor] = {}
    cov_cnt: dict[tuple[int, int], int] = defaultdict(int)
    hooks = []

    def make_hook(li: int, mlp: nn.Module):
        experts = mlp.experts
        is_fused = hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj")

        def pre_hook(_mod, args):
            # Capture router + intermediate activations cleanly
            return None

        # Hook mlp forward output? Easier: inspect experts directly if ModuleList or monkey-patch experts.forward!
        return is_fused

    # Check fused vs unfused
    sample_exp = llm.layers[moe_tail[0]].mlp.experts
    is_fused = hasattr(sample_exp, "gate_up_proj") and hasattr(sample_exp, "down_proj")
    print(f"[EXP-063] Expert storage format: {'fused 3D tensor' if is_fused else 'ModuleList'}", flush=True)

    # Collect per-expert SwiGLU inputs by wrapping experts.forward during calibration
    orig_forwards = {}
    for li in moe_tail:
        exp_mod = llm.layers[li].mlp.experts
        orig_forwards[li] = exp_mod.forward

        if is_fused:
            def make_cal_fwd(layer_i: int, mod: nn.Module, orig_f):
                def cal_fwd(hidden_states, top_k_index, top_k_weights):
                    with torch.no_grad():
                        hs = hidden_states.reshape(-1, hidden_states.shape[-1])
                        idx = top_k_index.reshape(-1, top_k_index.shape[-1])
                        unique_e = torch.unique(idx).tolist()
                        for e in unique_e:
                            tok_mask = (idx == e).any(dim=-1)
                            x_in = hs[tok_mask]
                            if x_in.shape[0] == 0:
                                continue
                            w_gu = mod.gate_up_proj[e]  # (2*F, H) or (H, 2*F)
                            if w_gu.shape[1] == x_in.shape[-1]:
                                gu = F.linear(x_in, w_gu)
                            else:
                                gu = x_in @ w_gu
                            g, u = gu.chunk(2, dim=-1)
                            mid = (F.silu(g) * u).float()  # (n_e, F)
                            c = mid.T @ mid  # (F, F)
                            key = (layer_i, int(e))
                            if key not in cov_sum:
                                cov_sum[key] = c.cpu()
                            else:
                                cov_sum[key] += c.cpu()
                            cov_cnt[key] += int(mid.shape[0])
                    return orig_f(hidden_states, top_k_index, top_k_weights)
                return cal_fwd
            exp_mod.forward = make_cal_fwd(li, exp_mod, orig_forwards[li])
        else:
            # ModuleList: hook each down_proj pre-input!
            for e_i, e_mod in enumerate(exp_mod):
                def _mk(layer_i: int, exp_i: int):
                    def _h(_m, inp):
                        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                        if x.shape[0] == 0:
                            return
                        key = (layer_i, exp_i)
                        c = (x.T @ x).cpu()
                        if key not in cov_sum:
                            cov_sum[key] = c
                        else:
                            cov_sum[key] += c
                        cov_cnt[key] += int(x.shape[0])
                    return _h
                hooks.append(e_mod.down_proj.register_forward_pre_hook(_mk(li, e_i)))

    with torch.no_grad():
        for txt in CALIB_TEXTS:
            ids = torch.tensor([tok.encode(txt, add_special_tokens=True)], dtype=torch.long, device=dev)
            model(input_ids=ids, use_cache=False)

    # Restore calibration hooks
    for li, orig_f in orig_forwards.items():
        llm.layers[li].mlp.experts.forward = orig_f
    for h in hooks:
        h.remove()

    print(f"[EXP-063] Collected real SwiGLU covariances for {len(cov_cnt)} (layer, expert) pairs", flush=True)

    # Step 2: Quantize tail down_proj weights to 2.0b WHT128 & build 3 arms (Base 2b, Unweighted SVD r=16 FP8, H-Mend r=16 FP8)
    H128 = get_hadamard(128, dev)
    rank = 16

    # Save originals & precompute 2-bit base + patches ONLY for active experts (or all experts in tail)
    orig_down: dict[int, Any] = {}
    q2_down: dict[int, Any] = {}
    usvd_down: dict[int, Any] = {}
    hmend_down: dict[int, Any] = {}

    t0_build = time.perf_counter()
    n_patched_hmend = 0
    n_skipped_cold = 0

    for li in moe_tail:
        exp_mod = llm.layers[li].mlp.experts
        if is_fused:
            W_all = exp_mod.down_proj.data.clone()  # (E, H, F) or (E, F, H)
            orig_down[li] = W_all.cpu()
            Q_base = W_all.clone()
            Q_usvd = W_all.clone()
            Q_hmend = W_all.clone()
            E = W_all.shape[0]
            # Detect orientation: down_proj maps F -> H; check shape
            # If shape is (E, H, F) -> out_dim = shape[1], in_dim = shape[2]
            in_dim = next(iter(cov_sum.values())).shape[0]
            transposed = (W_all.shape[1] == in_dim)  # (E, F, H)
            for e in range(E):
                w = W_all[e].T if transposed else W_all[e]  # (H, F)
                wq = rht_quant_2bit(w, H128, seed=li * 10007 + e * 37 + 3, group_size=128)
                dw = (w - wq).float()  # (H, F)

                # Arm B: Unweighted SVD r=16 (FP8)
                U_u, S_u, Vh_u = torch.linalg.svd(dw, full_matrices=False)
                Au = quant_fp8_sim(U_u[:, :rank] * S_u[:rank].sqrt())
                Bu = quant_fp8_sim(S_u[:rank].sqrt()[:, None] * Vh_u[:rank, :])
                w_usvd = (wq.float() + Au @ Bu).to(w.dtype)

                # Arm C: H-Mend Cholesky-SVD r=16 (FP8) with adaptive shrinkage & N_cal >= 16 rule
                key = (li, e)
                ncal = cov_cnt.get(key, 0)
                if ncal >= 16:
                    C = (cov_sum[key].to(dev) / float(ncal))
                    tr_avg = float(torch.trace(C).item()) / float(C.shape[0])
                    gamma = max(0.02, 32.0 / float(ncal))
                    C_reg = C + (gamma * max(tr_avg, 1e-8)) * torch.eye(C.shape[0], device=dev)
                    L = torch.linalg.cholesky(C_reg)  # C_reg = L @ L.T
                    M = dw @ L  # (H, F)
                    Um, Sm, Vhm = torch.linalg.svd(M, full_matrices=False)
                    # Want V_patch = Vhm[:r] @ L^{-1} => L^T @ X = Vhm[:r]^T => X = L^{-T} Vhm[:r]^T => X^T = Vhm[:r] L^{-1}
                    Vt_linv = torch.linalg.solve_triangular(L.T, Vhm[:rank, :].T, upper=True).T  # (r, F)
                    Ah = quant_fp8_sim(Um[:, :rank] * Sm[:rank].sqrt())
                    Bh = quant_fp8_sim(Sm[:rank].sqrt()[:, None] * Vt_linv)
                    w_hmend = (wq.float() + Ah @ Bh).to(w.dtype)
                    n_patched_hmend += 1
                else:
                    w_hmend = wq
                    n_skipped_cold += 1

                Q_base[e] = wq.T if transposed else wq
                Q_usvd[e] = w_usvd.T if transposed else w_usvd
                Q_hmend[e] = w_hmend.T if transposed else w_hmend

            q2_down[li] = Q_base.cpu()
            usvd_down[li] = Q_usvd.cpu()
            hmend_down[li] = Q_hmend.cpu()
        else:
            orig_down[li] = [em.down_proj.weight.data.cpu().clone() for em in exp_mod]
            qb_l, qu_l, qh_l = [], [], []
            for e, em in enumerate(exp_mod):
                w = em.down_proj.weight.data
                wq = rht_quant_2bit(w, H128, seed=li * 10007 + e * 37 + 3, group_size=128)
                dw = (w - wq).float()
                U_u, S_u, Vh_u = torch.linalg.svd(dw, full_matrices=False)
                Au = quant_fp8_sim(U_u[:, :rank] * S_u[:rank].sqrt())
                Bu = quant_fp8_sim(S_u[:rank].sqrt()[:, None] * Vh_u[:rank, :])
                w_usvd = (wq.float() + Au @ Bu).to(w.dtype)

                key = (li, e)
                ncal = cov_cnt.get(key, 0)
                if ncal >= 16:
                    C = cov_sum[key].to(dev) / float(ncal)
                    tr_avg = float(torch.trace(C).item()) / float(C.shape[0])
                    gamma = max(0.02, 32.0 / float(ncal))
                    C_reg = C + (gamma * max(tr_avg, 1e-8)) * torch.eye(C.shape[0], device=dev)
                    L = torch.linalg.cholesky(C_reg)
                    M = dw @ L
                    Um, Sm, Vhm = torch.linalg.svd(M, full_matrices=False)
                    Vt_linv = torch.linalg.solve_triangular(L.T, Vhm[:rank, :].T, upper=True).T
                    Ah = quant_fp8_sim(Um[:, :rank] * Sm[:rank].sqrt())
                    Bh = quant_fp8_sim(Sm[:rank].sqrt()[:, None] * Vt_linv)
                    w_hmend = (wq.float() + Ah @ Bh).to(w.dtype)
                    n_patched_hmend += 1
                else:
                    w_hmend = wq
                    n_skipped_cold += 1
                qb_l.append(wq.cpu())
                qu_l.append(w_usvd.cpu())
                qh_l.append(w_hmend.cpu())
            q2_down[li] = qb_l
            usvd_down[li] = qu_l
            hmend_down[li] = qh_l

    print(
        f"[EXP-063] Built 2b RHT + SVD + H-Mend in {time.perf_counter()-t0_build:.1f}s "
        f"(patched={n_patched_hmend}, cold_skipped={n_skipped_cold})",
        flush=True,
    )

    def apply_weights(store: dict[int, Any]) -> None:
        for li in moe_tail:
            exp_mod = llm.layers[li].mlp.experts
            if is_fused:
                exp_mod.down_proj.data.copy_(store[li].to(dev))
            else:
                for e, em in enumerate(exp_mod):
                    em.down_proj.weight.data.copy_(store[li][e].to(dev))

    apply_weights(q2_down)
    m_base, _ = eval_logits_metrics(model, tok, EVAL_ITEMS, oracle_logits)
    apply_weights(usvd_down)
    m_usvd, _ = eval_logits_metrics(model, tok, EVAL_ITEMS, oracle_logits)
    apply_weights(hmend_down)
    m_hmend, _ = eval_logits_metrics(model, tok, EVAL_ITEMS, oracle_logits)

    # Restore exact BF16 weights!
    apply_weights(orig_down)
    del orig_down, q2_down, usvd_down, hmend_down, cov_sum
    gc.collect()
    torch.cuda.empty_cache()

    kl_cut_vs_base = (1.0 - m_hmend["kl"] / max(1e-9, m_base["kl"])) * 100.0
    kl_cut_vs_usvd = (1.0 - m_hmend["kl"] / max(1e-9, m_usvd["kl"])) * 100.0
    print(f"  Base 2.0b WHT128   : PPL={m_base['ppl']:.4f} | KL={m_base['kl']:.5f} | Top1={m_base['top1']*100:.2f}%", flush=True)
    print(f"  Unweighted SVD r=16: PPL={m_usvd['ppl']:.4f} | KL={m_usvd['kl']:.5f} | Top1={m_usvd['top1']*100:.2f}%", flush=True)
    print(
        f"  EXP-063 H-Mend r=16: PPL={m_hmend['ppl']:.4f} | KL={m_hmend['kl']:.5f} | Top1={m_hmend['top1']*100:.2f}% "
        f"| KL vs Base: -{kl_cut_vs_base:.1f}% | KL vs USVD: -{kl_cut_vs_usvd:.1f}%",
        flush=True,
    )
    return {
        "tail_layers": moe_tail,
        "patched": n_patched_hmend,
        "cold_skipped": n_skipped_cold,
        "base_2b": m_base,
        "usvd_r16": m_usvd,
        "hmend_r16": m_hmend,
        "kl_cut_vs_base_pct": round(kl_cut_vs_base, 2),
        "kl_cut_vs_usvd_pct": round(kl_cut_vs_usvd, 2),
    }


# ---------------------------------------------------------------------------
# TEST 2: EXP-038 (SLOT L2-Resident Test-Time Prompt Delta, 0 Weight Edits)
# ---------------------------------------------------------------------------

def run_exp038_slot(model: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n================ TEST 2: EXP-038 (SLOT TEST-TIME PROMPT DELTA) ================", flush=True)
    dev = torch.device("cuda:0")
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "language_model"):
        lm_head = model.language_model.lm_head
    assert lm_head is not None, "Could not locate lm_head"

    base_nlls, slot_nlls, adapt_ms_list = [], [], []
    # Capture last hidden state before lm_head cleanly
    captured: list[torch.Tensor] = []

    def _cap_hook(_m, inp):
        captured.clear()
        captured.append(inp[0].detach())

    h_handle = lm_head.register_forward_pre_hook(_cap_hook)
    try:
        for name, prompt, cont in EVAL_ITEMS:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            full_ids = tok.encode(prompt + cont, add_special_tokens=True)
            inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
            with torch.no_grad():
                _ = model(input_ids=inp, use_cache=False)
                h_full = captured[0][0]  # (L, H)
            L_p = len(p_ids)
            h_prompt = h_full[:L_p]  # (L_p, H)
            tgt_prompt = inp[0, 1:L_p]
            h_eval = h_full[L_p - 1 : -1]
            tgt_eval = inp[0, L_p:]

            with torch.no_grad():
                base_logits = lm_head(h_eval).float()
                base_nll = float(F.cross_entropy(base_logits, tgt_eval).item())

            # SLOT adaptation: optimize single vector delta in R^H (zero weight edits!) for 5 steps on prompt NLL
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            delta = torch.zeros((1, h_full.shape[-1]), dtype=torch.float32, device=dev, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=0.05)
            for _ in range(5):
                opt.zero_grad(set_to_none=True)
                hp_adj = (h_prompt[:-1].float() + delta).to(lm_head.weight.dtype)
                lp = lm_head(hp_adj).float()
                loss = F.cross_entropy(lp, tgt_prompt) + 0.1 * delta.pow(2).mean()
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            with torch.no_grad():
                he_adj = (h_eval.float() + delta).to(lm_head.weight.dtype)
                slot_logits = lm_head(he_adj).float()
                slot_nll = float(F.cross_entropy(slot_logits, tgt_eval).item())

            base_nlls.append(base_nll)
            slot_nlls.append(slot_nll)
            adapt_ms_list.append(dt_ms)
            print(
                f"  {name:14s} | Base NLL={base_nll:.4f} -> SLOT NLL={slot_nll:.4f} "
                f"(delta={slot_nll-base_nll:+.4f}) | adapt={dt_ms:.2f} ms",
                flush=True,
            )
    finally:
        h_handle.remove()

    b_avg = sum(base_nlls) / len(base_nlls)
    s_avg = sum(slot_nlls) / len(slot_nlls)
    t_avg = sum(adapt_ms_list) / len(adapt_ms_list)
    print(
        f"EXP-038 SUMMARY: Base NLL={b_avg:.4f} (PPL {math.exp(b_avg):.3f}) -> "
        f"SLOT NLL={s_avg:.4f} (PPL {math.exp(s_avg):.3f}) | delta={s_avg-b_avg:+.4f} nats | mean adapt={t_avg:.2f} ms",
        flush=True,
    )
    return {
        "base_nll": round(b_avg, 5),
        "slot_nll": round(s_avg, 5),
        "delta_nats": round(s_avg - b_avg, 5),
        "mean_adapt_ms": round(t_avg, 2),
    }


# ---------------------------------------------------------------------------
# TEST 3: EXP-042-Learned (Tiny Learned ||MoE(x)||_2 Predictor for Prefill Skip)
# ---------------------------------------------------------------------------

def run_exp042_learned(model: nn.Module, llm: nn.Module, tok: Any, oracle_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ TEST 3: EXP-042-LEARNED (TINY ||MoE(x)||_2 PROBE) ================", flush=True)
    dev = torch.device("cuda:0")
    mid_layers = [8, 10, 12, 14]
    mid_layers = [li for li in mid_layers if li < len(llm.layers) and hasattr(llm.layers[li], "mlp")]
    print(f"[EXP-042-L] Target middle layers: {mid_layers}", flush=True)

    # Collect (h_in, ||mlp(h_in)||_2) on CALIB_TEXTS
    train_x: dict[int, list[torch.Tensor]] = defaultdict(list)
    train_y: dict[int, list[torch.Tensor]] = defaultdict(list)
    hooks = []

    def _mk_col(li: int):
        def _h(_m, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            y_t = out[0] if isinstance(out, tuple) else out
            y = y_t.detach().float().reshape(-1, y_t.shape[-1]).norm(dim=-1)
            train_x[li].append(x.cpu())
            train_y[li].append(y.cpu())
        return _h

    for li in mid_layers:
        hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_col(li)))
    with torch.no_grad():
        for txt in CALIB_TEXTS:
            ids = torch.tensor([tok.encode(txt, add_special_tokens=True)], dtype=torch.long, device=dev)
            model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()

    # Train tiny 2-layer probe H -> 64 -> 1 per middle layer (predicting log ||MoE(x)||_2)
    probes: dict[int, nn.Module] = {}
    for li in mid_layers:
        X = torch.cat(train_x[li], dim=0).to(dev)
        Y = torch.cat(train_y[li], dim=0).to(dev).clamp_min(1e-6).log()
        H_dim = X.shape[-1]
        probe = nn.Sequential(nn.Linear(H_dim, 64), nn.SiLU(), nn.Linear(64, 1)).to(dev)
        opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-2)
        for _ in range(150):
            opt.zero_grad(set_to_none=True)
            pred = probe(X).squeeze(-1)
            loss = F.mse_loss(pred, Y)
            loss.backward()
            opt.step()
        probe.eval()
        probes[li] = probe

    # Evaluate skip modes (30% & 40% skip on prompt/prefill tokens) comparing Random vs ZeroShot ||h|| vs Learned Probe vs Oracle
    def eval_skip_mode(mode: str, skip_frac: float) -> dict[str, float]:
        skip_hooks = []

        def _mk_skip(li: int):
            def _h(_m, inp, out):
                x = inp[0]
                is_tup = isinstance(out, tuple)
                y = out[0] if is_tup else out
                B, T, H_d = y.shape
                k_skip = int(T * skip_frac)
                if k_skip <= 0:
                    return out
                if mode == "random":
                    g = torch.Generator(device="cpu").manual_seed(42 + li * 100 + T)
                    score = torch.rand((B, T), generator=g).to(y.device)
                elif mode == "zeroshot_norm":
                    score = x.float().norm(dim=-1)
                elif mode == "learned_probe":
                    with torch.no_grad():
                        score = probes[li](x.float()).squeeze(-1)
                elif mode == "oracle":
                    score = y.float().norm(dim=-1)
                else:
                    raise ValueError(mode)
                # Keep token 0 (BOS sink) always!
                score[:, 0] = 1e9
                _, drop_idx = torch.topk(score, k=k_skip, dim=-1, largest=False)
                mask = torch.ones((B, T, 1), dtype=y.dtype, device=y.device)
                mask.scatter_(1, drop_idx.unsqueeze(-1), 0.0)
                y_new = y * mask
                return (y_new,) + out[1:] if is_tup else y_new
            return _h

        for li in mid_layers:
            skip_hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_skip(li)))
        try:
            m, _ = eval_logits_metrics(model, tok, EVAL_ITEMS, oracle_logits)
        finally:
            for h in skip_hooks:
                h.remove()
        return m

    summary = {}
    for sf in (0.30, 0.40):
        print(f"  --- Skip fraction = {int(sf*100)}% across layers {mid_layers} ---", flush=True)
        sf_res = {}
        for mode in ("random", "zeroshot_norm", "learned_probe", "oracle"):
            m = eval_skip_mode(mode, sf)
            sf_res[mode] = m
            print(f"    {mode:15s} | PPL={m['ppl']:.4f} | KL={m['kl']:.5f} | Top1={m['top1']*100:.2f}%", flush=True)
        summary[f"skip_{int(sf*100)}"] = sf_res
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--json-out", default="/tmp/exp063_038_042_results.json")
    args = ap.parse_args()

    tok, model, llm = load_inkling_mini(args.model)
    m_oracle, oracle_logits = eval_logits_metrics(model, tok, EVAL_ITEMS, None)
    print(f"[Oracle BF16] NLL={m_oracle['nll']:.4f} | PPL={m_oracle['ppl']:.4f}", flush=True)

    r63 = run_exp063_hmend(model, llm, tok, oracle_logits)
    r38 = run_exp038_slot(model, tok)
    r42 = run_exp042_learned(model, llm, tok, oracle_logits)

    res = {"oracle": m_oracle, "exp063_hmend": r63, "exp038_slot": r38, "exp042_learned": r42}
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\n[DONE] Saved JSON to {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
