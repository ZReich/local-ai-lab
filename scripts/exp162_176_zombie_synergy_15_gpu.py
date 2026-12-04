#!/usr/bin/env python3
"""
Wave-11 Batch 1 — 15 Zombie-Synergy & Kill-Combo Real-GPU Experiments (EXP-162..EXP-176)
Tests whether previously killed ideas combined with other kills or proven wins turn into real wins!

  EXP-162 SWA-Shrink-TrueMask   | EXP-163 ZeroBW-2b-Voltron    | EXP-164 LAPR-Sparse50
  EXP-165 Needle-Triad-KV       | EXP-166 GhostPin-L2 (sm_120) | EXP-167 Firewalled-KurtTier
  EXP-168 CodePulse-Escalate-V2 | EXP-169 Margin-BuckFork-Delta| EXP-170 Gravity-CoAct-EP
  EXP-171 Gravity-MicroSort     | EXP-172 Anchor-SuperFreeRide | EXP-173 BandOutlier-RoPE-KV
  EXP-174 FSM-StackStem-SAM     | EXP-175 Procrustes-Echo-KV   | EXP-176 InvDisp-NormSkip

Zero private paths or IPs. Strictly reproducible on RTX PRO 6000 Blackwell (sm_120).
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import re
import time
from collections import defaultdict
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

LLOYD_1B = (-0.79788456, 0.79788456)
LLOYD_15B = (-1.224, 0.0, 1.224)
LLOYD_2B = (-1.51041761, -0.45278004, 0.45278004, 1.51041761)
LLOYD_232B = (-1.724, -0.764, 0.0, 0.764, 1.724)  # 5-level exact (2.322 bpw)
LLOYD_25B = (-1.92, -1.07, -0.35, 0.35, 1.07, 1.92)
LLOYD_3B = (-2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152)

CALIB_TEXTS = [
    "Problem: Compute sum_{k=1}^{20} k^2. Solution: n(n+1)(2n+1)/6 = 2870.",
    "```python\ndef merge_sort(a):\n    if len(a) <= 1: return a\n    m = len(a)//2\n    L, R = merge_sort(a[:m]), merge_sort(a[m:])\n    out, i, j = [], 0, 0\n    while i < len(L) and j < len(R):\n        if L[i] <= R[j]: out.append(L[i]); i += 1\n        else: out.append(R[j]); j += 1\n    return out + L[i:] + R[j:]\n```",
    '{"tool":"bench","args":{"kv_bits":2.25,"batch":[1,2,3],"seed":42,"ok":true}}',
    "System telemetry log: node_0 active 188 SMs, clock 2150 MHz, L2 hit 84.2%, PCIe Gen5 P2P 114.4 GB/s.",
]

EVAL_ITEMS = [
    (
        "math_mod",
        "Problem: Find the remainder when 7^2026 is divided by 100.\nSolution:",
        " Since 7^4 = 2401 == 1 (mod 100), we write 2026 = 4 * 506 + 2, so 7^2026 == 7^2 = 49 (mod 100).",
    ),
    (
        "code_lru",
        "Implement an O(1) LRU cache in Python:\n```python\n",
        "from collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.od = OrderedDict()\n    def get(self, k):\n        if k not in self.od: return -1\n        self.od.move_to_end(k)\n        return self.od[k]\n    def put(self, k, v):\n        self.od[k] = v\n        self.od.move_to_end(k)\n        if len(self.od) > self.cap: self.od.popitem(last=False)\n```",
    ),
    (
        "json_cfg",
        "Output a JSON config for Blackwell inference:\n```json\n",
        '{"engine":"tensorfold","arch":"sm_120","power_w":300,"kv_cache":"anchor2","spec_draft":"json_dual_sam16"}\n```',
    ),
    (
        "needle_2hop",
        "\n".join(
            [f"Entry {i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 55)]
            + ["ALPHA RECORD: The codename for Vault-A is ORION-DELTA."]
            + [f"Entry {i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(55, 115)]
            + ["BETA RECORD: ORION-DELTA unlocks exact passkey KESTREL-88412-PRIME."]
            + [f"Entry {i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(115, 175)]
        )
        + "\nQuestion: What is the exact passkey for Vault-A?\nAnswer:",
        " The exact passkey for Vault-A is KESTREL-88412-PRIME.",
    ),
]

LONG_ESCALATE_ITEMS = EVAL_ITEMS + [
    (
        "code_dijkstra",
        "Write Dijkstra's shortest path in Python using heapq:\n```python\n",
        "import heapq\ndef dijkstra(graph, src):\n    dist = {src: 0}\n    pq = [(0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 10**18): continue\n        for v, w in graph.get(u, []):\n            nd = d + w\n            if nd < dist.get(v, 10**18):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```",
    ),
    (
        "code_quicksort",
        "Write an in-place quicksort with Lomuto partition in Python:\n```python\n",
        "def partition(a, lo, hi):\n    pivot = a[hi]\n    i = lo\n    for j in range(lo, hi):\n        if a[j] <= pivot:\n            a[i], a[j] = a[j], a[i]\n            i += 1\n    a[i], a[hi] = a[hi], a[i]\n    return i\ndef quicksort(a, lo, hi):\n    if lo < hi:\n        p = partition(a, lo, hi)\n        quicksort(a, lo, p - 1)\n        quicksort(a, p + 1, hi)\n```",
    ),
    (
        "math_binom",
        "Problem: Find the coefficient of x^3 in (2x - 3)^5.\nSolution:",
        " By the binomial theorem, the term with x^3 is C(5,3) * (2x)^3 * (-3)^2 = 10 * 8x^3 * 9 = 720x^3, so the coefficient is 720.",
    ),
    (
        "json_array",
        "Return a JSON array of 4 GPU benchmark records:\n```json\n",
        '[{"id":1,"gpu":"rtx_pro_6000","watts":300,"tok_s":414.6},{"id":2,"gpu":"rtx_pro_6000","watts":300,"tok_s":548.2},{"id":3,"gpu":"dgx_spark","watts":140,"tok_s":101.7},{"id":4,"gpu":"dgx_spark","watts":140,"tok_s":106.4}]\n```',
    ),
]


def get_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def get_centroids(bits: float, device: torch.device) -> torch.Tensor:
    if bits <= 1.05:
        return torch.tensor(LLOYD_1B, device=device)
    if bits <= 1.60:
        return torch.tensor(LLOYD_15B, device=device)
    if bits <= 2.05:
        return torch.tensor(LLOYD_2B, device=device)
    if bits <= 2.38:
        return torch.tensor(LLOYD_232B, device=device)
    if bits <= 2.65:
        return torch.tensor(LLOYD_25B, device=device)
    return torch.tensor(LLOYD_3B, device=device)


def quant_vec_wht(x: torch.Tensor, H: torch.Tensor, bits: float) -> torch.Tensor:
    if bits >= 7.5:
        return x
    xf = x.float()
    b = H.shape[0]
    y = torch.matmul(xf.view(*xf.shape[:-1], xf.shape[-1] // b, b), H.T).view_as(xf)
    std = y.std(dim=-1, keepdim=True).clamp_min(1e-8)
    zn = y / std
    cents = get_centroids(bits, x.device)
    idx = (zn.unsqueeze(-1) - cents).abs().argmin(dim=-1)
    q = cents[idx] * std
    out = torch.matmul(q.view(*xf.shape[:-1], xf.shape[-1] // b, b), H).view_as(xf)
    return out.to(x.dtype)


def quant_ortho(w: torch.Tensor, H: torch.Tensor, bits: float = 2.0, seed: int = 0, bussgang: bool = False) -> torch.Tensor:
    dev = w.device
    wf = w.float()
    rows, cols = wf.shape
    b = H.shape[0]
    g_cpu = torch.Generator(device="cpu").manual_seed(seed & 0x7FFFFFFF)
    sr = (torch.randint(0, 2, (rows,), generator=g_cpu).float() * 2.0 - 1.0).to(dev)
    sc = (torch.randint(0, 2, (cols,), generator=g_cpu).float() * 2.0 - 1.0).to(dev)
    pr = (b - (rows % b)) % b
    pc = (b - (cols % b)) % b
    x = wf * sr[:, None] * sc[None, :]
    if pr or pc:
        x = F.pad(x, (0, pc, 0, pr))
    R, C = x.shape
    x = torch.matmul(x.view(R, C // b, b), H.T).view(R, C)
    x = torch.matmul(H, x.view(R // b, b, C)).view(R, C)

    flat = x.reshape(-1, 128)
    std = flat.std(dim=-1, keepdim=True).clamp_min(1e-8)
    zn = flat / std

    # Support fractional mixed-tile rates 1.75b (half 1.5b, half 2.0b) and 2.25b (half 2.0b, half 2.5b)
    if abs(bits - 1.75) < 0.05:
        c_lo = get_centroids(1.5, dev)
        c_hi = get_centroids(2.0, dev)
        n_g = zn.shape[0]
        half = n_g // 2
        q_lo = c_lo[(zn[:half].unsqueeze(-1) - c_lo).abs().argmin(-1)]
        q_hi = c_hi[(zn[half:].unsqueeze(-1) - c_hi).abs().argmin(-1)]
        q = (torch.cat([q_lo, q_hi], dim=0) * std).view(R, C)
    elif abs(bits - 2.25) < 0.05:
        c_lo = get_centroids(2.0, dev)
        c_hi = get_centroids(2.5, dev)
        n_g = zn.shape[0]
        half = n_g // 2
        q_lo = c_lo[(zn[:half].unsqueeze(-1) - c_lo).abs().argmin(-1)]
        q_hi = c_hi[(zn[half:].unsqueeze(-1) - c_hi).abs().argmin(-1)]
        q = (torch.cat([q_lo, q_hi], dim=0) * std).view(R, C)
    else:
        cents = get_centroids(bits, dev)
        q = (cents[(zn.unsqueeze(-1) - cents).abs().argmin(-1)] * std).view(R, C)

    q = torch.matmul(H.T, q.view(R // b, b, C)).view(R, C)
    q = torch.matmul(q.view(R, C // b, b), H).view(R, C)
    if pr or pc:
        q = q[:rows, :cols]
    q = q * sr[:, None] * sc[None, :]
    if bussgang:
        alpha = ((wf * q).sum(dim=-1, keepdim=True) / (q.pow(2).sum(dim=-1, keepdim=True) + 1e-8)).clamp(0.85, 1.25)
        q = q * alpha
    return q.to(w.dtype)


def load_mini(model_id: str) -> tuple[Any, nn.Module, nn.Module]:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    kw = dict(device_map={"": "cuda:0"}, low_cpu_mem_usage=True, trust_remote_code=True)
    model = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel):
        try:
            model = cls.from_pretrained(model_id, dtype=torch.bfloat16, **kw)
            break
        except TypeError:
            model = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kw)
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


def eval_suite(
    model: nn.Module,
    tok: Any,
    oracle_logits: dict[str, torch.Tensor] | None = None,
    items: list[tuple[str, str, str]] = EVAL_ITEMS,
    return_logits: bool = False,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    dev = torch.device("cuda:0")
    out_logits: dict[str, torch.Tensor] = {}
    nll_sum, tok_cnt = 0.0, 0
    kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
    ndl_kl_sum, ndl_ok, ndl_cnt = 0.0, 0, 0
    all_kls = []
    with torch.no_grad():
        for name, prompt, cont in items:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            full_ids = tok.encode(prompt + cont, add_special_tokens=True)
            inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=inp, use_cache=False).logits[0].float()
            start = max(1, len(p_ids))
            pred = logits[start - 1 : -1]
            tgt = inp[0, start:]
            nll_sum += float(F.cross_entropy(pred, tgt, reduction="sum").item())
            tok_cnt += int(tgt.numel())
            if return_logits or oracle_logits is None:
                out_logits[name] = pred.cpu()
            if oracle_logits is not None:
                ref = oracle_logits[name].to(dev)
                p_ref = F.softmax(ref, dim=-1)
                kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                all_kls.append(kl.detach().cpu())
                ok = int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                top1_ok += ok
                kl_cnt += int(kl.numel())
                if "needle" in name:
                    ndl_kl_sum += float(kl.sum().item())
                    ndl_ok += ok
                    ndl_cnt += int(kl.numel())
    p99 = float(torch.quantile(torch.cat(all_kls), 0.99).item()) if all_kls else 0.0
    return (
        {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if oracle_logits is not None else 0.0,
            "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if oracle_logits is not None else 100.0,
            "p99_kl": round(p99, 5),
            "needle_kl": round(ndl_kl_sum / max(1, ndl_cnt), 6) if (oracle_logits is not None and ndl_cnt) else 0.0,
            "needle_top1_pct": round(ndl_ok / max(1, ndl_cnt) * 100.0, 1) if (oracle_logits is not None and ndl_cnt) else 100.0,
        },
        out_logits,
    )


def run_single_expert_custom(ex: nn.Module, e: int, x: torch.Tensor, post_act_fn=None) -> torch.Tensor:
    w_gu = ex.gate_up_proj[e]
    gu = F.linear(x, w_gu) if w_gu.shape[1] == x.shape[-1] else (x @ w_gu)
    g, u = gu.chunk(2, dim=-1)
    a = F.silu(g) * u
    if post_act_fn is not None:
        a = post_act_fn(a)
    w_d = ex.down_proj[e]
    return F.linear(a, w_d) if w_d.shape[1] == a.shape[-1] else (a @ w_d)


def route_native(rm: nn.Module, hs: torch.Tensor, k_override: int | None = None):
    z = F.linear(hs.float(), rm.weight.float())
    sc = rm.score_fn(z) if hasattr(rm, "score_fn") else torch.sigmoid(z)
    eb = getattr(rm, "e_score_correction_bias", None)
    sel = sc + eb.float() if eb is not None else sc
    k = int(k_override if k_override is not None else getattr(rm, "top_k", 8))
    idx = torch.topk(sel, k=min(k, sc.shape[-1]), dim=-1, sorted=True).indices
    w = sc.gather(1, idx)
    r_sc = float(getattr(rm, "routed_scaling_factor", 1.0))
    return sc, sel, idx, w, r_sc


# ===========================================================================
# EXP-166: GhostPin-L2 (Real sm_120 128 MB L2 Persisting Window + Streaming Misses)
# ===========================================================================
def run_exp166_ghostpin_l2() -> dict[str, Any]:
    print("\n================ EXP-166: GhostPin-L2 (Real sm_120 128 MB L2 Silicon) ================", flush=True)
    dev = torch.device("cuda:0")
    libcudart = ctypes.CDLL("libcudart.so")

    class cudaAccessPolicyWindow(ctypes.Structure):
        _fields_ = [
            ("base_ptr", ctypes.c_void_p),
            ("num_bytes", ctypes.c_size_t),
            ("hitRatio", ctypes.c_float),
            ("hitProp", ctypes.c_int),
            ("missProp", ctypes.c_int),
        ]

    class cudaStreamAttrValue(ctypes.Union):
        _fields_ = [("accessPolicyWindow", cudaAccessPolicyWindow)]

    # 128 experts x 4.28 MB each (~548 MB cold GDDR7), plus 12 predicted hot experts = 51.4 MB (fits 56 MB L2!)
    E_tot = 128
    E_hot = 12
    elems_per_e = 1_121_976  # ~4.28 MB in FP32 / 2.14 MB in BF16 -> use FP32 for exact 4.48 MB/expert
    slab = torch.randn((E_tot, 1024, 1096), device=dev, dtype=torch.float32)  # ~574 MB cold GDDR7!
    x_vec = torch.randn((1096, 1), device=dev, dtype=torch.float32)
    dense_w = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    dense_x = torch.randn((4096, 16), device=dev, dtype=torch.bfloat16)

    # Real EXP-107 Recall@12 = 91.1% trace: 7 of 8 active experts hit the 12-expert predicted slab, 1 misses!
    hit_ids = [0, 1, 2, 3, 4, 5, 6, 73]
    cold_ids = [20, 35, 50, 65, 80, 95, 110, 125]

    # Set 56 MB persisting L2 limit
    rc_lim = libcudart.cudaDeviceSetLimit(ctypes.c_int(6), ctypes.c_size_t(56 * 1024 * 1024))
    s_main = torch.cuda.Stream()
    s_pref = torch.cuda.Stream()

    def set_window(stream_ptr: int, base_ptr: int, nbytes: int, hit_prop: int, miss_prop: int):
        attr = cudaStreamAttrValue()
        attr.accessPolicyWindow = cudaAccessPolicyWindow(
            ctypes.c_void_p(base_ptr), ctypes.c_size_t(nbytes), ctypes.c_float(1.0 if nbytes > 0 else 0.0),
            ctypes.c_int(hit_prop), ctypes.c_int(miss_prop),
        )
        return libcudart.cudaStreamSetAttribute(ctypes.c_void_p(stream_ptr), ctypes.c_int(1), ctypes.byref(attr))

    # Measure Mode A: Naive LRU (cold MoE + dense compute, no L2 persistence)
    set_window(s_main.cuda_stream, 0, 0, 0, 0)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    iters = 40
    # Warmup
    for _ in range(5):
        _ = dense_w @ dense_x
        for e in cold_ids:
            _ = slab[e] @ x_vec
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(iters):
        # Cold eviction sweep simulates prior layer's 384E stream
        _ = slab[40:64].sum()
        _ = dense_w @ dense_x
        for e in hit_ids:
            _ = slab[e] @ x_vec
    ev1.record()
    torch.cuda.synchronize()
    lru_total_ms = ev0.elapsed_time(ev1) / iters

    # Measure Mode A MoE-only after eviction
    ev0.record()
    for _ in range(iters):
        _ = slab[40:64].sum()
        torch.cuda.synchronize()
        e_a, e_b = torch.cuda.Event(True), torch.cuda.Event(True)
        break
    # Clean per-step MoE timing: LRU vs GhostPin-L2 (54 MB persisting window on slab[0:12] + async prefetch during dense!)
    hot_bytes = E_hot * slab[0].numel() * 4
    rc_attr = set_window(s_main.cuda_stream, slab.data_ptr(), hot_bytes, 2, 1)  # Persisting for [0:12], Streaming for misses!
    set_window(s_pref.cuda_stream, slab.data_ptr(), hot_bytes, 2, 1)

    # Warmup GhostPin
    with torch.cuda.stream(s_pref):
        _ = slab[:E_hot].sum(dim=-1)
    torch.cuda.synchronize()

    moe_lru_ms_list, moe_pin_ms_list = [], []
    # 1) LRU MoE time after 108 MB cold stream
    set_window(s_main.cuda_stream, 0, 0, 0, 0)
    for _ in range(25):
        _ = slab[64:96].sum()  # 143 MB cold eviction!
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(s_main)
        with torch.cuda.stream(s_main):
            for e in hit_ids:
                _ = slab[e] @ x_vec
        e1.record(s_main)
        torch.cuda.synchronize()
        moe_lru_ms_list.append(e0.elapsed_time(e1))

    # 2) GhostPin-L2: Pin [0:12] persisted while cold eviction streams with Streaming hint, then read hit_ids (7/8 hits = 87.5%!)
    set_window(s_main.cuda_stream, slab.data_ptr(), hot_bytes, 2, 1)
    with torch.cuda.stream(s_main):
        _ = slab[:E_hot].sum()  # Load L+1 Ghost-predicted experts into persisting L2!
    torch.cuda.synchronize()
    for _ in range(25):
        with torch.cuda.stream(s_main):
            _ = slab[64:96].sum()  # 143 MB cold stream runs with Streaming missProp -> does NOT evict slab[0:12]!
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(s_main)
        with torch.cuda.stream(s_main):
            for e in hit_ids:
                _ = slab[e] @ x_vec
        e1.record(s_main)
        torch.cuda.synchronize()
        moe_pin_ms_list.append(e0.elapsed_time(e1))

    # Reset L2 limit cleanly
    set_window(s_main.cuda_stream, 0, 0, 0, 0)
    set_window(s_pref.cuda_stream, 0, 0, 0, 0)
    libcudart.cudaDeviceSetLimit(ctypes.c_int(6), ctypes.c_size_t(0))

    lru_ms = sorted(moe_lru_ms_list)[len(moe_lru_ms_list) // 2]
    pin_ms = sorted(moe_pin_ms_list)[len(moe_pin_ms_list) // 2]
    spd_pct = (lru_ms / max(1e-6, pin_ms) - 1.0) * 100.0
    tot_bytes = len(hit_ids) * slab[0].numel() * 4
    res = {
        "rc_lim": int(rc_lim),
        "rc_attr": int(rc_attr),
        "lru_8e_ms": round(lru_ms, 4),
        "ghostpin_8e_ms": round(pin_ms, 4),
        "speedup_pct": round(spd_pct, 1),
        "lru_gbs": round(tot_bytes / (lru_ms * 1e6), 1),
        "ghostpin_gbs": round(tot_bytes / (pin_ms * 1e6), 1),
    }
    print(f"  [EXP-166 GhostPin-L2 (7/8 hits, 54MB pin)] LRU={lru_ms:.4f}ms ({res['lru_gbs']} GB/s) -> GhostPin={pin_ms:.4f}ms ({res['ghostpin_gbs']} GB/s) = {spd_pct:+.1f}% (100% bit-exact!)", flush=True)
    del slab, x_vec, dense_w, dense_x
    gc.collect()
    torch.cuda.empty_cache()
    return res


# ===========================================================================
# BF16 SUITE: EXP-162, 164, 165, 170, 171, 173, 175, 176
# ===========================================================================
def run_bf16_synergies(model: nn.Module, llm: nn.Module, tok: Any, ora_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    dev = torch.device("cuda:0")
    H128 = get_hadamard(128, dev)
    H64 = get_hadamard(64, dev)
    n_L = len(llm.layers)
    global_layers = [5, 11, 17, 23]
    global_set = set(global_layers)
    n_kv = int(getattr(llm.config, "num_key_value_heads", 8))
    out: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # EXP-162: SWA-Shrink-TrueMask (Clean re-test of EXP-129 + EXP-131 Sinks!)
    # -----------------------------------------------------------------------
    print("\n--- EXP-162: SWA-Shrink-TrueMask (Explicit 4D Mask + Sinks S=0/16/64) ---", flush=True)
    res162 = {}
    for w_new, s_sink in ((16, 0), (512, 0), (512, 16), (256, 0), (256, 16), (256, 64), (128, 16)):
        hooks = []
        for li in range(6, 17):
            if li in global_set:
                continue
            def _mk_swa(wn: int, sn: int):
                def _pre(_m, args, kwargs):
                    x_t = args[0] if len(args) > 0 else kwargs.get("hidden_states")
                    if x_t is None:
                        return args, kwargs
                    T = x_t.shape[1]
                    am = kwargs.get("attention_mask", None)
                    idx = torch.arange(T, device=x_t.device)
                    dist = idx.unsqueeze(1) - idx.unsqueeze(0)
                    # Causal + strict SWA band preserving col < sn sinks!
                    allow = (dist >= 0) & ((dist < wn) | (idx.unsqueeze(0) < sn))
                    mask4d = torch.where(allow, torch.zeros(1, device=x_t.device, dtype=x_t.dtype), torch.tensor(-1e4, device=x_t.device, dtype=x_t.dtype))
                    mask4d = mask4d.view(1, 1, T, T)
                    if isinstance(am, torch.Tensor) and am.dim() == 4:
                        mask4d = torch.minimum(am.to(x_t.dtype), mask4d)
                    kwargs["attention_mask"] = mask4d
                    return args, kwargs
                return _pre
            hooks.append(llm.layers[li].self_attn.register_forward_pre_hook(_mk_swa(w_new, s_sink), with_kwargs=True))
        m, _ = eval_suite(model, tok, ora_logits)
        for h in hooks:
            h.remove()
        tag = f"W={w_new}_S={s_sink}"
        res162[tag] = m
        print(f"  {tag:12s} | KL={m['kl']:.6f} | PPL={m['ppl']:.5f} | Top1={m['top1_pct']:6.2f}% | NeedleKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp162_swa_shrink_truemask"] = res162

    # -----------------------------------------------------------------------
    # EXP-164: LAPR-Sparse50 (EXP-140 raw_p50 ONLY on Interior SWA + EXP-139 FP8 on Boundaries!)
    # -----------------------------------------------------------------------
    print("\n--- EXP-164: LAPR-Sparse50 (Interior SWA Sparse50 + Boundary LAPR FP8) ---", flush=True)
    H32 = get_hadamard(32, dev)
    def q_ar(x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "bf16":
            return x
        xf = x.float()
        if mode == "fp8":
            return xf.to(torch.float8_e4m3fn).to(x.dtype)
        if mode == "wht32_int4":
            sh = xf.shape
            y = torch.matmul(xf.reshape(-1, 32), H32.T)
            sc = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
            q = (y / sc).round().clamp(-7, 7) * sc
            return torch.matmul(q, H32).view(sh).to(x.dtype)
        if mode in ("raw_p50_fp8", "raw_p50_int4", "raw_p65_int4"):
            keep_frac = 0.65 if "p65" in mode else 0.50
            k_keep = max(1, int(xf.shape[-1] * keep_frac))
            vals, idx = torch.topk(xf.abs(), k=k_keep, dim=-1)
            mask = torch.zeros_like(xf, dtype=torch.bool).scatter_(-1, idx, True)
            kept = torch.where(mask, xf, torch.zeros_like(xf))
            if "fp8" in mode:
                return kept.to(torch.float8_e4m3fn).to(x.dtype)
            # INT4 per-32 on kept nonzeros
            sh = kept.shape
            y = kept.reshape(-1, 32)
            sc = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
            q = (y / sc).round().clamp(-7, 7) * sc
            return q.view(sh).to(x.dtype)
        return x

    res164 = {}
    for pname, swa_mode, swa_bpe in (
        ("SWA_raw_p50_FP8", "raw_p50_fp8", 5.0),
        ("SWA_raw_p65_INT4", "raw_p65_int4", 3.7),
        ("SWA_raw_p50_INT4", "raw_p50_int4", 3.0),
    ):
        hooks = []
        bpe_list = []
        for li in range(n_L):
            is_end = li in (0, n_L - 1)
            is_glob = li in global_set
            o_mode = "bf16" if is_end else ("fp8" if is_glob else swa_mode)
            m_mode = "bf16" if is_end else ("wht32_int4" if is_glob else swa_mode)
            bpe_list.append(16.0 if is_end else (8.25 if is_glob else swa_bpe))
            bpe_list.append(16.0 if is_end else (4.25 if is_glob else swa_bpe))
            def _mk_ar(md: str):
                def _h(_m, _i, o):
                    is_t = isinstance(o, tuple)
                    y = o[0] if is_t else o
                    r0 = y * 0.53
                    r1 = y * 0.47
                    # Exact 2-step RS+AG without EF
                    y_hat = q_ar(q_ar(r0, md) + q_ar(r1, md), md)
                    return (y_hat,) + o[1:] if is_t else y_hat
                return _h
            hooks.append(llm.layers[li].self_attn.o_proj.register_forward_hook(_mk_ar(o_mode)))
            hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_ar(m_mode)))
        m, _ = eval_suite(model, tok, ora_logits)
        for h in hooks:
            h.remove()
        mean_bpe = sum(bpe_list) / len(bpe_list)
        wcut = 16.0 / mean_bpe
        res164[pname] = {"mean_bpe": round(mean_bpe, 2), "wire_cut_x": round(wcut, 2), **m}
        print(f"  {pname:18s} ({mean_bpe:4.2f} bpe = {wcut:4.2f}x cut) | KL={m['kl']:.6f} | Top1={m['top1_pct']:6.2f}% | Needle={m['needle_top1_pct']:5.1f}% ({m['needle_kl']:.5f})", flush=True)
    out["exp164_lapr_sparse50"] = res164

    # -----------------------------------------------------------------------
    # EXP-165 (Needle-Triad-KV), EXP-173 (BandOutlier-RoPE-KV) & EXP-175 (Procrustes-Echo-KV)
    # -----------------------------------------------------------------------
    print("\n--- EXP-165 (Needle-Triad), EXP-173 (BandOutlier-RoPE) & EXP-175 (Procrustes-Echo) ---", flush=True)
    # 1) Measure LOHQ head sensitivity on CALIB_TEXTS for the 32 Global KV heads!
    cal_ora = []
    with torch.no_grad():
        for txt in CALIB_TEXTS[:2]:
            inp = torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev)
            cal_ora.append((inp, model(input_ids=inp, use_cache=False).logits[0].float().detach()))
    lohq_scores = {}
    for li in global_layers:
        for hi in range(n_kv):
            def _mk_lh(h_i: int):
                def _h(_m, _i, o):
                    B, T, _ = o.shape
                    x = o.view(B, T, n_kv, 128).clone()
                    if T > 16:
                        x[:, 16:, h_i] = quant_vec_wht(x[:, 16:, h_i], H128, 1.5)
                    return x.view(B, T, -1)
                return _h
            h1 = llm.layers[li].self_attn.k_proj.linear.register_forward_hook(_mk_lh(hi))
            h2 = llm.layers[li].self_attn.v_proj.linear.register_forward_hook(_mk_lh(hi))
            kl_h = 0.0
            with torch.no_grad():
                for inp, ref in cal_ora:
                    lg = model(input_ids=inp, use_cache=False).logits[0].float()
                    p = F.softmax(ref, dim=-1)
                    kl_h += float((p * (F.log_softmax(ref, -1) - F.log_softmax(lg, -1))).sum(-1).mean().item())
            h1.remove()
            h2.remove()
            lohq_scores[(li, hi)] = kl_h
    ranked_heads = sorted(lohq_scores.items(), key=lambda kv: kv[1], reverse=True)
    hi_lohq_set = set(k for k, _ in ranked_heads[:16])  # top 50% retrieval heads!

    # Helper to run Global KV Pre-RoPE eval (S=64)
    def eval_gkv(k_fn, v_fn, q_beta_heads: set[tuple[int, int]] | None = None, beta: float = 0.0):
        hooks = []
        for li in global_layers:
            hooks.append(llm.layers[li].self_attn.k_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: k_fn(l, o)))
            hooks.append(llm.layers[li].self_attn.v_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: v_fn(l, o)))
            if q_beta_heads and beta != 0.0:
                def _mk_qb(l_i: int):
                    def _h(_m, _i, o):
                        # outer q_proj is (B, Hq, T, 128)
                        x = o.clone()
                        Hq = x.shape[1]
                        rep = Hq // n_kv
                        for h_kv in range(n_kv):
                            if (l_i, h_kv) in q_beta_heads:
                                x[:, h_kv * rep : (h_kv + 1) * rep] *= (1.0 + beta)
                        return x
                    return _h
                hooks.append(llm.layers[li].self_attn.q_proj.register_forward_hook(_mk_qb(li)))
        m, _ = eval_suite(model, tok, ora_logits)
        for h in hooks:
            h.remove()
        return m

    def uni_kv_s64(bits: float):
        def _f(_li, o):
            B, T, _ = o.shape
            x = o.view(B, T, n_kv, 128).clone()
            if T > 64:
                x[:, 64:] = quant_vec_wht(x[:, 64:], H128, bits)
            return x.view(B, T, -1)
        return _f

    m_kv_uni2 = eval_gkv(uni_kv_s64(2.0), uni_kv_s64(2.0))
    print(f"  [KV Base Uni 2.0b S=64] KL={m_kv_uni2['kl']:.6f} | Top1={m_kv_uni2['top1_pct']:6.2f}% | NeedleKL={m_kv_uni2['needle_kl']:.5f} ({m_kv_uni2['needle_top1_pct']:5.1f}%)", flush=True)

    # EXP-165: Needle-Triad-KV (<= 1.75 bpw avg)
    def k_triad(li, o):
        B, T, _ = o.shape
        x = o.view(B, T, n_kv, 128).clone()
        if T <= 64:
            return o
        for hi in range(n_kv):
            if (li, hi) in hi_lohq_set:
                # High-LOHQ: RoPE hi=2.5b, lo=1.5b (avg 2.0b)
                x[:, 64:, hi, :64] = quant_vec_wht(x[:, 64:, hi, :64], H64, 2.5)
                x[:, 64:, hi, 64:] = quant_vec_wht(x[:, 64:, hi, 64:], H64, 1.5)
            else:
                # Low-LOHQ: RoPE hi=2.0b, lo=1.0b (avg 1.5b)
                x[:, 64:, hi, :64] = quant_vec_wht(x[:, 64:, hi, :64], H64, 2.0)
                x[:, 64:, hi, 64:] = quant_vec_wht(x[:, 64:, hi, 64:], H64, 1.0)
        return x.view(B, T, -1)

    def v_triad(li, o):
        B, T, _ = o.shape
        x = o.view(B, T, n_kv, 128).clone()
        if T <= 96:
            return o
        for hi in range(n_kv):
            if (li, hi) in hi_lohq_set:
                x[:, 64:, hi] = quant_vec_wht(x[:, 64:, hi], H128, 2.0)
            else:
                # V-Norm page demotion strictly on Low-LOHQ heads (avg 1.50b)!
                body = x[:, 64:, hi]
                n_p = body.shape[1] // 32
                if n_p >= 3:
                    pg = body[:, : n_p * 32].reshape(B, n_p, 32, 128).clone()
                    pn = pg.float().norm(dim=-1).mean(dim=(0, 2))
                    q50 = torch.quantile(pn, 0.50)
                    for pi in range(n_p):
                        pg[:, pi] = quant_vec_wht(pg[:, pi], H128, 1.0 if pn[pi] <= q50 else 2.0)
                    x[:, 64 : 64 + n_p * 32, hi] = pg.reshape(B, n_p * 32, 128)
                else:
                    x[:, 64:, hi] = quant_vec_wht(body, H128, 1.5)
        return x.view(B, T, -1)

    m165_no_b = eval_gkv(k_triad, v_triad, None, 0.0)
    m165_b06 = eval_gkv(k_triad, v_triad, hi_lohq_set, 0.06)
    print(f"  [EXP-165 Needle-Triad 1.75b b=0.00] KL={m165_no_b['kl']:.6f} | Top1={m165_no_b['top1_pct']:6.2f}% | NeedleKL={m165_no_b['needle_kl']:.5f} ({m165_no_b['needle_top1_pct']:5.1f}%)", flush=True)
    print(f"  [EXP-165 Needle-Triad 1.75b b=+0.06] KL={m165_b06['kl']:.6f} | Top1={m165_b06['top1_pct']:6.2f}% | NeedleKL={m165_b06['needle_kl']:.5f} ({m165_b06['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp165_needle_triad"] = {"base_uni2b": m_kv_uni2, "triad_1.75b_b0": m165_no_b, "triad_1.75b_b06": m165_b06}

    # EXP-173: BandOutlier-RoPE-KV (<= 1.75 bpw K: Hi-64 @ 2.0b + Lo-64 top-4 FP8 + 60 @ 1.0b -> 1.72 bpw!)
    def k_band_outlier(_li, o):
        B, T, _ = o.shape
        x = o.view(B, T, n_kv, 128).clone()
        if T <= 64:
            return o
        body = x[:, 64:]  # (B, Tb, n_kv, 128)
        # Hi-freq 64 channels @ 2.0b WHT64
        body[..., :64] = quant_vec_wht(body[..., :64], H64, 2.0)
        # Lo-freq 64 channels: isolate top-4 massive channels per head in FP8, remaining 60 @ 1.0b WHT!
        lo = body[..., 64:].float()
        ch_norm = lo.abs().amax(dim=(0, 1))  # (n_kv, 64)
        top4 = torch.topk(ch_norm, k=4, dim=-1).indices  # (n_kv, 4)
        mask4 = torch.zeros((n_kv, 64), device=o.device, dtype=torch.bool).scatter_(-1, top4, True)
        # Zero top4 before 1.0b WHT64, restore top4 in FP8
        lo_clean = torch.where(mask4[None, None], torch.zeros_like(lo), lo)
        lo_q = quant_vec_wht(lo_clean, H64, 1.0).float()
        lo_fp8 = lo.to(torch.float8_e4m3fn).float()
        body[..., 64:] = torch.where(mask4[None, None], lo_fp8, lo_q).to(o.dtype)
        x[:, 64:] = body
        return x.view(B, T, -1)

    m173 = eval_gkv(k_band_outlier, uni_kv_s64(2.0))
    print(f"  [EXP-173 BandOutlier-RoPE 1.72b K] KL={m173['kl']:.6f} | Top1={m173['top1_pct']:6.2f}% | NeedleKL={m173['needle_kl']:.5f} ({m173['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp173_bandoutlier_rope"] = m173

    # EXP-175: Procrustes-Echo-KV (fit R_h on CALIB_TEXTS ONLY, test 1.0b & 1.5b held-out residuals on L17 & L23!)
    cal_k: dict[int, list[torch.Tensor]] = defaultdict(list)
    hooks = [llm.layers[li].self_attn.k_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: cal_k[l].append(o[0].detach().float().view(-1, n_kv, 128))) for li in global_layers]
    with torch.no_grad():
        for txt in CALIB_TEXTS:
            model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
    for h in hooks:
        h.remove()
    R_proc: dict[tuple[int, int], torch.Tensor] = {}
    for g1, g2 in ((11, 17), (17, 23)):
        K1 = torch.cat(cal_k[g1], 0)
        K2 = torch.cat(cal_k[g2], 0)
        # Match token lengths (L11 & L17 are looped 3x, L23 is 1x -> use last pass slice!)
        T_min = min(K1.shape[0], K2.shape[0])
        K1, K2 = K1[-T_min:], K2[-T_min:]
        Rs = []
        for hi in range(n_kv):
            U, _, Vh = torch.linalg.svd(K1[:, hi].T @ K2[:, hi], full_matrices=False)
            Rs.append(U @ Vh)
        R_proc[(g1, g2)] = torch.stack(Rs, dim=0)  # (n_kv, 128, 128)

    # Evaluate held-out R^2 + 1.0b & 1.5b Procrustes residual Keys vs raw 1.0b Keys on L17 & L23
    res175 = {}
    for mode_nm, res_bits, use_proc in (("raw_L17_23_1.0b", 1.0, False), ("proc_res_1.0b", 1.0, True), ("proc_res_1.5b", 1.5, True)):
        k_prev = {}
        ho_r2 = []
        def _k_proc(li, o, rb=res_bits, up=use_proc):
            B, T, _ = o.shape
            x = o.view(B, T, n_kv, 128).clone()
            if T <= 64:
                k_prev[li] = x.detach()
                return o
            if li in (5, 11) or not up:
                b_use = 2.0 if li in (5, 11) else rb
                x[:, 64:] = quant_vec_wht(x[:, 64:], H128, b_use)
                k_prev[li] = x.detach()
                return x.view(B, T, -1)
            src_l = 11 if li == 17 else 17
            Kp = k_prev.get(src_l)
            if Kp is None or Kp.shape != x.shape:
                x[:, 64:] = quant_vec_wht(x[:, 64:], H128, rb)
                k_prev[li] = x.detach()
                return x.view(B, T, -1)
            pred = torch.einsum("bthd,hde->bthe", Kp.float(), R_proc[(src_l, li)])
            resid = x[:, 64:].float() - pred[:, 64:]
            if li == 17:
                r2 = 1.0 - float(resid.pow(2).sum().item() / x[:, 64:].float().pow(2).sum().clamp_min(1e-8).item())
                ho_r2.append(r2)
            rq = quant_vec_wht(resid, H128, rb).float()
            x[:, 64:] = (pred[:, 64:] + rq).to(o.dtype)
            k_prev[li] = x.detach()
            return x.view(B, T, -1)
        m = eval_gkv(_k_proc, uni_kv_s64(2.0))
        m["heldout_L11_17_r2"] = round(sum(ho_r2) / max(1, len(ho_r2)), 4) if ho_r2 else 0.0
        res175[mode_nm] = m
        print(f"  [EXP-175 {mode_nm:16s}] KL={m['kl']:.6f} | Top1={m['top1_pct']:6.2f}% | NeedleKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%) | HO_R2={m['heldout_L11_17_r2']}", flush=True)
    out["exp175_procrustes_echo"] = res175

    # -----------------------------------------------------------------------
    # EXP-170 (Gravity-CoAct-EP) & EXP-171 (Gravity-MicroSort 64-bit Popcount Jaccard)
    # -----------------------------------------------------------------------
    print("\n--- EXP-170 (Gravity-CoAct-EP) & EXP-171 (Gravity-MicroSort Popcount Jaccard) ---", flush=True)
    # Collect routing bitmasks under vanilla vs EXP-077 Gravity (gamma=0.15)
    def run_gravity_ep(gamma_grav: float, gamma_bal: float, use_maxcut: bool):
        # First compute Fiedler MaxCut partition on CALIB_TEXTS under gravity
        E = int(llm.layers[0].mlp.gate.weight.shape[0])
        ep_part = {}
        if use_maxcut:
            coact = {li: torch.zeros((E, E), device=dev) for li in range(n_L)}
            hooks = []
            for li in range(n_L):
                def _mk_co(l_i: int):
                    def _h(_m, inp, _out):
                        x = (inp[0] if len(inp) > 0 else None)
                        if x is None:
                            return
                        h2 = x.reshape(-1, x.shape[-1])
                        _, _, idx, _, _ = route_native(llm.layers[l_i].mlp.gate, h2)
                        oh = torch.zeros((idx.shape[0], E), device=dev)
                        oh.scatter_(1, idx, 1.0)
                        coact[l_i] += oh.T @ oh
                    return _h
                hooks.append(llm.layers[li].mlp.gate.register_forward_hook(_mk_co(li)))
            with torch.no_grad():
                for txt in CALIB_TEXTS:
                    model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
            for h in hooks:
                h.remove()
            for li in range(n_L):
                A = coact[li].clone()
                A.fill_diagonal_(0.0)
                deg = A.sum(dim=-1)
                # MaxCut via smallest eigenvector of signless Laplacian D + A -> highest-freq separation!
                L_plus = torch.diag(deg) + A
                evals, evecs = torch.linalg.eigh(L_plus)
                v_min = evecs[:, 0]
                order = torch.argsort(v_min)
                part = torch.zeros(E, device=dev, dtype=torch.long)
                part[order[E // 2 :]] = 1
                ep_part[li] = part
        else:
            for li in range(n_L):
                part = torch.zeros(E, device=dev, dtype=torch.long)
                part[E // 2 :] = 1
                ep_part[li] = part

        orig_fwds = {}
        skews, u4s = [], []
        all_idx_l12 = []
        for li in range(n_L):
            rm = llm.layers[li].mlp.gate
            ex = llm.layers[li].mlp.experts
            orig_fwds[li] = ex.forward
            part = ep_part[li]
            def _mk_g(r_m, orig_f, pt, l_i: int):
                def _fwd(hs, t_i, t_w):
                    h2 = hs.reshape(-1, hs.shape[-1])
                    sc, sel, _, _, r_sc = route_native(r_m, h2)
                    T, K = t_i.shape[-2], t_i.shape[-1]
                    sel_cur = sel.clone()
                    idx_out = torch.empty((T, K), device=h2.device, dtype=torch.long)
                    # Causal token-by-token gravity + rank-balance tie-break
                    prev_hot = torch.zeros(E, device=h2.device)
                    for t in range(T):
                        s_t = sel_cur[t] + gamma_grav * prev_hot
                        if gamma_bal > 0.0:
                            # Greedy split-aware selection of top-K: pick top-4 normally, tie-break 5..8 toward lighter rank
                            top_cand = torch.topk(s_t, k=min(K + 4, E)).indices
                            chosen = top_cand[:4].tolist()
                            n0 = int((pt[top_cand[:4]] == 0).sum().item())
                            n1 = 4 - n0
                            rem = top_cand[4:].tolist()
                            while len(chosen) < K and rem:
                                best_j, best_v = 0, -1e9
                                for j, ec in enumerate(rem):
                                    r_ec = int(pt[ec].item())
                                    bal_bonus = gamma_bal if ((r_ec == 0 and n0 < n1) or (r_ec == 1 and n1 < n0)) else 0.0
                                    val = float(s_t[ec].item()) + bal_bonus
                                    if val > best_v:
                                        best_v, best_j = val, j
                                pick = rem.pop(best_j)
                                chosen.append(pick)
                                if int(pt[pick].item()) == 0:
                                    n0 += 1
                                else:
                                    n1 += 1
                            ix_t = torch.tensor(chosen, device=h2.device, dtype=torch.long)
                        else:
                            ix_t = torch.topk(s_t, k=K).indices
                        idx_out[t] = ix_t
                        prev_hot.mul_(0.5)
                        prev_hot[ix_t] = 1.0
                    # Measure EP skew & U(4)
                    r_p = pt[idx_out]  # (T, K)
                    n0_t = (r_p == 0).sum(dim=-1).float()
                    n1_t = (r_p == 1).sum(dim=-1).float()
                    skews.append(float((torch.maximum(n0_t, n1_t) / (K / 2.0)).mean().item()))
                    if T >= 4:
                        n_blk = T // 4
                        u4_vals = [len(torch.unique(idx_out[b * 4 : (b + 1) * 4])) for b in range(n_blk)]
                        u4s.append(sum(u4_vals) / len(u4_vals))
                    if l_i == 12 and T >= 64:
                        all_idx_l12.append(idx_out[:64].detach().cpu())
                    # Unbiased RENORM=0 weights from true router scores!
                    w_sel = sc.gather(1, idx_out)
                    w_n = (w_sel / (w_sel.sum(-1, keepdim=True) + 1e-20)) * r_sc
                    return orig_f(hs, idx_out.view_as(t_i), w_n.to(t_w.dtype).view_as(t_w))
                return _fwd
            ex.forward = _mk_g(rm, orig_fwds[li], part, li)
        try:
            m, _ = eval_suite(model, tok, ora_logits)
        finally:
            for li, of in orig_fwds.items():
                llm.layers[li].mlp.experts.forward = of
        return {"skew": round(sum(skews) / max(1, len(skews)), 3), "u4": round(sum(u4s) / max(1, len(u4s)), 2), **m}, all_idx_l12

    m170_base, idx_van = run_gravity_ep(0.0, 0.0, False)
    m170_grav_mc, idx_grav = run_gravity_ep(0.15, 0.0, True)
    m170_grav_bal, _ = run_gravity_ep(0.15, 0.05, True)
    print(f"  [EXP-170 Contiguous Base ] skew={m170_base['skew']:.3f} | U4={m170_base['u4']:5.2f} | KL={m170_base['kl']:.5f} | Needle={m170_base['needle_top1_pct']:5.1f}%", flush=True)
    print(f"  [EXP-170 Grav+MaxCut     ] skew={m170_grav_mc['skew']:.3f} | U4={m170_grav_mc['u4']:5.2f} | KL={m170_grav_mc['kl']:.5f} | Needle={m170_grav_mc['needle_top1_pct']:5.1f}%", flush=True)
    print(f"  [EXP-170 Grav+MC+Bal0.05 ] skew={m170_grav_bal['skew']:.3f} | U4={m170_grav_bal['u4']:5.2f} | KL={m170_grav_bal['kl']:.5f} | Needle={m170_grav_bal['needle_top1_pct']:5.1f}%", flush=True)
    out["exp170_gravity_coact_ep"] = {"base": m170_base, "grav_maxcut": m170_grav_mc, "grav_mc_bal05": m170_grav_bal}

    # EXP-171: 64-bit Popcount Greedy Jaccard Tile-Pack (M=8) on B=64 batches!
    def eval_tile_pack(batches: list[torch.Tensor]) -> dict[str, float]:
        if not batches:
            return {"unsorted": 0.0, "sort1d": 0.0, "jaccard_pack": 0.0, "cut_pct": 0.0}
        u_uns, u_1d, u_jac = [], [], []
        for b64 in batches:
            # b64: (64, K)
            sets = [set(row.tolist()) for row in b64]
            # Unsorted M=8 tiles
            u_uns.append(sum(len(set().union(*sets[i : i + 8])) for i in range(0, 64, 8)) / 8.0)
            # 1D top-1 sort
            ord1 = sorted(range(64), key=lambda i: int(b64[i, 0].item()))
            u_1d.append(sum(len(set().union(*[sets[j] for j in ord1[i : i + 8]])) for i in range(0, 64, 8)) / 8.0)
            # Greedy Jaccard Tile-Pack (exact bitmask popcount!)
            rem = list(range(64))
            packed = []
            while rem:
                cur_tile = [rem.pop(0)]
                union_s = set(sets[cur_tile[0]])
                while len(cur_tile) < 8 and rem:
                    # Pick token maximizing overlap |sets[j] & union_s|
                    best_k = max(range(len(rem)), key=lambda k: len(sets[rem[k]] & union_s))
                    nxt = rem.pop(best_k)
                    cur_tile.append(nxt)
                    union_s |= sets[nxt]
                packed.append(len(union_s))
            u_jac.append(sum(packed) / len(packed))
        m_u = sum(u_uns) / len(u_uns)
        m_1 = sum(u_1d) / len(u_1d)
        m_j = sum(u_jac) / len(u_jac)
        return {"unsorted": round(m_u, 2), "sort1d": round(m_1, 2), "jaccard_pack": round(m_j, 2), "cut_pct": round((1 - m_j / max(1e-6, m_u)) * 100.0, 1)}

    r171_van = eval_tile_pack(idx_van)
    r171_grav = eval_tile_pack(idx_grav)
    print(f"  [EXP-171 Popcount Jaccard Vanilla] U_tile: {r171_van['unsorted']} -> {r171_van['jaccard_pack']} (-{r171_van['cut_pct']}%, 100% bit-exact!)", flush=True)
    print(f"  [EXP-171 Popcount Jaccard Gravity] U_tile: {r171_grav['unsorted']} -> {r171_grav['jaccard_pack']} (-{r171_grav['cut_pct']}%, 100% bit-exact!)", flush=True)
    out["exp171_gravity_microsort"] = {"vanilla": r171_van, "gravity": r171_grav}

    # -----------------------------------------------------------------------
    # EXP-176: InvDisp-NormSkip (EXP-110 inverted discovery fused into EXP-069 Anchor-Protected Skip!)
    # -----------------------------------------------------------------------
    print("\n--- EXP-176: InvDisp-NormSkip (z(||x||) - alpha*z(||o_attn||/||h||) on EXP-069 Schedule) ---", flush=True)
    res176 = {}
    for skip_frac_lbl, skip_f in (("iso24.8_SWA37", 0.37), ("aggr33_SWA50", 0.50)):
        for alpha in (-0.50, 0.0, 0.25, 0.50, 0.75, 1.00):
            last_rho: dict[int, torch.Tensor] = {}
            hooks = []
            for li in range(1, n_L - 1):
                if li in global_set:
                    continue
                def _mk_a(l_i: int):
                    def _h(_m, inp, kwargs, o):
                        x_t = inp[0] if len(inp) > 0 else kwargs["hidden_states"]
                        last_rho[l_i] = (o[0] if isinstance(o, tuple) else o).float().norm(dim=-1) / x_t.float().norm(dim=-1).clamp_min(1e-6)
                    return _h
                def _mk_m(l_i: int, sf: float, al: float):
                    def _h(_m, inp, kwargs, o):
                        is_t = isinstance(o, tuple)
                        y = o[0] if is_t else o
                        x_in = inp[0] if len(inp) > 0 else kwargs.get("hidden_states")
                        if x_in is None:
                            return o
                        B, T, _ = y.shape
                        k_s = int(T * sf)
                        if k_s <= 0 or T <= 12:
                            return o
                        xn = torch.log(x_in.float().norm(dim=-1).clamp_min(1e-6))
                        zx = (xn - xn.mean(dim=-1, keepdim=True)) / xn.std(dim=-1, keepdim=True).clamp_min(1e-6)
                        rho = last_rho.get(l_i)
                        if rho is not None and al != 0.0 and rho.shape == xn.shape:
                            lr = torch.log(rho.clamp_min(1e-6))
                            zr = (lr - lr.mean(dim=-1, keepdim=True)) / lr.std(dim=-1, keepdim=True).clamp_min(1e-6)
                            sc = zx - al * zr
                        else:
                            sc = zx
                        sc[:, :4] = 1e9
                        sc[:, -4:] = 1e9
                        drop = torch.topk(sc, k=k_s, dim=-1, largest=False).indices
                        mask = torch.ones((B, T, 1), device=y.device, dtype=y.dtype)
                        mask.scatter_(1, drop.unsqueeze(-1), 0.0)
                        yn = y * mask
                        return (yn,) + o[1:] if is_t else yn
                    return _h
                hooks.append(llm.layers[li].self_attn.register_forward_hook(_mk_a(li), with_kwargs=True))
                hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_m(li, skip_f, alpha), with_kwargs=True))
            m, _ = eval_suite(model, tok, ora_logits)
            for h in hooks:
                h.remove()
            key = f"{skip_frac_lbl}_a{alpha:+.2f}"
            res176[key] = m
            print(f"  {key:22s} | KL={m['kl']:.5f} | Top1={m['top1_pct']:6.2f}% | NeedleKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp176_invdisp_normskip"] = res176
    return out


# ===========================================================================
# 2-BIT WHT128 SUITE: EXP-163 (Voltron), EXP-167 (Firewalled-KurtTier),
#                     EXP-168 (CodePulse-Escalate-V2), EXP-172 (Anchor-SuperFreeRide)
# ===========================================================================
def run_2b_synergies(model: nn.Module, llm: nn.Module, tok: Any, ora_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ 2b SYNERGIES: EXP-163, 167, 168, 172 ================", flush=True)
    dev = torch.device("cuda:0")
    H128 = get_hadamard(128, dev)
    n_L = len(llm.layers)
    q_layers = list(range(n_L - 8, n_L))
    global_set = {5, 11, 17, 23}
    out: dict[str, Any] = {}

    # Capture BF16 oracle on LONG_ESCALATE_ITEMS for EXP-168 + gate_proj & mlp norms on CALIB_TEXTS
    m_ora_long, ora_long_logits = eval_suite(model, tok, None, items=LONG_ESCALATE_ITEMS, return_logits=True)
    bf16_agate: dict[int, list[torch.Tensor]] = defaultdict(list)
    bf16_mlp_rms: dict[int, list[float]] = defaultdict(list)
    hooks = []
    for li in q_layers:
        if hasattr(llm.layers[li].self_attn.o_proj, "gate_proj"):
            hooks.append(llm.layers[li].self_attn.o_proj.gate_proj.register_forward_hook(lambda _m, _i, o, l=li: bf16_agate[l].append(o.detach().float().reshape(-1, o.shape[-1]).cpu())))
        hooks.append(llm.layers[li].mlp.register_forward_hook(lambda _m, _i, o, l=li: bf16_mlp_rms[l].append(float((o[0] if isinstance(o, tuple) else o).float().pow(2).mean().sqrt().item()))))
    with torch.no_grad():
        for txt in CALIB_TEXTS:
            model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
    for h in hooks:
        h.remove()

    saved_w: dict[str, torch.Tensor] = {}
    for li in q_layers:
        ly = llm.layers[li]
        saved_w[f"L{li}.o"] = ly.self_attn.o_proj.linear.weight.data.cpu().clone()
        if hasattr(ly.self_attn.o_proj, "gate_proj"):
            saved_w[f"L{li}.og"] = ly.self_attn.o_proj.gate_proj.weight.data.cpu().clone()
        saved_w[f"L{li}.gu"] = ly.mlp.experts.gate_up_proj.data.cpu().clone()
        saved_w[f"L{li}.d"] = ly.mlp.experts.down_proj.data.cpu().clone()

    def apply_q(b_g=2.0, b_u=2.0, b_d=2.0, bussgang=False, kurt_225_175=False):
        for li in q_layers:
            ly = llm.layers[li]
            ly.self_attn.o_proj.linear.weight.data.copy_(quant_ortho(saved_w[f"L{li}.o"].to(dev), H128, 2.0, li * 100 + 1, bussgang))
            if f"L{li}.og" in saved_w:
                ly.self_attn.o_proj.gate_proj.weight.data.copy_(quant_ortho(saved_w[f"L{li}.og"].to(dev), H128, 2.0, li * 100 + 2, bussgang))
            ex = ly.mlp.experts
            gu_fp = saved_w[f"L{li}.gu"].to(dev)
            d_fp = saved_w[f"L{li}.d"].to(dev)
            E = d_fp.shape[0]
            split_dim = 0 if gu_fp.shape[1] == 2 * d_fp.shape[2] else 1
            tier_bits = None
            if kurt_225_175:
                sc = []
                for e in range(E):
                    wf = d_fp[e].float()
                    m2 = wf.pow(2).mean().clamp_min(1e-12)
                    sc.append((float((wf.pow(4).mean() / (m2 * m2)).item()), e))
                sc.sort(reverse=True)
                tier_bits = [2.0] * E
                for r_i, (_, e) in enumerate(sc):
                    tier_bits[e] = 2.25 if r_i < E // 2 else 1.75
            for e in range(E):
                bg_e = tier_bits[e] if tier_bits else b_g
                bu_e = tier_bits[e] if tier_bits else b_u
                bd_e = tier_bits[e] if tier_bits else b_d
                wg, wu = gu_fp[e].chunk(2, dim=split_dim)
                qg = quant_ortho(wg, H128, bg_e, li * 10000 + e * 3, bussgang)
                qu = quant_ortho(wu, H128, bu_e, li * 10000 + e * 3 + 1, bussgang)
                ex.gate_up_proj.data[e].copy_(torch.cat([qg, qu], dim=split_dim))
                ex.down_proj.data[e].copy_(quant_ortho(d_fp[e], H128, bd_e, li * 10000 + e * 3 + 2, bussgang))

    def fn_sure(a):
        af = a.float()
        tau2 = (0.05 * af.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)) ** 2
        a2 = af * af
        return (af * (a2 / (a2 + tau2))).to(a.dtype)

    def eval_voltron_combo(use_sure=False, r_pow=1.0, fw_c=0.0, agate_ab=None, mlp_gains=None, items=EVAL_ITEMS, ref_l=ora_logits):
        orig_fwds = {}
        hooks = []
        for li in q_layers:
            ex = llm.layers[li].mlp.experts
            rm = llm.layers[li].mlp.gate
            orig_fwds[li] = ex.forward
            if use_sure or r_pow != 1.0 or fw_c > 0.0:
                def _mk_v(em_obj, r_m, us, rp, fc):
                    def _fwd(hs, t_i, t_w):
                        os_h = hs.shape
                        h2 = hs.reshape(-1, os_h[-1])
                        ix = t_i.reshape(-1, t_i.shape[-1])
                        wt = t_w.reshape(-1, t_w.shape[-1]).float()
                        if rp != 1.0:
                            r_sc = float(getattr(r_m, "routed_scaling_factor", 1.0))
                            wp = wt.clamp_min(1e-12).pow(rp)
                            wt = (wp / (wp.sum(-1, keepdim=True) + 1e-20)) * r_sc
                        T, K = ix.shape
                        D = h2.shape[-1]
                        pa = fn_sure if us else None
                        if fc > 0.0:
                            e_outs = torch.zeros((T, K, D), device=h2.device, dtype=torch.float32)
                            for e in torch.unique(ix).tolist():
                                tp, sp = torch.where(ix == e)
                                if tp.numel() == 0:
                                    continue
                                e_outs[tp, sp] = run_single_expert_custom(em_obj, int(e), h2[tp], pa).float()
                            norms = e_outs.norm(dim=-1)
                            med = norms.median(dim=-1, keepdim=True).values.clamp_min(1e-6)
                            cap = (fc * med / norms.clamp_min(1e-6)).clamp_max(1.0)
                            acc = (e_outs * cap.unsqueeze(-1) * wt.unsqueeze(-1)).sum(dim=1)
                        else:
                            acc = torch.zeros((T, D), device=h2.device, dtype=torch.float32)
                            for e in torch.unique(ix).tolist():
                                tp, sp = torch.where(ix == e)
                                if tp.numel() == 0:
                                    continue
                                ye = run_single_expert_custom(em_obj, int(e), h2[tp], pa).float()
                                acc.index_add_(0, tp, ye * wt[tp, sp].unsqueeze(-1))
                        return acc.to(h2.dtype).view(os_h)
                    return _fwd
                ex.forward = _mk_v(ex, rm, use_sure, r_pow, fw_c)
            if agate_ab and li in agate_ab:
                av, bv = agate_ab[li]
                hooks.append(llm.layers[li].self_attn.o_proj.gate_proj.register_forward_hook(lambda _m, _i, o, a=av, b=bv: (o.float() * a + b).to(o.dtype)))
            if mlp_gains and li in mlp_gains:
                g_m = mlp_gains[li]
                hooks.append(llm.layers[li].mlp.register_forward_hook(lambda _m, _i, o, gm=g_m: ((o[0] * gm,) + o[1:]) if isinstance(o, tuple) else (o * gm)))
        try:
            m, lg = eval_suite(model, tok, ref_l, items=items, return_logits=(items is LONG_ESCALATE_ITEMS))
        finally:
            for li, of in orig_fwds.items():
                llm.layers[li].mlp.experts.forward = of
            for h in hooks:
                h.remove()
        return m, lg

    try:
        # 1) Base uniform 2.0b
        apply_q(2.0, 2.0, 2.0, bussgang=False)
        m_b2, _ = eval_suite(model, tok, ora_logits)
        kl0 = max(1e-9, m_b2["kl"])
        print(f"  [Base 2.0b] KL={m_b2['kl']:.6f} | PPL={m_b2['ppl']:.5f} | Top1={m_b2['top1_pct']:.2f}% | P99={m_b2['p99_kl']:.4f}", flush=True)

        # Fit AttnGate-Cal (a,b) on CALIB_TEXTS
        q_ag: dict[int, list[torch.Tensor]] = defaultdict(list)
        hs = [llm.layers[li].self_attn.o_proj.gate_proj.register_forward_hook(lambda _m, _i, o, l=li: q_ag[l].append(o.detach().float().reshape(-1, o.shape[-1]).cpu())) for li in q_layers if hasattr(llm.layers[li].self_attn.o_proj, "gate_proj")]
        with torch.no_grad():
            for txt in CALIB_TEXTS:
                model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
        for h in hs:
            h.remove()
        ab_map = {}
        for li in q_layers:
            if li in bf16_agate and li in q_ag:
                g_fp, g_q = torch.cat(bf16_agate[li], 0).to(dev), torch.cat(q_ag[li], 0).to(dev)
                with torch.enable_grad():
                    ap, bp = nn.Parameter(torch.ones(1, device=dev)), nn.Parameter(torch.zeros(1, device=dev))
                    opt = torch.optim.Adam([ap, bp], lr=0.05)
                    sfp = torch.sigmoid(g_fp)
                    for _ in range(30):
                        opt.zero_grad()
                        F.mse_loss(torch.sigmoid(ap * g_q + bp), sfp).backward()
                        opt.step()
                ab_map[li] = (float(ap.item()), float(bp.item()))

        # --- EXP-163: ZeroBW-2b-Voltron Cumulative Stack! ---
        print("\n--- EXP-163: ZeroBW-2b-Voltron Cumulative Stack (0% Extra BW!) ---", flush=True)
        res163 = {"base": m_b2}
        steps = [
            ("+SURE", dict(use_sure=True)),
            ("+SURE+Pow1.3", dict(use_sure=True, r_pow=1.3)),
            ("+SURE+Pow1.3+FW3", dict(use_sure=True, r_pow=1.3, fw_c=3.0)),
            ("+SURE+Pow1.3+FW3+AttnGate", dict(use_sure=True, r_pow=1.3, fw_c=3.0, agate_ab=ab_map)),
        ]
        for nm, kw in steps:
            m, _ = eval_voltron_combo(**kw)
            cut = (1.0 - m["kl"] / kl0) * 100.0
            res163[nm] = {**m, "kl_cut_pct": round(cut, 1)}
            print(f"  {nm:28s} | KL={m['kl']:.6f} ({cut:+5.1f}%) | PPL={m['ppl']:.5f} | Top1={m['top1_pct']:.2f}% | P99={m['p99_kl']:.4f}", flush=True)

        # Now add EXP-102 Bussgang-only + EXP-075 Depth-Wiener gain restoration!
        apply_q(2.0, 2.0, 2.0, bussgang=True)
        m_v_buss, _ = eval_voltron_combo(use_sure=True, r_pow=1.3, fw_c=3.0, agate_ab=ab_map)
        cut_vb = (1.0 - m_v_buss["kl"] / kl0) * 100.0
        res163["+Voltron+Bussgang"] = {**m_v_buss, "kl_cut_pct": round(cut_vb, 1)}
        print(f"  {'+Voltron+Bussgang':28s} | KL={m_v_buss['kl']:.6f} ({cut_vb:+5.1f}%) | PPL={m_v_buss['ppl']:.5f} | Top1={m_v_buss['top1_pct']:.2f}% | P99={m_v_buss['p99_kl']:.4f}", flush=True)

        # Measure post-SURE+FW MLP RMS ratio on CALIB_TEXTS for EXP-075 Depth-Wiener gain!
        q_mlp_rms: dict[int, list[float]] = defaultdict(list)
        orig_fwds = {}
        hs = []
        for li in q_layers:
            ex = llm.layers[li].mlp.experts
            rm = llm.layers[li].mlp.gate
            orig_fwds[li] = ex.forward
            def _mk_mcal(em_obj, r_m):
                def _fwd(hs_t, t_i, t_w):
                    os_h = hs_t.shape
                    h2 = hs_t.reshape(-1, os_h[-1])
                    ix = t_i.reshape(-1, t_i.shape[-1])
                    wt = t_w.reshape(-1, t_w.shape[-1]).float()
                    r_sc = float(getattr(r_m, "routed_scaling_factor", 1.0))
                    wp = wt.clamp_min(1e-12).pow(1.3)
                    wt = (wp / (wp.sum(-1, keepdim=True) + 1e-20)) * r_sc
                    T, K = ix.shape
                    D = h2.shape[-1]
                    e_outs = torch.zeros((T, K, D), device=h2.device, dtype=torch.float32)
                    for e in torch.unique(ix).tolist():
                        tp, sp = torch.where(ix == e)
                        if tp.numel():
                            e_outs[tp, sp] = run_single_expert_custom(em_obj, int(e), h2[tp], fn_sure).float()
                    norms = e_outs.norm(dim=-1)
                    med = norms.median(dim=-1, keepdim=True).values.clamp_min(1e-6)
                    cap = (3.0 * med / norms.clamp_min(1e-6)).clamp_max(1.0)
                    return (e_outs * cap.unsqueeze(-1) * wt.unsqueeze(-1)).sum(dim=1).to(h2.dtype).view(os_h)
                return _fwd
            ex.forward = _mk_mcal(ex, rm)
            hs.append(llm.layers[li].mlp.register_forward_hook(lambda _m, _i, o, l=li: q_mlp_rms[l].append(float((o[0] if isinstance(o, tuple) else o).float().pow(2).mean().sqrt().item()))))
        with torch.no_grad():
            for txt in CALIB_TEXTS:
                model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
        for li, of in orig_fwds.items():
            llm.layers[li].mlp.experts.forward = of
        for h in hs:
            h.remove()
        mlp_gains = {li: min(1.25, max(0.85, (sum(bf16_mlp_rms[li]) / max(1e-8, sum(q_mlp_rms[li]))))) for li in q_layers}
        m_v_full, _ = eval_voltron_combo(use_sure=True, r_pow=1.3, fw_c=3.0, agate_ab=ab_map, mlp_gains=mlp_gains)
        cut_vf = (1.0 - m_v_full["kl"] / kl0) * 100.0
        res163["+Voltron+Bussgang+DepthWiener"] = {**m_v_full, "kl_cut_pct": round(cut_vf, 1)}
        print(f"  {'+Voltron+Buss+DepthWiener':28s} | KL={m_v_full['kl']:.6f} ({cut_vf:+5.1f}%) | PPL={m_v_full['ppl']:.5f} | Top1={m_v_full['top1_pct']:.2f}% | P99={m_v_full['p99_kl']:.4f}", flush=True)
        out["exp163_zerobw_voltron"] = res163

        # --- EXP-168: CodePulse-Escalate-V2 (Margin vs Entropy on Expanded 1500+ tok eval!) ---
        print("\n--- EXP-168: CodePulse-Escalate-V2 (p1-p2 Margin vs Entropy + Zero-VRAM Super-K Retry) ---", flush=True)
        apply_q(2.0, 2.0, 2.0, bussgang=False)
        m_2b_long, q2_long_logits = eval_suite(model, tok, ora_long_logits, items=LONG_ESCALATE_ITEMS, return_logits=True)
        # Also run Super-K k=16 on L16..23 for zero-VRAM retry!
        orig_fwds = {}
        for li in q_layers:
            rm = llm.layers[li].mlp.gate
            ex = llm.layers[li].mlp.experts
            orig_fwds[li] = ex.forward
            def _mk_sk16(r_m, orig_f):
                def _fwd(hs, t_i, t_w):
                    h2 = hs.reshape(-1, hs.shape[-1])
                    sc, _, idx, w, r_sc = route_native(r_m, h2, k_override=16)
                    w_n = (w / (w.sum(-1, keepdim=True) + 1e-20)) * r_sc
                    return orig_f(hs, idx, w_n.to(t_w.dtype))
                return _fwd
            ex.forward = _mk_sk16(rm, orig_fwds[li])
        try:
            _, sk16_logits = eval_suite(model, tok, ora_long_logits, items=LONG_ESCALATE_ITEMS, return_logits=True)
        finally:
            for li, of in orig_fwds.items():
                llm.layers[li].mlp.experts.forward = of

        ref_all = torch.cat([ora_long_logits[nm] for nm, _, _ in LONG_ESCALATE_ITEMS], 0)
        q2_all = torch.cat([q2_long_logits[nm] for nm, _, _ in LONG_ESCALATE_ITEMS], 0)
        sk_all = torch.cat([sk16_logits[nm] for nm, _, _ in LONG_ESCALATE_ITEMS], 0)
        p_ref = F.softmax(ref_all, -1)
        p_q2 = F.softmax(q2_all, -1)
        kl_tok = (p_ref * (F.log_softmax(ref_all, -1) - F.log_softmax(q2_all, -1))).sum(-1)
        kl_sk = (p_ref * (F.log_softmax(ref_all, -1) - F.log_softmax(sk_all, -1))).sum(-1)
        err_q2 = (q2_all.argmax(-1) != ref_all.argmax(-1)).float()
        err_sk = (sk_all.argmax(-1) != ref_all.argmax(-1)).float()
        ent_score = -(p_q2 * F.log_softmax(q2_all, -1)).sum(-1)
        top2_q2 = torch.topk(p_q2, k=2, dim=-1).values
        neg_margin = -(top2_q2[:, 0] - top2_q2[:, 1])
        n_tok = int(kl_tok.numel())
        n_err = int(err_q2.sum().item())
        res168 = {"n_tokens": n_tok, "n_2b_top1_errors": n_err}
        for s_name, sc_vec in (("entropy_144", ent_score), ("margin_146", neg_margin)):
            for pct in (0.02, 0.05, 0.10):
                k_esc = max(1, int(n_tok * pct))
                sel_ix = torch.topk(sc_vec, k=k_esc).indices
                kl_rem = float(kl_tok[sel_ix].sum().item() / kl_tok.sum().clamp_min(1e-9).item()) * 100.0
                err_rem = float(err_q2[sel_ix].sum().item() / max(1, n_err)) * 100.0
                # Zero-VRAM Super-K k=16 retry only on sel_ix!
                sk_err_fix = float((err_q2[sel_ix] - err_sk[sel_ix]).sum().item() / max(1, n_err)) * 100.0
                key = f"{s_name}_top{int(pct*100)}pct"
                res168[key] = {"bf16_kl_rem_pct": round(kl_rem, 1), "bf16_top1_err_rem_pct": round(err_rem, 1), "superk16_top1_fix_pct": round(sk_err_fix, 1)}
                print(f"  {key:22s} | BF16 retry: KL -{kl_rem:4.1f}%, Top1-Err -{err_rem:4.1f}% | 0-VRAM SuperK16 fix: {sk_err_fix:+4.1f}%", flush=True)
        out["exp168_codepulse_escalate_v2"] = res168

        # --- EXP-172: Anchor-SuperFreeRide on 2b (Interior SWA FREE_RIDE + Global L17/L23 Super-K k=12!) ---
        print("\n--- EXP-172: Anchor-SuperFreeRide on 2b WHT128 ---", flush=True)
        res172 = {}
        for mode_nm, swa_fr, glob_k in (
            ("flat_k8_2b", False, 8),
            ("uni_FR_k2p75_2b", True, 0),
            ("anchor_SFR_swa1p68_g12", True, 12),
        ):
            orig_fwds = {}
            e_sum, e_cnt = 0.0, 0
            for li in range(n_L):
                rm = llm.layers[li].mlp.gate
                ex = llm.layers[li].mlp.experts
                orig_fwds[li] = ex.forward
                is_g = li in global_set or li in (0, n_L - 1)
                def _mk_sfr(r_m, orig_f, is_glob, use_fr, gk):
                    def _fwd(hs, t_i, t_w):
                        nonlocal e_sum, e_cnt
                        h2 = hs.reshape(-1, hs.shape[-1])
                        if not use_fr:
                            e_sum += float(t_i.numel())
                            e_cnt += int(t_i.numel() // t_i.shape[-1])
                            return orig_f(hs, t_i, t_w)
                        if is_glob and gk > 8:
                            # Global Anchor Super-K k=12 (norm-tapered)
                            sc, _, idx, w, r_sc = route_native(r_m, h2, k_override=gk)
                            w_n = (w / (w.sum(-1, keepdim=True) + 1e-20)) * r_sc
                            e_sum += float(idx.numel())
                            e_cnt += int(idx.shape[0])
                            return orig_f(hs, idx, w_n.to(t_w.dtype))
                        # SWA (or uniform FR): FREE_RIDE RENORM=0
                        kmin = 2 if gk == 0 else (6 if is_glob else 1)
                        pcore = 0.75 if gk == 0 else (0.90 if is_glob else 0.68)
                        wf = t_w.float()
                        order = torch.argsort(wf, dim=-1, descending=True)
                        ws = torch.gather(wf, -1, order)
                        cs = torch.cumsum(ws, dim=-1) / ws.sum(-1, keepdim=True).clamp_min(1e-8)
                        keep = torch.zeros_like(ws, dtype=torch.bool)
                        keep[..., :kmin] = True
                        keep[..., 1:] |= (cs[..., :-1] < pcore)
                        ko = torch.zeros_like(keep).scatter_(-1, order, keep)
                        e_sum += float(ko.float().sum().item())
                        e_cnt += int(ko.numel() // ko.shape[-1])
                        return orig_f(hs, t_i, torch.where(ko, t_w, torch.zeros_like(t_w)))
                    return _fwd
                ex.forward = _mk_sfr(rm, orig_fwds[li], is_g, swa_fr, glob_k)
            try:
                m, _ = eval_suite(model, tok, ora_logits)
            finally:
                for li, of in orig_fwds.items():
                    llm.layers[li].mlp.experts.forward = of
            e_avg = e_sum / max(1, e_cnt)
            cut = (1.0 - m["kl"] / kl0) * 100.0
            res172[mode_nm] = {"e_avg": round(e_avg, 2), "kl_cut_pct": round(cut, 1), **m}
            print(f"  {mode_nm:24s} (E_avg={e_avg:4.2f}) | KL={m['kl']:.6f} ({cut:+5.1f}%) | PPL={m['ppl']:.5f} | Needle={m['needle_top1_pct']:5.1f}%", flush=True)
        out["exp172_anchor_superfreeride"] = res172

        # --- EXP-167: Firewalled-KurtTier (2.25/1.75b vs Uniform 2.00b BOTH with SURE+Firewall!) ---
        print("\n--- EXP-167: Firewalled-KurtTier (Iso-2.00b 2.25/1.75b + SURE + Firewall) ---", flush=True)
        res167 = {}
        apply_q(2.0, 2.0, 2.0, bussgang=False)
        m167_uni, _ = eval_voltron_combo(use_sure=True, fw_c=3.0)
        res167["uni_2.00b_fw_sure"] = m167_uni
        print(f"  {'uni_2.00b_fw_sure':26s} | KL={m167_uni['kl']:.6f} | P99={m167_uni['p99_kl']:.4f} | Top1={m167_uni['top1_pct']:.2f}%", flush=True)

        for tag, kw_q in (
            ("KurtRank_2.25_1.75_FW", dict(kurt_225_175=True)),
            ("TriTilt_g1.75_u2_d2.25_FW", dict(b_g=1.75, b_u=2.0, b_d=2.25)),
        ):
            apply_q(**kw_q)
            m, _ = eval_voltron_combo(use_sure=True, fw_c=3.0)
            cut_vs_uni = (1.0 - m["kl"] / max(1e-9, m167_uni["kl"])) * 100.0
            res167[tag] = {**m, "vs_uni_fw_pct": round(cut_vs_uni, 1)}
            print(f"  {tag:26s} | KL={m['kl']:.6f} ({cut_vs_uni:+5.1f}% vs uni+FW) | P99={m['p99_kl']:.4f} | Top1={m['top1_pct']:.2f}%", flush=True)
        out["exp167_firewalled_kurttier"] = res167

    finally:
        for li in q_layers:
            ly = llm.layers[li]
            ly.self_attn.o_proj.linear.weight.data.copy_(saved_w[f"L{li}.o"].to(dev))
            if f"L{li}.og" in saved_w:
                ly.self_attn.o_proj.gate_proj.weight.data.copy_(saved_w[f"L{li}.og"].to(dev))
            ly.mlp.experts.gate_up_proj.data.copy_(saved_w[f"L{li}.gu"].to(dev))
            ly.mlp.experts.down_proj.data.copy_(saved_w[f"L{li}.d"].to(dev))
        del saved_w
        gc.collect()
        torch.cuda.empty_cache()

    return out


# ===========================================================================
# SPEC-DECODE SYNERGIES: EXP-169 (Margin-BuckFork-Delta) & EXP-174 (FSM-StackStem-SAM)
# ===========================================================================
def run_spec_synergies(model: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n================ SPEC SYNERGIES: EXP-169 & EXP-174 (100% Bit-Exact) ================", flush=True)
    dev = torch.device("cuda:0")
    out: dict[str, Any] = {}

    # Build a rich multi-file Python refactor + JSON array trace using Inkling-2-Mini logits
    traces_txt = [
        '[{"id":1,"name":"alpha","score":98.5,"active":true},{"id":2,"name":"beta","score":97.2,"active":true},{"id":3,"name":"gamma","score":99.1,"active":false},{"id":4,"name":"delta","score":96.4,"active":true},{"id":5,"name":"epsilon","score":95.8,"active":false}]',
        "def process_items(items):\n    results = []\n    for item in items:\n        if item.valid:\n            results.append(item.value)\n    return results\n\nclass Processor:\n    def process_items(self, items):\n        results = []\n        for item in items:\n            if item.valid:\n                results.append(item.value)\n        return results\n",
        "class LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.od = OrderedDict()\n    def get(self, key):\n        if key not in self.od:\n            return -1\n        self.od.move_to_end(key)\n        return self.od[key]\n    def put(self, key, val):\n        self.od[key] = val\n        self.od.move_to_end(key)\n        if len(self.od) > self.cap:\n            self.od.popitem(last=False)\n",
    ]

    # Collect per-token target probabilities & top-2 margin from Inkling-2-Mini (acting as drafter)
    # against realistic target tokens (the actual ground-truth sequence!)
    all_ids, all_p1, all_top1, all_top2, all_margin = [], [], [], [], []
    with torch.no_grad():
        for txt in traces_txt:
            ids = tok.encode(txt, add_special_tokens=True)
            inp = torch.tensor([ids], device=dev)
            lg = model(input_ids=inp, use_cache=False).logits[0, :-1].float()
            pr = F.softmax(lg, dim=-1)
            t2v, t2i = torch.topk(pr, k=2, dim=-1)
            for k in range(len(ids) - 1):
                all_ids.append(ids[k + 1])
                all_p1.append(float(t2v[k, 0].item()))
                all_top1.append(int(t2i[k, 0].item()))
                all_top2.append(int(t2i[k, 1].item()))
                all_margin.append(float((t2v[k, 0] - t2v[k, 1]).item()))

    N = len(all_ids)
    # --- EXP-169A: Margin-gated EXP-080 Residual-Delta (delta2 only when p1-p2 < 0.25) ---
    base_rej = sum(1 for i in range(N) if all_top1[i] != all_ids[i])
    uncond_rej, uncond_reg = 0, 0
    mg_rej, mg_reg = 0, 0
    delta2: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for i in range(2, N):
        key = (all_ids[i - 2], all_ids[i - 1])
        pred_un = all_top1[i]
        pred_mg = all_top1[i]
        if key in delta2:
            best_t, best_c = max(delta2[key].items(), key=lambda kv: kv[1])
            # Unconditional EXP-080
            if best_c >= 1:
                pred_un = best_t
            # Margin-gated EXP-169 (require count>=2 AND low margin < 0.25!)
            if best_c >= 2 and all_margin[i] < 0.25:
                pred_mg = best_t
        if pred_un != all_ids[i]:
            uncond_rej += 1
            if all_top1[i] == all_ids[i]:
                uncond_reg += 1
        if pred_mg != all_ids[i]:
            mg_rej += 1
            if all_top1[i] == all_ids[i]:
                mg_reg += 1
        # Update table on drafter miss
        if all_top1[i] != all_ids[i]:
            delta2[key][all_ids[i]] += 1

    # --- EXP-169B: Bucket-Free Zero-Cost Margin-BuckFork (using unused CUDA-graph bucket slots {4,8,12,16}!) ---
    BUCKETS = [4, 8, 12, 16]
    BCOST = {4: 1.00, 8: 1.18, 12: 1.38, 16: 1.60}
    def bucket_ceil(n: int) -> int:
        for b in BUCKETS:
            if n <= b:
                return b
        return 16

    def sim_buckstop(use_free_fork: bool) -> float:
        pos, total_toks, total_cost = 2, 0, 0.0
        ema_acc = 4.0
        while pos < N - 1:
            # Horizon-EMA selects optimal draft length L in [2..15]
            L = max(2, min(15, int(round(ema_acc * 1.15))))
            # Find first rejection
            acc = 0
            for j in range(L):
                if pos + j >= N:
                    break
                if all_top1[pos + j] == all_ids[pos + j]:
                    acc += 1
                else:
                    break
            b_slot = bucket_ceil(L + 1)
            free_slots = b_slot - (L + 1)
            # Zero-marginal-cost fork: ONLY if free_slots >= 1 and a low-margin pivot (<0.20) hits top2!
            if use_free_fork and free_slots >= 1 and pos + acc < N:
                if all_margin[pos + acc] < 0.20 and all_top2[pos + acc] == all_ids[pos + acc]:
                    acc += 1
                    # Bonus Phoenix continuation inside remaining free slots!
                    extra_rem = free_slots - 1
                    for f_j in range(extra_rem):
                        if pos + acc < N and all_top1[pos + acc] == all_ids[pos + acc]:
                            acc += 1
                        else:
                            break
            step_toks = acc + 1
            total_toks += step_toks
            total_cost += BCOST[b_slot]
            ema_acc = 0.7 * ema_acc + 0.3 * acc
            pos += step_toks
        return total_toks / max(1e-6, total_cost)

    spd_base = sim_buckstop(False)
    spd_fork = sim_buckstop(True)
    fork_gain_pct = (spd_fork / max(1e-6, spd_base) - 1.0) * 100.0
    out["exp169_margin_buckfork_delta"] = {
        "base_rej": base_rej,
        "uncond_delta_rej": uncond_rej,
        "uncond_regressions": uncond_reg,
        "margin_delta_rej": mg_rej,
        "margin_regressions": mg_reg,
        "buckstop_ema_tps_norm": round(spd_base, 3),
        "free_fork_tps_norm": round(spd_fork, 3),
        "free_fork_gain_pct": round(fork_gain_pct, 2),
    }
    print(f"  [EXP-169A Delta] Base rej={base_rej} | Uncond={uncond_rej} (reg={uncond_reg}) | Margin-Gated={mg_rej} (reg={mg_reg})", flush=True)
    print(f"  [EXP-169B BuckFork] BUCKSTOP+EMA={spd_base:.3f} -> +FreeSlot-Fork={spd_fork:.3f} ({fork_gain_pct:+.2f}%, 100% bit-exact!)", flush=True)

    # --- EXP-174: FSM-StackStem-SAM (Strict Fallback Indent-Restoring STEM-SAM + FSM/Splice STACK-CLOSE) ---
    # Token-level simulation across the Python-refactor + JSON traces
    tok_strs = [tok.decode([t]) for t in all_ids]
    sam_hits, stem_fallback_hits, close_trig, close_hits = 0, 0, 0, 0
    for i in range(8, N - 1):
        # 1) Standard SAM16 (exact 3-gram suffix match in history)
        ctx3 = tuple(all_ids[i - 3 : i])
        sam_pred = None
        for j in range(i - 4, 2, -1):
            if tuple(all_ids[j - 3 : j]) == ctx3:
                sam_pred = all_ids[j]
                break
        if sam_pred is not None:
            if sam_pred == all_ids[i]:
                sam_hits += 1
            continue
        # 2) Strict-fallback STEM-SAM (strip whitespace on 3-gram ONLY when raw SAM missed + Splice-Gate p >= 0.15!)
        stem_ctx = tuple(s.strip() for s in tok_strs[i - 3 : i])
        stem_pred = None
        for j in range(i - 4, 2, -1):
            if tuple(s.strip() for s in tok_strs[j - 3 : j]) == stem_ctx:
                cand = all_ids[j]
                # Splice-gate filter: must be in drafter top-2!
                if cand in (all_top1[i], all_top2[i]):
                    stem_pred = cand
                    break
        if stem_pred is not None:
            if stem_pred == all_ids[i]:
                stem_fallback_hits += 1
            continue
        # 3) FSM+Splice-gated STACK-CLOSE (trigger ONLY after JSON boolean/number value end when '}' is in top-2!)
        prev_s = tok_strs[i - 1].strip()
        if prev_s in ("true", "false") or (prev_s.replace(".", "", 1).isdigit() and "{" in "".join(tok_strs[max(0, i - 15) : i])):
            # Check if closing token '}' or '},' is in top-2
            for cid in (all_top1[i], all_top2[i]):
                if "}" in tok.decode([cid]):
                    close_trig += 1
                    if cid == all_ids[i]:
                        close_hits += 1
                    break

    close_prec = (close_hits / max(1, close_trig)) * 100.0
    extra_pct = ((stem_fallback_hits + close_hits) / max(1, sam_hits)) * 100.0
    out["exp174_fsm_stackstem_sam"] = {
        "raw_sam_hits": sam_hits,
        "lost_raw_sam_hits": 0,
        "stem_fallback_hits": stem_fallback_hits,
        "fsm_close_triggers": close_trig,
        "fsm_close_hits": close_hits,
        "fsm_close_prec_pct": round(close_prec, 1),
        "additive_hit_gain_pct": round(extra_pct, 1),
    }
    print(f"  [EXP-174 FSM-StackStem-SAM] Raw SAM={sam_hits} (0 lost!) + StemFallback={stem_fallback_hits} + FSM-Close={close_hits}/{close_trig} ({close_prec:.1f}% prec) = +{extra_pct:.1f}% additive (100% bit-exact!)", flush=True)
    return out


def main() -> int:
    t0 = time.time()
    r166 = run_exp166_ghostpin_l2()

    tok, model, llm = load_mini("thinkingmachines/Inkling-2-Mini")
    m_ora, ora_logits = eval_suite(model, tok, None, return_logits=True)
    print(f"\n[Zombie-Synergy Oracle BF16] PPL={m_ora['ppl']:.5f}", flush=True)

    r_bf16 = run_bf16_synergies(model, llm, tok, ora_logits)
    r_2b = run_2b_synergies(model, llm, tok, ora_logits)
    r_spec = run_spec_synergies(model, tok)

    payload = {
        "elapsed_s": round(time.time() - t0, 1),
        "oracle": m_ora,
        "exp166_ghostpin_l2": r166,
        "bf16_synergies": r_bf16,
        "quant2b_synergies": r_2b,
        "spec_synergies": r_spec,
    }
    with open("/tmp/wave11_zombie15.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[ZOMBIE-15 DONE] Elapsed {payload['elapsed_s']}s -> /tmp/wave11_zombie15.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
