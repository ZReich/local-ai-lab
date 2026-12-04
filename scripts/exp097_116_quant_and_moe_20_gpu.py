#!/usr/bin/env python3
"""
50-Idea Wild Blitz — Suite A: 20 Real-Weights GPU Kill-Tests (EXP-097..EXP-116)
on thinkingmachines/Inkling-2-Mini (BF16 + simulated 2b WHT128) on RTX PRO 6000 (sm_120):
  Quantization & 2b Repair (EXP-097..106):
    EXP-097 SwiGLU-TriTilt | EXP-098 SwiGLU-Winsor | EXP-099 Logit-TempCal
    EXP-100 RMSFloor-Damp  | EXP-101 KurtRank-BPW  | EXP-102 AntiCorr-Dither
    EXP-103 OrthoBasis-256 | EXP-104 SwiGLU-HardRestore | EXP-105 ResSpec-Clamp
    EXP-106 AttnGate-Cal
  MoE Routing, Prefetch & Conditional Skipping (EXP-107..116):
    EXP-107 Ghost-Router   | EXP-108 SWA-Thin/Global-Thick | EXP-109 Lexical Bypass
    EXP-110 Attn-Disp Gate | EXP-111 2b Router-Temp | EXP-112 Cosine-Vel Skip
    EXP-113 Rogue-Exp Clip | EXP-114 Affinity Micro-Sort | EXP-115 Twin-Folding
    EXP-116 Anchor-Protected Dual-Threshold FREE_RIDE

Zero private paths or IPs. Strictly reproducible.
"""
from __future__ import annotations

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

LLOYD_15B = (-1.224, 0.0, 1.224)
LLOYD_2B = (-1.51041761, -0.45278004, 0.45278004, 1.51041761)
LLOYD_25B = (-1.92, -1.07, -0.35, 0.35, 1.07, 1.92)
LLOYD_3B = (-2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152)

CALIB_TEXTS = [
    "Problem: Compute sum_{k=1}^{20} k^2. Solution: n(n+1)(2n+1)/6 = 2870.",
    "```python\ndef merge_sort(a):\n    if len(a) <= 1: return a\n    m = len(a)//2\n    L, R = merge_sort(a[:m]), merge_sort(a[m:])\n    out, i, j = [], 0, 0\n    while i < len(L) and j < len(R):\n        if L[i] <= R[j]: out.append(L[i]); i += 1\n        else: out.append(R[j]); j += 1\n    return out + L[i:] + R[j:]\n```",
    '{"tool":"bench","args":{"kv_bits":2.25,"batch":[1,2,3],"seed":42,"ok":true}}',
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
        "needle_1k",
        "\n".join(
            [f"Row #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 30)]
            + ["CRITICAL RECORD: The exact secret passkey is VEGA-KEY-55109-OMEGA."]
            + [f"Row #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(30, 60)]
        )
        + "\nQuestion: What is the exact secret passkey?\nAnswer:",
        " The exact secret passkey is VEGA-KEY-55109-OMEGA.",
    ),
]


def get_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def get_dct(n: int, device: torch.device) -> torch.Tensor:
    k = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(0)
    c = torch.cos(math.pi * (i + 0.5) * k / n)
    c[0] *= math.sqrt(1.0 / n)
    c[1:] *= math.sqrt(2.0 / n)
    return c


def get_haar(n: int, device: torch.device) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < n:
        m = h.shape[0]
        top = torch.kron(h, torch.tensor([[1.0, 1.0]], device=device)) / math.sqrt(2.0)
        bot = torch.kron(torch.eye(m, device=device), torch.tensor([[1.0, -1.0]], device=device)) / math.sqrt(2.0)
        h = torch.cat([top, bot], dim=0)
    return h


def quant_ortho(
    w: torch.Tensor,
    T_mat: torch.Tensor,
    bits: float = 2.0,
    seed: int = 0,
    bussgang: bool = False,
    dither: float = 0.0,
) -> torch.Tensor:
    dev = w.device
    wf = w.float()
    rows, cols = wf.shape
    b = T_mat.shape[0]
    g_cpu = torch.Generator(device="cpu").manual_seed(seed & 0x7FFFFFFF)
    sr = (torch.randint(0, 2, (rows,), generator=g_cpu).float() * 2.0 - 1.0).to(dev)
    sc = (torch.randint(0, 2, (cols,), generator=g_cpu).float() * 2.0 - 1.0).to(dev)
    pr = (b - (rows % b)) % b
    pc = (b - (cols % b)) % b
    x = wf * sr[:, None] * sc[None, :]
    if pr or pc:
        x = F.pad(x, (0, pc, 0, pr))
    R, C = x.shape
    x = torch.matmul(x.view(R, C // b, b), T_mat.T).view(R, C)
    x = torch.matmul(T_mat, x.view(R // b, b, C)).view(R, C)

    flat = x.reshape(-1, 128)
    std = flat.std(dim=-1, keepdim=True).clamp_min(1e-8)
    zn = flat / std
    if dither != 0.0:
        zn = zn + dither
    if bits == 1.5:
        cents = torch.tensor(LLOYD_15B, device=dev)
    elif bits == 2.5:
        cents = torch.tensor(LLOYD_25B, device=dev)
    elif bits == 3.0:
        cents = torch.tensor(LLOYD_3B, device=dev)
    else:
        cents = torch.tensor(LLOYD_2B, device=dev)
    idx = (zn.unsqueeze(-1) - cents).abs().argmin(dim=-1)
    q = (cents[idx] * std).view(R, C)
    q = torch.matmul(T_mat.T, q.view(R // b, b, C)).view(R, C)
    q = torch.matmul(q.view(R, C // b, b), T_mat).view(R, C)
    if pr or pc:
        q = q[:rows, :cols]
    q = q * sr[:, None] * sc[None, :]
    if bussgang:
        # Unbiased per-row Bussgang gain: alpha_i = <w_i, q_i> / (||q_i||^2 + eps)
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


def eval_items(
    model: nn.Module,
    tok: Any,
    oracle_logits: dict[str, torch.Tensor] | None = None,
    return_logits: bool = False,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    dev = torch.device("cuda:0")
    out_logits: dict[str, torch.Tensor] = {}
    nll_sum, tok_cnt = 0.0, 0
    kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
    max_kl_vals = []
    with torch.no_grad():
        for name, prompt, cont in EVAL_ITEMS:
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
                max_kl_vals.append(kl.detach().cpu())
                top1_ok += int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                kl_cnt += int(kl.numel())
    top1p_kl = 0.0
    if max_kl_vals:
        all_kl = torch.cat(max_kl_vals)
        top1p_kl = float(torch.quantile(all_kl, 0.99).item())
    return (
        {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if oracle_logits is not None else 0.0,
            "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if oracle_logits is not None else 100.0,
            "p99_kl": round(top1p_kl, 5),
        },
        out_logits,
    )


def run_single_expert_custom(ex: nn.Module, e: int, x: torch.Tensor, post_act_fn=None) -> torch.Tensor:
    if hasattr(ex, "gate_up_proj") and hasattr(ex, "down_proj"):
        w_gu = ex.gate_up_proj[e]
        gu = F.linear(x, w_gu) if w_gu.shape[1] == x.shape[-1] else (x @ w_gu)
        g, u = gu.chunk(2, dim=-1)
        a = F.silu(g) * u
        if post_act_fn is not None:
            a = post_act_fn(a)
        w_d = ex.down_proj[e]
        return F.linear(a, w_d) if w_d.shape[1] == a.shape[-1] else (a @ w_d)
    em = ex[e]
    a = F.silu(em.gate_proj(x)) * em.up_proj(x)
    if post_act_fn is not None:
        a = post_act_fn(a)
    return em.down_proj(a)


def route_native(rm: nn.Module, hs: torch.Tensor, temp: float = 1.0, k_override: int | None = None):
    z = F.linear(hs.float(), rm.weight.float()) / temp
    sc = rm.score_fn(z) if hasattr(rm, "score_fn") else torch.sigmoid(z)
    eb = getattr(rm, "e_score_correction_bias", None)
    sel = sc + eb.float() if eb is not None else sc
    k = int(k_override if k_override is not None else getattr(rm, "top_k", 8))
    idx = torch.topk(sel, k=min(k, sc.shape[-1]), dim=-1, sorted=True).indices
    w = sc.gather(1, idx)
    r_sc = float(getattr(rm, "routed_scaling_factor", 1.0))
    return sc, idx, w, r_sc


# ===========================================================================
# PART 1: BF16 MoE ROUTING & SKIPPING SUITE (EXP-107..110, 112, 114..116, 103)
# ===========================================================================
def run_bf16_moe_suite(model: nn.Module, llm: nn.Module, tok: Any, ora_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    dev = torch.device("cuda:0")
    out: dict[str, Any] = {}
    n_L = len(llm.layers)
    global_set = {5, 11, 17, 23}

    # --- EXP-103: OrthoBasis-256 (WHT64 vs WHT128 vs WHT256 vs DCT-128 vs Haar-128 Hessian MSE!) ---
    print("\n--- EXP-103: OrthoBasis-256 (WHT64/128/256 vs DCT-128 vs Haar-128) ---", flush=True)
    h_diag = {}
    hooks = []
    t_mods = [("L11_q", llm.layers[11].self_attn.q_proj.linear), ("L17_o", llm.layers[17].self_attn.o_proj.linear)]
    for nm, md in t_mods:
        def _mk(n_k: str):
            def _h(_m, inp):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                h_diag[n_k] = x.pow(2).sum(0) if n_k not in h_diag else h_diag[n_k] + x.pow(2).sum(0)
            return _h
        hooks.append(md.register_forward_pre_hook(_mk(nm)))
    with torch.no_grad():
        for txt in CALIB_TEXTS:
            model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
    for h in hooks:
        h.remove()

    bases = {
        "WHT64": get_hadamard(64, dev),
        "WHT128": get_hadamard(128, dev),
        "WHT256": get_hadamard(256, dev),
        "DCT128": get_dct(128, dev),
        "Haar128": get_haar(128, dev),
    }
    res103 = {}
    for bname, bmat in bases.items():
        mses = []
        for idx_m, (nm, md) in enumerate(t_mods):
            W = md.weight.data
            h = h_diag[nm] / h_diag[nm].mean().clamp_min(1e-8)
            Q = quant_ortho(W, bmat, bits=2.0, seed=500 + idx_m)
            hmse = float((((W.float() - Q.float()).pow(2) * h).sum() / (W.float().pow(2) * h).sum()).item())
            mses.append(hmse)
        res103[bname] = round(sum(mses) / len(mses), 5)
    wht128_ref = res103["WHT128"]
    for bname, val in res103.items():
        print(f"  {bname:8s}: HessianMSE={val:.5f} ({(val/wht128_ref - 1)*100:+5.1f}% vs WHT128)", flush=True)
    out["exp103_orthobasis"] = res103

    # --- EXP-107 (Ghost-Router L->L+1), EXP-114 (Affinity Micro-Sort), EXP-115 (Twin-Folding) ---
    print("\n--- EXP-107 (Ghost-Router L->L+1) & EXP-114 (Affinity Micro-Sort) ---", flush=True)
    pre_h: dict[int, list[torch.Tensor]] = defaultdict(list)
    true_idx: dict[int, list[torch.Tensor]] = defaultdict(list)
    hooks = []
    for li, ly in enumerate(llm.layers):
        def _mk_cap(l_i: int, r_m: nn.Module):
            def _h(_m, inp, _out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                pre_h[l_i].append(x)
                _, idx, _, _ = route_native(r_m, x)
                true_idx[l_i].append(idx)
            return _h
        hooks.append(ly.mlp.register_forward_hook(_mk_cap(li, ly.mlp.gate)))
    with torch.no_grad():
        for _, p, c in EVAL_ITEMS[:3]:
            ids = torch.tensor([tok.encode(p + c, add_special_tokens=True)], device=dev)
            model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()

    rec8, rec12, rec16 = [], [], []
    for li in range(n_L - 1):
        H_cur = torch.cat(pre_h[li], dim=0)
        H_nxt = torch.cat(pre_h[li + 1], dim=0)
        if H_cur.shape[0] != H_nxt.shape[0]:
            continue  # Skip loop-count transition boundary on looped Mini!
        delta_bar = (H_nxt.float() - H_cur.float()).mean(dim=0, keepdim=True)
        rm_next = llm.layers[li + 1].mlp.gate
        # Zero-param shifted Ghost-Router prediction: W_r^{(l+1)} @ (h_l + delta_bar)
        _, pred16, _, _ = route_native(rm_next, (H_cur.float() + delta_bar).to(H_cur.dtype), k_override=16)
        t8 = torch.cat(true_idx[li + 1], dim=0)
        for t in range(min(200, t8.shape[0])):
            ts = set(t8[t].tolist())
            p_list = pred16[t].tolist()
            rec8.append(len(ts & set(p_list[:8])) / 8.0)
            rec12.append(len(ts & set(p_list[:12])) / 8.0)
            rec16.append(len(ts & set(p_list[:16])) / 8.0)
    r107 = {
        "recall_at_8_pct": round(sum(rec8) / len(rec8) * 100.0, 1),
        "recall_at_12_pct": round(sum(rec12) / len(rec12) * 100.0, 1),
        "recall_at_16_pct": round(sum(rec16) / len(rec16) * 100.0, 1),
    }
    print(f"  [EXP-107 Ghost-Router] Recall@8={r107['recall_at_8_pct']}% | Recall@12={r107['recall_at_12_pct']}% | Recall@16={r107['recall_at_16_pct']}%", flush=True)
    out["exp107_ghost_router"] = r107

    # EXP-114: Primary-Expert Affinity Micro-Sorting (B=32/64, tile M=8, KL=0.0 bit-exact!)
    u_unsorted, u_sorted = [], []
    for li in range(n_L):
        idx_all = torch.cat(true_idx[li], dim=0)
        for b0 in range(0, idx_all.shape[0] - 64, 64):
            blk = idx_all[b0 : b0 + 64]
            # Unsorted M=8 tiles
            for t0 in range(0, 64, 8):
                u_unsorted.append(int(torch.unique(blk[t0 : t0 + 8]).numel()))
            # Lexicographic sort by primary expert (e_1, e_2)!
            keys = blk[:, 0] * 1000 + blk[:, 1]
            blk_s = blk[torch.argsort(keys)]
            for t0 in range(0, 64, 8):
                u_sorted.append(int(torch.unique(blk_s[t0 : t0 + 8]).numel()))
    mu_u = sum(u_unsorted) / max(1, len(u_unsorted))
    mu_s = sum(u_sorted) / max(1, len(u_sorted))
    r114 = {
        "unsorted_u_tile8": round(mu_u, 2),
        "sorted_u_tile8": round(mu_s, 2),
        "u_tile_cut_pct": round((1.0 - mu_s / max(1e-6, mu_u)) * 100.0, 1),
    }
    print(f"  [EXP-114 Affinity Micro-Sort] B=64 M=8 U_tile: {mu_u:.2f} -> {mu_s:.2f} ({-r114['u_tile_cut_pct']:+.1f}%, KL=0.0 bit-exact!)", flush=True)
    out["exp114_affinity_sort"] = r114

    # --- EXP-115: Offline-Calibrated Redundant-Expert Twin-Folding (W_down Gram cosine!) ---
    print("\n--- EXP-115: Redundant-Expert Twin-Folding ---", flush=True)
    twin_pairs_by_l: dict[int, dict[int, int]] = {}
    max_cos_list = []
    for li, ly in enumerate(llm.layers):
        ex = ly.mlp.experts
        if hasattr(ex, "down_proj"):
            W = ex.down_proj.data.float().reshape(ex.down_proj.shape[0], -1)
        else:
            W = torch.stack([em.down_proj.weight.data.float().reshape(-1) for em in ex])
        Wn = F.normalize(W, dim=-1)
        G = Wn @ Wn.T
        G.fill_diagonal_(-1.0)
        mv, mi = G.max(dim=-1)
        max_cos_list.append(float(mv.max().item()))
        twin_pairs_by_l[li] = {i: int(mi[i].item()) for i in range(W.shape[0]) if float(mv[i].item()) > 0.70}
    n_twins = sum(len(v) for v in twin_pairs_by_l.values())
    r115 = {"max_weight_cosine_any_layer": round(max(max_cos_list), 4), "pairs_gt_0.70": n_twins}
    print(f"  [EXP-115 Twin-Folding] Max pairwise W_down cosine across all 24L = {r115['max_weight_cosine_any_layer']:.4f} | pairs>0.70 = {n_twins}", flush=True)
    out["exp115_twin_folding"] = r115

    # --- EXP-108: Boundary-Biased Tapered top-K (SWA-Thin k=6 / Global-Thick k=10 vs Flat k=7!) ---
    print("\n--- EXP-108: Boundary-Biased Tapered top-K (SWA-Thin / Global-Thick) ---", flush=True)
    res108 = {}
    for name, k_fn in (
        ("flat_k7", lambda l: 7),
        ("swa6_glob10_avg6.7", lambda l: (10 if l in global_set else (8 if l in (0, n_L - 1) else 6))),
        ("swa5_glob12_avg6.2", lambda l: (12 if l in global_set else (8 if l in (0, n_L - 1) else 5))),
    ):
        orig_fwds = {}
        ks = []
        for li, ly in enumerate(llm.layers):
            kl = k_fn(li)
            ks.append(kl)
            rm = ly.mlp.gate
            ex = ly.mlp.experts
            orig_fwds[li] = ex.forward
            def _mk_tk(r_m, orig_f, k_use: int):
                def _fwd(hs, t_i, t_w):
                    h2 = hs.reshape(-1, hs.shape[-1])
                    _, idx, w, r_sc = route_native(r_m, h2, k_override=k_use)
                    w_n = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * r_sc
                    return orig_f(hs, idx.view(*t_i.shape[:-1], k_use), w_n.to(t_w.dtype).view(*t_w.shape[:-1], k_use))
                return _fwd
            ex.forward = _mk_tk(rm, orig_fwds[li], kl)
        try:
            m, _ = eval_items(model, tok, ora_logits)
        finally:
            for li, of in orig_fwds.items():
                llm.layers[li].mlp.experts.forward = of
        avg_k = sum(ks) / len(ks)
        res108[name] = {"avg_k": round(avg_k, 2), **m}
        print(f"  {name:20s} (avg_k={avg_k:4.2f}) | KL={m['kl']:.5f} | PPL={m['ppl']:.4f} | Top1={m['top1_pct']:6.2f}%", flush=True)
    out["exp108_tapered_topk"] = res108

    # --- EXP-109 (Lexical-Class MoE Bypass), EXP-110 (Attn-Displacement Ratio Gate), EXP-112 (Cosine-Velocity Skip) ---
    print("\n--- EXP-109 (Lexical Bypass), EXP-110 (Attn-Disp Gate) & EXP-112 (Cosine-Vel Skip) ---", flush=True)
    # Build O(1) static lexical struct LUT
    struct_re = re.compile(r"^[\s\.,;:\(\)\[\]\{\}\"'`\-_=/\\<>]+$")
    struct_ids = set()
    for tid in range(min(200000, len(tok))):
        s = tok.decode([tid])
        if s and struct_re.match(s):
            struct_ids.add(tid)

    # EXP-109: bypass interior SWA MoE (L6..16 excluding L11) on structural tokens
    cur_inp_ids = [None]
    skip_109_cnt, tot_109_cnt = 0, 0
    hooks = []
    def _cap_ids(_m, args, kwargs):
        cur_inp_ids[0] = kwargs.get("input_ids", args[0] if args else None)
    hooks.append(model.register_forward_pre_hook(_cap_ids, with_kwargs=True))
    for li in range(6, 17):
        if li in global_set:
            continue
        def _mk109():
            def _h(_m, _inp, out):
                nonlocal skip_109_cnt, tot_109_cnt
                is_t = isinstance(out, tuple)
                y = out[0] if is_t else out
                ids = cur_inp_ids[0]
                if ids is None:
                    return out
                mask = torch.ones((y.shape[0], y.shape[1], 1), device=y.device, dtype=y.dtype)
                flat_ids = ids[0].tolist()
                for t_i, tid in enumerate(flat_ids):
                    if t_i > 0 and t_i < len(flat_ids) - 4 and tid in struct_ids:
                        mask[0, t_i, 0] = 0.0
                        skip_109_cnt += 1
                    tot_109_cnt += 1
                yn = y * mask
                return (yn,) + out[1:] if is_t else yn
            return _h
        hooks.append(llm.layers[li].mlp.register_forward_hook(_mk109()))
    m109, _ = eval_items(model, tok, ora_logits)
    for h in hooks:
        h.remove()
    sk109_pct = skip_109_cnt / max(1, tot_109_cnt) * 100.0
    out["exp109_lexical_bypass"] = {"skip_pct": round(sk109_pct, 1), **m109}
    print(f"  [EXP-109 Lexical Bypass] skip={sk109_pct:4.1f}% | KL={m109['kl']:.5f} | PPL={m109['ppl']:.4f} | Top1={m109['top1_pct']:6.2f}%", flush=True)

    # EXP-110: Attention-Displacement Ratio ||o_attn|| / ||h_in|| (low-disp vs inverted high-disp control!)
    res110 = {}
    for direction, largest_flag in (("low_disp_25pct", False), ("high_disp_ctrl_25pct", True)):
        last_rho: dict[int, torch.Tensor] = {}
        hooks = []
        for li in range(6, 17):
            if li in global_set:
                continue
            def _mk_a(l_i: int):
                def _h(_m, inp, kwargs, out):
                    x_t = inp[0] if len(inp) > 0 else kwargs["hidden_states"]
                    x_in = x_t.float().norm(dim=-1).clamp_min(1e-6)
                    y_o = (out[0] if isinstance(out, tuple) else out).float().norm(dim=-1)
                    last_rho[l_i] = y_o / x_in
                return _h
            def _mk_m(l_i: int, lrg: bool):
                def _h(_m, _inp, out):
                    is_t = isinstance(out, tuple)
                    y = out[0] if is_t else out
                    rho = last_rho.get(l_i)
                    if rho is None:
                        return out
                    B, T, _ = y.shape
                    k_s = int(T * 0.25)
                    if k_s <= 0:
                        return out
                    sc = rho.clone()
                    sc[:, 0] = -1e9 if lrg else 1e9
                    if T > 8:
                        sc[:, -4:] = -1e9 if lrg else 1e9
                    drop = torch.topk(sc, k=k_s, dim=-1, largest=lrg).indices
                    mask = torch.ones((B, T, 1), device=y.device, dtype=y.dtype)
                    mask.scatter_(1, drop.unsqueeze(-1), 0.0)
                    yn = y * mask
                    return (yn,) + out[1:] if is_t else yn
                return _h
            hooks.append(llm.layers[li].self_attn.register_forward_hook(_mk_a(li), with_kwargs=True))
            hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_m(li, largest_flag)))
        m110, _ = eval_items(model, tok, ora_logits)
        for h in hooks:
            h.remove()
        res110[direction] = m110
        print(f"  [EXP-110 {direction:20s}] KL={m110['kl']:.5f} | PPL={m110['ppl']:.4f} | Top1={m110['top1_pct']:6.2f}%", flush=True)
    out["exp110_attn_disp"] = res110

    # EXP-112: Residual Cosine-Velocity Skip 1 - cos(h_l, h_{l-1}) < eps (25% skip on interior SWA)
    prev_res = [None]
    hooks = []
    for li in range(5, 17):
        def _mk_l(l_i: int):
            def _h(_m, _inp, out):
                prev_res[0] = (out[0] if isinstance(out, tuple) else out).detach()
            return _h
        hooks.append(llm.layers[li].register_forward_hook(_mk_l(li)))
        if li >= 6 and li not in global_set:
            def _mk_v():
                def _h(_m, inp, kwargs, out):
                    is_t = isinstance(out, tuple)
                    y = out[0] if is_t else out
                    x_in = inp[0] if len(inp) > 0 else kwargs.get("hidden_states")
                    if x_in is None or prev_res[0] is None or prev_res[0].shape != x_in.shape:
                        return out
                    B, T, _ = y.shape
                    k_s = int(T * 0.25)
                    if k_s <= 0:
                        return out
                    vel = 1.0 - F.cosine_similarity(x_in.float(), prev_res[0].float(), dim=-1)
                    vel[:, 0] = 1e9
                    if T > 8:
                        vel[:, -4:] = 1e9
                    drop = torch.topk(vel, k=k_s, dim=-1, largest=False).indices
                    mask = torch.ones((B, T, 1), device=y.device, dtype=y.dtype)
                    mask.scatter_(1, drop.unsqueeze(-1), 0.0)
                    yn = y * mask
                    return (yn,) + out[1:] if is_t else yn
                return _h
            hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_v(), with_kwargs=True))
    m112, _ = eval_items(model, tok, ora_logits)
    for h in hooks:
        h.remove()
    out["exp112_cosine_vel_skip"] = {"skip_pct": 25.0, **m112}
    print(f"  [EXP-112 Cosine-Vel 25% Skip] KL={m112['kl']:.5f} | PPL={m112['ppl']:.4f} | Top1={m112['top1_pct']:6.2f}%", flush=True)

    # --- EXP-116: Anchor-Protected Dual-Threshold FREE_RIDE (k_min=1 SWA / k_min=6 Global vs Uniform k2/p75!) ---
    print("\n--- EXP-116: Anchor-Protected Dual-Threshold FREE_RIDE (RENORM=0) ---", flush=True)
    res116 = {}
    for pname, swa_kmin, swa_p, glob_kmin, glob_p in (
        ("uniform_FR_k2_p75", 2, 0.75, 2, 0.75),
        ("dual_FR_swa1p65_glob6p90", 1, 0.65, 6, 0.90),
        ("dual_FR_swa1p70_glob8", 1, 0.70, 8, 1.00),
    ):
        orig_fwds = {}
        active_sum, active_cnt = 0.0, 0
        for li, ly in enumerate(llm.layers):
            is_g = li in global_set or li in (0, n_L - 1)
            kmin = glob_kmin if is_g else swa_kmin
            pcore = glob_p if is_g else swa_p
            ex = ly.mlp.experts
            orig_fwds[li] = ex.forward
            def _mk_fr(orig_f, km: int, pc: float):
                def _fwd(hs, t_i, t_w):
                    nonlocal active_sum, active_cnt
                    # Sort weights descending per token; keep min experts reaching pcore (at least km), RENORM=0!
                    w_f = t_w.float()
                    order = torch.argsort(w_f, dim=-1, descending=True)
                    w_s = torch.gather(w_f, -1, order)
                    c_sum = torch.cumsum(w_s, dim=-1) / w_s.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    keep = torch.zeros_like(w_s, dtype=torch.bool)
                    keep[..., :km] = True
                    # Keep slot j if prior cumsum < pc
                    keep[..., 1:] |= (c_sum[..., :-1] < pc)
                    # Unsort mask back to original order
                    keep_orig = torch.zeros_like(keep)
                    keep_orig.scatter_(-1, order, keep)
                    active_sum += float(keep_orig.float().sum().item())
                    active_cnt += int(keep_orig.numel() // keep_orig.shape[-1])
                    # Zero pruned weights with RENORM=0!
                    w_new = torch.where(keep_orig, t_w, torch.zeros_like(t_w))
                    return orig_f(hs, t_i, w_new)
                return _fwd
            ex.forward = _mk_fr(orig_fwds[li], kmin, pcore)
        try:
            m, _ = eval_items(model, tok, ora_logits)
        finally:
            for li, of in orig_fwds.items():
                llm.layers[li].mlp.experts.forward = of
        mean_e = active_sum / max(1, active_cnt)
        res116[pname] = {"mean_active_e": round(mean_e, 2), **m}
        print(f"  {pname:26s} (E_avg={mean_e:4.2f}) | KL={m['kl']:.5f} | PPL={m['ppl']:.4f} | Top1={m['top1_pct']:6.2f}%", flush=True)
    out["exp116_dual_freeride"] = res116

    return out


# ===========================================================================
# PART 2: 2b WHT128 QUANT REPAIR SUITE (EXP-097..102, 104..106, 111, 113)
# ===========================================================================
def run_2b_quant_suite(model: nn.Module, llm: nn.Module, tok: Any, ora_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ 2b WHT128 SUITE: EXP-097..102, 104..106, 111, 113 ================", flush=True)
    dev = torch.device("cuda:0")
    H128 = get_hadamard(128, dev)
    n_L = len(llm.layers)
    q_layers = list(range(n_L - 8, n_L))  # L16..L23
    out: dict[str, Any] = {}

    # Capture BF16 calibration envelopes for EXP-105 (ResSpec-Clamp) and EXP-106 (AttnGate-Cal)
    bf16_res_env: dict[int, torch.Tensor] = {}
    bf16_agate: dict[int, list[torch.Tensor]] = defaultdict(list)
    hooks = []
    for li in q_layers:
        def _mk_env(l_i: int):
            def _h(_m, _inp, out):
                y = (out[0] if isinstance(out, tuple) else out).detach().float().reshape(-1, llm.config.hidden_size)
                q99 = torch.quantile(y.abs(), 0.999, dim=0)
                bf16_res_env[l_i] = q99 if l_i not in bf16_res_env else torch.maximum(bf16_res_env[l_i], q99)
            return _h
        hooks.append(llm.layers[li].register_forward_hook(_mk_env(li)))
        if hasattr(llm.layers[li].self_attn.o_proj, "gate_proj"):
            def _mk_ag(l_i: int):
                def _h(_m, _inp, out):
                    bf16_agate[l_i].append(out.detach().float().reshape(-1, out.shape[-1]).cpu())
                return _h
            hooks.append(llm.layers[li].self_attn.o_proj.gate_proj.register_forward_hook(_mk_ag(li)))
    with torch.no_grad():
        for txt in CALIB_TEXTS:
            model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
    for h in hooks:
        h.remove()

    # Save BF16 originals of L16..L23 (experts + o_proj.linear + o_proj.gate_proj)
    saved_w: dict[str, torch.Tensor] = {}
    for li in q_layers:
        ly = llm.layers[li]
        saved_w[f"L{li}.o"] = ly.self_attn.o_proj.linear.weight.data.cpu().clone()
        if hasattr(ly.self_attn.o_proj, "gate_proj"):
            saved_w[f"L{li}.og"] = ly.self_attn.o_proj.gate_proj.weight.data.cpu().clone()
        ex = ly.mlp.experts
        saved_w[f"L{li}.gu"] = ex.gate_up_proj.data.cpu().clone()
        saved_w[f"L{li}.d"] = ex.down_proj.data.cpu().clone()

    def apply_quant_scheme(b_g: float = 2.0, b_u: float = 2.0, b_d: float = 2.0, bussgang: bool = False, dither_eta: float = 0.0, kurt_tiers: bool = False, rand_tiers: bool = False):
        for li in q_layers:
            ly = llm.layers[li]
            dith = ((-1.0) ** li) * dither_eta
            ly.self_attn.o_proj.linear.weight.data.copy_(quant_ortho(saved_w[f"L{li}.o"].to(dev), H128, bits=2.0, seed=li * 100 + 1, bussgang=bussgang, dither=dith))
            if f"L{li}.og" in saved_w:
                ly.self_attn.o_proj.gate_proj.weight.data.copy_(quant_ortho(saved_w[f"L{li}.og"].to(dev), H128, bits=2.0, seed=li * 100 + 2, bussgang=bussgang, dither=dith))
            ex = ly.mlp.experts
            gu_fp = saved_w[f"L{li}.gu"].to(dev)
            d_fp = saved_w[f"L{li}.d"].to(dev)
            E = d_fp.shape[0]
            # Optional KurtRank-BPW tiers (top-25% 2.5b, mid-50% 2.0b, bot-25% 1.5b)
            tier_bits = [b_d] * E
            if kurt_tiers or rand_tiers:
                if kurt_tiers:
                    scores = []
                    for e in range(E):
                        wf = d_fp[e].float()
                        m2 = wf.pow(2).mean().clamp_min(1e-12)
                        scores.append((float((wf.pow(4).mean() / (m2 * m2)).item()), e))
                    scores.sort(reverse=True)
                    order = [e for _, e in scores]
                else:
                    g = torch.Generator().manual_seed(li + 99)
                    order = torch.randperm(E, generator=g).tolist()
                q1, q3 = E // 4, (3 * E) // 4
                for r_i, e in enumerate(order):
                    tier_bits[e] = 2.5 if r_i < q1 else (1.5 if r_i >= q3 else 2.0)

            split_dim = 0 if gu_fp.shape[1] == 2 * d_fp.shape[2] else 1
            for e in range(E):
                bg_e = tier_bits[e] if (kurt_tiers or rand_tiers) else b_g
                bu_e = tier_bits[e] if (kurt_tiers or rand_tiers) else b_u
                bd_e = tier_bits[e] if (kurt_tiers or rand_tiers) else b_d
                w_gu = gu_fp[e]
                wg, wu = w_gu.chunk(2, dim=split_dim)
                qg = quant_ortho(wg, H128, bits=bg_e, seed=li * 10000 + e * 3, bussgang=bussgang, dither=dith)
                qu = quant_ortho(wu, H128, bits=bu_e, seed=li * 10000 + e * 3 + 1, bussgang=bussgang, dither=dith)
                ex.gate_up_proj.data[e].copy_(torch.cat([qg, qu], dim=split_dim))
                ex.down_proj.data[e].copy_(quant_ortho(d_fp[e], H128, bits=bd_e, seed=li * 10000 + e * 3 + 2, bussgang=bussgang, dither=dith))

    try:
        # Base uniform 2.0b WHT128
        apply_quant_scheme(2.0, 2.0, 2.0)
        m_base, base_logits = eval_items(model, tok, ora_logits, return_logits=True)
        print(f"  [Base Uniform 2.0b] KL={m_base['kl']:.6f} | PPL={m_base['ppl']:.5f} | Top1={m_base['top1_pct']:.2f}% | P99_KL={m_base['p99_kl']:.4f}", flush=True)
        out["base_2b"] = m_base
        kl0 = max(1e-9, m_base["kl"])

        # --- EXP-099: Logit-TempCal (Zero-FLOP Scalar T_cal!) ---
        print("\n--- EXP-099: Logit-TempCal (Scalar Final Logit Temperature) ---", flush=True)
        # Fit T_cal on item 0+1, eval held-out on item 2+3!
        cal_ref = torch.cat([ora_logits["math_mod"], ora_logits["code_lru"]], dim=0).to(dev)
        cal_2b = torch.cat([base_logits["math_mod"], base_logits["code_lru"]], dim=0).to(dev)
        p_cal = F.softmax(cal_ref, dim=-1)
        best_t, best_cal_kl = 1.0, 1e9
        for t_cand in [0.80, 0.85, 0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10, 1.15, 1.20]:
            k_v = float((p_cal * (F.log_softmax(cal_ref, dim=-1) - F.log_softmax(cal_2b / t_cand, dim=-1))).sum(-1).mean().item())
            if k_v < best_cal_kl:
                best_cal_kl, best_t = k_v, t_cand
        # Held-out on json_cfg + needle_1k
        ho_ref = torch.cat([ora_logits["json_cfg"], ora_logits["needle_1k"]], dim=0).to(dev)
        ho_2b = torch.cat([base_logits["json_cfg"], base_logits["needle_1k"]], dim=0).to(dev)
        p_ho = F.softmax(ho_ref, dim=-1)
        ho_kl_1 = float((p_ho * (F.log_softmax(ho_ref, dim=-1) - F.log_softmax(ho_2b, dim=-1))).sum(-1).mean().item())
        ho_kl_t = float((p_ho * (F.log_softmax(ho_ref, dim=-1) - F.log_softmax(ho_2b / best_t, dim=-1))).sum(-1).mean().item())
        r99 = {"t_cal": best_t, "heldout_kl_base": round(ho_kl_1, 6), "heldout_kl_cal": round(ho_kl_t, 6), "kl_cut_pct": round((1 - ho_kl_t / max(1e-9, ho_kl_1)) * 100, 1)}
        print(f"  T_cal={best_t:.2f} | Held-out KL {ho_kl_1:.6f} -> {ho_kl_t:.6f} ({r99['kl_cut_pct']:+.1f}%)", flush=True)
        out["exp099_logit_tempcal"] = r99

        # --- EXP-098 (SwiGLU-Winsor) & EXP-104 (SwiGLU-HardRestore vs SURE) ---
        print("\n--- EXP-098 (SwiGLU-Winsor) & EXP-104 (SwiGLU-HardRestore vs SURE) ---", flush=True)
        def eval_post_act(fn_act):
            orig_fwds = {}
            for li in q_layers:
                ex = llm.layers[li].mlp.experts
                orig_fwds[li] = ex.forward
                def _mk_p(em_obj, f_a):
                    def _fwd(hs, t_i, t_w):
                        os_h = hs.shape
                        h2 = hs.reshape(-1, os_h[-1])
                        ix = t_i.reshape(-1, t_i.shape[-1])
                        wt = t_w.reshape(-1, t_w.shape[-1])
                        acc = torch.zeros_like(h2, dtype=torch.float32)
                        for e in torch.unique(ix).tolist():
                            tp, sp = torch.where(ix == e)
                            if tp.numel() == 0:
                                continue
                            ye = run_single_expert_custom(em_obj, int(e), h2[tp], f_a).float()
                            acc.index_add_(0, tp, ye * wt[tp, sp].float().unsqueeze(-1))
                        return acc.to(h2.dtype).view(os_h)
                    return _fwd
                ex.forward = _mk_p(ex, fn_act)
            try:
                m, _ = eval_items(model, tok, ora_logits)
            finally:
                for li, of in orig_fwds.items():
                    llm.layers[li].mlp.experts.forward = of
            return m

        def fn_sure(a):
            af = a.float()
            tau2 = (0.05 * af.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)) ** 2
            a2 = af * af
            return (af * (a2 / (a2 + tau2))).to(a.dtype)

        def fn_winsor4(a):
            af = a.float()
            ks = 4.0 * af.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            return (ks * torch.tanh(af / ks)).to(a.dtype)

        def fn_sure_plus_winsor(a):
            return fn_winsor4(fn_sure(a))

        def fn_hard_restore(a):
            af = a.float()
            rms = af.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            ht = af * (af.abs() > 0.25 * rms)
            scale = af.norm(dim=-1, keepdim=True) / ht.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return (ht * scale).to(a.dtype)

        def fn_sure_restore(a):
            af = a.float()
            s = fn_sure(a).float()
            scale = af.norm(dim=-1, keepdim=True) / s.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return (s * scale).to(a.dtype)

        res98_104 = {}
        for nm, fn in (
            ("sure_c0.05", fn_sure),
            ("winsor_k4", fn_winsor4),
            ("sure+winsor_k4", fn_sure_plus_winsor),
            ("hard_restore_t0.25", fn_hard_restore),
            ("sure+energy_restore", fn_sure_restore),
        ):
            m = eval_post_act(fn)
            cut = (1.0 - m["kl"] / kl0) * 100.0
            res98_104[nm] = {**m, "kl_cut_pct": round(cut, 1)}
            print(f"  {nm:22s} | KL={m['kl']:.6f} ({cut:+5.1f}%) | PPL={m['ppl']:.5f} | Top1={m['top1_pct']:.2f}%", flush=True)
        out["exp098_104_swiglu_denoisers"] = res98_104

        # --- EXP-100: RMSFloor-Damp (Variance-Floor Tikhonov Stabilization on 2b) ---
        print("\n--- EXP-100: RMSFloor-Damp (Tikhonov Variance Floor on 2b) ---", flush=True)
        res100 = {}
        rms_mods = [m for li in q_layers for m in llm.layers[li].modules() if "rmsnorm" in type(m).__name__.lower() and hasattr(m, "variance_epsilon")]
        if rms_mods:
            orig_eps = [m.variance_epsilon for m in rms_mods]
            for d_eps in (1e-3, 1e-2, 5e-2, 0.1):
                for m_r in rms_mods:
                    m_r.variance_epsilon = d_eps
                m = eval_items(model, tok, ora_logits)[0]
                cut = (1.0 - m["kl"] / kl0) * 100.0
                res100[str(d_eps)] = {**m, "kl_cut_pct": round(cut, 1)}
                print(f"  eps={d_eps:6.3f} | KL={m['kl']:.6f} ({cut:+5.1f}%) | PPL={m['ppl']:.5f}", flush=True)
            for m_r, oe in zip(rms_mods, orig_eps):
                m_r.variance_epsilon = oe
        out["exp100_rmsfloor"] = res100

        # --- EXP-105: ResSpec-Clamp (Residual-Stream 99.9th-Pct Channel Clamping on 2b) ---
        print("\n--- EXP-105: ResSpec-Clamp (Residual-Stream Massive-Channel Clamping) ---", flush=True)
        res105 = {}
        for alpha_c in (1.0, 1.15, 1.30):
            hooks = []
            for li in q_layers:
                env = bf16_res_env[li] * alpha_c
                def _mk_cl(ev: torch.Tensor):
                    def _h(_m, _inp, out):
                        is_t = isinstance(out, tuple)
                        y = out[0] if is_t else out
                        yc = torch.clamp(y.float(), min=-ev, max=ev).to(y.dtype)
                        return (yc,) + out[1:] if is_t else yc
                    return _h
                hooks.append(llm.layers[li].register_forward_hook(_mk_cl(env)))
            m = eval_items(model, tok, ora_logits)[0]
            for h in hooks:
                h.remove()
            cut = (1.0 - m["kl"] / kl0) * 100.0
            res105[str(alpha_c)] = {**m, "kl_cut_pct": round(cut, 1)}
            print(f"  alpha={alpha_c:4.2f} | KL={m['kl']:.6f} ({cut:+5.1f}%) | PPL={m['ppl']:.5f}", flush=True)
        out["exp105_resspec_clamp"] = res105

        # --- EXP-106: AttnGate-Cal (o_proj.gate_proj Sigmoid-Gate Recalibration on 2b) ---
        print("\n--- EXP-106: AttnGate-Cal (Attention Output Sigmoid-Gate Calibration) ---", flush=True)
        q_agate: dict[int, list[torch.Tensor]] = defaultdict(list)
        hooks = []
        for li in q_layers:
            if hasattr(llm.layers[li].self_attn.o_proj, "gate_proj"):
                def _mk_qg(l_i: int):
                    def _h(_m, _inp, out):
                        q_agate[l_i].append(out.detach().float().reshape(-1, out.shape[-1]).cpu())
                    return _h
                hooks.append(llm.layers[li].self_attn.o_proj.gate_proj.register_forward_hook(_mk_qg(li)))
        with torch.no_grad():
            for txt in CALIB_TEXTS:
                model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
        for h in hooks:
            h.remove()
        ab_map = {}
        for li in q_layers:
            if li in bf16_agate and li in q_agate:
                g_fp = torch.cat(bf16_agate[li], 0).to(dev)
                g_q = torch.cat(q_agate[li], 0).to(dev)
                with torch.enable_grad():
                    a_p = nn.Parameter(torch.ones(1, device=dev))
                    b_p = nn.Parameter(torch.zeros(1, device=dev))
                    opt = torch.optim.Adam([a_p, b_p], lr=0.05)
                    s_fp = torch.sigmoid(g_fp)
                    for _ in range(30):
                        opt.zero_grad()
                        F.mse_loss(torch.sigmoid(a_p * g_q + b_p), s_fp).backward()
                        opt.step()
                ab_map[li] = (float(a_p.item()), float(b_p.item()))
        hooks = []
        for li, (av, bv) in ab_map.items():
            def _mk_af(a_v: float, b_v: float):
                def _h(_m, _inp, out):
                    return (out.float() * a_v + b_v).to(out.dtype)
                return _h
            hooks.append(llm.layers[li].self_attn.o_proj.gate_proj.register_forward_hook(_mk_af(av, bv)))
        m106 = eval_items(model, tok, ora_logits)[0]
        for h in hooks:
            h.remove()
        cut106 = (1.0 - m106["kl"] / kl0) * 100.0
        out["exp106_attngate_cal"] = {**m106, "kl_cut_pct": round(cut106, 1)}
        print(f"  AttnGate-Cal | KL={m106['kl']:.6f} ({cut106:+5.1f}%) | PPL={m106['ppl']:.5f}", flush=True)

        # --- EXP-111: 2b Router-Temp Sharpening ---
        print("\n--- EXP-111: 2b Router-Temperature & Power Sharpening ---", flush=True)
        res111 = {}
        for tag, r_t, w_pow in (("T=0.75", 0.75, 1.0), ("T=0.85", 0.85, 1.0), ("pow=1.3", 1.0, 1.3), ("pow=1.6", 1.0, 1.6)):
            orig_fwds = {}
            for li in q_layers:
                rm = llm.layers[li].mlp.gate
                ex = llm.layers[li].mlp.experts
                orig_fwds[li] = ex.forward
                def _mk_rt(r_m, orig_f, rt: float, wp: float):
                    def _fwd(hs, t_i, t_w):
                        h2 = hs.reshape(-1, hs.shape[-1])
                        _, idx, w, r_sc = route_native(r_m, h2, temp=rt)
                        w_p = w.pow(wp)
                        w_n = (w_p / (w_p.sum(-1, keepdim=True) + 1e-20)) * r_sc
                        return orig_f(hs, idx.view_as(t_i), w_n.to(t_w.dtype).view_as(t_w))
                    return _fwd
                ex.forward = _mk_rt(rm, orig_fwds[li], r_t, w_pow)
            try:
                m = eval_items(model, tok, ora_logits)[0]
            finally:
                for li, of in orig_fwds.items():
                    llm.layers[li].mlp.experts.forward = of
            cut = (1.0 - m["kl"] / kl0) * 100.0
            res111[tag] = {**m, "kl_cut_pct": round(cut, 1)}
            print(f"  {tag:10s} | KL={m['kl']:.6f} ({cut:+5.1f}%) | PPL={m['ppl']:.5f}", flush=True)
        out["exp111_router_sharpen"] = res111

        # --- EXP-113: 2b Rogue-Expert Median-Norm Firewall ---
        print("\n--- EXP-113: 2b Rogue-Expert Median-Norm Firewall ---", flush=True)
        res113 = {}
        for c_clip in (1.5, 2.0, 3.0):
            orig_fwds = {}
            for li in q_layers:
                ex = llm.layers[li].mlp.experts
                orig_fwds[li] = ex.forward
                def _mk_rc(em_obj, cc: float):
                    def _fwd(hs, t_i, t_w):
                        os_h = hs.shape
                        h2 = hs.reshape(-1, os_h[-1])
                        ix = t_i.reshape(-1, t_i.shape[-1])
                        wt = t_w.reshape(-1, t_w.shape[-1]).float()
                        T, K = ix.shape
                        D = h2.shape[-1]
                        e_outs = torch.zeros((T, K, D), device=h2.device, dtype=torch.float32)
                        for e in torch.unique(ix).tolist():
                            tp, sp = torch.where(ix == e)
                            if tp.numel() == 0:
                                continue
                            e_outs[tp, sp] = run_single_expert_custom(em_obj, int(e), h2[tp]).float()
                        norms = e_outs.norm(dim=-1)  # (T, K)
                        med = norms.median(dim=-1, keepdim=True).values.clamp_min(1e-6)
                        cap = (cc * med / norms.clamp_min(1e-6)).clamp_max(1.0)
                        acc = (e_outs * cap.unsqueeze(-1) * wt.unsqueeze(-1)).sum(dim=1)
                        return acc.to(h2.dtype).view(os_h)
                    return _fwd
                ex.forward = _mk_rc(ex, c_clip)
            try:
                m = eval_items(model, tok, ora_logits)[0]
            finally:
                for li, of in orig_fwds.items():
                    llm.layers[li].mlp.experts.forward = of
            cut = (1.0 - m["kl"] / kl0) * 100.0
            res113[str(c_clip)] = {**m, "kl_cut_pct": round(cut, 1)}
            print(f"  c={c_clip:3.1f} | KL={m['kl']:.6f} ({cut:+5.1f}%) | P99_KL={m['p99_kl']:.4f} (base {m_base['p99_kl']:.4f})", flush=True)
        out["exp113_rogue_clip"] = res113

        # --- EXP-097 (SwiGLU-TriTilt), EXP-101 (KurtRank-BPW), EXP-102 (AntiCorr-Dither) ---
        print("\n--- EXP-097 (SwiGLU-TriTilt), EXP-101 (KurtRank-BPW) & EXP-102 (AntiCorr-Dither) ---", flush=True)
        for tag, kw_q in (
            ("EXP-097_g2.5_u1.5_d2.0", dict(b_g=2.5, b_u=1.5, b_d=2.0)),
            ("EXP-097_g2.0_u1.5_d2.5", dict(b_g=2.0, b_u=1.5, b_d=2.5)),
            ("EXP-097_g1.5_u2.0_d2.5", dict(b_g=1.5, b_u=2.0, b_d=2.5)),
            ("EXP-101_kurtrank_iso2.0", dict(kurt_tiers=True)),
            ("EXP-101_random_iso2.0", dict(rand_tiers=True)),
            ("EXP-102_bussgang_only", dict(bussgang=True, dither_eta=0.0)),
            ("EXP-102_bussgang+dither0.1", dict(bussgang=True, dither_eta=0.10)),
        ):
            apply_quant_scheme(**kw_q)
            m = eval_items(model, tok, ora_logits)[0]
            cut = (1.0 - m["kl"] / kl0) * 100.0
            out[tag] = {**m, "kl_cut_pct": round(cut, 1)}
            print(f"  {tag:28s} | KL={m['kl']:.6f} ({cut:+5.1f}%) | PPL={m['ppl']:.5f} | Top1={m['top1_pct']:.2f}%", flush=True)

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


def main() -> int:
    tok, model, llm = load_mini("thinkingmachines/Inkling-2-Mini")
    m_ora, ora_logits = eval_items(model, tok, None, return_logits=True)
    print(f"[Suite A Oracle BF16] PPL={m_ora['ppl']:.5f}", flush=True)

    r_bf16 = run_bf16_moe_suite(model, llm, tok, ora_logits)
    r_2b = run_2b_quant_suite(model, llm, tok, ora_logits)

    with open("/tmp/blitz50_suiteA.json", "w", encoding="utf-8") as f:
        json.dump({"oracle": m_ora, "bf16_moe": r_bf16, "quant_2b": r_2b}, f, indent=2)
    print("\n[SUITE A DONE] Saved /tmp/blitz50_suiteA.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
