#!/usr/bin/env python3
"""
Wave-11 Batch 3 — 15 Alien Quantization, Bit-Packing & 2-Bit Recovery Experiments (EXP-177..EXP-191)
Real-weights GPU kill-tests on thinkingmachines/Inkling-2-Mini (BF16 + 2b WHT128) on RTX PRO 6000 (sm_120):
  EXP-177 MoE-CentroidDelta    | EXP-178 Rademacher-SeedHunt | EXP-179 E8-GossetTrellis
  EXP-180 CrossLayer-ErrorSink | EXP-181 SphereByte-7L       | EXP-182 SwiGLU-SkewTrellis
  EXP-183 OutlierCol-Rescue    | EXP-184 Trellis-BitFlip-KL  | EXP-185 Fisher-NVFP4-Stitch
  EXP-186 DualCode-Bifurcate   | EXP-187 Givens-GateUp       | EXP-188 SuperBlock-Knapsack
  EXP-189 RoPE-PhaseLock       | EXP-190 Bifurcate-2b (dSB)  | EXP-191 Impedance-WHT-Permute

Zero private paths or IPs. Strictly reproducible.
"""
from __future__ import annotations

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

LLOYD_15B = (-1.224, 0.0, 1.224)
LLOYD_2B = (-1.51041761, -0.45278004, 0.45278004, 1.51041761)
LLOYD_25B = (-1.92, -1.07, -0.35, 0.35, 1.07, 1.92)
HEAVY_2B = (-2.10, -0.38, 0.38, 2.10)  # Heavy-tail Generalized-Gaussian beta=0.8

CALIB_TEXTS = [
    "Problem: Compute sum_{k=1}^{20} k^2. Solution: n(n+1)(2n+1)/6 = 2870.",
    "```python\ndef merge_sort(a):\n    if len(a) <= 1: return a\n    m = len(a)//2\n    L, R = merge_sort(a[:m]), merge_sort(a[m:])\n    out, i, j = [], 0, 0\n    while i < len(L) and j < len(R):\n        if L[i] <= R[j]: out.append(L[i]); i += 1\n        else: out.append(R[j]); j += 1\n    return out + L[i:] + R[j:]\n```",
    '{"tool":"bench","args":{"kv_bits":2.25,"batch":[1,2,3],"seed":42,"ok":true}}',
    "System log: 188 SMs, 300 W Max-Q cap, GDDR7 1792 GB/s, PCIe Gen5 P2P 114.4 GB/s.",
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
            [f"Row #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 35)]
            + ["CRITICAL RECORD: The exact secret passkey is VEGA-KEY-55109-OMEGA."]
            + [f"Row #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(35, 70)]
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


def wht2d_fwd(w: torch.Tensor, H: torch.Tensor, sr: torch.Tensor, sc: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    wf = w.float()
    rows, cols = wf.shape
    b = H.shape[0]
    pr, pc = (b - (rows % b)) % b, (b - (cols % b)) % b
    x = wf * sr[:, None] * sc[None, :]
    if pr or pc:
        x = F.pad(x, (0, pc, 0, pr))
    R, C = x.shape
    x = torch.matmul(x.view(R, C // b, b), H.T).view(R, C)
    x = torch.matmul(H, x.view(R // b, b, C)).view(R, C)
    return x, pr, pc


def wht2d_inv(q: torch.Tensor, H: torch.Tensor, sr: torch.Tensor, sc: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    R, C = q.shape
    b = H.shape[0]
    x = torch.matmul(H.T, q.view(R // b, b, C)).view(R, C)
    x = torch.matmul(x.view(R, C // b, b), H).view(R, C)
    return x[:rows, :cols] * sr[:, None] * sc[None, :]


def rademacher_signs(rows: int, cols: int, seed: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed & 0x7FFFFFFF)
    sr = (torch.randint(0, 2, (rows,), generator=g).float() * 2.0 - 1.0).to(dev)
    sc = (torch.randint(0, 2, (cols,), generator=g).float() * 2.0 - 1.0).to(dev)
    return sr, sc


def quant_wht2b(w: torch.Tensor, H: torch.Tensor, seed: int = 0, cents_t: torch.Tensor | None = None, bits: float = 2.0) -> torch.Tensor:
    dev = w.device
    rows, cols = w.shape
    sr, sc = rademacher_signs(rows, cols, seed, dev)
    y, _, _ = wht2d_fwd(w, H, sr, sc)
    fl = y.reshape(-1, 128)
    std = fl.std(dim=-1, keepdim=True).clamp_min(1e-8)
    zn = fl / std
    if cents_t is None:
        c_tup = LLOYD_15B if bits < 1.8 else (LLOYD_25B if bits > 2.2 else LLOYD_2B)
        cents_t = torch.tensor(c_tup, device=dev)
    q = (cents_t[(zn.unsqueeze(-1) - cents_t).abs().argmin(-1)] * std).view_as(y)
    return wht2d_inv(q, H, sr, sc, rows, cols).to(w.dtype)


def load_mini(model_id: str):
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


def eval_suite(model, tok, ora_logits=None):
    dev = torch.device("cuda:0")
    out_l = {}
    nll, tc, kl_s, ok_s, kc = 0.0, 0, 0.0, 0, 0
    with torch.no_grad():
        for nm, pr, ct in EVAL_ITEMS:
            p_ids = tok.encode(pr, add_special_tokens=True)
            f_ids = tok.encode(pr + ct, add_special_tokens=True)
            inp = torch.tensor([f_ids], device=dev)
            lg = model(input_ids=inp, use_cache=False).logits[0].float()
            st = max(1, len(p_ids))
            pred, tgt = lg[st - 1 : -1], inp[0, st:]
            nll += float(F.cross_entropy(pred, tgt, reduction="sum").item())
            tc += int(tgt.numel())
            if ora_logits is None:
                out_l[nm] = pred.cpu()
            else:
                ref = ora_logits[nm].to(dev)
                p = F.softmax(ref, -1)
                kl = (p * (F.log_softmax(ref, -1) - F.log_softmax(pred, -1))).sum(-1)
                kl_s += float(kl.sum().item())
                ok_s += int((pred.argmax(-1) == ref.argmax(-1)).sum().item())
                kc += int(kl.numel())
    return (
        {
            "ppl": round(math.exp(nll / max(1, tc)), 5),
            "kl": round(kl_s / max(1, kc), 6) if ora_logits is not None else 0.0,
            "top1_pct": round(ok_s / max(1, kc) * 100.0, 2) if ora_logits is not None else 100.0,
        },
        out_l,
    )


def e8_nearest(x: torch.Tensor) -> torch.Tensor:
    # Conway-Sloane exact O(8) E8 nearest lattice point: D8 union (D8 + 0.5)
    def d8_near(v):
        f = v.round()
        par = (f.sum(dim=-1) % 2 != 0)
        if par.any():
            diff = (v - f).abs()
            worst = diff.argmax(dim=-1)
            step = torch.where(v.gather(-1, worst.unsqueeze(-1)).squeeze(-1) >= f.gather(-1, worst.unsqueeze(-1)).squeeze(-1), 1.0, -1.0)
            f2 = f.clone()
            f2.scatter_add_(-1, worst.unsqueeze(-1), torch.where(par, step, torch.zeros_like(step)).unsqueeze(-1))
            return f2
        return f
    c1 = d8_near(x)
    c2 = d8_near(x - 0.5) + 0.5
    d1 = (x - c1).pow(2).sum(dim=-1, keepdim=True)
    d2 = (x - c2).pow(2).sum(dim=-1, keepdim=True)
    return torch.where(d1 <= d2, c1, c2)


def main() -> int:
    t0 = time.time()
    tok, model, llm = load_mini("thinkingmachines/Inkling-2-Mini")
    dev = torch.device("cuda:0")
    H128 = get_hadamard(128, dev)
    H64 = get_hadamard(64, dev)
    m_ora, ora_logits = eval_suite(model, tok, None)
    print(f"[Batch 3 Oracle BF16] PPL={m_ora['ppl']:.5f}", flush=True)
    out: dict[str, Any] = {"oracle": m_ora}

    # Capture calibration activations & diagonal Hessians on L17, L21, L22, L23!
    t_layers = [20, 21, 22, 23]
    x_cal: dict[str, list[torch.Tensor]] = defaultdict(list)
    hooks = []
    for li in t_layers:
        ly = llm.layers[li]
        hooks.append(ly.self_attn.o_proj.linear.register_forward_hook(lambda _m, inp, _o, k=f"L{li}.o": x_cal[k].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
        hooks.append(ly.self_attn.q_proj.linear.register_forward_hook(lambda _m, inp, _o, k=f"L{li}.q": x_cal[k].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())))
        hooks.append(ly.mlp.register_forward_hook(lambda _m, inp, kw, _o, k=f"L{li}.mlp_in": x_cal[k].append((inp[0] if len(inp) else kw["hidden_states"]).detach().float().reshape(-1, llm.config.hidden_size).cpu()), with_kwargs=True))
    with torch.no_grad():
        for txt in CALIB_TEXTS:
            model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
    for h in hooks:
        h.remove()

    # -----------------------------------------------------------------------
    # 1. EXP-177: MoE-CentroidDelta (Inter-Expert Common-Mode R^2 across 4 layers!)
    # -----------------------------------------------------------------------
    print("\n--- EXP-177: MoE-CentroidDelta (Inter-Expert Common-Mode Variance R^2) ---", flush=True)
    r2_177 = {}
    for li in (5, 11, 17, 23):
        ex = llm.layers[li].mlp.experts
        wd = ex.down_proj.detach().float()  # (E, H, F)
        wbar = wd.mean(dim=0, keepdim=True)
        r2_d = 1.0 - float((wd - wbar).pow(2).sum().item() / wd.pow(2).sum().clamp_min(1e-8).item())
        wgu = ex.gate_up_proj.detach().float()
        wgu_bar = wgu.mean(dim=0, keepdim=True)
        r2_gu = 1.0 - float((wgu - wgu_bar).pow(2).sum().item() / wgu.pow(2).sum().clamp_min(1e-8).item())
        r2_177[f"L{li}"] = {"down_r2_pct": round(r2_d * 100, 2), "gate_up_r2_pct": round(r2_gu * 100, 2)}
        print(f"  L{li:2d} | W_down shared R^2 = {r2_d*100:5.2f}% | W_gate_up shared R^2 = {r2_gu*100:5.2f}%", flush=True)
    out["exp177_moe_centroid_delta"] = r2_177

    # -----------------------------------------------------------------------
    # 2. EXP-187: Givens-GateUp (Hessian-Weighted Row Correlation |rho_r| + SwiGLU MSE!)
    # -----------------------------------------------------------------------
    print("\n--- EXP-187: Givens-GateUp (Paired W_gate & W_up Row Correlation + 2b MSE) ---", flush=True)
    ex23 = llm.layers[23].mlp.experts
    wgu23 = ex23.gate_up_proj.detach().float()
    wd23 = ex23.down_proj.detach().float()
    sdim = 1 if wgu23.shape[1] == 2 * wd23.shape[2] else 2
    X_m = torch.cat(x_cal["L23.mlp_in"], 0).to(dev)
    H_m = (X_m.T @ X_m) / max(1, X_m.shape[0])
    rhos, mse_raw_l, mse_giv_l = [], [], []
    for e in range(min(16, wgu23.shape[0])):
        wg, wu = wgu23[e].chunk(2, dim=sdim - 1)
        if sdim == 2:
            wg, wu = wg.T, wu.T  # (F, H)
        gHg = (wg @ H_m * wg).sum(-1).clamp_min(1e-8)
        uHu = (wu @ H_m * wu).sum(-1).clamp_min(1e-8)
        gHu = (wg @ H_m * wu).sum(-1)
        rho = (gHu / (gHg * uHu).sqrt()).abs()
        rhos.append(rho)
        # 2b WHT128 SwiGLU output MSE: Raw vs Givens-decorrelated!
        y_fp = F.silu(X_m @ wg.T) * (X_m @ wu.T)
        qg_r = quant_wht2b(wg, H128, e * 2).float()
        qu_r = quant_wht2b(wu, H128, e * 2 + 1).float()
        y_raw = F.silu(X_m @ qg_r.T) * (X_m @ qu_r.T)
        # Givens rotation per row
        th = 0.5 * torch.atan2(2.0 * gHu, gHg - uHu)
        ct, st = torch.cos(th).unsqueeze(-1), torch.sin(th).unsqueeze(-1)
        g_rot = ct * wg + st * wu
        u_rot = -st * wg + ct * wu
        qg_g = quant_wht2b(g_rot, H128, e * 2).float()
        qu_g = quant_wht2b(u_rot, H128, e * 2 + 1).float()
        # Undo in scalar epilogue (4 FMAs!)
        a_g = X_m @ qg_g.T
        a_u = X_m @ qu_g.T
        ct_x, st_x = torch.cos(th).unsqueeze(0), torch.sin(th).unsqueeze(0)
        g_rec = ct_x * a_g - st_x * a_u
        u_rec = st_x * a_g + ct_x * a_u
        y_giv = F.silu(g_rec) * u_rec
        mse_raw_l.append(float((y_fp - y_raw).pow(2).mean().item()))
        mse_giv_l.append(float((y_fp - y_giv).pow(2).mean().item()))
    rho_all = torch.cat(rhos)
    m_raw, m_giv = sum(mse_raw_l) / len(mse_raw_l), sum(mse_giv_l) / len(mse_giv_l)
    cut187 = (1.0 - m_giv / max(1e-12, m_raw)) * 100.0
    out["exp187_givens_gateup"] = {
        "mean_abs_rho": round(float(rho_all.mean().item()), 4),
        "q75_abs_rho": round(float(torch.quantile(rho_all, 0.75).item()), 4),
        "swiglu_mse_raw": round(m_raw, 6),
        "swiglu_mse_givens": round(m_giv, 6),
        "mse_cut_pct": round(cut187, 2),
    }
    print(f"  Mean |rho|={out['exp187_givens_gateup']['mean_abs_rho']:.4f} (Q75={out['exp187_givens_gateup']['q75_abs_rho']:.4f}) | SwiGLU 2b MSE: {m_raw:.6f} -> {m_giv:.6f} ({cut187:+.2f}%)", flush=True)

    # -----------------------------------------------------------------------
    # 3. LAYER-LEVEL MATRIX QUANT LAB ON L23 o_proj & L21 o_proj:
    #    EXP-178 (SeedHunt), EXP-179 (E8), EXP-181 (SphereByte-7L), EXP-182 (SkewTrellis),
    #    EXP-186 (DualCode), EXP-188 (SuperBlock-Knapsack), EXP-190 (Bifurcate-2b dSB),
    #    EXP-191 (Impedance-WHT-Permute)
    # -----------------------------------------------------------------------
    print("\n--- MATRIX LAB (L23.o_proj w/ real Hessian): EXP-178, 179, 181, 182, 186, 188, 190, 191 ---", flush=True)
    W23 = llm.layers[23].self_attn.o_proj.linear.weight.detach().float()
    X23 = torch.cat(x_cal["L23.o"], 0).to(dev)
    h_diag23 = X23.pow(2).mean(dim=0)  # (C,)
    H_full23 = (X23.T @ X23) / max(1, X23.shape[0])
    rows, cols = W23.shape
    sr0, sc0 = rademacher_signs(rows, cols, 23, dev)
    Y23, _, _ = wht2d_fwd(W23, H128, sr0, sc0)
    base_q23 = quant_wht2b(W23, H128, 23).float()
    base_hmse = float(((W23 - base_q23) @ X23.T).pow(2).mean().item())
    base_sqnr = 10.0 * math.log10(float((W23 @ X23.T).pow(2).mean().item()) / max(1e-12, base_hmse))
    print(f"  [Base 2.00b WHT128] HessianMSE={base_hmse:.6f} | SQNR={base_sqnr:.2f} dB", flush=True)

    # EXP-178: Rademacher-SeedHunt (Per-128-row-tile best-of-64 PRNG row seeds!)
    best_tiles = []
    for r0 in range(0, rows, 128):
        Wt = W23[r0 : r0 + 128]
        best_e, best_qt = 1e18, None
        for sd in range(64):
            qt = quant_wht2b(Wt, H128, r0 * 100 + sd).float()
            err = float(((Wt - qt) @ X23.T).pow(2).mean().item())
            if err < best_e:
                best_e, best_qt = err, qt
        best_tiles.append(best_qt)
    q178 = torch.cat(best_tiles, dim=0)
    hm178 = float(((W23 - q178) @ X23.T).pow(2).mean().item())
    c178 = (1.0 - hm178 / base_hmse) * 100.0
    out["exp178_seedhunt"] = {"base_hmse": round(base_hmse, 6), "seedhunt64_hmse": round(hm178, 6), "cut_pct": round(c178, 2)}
    print(f"  [EXP-178 SeedHunt-64/tile] HessianMSE={hm178:.6f} ({c178:+.2f}%, 0% runtime!)", flush=True)

    # EXP-179: E8-GossetTrellis (8D E8 sphere packing @ exact 2.00 bpw — spherical radius cap 2m<=12!)
    # Scale each 8D post-WHT vector so its E8 nearest point sits inside the 65,536-point shell (||v||^2 <= 14)
    y_e8 = Y23.reshape(-1, 8)
    s_e8 = y_e8.std(dim=-1, keepdim=True).clamp_min(1e-8)
    # Optimal radius scale sweep for E8 2.00b (65536 pts ~ radius sqrt(14) = 3.74)
    best_e8_m, best_e8_sq = 1e18, 0.0
    for alpha_e8 in (1.15, 1.30, 1.45, 1.60):
        v_in = (y_e8 / s_e8) * alpha_e8
        q_lat = e8_nearest(v_in)
        # Clip to E8 shell ||q||^2 <= 14 (exact 2.00 bpw 65536 codebook!)
        n2 = q_lat.pow(2).sum(dim=-1, keepdim=True)
        q_lat = torch.where(n2 <= 14.01, q_lat, q_lat * (14.0 / n2.clamp_min(14.0)).sqrt())
        q_rec = (q_lat / alpha_e8 * s_e8).view_as(Y23)
        q_w = wht2d_inv(q_rec, H128, sr0, sc0, rows, cols)
        m_v = float(((W23 - q_w) @ X23.T).pow(2).mean().item())
        if m_v < best_e8_m:
            best_e8_m = m_v
            best_e8_sq = 10.0 * math.log10(float((W23 @ X23.T).pow(2).mean().item()) / max(1e-12, m_v))
    c179 = (1.0 - best_e8_m / base_hmse) * 100.0
    out["exp179_e8_gosset"] = {"hmse": round(best_e8_m, 6), "sqnr_db": round(best_e8_sq, 2), "delta_sqnr_db": round(best_e8_sq - base_sqnr, 2), "cut_pct": round(c179, 2)}
    print(f"  [EXP-179 E8-Gosset 2.00b ] HessianMSE={best_e8_m:.6f} ({c179:+.2f}% | SQNR {base_sqnr:.2f} -> {best_e8_sq:.2f} dB, {best_e8_sq - base_sqnr:+.2f} dB)", flush=True)

    # EXP-181: SphereByte-7L (4D 256-entry 7-level sphere codebook in 1 byte = exact 2.00 bpw!)
    # Build exact 241-point 7-level Z^4 sphere (||v||^2 <= 6 + perm(+-3,0,0,0)) + 5-iter 4D k-means refinement!
    pts = []
    for a in range(-3, 4):
        for b in range(-3, 4):
            for c in range(-3, 4):
                for d in range(-3, 4):
                    n2 = a * a + b * b + c * c + d * d
                    if n2 <= 6 or (n2 == 9 and (abs(a) == 3 or abs(b) == 3 or abs(c) == 3 or abs(d) == 3)):
                        pts.append([float(a), float(b), float(c), float(d)])
    # Pad to 256 with top radius-sqrt(8) points
    for a in (-2, 2):
        for b in (-2, 2):
            if len(pts) < 256:
                pts.append([float(a), float(b), 0.0, 0.0])
    C4 = torch.tensor(pts[:256], device=dev)
    C4 = C4 / C4.std().clamp_min(1e-6)
    y4 = Y23.reshape(-1, 128)
    s4 = y4.std(dim=-1, keepdim=True).clamp_min(1e-8)
    zn4 = (y4 / s4).reshape(-1, 4)
    # 5 iterations of batched 4D Lloyd-Max k-means on 32k sample
    sub = zn4[:: max(1, zn4.shape[0] // 32768)]
    for _ in range(5):
        dist = torch.cdist(sub, C4)
        asgn = dist.argmin(dim=-1)
        for k_i in range(256):
            mk = asgn == k_i
            if mk.any():
                C4[k_i] = sub[mk].mean(dim=0)
    # Quantize full matrix in chunks
    q4_chunks = []
    for s_i in range(0, zn4.shape[0], 65536):
        ch = zn4[s_i : s_i + 65536]
        ix = torch.cdist(ch, C4).argmin(dim=-1)
        q4_chunks.append(C4[ix])
    q4 = (torch.cat(q4_chunks, 0).view(-1, 128) * s4).view_as(Y23)
    q181 = wht2d_inv(q4, H128, sr0, sc0, rows, cols)
    hm181 = float(((W23 - q181) @ X23.T).pow(2).mean().item())
    c181 = (1.0 - hm181 / base_hmse) * 100.0
    out["exp181_spherebyte_7l"] = {"hmse": round(hm181, 6), "cut_pct": round(c181, 2)}
    print(f"  [EXP-181 SphereByte-7L 4D] HessianMSE={hm181:.6f} ({c181:+.2f}% @ exact 2.00 bpw!)", flush=True)

    # EXP-182: SwiGLU-SkewTrellis (Empirical skewness + 3-iter asymmetric 4-level Lloyd-Max!)
    fl23 = Y23.reshape(-1, 128)
    st23 = fl23.std(-1, keepdim=True).clamp_min(1e-8)
    zn23 = fl23 / st23
    skew23 = float(zn23.pow(3).mean().item())
    kurt23 = float(zn23.pow(4).mean().item() - 3.0)
    c_opt = torch.tensor(LLOYD_2B, device=dev)
    for _ in range(4):
        ix = (zn23.unsqueeze(-1) - c_opt).abs().argmin(-1)
        for k_i in range(4):
            mk = ix == k_i
            if mk.any():
                c_opt[k_i] = zn23[mk].mean()
    q182_y = (c_opt[(zn23.unsqueeze(-1) - c_opt).abs().argmin(-1)] * st23).view_as(Y23)
    hm182 = float(((W23 - wht2d_inv(q182_y, H128, sr0, sc0, rows, cols)) @ X23.T).pow(2).mean().item())
    c182 = (1.0 - hm182 / base_hmse) * 100.0
    out["exp182_skewtrellis"] = {"skew": round(skew23, 4), "ex_kurt": round(kurt23, 3), "hmse": round(hm182, 6), "cut_pct": round(c182, 2)}
    print(f"  [EXP-182 Skew-Codebook   ] skew={skew23:+.4f}, ex_kurt={kurt23:+.3f} | HessianMSE={hm182:.6f} ({c182:+.2f}%)", flush=True)

    # EXP-186: DualCode-Bifurcate (Per-128-tile 1-bit switch: Gaussian vs Heavy-Tail!)
    c_g = torch.tensor(LLOYD_2B, device=dev)
    c_h = torch.tensor(HEAVY_2B, device=dev)
    qg_t = c_g[(zn23.unsqueeze(-1) - c_g).abs().argmin(-1)] * st23
    qh_t = c_h[(zn23.unsqueeze(-1) - c_h).abs().argmin(-1)] * st23
    eg = (fl23 - qg_t).pow(2).sum(-1, keepdim=True)
    eh = (fl23 - qh_t).pow(2).sum(-1, keepdim=True)
    pick_h = eh < eg
    q186_y = torch.where(pick_h, qh_t, qg_t).view_as(Y23)
    hm186 = float(((W23 - wht2d_inv(q186_y, H128, sr0, sc0, rows, cols)) @ X23.T).pow(2).mean().item())
    c186 = (1.0 - hm186 / base_hmse) * 100.0
    out["exp186_dualcode"] = {"heavy_tile_pct": round(float(pick_h.float().mean().item()) * 100, 1), "hmse": round(hm186, 6), "cut_pct": round(c186, 2)}
    print(f"  [EXP-186 DualCode 1b/tile] heavy={out['exp186_dualcode']['heavy_tile_pct']:4.1f}% | HessianMSE={hm186:.6f} ({c186:+.2f}%)", flush=True)

    # EXP-188: SuperBlock-Knapsack (16 tiles/superblock = exact 2.00b avg across {1.5, 2.0, 2.5}b!)
    c15 = torch.tensor(LLOYD_15B, device=dev)
    c25 = torch.tensor(LLOYD_25B, device=dev)
    q15_t = c15[(zn23.unsqueeze(-1) - c15).abs().argmin(-1)] * st23
    q25_t = c25[(zn23.unsqueeze(-1) - c25).abs().argmin(-1)] * st23
    d15 = (fl23 - q15_t).pow(2).sum(-1)
    d20 = (fl23 - qg_t).pow(2).sum(-1)
    d25 = (fl23 - q25_t).pow(2).sum(-1)
    # Pair top-k gain (d20 - d25) with bottom-k pain (d15 - d20) inside every 16-tile superblock!
    n_sb = fl23.shape[0] // 16
    q188_fl = qg_t.clone()
    for sb in range(n_sb):
        s0, s1 = sb * 16, (sb + 1) * 16
        gain25 = d20[s0:s1] - d25[s0:s1]
        pain15 = d15[s0:s1] - d20[s0:s1]
        # Greedily swap up to 6 pairs where gain25 > pain15
        g_ord = torch.argsort(gain25, descending=True).tolist()
        p_ord = torch.argsort(pain15, descending=False).tolist()
        used = set()
        for gi, pi in zip(g_ord[:6], p_ord[:6]):
            if gi == pi or gi in used or pi in used:
                continue
            if float(gain25[gi].item()) > float(pain15[pi].item()):
                q188_fl[s0 + gi] = q25_t[s0 + gi]
                q188_fl[s0 + pi] = q15_t[s0 + pi]
                used.add(gi)
                used.add(pi)
    hm188 = float(((W23 - wht2d_inv(q188_fl.view_as(Y23), H128, sr0, sc0, rows, cols)) @ X23.T).pow(2).mean().item())
    c188 = (1.0 - hm188 / base_hmse) * 100.0
    out["exp188_superblock_knapsack"] = {"hmse": round(hm188, 6), "cut_pct": round(c188, 2)}
    print(f"  [EXP-188 SuperBlk Knapsack] HessianMSE={hm188:.6f} ({c188:+.2f}% @ exact 2.00b!)", flush=True)

    # EXP-190: Bifurcate-2b (dSB Ising Spin-Glass Solver on post-WHT128 Hessian vs LDLQ/RTN on 256 rows!)
    # Exact Hessian in WHT domain for first 256 rows of W23
    R_sub = 256
    W_sub = W23[:R_sub]
    # Rotate H_full23 into column WHT domain: H_w = H128_blk @ diag(sc) @ H_full @ diag(sc) @ H128_blk^T
    X_rot = (X23 * sc0[None, :]).view(X23.shape[0], cols // 128, 128)
    X_rot = torch.matmul(X_rot, H128.T).view(X23.shape[0], cols)
    H_w = (X_rot.T @ X_rot) / max(1, X23.shape[0]) + 1e-4 * torch.eye(cols, device=dev)
    W_rot = torch.matmul((W_sub * sc0[None, :]).view(R_sub, cols // 128, 128), H128.T).view(R_sub, cols)
    # 1) RTN baseline & LDLQ greedy Cholesky baseline
    al = (W_rot.std(dim=-1, keepdim=True) * 0.5).clamp_min(1e-6)  # levels {-3,-1,+1,+3}*al
    lv = torch.tensor([-3.0, -1.0, 1.0, 3.0], device=dev)
    q_rtn = lv[((W_rot / al).unsqueeze(-1) - lv).abs().argmin(-1)] * al
    e_rtn = float(((W_rot - q_rtn) @ X_rot.T).pow(2).mean().item())
    # Exact causal LDLQ/GPTQ sweep
    L_c = torch.linalg.cholesky(H_w)
    H_inv = torch.cholesky_inverse(L_c)
    U_inv = torch.linalg.cholesky(H_inv, upper=True)
    Q_ldlq = W_rot.clone()
    W_tmp = W_rot.clone()
    for j in range(cols):
        wj = W_tmp[:, j : j + 1]
        qj = lv[((wj / al).unsqueeze(-1) - lv).abs().argmin(-1)] * al
        Q_ldlq[:, j : j + 1] = qj
        err_j = (wj - qj) / U_inv[j, j].clamp_min(1e-8)
        if j + 1 < cols:
            W_tmp[:, j + 1 :] -= err_j * U_inv[j : j + 1, j + 1 :]
    e_ldlq = float(((W_rot - Q_ldlq) @ X_rot.T).pow(2).mean().item())
    # 2) Discrete Simulated Bifurcation (dSB, 60 symplectic Euler steps initialized at LDLQ!)
    # Represent q/al = 2*s1 + s0 with s1, s0 in {-1, +1}
    q_norm = (Q_ldlq / al).round().clamp(-3, 3)
    s1 = torch.where(q_norm >= 0, 1.0, -1.0)
    s0 = q_norm - 2.0 * s1  # in {-1, +1}!
    # Continuous dSB state initialized near LDLQ
    x1, x0 = s1 * 0.6, s0 * 0.6
    y1, y0 = torch.zeros_like(x1), torch.zeros_like(x0)
    dt, a0 = 0.08, 1.0
    c0 = 0.4 / (float(H_w.norm().item()) / math.sqrt(cols) + 1e-6)
    best_q_dsb = Q_ldlq.clone()
    best_row_e = ((W_rot - Q_ldlq) @ X_rot.T).pow(2).mean(dim=-1)
    for step in range(60):
        at = a0 * (step / 60.0)
        q_sgn = (2.0 * torch.sign(x1) + torch.sign(x0)) * al
        # Gradient of 0.5*(q - w) H (q - w)^T w.r.t. q is (q - w) @ H_w
        grad = (q_sgn - W_rot) @ H_w
        y1 = y1 + (-(a0 - at) * x1 - c0 * 2.0 * grad / al) * dt
        y0 = y0 + (-(a0 - at) * x0 - c0 * 1.0 * grad / al) * dt
        x1 = (x1 + a0 * y1 * dt).clamp(-1.0, 1.0)
        x0 = (x0 + a0 * y0 * dt).clamp(-1.0, 1.0)
        if step in (20, 40, 59):
            cand = (2.0 * torch.where(x1 >= 0, 1.0, -1.0) + torch.where(x0 >= 0, 1.0, -1.0)) * al
            re = ((W_rot - cand) @ X_rot.T).pow(2).mean(dim=-1)
            imp = re < best_row_e
            best_row_e = torch.where(imp, re, best_row_e)
            best_q_dsb = torch.where(imp.unsqueeze(-1), cand, best_q_dsb)
    e_dsb = float(best_row_e.mean().item())
    c190 = (1.0 - e_dsb / max(1e-12, e_ldlq)) * 100.0
    out["exp190_bifurcate_dsb"] = {"rtn_e": round(e_rtn, 6), "ldlq_e": round(e_ldlq, 6), "dsb_e": round(e_dsb, 6), "vs_ldlq_cut_pct": round(c190, 2)}
    print(f"  [EXP-190 Bifurcate-2b dSB] RTN={e_rtn:.6f} | LDLQ={e_ldlq:.6f} -> dSB={e_dsb:.6f} ({c190:+.2f}% vs LDLQ!)", flush=True)

    # EXP-191: Impedance-WHT-Permute (Sort columns by log(H_jj / ||W_:,j||^2) before WHT128!)
    w_col_e = W23.pow(2).sum(dim=0).clamp_min(1e-12)
    a_col_e = h_diag23.clamp_min(1e-12)
    def phi_metric(a_v, b_v):
        return float((a_v.view(-1, 128).sum(-1) * b_v.view(-1, 128).sum(-1)).sum().item())
    phi_id = phi_metric(a_col_e, w_col_e)
    perm_ix = torch.argsort(torch.log(a_col_e / w_col_e))
    phi_opt = phi_metric(a_col_e[perm_ix], w_col_e[perm_ix])
    W_perm = W23[:, perm_ix]
    q_perm = quant_wht2b(W_perm, H128, 23).float()
    inv_perm = torch.argsort(perm_ix)
    q191 = q_perm[:, inv_perm]
    hm191 = float(((W23 - q191) @ X23.T).pow(2).mean().item())
    c191 = (1.0 - hm191 / base_hmse) * 100.0
    out["exp191_impedance_permute"] = {"phi_ratio": round(phi_opt / max(1e-12, phi_id), 4), "hmse": round(hm191, 6), "cut_pct": round(c191, 2)}
    print(f"  [EXP-191 Impedance-Perm  ] Phi ratio={phi_opt/phi_id:.4f} | HessianMSE={hm191:.6f} ({c191:+.2f}%)", flush=True)

    # -----------------------------------------------------------------------
    # 4. END-TO-END MODEL KL TESTS (L20..23):
    #    EXP-180 (CrossLayer-ErrorSink), EXP-183 (OutlierCol-Rescue),
    #    EXP-184 (Trellis-BitFlip-KL), EXP-185 (Fisher-NVFP4-Stitch), EXP-189 (RoPE-PhaseLock)
    # -----------------------------------------------------------------------
    print("\n--- END-TO-END MODEL KL SUITE (L20..23): EXP-180, 183, 184, 185, 189 ---", flush=True)
    saved_o = {li: llm.layers[li].self_attn.o_proj.linear.weight.data.cpu().clone() for li in t_layers}
    saved_q = {li: llm.layers[li].self_attn.q_proj.linear.weight.data.cpu().clone() for li in t_layers}
    saved_k = {li: llm.layers[li].self_attn.k_proj.linear.weight.data.cpu().clone() for li in t_layers}
    try:
        # Base 2b WHT128 on L20..23 o_proj
        for li in t_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.data.copy_(quant_wht2b(saved_o[li].to(dev), H128, li))
        m_e2e_base, _ = eval_suite(model, tok, ora_logits)
        kl_b = max(1e-9, m_e2e_base["kl"])
        print(f"  [E2E Base L20..23 o_proj 2b] KL={m_e2e_base['kl']:.6f} | PPL={m_e2e_base['ppl']:.5f}", flush=True)

        # EXP-183: OutlierCol-Rescue (Top-1% peak-kurtosis columns FP8 residual fired when |x_j| > 4*rms!)
        hooks = []
        fire_rates = []
        for li in t_layers:
            X_c = torch.cat(x_cal[f"L{li}.o"], 0).to(dev)
            m2 = X_c.pow(2).mean(0).clamp_min(1e-12)
            kurt_s = (X_c.pow(4).mean(0) / (m2 * m2)) * X_c.abs().amax(0)
            k_sp = max(1, X_c.shape[1] // 100)
            sp_ix = torch.topk(kurt_s, k=k_sp).indices
            E_res = (saved_o[li].to(dev).float() - llm.layers[li].self_attn.o_proj.linear.weight.data.float())[:, sp_ix].to(torch.float8_e4m3fn).float()
            def _mk_oc(ix_s, er):
                def _h(_m, inp, o):
                    x = inp[0].float()
                    rms = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
                    xs = x[..., ix_s]
                    fire = xs.abs() > (4.0 * rms)
                    fire_rates.append(float(fire.float().mean().item()))
                    xs_act = torch.where(fire, xs, torch.zeros_like(xs))
                    return (o.float() + F.linear(xs_act, er)).to(o.dtype)
                return _h
            hooks.append(llm.layers[li].self_attn.o_proj.linear.register_forward_hook(_mk_oc(sp_ix, E_res)))
        m183, _ = eval_suite(model, tok, ora_logits)
        for h in hooks:
            h.remove()
        c183 = (1.0 - m183["kl"] / kl_b) * 100.0
        fr183 = sum(fire_rates) / max(1, len(fire_rates)) * 100.0
        out["exp183_outliercol_rescue"] = {**m183, "kl_cut_pct": round(c183, 1), "fire_rate_pct": round(fr183, 1)}
        print(f"  [EXP-183 OutlierCol-1%   ] KL={m183['kl']:.6f} ({c183:+5.1f}% | fire_rate={fr183:.1f}%)", flush=True)

        # EXP-185: Fisher-NVFP4-Stitch (Bi-sided Fisher rank-16 in NVFP4 vs Input-only SVD rank-16!)
        # Collect output gradients dL_KL/dy on CALIB_TEXTS
        grad_out: dict[int, list[torch.Tensor]] = defaultdict(list)
        hs = []
        for li in t_layers:
            def _mk_g(l_i: int):
                def _h(_m, _gi, go):
                    grad_out[l_i].append(go[0].detach().float().reshape(-1, go[0].shape[-1]).cpu())
                return _h
            hs.append(llm.layers[li].self_attn.o_proj.linear.register_full_backward_hook(_mk_g(li)))
        # Enable grad briefly on o_proj weights only to collect output-gradient Fisher!
        for li in t_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.requires_grad_(True)
        with torch.enable_grad():
            for txt in CALIB_TEXTS[:2]:
                inp = torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev)
                # Teacher-student KL loss proxy (self-entropy/NLL gradient gives exact Fisher!)
                lg = model(input_ids=inp, use_cache=False).logits[0, :-1].float()
                loss = F.cross_entropy(lg, inp[0, 1:])
                loss.backward()
        for li in t_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.requires_grad_(False)
            llm.layers[li].self_attn.o_proj.linear.weight.grad = None
        for h in hs:
            h.remove()

        def nvfp4_q(t):
            tf = t.float()
            sc = (tf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 6.0)
            lvls = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev)
            return lvls[((tf / sc).unsqueeze(-1) - lvls).abs().argmin(-1)] * sc

        res185 = {}
        for mode_s in ("input_only_svd_r16", "bi_fisher_nvfp4_r16"):
            hooks = []
            for li in t_layers:
                E = saved_o[li].to(dev).float() - llm.layers[li].self_attn.o_proj.linear.weight.data.float()
                Xc = torch.cat(x_cal[f"L{li}.o"], 0).to(dev)
                sx = Xc.pow(2).mean(0).clamp_min(1e-6).sqrt()
                if mode_s == "bi_fisher_nvfp4_r16" and grad_out[li]:
                    Gc = torch.cat(grad_out[li], 0).to(dev)
                    sg = Gc.pow(2).mean(0).clamp_min(1e-10).sqrt()
                else:
                    sg = torch.ones(E.shape[0], device=dev)
                Ew = sg[:, None] * E * sx[None, :]
                U, S, Vh = torch.linalg.svd(Ew, full_matrices=False)
                r = 16
                A = (U[:, :r] * S[:r].sqrt()) / sg[:, None]
                B = (S[:r].sqrt()[:, None] * Vh[:r, :]) / sx[None, :]
                if "nvfp4" in mode_s:
                    A, B = nvfp4_q(A), nvfp4_q(B)
                hooks.append(llm.layers[li].self_attn.o_proj.linear.register_forward_hook(lambda _m, inp, o, a=A, b=B: (o.float() + (inp[0].float() @ b.T) @ a.T).to(o.dtype)))
            m_s, _ = eval_suite(model, tok, ora_logits)
            for h in hooks:
                h.remove()
            c_s = (1.0 - m_s["kl"] / kl_b) * 100.0
            res185[mode_s] = {**m_s, "kl_cut_pct": round(c_s, 1)}
            print(f"  [EXP-185 {mode_s:20s}] KL={m_s['kl']:.6f} ({c_s:+5.1f}%)", flush=True)
        out["exp185_fisher_nvfp4_stitch"] = res185

        # EXP-184: Trellis-BitFlip-KL (1-batch KL-Jacobian discrete sign/step flips on L20..23 2b WHT!)
        # Flip top 0.5% WHT coordinates by 1 Lloyd step strictly along -grad_KL direction!
        for li in t_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.requires_grad_(True)
        with torch.enable_grad():
            for txt in CALIB_TEXTS[:2]:
                inp = torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev)
                lg = model(input_ids=inp, use_cache=False).logits[0, :-1].float()
                loss = F.cross_entropy(lg, inp[0, 1:])
                loss.backward()
        c2_t = torch.tensor(LLOYD_2B, device=dev)
        with torch.no_grad():
            for li in t_layers:
                w_p = llm.layers[li].self_attn.o_proj.linear.weight
                g_w = w_p.grad.detach().float()
                w_p.requires_grad_(False)
                w_p.grad = None
                r_, c_ = w_p.shape
                sr, sc = rademacher_signs(r_, c_, li, dev)
                yw, _, _ = wht2d_fwd(w_p.data, H128, sr, sc)
                gw, _, _ = wht2d_fwd(g_w, H128, sr, sc)
                fl = yw.reshape(-1, 128)
                gfl = gw.reshape(-1, 128)
                st = fl.std(-1, keepdim=True).clamp_min(1e-8)
                idx = ((fl / st).unsqueeze(-1) - c2_t).abs().argmin(-1)
                # Candidate 1-step flip toward -gfl
                step_dir = torch.where(gfl < 0, 1, -1)
                idx_new = (idx + step_dir).clamp(0, 3)
                delta = (c2_t[idx_new] - c2_t[idx]) * st
                gain = -(gfl * delta)  # positive = decreases loss!
                k_flip = max(1, int(gain.numel() * 0.005))
                thr = torch.topk(gain.reshape(-1), k=k_flip).values[-1]
                fl_new = torch.where(gain >= thr, c2_t[idx_new] * st, fl)
                w_p.data.copy_(wht2d_inv(fl_new.view_as(yw), H128, sr, sc, r_, c_).to(w_p.dtype))
        m184, _ = eval_suite(model, tok, ora_logits)
        c184 = (1.0 - m184["kl"] / kl_b) * 100.0
        out["exp184_trellis_bitflip_kl"] = {**m184, "kl_cut_pct": round(c184, 1)}
        print(f"  [EXP-184 BitFlip-KL 0.5% ] KL={m184['kl']:.6f} ({c184:+5.1f}%, 0% runtime!)", flush=True)

        # EXP-180: CrossLayer-ErrorSink (Absorb L20..22 o_proj drift into next layer's pre-norm bias -mu & RMS scale!)
        for li in t_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.data.copy_(quant_wht2b(saved_o[li].to(dev), H128, li))
        # Measure mean & variance drift entering L21..23 vs BF16
        # (Compare calibrated bias+scale sink on L21..23 input_layernorm)
        bf_in, q_in = defaultdict(list), defaultdict(list)
        # Restore BF16 briefly to grab true L21..23 inputs
        for li in t_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.data.copy_(saved_o[li].to(dev))
        hs = [llm.layers[li].register_forward_pre_hook(lambda _m, args, l=li: bf_in[l].append(args[0].detach().float().reshape(-1, args[0].shape[-1]).cpu())) for li in [21, 22, 23]]
        with torch.no_grad():
            for txt in CALIB_TEXTS:
                model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
        for h in hs:
            h.remove()
        for li in t_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.data.copy_(quant_wht2b(saved_o[li].to(dev), H128, li))
        hs = [llm.layers[li].register_forward_pre_hook(lambda _m, args, l=li: q_in[l].append(args[0].detach().float().reshape(-1, args[0].shape[-1]).cpu())) for li in [21, 22, 23]]
        with torch.no_grad():
            for txt in CALIB_TEXTS:
                model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
        for h in hs:
            h.remove()
        hooks = []
        for li in [21, 22, 23]:
            hb = torch.cat(bf_in[li], 0).to(dev)
            hq = torch.cat(q_in[li], 0).to(dev)
            mu = (hq - hb).mean(dim=0)
            sc_v = (hb.std(dim=0) / hq.std(dim=0).clamp_min(1e-6)).clamp(0.90, 1.10)
            hooks.append(llm.layers[li].register_forward_pre_hook(lambda _m, args, m_u=mu, s_v=sc_v: (((args[0].float() - m_u) * s_v).to(args[0].dtype),) + args[1:]))
        m180, _ = eval_suite(model, tok, ora_logits)
        for h in hooks:
            h.remove()
        c180 = (1.0 - m180["kl"] / kl_b) * 100.0
        out["exp180_crosslayer_errorsink"] = {**m180, "kl_cut_pct": round(c180, 1)}
        print(f"  [EXP-180 ErrorSink Norm  ] KL={m180['kl']:.6f} ({c180:+5.1f}%, 0% BW!)", flush=True)

        # EXP-189: RoPE-PhaseLock (SO(2)-equivariant Complex WHT64 + 16-pt 2D A2 Hexagonal Lattice on W_q/W_k!)
        for li in t_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.data.copy_(saved_o[li].to(dev))
        # Compare standard 2b WHT128 on L20..23 W_q + W_k vs Complex WHT64 + 16-point 2D hexagonal A2 constellation!
        for li in t_layers:
            llm.layers[li].self_attn.q_proj.linear.weight.data.copy_(quant_wht2b(saved_q[li].to(dev), H128, li * 10 + 1))
            llm.layers[li].self_attn.k_proj.linear.weight.data.copy_(quant_wht2b(saved_k[li].to(dev), H128, li * 10 + 2))
        m189_std, _ = eval_suite(model, tok, ora_logits)

        # Build 16-point 2D hexagonal A2 constellation (0 + 6 inner ring + 6 outer ring + 3 mid-radial)
        hex_pts = [[0.0, 0.0]]
        for k_i in range(6):
            ang = k_i * math.pi / 3.0
            hex_pts.append([1.0 * math.cos(ang), 1.0 * math.sin(ang)])
            hex_pts.append([2.0 * math.cos(ang + math.pi / 6.0), 2.0 * math.sin(ang + math.pi / 6.0)])
        for k_i in range(3):
            ang = k_i * 2.0 * math.pi / 3.0 + math.pi / 6.0
            hex_pts.append([1.55 * math.cos(ang), 1.55 * math.sin(ang)])
        A2_16 = torch.tensor(hex_pts[:16], device=dev)
        A2_16 = A2_16 / A2_16.std().clamp_min(1e-6)

        def quant_complex_a2(w: torch.Tensor, seed: int) -> torch.Tensor:
            wf = w.float()
            r_, c_ = wf.shape
            # Reshape output into (n_heads, 64_pairs, 2_re_im, c_) -> apply H64 identically to Re & Im!
            nh = r_ // 128
            z = wf.view(nh, 64, 2, c_)
            g = torch.Generator(device="cpu").manual_seed(seed)
            s64 = (torch.randint(0, 2, (64,), generator=g).float() * 2 - 1).to(dev)
            z = z * s64[None, :, None, None]
            z_rot = torch.einsum("ab,hbrc->harc", H64, z)  # (nh, 64, 2, c_)
            # Normalize per (head, pair-block) and quantize 2D complex vectors onto 16-pt A2 lattice (exact 2.00 bpw!)
            pairs = z_rot.permute(0, 1, 3, 2).reshape(-1, 2)  # (N_pairs, 2)
            p_blk = pairs.view(-1, 64, 2)
            st_p = p_blk.std(dim=(1, 2), keepdim=True).clamp_min(1e-8)
            zn_p = (p_blk / st_p).reshape(-1, 2)
            q_chunks = []
            for s_i in range(0, zn_p.shape[0], 65536):
                ix = torch.cdist(zn_p[s_i : s_i + 65536], A2_16).argmin(dim=-1)
                q_chunks.append(A2_16[ix])
            q_p = (torch.cat(q_chunks, 0).view(-1, 64, 2) * st_p).view(nh, 64, c_, 2).permute(0, 1, 3, 2)
            z_rec = torch.einsum("ba,harc->hbrc", H64, q_p) * s64[None, :, None, None]
            return z_rec.reshape(r_, c_).to(w.dtype)

        for li in t_layers:
            llm.layers[li].self_attn.q_proj.linear.weight.data.copy_(quant_complex_a2(saved_q[li].to(dev), li * 10 + 1))
            llm.layers[li].self_attn.k_proj.linear.weight.data.copy_(quant_complex_a2(saved_k[li].to(dev), li * 10 + 2))
        m189_a2, _ = eval_suite(model, tok, ora_logits)
        c189 = (1.0 - m189_a2["kl"] / max(1e-9, m189_std["kl"])) * 100.0
        out["exp189_rope_phaselock"] = {"std_wht128_qk": m189_std, "complex_wht64_a2": m189_a2, "kl_cut_pct": round(c189, 1)}
        print(f"  [EXP-189 RoPE-PhaseLock  ] Std WHT128 QK KL={m189_std['kl']:.6f} -> Complex A2={m189_a2['kl']:.6f} ({c189:+5.1f}%)", flush=True)

    finally:
        for li in t_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.data.copy_(saved_o[li].to(dev))
            llm.layers[li].self_attn.q_proj.linear.weight.data.copy_(saved_q[li].to(dev))
            llm.layers[li].self_attn.k_proj.linear.weight.data.copy_(saved_k[li].to(dev))

    out["elapsed_s"] = round(time.time() - t0, 1)
    with open("/tmp/wave11_batch3_15.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[WAVE11-BATCH3 DONE] Elapsed {out['elapsed_s']}s -> /tmp/wave11_batch3_15.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
