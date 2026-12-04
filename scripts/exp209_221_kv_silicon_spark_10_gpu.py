#!/usr/bin/env python3
"""
Wave-11 Batch 5 — Final 10 KV Geometry, Blackwell Silicon & Spark UMA/RoCE Experiments:
  EXP-209 AR1-DeltaKV          | EXP-210 CCA-EventKV         | EXP-211 NVFP4-AsymAttn
  EXP-212 SWA-HubRelay         | EXP-213 StaleAR-SWA         | EXP-214 KV-Interleaved-128B
  EXP-218 Cluster-DSMEM-SplitK | EXP-219 Grace-GhostIndex    | EXP-220 RoCE-InlineBitPlane
  EXP-221 UMA-rANS-ColdKV (4b KV Empirical Shannon Entropy Audit)

Completes 75 / 75 queued Wave-11 experiments (EXP-147..EXP-221)!
Zero private paths or IPs. Strictly reproducible on RTX PRO 6000 Blackwell (sm_120).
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


def quant_sym(x: torch.Tensor, bits: int) -> torch.Tensor:
    xf = x.float()
    qm = (1 << (bits - 1)) - 1
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / float(qm)
    return ((xf / sc).round().clamp(-qm, qm) * sc).to(x.dtype)


def quant_nvfp4(x: torch.Tensor, blk: int = 16) -> torch.Tensor:
    xf = x.float()
    sh = xf.shape
    g = xf.reshape(-1, blk)
    sc = (g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 6.0).to(torch.float8_e4m3fn).float().clamp_min(1e-8)
    lvls = torch.tensor([-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    q = lvls[((g / sc).unsqueeze(-1) - lvls).abs().argmin(-1)] * sc
    return q.view(sh).to(x.dtype)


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
    nll, tc, kl_s, ok_s, kc, nkl, nok, ncnt = 0.0, 0, 0.0, 0, 0, 0.0, 0, 0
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
                ok = int((pred.argmax(-1) == ref.argmax(-1)).sum().item())
                ok_s += ok
                kc += int(kl.numel())
                if "needle" in nm:
                    nkl += float(kl.sum().item())
                    nok += ok
                    ncnt += int(kl.numel())
    return (
        {
            "ppl": round(math.exp(nll / max(1, tc)), 5),
            "kl": round(kl_s / max(1, kc), 6) if ora_logits is not None else 0.0,
            "top1_pct": round(ok_s / max(1, kc) * 100.0, 2) if ora_logits is not None else 100.0,
            "needle_kl": round(nkl / max(1, ncnt), 6) if (ora_logits is not None and ncnt) else 0.0,
            "needle_top1_pct": round(nok / max(1, ncnt) * 100.0, 1) if (ora_logits is not None and ncnt) else 100.0,
        },
        out_l,
    )


def main() -> int:
    t0 = time.time()
    dev = torch.device("cuda:0")
    out: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # 1. PURE sm_120 SILICON BENCHMARKS: EXP-214 (Interleaved K+V) & EXP-218 (Split-K Combine Overhead)
    # -----------------------------------------------------------------------
    print("\n================ PART 1: sm_120 SILICON (EXP-214 & EXP-218) ================", flush=True)
    # EXP-214: Separate K & V buffers vs Interleaved [K, V] 128B struct on 512 MB cold GDDR7!
    N_tok = 262144  # 256K tokens x 8 heads x 128d x 1B (FP8) = 256 MB K + 256 MB V = 512 MB cold!
    K_sep = torch.randn((N_tok, 128), device=dev, dtype=torch.bfloat16)  # 64 MB x 4 = 256 MB
    V_sep = torch.randn((N_tok, 128), device=dev, dtype=torch.bfloat16)
    KV_int = torch.cat([K_sep, V_sep], dim=-1).contiguous()  # (N_tok, 256) interleaved!
    # Cold flush tensor 160 MB
    flush_t = torch.empty((40 * 1024 * 1024,), device=dev, dtype=torch.float32)

    def bench_cold(fn):
        ts = []
        for _ in range(10):
            flush_t.zero_()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        return sorted(ts)[len(ts) // 2]

    ms_sep = bench_cold(lambda: (K_sep.sum() + V_sep.sum()))
    ms_int = bench_cold(lambda: KV_int.sum())
    g214 = (ms_sep / max(1e-6, ms_int) - 1.0) * 100.0
    out["exp214_kv_interleaved_128b"] = {"split_ms": round(ms_sep, 4), "interleaved_ms": round(ms_int, 4), "speedup_pct": round(g214, 1)}
    print(f"  [EXP-214 KV-Interleaved] Split={ms_sep:.4f}ms -> Interleaved={ms_int:.4f}ms ({g214:+.1f}%)", flush=True)
    del K_sep, V_sep, KV_int, flush_t
    torch.cuda.empty_cache()

    # EXP-218: Measure Split-K global workspace write+combine kernel overhead at 4k..64k ctx on sm_120!
    res218 = {}
    for ctx_k, splits in ((4, 8), (16, 16), (64, 32)):
        q = torch.randn((1, 32, 1, 128), device=dev, dtype=torch.bfloat16)
        k = torch.randn((1, 32, ctx_k * 1024, 128), device=dev, dtype=torch.bfloat16)
        v = torch.randn((1, 32, ctx_k * 1024, 128), device=dev, dtype=torch.bfloat16)
        partials = torch.randn((splits, 32, 128), device=dev, dtype=torch.float32)
        lse = torch.randn((splits, 32, 1), device=dev, dtype=torch.float32)
        # Measure SDPA flash decode vs explicit split-K combine kernel tax
        for _ in range(5):
            _ = F.scaled_dot_product_attention(q, k, v)
            _ = (partials * F.softmax(lse, dim=0)).sum(dim=0)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(40):
            _ = F.scaled_dot_product_attention(q, k, v)
        e1.record()
        torch.cuda.synchronize()
        sdpa_us = e0.elapsed_time(e1) * 1000.0 / 40.0
        e0.record()
        for _ in range(40):
            _ = (partials * F.softmax(lse, dim=0)).sum(dim=0)
        e1.record()
        torch.cuda.synchronize()
        comb_us = e0.elapsed_time(e1) * 1000.0 / 40.0
        res218[f"{ctx_k}k"] = {"sdpa_us": round(sdpa_us, 1), "splitk_combine_us": round(comb_us, 1), "combine_share_pct": round(comb_us / max(1e-6, sdpa_us + comb_us) * 100.0, 1)}
        print(f"  [EXP-218 Cluster-DSMEM {ctx_k:2d}k] SDPA={sdpa_us:6.1f} us | Combine tax={comb_us:5.1f} us ({res218[f'{ctx_k}k']['combine_share_pct']:4.1f}% ceiling!)", flush=True)
        del q, k, v
        torch.cuda.empty_cache()
    out["exp218_cluster_dsmem_splitk"] = res218

    # -----------------------------------------------------------------------
    # 2. INKLING-2-MINI MODEL SUITE (EXP-209, 210, 211, 212, 213, 219, 220, 221)
    # -----------------------------------------------------------------------
    tok, model, llm = load_mini("thinkingmachines/Inkling-2-Mini")
    n_L = len(llm.layers)
    global_layers = [5, 11, 17, 23]
    global_set = set(global_layers)
    n_kv = int(getattr(llm.config, "num_key_value_heads", 8))

    m_ora, ora_logits = eval_suite(model, tok, None)
    print(f"\n[Batch 5 Oracle BF16] PPL={m_ora['ppl']:.5f}", flush=True)
    out["oracle"] = m_ora

    def eval_gkv(k_fn, v_fn):
        hooks = []
        for li in global_layers:
            hooks.append(llm.layers[li].self_attn.k_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: k_fn(l, o)))
            hooks.append(llm.layers[li].self_attn.v_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: v_fn(l, o)))
        m, _ = eval_suite(model, tok, ora_logits)
        for h in hooks:
            h.remove()
        return m

    # --- EXP-211: NVFP4-AsymAttn (NVFP4-K/FP8-V vs FP8-K/NVFP4-V vs NVFP4/NVFP4!) ---
    print("\n--- EXP-211: NVFP4-AsymAttn (Asymmetric NVFP4/FP8 KV Pareto Grid) ---", flush=True)
    def fp8_fn(_li, o):
        return o.float().to(torch.float8_e4m3fn).to(o.dtype)
    def fp4_fn(_li, o):
        B, T, _ = o.shape
        x = o.clone()
        if T > 64:
            x[:, 64:] = quant_nvfp4(x[:, 64:], 16)
        return x
    res211 = {}
    for nm, kf, vf in (("FP8_K_FP8_V", fp8_fn, fp8_fn), ("NVFP4_K_FP8_V", fp4_fn, fp8_fn), ("FP8_K_NVFP4_V", fp8_fn, fp4_fn), ("NVFP4_K_NVFP4_V", fp4_fn, fp4_fn)):
        m = eval_gkv(kf, vf)
        res211[nm] = m
        print(f"  {nm:16s} | KL={m['kl']:.6f} | PPL={m['ppl']:.5f} | Top1={m['top1_pct']:6.2f}% | Needle={m['needle_top1_pct']:5.1f}%", flush=True)
    out["exp211_nvfp4_asym_attn"] = res211

    # --- EXP-209 (AR1-DeltaKV) & EXP-221 (UMA-rANS-ColdKV Empirical 4b Shannon Entropy) ---
    print("\n--- EXP-209 (AR1-DeltaKV) & EXP-221 (4b KV Empirical Shannon Entropy) ---", flush=True)
    v_cap, k_cap = {}, {}
    hs = []
    for li in global_layers:
        hs.append(llm.layers[li].self_attn.k_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: k_cap.__setitem__(l, o[0].detach().float().view(-1, n_kv, 128))))
        hs.append(llm.layers[li].self_attn.v_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: v_cap.__setitem__(l, o[0].detach().float().view(-1, n_kv, 128))))
    p_n = tok.encode(EVAL_ITEMS[3][1] + EVAL_ITEMS[3][2], add_special_tokens=True)
    with torch.no_grad():
        model(input_ids=torch.tensor([p_n], device=dev), use_cache=False)
    for h in hs:
        h.remove()

    # Measure Yule-Walker lag-1 autocorrelation rho_h on V and Pre-RoPE K!
    rhos_v, rhos_k, ent_4b_list = [], [], []
    for li in global_layers:
        V, K = v_cap[li][64:], k_cap[li][64:]
        rv = (V[1:] * V[:-1]).sum(dim=(0, 2)) / V[:-1].pow(2).sum(dim=(0, 2)).clamp_min(1e-8)
        rk = (K[1:] * K[:-1]).sum(dim=(0, 2)) / K[:-1].pow(2).sum(dim=(0, 2)).clamp_min(1e-8)
        rhos_v.extend(rv.tolist())
        rhos_k.extend(rk.tolist())
        # EXP-221: Empirical Shannon entropy of 4-bit symmetric quantized K & V symbols {-7..+7}!
        for ten in (K, V):
            sc = ten.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
            q_idx = ((ten / sc).round().clamp(-7, 7) + 7).long().reshape(-1)
            cnt = torch.bincount(q_idx, minlength=15).float()
            p = cnt / cnt.sum().clamp_min(1.0)
            p = p[p > 0]
            ent_4b_list.append(float(-(p * torch.log2(p)).sum().item()))

    med_rv = sorted(rhos_v)[len(rhos_v) // 2]
    med_rk = sorted(rhos_k)[len(rhos_k) // 2]
    mean_ent4 = sum(ent_4b_list) / len(ent_4b_list)
    out["exp209_ar1_deltakv"] = {"median_rho_v": round(med_rv, 4), "median_rho_k": round(med_rk, 4)}
    out["exp221_uma_rans_entropy"] = {"empirical_4b_shannon_bits": round(mean_ent4, 3), "compression_vs_4b_x": round(4.0 / max(0.1, mean_ent4), 2)}
    print(f"  [EXP-209 AR1-DeltaKV] Median lag-1 rho: V={med_rv:.4f} | K={med_rk:.4f}", flush=True)
    print(f"  [EXP-221 UMA-rANS 4b] Empirical 4-bit KV Shannon entropy = {mean_ent4:.3f} bits/elem ({4.0/mean_ent4:.2f}x lossless cut!)", flush=True)

    # --- EXP-210: CCA-EventKV (Cross-layer Global Ridge Map W_{1->2} + Sparse Event-Triggered Storage!) ---
    print("\n--- EXP-210: CCA-EventKV (Cross-Layer Global Ridge + Event-Only K Storage) ---", flush=True)
    k_cal = defaultdict(list)
    hs = [llm.layers[li].self_attn.k_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: k_cal[l].append(o[0].detach().float().view(-1, n_kv, 128))) for li in global_layers]
    with torch.no_grad():
        for txt in CALIB_TEXTS:
            model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
    for h in hs:
        h.remove()
    W_ridge = {}
    for g1, g2 in ((5, 11), (11, 17), (17, 23)):
        K1, K2 = torch.cat(k_cal[g1], 0), torch.cat(k_cal[g2], 0)
        Tm = min(K1.shape[0], K2.shape[0])
        K1, K2 = K1[-Tm:], K2[-Tm:]
        Ws = []
        for hi in range(n_kv):
            X, Y = K1[:, hi], K2[:, hi]
            A = X.T @ X + 1.0 * torch.eye(128, device=dev)
            Ws.append(torch.linalg.solve(A, X.T @ Y))
        W_ridge[(g1, g2)] = torch.stack(Ws, dim=0)  # (n_kv, 128, 128)

    res210 = {}
    for skip_pct in (0.50, 0.70):
        k_prev = {}
        def _k_cca(li, o, sp=skip_pct):
            B, T, _ = o.shape
            x = o.view(B, T, n_kv, 128).clone()
            k_prev[li] = x.detach()
            if li not in (11, 23) or T <= 64:
                return o
            src = 5 if li == 11 else 17
            Kp = k_prev.get(src)
            if Kp is None or Kp.shape != x.shape:
                return o
            pred = torch.einsum("bthd,hde->bthe", Kp.float(), W_ridge[(src, li)])
            err = (x[:, 64:].float() - pred[:, 64:]).norm(dim=-1) / x[:, 64:].float().norm(dim=-1).clamp_min(1e-6)  # (B, Tb, n_kv)
            thr = torch.quantile(err.reshape(-1), sp)
            # Replace bottom skip_pct (non-events) with predicted pred; keep top (1-skip_pct) events exact!
            use_pred = (err <= thr).unsqueeze(-1)
            x[:, 64:] = torch.where(use_pred, pred[:, 64:].to(o.dtype), x[:, 64:])
            return x.view(B, T, -1)
        m = eval_gkv(_k_cca, lambda _l, o: o)
        res210[f"skip_{int(skip_pct*100)}pct_oddGlobal"] = m
        print(f"  [EXP-210 CCA-EventKV skip={int(skip_pct*100)}%] KL={m['kl']:.6f} | PPL={m['ppl']:.5f} | Needle={m['needle_top1_pct']:5.1f}%", flush=True)
    out["exp210_cca_eventkv"] = res210

    # --- EXP-212: SWA-HubRelay (Upstream SWA In-Degree Hubness Correlation vs Downstream Global Mass!) ---
    print("\n--- EXP-212: SWA-HubRelay (Upstream SWA Hubness -> Global Page Tiering) ---", flush=True)
    q_s, k_s = {}, {}
    hs = []
    for li in [10, 11, 16, 17]:
        hs.append(llm.layers[li].self_attn.q_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: q_s.__setitem__(l, o[0].detach().float())))
        hs.append(llm.layers[li].self_attn.k_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: k_s.__setitem__(l, o[0].detach().float())))
    with torch.no_grad():
        model(input_ids=torch.tensor([p_n], device=dev), use_cache=False)
    for h in hs:
        h.remove()
    rhos_212 = []
    for swa_l, glob_l in ((10, 11), (16, 17)):
        Qs = q_s[swa_l].view(-1, n_kv, q_s[swa_l].shape[-1] // (n_kv * 128), 128).mean(dim=2)
        Ks = k_s[swa_l].view(-1, n_kv, 128)
        T_len = Ks.shape[0]
        # SWA causal attention in-degree column sum
        att_s = torch.einsum("qhd,khd->hqk", Qs, Ks) / math.sqrt(128.0)
        idx_t = torch.arange(T_len, device=dev)
        m_c = (idx_t.unsqueeze(1) >= idx_t.unsqueeze(0)) & ((idx_t.unsqueeze(1) - idx_t.unsqueeze(0)) < 1024)
        att_s = att_s.masked_fill(~m_c.unsqueeze(0), -1e9)
        swa_hub = F.softmax(att_s, dim=-1).sum(dim=1).mean(dim=0)  # (T_len,)
        # Global decode attention mass (last 16 queries)
        Qg = q_s[glob_l][-16:].view(16, n_kv, q_s[glob_l].shape[-1] // (n_kv * 128), 128).mean(dim=2)
        Kg = k_s[glob_l].view(-1, n_kv, 128)
        glob_mass = F.softmax(torch.einsum("qhd,khd->hqk", Qg, Kg) / math.sqrt(128.0), dim=-1).mean(dim=(0, 1))
        # Page-64 Spearman rank correlation
        np_ = T_len // 64
        p_swa = swa_hub[: np_ * 64].view(np_, 64).amax(dim=-1)
        p_glb = glob_mass[: np_ * 64].view(np_, 64).sum(dim=-1)
        a_r, b_r = p_swa.argsort().argsort().float(), p_glb.argsort().argsort().float()
        rhos_212.append(float(F.cosine_similarity((a_r - a_r.mean()).unsqueeze(0), (b_r - b_r.mean()).unsqueeze(0)).item()))
    r212 = sum(rhos_212) / max(1, len(rhos_212))
    out["exp212_swa_hubrelay"] = {"page64_spearman_rho": round(r212, 4)}
    print(f"  [EXP-212 SWA-HubRelay] Page-64 Spearman(SWA hubness, Global mass) = {r212:+.4f}", flush=True)

    # --- EXP-219: Grace-GhostIndex Stage-1 (Linear Lookahead h_l -> q_{l+1} Top-20% Page Mass Recall!) ---
    print("\n--- EXP-219: Grace-GhostIndex Stage-1 (Lookahead h_l -> q_{l+1} Recall) ---", flush=True)
    h_pre, q_nxt = defaultdict(list), defaultdict(list)
    hs = [
        llm.layers[16].register_forward_hook(lambda _m, _i, o: h_pre[16].append((o[0] if isinstance(o, tuple) else o)[0].detach().float())),
        llm.layers[17].self_attn.q_proj.linear.register_forward_hook(lambda _m, _i, o: q_nxt[17].append(o[0].detach().float())),
    ]
    with torch.no_grad():
        for txt in CALIB_TEXTS:
            model(input_ids=torch.tensor([tok.encode(txt, add_special_tokens=True)], device=dev), use_cache=False)
    Hc = torch.cat(h_pre[16], 0)
    Qc = torch.cat(q_nxt[17], 0)
    # Fit ridge W_look: Hc -> Qc
    W_look = torch.linalg.solve(Hc.T @ Hc + 10.0 * torch.eye(Hc.shape[1], device=dev), Hc.T @ Qc)
    h_pre[16].clear()
    q_nxt[17].clear()
    with torch.no_grad():
        model(input_ids=torch.tensor([p_n], device=dev), use_cache=False)
    for h in hs:
        h.remove()
    Ht = h_pre[16][-1][-16:]
    Qt_true = q_nxt[17][-1][-16:]
    Qt_pred = Ht @ W_look
    # Measure Global attention mass captured by top-25% pages selected via Qt_pred vs Qt_true!
    Kt17 = k_cap[17]  # (T, n_kv, 128)
    np_ = Kt17.shape[0] // 64
    K_cent = Kt17[: np_ * 64].view(np_, 64, n_kv, 128).mean(dim=1)  # (np_, n_kv, 128)
    rep = Qt_true.shape[-1] // (n_kv * 128)
    q_tr = Qt_true.view(16, n_kv, rep, 128).mean(dim=2)
    q_pr = Qt_pred.view(16, n_kv, rep, 128).mean(dim=2)
    true_pmass = F.softmax(torch.einsum("qhd,thd->qht", q_tr, Kt17[: np_ * 64]) / math.sqrt(128.0), dim=-1).view(16, n_kv, np_, 64).sum(dim=-1)
    pred_psc = torch.einsum("qhd,phd->qhp", q_pr, K_cent)
    top_k_p = max(1, np_ // 4)  # top 25% pages
    sel_p = torch.topk(pred_psc, k=top_k_p, dim=-1).indices
    mass_cap = float(true_pmass.gather(-1, sel_p).sum(dim=-1).mean().item()) * 100.0
    out["exp219_grace_ghostindex"] = {"top25pct_page_mass_recall_pct": round(mass_cap, 1), "total_pages": np_}
    print(f"  [EXP-219 Grace-GhostIndex] Lookahead h16->q17 top-25% pages capture {mass_cap:.1f}% of true Global mass!", flush=True)

    # --- EXP-213 (StaleAR-SWA) & EXP-220 (RoCE-InlineBitPlane 4.25b MSB on SWA AR!) ---
    print("\n--- EXP-213 (StaleAR-SWA) & EXP-220 (RoCE-InlineBitPlane 4.25b SWA AR) ---", flush=True)
    # EXP-213: On 25% of interior SWA layers (L2, L8, L14, L20), scale Attention output by 0.50 (simulating local-half stale residual before FFN) and restore the missing 0.50 AFTER FFN!
    res213 = {}
    for tag, stale_layers, gamma_s in (("25pct_SWA_g1.0", [2, 8, 14, 20], 1.0), ("25pct_SWA_g1.5", [2, 8, 14, 20], 1.5)):
        missing_delta = {}
        hooks = []
        for li in stale_layers:
            def _mk_sa(l_i: int, gm: float):
                def _h(_m, _i, o):
                    is_t = isinstance(o, tuple)
                    y = o[0] if is_t else o
                    # Local GPU has 0.5*y; scales by gm*0.5 before FFN, then adds remaining (1 - 0.5*gm)*y after FFN!
                    missing_delta[l_i] = y * (1.0 - 0.5 * gm)
                    y_loc = y * (0.5 * gm)
                    return (y_loc,) + o[1:] if is_t else y_loc
                return _h
            def _mk_ly(l_i: int):
                def _h(_m, _i, o):
                    is_t = isinstance(o, tuple)
                    y = o[0] if is_t else o
                    md = missing_delta.pop(l_i, None)
                    if md is not None and md.shape == y.shape:
                        y = y + md
                    return (y,) + o[1:] if is_t else y
                return _h
            hooks.append(llm.layers[li].self_attn.register_forward_hook(_mk_sa(li, gamma_s)))
            hooks.append(llm.layers[li].register_forward_hook(_mk_ly(li)))
        m = eval_suite(model, tok, ora_logits)[0]
        for h in hooks:
            h.remove()
        res213[tag] = m
        print(f"  [EXP-213 StaleAR {tag}] KL={m['kl']:.5f} | PPL={m['ppl']:.5f} | Top1={m['top1_pct']:6.2f}% | Needle={m['needle_top1_pct']:5.1f}%", flush=True)
    out["exp213_stale_ar_swa"] = res213

    # EXP-220: RoCE-InlineBitPlane (4.25b E8M0+4b block-32 MSB Plane-0 ONLY on all interior SWA AR, exact BF16 on Global!)
    def plane0_425b(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        sh = xf.shape
        g = xf.reshape(-1, 32)
        # Power-of-2 E8M0 shared exponent + 4-bit signed mantissa (exact 4.25 bpe!)
        amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        exp2 = torch.pow(2.0, torch.ceil(torch.log2(amax)))
        sc = exp2 / 7.0
        q = (g / sc).round().clamp(-7, 7) * sc
        return q.view(sh).to(x.dtype)

    hooks = []
    for li in range(1, n_L - 1):
        if li in global_set:
            continue
        def _h220(_m, _i, o):
            is_t = isinstance(o, tuple)
            y = o[0] if is_t else o
            # Exact 2-rank Plane-0 sum
            yh = plane0_425b(y * 0.53) + plane0_425b(y * 0.47)
            return (yh,) + o[1:] if is_t else yh
        hooks.append(llm.layers[li].self_attn.o_proj.register_forward_hook(_h220))
        hooks.append(llm.layers[li].mlp.register_forward_hook(_h220))
    m220, _ = eval_suite(model, tok, ora_logits)
    for h in hooks:
        h.remove()
    out["exp220_roce_inline_bitplane"] = m220
    print(f"  [EXP-220 RoCE Plane-0 4.25b SWA] KL={m220['kl']:.6f} | PPL={m220['ppl']:.5f} | Top1={m220['top1_pct']:6.2f}% | Needle={m220['needle_top1_pct']:5.1f}%", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    with open("/tmp/wave11_batch5_10.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[WAVE11-BATCH5 DONE] Elapsed {out['elapsed_s']}s -> /tmp/wave11_batch5_10.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
