#!/usr/bin/env python3
"""
Suite 1 — 9 Wild Real-Weights GPU Kill-Tests on thinkingmachines/Inkling-2-Mini (BF16 + 2b WHT128):
  - EXP-073 (WHT-Suture): Zero-retrellis closed-form svh Wiener suture + router (b_l, tau_l) repair
  - EXP-074 (Spill-Budgeted Super-K): Elastic k in {4, 8, 12} with Norm-Preserving Tail Taper
  - EXP-075 (AttnRes Depth-Wiener): Per-block 2b SNR heterogeneity + tiny depth-gain calibration
  - EXP-076 (SwiGLU-SURE): Fused rational Wiener shrinkage a *= a^2 / (a^2 + tau^2) on 2b SwiGLU
  - EXP-077 (Causal Expert-Gravity): 100% causal hysteresis routing (unbiased weights) -> U(4)/U(8)
  - EXP-078 (WHT-SimHash Tail Memoizer): Free 64-bit WHT sign-hash 4-slot LRU cache for tail experts
  - EXP-093 (Align-Then-Correct Sidecar): Closed-form asymmetric o_proj r=32 sidecar vs sym SVD
  - EXP-094 (TriLens Global-vs-SWA Contrast): Top-32 logit contrast (L23 vs pre-Global SWA) on needles
  - EXP-095 (CurveTQ + Butterfly Hybrid): Hessian-weighted 2b MSE (WHT128 vs CurveTQ vs 3-stage Givens)

Runs on 1x RTX PRO 6000 Blackwell (sm_120, 300 W). Zero private paths or IPs.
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

LLOYD_2B = (-1.51041761, -0.45278004, 0.45278004, 1.51041761)

CALIB_TEXTS = [
    "Problem: Compute sum_{k=1}^{20} k^2. Solution: n(n+1)(2n+1)/6 = 20*21*41/6 = 2870.",
    "Problem: Solve 3x + 7 == 1 (mod 11). Solution: 3x == 5 (mod 11), so x == 9 (mod 11).",
    "```python\ndef merge_sort(a):\n    if len(a) <= 1: return a\n    m = len(a)//2\n    L, R = merge_sort(a[:m]), merge_sort(a[m:])\n    out, i, j = [], 0, 0\n    while i < len(L) and j < len(R):\n        if L[i] <= R[j]: out.append(L[i]); i += 1\n        else: out.append(R[j]); j += 1\n    return out + L[i:] + R[j:]\n```",
    "```python\nimport heapq\ndef dijkstra(g, s):\n    dist = {s: 0}; pq = [(0, s)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, 10**18): continue\n        for v, w in g.get(u, ()):\n            if d + w < dist.get(v, 10**18): dist[v] = d + w; heapq.heappush(pq, (d + w, v))\n    return dist\n```",
    '{"tool":"run_bench","args":{"model":"Inkling-2-Small","kv_bits":2.25,"batch":[1,2,3],"seed":42}}',
    "Problem: How many subsets of {1..8} have size 3? Solution: C(8,3) = 56.",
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
        "json_batch",
        "Output a JSON config for Blackwell inference:\n```json\n",
        '{"engine":"tensorfold","arch":"sm_120","power_w":300,"kv_cache":"anchor2_2.25b","spec_draft":"json_dual_sam16","prefill_skip":{"mode":"anchor_protected","global_skip":0.0,"swa_skip":0.45}}\n```',
    ),
    (
        "needle_2k",
        "\n".join(
            [f"Telemetry #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 55)]
            + ["CRITICAL RECORD: The exact secret passkey is ORION-KEY-91827-DELTA. Quote verbatim."]
            + [f"Telemetry #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(55, 110)]
        )
        + "\nQuestion: What is the exact secret passkey?\nAnswer:",
        " The exact secret passkey is ORION-KEY-91827-DELTA.",
    ),
]


def get_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def rht_quant_2bit(w: torch.Tensor, H: torch.Tensor, seed: int, group_size: int = 128) -> torch.Tensor:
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
    flat = x.reshape(-1, group_size)
    std = flat.std(dim=-1, keepdim=True).clamp_min(1e-8)
    cents = torch.tensor(LLOYD_2B, dtype=torch.float32, device=dev)
    idx = ((flat / std).unsqueeze(-1) - cents).abs().argmin(dim=-1)
    q = (cents[idx] * std).view(R, C)
    q = torch.matmul(H.T, q.view(R // b, b, C)).view(R, C)
    q = torch.matmul(q.view(R, C // b, b), H).view(R, C)
    if pr or pc:
        q = q[:rows, :cols]
    q = q * sr[:, None] * sc[None, :]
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


def eval_model(
    model: nn.Module,
    tok: Any,
    oracle_logits: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    dev = torch.device("cuda:0")
    out_logits: dict[str, torch.Tensor] = {}
    nll_sum, tok_cnt = 0.0, 0
    kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
    needle_kl, needle_t1 = 0.0, 1.0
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
            out_logits[name] = pred.cpu()
            if oracle_logits is not None:
                ref = oracle_logits[name].to(dev)
                p_ref = F.softmax(ref, dim=-1)
                kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                t1 = int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                top1_ok += t1
                kl_cnt += int(kl.numel())
                if name == "needle_2k":
                    needle_kl = float(kl.mean().item())
                    needle_t1 = t1 / max(1, int(kl.numel()))
    return (
        {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if oracle_logits is not None else 0.0,
            "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if oracle_logits is not None else 100.0,
            "needle_kl": round(needle_kl, 6),
            "needle_top1_pct": round(needle_t1 * 100.0, 2),
        },
        out_logits,
    )


def get_router_and_topk(mlp: nn.Module) -> tuple[nn.Module | None, int]:
    r = getattr(mlp, "gate", None) or getattr(mlp, "router", None)
    k = int(getattr(mlp, "top_k", getattr(mlp, "num_experts_per_tok", 8)))
    return r, k


def get_expert_linear_fn(experts: nn.Module):
    """Returns helper (is_fused, n_experts, run_single_expert(e, x, sure_c)) supporting both fused 3D and ModuleList."""
    is_fused = hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj")
    if is_fused:
        n_e = int(experts.down_proj.shape[0])
        def run_e(e: int, x: torch.Tensor, sure_c: float = 0.0) -> torch.Tensor:
            w_gu = experts.gate_up_proj[e]
            gu = F.linear(x, w_gu) if w_gu.shape[1] == x.shape[-1] else (x @ w_gu)
            g, u = gu.chunk(2, dim=-1)
            a = F.silu(g) * u
            if sure_c > 0.0:
                af = a.float()
                rms = af.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                tau2 = (sure_c * rms) ** 2
                a2 = af * af
                a = (af * (a2 / (a2 + tau2))).to(a.dtype)
            w_d = experts.down_proj[e]
            return F.linear(a, w_d) if w_d.shape[1] == a.shape[-1] else (a @ w_d)
        return True, n_e, run_e
    else:
        n_e = len(experts)
        def run_e(e: int, x: torch.Tensor, sure_c: float = 0.0) -> torch.Tensor:
            em = experts[e]
            a = F.silu(em.gate_proj(x)) * em.up_proj(x)
            if sure_c > 0.0:
                af = a.float()
                rms = af.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                tau2 = (sure_c * rms) ** 2
                a2 = af * af
                a = (af * (a2 / (a2 + tau2))).to(a.dtype)
            return em.down_proj(a)
        return False, n_e, run_e


# ===========================================================================
# RUN 1: EXP-077 (Causal Expert-Gravity) + EXP-078 (WHT-SimHash Memoizer) on BF16
# ===========================================================================
def run_exp077_gravity(model: nn.Module, llm: nn.Module, tok: Any, ora_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ EXP-077: CAUSAL EXPERT-GRAVITY (REAL ROUTER HYSTERESIS) ================", flush=True)
    dev = torch.device("cuda:0")
    moe_layers = [i for i, ly in enumerate(llm.layers) if hasattr(ly, "mlp") and hasattr(ly.mlp, "experts")]
    results = {}

    for gamma in (0.0, 0.05, 0.10, 0.15, 0.25, 0.40):
        u4_list, u8_list = [], []
        orig_fwds = {}

        for li in moe_layers:
            mlp = llm.layers[li].mlp
            router, top_k = get_router_and_topk(mlp)
            if router is None or not hasattr(router, "weight"):
                continue
            exp_mod = mlp.experts
            orig_fwds[li] = exp_mod.forward
            is_global = li in (5, 11, 17, 23)
            g_eff = gamma * 0.5 if is_global else gamma

            def _mk_fwd(layer_i: int, r_mod: nn.Module, orig_f, ge: float, k_val: int):
                def _fwd(hidden_states, top_k_index, top_k_weights):
                    hs = hidden_states.reshape(-1, hidden_states.shape[-1])
                    T = hs.shape[0]
                    # Recompute exact Inkling2 router scores (score_fn + e_score_correction_bias + routed_scaling_factor!)
                    with torch.no_grad():
                        z = F.linear(hs.float(), r_mod.weight.float())
                        scores = r_mod.score_fn(z) if hasattr(r_mod, "score_fn") else torch.sigmoid(z)
                        bias = getattr(r_mod, "e_score_correction_bias", None)
                        sel_base = scores + bias.float() if bias is not None else scores
                        r_scale = float(getattr(r_mod, "routed_scaling_factor", 1.0))
                        E = scores.shape[-1]
                        if ge > 0.0 and T > 1:
                            g_trace = torch.zeros(E, device=z.device, dtype=torch.float32)
                            sel_idx = torch.empty((T, k_val), device=z.device, dtype=torch.long)
                            sel_w = torch.empty((T, k_val), device=z.device, dtype=top_k_weights.dtype)
                            # Causal sequential update (scale gamma relative to score range [0,1]!)
                            for t in range(T):
                                s_t = scores[t]
                                _, idx_t = torch.topk(sel_base[t] + ge * g_trace, k=k_val, dim=-1)
                                sel_idx[t] = idx_t
                                # UNBIASED weights using exact native score_fn + routed_scaling_factor!
                                w_t = s_t[idx_t]
                                w_t = (w_t / (w_t.sum() + 1e-20)) * r_scale
                                sel_w[t] = w_t.to(top_k_weights.dtype)
                                g_trace.mul_(0.4)
                                g_trace.scatter_add_(0, idx_t, torch.full_like(idx_t, 0.6, dtype=torch.float32))
                            new_idx = sel_idx.view_as(top_k_index)
                            new_w = sel_w.view_as(top_k_weights)
                        else:
                            new_idx, new_w = top_k_index, top_k_weights

                        # Measure exact U(4) and U(8) unique experts over windows!
                        flat_i = new_idx.reshape(-1, k_val)
                        for win, acc in ((4, u4_list), (8, u8_list)):
                            for s0 in range(0, T - win + 1, win):
                                acc.append(int(torch.unique(flat_i[s0 : s0 + win]).numel()))
                    return orig_f(hidden_states, new_idx, new_w)
                return _fwd

            exp_mod.forward = _mk_fwd(li, router, orig_fwds[li], g_eff, top_k)

        try:
            m, _ = eval_model(model, tok, ora_logits)
        finally:
            for li, orig_f in orig_fwds.items():
                llm.layers[li].mlp.experts.forward = orig_f

        u4 = sum(u4_list) / max(1, len(u4_list))
        u8 = sum(u8_list) / max(1, len(u8_list))
        results[str(gamma)] = {"u4": round(u4, 2), "u8": round(u8, 2), **m}
        print(
            f"  gamma={gamma:4.2f} | U(4)={u4:5.2f} U(8)={u8:5.2f} | PPL={m['ppl']:.4f} | KL={m['kl']:.5f} | Top1={m['top1_pct']:6.2f}%",
            flush=True,
        )
    return results


def run_exp078_wht_simhash(model: nn.Module, llm: nn.Module, tok: Any, ora_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ EXP-078: WHT-SIMHASH TAIL-EXPERT MEMOIZER ================", flush=True)
    dev = torch.device("cuda:0")
    H128 = get_hadamard(128, dev)
    moe_layers = [i for i, ly in enumerate(llm.layers) if hasattr(ly, "mlp") and hasattr(ly.mlp, "experts")]
    # Test on 6 representative mid+late layers (both SWA & Global) for fast exact GPU timing
    target_layers = [li for li in (8, 11, 14, 17, 20, 23) if li in moe_layers]
    results = {}

    for mode, d_max in (("hit_d4", 4), ("hit_d8", 8), ("hit_d12", 12), ("drop_same_d12", 12)):
        drop_instead = mode.startswith("drop_")
        total_tail, total_hits = 0, 0
        rel_errs = []
        orig_fwds = {}

        for li in target_layers:
            exp_mod = llm.layers[li].mlp.experts
            orig_fwds[li] = exp_mod.forward
            _, n_e, run_e = get_expert_linear_fn(exp_mod)

            def _mk_fwd(orig_f, ne: int, re_fn, dmax: int, do_drop: bool):
                def _fwd(hidden_states, top_k_index, top_k_weights):
                    nonlocal total_tail, total_hits
                    orig_shape = hidden_states.shape
                    hs = hidden_states.reshape(-1, orig_shape[-1])
                    idx = top_k_index.reshape(-1, top_k_index.shape[-1])
                    wts = top_k_weights.reshape(-1, top_k_weights.shape[-1])
                    T, D = hs.shape
                    K = idx.shape[-1]

                    # Compute free 64-bit WHT128 sign hash on first 128 dims of normalized hidden state!
                    x128 = F.rms_norm(hs[:, :128].float(), (128,)) @ H128.T
                    bits = (x128[:, :64] >= 0)  # (T, 64) bool
                    norms = hs.float().norm(dim=-1).clamp_min(1e-6)  # (T,)

                    # Per-expert 4-slot LRU cache: list of (bits_64, norm, y_vec_fp16)
                    cache: dict[int, list[tuple[torch.Tensor, float, torch.Tensor]]] = defaultdict(list)
                    out = torch.zeros_like(hs)

                    # Sort token's k experts by descending weight so ranks 0..3 are heavy, 4..7 are tail
                    order = torch.argsort(wts, dim=-1, descending=True)
                    idx_s = torch.gather(idx, 1, order)
                    wts_s = torch.gather(wts, 1, order)

                    for t in range(T):
                        xt = hs[t : t + 1]
                        bt = bits[t]
                        nt = float(norms[t].item())
                        acc = torch.zeros((1, D), device=hs.device, dtype=torch.float32)
                        for rank in range(K):
                            e = int(idx_s[t, rank].item())
                            we = float(wts_s[t, rank].item())
                            is_tail = (rank >= K // 2) and (we < 0.09)
                            used_cache = False
                            if is_tail:
                                total_tail += 1
                                slots = cache.get(e)
                                if slots:
                                    best_d, best_slot = 65, None
                                    for sl in slots:
                                        dh = int((bt ^ sl[0]).sum().item())
                                        if dh < best_d:
                                            best_d, best_slot = dh, sl
                                    if best_d <= dmax and best_slot is not None:
                                        total_hits += 1
                                        used_cache = True
                                        if not do_drop:
                                            y_hat = best_slot[2].float() * (nt / best_slot[1])
                                            acc += we * y_hat
                                            if len(rel_errs) < 400:
                                                y_true = re_fn(e, xt, 0.0).float()
                                                rel_errs.append(float((y_hat - y_true).norm().item() / y_true.norm().clamp_min(1e-6).item()))
                            if not used_cache:
                                ye = re_fn(e, xt, 0.0)
                                acc += we * ye.float()
                                # Update 4-slot LRU cache
                                sls = cache[e]
                                sls.append((bt, nt, ye.detach().to(torch.float16)))
                                if len(sls) > 4:
                                    sls.pop(0)
                        out[t] = acc[0].to(hs.dtype)
                    return out.view(orig_shape)
                return _fwd

            exp_mod.forward = _mk_fwd(orig_fwds[li], n_e, run_e, d_max, drop_instead)

        try:
            m, _ = eval_model(model, tok, ora_logits)
        finally:
            for li, orig_f in orig_fwds.items():
                llm.layers[li].mlp.experts.forward = orig_f

        hit_pct = total_hits / max(1, total_tail) * 100.0
        mean_err = sum(rel_errs) / max(1, len(rel_errs)) if rel_errs else 0.0
        results[mode] = {"tail_hit_pct": round(hit_pct, 2), "mean_hit_l2_err": round(mean_err, 3), **m}
        print(
            f"  {mode:15s} | TailHit={hit_pct:5.2f}% | HitL2Err={mean_err:.3f} | PPL={m['ppl']:.4f} | KL={m['kl']:.5f} | Top1={m['top1_pct']:6.2f}%",
            flush=True,
        )
    return results


# ===========================================================================
# RUN 2: EXP-095 (CurveTQ vs WHT128 vs 3-Stage Givens-Butterfly 2-bit MSE)
# ===========================================================================
def run_exp095_curvetq_butterfly(model: nn.Module, llm: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n================ EXP-095: CURVETQ vs WHT128 vs 3-STAGE GIVENS-BUTTERFLY (2b MSE) ================", flush=True)
    dev = torch.device("cuda:0")
    H128 = get_hadamard(128, dev)

    # Collect real activation diagonal Hessians H_ii = E[x_i^2] on L11 (Global) & L14 (SWA) q_proj and expert down/gate
    h_diag: dict[str, torch.Tensor] = {}
    hooks = []
    targets = [
        ("L11_global_q_proj", llm.layers[11].self_attn.q_proj.linear),
        ("L17_global_q_proj", llm.layers[17].self_attn.q_proj.linear),
        ("L11_global_o_proj", llm.layers[11].self_attn.o_proj.linear),
        ("L14_swa_q_proj", llm.layers[14].self_attn.q_proj.linear),
    ]
    for name, mod in targets:
        def _mk(nm: str):
            def _h(_m, inp):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                s = x.pow(2).sum(dim=0)
                h_diag[nm] = s if nm not in h_diag else (h_diag[nm] + s)
            return _h
        hooks.append(mod.register_forward_pre_hook(_mk(name)))

    with torch.no_grad():
        for txt in CALIB_TEXTS:
            ids = torch.tensor([tok.encode(txt, add_special_tokens=True)], dtype=torch.long, device=dev)
            model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()

    def hessian_mse(W: torch.Tensor, Q: torch.Tensor, h: torch.Tensor) -> float:
        diff = W.float() - Q.float()
        return float(((diff.pow(2) * h.unsqueeze(0)).sum() / (W.float().pow(2) * h.unsqueeze(0)).sum().clamp_min(1e-12)).item())

    def quant_2b_curvetq(W: torch.Tensor, h: torch.Tensor, gs: int = 128) -> torch.Tensor:
        """Rotation-free Curvature-Weighted 2-bit quant: scales columns by sqrt(H_ii) before Lloyd-Max."""
        wf = W.float()
        sw = h.clamp_min(1e-8).sqrt()
        ws = wf * sw.unsqueeze(0)  # Curvature-weighted space!
        R, C = ws.shape
        pc = (gs - (C % gs)) % gs
        if pc:
            ws = F.pad(ws, (0, pc))
        flat = ws.view(R, -1, gs)
        std = flat.std(dim=-1, keepdim=True).clamp_min(1e-8)
        cents = torch.tensor(LLOYD_2B, dtype=torch.float32, device=W.device)
        idx = ((flat / std).unsqueeze(-1) - cents).abs().argmin(dim=-1)
        q = (cents[idx] * std).view(R, -1)[:, :C]
        return (q / sw.unsqueeze(0)).to(W.dtype)

    def quant_2b_butterfly3(W: torch.Tensor, h: torch.Tensor, steps: int = 40) -> torch.Tensor:
        """3-Stage Learned Orthogonal Givens-Butterfly Rotation (O(n log n) exact orthogonal!) + 2b Lloyd-Max."""
        wf = W.float()
        R, C = wf.shape
        # Pairwise Givens angles for 3 butterfly stages: strides 1, 2, 4
        thetas = nn.Parameter(torch.zeros((3, C // 2), device=W.device, dtype=torch.float32))
        opt = torch.optim.Adam([thetas], lr=0.12)
        sw = h.clamp_min(1e-8).sqrt()

        def apply_b(X: torch.Tensor, inv: bool = False) -> torch.Tensor:
            Y = X
            stages = [0, 1, 2] if not inv else [2, 1, 0]
            for st in stages:
                stride = 1 << st
                Y_blk = Y.view(R, C // (2 * stride), 2, stride)
                th = thetas[st].view(1, C // (2 * stride), stride)
                c, s = torch.cos(th), torch.sin(th)
                if inv:
                    s = -s
                a, b_v = Y_blk[:, :, 0, :], Y_blk[:, :, 1, :]
                Y = torch.stack([c * a - s * b_v, s * a + c * b_v], dim=2).reshape(R, C)
            return Y

        # Optimize angles to minimize peak-to-RMS kurtosis (proxy for 2b Lloyd-Max error) in curvature-weighted space!
        ws = wf * sw.unsqueeze(0)
        for _ in range(steps):
            opt.zero_grad()
            rot = apply_b(ws, inv=False)
            # Minimize 4th moment / kurtosis -> smooths outliers into Gaussian for 2-bit Lloyd-Max!
            loss = rot.pow(4).mean() / (rot.pow(2).mean().pow(2) + 1e-8)
            loss.backward()
            opt.step()

        with torch.no_grad():
            rot = apply_b(ws, inv=False)
            flat = rot.view(R, -1, 128)
            std = flat.std(dim=-1, keepdim=True).clamp_min(1e-8)
            cents = torch.tensor(LLOYD_2B, dtype=torch.float32, device=W.device)
            idx = ((flat / std).unsqueeze(-1) - cents).abs().argmin(dim=-1)
            q_rot = (cents[idx] * std).view(R, C)
            q = apply_b(q_rot, inv=True) / sw.unsqueeze(0)
        return q.to(W.dtype)

    res = {}
    for idx_t, (name, mod) in enumerate(targets):
        W = mod.weight.data
        h = h_diag[name] / max(1.0, float(h_diag[name].mean().item()))
        q_wht = rht_quant_2bit(W, H128, seed=100 + idx_t)
        q_ctq = quant_2b_curvetq(W, h)
        q_bfy = quant_2b_butterfly3(W, h)
        m_wht = hessian_mse(W, q_wht, h)
        m_ctq = hessian_mse(W, q_ctq, h)
        m_bfy = hessian_mse(W, q_bfy, h)
        res[name] = {
            "wht128_hmse": round(m_wht, 5),
            "curvetq_hmse": round(m_ctq, 5),
            "butterfly3_hmse": round(m_bfy, 5),
            "curvetq_vs_wht_pct": round((m_ctq / m_wht - 1.0) * 100.0, 1),
            "butterfly3_vs_wht_pct": round((m_bfy / m_wht - 1.0) * 100.0, 1),
        }
        print(
            f"  {name:18s} | WHT128={m_wht:.5f} | CurveTQ={m_ctq:.5f} ({res[name]['curvetq_vs_wht_pct']:+5.1f}%) "
            f"| Butterfly3={m_bfy:.5f} ({res[name]['butterfly3_vs_wht_pct']:+5.1f}%)",
            flush=True,
        )
    return res


# ===========================================================================
# RUN 3: 2b WHT128 Quantized Tail-6 Suite -> EXP-073, 074, 075, 076, 093, 094!
# ===========================================================================
def run_2b_repair_suite(model: nn.Module, llm: nn.Module, tok: Any, ora_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ 2b WHT128 SUITE: EXP-073, 074, 075, 076, 093, 094 ================", flush=True)
    dev = torch.device("cuda:0")
    H128 = get_hadamard(128, dev)
    n_L = len(llm.layers)
    q_layers = list(range(n_L - 8, n_L))  # L16..L23 (last 8 layers -> strong realistic 2b drift!)

    # Capture BF16 teacher signals on CALIB_TEXTS BEFORE quantizing (for EXP-073, EXP-075, EXP-093)
    bf16_mlp_out: dict[int, list[torch.Tensor]] = defaultdict(list)
    bf16_router_logits: dict[int, list[torch.Tensor]] = defaultdict(list)
    bf16_oproj_out: dict[int, list[torch.Tensor]] = defaultdict(list)
    bf16_layer_out: dict[int, list[torch.Tensor]] = defaultdict(list)
    hooks = []

    for li in q_layers:
        ly = llm.layers[li]
        def _mk_mlp(l_i: int):
            def _h(_m, inp, out):
                y = out[0] if isinstance(out, tuple) else out
                bf16_mlp_out[l_i].append(y.detach().float().reshape(-1, y.shape[-1]).cpu())
                r_mod, _ = get_router_and_topk(_m)
                if r_mod is not None and hasattr(r_mod, "weight"):
                    x = inp[0].detach()
                    bf16_router_logits[l_i].append(F.linear(x.to(r_mod.weight.dtype), r_mod.weight).float().reshape(-1, r_mod.weight.shape[0]).cpu())
            return _h
        hooks.append(ly.mlp.register_forward_hook(_mk_mlp(li)))

        def _mk_op(l_i: int):
            def _h(_m, inp, out):
                bf16_oproj_out[l_i].append(out.detach().float().reshape(-1, out.shape[-1]).cpu())
            return _h
        hooks.append(ly.self_attn.o_proj.linear.register_forward_hook(_mk_op(li)))

        def _mk_ly(l_i: int):
            def _h(_m, inp, out):
                y = out[0] if isinstance(out, tuple) else out
                bf16_layer_out[l_i].append(y.detach().float().reshape(-1, y.shape[-1]).cpu())
            return _h
        hooks.append(ly.register_forward_hook(_mk_ly(li)))

    with torch.no_grad():
        for txt in CALIB_TEXTS:
            ids = torch.tensor([tok.encode(txt, add_special_tokens=True)], dtype=torch.long, device=dev)
            model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()

    # Quantize L16..L23 MoE experts (gate_up + down) AND o_proj.linear to 2.0b WHT128!
    saved_w: dict[str, torch.Tensor] = {}
    t0 = time.perf_counter()
    for li in q_layers:
        ly = llm.layers[li]
        # Quantize o_proj.linear
        op = ly.self_attn.o_proj.linear
        saved_w[f"L{li}.o"] = op.weight.data.cpu().clone()
        op.weight.data.copy_(rht_quant_2bit(op.weight.data, H128, seed=li * 1000 + 1))
        # Quantize MoE experts
        ex = ly.mlp.experts
        if hasattr(ex, "gate_up_proj") and hasattr(ex, "down_proj"):
            saved_w[f"L{li}.gu"] = ex.gate_up_proj.data.cpu().clone()
            saved_w[f"L{li}.d"] = ex.down_proj.data.cpu().clone()
            for e in range(ex.down_proj.shape[0]):
                ex.gate_up_proj.data[e].copy_(rht_quant_2bit(ex.gate_up_proj.data[e], H128, seed=li * 10000 + e * 2))
                ex.down_proj.data[e].copy_(rht_quant_2bit(ex.down_proj.data[e], H128, seed=li * 10000 + e * 2 + 1))
        else:
            for e, em in enumerate(ex):
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    w = getattr(em, attr).weight
                    saved_w[f"L{li}.e{e}.{attr}"] = w.data.cpu().clone()
                    w.data.copy_(rht_quant_2bit(w.data, H128, seed=li * 10000 + e * 3 + hash(attr) % 97))

    print(f"[2b Base] Quantized L16..L23 (experts + o_proj) to 2b WHT128 in {time.perf_counter()-t0:.1f}s", flush=True)
    m_base, base_logits = eval_model(model, tok, ora_logits)
    print(f"  [2b Base] PPL={m_base['ppl']:.5f} | KL={m_base['kl']:.6f} | Top1={m_base['top1_pct']:.2f}% | NeedleKL={m_base['needle_kl']:.6f}", flush=True)
    suite_out: dict[str, Any] = {"base_2b": m_base}

    try:
        # ------------------------------------------------------------------
        # EXP-073: WHT-Suture (Closed-Form svh Wiener scale + Router b_l/tau_l)
        # ------------------------------------------------------------------
        print("\n--- EXP-073: WHT-Suture (Zero-Retrellis svh Scale + Router Drift Surgery) ---", flush=True)
        q_mlp_out: dict[int, list[torch.Tensor]] = defaultdict(list)
        q_router_logits: dict[int, list[torch.Tensor]] = defaultdict(list)
        q_oproj_in: dict[int, list[torch.Tensor]] = defaultdict(list)
        q_oproj_out: dict[int, list[torch.Tensor]] = defaultdict(list)
        hooks = []
        for li in q_layers:
            ly = llm.layers[li]
            def _mk_m(l_i: int):
                def _h(_m, inp, out):
                    y = out[0] if isinstance(out, tuple) else out
                    q_mlp_out[l_i].append(y.detach().float().reshape(-1, y.shape[-1]).cpu())
                    r_mod, _ = get_router_and_topk(_m)
                    if r_mod is not None and hasattr(r_mod, "weight"):
                        x = inp[0].detach()
                        q_router_logits[l_i].append(F.linear(x.to(r_mod.weight.dtype), r_mod.weight).float().reshape(-1, r_mod.weight.shape[0]).cpu())
                return _h
            hooks.append(ly.mlp.register_forward_hook(_mk_m(li)))

            def _mk_o(l_i: int):
                def _h(_m, inp, out):
                    q_oproj_in[l_i].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
                    q_oproj_out[l_i].append(out.detach().float().reshape(-1, out.shape[-1]).cpu())
                return _h
            hooks.append(ly.self_attn.o_proj.linear.register_forward_hook(_mk_o(li)))

        with torch.no_grad():
            for txt in CALIB_TEXTS:
                ids = torch.tensor([tok.encode(txt, add_special_tokens=True)], dtype=torch.long, device=dev)
                model(input_ids=ids, use_cache=False)
        for h in hooks:
            h.remove()

        # Fit closed-form Empirical-Bayes per-channel svh Wiener scale on each layer's MoE output + router (b_l, tau_l)
        svh_scales: dict[int, torch.Tensor] = {}
        router_params: dict[int, tuple[torch.Tensor, float]] = {}
        jacc_before, jacc_after = [], []
        for li in q_layers:
            Y_fp = torch.cat(bf16_mlp_out[li], dim=0).to(dev)
            Y_q = torch.cat(q_mlp_out[li], dim=0).to(dev)
            num = (Y_q * Y_fp).sum(dim=0)
            den = (Y_q * Y_q).sum(dim=0).clamp_min(1e-6)
            alpha_bar = float((num.sum() / den.sum()).clamp(0.85, 1.25).item())
            lam = float(den.mean().item()) * 0.25
            s_vec = ((num + lam * alpha_bar) / (den + lam)).clamp(0.85, 1.25)
            svh_scales[li] = s_vec.to(torch.bfloat16)

            # Router covariate-shift suture: fit (b_l, tau_l)
            Z_fp = torch.cat(bf16_router_logits[li], dim=0).to(dev)
            Z_q = torch.cat(q_router_logits[li], dim=0).to(dev)
            k_val = get_router_and_topk(llm.layers[li].mlp)[1]
            t_fp = torch.topk(Z_fp, k=k_val, dim=-1).indices
            t_q0 = torch.topk(Z_q, k=k_val, dim=-1).indices
            # Jaccard before
            for r_i in range(min(200, t_fp.shape[0])):
                a_s, b_s = set(t_fp[r_i].tolist()), set(t_q0[r_i].tolist())
                jacc_before.append(len(a_s & b_s) / len(a_s | b_s))

            b_p = nn.Parameter(torch.zeros(Z_q.shape[-1], device=dev))
            log_t = nn.Parameter(torch.zeros(1, device=dev))
            opt = torch.optim.Adam([b_p, log_t], lr=0.05)
            p_fp = F.softmax(Z_fp, dim=-1)
            for _ in range(100):
                opt.zero_grad()
                tau = log_t.exp().clamp(0.5, 2.0)
                loss = F.kl_div(F.log_softmax((Z_q + b_p) / tau, dim=-1), p_fp, reduction="batchmean")
                loss.backward()
                opt.step()
            with torch.no_grad():
                tau_f = float(log_t.exp().clamp(0.5, 2.0).item())
                t_q1 = torch.topk((Z_q + b_p) / tau_f, k=k_val, dim=-1).indices
                for r_i in range(min(200, t_fp.shape[0])):
                    a_s, b_s = set(t_fp[r_i].tolist()), set(t_q1[r_i].tolist())
                    jacc_after.append(len(a_s & b_s) / len(a_s | b_s))
                router_params[li] = (b_p.detach().clone(), tau_f)

        # Eval Arm 1: svh Wiener suture only
        hooks = []
        for li in q_layers:
            def _mk_s(sv: torch.Tensor):
                def _h(_m, _inp, out):
                    if isinstance(out, tuple):
                        return (out[0] * sv,) + out[1:]
                    return out * sv
                return _h
            hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_s(svh_scales[li])))
        m_73a, _ = eval_model(model, tok, ora_logits)
        for h in hooks:
            h.remove()

        # Eval Arm 2: svh Wiener suture + Router (b_l, tau_l)
        hooks = []
        for li in q_layers:
            def _mk_s(sv: torch.Tensor):
                def _h(_m, _inp, out):
                    return (out[0] * sv,) + out[1:] if isinstance(out, tuple) else out * sv
                return _h
            hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_s(svh_scales[li])))
            r_mod, _ = get_router_and_topk(llm.layers[li].mlp)
            if r_mod is not None:
                bp, tf = router_params[li]
                def _mk_r(rm_obj, b_v: torch.Tensor, t_v: float):
                    def _h(_m, inp, _out):
                        flat = inp[0].float().reshape(-1, inp[0].shape[-1])
                        z_new = (F.linear(flat, rm_obj.weight.float()) + b_v) / t_v
                        sc = rm_obj.score_fn(z_new) if hasattr(rm_obj, "score_fn") else torch.sigmoid(z_new)
                        eb = getattr(rm_obj, "e_score_correction_bias", None)
                        idx = torch.topk(sc + eb.float() if eb is not None else sc, rm_obj.top_k, dim=-1, sorted=False).indices
                        w = sc.gather(1, idx)
                        w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * float(getattr(rm_obj, "routed_scaling_factor", 1.0))
                        return (z_new, w, idx)
                    return _h
                hooks.append(r_mod.register_forward_hook(_mk_r(r_mod, bp, tf)))
        m_73b, _ = eval_model(model, tok, ora_logits)
        for h in hooks:
            h.remove()

        kl_cut_a = (1.0 - m_73a["kl"] / max(1e-9, m_base["kl"])) * 100.0
        kl_cut_b = (1.0 - m_73b["kl"] / max(1e-9, m_base["kl"])) * 100.0
        jb = sum(jacc_before) / max(1, len(jacc_before)) * 100.0
        ja = sum(jacc_after) / max(1, len(jacc_after)) * 100.0
        suite_out["exp073_wht_suture"] = {
            "svh_only": {**m_73a, "kl_recovery_pct": round(kl_cut_a, 1)},
            "svh_plus_router": {**m_73b, "kl_recovery_pct": round(kl_cut_b, 1)},
            "router_jaccard_before_pct": round(jb, 2),
            "router_jaccard_after_pct": round(ja, 2),
        }
        print(
            f"  svh-only      : KL={m_73a['kl']:.6f} ({kl_cut_a:+5.1f}% KL recovery) | PPL={m_73a['ppl']:.5f} | Top1={m_73a['top1_pct']:.2f}%",
            flush=True,
        )
        print(
            f"  svh+router    : KL={m_73b['kl']:.6f} ({kl_cut_b:+5.1f}% KL recovery) | PPL={m_73b['ppl']:.5f} | Top1={m_73b['top1_pct']:.2f}% | RouterJaccard {jb:.1f}%->{ja:.1f}%",
            flush=True,
        )

        # ------------------------------------------------------------------
        # EXP-076: SwiGLU-SURE Rational Wiener Noise-Floor Gate on 2b
        # ------------------------------------------------------------------
        print("\n--- EXP-076: SwiGLU-SURE Rational Wiener Shrinkage on 2b ---", flush=True)
        res76 = {}
        for c_sure in (0.05, 0.10, 0.15, 0.25, 0.40):
            orig_fwds = {}
            for li in q_layers:
                ex = llm.layers[li].mlp.experts
                orig_fwds[li] = ex.forward
                _, _, re_fn = get_expert_linear_fn(ex)

                def _mk_sure(fn, cs: float):
                    def _fwd(hidden_states, top_k_index, top_k_weights):
                        orig_shape = hidden_states.shape
                        hs = hidden_states.reshape(-1, orig_shape[-1])
                        idx = top_k_index.reshape(-1, top_k_index.shape[-1])
                        wts = top_k_weights.reshape(-1, top_k_weights.shape[-1])
                        out = torch.zeros_like(hs, dtype=torch.float32)
                        for e in torch.unique(idx).tolist():
                            mask = (idx == e)
                            t_pos, slot_pos = torch.where(mask)
                            if t_pos.numel() == 0:
                                continue
                            ye = fn(int(e), hs[t_pos], cs).float()
                            out.index_add_(0, t_pos, ye * wts[t_pos, slot_pos].float().unsqueeze(-1))
                        return out.to(hs.dtype).view(orig_shape)
                    return _fwd
                ex.forward = _mk_sure(re_fn, c_sure)

            try:
                m76, _ = eval_model(model, tok, ora_logits)
            finally:
                for li, orig_f in orig_fwds.items():
                    llm.layers[li].mlp.experts.forward = orig_f
            rec = (1.0 - m76["kl"] / max(1e-9, m_base["kl"])) * 100.0
            res76[str(c_sure)] = {**m76, "kl_recovery_pct": round(rec, 1)}
            print(f"  c={c_sure:4.2f} | KL={m76['kl']:.6f} ({rec:+5.1f}%) | PPL={m76['ppl']:.5f} | Top1={m76['top1_pct']:.2f}%", flush=True)
        suite_out["exp076_swiglu_sure"] = res76

        # ------------------------------------------------------------------
        # EXP-074: Spill-Budgeted Super-K (Elastic k in {4, 8, 12} with Norm-Preserving Tail Taper)
        # ------------------------------------------------------------------
        print("\n--- EXP-074: Spill-Budgeted Super-K (k in {4, 8, 12}, Norm-Preserving Taper) ---", flush=True)
        res74 = {}
        for mode_name, alpha, p_k12, p_k4 in (
            ("superK12_a0.25", 0.25, 0.20, 0.00),
            ("superK12_a0.50", 0.50, 0.20, 0.00),
            ("modeA_iso8_a0.50", 0.50, 0.20, 0.20),
            ("modeB_k6.8_a0.50", 0.50, 0.15, 0.45),
        ):
            orig_fwds = {}
            k_eff_sum, k_eff_cnt = 0.0, 0
            for li in q_layers:
                mlp = llm.layers[li].mlp
                r_mod, k_base = get_router_and_topk(mlp)
                if r_mod is None or not hasattr(r_mod, "weight"):
                    continue
                ex = mlp.experts
                orig_fwds[li] = ex.forward
                _, _, re_fn = get_expert_linear_fn(ex)
                is_global = li in (5, 11, 17, 23)

                def _mk_sk(rm, fn, kb: int, al: float, f12: float, f4: float, is_g: bool):
                    def _fwd(hidden_states, top_k_index, top_k_weights):
                        nonlocal k_eff_sum, k_eff_cnt
                        orig_shape = hidden_states.shape
                        hs = hidden_states.reshape(-1, orig_shape[-1])
                        T = hs.shape[0]
                        z = F.linear(hs.float(), rm.weight.float())
                        probs = rm.score_fn(z) if hasattr(rm, "score_fn") else torch.sigmoid(z)
                        eb = getattr(rm, "e_score_correction_bias", None)
                        sel_scores = probs + eb.float() if eb is not None else probs
                        r_scale = float(getattr(rm, "routed_scaling_factor", 1.0))
                        top12_i = torch.topk(sel_scores, k=min(12, probs.shape[-1]), dim=-1).indices
                        top12_p = probs.gather(1, top12_i)
                        s8 = top12_p[:, :kb].sum(dim=-1).clamp_min(1e-8)
                        s_spill = top12_p[:, kb:12].sum(dim=-1) / s8
                        s_head = top12_p[:, :4].sum(dim=-1) / s8

                        # Choose per-token k via quantile thresholds on this sequence
                        k12_mask = s_spill >= torch.quantile(s_spill, max(0.0, 1.0 - f12)) if f12 > 0 else torch.zeros(T, dtype=torch.bool, device=hs.device)
                        k4_mask = (~k12_mask) & (not is_g) & (s_head >= torch.quantile(s_head, max(0.0, 1.0 - f4))) if (f4 > 0 and not is_g) else torch.zeros(T, dtype=torch.bool, device=hs.device)

                        # Build active weight matrix (T, 12) with exact routed_scaling_factor & norm-preserving tail taper!
                        w12 = torch.zeros((T, 12), device=hs.device, dtype=torch.float32)
                        w8_orig = (top12_p[:, :kb] / s8.unsqueeze(-1)) * r_scale
                        w12[:, :kb] = w8_orig

                        # Apply k=12 norm-preserving taper on hard tokens
                        if k12_mask.any():
                            s912 = top12_p[k12_mask, kb:12].sum(dim=-1, keepdim=True)
                            s8m = s8[k12_mask].unsqueeze(-1)
                            denom = (s8m + al * s912).clamp_min(1e-8)
                            w12[k12_mask, :kb] = (top12_p[k12_mask, :kb] / denom) * r_scale
                            w12[k12_mask, kb:12] = (al * top12_p[k12_mask, kb:12] / denom) * r_scale

                        # Apply k=4 unrescaled (RENORM=0) on easy SWA tokens
                        if k4_mask.any():
                            w12[k4_mask, 4:] = 0.0

                        k_eff_sum += float((w12 > 0).float().sum().item())
                        k_eff_cnt += T

                        out = torch.zeros_like(hs, dtype=torch.float32)
                        for e in torch.unique(top12_i[w12 > 0]).tolist():
                            mask = (top12_i == e) & (w12 > 0)
                            t_pos, slot_pos = torch.where(mask)
                            if t_pos.numel() == 0:
                                continue
                            ye = fn(int(e), hs[t_pos], 0.0).float()
                            out.index_add_(0, t_pos, ye * w12[t_pos, slot_pos].unsqueeze(-1))
                        return out.to(hs.dtype).view(orig_shape)
                    return _fwd
                ex.forward = _mk_sk(r_mod, re_fn, k_base, alpha, p_k12, p_k4, is_global)

            try:
                m74, _ = eval_model(model, tok, ora_logits)
            finally:
                for li, orig_f in orig_fwds.items():
                    llm.layers[li].mlp.experts.forward = orig_f
            k_avg = k_eff_sum / max(1, k_eff_cnt)
            rec = (1.0 - m74["kl"] / max(1e-9, m_base["kl"])) * 100.0
            res74[mode_name] = {"k_avg": round(k_avg, 2), **m74, "kl_recovery_pct": round(rec, 1)}
            print(f"  {mode_name:18s} (k_avg={k_avg:4.2f}) | KL={m74['kl']:.6f} ({rec:+5.1f}%) | PPL={m74['ppl']:.5f} | Top1={m74['top1_pct']:.2f}%", flush=True)
        suite_out["exp074_super_k"] = res74

        # ------------------------------------------------------------------
        # EXP-075: AttnRes Depth-Wiener (Scalar Residual-Gain Denoising)
        # ------------------------------------------------------------------
        print("\n--- EXP-075: AttnRes Depth-Wiener (Tiny Per-Layer Residual Gain Calibration) ---", flush=True)
        # Fit 16 scalars (8 attn_gain + 8 mlp_gain) on L16..L23 minimizing KL vs BF16 on CALIB_TEXTS
        gains = nn.Parameter(torch.ones((len(q_layers), 2), device=dev, dtype=torch.float32))
        opt = torch.optim.Adam([gains], lr=0.02)
        calib_ids = [torch.tensor([tok.encode(t, add_special_tokens=True)], dtype=torch.long, device=dev) for t in CALIB_TEXTS[:4]]
        # Capture BF16 calib logits using saved_w? Even faster: match final layer_out[23] directly!
        bf16_final_cal = [x.to(dev) for x in bf16_layer_out[n_L - 1][:4]]

        hooks = []
        for idx_l, li in enumerate(q_layers):
            def _mk_g(ii: int, slot: int):
                def _h(_m, _inp, out):
                    g = gains[ii, slot]
                    if isinstance(out, tuple):
                        return (out[0] * g.to(out[0].dtype),) + out[1:]
                    return out * g.to(out.dtype)
                return _h
            hooks.append(llm.layers[li].self_attn.register_forward_hook(_mk_g(idx_l, 0)))
            hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_g(idx_l, 1)))

        last_h_cap = [None]
        def _cap_last(_m, _inp, out):
            last_h_cap[0] = (out[0] if isinstance(out, tuple) else out).float().reshape(-1, llm.config.hidden_size)
        h_last = llm.layers[n_L - 1].register_forward_hook(_cap_last)

        for step in range(35):
            opt.zero_grad()
            loss = torch.tensor(0.0, device=dev)
            for ci, ids in enumerate(calib_ids):
                _ = model(input_ids=ids, use_cache=False)
                loss = loss + F.mse_loss(last_h_cap[0], bf16_final_cal[ci])
            loss.backward()
            opt.step()
            with torch.no_grad():
                gains.clamp_(0.80, 1.25)
        h_last.remove()

        m75, _ = eval_model(model, tok, ora_logits)
        for h in hooks:
            h.remove()
        rec75 = (1.0 - m75["kl"] / max(1e-9, m_base["kl"])) * 100.0
        suite_out["exp075_depth_wiener"] = {
            **m75,
            "kl_recovery_pct": round(rec75, 1),
            "n_scalars": int(gains.numel()),
            "learned_mlp_gains": [round(float(x), 3) for x in gains[:, 1].detach().cpu().tolist()],
        }
        print(
            f"  16-scalar Depth-Wiener | KL={m75['kl']:.6f} ({rec75:+5.1f}%) | PPL={m75['ppl']:.5f} | Top1={m75['top1_pct']:.2f}% | mlp_gains={suite_out['exp075_depth_wiener']['learned_mlp_gains']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # EXP-093: Align-Then-Correct EXL3 Sidecar (Asymmetric o_proj r=32 vs Sym SVD)
        # ------------------------------------------------------------------
        print("\n--- EXP-093: Align-Then-Correct Asymmetric o_proj Sidecar (r=32) vs Sym SVD ---", flush=True)
        rank = 32
        sym_deltas: dict[int, torch.Tensor] = {}
        asym_deltas: dict[int, torch.Tensor] = {}
        for li in q_layers:
            W_fp = saved_w[f"L{li}.o"].float().to(dev)
            W_q = llm.layers[li].self_attn.o_proj.linear.weight.data.float()
            # Symmetric SVD of (W_fp - W_q)
            U, S, Vh = torch.linalg.svd(W_fp - W_q, full_matrices=False)
            sym_deltas[li] = (U[:, :rank] * S[:rank]) @ Vh[:rank, :]

            # Asymmetric Align-Then-Correct: solve min_dW ||X_tilde @ dW^T - (Y_fp - Y_q)||_F with rank <= 32!
            X_t = torch.cat(q_oproj_in[li], dim=0).to(dev)  # (N, D)
            R_t = torch.cat(bf16_oproj_out[li], dim=0).to(dev) - torch.cat(q_oproj_out[li], dim=0).to(dev)  # (N, D)
            # Ridge normal equations: G = X_t^T X_t + lam I, C = R_t^T X_t -> dW_ls = C G^{-1}
            G = X_t.T @ X_t
            lam = float(torch.diag(G).mean().item()) * 0.05 + 1e-4
            G.diagonal().add_(lam)
            L = torch.linalg.cholesky(G)
            # Predict optimal low-rank in whitened space: R_t_hat = (R_t^T X_t L^{-T}) -> SVD -> back-project L^{-1}!
            M = torch.linalg.solve_triangular(L, (R_t.T @ X_t).T, upper=False).T  # R_t^T X_t L^{-T}
            Ua, Sa, Vha = torch.linalg.svd(M, full_matrices=False)
            # Back-project Vha[:rank] @ L^{-1} = solve_triangular(L.T, Vha[:rank].T, upper=True).T
            V_back = torch.linalg.solve_triangular(L.T, Vha[:rank, :].T, upper=True).T
            asym_deltas[li] = (Ua[:, :rank] * Sa[:rank]) @ V_back

        # Eval Symmetric SVD sidecar
        orig_o = {li: llm.layers[li].self_attn.o_proj.linear.weight.data.clone() for li in q_layers}
        for li in q_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.data.copy_((orig_o[li].float() + sym_deltas[li]).to(torch.bfloat16))
        m93_sym, _ = eval_model(model, tok, ora_logits)

        # Eval Asymmetric Align-Then-Correct sidecar
        for li in q_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.data.copy_((orig_o[li].float() + asym_deltas[li]).to(torch.bfloat16))
        m93_asym, _ = eval_model(model, tok, ora_logits)

        for li in q_layers:
            llm.layers[li].self_attn.o_proj.linear.weight.data.copy_(orig_o[li])

        rec_sym = (1.0 - m93_sym["kl"] / max(1e-9, m_base["kl"])) * 100.0
        rec_asym = (1.0 - m93_asym["kl"] / max(1e-9, m_base["kl"])) * 100.0
        suite_out["exp093_align_then_correct"] = {
            "sym_svd_r32": {**m93_sym, "kl_recovery_pct": round(rec_sym, 1)},
            "asym_atc_r32": {**m93_asym, "kl_recovery_pct": round(rec_asym, 1)},
        }
        print(f"  Sym SVD o_proj r=32  : KL={m93_sym['kl']:.6f} ({rec_sym:+5.1f}%) | PPL={m93_sym['ppl']:.5f} | Top1={m93_sym['top1_pct']:.2f}%", flush=True)
        print(f"  Asym ATC o_proj r=32 : KL={m93_asym['kl']:.6f} ({rec_asym:+5.1f}%) | PPL={m93_asym['ppl']:.5f} | Top1={m93_asym['top1_pct']:.2f}%", flush=True)

        # ------------------------------------------------------------------
        # EXP-094: TriLens Global-vs-SWA Surgical Logit Contrast on 2b
        # ------------------------------------------------------------------
        print("\n--- EXP-094: TriLens Global-vs-SWA Surgical Contrast (Top-32 Vocab Rows) ---", flush=True)
        # Capture pre-Global SWA state h_{L22} and h_{L16} alongside final logits on EVAL_ITEMS
        pre_g_states: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)
        cap_tmp: dict[int, torch.Tensor] = {}
        h94 = []
        for gl in (16, 22):
            def _mk_cap(l_i: int):
                def _h(_m, _inp, out):
                    cap_tmp[l_i] = (out[0] if isinstance(out, tuple) else out).detach()
                return _h
            h94.append(llm.layers[gl].register_forward_hook(_mk_cap(gl)))

        final_norm = getattr(llm, "norm", None)
        lm_head = getattr(model, "lm_head", None)
        res94 = {}
        with torch.no_grad():
            for name, prompt, cont in EVAL_ITEMS:
                p_ids = tok.encode(prompt, add_special_tokens=True)
                full_ids = tok.encode(prompt + cont, add_special_tokens=True)
                inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
                _ = model(input_ids=inp, use_cache=False)
                start = max(1, len(p_ids))
                for gl in (16, 22):
                    pre_g_states[name][gl] = cap_tmp[gl][0, start - 1 : -1].cpu()
        for h in h94:
            h.remove()

        if final_norm is not None and lm_head is not None:
            for pre_l in (16, 22):
                for beta in (0.15, 0.30, 0.50):
                    kl_s, t1_ok, cnt, n_kl, n_t1 = 0.0, 0, 0, 0.0, 0.0
                    with torch.no_grad():
                        for name, _, _ in EVAL_ITEMS:
                            l_fin = base_logits[name].to(dev)  # (T, V)
                            ref = ora_logits[name].to(dev)
                            # Compute entropy of final 2b logits; trigger ONLY when H > 0.40
                            p_f = F.softmax(l_fin, dim=-1)
                            ent = -(p_f * F.log_softmax(l_fin, dim=-1)).sum(dim=-1)
                            # Top-32 vocab rows ONLY (plausibility-masked!)
                            top32_v, top32_i = torch.topk(l_fin, k=32, dim=-1)
                            h_pre = final_norm(pre_g_states[name][pre_l].to(dev))
                            # Dot h_pre only against top-32 rows of lm_head!
                            w_sub = lm_head.weight[top32_i]  # (T, 32, D)
                            l_pre32 = torch.einsum("td,tvd->tv", h_pre.float(), w_sub.float())
                            # Center within top-32 to prevent scale shift
                            delta32 = (top32_v - top32_v.mean(dim=-1, keepdim=True)) - (l_pre32 - l_pre32.mean(dim=-1, keepdim=True))
                            gate = (ent > 0.40).float().unsqueeze(-1)
                            l_new = l_fin.clone()
                            l_new.scatter_add_(1, top32_i, gate * beta * delta32)

                            p_ref = F.softmax(ref, dim=-1)
                            kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(l_new, dim=-1))).sum(dim=-1)
                            kl_s += float(kl.sum().item())
                            t1 = int((l_new.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                            t1_ok += t1
                            cnt += int(kl.numel())
                            if name == "needle_2k":
                                n_kl = float(kl.mean().item())
                                n_t1 = t1 / max(1, int(kl.numel())) * 100.0
                    k_tag = f"preL{pre_l}_b{beta}"
                    res94[k_tag] = {
                        "kl": round(kl_s / max(1, cnt), 6),
                        "top1_pct": round(t1_ok / max(1, cnt) * 100.0, 2),
                        "needle_kl": round(n_kl, 6),
                        "needle_top1_pct": round(n_t1, 2),
                    }
                    print(
                        f"  {k_tag:14s} | KL={res94[k_tag]['kl']:.6f} (base {m_base['kl']:.6f}) | Top1={res94[k_tag]['top1_pct']:6.2f}% "
                        f"| NeedleKL={n_kl:.6f} ({n_t1:5.1f}%)",
                        flush=True,
                    )
        suite_out["exp094_trilens"] = res94

    finally:
        # Restore ALL original BF16 weights cleanly!
        for li in q_layers:
            ly = llm.layers[li]
            ly.self_attn.o_proj.linear.weight.data.copy_(saved_w[f"L{li}.o"].to(dev))
            ex = ly.mlp.experts
            if hasattr(ex, "gate_up_proj") and hasattr(ex, "down_proj"):
                ex.gate_up_proj.data.copy_(saved_w[f"L{li}.gu"].to(dev))
                ex.down_proj.data.copy_(saved_w[f"L{li}.d"].to(dev))
            else:
                for e, em in enumerate(ex):
                    for attr in ("gate_proj", "up_proj", "down_proj"):
                        getattr(em, attr).weight.data.copy_(saved_w[f"L{li}.e{e}.{attr}"].to(dev))
        del saved_w
        gc.collect()
        torch.cuda.empty_cache()

    return suite_out


def main() -> int:
    tok, model, llm = load_mini("thinkingmachines/Inkling-2-Mini")
    m_ora, ora_logits = eval_model(model, tok, None)
    print(f"[Suite 1 Oracle BF16] PPL={m_ora['ppl']:.5f}", flush=True)

    r77 = run_exp077_gravity(model, llm, tok, ora_logits)
    r78 = run_exp078_wht_simhash(model, llm, tok, ora_logits)
    r95 = run_exp095_curvetq_butterfly(model, llm, tok)
    r2b = run_2b_repair_suite(model, llm, tok, ora_logits)

    out = {
        "oracle_bf16": m_ora,
        "exp077_gravity": r77,
        "exp078_wht_simhash": r78,
        "exp095_curvetq_butterfly": r95,
        "suite_2b_repair": r2b,
    }
    with open("/tmp/suite1_wild_moe_quant.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n[SUITE 1 DONE] Saved /tmp/suite1_wild_moe_quant.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
