#!/usr/bin/env python3
"""EXP-226..231: Zero-Training Interior MoE Intelligence + Speed Suite on Real 2b WHT128 & BF16.

Tests 6 concrete zero-training inference-time interventions on real Inkling-2-Mini weights:
  EXP-226: DSpark-Fork-WideK (adaptive top_k widening on hard tokens + pruning on easy tokens)
  EXP-227: SCMoE / MoE-CD (self-contrastive k=8 vs k=2/k=4 expert decoding on low-margin forks)
  EXP-228: DoLa-Lite (early-layer L17/L11 self-contrastive decoding at zero extra MoE cost)
  EXP-229: Disjoint-Layer 2b Repair (SURE on SWA + w^1.3 on Global Anchors; resolving EXP-163)
  EXP-230: Global-Attn-Temp (zero-BW Q-logit sharpening on 2b Global Attention layers)
  EXP-231: Fork-Lookahead-2x (1-step B=2 coherence lookahead on narrow-margin 2b forks)
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import exp162_176_zombie_synergy_15_gpu as base


def quantize_layers_2b(llm: nn.Module, q_layers: list[int], H128: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    backups: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for li in q_layers:
        ex = llm.layers[li].mlp.experts
        gu_fp = ex.gate_up_proj.data.clone()
        d_fp = ex.down_proj.data.clone()
        backups[li] = (gu_fp.cpu(), d_fp.cpu())
        E = d_fp.shape[0]
        split_dim = 0 if gu_fp.shape[1] == 2 * d_fp.shape[2] else 1
        for e in range(E):
            wg, wu = gu_fp[e].chunk(2, dim=split_dim)
            qg = base.quant_ortho(wg, H128, 2.0, li * 10000 + e * 3, bussgang=True)
            qu = base.quant_ortho(wu, H128, 2.0, li * 10000 + e * 3 + 1, bussgang=True)
            ex.gate_up_proj.data[e].copy_(torch.cat([qg, qu], dim=split_dim))
            ex.down_proj.data[e].copy_(base.quant_ortho(d_fp[e], H128, 2.0, li * 10000 + e * 3 + 2, bussgang=True))
    return backups


def run_mlp_custom_k(
    mlp: nn.Module,
    hs: torch.Tensor,
    k_easy: int,
    k_hard: int,
    hard_frac: float = 0.0,
    renorm: bool = False,
    sure_c: float = 0.0,
    r_pow: float = 1.0,
    entropy_pow_only: bool = False,
    stats: list[float] | None = None,
) -> torch.Tensor:
    """Zero-training custom MoE router/expert pass supporting widened k > 8 and adaptive k."""
    orig_shape = hs.shape
    h2 = hs.reshape(-1, orig_shape[-1])
    T, D = h2.shape
    gate = mlp.gate
    ex = mlp.experts

    # Compute raw router logits directly from gate.weight
    router_logits = F.linear(h2.float(), gate.weight.float(), gate.bias.float() if getattr(gate, "bias", None) is not None else None)
    # Inkling-2 uses sigmoid routing with e_score_correction_bias if present
    scores = torch.sigmoid(router_logits)
    bias = getattr(gate, "e_score_correction_bias", None)
    sel_scores = scores + bias.float() if bias is not None else scores
    r_scale = float(getattr(gate, "routed_scaling_factor", 1.0))

    # Router entropy proxy (over top-16 normalized scores) to identify hard fork tokens
    top16_s = sel_scores.topk(min(16, sel_scores.shape[-1]), dim=-1).values
    p16 = F.softmax(top16_s * 4.0, dim=-1)
    ent = -(p16 * (p16.clamp_min(1e-12)).log()).sum(dim=-1)  # [T]

    k_max = max(k_easy, k_hard)
    _, top_idx = sel_scores.topk(k_max, dim=-1)  # [T, k_max]
    top_w = scores.gather(1, top_idx)  # [T, k_max]

    # Reference top-8 sum (for standard scaling consistency)
    base_k = min(8, k_max)
    base_sum = top_w[:, :base_k].sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Decide per-token active k mask
    if hard_frac <= 0.0 or k_easy == k_hard:
        k_tok = torch.full((T,), k_hard, device=h2.device, dtype=torch.long)
        is_hard = torch.ones(T, device=h2.device, dtype=torch.bool)
    else:
        thr = torch.quantile(ent, 1.0 - hard_frac)
        is_hard = ent >= thr
        k_tok = torch.where(is_hard, torch.full_like(ent, k_hard, dtype=torch.long), torch.full_like(ent, k_easy, dtype=torch.long))

    if stats is not None:
        stats.append(float(k_tok.float().mean().item()))

    pos = torch.arange(k_max, device=h2.device).unsqueeze(0)  # [1, k_max]
    active_mask = pos < k_tok.unsqueeze(1)  # [T, k_max]

    w_eff = top_w * active_mask.float()
    if r_pow != 1.0:
        if entropy_pow_only:
            wp = w_eff.clamp_min(1e-12).pow(r_pow) * active_mask.float()
            wp = wp / wp.sum(dim=-1, keepdim=True).clamp_min(1e-12) * base_sum
            w_eff = torch.where(is_hard.unsqueeze(1), wp, w_eff)
        else:
            wp = w_eff.clamp_min(1e-12).pow(r_pow) * active_mask.float()
            w_eff = wp / wp.sum(dim=-1, keepdim=True).clamp_min(1e-12) * base_sum

    if renorm:
        w_eff = (w_eff / w_eff.sum(dim=-1, keepdim=True).clamp_min(1e-12)) * r_scale
    else:
        # Preserve original top-8 normalization scale so unpruned k=8 matches model exactly,
        # and extra k=9..16 or pruned k<8 don't distort residual magnitude!
        w_eff = (w_eff / base_sum) * r_scale

    pa = None
    if sure_c > 0.0:
        def pa(a):
            af = a.float()
            tau2 = (sure_c * af.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)) ** 2
            a2 = af * af
            return (af * (a2 / (a2 + tau2))).to(a.dtype)

    acc = torch.zeros((T, D), device=h2.device, dtype=torch.float32)
    flat_idx = top_idx[active_mask]
    uniq_e = torch.unique(flat_idx).tolist()
    for e in uniq_e:
        tp, sp = torch.where((top_idx == e) & active_mask)
        if tp.numel() == 0:
            continue
        ye = base.run_single_expert_custom(ex, int(e), h2[tp], pa).float()
        acc.index_add_(0, tp, ye * w_eff[tp, sp].unsqueeze(-1))

    return acc.to(h2.dtype).view(orig_shape)


def eval_with_mlp_override(model, llm, tok, ora_logits, layers, make_cfg, items=base.EVAL_ITEMS, return_logits=False):
    orig = {}
    stats: list[float] = []
    for li in layers:
        mlp = llm.layers[li].mlp
        orig[li] = mlp.forward
        cfg = make_cfg(li)
        if cfg is None:
            continue
        def _mk(m_obj, c):
            def _fwd(hs):
                return run_mlp_custom_k(m_obj, hs, stats=stats, **c)
            return _fwd
        mlp.forward = _mk(mlp, cfg)
    try:
        m, lg = base.eval_suite(model, tok, ora_logits, items=items, return_logits=return_logits)
    finally:
        for li, of in orig.items():
            llm.layers[li].mlp.forward = of
    m["e_avg"] = round(sum(stats) / max(1, len(stats)), 2) if stats else 8.0
    return m, lg


def eval_contrastive_logits(
    full_logits: dict[str, torch.Tensor],
    weak_logits: dict[str, torch.Tensor],
    ora_logits: dict[str, torch.Tensor],
    tok,
    items,
    alpha: float,
    margin_thr: float = 1.0,
    apc_beta: float = 0.1,
) -> dict[str, float]:
    dev = torch.device("cuda:0")
    kl_sum, top1_ok, tok_cnt = 0.0, 0, 0
    ndl_kl_sum, ndl_ok, ndl_cnt = 0.0, 0, 0
    nll_sum = 0.0
    fork_pct_sum = 0.0
    for name, prompt, cont in items:
        p_ids = tok.encode(prompt, add_special_tokens=True)
        full_ids = tok.encode(prompt + cont, add_special_tokens=True)
        start = max(1, len(p_ids))
        tgt = torch.tensor(full_ids[start:], dtype=torch.long, device=dev)

        lf = full_logits[name].to(dev).float()
        lw = weak_logits[name].to(dev).float()
        ref = ora_logits[name].to(dev).float()

        pf = F.softmax(lf, dim=-1)
        top2 = pf.topk(2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
        is_fork = margin < margin_thr
        fork_pct_sum += float(is_fork.float().mean().item())

        # APC plausibility mask on log-probs so tail noise isn't amplified
        lpf = F.log_softmax(lf, dim=-1)
        lpw = F.log_softmax(lw, dim=-1)
        cd = lpf + alpha * (lpf - lpw)
        plaus = lpf >= (lpf.max(dim=-1, keepdim=True).values + math.log(apc_beta))
        cd = torch.where(plaus, cd, torch.full_like(cd, -1e4))
        pred = torch.where(is_fork.unsqueeze(-1), cd, lf)

        nll_sum += float(F.cross_entropy(pred, tgt, reduction="sum").item())
        p_ref = F.softmax(ref, dim=-1)
        kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
        kl_sum += float(kl.sum().item())
        ok = int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
        top1_ok += ok
        tok_cnt += int(tgt.numel())
        if "needle" in name:
            ndl_kl_sum += float(kl.sum().item())
            ndl_ok += ok
            ndl_cnt += int(tgt.numel())
    return {
        "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
        "kl": round(kl_sum / max(1, tok_cnt), 6),
        "top1_pct": round(100.0 * top1_ok / max(1, tok_cnt), 2),
        "needle_kl": round(ndl_kl_sum / max(1, ndl_cnt), 6) if ndl_cnt else 0.0,
        "needle_top1_pct": round(100.0 * ndl_ok / max(1, ndl_cnt), 1) if ndl_cnt else 0.0,
        "fork_pct": round(100.0 * fork_pct_sum / len(items), 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    model_id = os.environ.get("INKLING2_MINI_PATH", "thinkingmachines/Inkling-2-Mini")
    # Try local HF cache path first if present
    for cand in [
        Path.home() / "models" / "Inkling-2-Mini",
        Path.home() / "models" / "hf" / "Inkling-2-Mini",
    ]:
        if cand.exists():
            model_id = str(cand)
            break
    print(f"Loading Inkling-2-Mini from {model_id} ...", flush=True)
    tok, model, llm = base.load_mini(model_id)
    dev = torch.device("cuda:0")
    H128 = base.get_hadamard(128, dev)
    n_L = len(llm.layers)
    all_layers = list(range(n_L))
    global_set = {5, 11, 17, 23}
    items = base.LONG_ESCALATE_ITEMS

    # 1) BF16 Oracle
    ora_m, ora_logits = base.eval_suite(model, tok, None, items=items, return_logits=True)
    print(f"\n[BF16 ORACLE] PPL={ora_m['ppl']:.5f}", flush=True)

    results: dict = {"bf16_oracle": ora_m}

    # Verify our custom k=8 matches native BF16 exactly!
    chk, _ = eval_with_mlp_override(model, llm, tok, ora_logits, all_layers, lambda li: dict(k_easy=8, k_hard=8, renorm=False), items=items)
    print(f"[SANITY custom k=8 BF16] KL={chk['kl']:.6f} Top1={chk['top1_pct']}% PPL={chk['ppl']}", flush=True)

    # EXP-226A: BF16 Wide-K & Adaptive Fork-WideK
    print("\n=== EXP-226A: BF16 Wide-K & Adaptive Fork-WideK ===", flush=True)
    res226_bf16 = {}
    for tag, cfg in [
        ("bf16_k10_noRenorm", dict(k_easy=10, k_hard=10, renorm=False)),
        ("bf16_k12_noRenorm", dict(k_easy=12, k_hard=12, renorm=False)),
        ("bf16_k10_Renorm", dict(k_easy=10, k_hard=10, renorm=True)),
        ("bf16_k12_Renorm", dict(k_easy=12, k_hard=12, renorm=True)),
        ("bf16_adapt_e6_h12_20pct", dict(k_easy=6, k_hard=12, hard_frac=0.20, renorm=False)),
        ("bf16_adapt_e4_h12_20pct", dict(k_easy=4, k_hard=12, hard_frac=0.20, renorm=False)),
    ]:
        m, _ = eval_with_mlp_override(model, llm, tok, ora_logits, all_layers, lambda li, c=cfg: c, items=items)
        res226_bf16[tag] = m
        print(f"  {tag:26s} | E={m['e_avg']:4.2f} | PPL={m['ppl']:.5f} | KL={m['kl']:.6f} | Top1={m['top1_pct']:6.2f}% | Ndl={m['needle_top1_pct']:5.1f}%", flush=True)
    results["exp226_bf16_widek"] = res226_bf16

    # 2) Quantize ALL 24 MoE layers to 2.00b WHT128!
    print("\nQuantizing all 24 MoE layers to 2.00b WHT128 ...", flush=True)
    quantize_layers_2b(llm, all_layers, H128)
    base2b_m, base2b_logits = base.eval_suite(model, tok, ora_logits, items=items, return_logits=True)
    print(f"[2b WHT128 BASE] PPL={base2b_m['ppl']:.5f} | KL={base2b_m['kl']:.6f} | Top1={base2b_m['top1_pct']:6.2f}% | NdlKL={base2b_m['needle_kl']:.5f} ({base2b_m['needle_top1_pct']:5.1f}%)", flush=True)
    results["base_2b"] = base2b_m

    # EXP-226B: 2b WHT128 Wide-K & DSpark-Fork Adaptive Wide-K
    print("\n=== EXP-226B: 2b WHT128 Wide-K & Adaptive Fork-WideK ===", flush=True)
    res226_2b = {}
    for tag, cfg in [
        ("2b_k10_noRenorm", dict(k_easy=10, k_hard=10, renorm=False)),
        ("2b_k12_noRenorm", dict(k_easy=12, k_hard=12, renorm=False)),
        ("2b_k16_noRenorm", dict(k_easy=16, k_hard=16, renorm=False)),
        ("2b_k10_Renorm", dict(k_easy=10, k_hard=10, renorm=True)),
        ("2b_k12_Renorm", dict(k_easy=12, k_hard=12, renorm=True)),
        ("2b_adapt_e6_h12_20pct", dict(k_easy=6, k_hard=12, hard_frac=0.20, renorm=False)),
        ("2b_adapt_e4_h12_20pct", dict(k_easy=4, k_hard=12, hard_frac=0.20, renorm=False)),
        ("2b_adapt_e6_h12_Renorm", dict(k_easy=6, k_hard=12, hard_frac=0.20, renorm=True)),
    ]:
        m, _ = eval_with_mlp_override(model, llm, tok, ora_logits, all_layers, lambda li, c=cfg: c, items=items)
        res226_2b[tag] = m
        dk = (base2b_m["kl"] - m["kl"]) / max(1e-9, base2b_m["kl"]) * 100.0
        print(f"  {tag:26s} | E={m['e_avg']:4.2f} | PPL={m['ppl']:.5f} | KL={m['kl']:.6f} ({dk:+5.1f}%) | Top1={m['top1_pct']:6.2f}% | Ndl={m['needle_top1_pct']:5.1f}%", flush=True)
    results["exp226_2b_widek"] = res226_2b

    # EXP-227: SCMoE / MoE-CD (Self-Contrastive k=8 vs k=2 & k=4 on 2b WHT128!)
    print("\n=== EXP-227: SCMoE / MoE-CD (k=8 vs k=2 / k=4 Self-Contrastive on 2b) ===", flush=True)
    _, weak_k2 = eval_with_mlp_override(model, llm, tok, ora_logits, all_layers, lambda li: dict(k_easy=2, k_hard=2, renorm=True), items=items, return_logits=True)
    _, weak_k4 = eval_with_mlp_override(model, llm, tok, ora_logits, all_layers, lambda li: dict(k_easy=4, k_hard=4, renorm=True), items=items, return_logits=True)
    res227 = {}
    for wname, wlg in [("k2", weak_k2), ("k4", weak_k4)]:
        for alpha in (0.10, 0.20, 0.35, 0.50):
            for mthr in (0.25, 1.0):
                tag = f"scmoe_{wname}_a{alpha:.2f}_m{mthr:.2f}"
                m = eval_contrastive_logits(base2b_logits, wlg, ora_logits, tok, items, alpha=alpha, margin_thr=mthr)
                res227[tag] = m
                dk = (base2b_m["kl"] - m["kl"]) / max(1e-9, base2b_m["kl"]) * 100.0
                print(f"  {tag:26s} | PPL={m['ppl']:.5f} | KL={m['kl']:.6f} ({dk:+5.1f}%) | Top1={m['top1_pct']:6.2f}% | Ndl={m['needle_top1_pct']:5.1f}% | forks={m['fork_pct']}%", flush=True)
    results["exp227_scmoe_cd"] = res227

    # EXP-228: DoLa-Lite (Early-Layer L17 & L11 Self-Contrastive Decoding at Zero Extra MoE!)
    print("\n=== EXP-228: DoLa-Lite (L23 vs L17 / L11 Self-Contrastive on 2b) ===", flush=True)
    lm_head = getattr(model, "lm_head", None)
    final_norm = getattr(llm, "norm", None)
    early_logits = {11: {}, 17: {}}
    if lm_head is not None and final_norm is not None:
        captured = {}
        hooks = []
        for lidx in (11, 17):
            def _mk_cap(ix):
                def _h(_m, _i, o):
                    captured[ix] = (o[0] if isinstance(o, tuple) else o).detach()
                return _h
            hooks.append(llm.layers[lidx].register_forward_hook(_mk_cap(lidx)))
        with torch.no_grad():
            for name, prompt, cont in items:
                p_ids = tok.encode(prompt, add_special_tokens=True)
                full_ids = tok.encode(prompt + cont, add_special_tokens=True)
                inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
                _ = model(input_ids=inp, use_cache=False)
                start = max(1, len(p_ids))
                for lidx in (11, 17):
                    h_mid = final_norm(captured[lidx])[0]
                    lg_mid = lm_head(h_mid).float()[start - 1 : -1].cpu()
                    early_logits[lidx][name] = lg_mid
        for h in hooks:
            h.remove()
        res228 = {}
        for lidx in (17, 11):
            for alpha in (0.10, 0.25, 0.50):
                for mthr in (0.25, 1.0):
                    tag = f"dola_L{lidx}_a{alpha:.2f}_m{mthr:.2f}"
                    m = eval_contrastive_logits(base2b_logits, early_logits[lidx], ora_logits, tok, items, alpha=alpha, margin_thr=mthr)
                    res228[tag] = m
                    dk = (base2b_m["kl"] - m["kl"]) / max(1e-9, base2b_m["kl"]) * 100.0
                    print(f"  {tag:26s} | PPL={m['ppl']:.5f} | KL={m['kl']:.6f} ({dk:+5.1f}%) | Top1={m['top1_pct']:6.2f}% | Ndl={m['needle_top1_pct']:5.1f}%", flush=True)
        results["exp228_dola_lite"] = res228

    # EXP-229: Disjoint-Layer 2b Repair (Resolving EXP-163 SURE + w^1.3 Collision!)
    print("\n=== EXP-229: Disjoint-Layer 2b Repair (SURE SWA + w^1.3 Anchor vs Single Remedies) ===", flush=True)
    res229 = {}
    combos = [
        ("sure_only_all", lambda li: dict(k_easy=8, k_hard=8, sure_c=0.05)),
        ("wpow13_only_all", lambda li: dict(k_easy=8, k_hard=8, r_pow=1.3)),
        ("wpow12_only_all", lambda li: dict(k_easy=8, k_hard=8, r_pow=1.2)),
        ("disjoint_SURE_swa_w13_glob", lambda li: dict(k_easy=8, k_hard=8, r_pow=1.3) if li in global_set else dict(k_easy=8, k_hard=8, sure_c=0.05)),
        ("disjoint_w13_swa_SURE_glob", lambda li: dict(k_easy=8, k_hard=8, sure_c=0.05) if li in global_set else dict(k_easy=8, k_hard=8, r_pow=1.3)),
        ("entropy_gated_w13_20pct", lambda li: dict(k_easy=8, k_hard=8, hard_frac=0.20, r_pow=1.3, entropy_pow_only=True)),
        ("sure_plus_entropy_w13", lambda li: dict(k_easy=8, k_hard=8, hard_frac=0.20, sure_c=0.05, r_pow=1.3, entropy_pow_only=True)),
    ]
    for tag, fn in combos:
        m, _ = eval_with_mlp_override(model, llm, tok, ora_logits, all_layers, fn, items=items)
        res229[tag] = m
        dk = (base2b_m["kl"] - m["kl"]) / max(1e-9, base2b_m["kl"]) * 100.0
        print(f"  {tag:28s} | PPL={m['ppl']:.5f} | KL={m['kl']:.6f} ({dk:+5.1f}%) | Top1={m['top1_pct']:6.2f}% | Ndl={m['needle_top1_pct']:5.1f}%", flush=True)
    results["exp229_disjoint_2b"] = res229

    # EXP-230: Global-Attn-Temp (Zero-BW Q-projection scaling on 2b Global Attention layers!)
    print("\n=== EXP-230: Global-Attn-Temp (Zero-BW Q-Scale on 2b Global Layers) ===", flush=True)
    res230 = {}
    for tau in (0.88, 0.92, 0.96, 1.04, 1.08):
        hooks = []
        scale = 1.0 / tau
        for li in global_set:
            q_mod = getattr(llm.layers[li].self_attn, "q_proj", None)
            if q_mod is not None:
                hooks.append(q_mod.register_forward_hook(lambda _m, _i, o, sc=scale: (o.float() * sc).to(o.dtype)))
        m, _ = base.eval_suite(model, tok, ora_logits, items=items)
        for h in hooks:
            h.remove()
        tag = f"glob_tau_{tau:.2f}"
        res230[tag] = m
        dk = (base2b_m["kl"] - m["kl"]) / max(1e-9, base2b_m["kl"]) * 100.0
        print(f"  {tag:16s} | PPL={m['ppl']:.5f} | KL={m['kl']:.6f} ({dk:+5.1f}%) | Top1={m['top1_pct']:6.2f}% | NdlKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%)", flush=True)
    results["exp230_global_attn_temp"] = res230

    # EXP-231: Fork-Lookahead-2x (1-Step B=2 Coherence Lookahead on Narrow-Margin 2b Forks!)
    print("\n=== EXP-231: Fork-Lookahead-2x (1-Step B=2 Coherence Lookahead on Narrow 2b Forks) ===", flush=True)
    fork_cases = []
    with torch.no_grad():
        for name, prompt, cont in items:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            full_ids = tok.encode(prompt + cont, add_special_tokens=True)
            start = max(1, len(p_ids))
            lf = base2b_logits[name].float()
            ref = ora_logits[name].float()
            pf = F.softmax(lf, dim=-1)
            top2_p, top2_id = pf.topk(2, dim=-1)
            ora_top1 = ref.argmax(dim=-1)
            margins = top2_p[:, 0] - top2_p[:, 1]
            # Collect narrow-margin forks (p1-p2 < 0.20)
            for pos in range(lf.shape[0]):
                if float(margins[pos].item()) >= 0.20:
                    continue
                t1, t2 = int(top2_id[pos, 0].item()), int(top2_id[pos, 1].item())
                ot = int(ora_top1[pos].item())
                ctx = full_ids[: start + pos]
                # Batch=2 1-step forward for [ctx+t1, ctx+t2]
                inp2 = torch.tensor([ctx + [t1], ctx + [t2]], dtype=torch.long, device=dev)
                out2 = model(input_ids=inp2, use_cache=False).logits[:, -1, :].float()
                lp_next = F.log_softmax(out2, dim=-1)
                p_next = lp_next.exp()
                max_lp = lp_next.max(dim=-1).values
                ent_next = -(p_next * lp_next).sum(dim=-1)
                lp1 = float(F.log_softmax(lf[pos], dim=-1)[t1].item())
                lp2 = float(F.log_softmax(lf[pos], dim=-1)[t2].item())
                fork_cases.append({
                    "t1_ok": t1 == ot,
                    "t2_ok": t2 == ot,
                    "lp1": lp1,
                    "lp2": lp2,
                    "max1": float(max_lp[0].item()),
                    "max2": float(max_lp[1].item()),
                    "ent1": float(ent_next[0].item()),
                    "ent2": float(ent_next[1].item()),
                })

    res231 = {"n_forks": len(fork_cases), "base_t1_ok": sum(c["t1_ok"] for c in fork_cases), "recoverable_t2_ok": sum(c["t2_ok"] for c in fork_cases)}
    print(f"  Narrow forks (<0.20 margin): {res231['n_forks']} | base_ok={res231['base_t1_ok']} | t2_is_oracle={res231['recoverable_t2_ok']}", flush=True)
    for mode in ("joint_max", "anti_entropy"):
        for beta in (0.15, 0.35, 0.60, 1.0):
            fixes, regs = 0, 0
            for c in fork_cases:
                if mode == "joint_max":
                    s1 = c["lp1"] + beta * c["max1"]
                    s2 = c["lp2"] + beta * c["max2"]
                else:
                    s1 = c["lp1"] - beta * c["ent1"]
                    s2 = c["lp2"] - beta * c["ent2"]
                pick2 = s2 > s1
                if pick2:
                    if c["t2_ok"] and not c["t1_ok"]:
                        fixes += 1
                    elif c["t1_ok"] and not c["t2_ok"]:
                        regs += 1
            tag = f"{mode}_b{beta:.2f}"
            res231[tag] = {"fixes": fixes, "regressions": regs, "net": fixes - regs}
            print(f"  {tag:20s} | fixes={fixes:2d} regs={regs:2d} net={fixes - regs:+3d}", flush=True)
    results["exp231_fork_lookahead"] = res231

    print(f"\nDONE in {time.perf_counter() - t0:.1f}s")
    print("===JSON_BEGIN===")
    print(json.dumps(results, indent=2))
    print("===JSON_END===")


if __name__ == "__main__":
    main()
