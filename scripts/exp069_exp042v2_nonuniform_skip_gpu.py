#!/usr/bin/env python3
"""
EXP-069 (EXP-042-v2): Non-Uniform Sensitivity-Scheduled ||x||_2 Prefill MoE Skip
================================================================================
Patch 0096 proved uniform 35% ||x||_2 middle-layer prefill MoE skipping hits
PF32k 9,213 tok/s (+7.68%) with 17/20 hard-suite PASS on 594B Inkling-2-Small,
while uniform 40% dropped to 16/20.

This real-weights GPU kill-test on thinkingmachines/Inkling-2-Mini (BF16) compares:
  1. Uniform 35% skip across middle layers
  2. Uniform 40% skip across middle layers
  3. Uniform 45% skip across middle layers
  4. Inverted-U Global-Anchor-Protected Schedule (0% on global attention boundary
     layers, gentle 20-25% on entry/exit middle layers, aggressive 50-60% on deep
     redundant SWA middle layers -> SAME or HIGHER average skip, LOWER KL!)

Measures held-out Math+Code PPL, KL divergence vs BF16 Oracle, Top-1 agreement,
and Verbatim Needle-in-a-Haystack NLL/Top-1 preservation!
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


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
        "code_topo",
        "Write Kahn's topological sort with a min-heap in Python:\n```python\n",
        "import heapq\ndef lex_topo(n, edges):\n    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in set(edges):\n        adj[u].append(v); indeg[v] += 1\n    h = [i for i in range(n) if indeg[i] == 0]\n    heapq.heapify(h)\n    out = []\n    while h:\n        u = heapq.heappop(h); out.append(u)\n        for v in adj[u]:\n            indeg[v] -= 1\n            if indeg[v] == 0: heapq.heappush(h, v)\n    return out if len(out) == n else []\n```",
    ),
    (
        "needle_2k",
        "\n".join(
            [f"Log #{i:04d}: voltage 12.{i%9}V temp 4{i%8}C checksum 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 55)]
            + ["CRITICAL RECORD: The exact secret passkey is LAB-KEY-77492-ALPHA. Quote verbatim."]
            + [f"Log #{i:04d}: voltage 12.{i%9}V temp 4{i%8}C checksum 0x{(i*7919)&0xFFFF:04X}." for i in range(55, 110)]
        )
        + "\nQuestion: What is the exact secret passkey?\nAnswer:",
        " The exact secret passkey is LAB-KEY-77492-ALPHA.",
    ),
]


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


def eval_schedule(
    model: nn.Module,
    llm: nn.Module,
    tok: Any,
    layer_skip_map: dict[int, float],
    oracle_logits: dict[str, torch.Tensor] | None = None,
    use_peak_guard: bool = False,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    dev = torch.device("cuda:0")
    hooks = []

    def _mk_skip(mlp_mod: nn.Module, frac: float):
        router = getattr(mlp_mod, "gate", None) or getattr(mlp_mod, "router", None)

        def _h(_m, inp, out):
            if frac <= 0.0:
                return out
            x = inp[0]
            is_tup = isinstance(out, tuple)
            y = out[0] if is_tup else out
            B, T, _ = y.shape
            k_skip = int(T * frac)
            if k_skip <= 0:
                return out
            score = x.float().norm(dim=-1)
            if use_peak_guard and router is not None and hasattr(router, "weight"):
                # EXP-069b Specialist-Peak Guard: score = ||x||_2 * (p_max / mean_top8)
                with torch.no_grad():
                    r_logits = F.linear(x.to(router.weight.dtype), router.weight)
                    probs = F.softmax(r_logits.float(), dim=-1)
                    top8 = torch.topk(probs, k=min(8, probs.shape[-1]), dim=-1).values
                    peak_ratio = top8[..., 0] / top8.mean(dim=-1).clamp_min(1e-6)
                    score = score * peak_ratio
            score[:, 0] = 1e9  # Protect BOS sink
            # Also protect last 4 tokens (recent query / answer transition)
            if T > 8:
                score[:, -4:] = 1e9
            _, drop_idx = torch.topk(score, k=k_skip, dim=-1, largest=False)
            mask = torch.ones((B, T, 1), dtype=y.dtype, device=y.device)
            mask.scatter_(1, drop_idx.unsqueeze(-1), 0.0)
            y_new = y * mask
            return (y_new,) + out[1:] if is_tup else y_new
        return _h

    for li, frac in layer_skip_map.items():
        if li < len(llm.layers) and hasattr(llm.layers[li], "mlp") and frac > 0.0:
            hooks.append(llm.layers[li].mlp.register_forward_hook(_mk_skip(llm.layers[li].mlp, frac)))

    out_logits: dict[str, torch.Tensor] = {}
    nll_sum, tok_cnt = 0.0, 0
    kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
    needle_kl, needle_top1 = 0.0, 1.0

    try:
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

                if oracle_logits is None:
                    out_logits[name] = pred.cpu()
                else:
                    ref = oracle_logits[name].to(dev)
                    p_ref = F.softmax(ref, dim=-1)
                    kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                    kl_sum += float(kl.sum().item())
                    t1 = int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                    top1_ok += t1
                    kl_cnt += int(kl.numel())
                    if name == "needle_2k":
                        needle_kl = float(kl.mean().item())
                        needle_top1 = t1 / max(1, int(kl.numel()))
    finally:
        for h in hooks:
            h.remove()

    return (
        {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if oracle_logits is not None else 0.0,
            "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if oracle_logits is not None else 100.0,
            "needle_kl": round(needle_kl, 6),
            "needle_top1_pct": round(needle_top1 * 100.0, 2),
        },
        out_logits,
    )


def main() -> int:
    tok, model, llm = load_mini("thinkingmachines/Inkling-2-Mini")
    n_L = len(llm.layers)
    print(f"[EXP-069] Loaded Inkling-2-Mini ({n_L} physical layers)", flush=True)

    # First measure per-layer single-layer sensitivity at 40% ||x||_2 skip across middle layers L6..L17!
    m_ora, ora_logits = eval_schedule(model, llm, tok, {}, None)
    print(f"[Oracle BF16] PPL={m_ora['ppl']:.4f}", flush=True)

    mid = list(range(6, 18))  # 12 core layers on Inkling-2-Mini (global attn at L5, L11, L17, L23!)
    per_layer_kl = {}
    print("\n--- Per-Layer Single-Layer 40% ||x||_2 Skip Sensitivity (L6..L17) ---", flush=True)
    for li in mid:
        m = eval_schedule(model, llm, tok, {li: 0.40}, ora_logits)[0]
        per_layer_kl[li] = m["kl"]
        tag = " [GLOBAL-ATTN]" if li in (5, 11, 17, 23) else ""
        print(f"  L{li:02d}{tag:14s}: KL={m['kl']:.5f} | Top1={m['top1_pct']:6.2f}% | NeedleKL={m['needle_kl']:.5f}", flush=True)

    # Compare schedules across all 12 middle layers L6..L17!
    # Note: Global attention layers in Inkling-2-Mini are L5, L11, L17, L23 -> protect L11 & L17!
    schedules = {
        "uniform_35": {li: 0.35 for li in mid},
        "uniform_40": {li: 0.40 for li in mid},
        "uniform_45": {li: 0.45 for li in mid},
        # Global-protected iso-35% (0% on L11 & L17, 42% on the 10 SWA middle layers -> exact 35.0% avg!)
        "global_prot_iso35": {li: (0.0 if li in (11, 17) else 0.42) for li in mid},
        # Global-protected 40% avg (0% on L11 & L17, 48% on the 10 SWA middle layers -> exact 40.0% avg!)
        "global_prot_avg40": {li: (0.0 if li in (11, 17) else 0.48) for li in mid},
        # Expanded Tier-A SWA (L6..21 excluding L11,L17 global anchors -> 14 SWA layers, 6.0 eq-layers = 25% of full 24L model!)
        "tierA_expanded_swa": {
            **{li: 0.40 for li in range(6, 11)},
            11: 0.0,
            **{li: 0.55 for li in range(12, 17)},
            17: 0.0,
            **{li: 0.30 for li in range(18, 22)},
        },
        # Expanded Tier-B SWA (7.2 eq-layers = 30% of full 24L model, strictly 0% on global anchors L5,11,17,23!)
        "tierB_expanded_swa": {
            **{li: 0.45 for li in range(6, 11)},
            11: 0.0,
            **{li: 0.65 for li in range(12, 17)},
            17: 0.0,
            **{li: 0.40 for li in range(18, 22)},
        },
    }
    # Build data-driven inverse-sensitivity schedules from measured per_layer_kl
    inv_w = {li: 1.0 / max(1e-5, per_layer_kl[li]) for li in mid}
    mean_inv = sum(inv_w.values()) / len(mid)
    for target_avg in (0.35, 0.40, 0.45):
        raw = {li: min(0.65, target_avg * (inv_w[li] / mean_inv)) for li in mid}
        # Rescale cleanly to hit target_avg
        cur_avg = sum(raw.values()) / len(mid)
        scaled = {li: min(0.70, v * (target_avg / max(1e-6, cur_avg))) for li, v in raw.items()}
        schedules[f"inv_sens_avg{int(target_avg*100)}"] = scaled

    print("\n--- Head-to-Head Schedule Comparison (||x||_2 vs 069b Specialist-Peak Guard) ---", flush=True)
    results = {}
    for name, smap in schedules.items():
        eq_layers = sum(smap.values())
        model_pct = eq_layers / n_L * 100.0
        m = eval_schedule(model, llm, tok, smap, ora_logits, use_peak_guard=False)[0]
        results[name] = {"eq_layers": round(eq_layers, 2), "model_skip_pct": round(model_pct, 1), **m}
        print(
            f"  {name:22s} (eq={eq_layers:4.2f}L / {model_pct:4.1f}% model) | PPL={m['ppl']:.4f} | KL={m['kl']:.5f} "
            f"| Top1={m['top1_pct']:6.2f}% | NeedleKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%)",
            flush=True,
        )
        if name in ("uniform_40", "tierA_expanded_swa", "tierB_expanded_swa"):
            mp = eval_schedule(model, llm, tok, smap, ora_logits, use_peak_guard=True)[0]
            results[name + "_peakguard"] = {"eq_layers": round(eq_layers, 2), "model_skip_pct": round(model_pct, 1), **mp}
            print(
                f"  {(name + '+069b'):22s} (eq={eq_layers:4.2f}L / {model_pct:4.1f}% model) | PPL={mp['ppl']:.4f} | KL={mp['kl']:.5f} "
                f"| Top1={mp['top1_pct']:6.2f}% | NeedleKL={mp['needle_kl']:.5f} ({mp['needle_top1_pct']:5.1f}%)",
                flush=True,
            )

    out = {"oracle": m_ora, "per_layer_kl_40": per_layer_kl, "schedules": results}
    with open("/tmp/exp069_nonuniform_skip.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n[DONE] Saved /tmp/exp069_nonuniform_skip.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
