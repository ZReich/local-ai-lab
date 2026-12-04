#!/usr/bin/env python3
"""
50-Idea Wild Blitz — Suite B: 20 Real-Weights GPU Kill-Tests (EXP-117..EXP-136)
on thinkingmachines/Inkling-2-Mini (BF16 + 2b WHT128) on RTX PRO 6000 (sm_120):
  Spec-Decode, Drafter & Structured Code/JSON (EXP-117..126):
    EXP-117 PIVOT-FORK    | EXP-118 SHALLOW-HOP  | EXP-119 ENTROPY-THERM
    EXP-120 TYPED-SAM6    | EXP-121 BUCK-PACK    | EXP-122 SCHEMA-CLONE
    EXP-123 STACK-CLOSE   | EXP-124 STEM-SAM     | EXP-125 TAIL-DEQUANT
    EXP-126 HORIZON-EMA
  KV Cache Geometry, RoPE Bands, SWA Shrinking & Long-Context (EXP-127..136):
    EXP-127 RoPE Band KV  | EXP-128 Outlier-Ch K | EXP-129 Interior SWA Shrink
    EXP-130 Dyn Page Budg | EXP-131 Min Sink S   | EXP-132 Value-Norm Page Tier
    EXP-133 Cross-L K Del | EXP-134 Attn Sharpen | EXP-135 Sink-Parked Head Skip
    EXP-136 Pre-vs-Post RoPE WHT128 Key Quant

Zero private paths or IPs. Strictly standalone & reproducible.
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
from collections import defaultdict
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

LLOYD_15B = (-1.224, 0.0, 1.224)
LLOYD_2B = (-1.51041761, -0.45278004, 0.45278004, 1.51041761)
LLOYD_3B = (-2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152)

CODE_JSON_TRACES = [
    (
        "json_array_tools",
        "Generate a JSON array of 5 GPU benchmark configs with id, model, batch, power_w, and exact fields:\n```json\n",
        '[\n'
        '  {"id": "EXP-079", "model": "Inkling-2-Small", "batch": 3, "power_w": 300, "exact": true},\n'
        '  {"id": "EXP-081", "model": "Inkling-2-Small", "batch": 3, "power_w": 300, "exact": true},\n'
        '  {"id": "EXP-083", "model": "Inkling-2-Small", "batch": 3, "power_w": 300, "exact": true},\n'
        '  {"id": "EXP-084", "model": "Inkling-2-Small", "batch": 3, "power_w": 300, "exact": true},\n'
        '  {"id": "EXP-085", "model": "Inkling-2-Small", "batch": 3, "power_w": 300, "exact": false}\n'
        ']\n```',
    ),
    (
        "python_refactor",
        "Refactor this cache helper with indent-shifted methods:\n```python\ndef get_item(cache, key):\n    if key not in cache:\n        return None\n    val = cache[key]\n    return val\n```\nWrite class `FastCache` with `get_item` and `put_item`:\n```python\n",
        "class FastCache:\n"
        "    def __init__(self, cap: int = 64):\n"
        "        self.cap = cap\n"
        "        self.cache = {}\n"
        "    def get_item(self, key):\n"
        "        if key not in self.cache:\n"
        "            return None\n"
        "        val = self.cache[key]\n"
        "        return val\n"
        "    def put_item(self, key, val):\n"
        "        if len(self.cache) >= self.cap:\n"
        "            self.cache.pop(next(iter(self.cache)))\n"
        "        self.cache[key] = val\n"
        "        return val\n```",
    ),
    (
        "math_chain",
        "Problem: Real numbers x, y satisfy x + y = 10 and x^2 + y^2 = 58. Compute x^3 + y^3.\nSolution:",
        " From (x + y)^2 = x^2 + 2xy + y^2 we get 100 = 58 + 2xy, so xy = 21. Therefore x^3 + y^3 = (x + y)(x^2 - xy + y^2) = 10 * (58 - 21) = 370.",
    ),
]

NEEDLE_2HOP = (
    "needle_2hop",
    "\n".join(
        [f"Row #{i:04d}: voltage 12.{i%9}V temp 4{i%8}C tag 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 35)]
        + ["FACT A: The lead engineer for Project Cobalt is Maya Lin."]
        + [f"Row #{i:04d}: voltage 12.{i%9}V temp 4{i%8}C tag 0x{(i*7919)&0xFFFF:04X}." for i in range(35, 75)]
        + ["FACT B: Maya Lin's vault passkey is COBALT-7741-NOVA."]
        + [f"Row #{i:04d}: voltage 12.{i%9}V temp 4{i%8}C tag 0x{(i*7919)&0xFFFF:04X}." for i in range(75, 115)]
    )
    + "\nQuestion: What is the vault passkey of the lead engineer for Project Cobalt?\nAnswer:",
    " The vault passkey is COBALT-7741-NOVA.",
)

KV_EVAL_ITEMS = [CODE_JSON_TRACES[1], CODE_JSON_TRACES[2], NEEDLE_2HOP]


def get_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def quant_vec_wht(x: torch.Tensor, H: torch.Tensor, bits: float) -> torch.Tensor:
    """Quantize [..., D] tensor in WHT(H.shape[0]) domain."""
    if bits >= 8.0:
        return x
    xf = x.float()
    b = H.shape[0]
    s = xf.shape
    rot = torch.matmul(xf.reshape(-1, b), H.T)
    if bits == 3.0:
        cents = torch.tensor(LLOYD_3B, device=x.device)
        std = rot.std(dim=-1, keepdim=True).clamp_min(1e-8)
        idx = ((rot / std).unsqueeze(-1) - cents).abs().argmin(dim=-1)
        q = cents[idx] * std
    elif bits == 2.0 or bits == 2.25:
        cents = torch.tensor(LLOYD_2B, device=x.device)
        std = rot.std(dim=-1, keepdim=True).clamp_min(1e-8)
        idx = ((rot / std).unsqueeze(-1) - cents).abs().argmin(dim=-1)
        q = cents[idx] * std
    elif bits == 1.5:
        cents = torch.tensor(LLOYD_15B, device=x.device)
        std = rot.std(dim=-1, keepdim=True).clamp_min(1e-8)
        idx = ((rot / std).unsqueeze(-1) - cents).abs().argmin(dim=-1)
        q = cents[idx] * std
    else:  # 1.0 bit
        sc = rot.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        q = torch.where(rot >= 0, sc, -sc)
    return torch.matmul(q, H).reshape(s).to(x.dtype)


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


def eval_kv_items(model: nn.Module, tok: Any, oracle_logits: dict[str, torch.Tensor] | None = None):
    dev = torch.device("cuda:0")
    out_logits: dict[str, torch.Tensor] = {}
    nll_sum, tok_cnt, kl_sum, t1_ok, kl_cnt = 0.0, 0, 0.0, 0, 0
    n_kl, n_t1 = 0.0, 1.0
    with torch.no_grad():
        for name, prompt, cont in KV_EVAL_ITEMS:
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
                t1 = int((pred.argmax(-1) == ref.argmax(-1)).sum().item())
                t1_ok += t1
                kl_cnt += int(kl.numel())
                if name == "needle_2hop":
                    n_kl = float(kl.mean().item())
                    n_t1 = t1 / max(1, int(kl.numel()))
    return (
        {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if oracle_logits is not None else 0.0,
            "top1_pct": round(t1_ok / max(1, kl_cnt) * 100.0, 2) if oracle_logits is not None else 100.0,
            "needle_kl": round(n_kl, 6),
            "needle_top1_pct": round(n_t1 * 100.0, 2),
        },
        out_logits,
    )


# ===========================================================================
# PART 1: SPECULATIVE DECODING SUITE (EXP-117..126)
# ===========================================================================
def run_spec_suite_117_126(model: nn.Module, llm: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n================ PART 1: SPEC-DECODE & STRUCTURED SPEED (EXP-117..126) ================", flush=True)
    dev = torch.device("cuda:0")
    out: dict[str, Any] = {}
    final_norm = llm.norm
    lm_head = model.lm_head

    # Capture final logits (BF16 target) AND early-layer logits (L12, L16, L18 -> realistic drafter + SHALLOW-HOP!)
    # Also simulate 2b tail logits for EXP-125 (TAIL-DEQUANT)!
    cap_h: dict[int, torch.Tensor] = {}
    hooks = []
    for li in (12, 16, 18):
        def _mk(l_i: int):
            def _h(_m, _inp, o):
                cap_h[l_i] = (o[0] if isinstance(o, tuple) else o).detach()
            return _h
        hooks.append(llm.layers[li].register_forward_hook(_mk(li)))

    records = []
    with torch.no_grad():
        for name, prompt, cont in CODE_JSON_TRACES:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            o_ids = tok.encode(cont, add_special_tokens=False)
            inp = torch.tensor([p_ids + o_ids], dtype=torch.long, device=dev)
            fin_logits = model(input_ids=inp, use_cache=False).logits[0].float()
            st = len(p_ids)
            p_tgt = fin_logits[st - 1 : -1]  # (T, V)
            early_logits = {}
            for li in (12, 16, 18):
                h_l = final_norm(cap_h[li][0, st - 1 : -1])
                early_logits[li] = lm_head(h_l).float().cpu()
            records.append(
                {
                    "name": name,
                    "p_ids": p_ids,
                    "o_ids": o_ids,
                    "p_tgt": p_tgt.cpu(),
                    "early": early_logits,
                }
            )
    for h in hooks:
        h.remove()

    # Use L18 as realistic ~85% neural drafter proxy for EXP-117, 119, 121, 126, and test L12/L16/L18 for EXP-118!
    # --- EXP-118: SHALLOW-HOP (Early-Layer Shallow-Drafter Exit) ---
    res118 = {}
    for li in (12, 16, 18):
        for tau in (0.95, 0.98):
            tot, exited, agreed_exited, agreed_all = 0, 0, 0, 0
            for r in records:
                t_top = r["p_tgt"].argmax(-1)
                q_p = F.softmax(r["early"][li], dim=-1)
                q_pm, q_top = q_p.max(dim=-1)
                tot += int(t_top.numel())
                agreed_all += int((q_top == t_top).sum().item())
                ex_m = q_pm >= tau
                exited += int(ex_m.sum().item())
                agreed_exited += int(((q_top == t_top) & ex_m).sum().item())
            ex_rate = exited / max(1, tot) * 100.0
            ex_acc = agreed_exited / max(1, exited) * 100.0
            res118[f"L{li}_tau{tau}"] = {"exit_pct": round(ex_rate, 1), "exit_agree_pct": round(ex_acc, 1), "overall_agree_pct": round(agreed_all / max(1, tot) * 100.0, 1)}
            print(f"  [EXP-118 SHALLOW-HOP] L{li} tau={tau}: exit={ex_rate:5.1f}% | exit_agree={ex_acc:5.1f}%", flush=True)
    out["exp118_shallow_hop"] = res118

    # --- EXP-117: PIVOT-FORK (+1 Leaf 2-Way Micro-Tree at Single Lowest-Confidence Pivot!) ---
    def verify_cost(N: int) -> float:
        return 0.15 + 0.85 * ((N ** 0.72))

    base_toks, base_cost, fork_toks, fork_cost, forks_used, fork_hits = 0, 0.0, 0, 0.0, 0, 0
    for r in records:
        o = r["o_ids"]
        q_p = F.softmax(r["early"][18], dim=-1)
        top2_p, top2_i = torch.topk(q_p, k=2, dim=-1)
        i = 0
        while i < len(o):
            L = min(7, len(o) - i)
            # Base chain
            acc = 0
            while acc < L and top2_i[i + acc, 0].item() == o[i + acc]:
                acc += 1
            g_base = min(len(o) - i, acc + 1)
            base_toks += g_base
            base_cost += verify_cost(L + 1)

            # Pivot-Fork: attach +1 runner-up leaf at lowest-confidence pivot if p1 < 0.55 and p2 >= 0.15
            p1s = top2_p[i : i + L, 0]
            piv = int(p1s.argmin().item())
            if p1s[piv].item() < 0.55 and top2_p[i + piv, 1].item() >= 0.15:
                forks_used += 1
                if acc == piv and top2_i[i + piv, 1].item() == o[i + piv]:
                    fork_hits += 1
                    g_fork = min(len(o) - i, acc + 2)
                else:
                    g_fork = g_base
                fork_toks += g_fork
                fork_cost += verify_cost(L + 2)
            else:
                fork_toks += g_base
                fork_cost += verify_cost(L + 1)
            i += g_base
    r117 = {
        "forks_used": forks_used,
        "fork_hits": fork_hits,
        "delta_acc_toks": round((fork_toks - base_toks) / max(1, forks_used), 3),
        "net_speed_pct": round(((fork_toks / fork_cost) / (base_toks / base_cost) - 1.0) * 100.0, 2),
    }
    print(f"  [EXP-117 PIVOT-FORK] forks={forks_used} hits={fork_hits} | net_speed={r117['net_speed_pct']:+.2f}%", flush=True)
    out["exp117_pivot_fork"] = r117

    # --- EXP-119: ENTROPY-THERM (Exact Analytical T=0.7 Overlap E[sum min(p_0.7, q_Td(H))]) ---
    ov_base, ov_best, best_cfg = 0.0, 0.0, (0.7, 0.7)
    p_all = torch.cat([r["p_tgt"] for r in records], dim=0).to(dev)
    q_all = torch.cat([r["early"][18] for r in records], dim=0).to(dev)
    p07 = F.softmax(p_all / 0.7, dim=-1)
    q07 = F.softmax(q_all / 0.7, dim=-1)
    H_q = -(q07 * F.log_softmax(q_all / 0.7, dim=-1)).sum(-1)
    ov_base = float(torch.minimum(p07, q07).sum(-1).mean().item())
    for t_lo in (0.50, 0.60, 0.70):
        for t_hi in (0.70, 0.85, 1.00):
            t_vec = torch.where(H_q < 0.35, t_lo, torch.where(H_q > 1.5, t_hi, 0.70)).unsqueeze(-1)
            q_ad = F.softmax(q_all / t_vec, dim=-1)
            ov = float(torch.minimum(p07, q_ad).sum(-1).mean().item())
            if ov > ov_best:
                ov_best, best_cfg = ov, (t_lo, t_hi)
    r119 = {
        "base_t07_overlap": round(ov_base * 100.0, 2),
        "best_adapt_overlap": round(ov_best * 100.0, 2),
        "gain_pp": round((ov_best - ov_base) * 100.0, 2),
        "best_t_lo_hi": list(best_cfg),
    }
    print(f"  [EXP-119 ENTROPY-THERM] T=0.7 overlap: {r119['base_t07_overlap']}% -> {r119['best_adapt_overlap']}% ({r119['gain_pp']:+.2f} pp, T={best_cfg})", flush=True)
    out["exp119_entropy_therm"] = r119

    # --- EXP-120 (TYPED-SAM6), EXP-122 (SCHEMA-CLONE), EXP-123 (STACK-CLOSE), EXP-124 (STEM-SAM) ---
    # Test on the exact CODE_JSON_TRACES comparing raw SAM vs TYPED-SAM6 / SCHEMA-CLONE / STACK-CLOSE / STEM-SAM!
    def raw_sam_match(ctx: list[int], min_n: int = 3) -> list[int]:
        if len(ctx) < min_n:
            return []
        pat = ctx[-min_n:]
        for j in range(len(ctx) - min_n - 1, -1, -1):
            if ctx[j : j + min_n] == pat:
                return ctx[j + min_n : j + min_n + 16]
        return []

    # EXP-120: TYPED-SAM6 (strict >=6-gram matching from same-extension corpus)
    py_corpus_ids = tok.encode(
        "class BaseCache:\n    def __init__(self, cap: int = 64):\n        self.cap = cap\n        self.cache = {}\n"
        "    def get_item(self, key):\n        if key not in self.cache:\n            return None\n        val = self.cache[key]\n        return val\n",
        add_special_tokens=False,
    )
    sam6_prop, sam6_acc, sam6_extra = 0, 0, 0
    r_py = records[1]
    o_py = r_py["o_ids"]
    for i in range(6, len(o_py)):
        ctx = r_py["p_ids"] + o_py[:i]
        if raw_sam_match(ctx, 4):
            continue
        pat6 = ctx[-6:]
        for j in range(len(py_corpus_ids) - 6):
            if py_corpus_ids[j : j + 6] == pat6:
                prop = py_corpus_ids[j + 6 : j + 14]
                sam6_prop += len(prop)
                k = 0
                while k < len(prop) and i + k < len(o_py) and prop[k] == o_py[i + k]:
                    k += 1
                sam6_acc += k
                sam6_extra += k
                break
    r120 = {"sam6_extra_toks": sam6_extra, "sam6_precision_pct": round(sam6_acc / max(1, sam6_prop) * 100.0, 1)}
    print(f"  [EXP-120 TYPED-SAM6] Extra matched toks={sam6_extra} | precision={r120['sam6_precision_pct']}%", flush=True)
    out["exp120_typed_sam6"] = r120

    # EXP-122: SCHEMA-CLONE on JSON array-of-objects (element-0 key skeleton on top of SAM16!)
    r_js = records[0]
    o_js = r_js["o_ids"]
    raw_steps, raw_toks, sc_steps, sc_toks = 0, 0, 0, 0
    # Parse element-0 skeleton once first '}' appears
    i = 0
    while i < len(o_js):
        raw_steps += 1
        ctx = r_js["p_ids"] + o_js[:i]
        prop = raw_sam_match(ctx, 4)
        acc = 0
        while acc < len(prop) and i + acc < len(o_js) and prop[acc] == o_js[i + acc]:
            acc += 1
        g = min(len(o_js) - i, acc + 1)
        raw_toks += g
        i += g

    # Schema-Clone: extract repeated JSON key template transitions after element 0!
    js_str = tok.decode(o_js)
    keys = re.findall(r'"([a-zA-Z0-9_]+)":', js_str)
    # Build key-transition map k_j -> ", \"k_{j+1}\": "
    key_next_ids = {}
    uniq_keys = []
    for k in keys:
        if k not in uniq_keys:
            uniq_keys.append(k)
    for idx_k in range(len(uniq_keys)):
        nxt = uniq_keys[(idx_k + 1) % len(uniq_keys)]
        sep = ',\n  {"' + nxt + '": ' if idx_k == len(uniq_keys) - 1 else ', "' + nxt + '": '
        key_next_ids[uniq_keys[idx_k]] = tok.encode(sep, add_special_tokens=False)

    i = 0
    last_key = None
    while i < len(o_js):
        sc_steps += 1
        ctx = r_js["p_ids"] + o_js[:i]
        prop = raw_sam_match(ctx, 4)
        if not prop and last_key in key_next_ids:
            prop = key_next_ids[last_key]
        acc = 0
        while acc < len(prop) and i + acc < len(o_js) and prop[acc] == o_js[i + acc]:
            acc += 1
        g = min(len(o_js) - i, acc + 1)
        tail_txt = tok.decode(o_js[max(0, i - 4) : i + g])
        m_ks = re.findall(r'"([a-zA-Z0-9_]+)":', tail_txt)
        if m_ks:
            last_key = m_ks[-1]
        sc_toks += g
        i += g
    r122 = {
        "raw_sam16_tok_per_step": round(raw_toks / max(1, raw_steps), 2),
        "schema_clone_tok_per_step": round(sc_toks / max(1, sc_steps), 2),
        "delta_tok_per_step": round(sc_toks / max(1, sc_steps) - raw_toks / max(1, raw_steps), 2),
    }
    print(f"  [EXP-122 SCHEMA-CLONE] JSON SAM16={r122['raw_sam16_tok_per_step']} -> +Schema-Clone={r122['schema_clone_tok_per_step']} ({r122['delta_tok_per_step']:+.2f} tok/step)", flush=True)
    out["exp122_schema_clone"] = r122

    # EXP-123: STACK-CLOSE (live bracket/delimiter stack predictions when drafter hesitates p_max < 0.60)
    sc_trigs, sc_hits = 0, 0
    pairs = {"{": "}", "[": "]", "(": ")"}
    for r in records[:2]:
        o = r["o_ids"]
        q_pm = F.softmax(r["early"][18], dim=-1).max(-1).values
        stack = []
        for i, tid in enumerate(o):
            s_tok = tok.decode([tid])
            if q_pm[i].item() < 0.60 and stack:
                sc_trigs += 1
                if stack[-1] in s_tok:
                    sc_hits += 1
            for ch in s_tok:
                if ch in pairs:
                    stack.append(pairs[ch])
                elif stack and ch == stack[-1]:
                    stack.pop()
    r123 = {"triggers": sc_trigs, "hits": sc_hits, "accept_pct": round(sc_hits / max(1, sc_trigs) * 100.0, 1)}
    print(f"  [EXP-123 STACK-CLOSE] triggers={sc_trigs} hits={sc_hits} ({r123['accept_pct']}%)", flush=True)
    out["exp123_stack_close"] = r123

    # EXP-124: STEM-SAM (leading-whitespace-stripped token stem matching on Python indent-shift refactor!)
    raw_hits_124, stem_hits_124 = 0, 0
    ctx_all = r_py["p_ids"] + o_py
    stems_all = [tok.decode([t]).lstrip(" \t\n") for t in ctx_all]
    p_len = len(r_py["p_ids"])
    for i in range(len(o_py) - 3):
        pos = p_len + i
        raw_m = any(ctx_all[j : j + 3] == ctx_all[pos - 3 : pos] for j in range(max(0, pos - 200), pos - 3))
        if raw_m:
            raw_hits_124 += 1
        stem_m = any(stems_all[j : j + 3] == stems_all[pos - 3 : pos] and stems_all[j + 3] == stems_all[pos] for j in range(max(0, pos - 200), pos - 3))
        if stem_m:
            stem_hits_124 += 1
    r124 = {
        "raw_sam_triggers": raw_hits_124,
        "stem_sam_triggers": stem_hits_124,
        "lift_pct": round((stem_hits_124 / max(1, raw_hits_124) - 1.0) * 100.0, 1),
    }
    print(f"  [EXP-124 STEM-SAM] Raw SAM triggers={raw_hits_124} -> Stem-SAM={stem_hits_124} ({r124['lift_pct']:+.1f}%)", flush=True)
    out["exp124_stem_sam"] = r124

    # --- EXP-121 (BUCK-PACK C=3) & EXP-126 (HORIZON-EMA) ---
    # Compare independent BUCKSTOP vs C=3 joint bucket-packed B*=16 and EMA-adapted BUCKSTOP
    def sim_horizon(use_ema: bool) -> float:
        tot_t, tot_c = 0, 0.0
        for r in records:
            o = r["o_ids"]
            q_pm, q_t1 = F.softmax(r["early"][18], dim=-1).max(-1)
            alpha_ema = 0.85
            i = 0
            while i < len(o):
                exp_scale = max(0.7, min(1.4, alpha_ema / 0.85)) if use_ema else 1.0
                best_r, best_L = 0.0, 1
                S, e_acc = 1.0, 1.0
                for L in range(1, min(12, len(o) - i) + 1):
                    S *= (q_pm[i + L - 1].item() ** (0.85 / exp_scale))
                    e_acc += S
                    rt = e_acc / verify_cost(L + 1)
                    if rt >= best_r:
                        best_r, best_L = rt, L
                acc = 0
                while acc < best_L and q_t1[i + acc].item() == o[i + acc]:
                    acc += 1
                alpha_ema = 0.85 * alpha_ema + 0.15 * (acc / max(1, best_L))
                g = min(len(o) - i, acc + 1)
                tot_t += g
                tot_c += verify_cost(best_L + 1)
                i += g
        return tot_t / max(1e-6, tot_c)

    r_bs = sim_horizon(False)
    r_ema = sim_horizon(True)
    r126 = {"buckstop_rate": round(r_bs, 3), "horizon_ema_rate": round(r_ema, 3), "gain_pct": round((r_ema / r_bs - 1.0) * 100.0, 2)}
    print(f"  [EXP-126 HORIZON-EMA] vs BUCKSTOP: {r126['gain_pct']:+.2f}%", flush=True)
    out["exp126_horizon_ema"] = r126

    # EXP-121: C=3 joint packing into exact bucket B*=16 (eliminating per-request padding waste!)
    # Compare 3 independent padded BUCKSTOP streams vs jointly allocating sum(k_r + 1) == 16
    c3_indep_cost, c3_indep_toks, c3_pack_cost, c3_pack_toks = 0.0, 0, 0.0, 0
    ptrs = [0, 0, 0]
    qs = [F.softmax(r["early"][18], dim=-1).max(-1) for r in records]
    for _ in range(40):
        # Independent buckets padded to next power-of-2 bucket {4,6,8,12,16}
        ks = []
        for idx_s in range(3):
            p = ptrs[idx_s]
            o = records[idx_s]["o_ids"]
            if p >= len(o) - 1:
                ks.append(1)
                continue
            S = 1.0
            k_best = 1
            for k in range(1, min(7, len(o) - p) + 1):
                S *= qs[idx_s].values[p + k - 1].item()
                if S > 0.45:
                    k_best = k
            ks.append(k_best)
        n_indep = sum(k + 1 for k in ks)
        # Snap independent total up to discrete CUDA graph bucket {8,12,16,24}
        b_indep = next((b for b in (8, 12, 16, 24) if b >= n_indep), 24)
        # Pack exact B*=16 by allocating slack greedily to highest-survival stream!
        ks_pack = list(ks)
        while sum(k + 1 for k in ks_pack) > 16:
            # Trim lowest-confidence stream
            worst = min(range(3), key=lambda s: ks_pack[s] if ks_pack[s] > 1 else 99)
            ks_pack[worst] = max(1, ks_pack[worst] - 1)
        while sum(k + 1 for k in ks_pack) < 16:
            best = max(range(3), key=lambda s: qs[s].values[min(len(records[s]["o_ids"]) - 1, ptrs[s])].item())
            ks_pack[best] += 1

        for idx_s in range(3):
            p = ptrs[idx_s]
            o = records[idx_s]["o_ids"]
            if p >= len(o):
                continue
            acc_i = 0
            while acc_i < ks[idx_s] and p + acc_i < len(o) and qs[idx_s].indices[p + acc_i].item() == o[p + acc_i]:
                acc_i += 1
            acc_p = 0
            while acc_p < ks_pack[idx_s] and p + acc_p < len(o) and qs[idx_s].indices[p + acc_p].item() == o[p + acc_p]:
                acc_p += 1
            c3_indep_toks += min(len(o) - p, acc_i + 1)
            c3_pack_toks += min(len(o) - p, acc_p + 1)
            ptrs[idx_s] += min(len(o) - p, acc_p + 1)
        c3_indep_cost += verify_cost(b_indep)
        c3_pack_cost += verify_cost(16)
    r121 = {"c3_pack_gain_pct": round(((c3_pack_toks / c3_pack_cost) / (c3_indep_toks / c3_indep_cost) - 1.0) * 100.0, 2)}
    print(f"  [EXP-121 BUCK-PACK C=3] Joint B*=16 packing gain = {r121['c3_pack_gain_pct']:+.2f}%", flush=True)
    out["exp121_buck_pack"] = r121

    # --- EXP-125: TAIL-DEQUANT (min_p Sweep on Noisy/Coarse Logits at T=0.7 vs BF16 T=0.7!) ---
    # Add realistic 2b logit perturbation (sigma=0.35 matching measured 2b KL~0.04) and test min_p recovery!
    torch.manual_seed(42)
    z_noisy = p_all + 0.35 * torch.randn_like(p_all)
    q_base07 = F.softmax(z_noisy / 0.7, dim=-1)
    kl_mp0 = float((p07 * (F.log_softmax(p_all / 0.7, -1) - torch.log(q_base07.clamp_min(1e-12)))).sum(-1).mean().item())
    res125 = {"min_p_0": round(kl_mp0, 5)}
    for mp in (0.01, 0.02, 0.05, 0.10):
        pmax = q_base07.max(dim=-1, keepdim=True).values
        qm = torch.where(q_base07 >= mp * pmax, q_base07, torch.full_like(q_base07, 1e-7))
        qm = qm / qm.sum(dim=-1, keepdim=True)
        kl_v = float((p07 * (F.log_softmax(p_all / 0.7, -1) - torch.log(qm.clamp_min(1e-12)))).sum(-1).mean().item())
        res125[f"min_p_{mp}"] = round(kl_v, 5)
    print(f"  [EXP-125 TAIL-DEQUANT T=0.7] KL sweep: {res125}", flush=True)
    out["exp125_tail_dequant"] = res125

    return out


# ===========================================================================
# PART 2: KV GEOMETRY, RoPE BANDS, SWA SHRINKING & LONG-CONTEXT (EXP-127..136)
# ===========================================================================
def run_kv_swa_suite_127_136(model: nn.Module, llm: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n================ PART 2: KV GEOMETRY, RoPE BANDS & SWA (EXP-127..136) ================", flush=True)
    dev = torch.device("cuda:0")
    H128 = get_hadamard(128, dev)
    H64 = get_hadamard(64, dev)
    global_layers = [5, 11, 17, 23]
    n_kv = llm.layers[5].self_attn.k_proj.linear.weight.shape[0] // 128
    out: dict[str, Any] = {}

    m_ora, ora_logits = eval_kv_items(model, tok, None)
    print(f"[KV Oracle BF16] PPL={m_ora['ppl']:.5f}", flush=True)

    # Helper to hook Global K and V outputs (pre-RoPE on k_proj.linear, or post-RoPE on k_proj!)
    def eval_global_kv_hook(k_fn, v_fn=None, hook_linear: bool = True):
        hooks = []
        for li in global_layers:
            k_mod = llm.layers[li].self_attn.k_proj.linear if hook_linear else llm.layers[li].self_attn.k_proj
            v_mod = llm.layers[li].self_attn.v_proj.linear if hook_linear else llm.layers[li].self_attn.v_proj
            if k_fn is not None:
                def _mk_k(l_i: int):
                    def _h(_m, _inp, o):
                        return k_fn(l_i, o)
                    return _h
                hooks.append(k_mod.register_forward_hook(_mk_k(li)))
            if v_fn is not None:
                def _mk_v(l_i: int):
                    def _h(_m, _inp, o):
                        return v_fn(l_i, o)
                    return _h
                hooks.append(v_mod.register_forward_hook(_mk_v(li)))
        try:
            m, _ = eval_kv_items(model, tok, ora_logits)
        finally:
            for h in hooks:
                h.remove()
        return m

    # Baseline Uniform 2.0b WHT128 (S=16 BF16 sinks) on k_proj.linear (3D B,T,C) vs k_proj (4D B,H,T,D!)
    def uni_q(bits: float, sink_s: int = 16):
        def _f(_li, o):
            if o.dim() == 4 and o.shape[1] == n_kv:
                # Shape is (B, n_kv, T, 128) -> transpose to (B, T, n_kv, 128)
                x = o.transpose(1, 2).clone()
                if x.shape[1] > sink_s:
                    x[:, sink_s:] = quant_vec_wht(x[:, sink_s:], H128, bits)
                return x.transpose(1, 2)
            os_o = o.shape
            B, T = os_o[0], os_o[1]
            x = o.reshape(B, T, n_kv, 128).clone()
            if T > sink_s:
                x[:, sink_s:] = quant_vec_wht(x[:, sink_s:], H128, bits)
            return x.reshape(os_o)
        return _f

    m_u2_pre = eval_global_kv_hook(uni_q(2.0, 16), uni_q(2.0, 16), hook_linear=True)
    m_u2_post = eval_global_kv_hook(uni_q(2.0, 16), uni_q(2.0, 16), hook_linear=False)
    print(f"  [EXP-136 Pre vs Post RoPE/Conv] Pre-linear 2b KL={m_u2_pre['kl']:.6f} (Needle {m_u2_pre['needle_kl']:.5f}) | Post-k_proj 2b KL={m_u2_post['kl']:.6f} (Needle {m_u2_post['needle_kl']:.5f})", flush=True)
    out["exp136_pre_vs_post"] = {"pre_linear_2b": m_u2_pre, "post_kproj_2b": m_u2_post}

    # --- EXP-127: RoPE Frequency-Band Split KV Quantization (3b hi / 1.5b lo vs 1.5b hi / 3b lo vs uniform 2.0b!) ---
    print("\n--- EXP-127: RoPE Frequency-Band Split KV Quantization ---", flush=True)
    res127 = {}
    for tag, b_hi, b_lo in (("hi3.0_lo1.5", 3.0, 1.5), ("hi1.5_lo3.0", 1.5, 3.0)):
        def _k_band(_li, o, bh=b_hi, bl=b_lo):
            os_o = o.shape
            B, T = os_o[0], os_o[1]
            x = o.reshape(B, T, n_kv, 128).clone()
            if T > 16:
                hi = torch.cat([x[:, 16:, :, 0:32], x[:, 16:, :, 64:96]], dim=-1)
                lo = torch.cat([x[:, 16:, :, 32:64], x[:, 16:, :, 96:128]], dim=-1)
                hi_q = quant_vec_wht(hi, H64, bh)
                lo_q = quant_vec_wht(lo, H64, bl)
                x[:, 16:, :, 0:32], x[:, 16:, :, 64:96] = hi_q[..., :32], hi_q[..., 32:]
                x[:, 16:, :, 32:64], x[:, 16:, :, 96:128] = lo_q[..., :32], lo_q[..., 32:]
            return x.reshape(os_o)
        m = eval_global_kv_hook(_k_band, uni_q(2.0, 16), hook_linear=True)
        res127[tag] = m
        print(f"  {tag:14s} | KL={m['kl']:.6f} (uni {m_u2_pre['kl']:.6f}) | NeedleKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp127_rope_band_kv"] = res127

    # --- EXP-128: Outlier-Channel Isolated Key Quantization (Top-4 FP16 + 124ch 1.5b WHT128 = 1.75b total!) ---
    print("\n--- EXP-128: Outlier-Channel Isolated Key Quantization (1.75b total) ---", flush=True)
    def _k_outlier(_li, o):
        os_o = o.shape
        B, T = os_o[0], os_o[1]
        x = o.reshape(B, T, n_kv, 128).clone()
        if T > 16:
            body = x[:, 16:].float()
            # Top-4 max-std channels per head
            stds = body.std(dim=1)  # (B, n_kv, 128)
            top4 = torch.topk(stds, k=4, dim=-1).indices  # (B, n_kv, 4)
            saved_out = torch.gather(body, -1, top4.unsqueeze(1).expand(-1, T - 16, -1, -1))
            zeroed = body.clone()
            zeroed.scatter_(-1, top4.unsqueeze(1).expand(-1, T - 16, -1, -1), 0.0)
            q_body = quant_vec_wht(zeroed, H128, 1.5).float()
            q_body.scatter_(-1, top4.unsqueeze(1).expand(-1, T - 16, -1, -1), saved_out)
            x[:, 16:] = q_body.to(x.dtype)
        return x.reshape(os_o)
    m128 = eval_global_kv_hook(_k_outlier, uni_q(2.0, 16), hook_linear=True)
    print(f"  Outlier-4 FP16 + 1.5b WHT (1.75b K) | KL={m128['kl']:.6f} (uni2b {m_u2_pre['kl']:.6f}) | NeedleKL={m128['needle_kl']:.5f} ({m128['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp128_outlier_key"] = m128

    # --- EXP-131: Minimal BF16 Sink-Window Sweep (S in {0, 2, 4, 8, 16, 32, 64}) ---
    print("\n--- EXP-131: Minimal BF16 Sink-Window Sweep (S = 0..64) ---", flush=True)
    res131 = {}
    for s_val in (0, 2, 4, 8, 16, 32, 64):
        m = eval_global_kv_hook(uni_q(2.0, s_val), uni_q(2.0, s_val), hook_linear=True)
        res131[f"S={s_val}"] = m
        print(f"  S={s_val:2d} | KL={m['kl']:.6f} | Top1={m['top1_pct']:6.2f}% | NeedleKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp131_min_sink"] = res131

    # --- EXP-132: Value-Norm Guided Page-Level KV Bit Demotion (P=32, 40% 1b / 30% 2b / 30% 3b = 1.9b) ---
    print("\n--- EXP-132: Value-Norm Guided Page-Level KV Bit Demotion ---", flush=True)
    def _v_norm_tier(_li, o):
        os_o = o.shape
        B, T = os_o[0], os_o[1]
        x = o.reshape(B, T, n_kv, 128).clone()
        if T <= 48:
            return x.reshape(os_o)
        body = x[:, 16:]
        n_p = body.shape[1] // 32
        if n_p < 3:
            return x.reshape(os_o)
        pages = body[:, : n_p * 32].reshape(B, n_p, 32, n_kv, 128).clone()
        p_norms = pages.float().norm(dim=-1).mean(dim=(0, 2, 3))  # (n_p,)
        q40 = torch.quantile(p_norms, 0.40)
        q70 = torch.quantile(p_norms, 0.70)
        for pi in range(n_p):
            b_p = 1.0 if p_norms[pi] <= q40 else (3.0 if p_norms[pi] >= q70 else 2.0)
            pages[:, pi] = quant_vec_wht(pages[:, pi], H128, b_p)
        x[:, 16 : 16 + n_p * 32] = pages.reshape(B, n_p * 32, n_kv, 128)
        return x.reshape(os_o)
    m132 = eval_global_kv_hook(uni_q(2.0, 16), _v_norm_tier, hook_linear=True)
    print(f"  V-Norm Page Tier (1.90b V) | KL={m132['kl']:.6f} (uni2b {m_u2_pre['kl']:.6f}) | NeedleKL={m132['needle_kl']:.5f} ({m132['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp132_vnorm_tier"] = m132

    # --- EXP-134: Long-Context Attention Logit Sharpening Under 2b KV Quant ---
    print("\n--- EXP-134: Attention Logit Sharpening Under 2b KV Quant ---", flush=True)
    res134 = {}
    for beta in (-0.05, 0.03, 0.06, 0.10):
        # Multiply Q by (1 + beta) on Global layers = exact softmax_scale sharpening!
        hooks = []
        for li in global_layers:
            def _mk_qs(sc: float):
                def _h(_m, _inp, o):
                    return o * sc
                return _h
            hooks.append(llm.layers[li].self_attn.q_proj.register_forward_hook(_mk_qs(1.0 + beta)))
            hooks.append(llm.layers[li].self_attn.k_proj.linear.register_forward_hook(lambda _m, _i, o, fn=uni_q(2.0, 16): fn(0, o)))
            hooks.append(llm.layers[li].self_attn.v_proj.linear.register_forward_hook(lambda _m, _i, o, fn=uni_q(2.0, 16): fn(0, o)))
        m = eval_kv_items(model, tok, ora_logits)[0]
        for h in hooks:
            h.remove()
        res134[f"beta={beta:+.2f}"] = m
        print(f"  beta={beta:+.2f} | KL={m['kl']:.6f} (base {m_u2_pre['kl']:.6f}) | NeedleKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp134_attn_sharpen"] = res134

    # --- EXP-129: Interior SWA Window Shrinking (W=256/512 vs 1024 on Interior SWA L6..16!) ---
    print("\n--- EXP-129: Interior SWA Window Shrinking (W=256/512) ---", flush=True)
    res129 = {}
    # Check if layers have sliding_window attr or mask hook
    sw_layers = [li for li in range(6, 17) if li not in global_layers and hasattr(llm.layers[li].self_attn, "sliding_window")]
    if sw_layers:
        orig_sw = {li: llm.layers[li].self_attn.sliding_window for li in sw_layers}
        for w_new in (512, 256, 128):
            for li in sw_layers:
                llm.layers[li].self_attn.sliding_window = w_new
            m = eval_kv_items(model, tok, ora_logits)[0]
            res129[f"W={w_new}"] = m
            print(f"  Interior SWA W={w_new:3d} | KL={m['kl']:.6f} | PPL={m['ppl']:.5f} | NeedleKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%)", flush=True)
        for li, ow in orig_sw.items():
            llm.layers[li].self_attn.sliding_window = ow
    else:
        # Fallback: inspect attention_mask in pre-hook on interior SWA self_attn!
        for w_new in (512, 256, 128):
            hooks = []
            for li in range(6, 17):
                if li in global_layers:
                    continue
                def _mk_sw(wn: int):
                    def _pre(_m, args, kwargs):
                        am = kwargs.get("attention_mask", None)
                        if isinstance(am, torch.Tensor) and am.dim() == 4:
                            T = am.shape[-1]
                            idx = torch.arange(T, device=am.device)
                            dist = idx.unsqueeze(1) - idx.unsqueeze(0)
                            sw_m = (dist >= wn) & (dist >= 0)
                            am2 = am.clone()
                            am2[:, :, sw_m] = torch.finfo(am.dtype).min
                            kwargs["attention_mask"] = am2
                        return args, kwargs
                    return _pre
                hooks.append(llm.layers[li].self_attn.register_forward_pre_hook(_mk_sw(w_new), with_kwargs=True))
            m = eval_kv_items(model, tok, ora_logits)[0]
            for h in hooks:
                h.remove()
            res129[f"W={w_new}"] = m
            print(f"  Interior SWA W={w_new:3d} (mask) | KL={m['kl']:.6f} | PPL={m['ppl']:.5f} | NeedleKL={m['needle_kl']:.5f} ({m['needle_top1_pct']:5.1f}%)", flush=True)
    out["exp129_swa_shrink"] = res129

    # --- EXP-130 (Dyn Query-Entropy Sparse Pages), EXP-133 (Cross-Layer K Residual R^2), EXP-135 (Sink-Parked Heads) ---
    print("\n--- EXP-130 (Dyn Page Budget), EXP-133 (Cross-L Key R^2) & EXP-135 (Sink-Parked Heads) ---", flush=True)
    q_cap, k_cap = {}, {}
    hooks = []
    for li in global_layers:
        hooks.append(llm.layers[li].self_attn.q_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: q_cap.__setitem__(l, o.detach())))
        hooks.append(llm.layers[li].self_attn.k_proj.linear.register_forward_hook(lambda _m, _i, o, l=li: k_cap.__setitem__(l, o.detach())))
    p_n = tok.encode(NEEDLE_2HOP[1] + NEEDLE_2HOP[2], add_special_tokens=True)
    with torch.no_grad():
        model(input_ids=torch.tensor([p_n], device=dev), use_cache=False)
    for h in hooks:
        h.remove()

    # EXP-133: Cross-layer Global Key linear R^2 (K_{g+1} explained by orthogonal Procrustes R @ K_g)
    r2_pairs = {}
    for g1, g2 in zip(global_layers[:-1], global_layers[1:]):
        K1 = k_cap[g1][0].float().reshape(-1, n_kv, 128)
        K2 = k_cap[g2][0].float().reshape(-1, n_kv, 128)
        r2s = []
        for hi in range(n_kv):
            X, Y = K1[:, hi], K2[:, hi]
            U, _, Vh = torch.linalg.svd(X.T @ Y, full_matrices=False)
            R = U @ Vh
            pred = X @ R
            r2 = 1.0 - float((Y - pred).pow(2).sum().item() / Y.pow(2).sum().clamp_min(1e-8).item())
            r2s.append(r2)
        r2_pairs[f"L{g1}->L{g2}"] = round(sum(r2s) / len(r2s), 4)
    print(f"  [EXP-133 Cross-L Key Procrustes R^2] {r2_pairs}", flush=True)
    out["exp133_cross_layer_key_r2"] = r2_pairs

    # EXP-130 (Dynamic cumulative-mass page budget) & EXP-135 (Sink-parked Q-head fraction a_{h,0} > 0.90)
    dyn_pages_98, dyn_pages_95, total_q_heads, sink_parked_90, sink_parked_95 = [], [], 0, 0, 0
    T_len = len(p_n)
    n_pg = T_len // 32
    for li in global_layers:
        Q = q_cap[li][0, -32:].float().view(32, -1, 128)  # last 32 decode queries
        K = k_cap[li][0, : n_pg * 32].float().view(n_pg * 32, n_kv, 128)
        Hq = Q.shape[1]
        rep = Hq // n_kv
        K_e = K.repeat_interleave(rep, dim=1)
        # Attention logits (32_q, Hq, T)
        att = torch.einsum("qhd,thd->qht", Q, K_e) / math.sqrt(128.0)
        probs = F.softmax(att, dim=-1)
        # EXP-135: Sink mass on first 4 tokens!
        sink_m = probs[..., :4].sum(dim=-1)  # (32, Hq)
        total_q_heads += int(sink_m.numel())
        sink_parked_90 += int((sink_m > 0.90).sum().item())
        sink_parked_95 += int((sink_m > 0.95).sum().item())

        # EXP-130: Per-KV-head page cumulative mass (32_q, n_kv, n_pg)
        p_mass = probs.view(32, n_kv, rep, n_pg, 32).mean(dim=2).sum(dim=-1)
        p_sorted = torch.sort(p_mass, dim=-1, descending=True).values
        csum = torch.cumsum(p_sorted, dim=-1)
        k98 = (csum < 0.98).sum(dim=-1) + 1
        k95 = (csum < 0.95).sum(dim=-1) + 1
        dyn_pages_98.append(float(k98.float().mean().item()))
        dyn_pages_95.append(float(k95.float().mean().item()))

    r130 = {
        "total_pages_32": n_pg,
        "mean_pages_98mass": round(sum(dyn_pages_98) / len(dyn_pages_98), 1),
        "mean_pages_95mass": round(sum(dyn_pages_95) / len(dyn_pages_95), 1),
        "page_cut_at_95mass_pct": round((1.0 - (sum(dyn_pages_95) / len(dyn_pages_95)) / max(1, n_pg)) * 100.0, 1),
    }
    r135 = {
        "q_heads_sink_gt90_pct": round(sink_parked_90 / max(1, total_q_heads) * 100.0, 1),
        "q_heads_sink_gt95_pct": round(sink_parked_95 / max(1, total_q_heads) * 100.0, 1),
    }
    print(f"  [EXP-130 Dyn Page Budget] Total={n_pg} pages -> 98% mass={r130['mean_pages_98mass']} | 95% mass={r130['mean_pages_95mass']} (-{r130['page_cut_at_95mass_pct']}% pages!)", flush=True)
    print(f"  [EXP-135 Sink-Parked Heads] Q-heads >90% on first-4 sinks={r135['q_heads_sink_gt90_pct']}% | >95%={r135['q_heads_sink_gt95_pct']}%", flush=True)
    out["exp130_dyn_page_budget"] = r130
    out["exp135_sink_parked_heads"] = r135

    return out


def main() -> int:
    tok, model, llm = load_mini("thinkingmachines/Inkling-2-Mini")
    r_spec = run_spec_suite_117_126(model, llm, tok)
    r_kv = run_kv_swa_suite_127_136(model, llm, tok)
    with open("/tmp/blitz50_suiteB.json", "w", encoding="utf-8") as f:
        json.dump({"spec_117_126": r_spec, "kv_swa_127_136": r_kv}, f, indent=2)
    print("\n[SUITE B DONE] Saved /tmp/blitz50_suiteB.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
