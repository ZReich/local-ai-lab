#!/usr/bin/env python3
"""
Day-0 Real-Weights GPU Kill-Tests on Qwen/Qwen4-35B-A3B-FP8 (Blackwell sm_120, 300 W):
  1. EXP-054 (4-Tier Asymmetric Dense-FP8 Quantization):
     Verifies firsthand how much of active decode weight traffic in official
     Qwen4-35B-A3B-FP8 is stuck in BF16 dense projections, then quantizes large
     dense layers (GDN qkv/z/out, QSA q/k/v/o, shared_expert, HC, +/- lm_head)
     to real FP8 E4M3 (per-row / block-128) while keeping routers, QSA indexer,
     GDN scalars, and PLE dense in BF16. Measures real PPL, KL, Top-1, and byte cut!
  2. EXP-061b (Real 30-Layer Gated DeltaNet State Precision Sweep):
     Hooks ALL 30 real Qwen4ExpTextGatedDeltaNet recurrent states during real
     step-by-step & chunk-K=6 cached decode on Math + Code + Needle prompts,
     comparing FP32 vs BF16 vs FP8 E4M3 vs Naive INT6 vs Native INT8 (K=1 & K=6,
     with & without Layer-0 FP32 protection).

Runs cleanly on 1x 96 GiB RTX PRO 6000 Blackwell (sm_120) with PLE kept on CPU RAM
or 2x RTX PRO 6000 (192 GiB). Zero private IPs or hardcoded paths.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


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
        "needle_1k",
        "\n".join(
            [f"Telemetry #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 35)]
            + ["CRITICAL RECORD: The exact secret passkey is QWEN4-KEY-88412-ZULU. Quote verbatim."]
            + [f"Telemetry #{i:04d}: bus 12.{i%9}V temp 4{i%8}C crc 0x{(i*7919)&0xFFFF:04X}." for i in range(35, 70)]
        )
        + "\nQuestion: What is the exact secret passkey?\nAnswer:",
        " The exact secret passkey is QWEN4-KEY-88412-ZULU.",
    ),
]


def load_qwen4(model_id: str) -> tuple[Any, nn.Module]:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    n_gpus = torch.cuda.device_count()
    print(f"[GPU] {n_gpus}x {torch.cuda.get_device_name(0)}", flush=True)

    # Explicit balanced 2-GPU device_map: layers.1 holds the 20.48B PLE table (~47 GiB),
    # so place layers 0..9 on GPU 0 (~58 GiB) and layers 10..39 + lm_head on GPU 1 (~32 GiB).
    if n_gpus >= 2:
        dmap: dict[str, Any] = {
            "model.visual": "cpu",
            "model.language_model.embed_tokens": 0,
            "model.language_model.rotary_emb": 0,
            "model.language_model.hyper_connection_mixer": 1,
            "lm_head": 1,
        }
        for i in range(10):
            dmap[f"model.language_model.layers.{i}"] = 0
        for i in range(10, 40):
            dmap[f"model.language_model.layers.{i}"] = 1
        kw = dict(device_map=dmap, low_cpu_mem_usage=True, trust_remote_code=True)
    else:
        max_mem = {0: "84GiB", "cpu": "128GiB"}
        kw = dict(device_map="auto", max_memory=max_mem, low_cpu_mem_usage=True, trust_remote_code=True)
    model = None
    last_err = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM):
        try:
            model = cls.from_pretrained(model_id, dtype="auto", **kw)
            print(f"[Load] {model_id} via {cls.__name__}", flush=True)
            break
        except Exception as e:
            last_err = e
    if model is None:
        raise RuntimeError(f"Failed to load {model_id}: {last_err}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def get_input_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        if p.device.type == "cuda":
            return p.device
    return torch.device("cuda:0")


def nvfp4_e2m1_block16_roundtrip(w: torch.Tensor) -> torch.Tensor:
    """Real Blackwell NVFP4 E2M1 block-16 with FP8 E4M3 micro-scales (arXiv:2609.04098 / EXP-072a)."""
    orig_dtype = w.dtype
    orig_shape = w.shape
    wf = w.float()
    flat = wf.reshape(-1)
    n = flat.numel()
    gs = 16
    pad = (gs - (n % gs)) % gs
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, gs)
    # Global tensor scale + per-16 FP8 E4M3 block scale (matching Blackwell NVFP4 format)
    global_amax = g.abs().amax().clamp_min(1e-8)
    global_scale = global_amax / (6.0 * 448.0)  # keeps block scales inside E4M3 range
    block_amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    raw_bscale = (block_amax / (6.0 * global_scale)).clamp(1e-4, 448.0)
    bscale_fp8 = raw_bscale.to(torch.float8_e4m3fn).float() * global_scale
    normed = (g / bscale_fp8.clamp_min(1e-12)).clamp(-6.0, 6.0)
    # Exact E2M1 codebook: +/- {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    codebook = torch.tensor(
        [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=w.device,
        dtype=torch.float32,
    )
    idx = (normed.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
    dq = (codebook[idx] * bscale_fp8).reshape(-1)
    if pad:
        dq = dq[:n]
    return dq.view(orig_shape).to(orig_dtype)


def fp8_block128_roundtrip(w: torch.Tensor) -> torch.Tensor:
    """Real Blackwell FP8 E4M3 block-128 (or per-row if <128) fake-quant roundtrip."""
    orig_dtype = w.dtype
    orig_shape = w.shape
    wf = w.float()
    flat = wf.reshape(-1)
    n = flat.numel()
    gs = 128
    pad = (gs - (n % gs)) % gs
    if pad:
        flat = F.pad(flat, (0, pad))
    g = flat.view(-1, gs)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = 448.0 / amax
    q = (g * scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    dq = (q.float() / scale).reshape(-1)
    if pad:
        dq = dq[:n]
    return dq.view(orig_shape).to(orig_dtype)


def eval_prefill_metrics(
    model: nn.Module,
    tok: Any,
    oracle_logits: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    dev = get_input_device(model)
    out_logits: dict[str, torch.Tensor] = {}
    nll_sum, tok_cnt = 0.0, 0
    kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
    needle_kl = 0.0

    with torch.no_grad():
        for name, prompt, cont in EVAL_ITEMS:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            full_ids = tok.encode(prompt + cont, add_special_tokens=True)
            inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=inp, use_cache=False).logits[0].float()
            start = max(1, len(p_ids))
            pred = logits[start - 1 : -1]
            tgt = inp[0, start:].to(pred.device)
            nll_sum += float(F.cross_entropy(pred, tgt, reduction="sum").item())
            tok_cnt += int(tgt.numel())

            if oracle_logits is None:
                out_logits[name] = pred.cpu()
            else:
                ref = oracle_logits[name].to(pred.device)
                p_ref = F.softmax(ref, dim=-1)
                kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                top1_ok += int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                kl_cnt += int(kl.numel())
                if name == "needle_1k":
                    needle_kl = float(kl.mean().item())

    return (
        {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if oracle_logits is not None else 0.0,
            "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if oracle_logits is not None else 100.0,
            "needle_kl": round(needle_kl, 6),
        },
        out_logits,
    )


# ---------------------------------------------------------------------------
# TEST 1: EXP-054 — Audit BF16 Dense Wall & Test 4-Tier Asymmetric Dense-FP8
# ---------------------------------------------------------------------------

def run_exp054_dense_fp8(model: nn.Module, tok: Any, oracle_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ TEST 1: EXP-054 (REAL QWEN4-35B-A3B DENSE-FP8) ================", flush=True)
    # 1. Full parameter dtype census (includes FP8 experts + BF16 dense + PLE)
    dtype_bytes = {}
    for _, p in model.named_parameters():
        k = str(p.dtype)
        dtype_bytes[k] = dtype_bytes.get(k, 0) + p.numel() * p.element_size()

    bf16_dense_targets = []
    lm_head_targets = []
    protected_keywords = (
        "router", "mlp.gate", "shared_expert_gate", "indexer", "index_",
        "in_proj_a", "in_proj_b", "conv1d", "norm", "embed_tokens", "ple", "visual", "mtp", "experts",
    )
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        w = mod.weight
        if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            continue
        lname = name.lower()
        if "lm_head" in lname:
            lm_head_targets.append((name, mod))
            continue
        if any(pk in lname for pk in protected_keywords):
            continue
        if w.numel() >= 65536:  # Large dense linear projections only (GDN, QSA, shared_expert, HC)
            bf16_dense_targets.append((name, mod))

    dense_params = sum(m.weight.numel() for _, m in bf16_dense_targets)
    lm_params = sum(m.weight.numel() for _, m in lm_head_targets)
    print(f"[EXP-054] Full model parameter dtype census: { {k: round(v/1e9, 2) for k, v in dtype_bytes.items()} } GB", flush=True)
    sample_names = [n for n, _ in bf16_dense_targets[:6]]
    print(f"[EXP-054] Sample target BF16 dense layers: {sample_names}", flush=True)
    print(
        f"[EXP-054] Found {len(bf16_dense_targets)} large BF16 dense projections ({dense_params/1e9:.3f} B params -> "
        f"cuts {dense_params/1e9:.3f} GB/tok BF16->FP8!) + lm_head ({lm_params/1e9:.3f} B)",
        flush=True,
    )

    # Save originals on CPU, test Arm A (Dense FP8, lm_head BF16) and Arm B (Dense FP8 + lm_head FP8)
    saved_dense = {n: m.weight.data.cpu().clone() for n, m in bf16_dense_targets}
    saved_lm = {n: m.weight.data.cpu().clone() for n, m in lm_head_targets}

    try:
        for n, m in bf16_dense_targets:
            m.weight.data.copy_(fp8_block128_roundtrip(m.weight.data))
        m_arm_a, _ = eval_prefill_metrics(model, tok, oracle_logits)
        print(
            f"  Arm A (Dense-FP8, lm_head=BF16) : PPL={m_arm_a['ppl']:.5f} | KL={m_arm_a['kl']:.6f} "
            f"| Top1={m_arm_a['top1_pct']:.2f}% | NeedleKL={m_arm_a['needle_kl']:.6f}",
            flush=True,
        )

        for n, m in lm_head_targets:
            m.weight.data.copy_(fp8_block128_roundtrip(m.weight.data))
        m_arm_b, _ = eval_prefill_metrics(model, tok, oracle_logits)
        print(
            f"  Arm B (Dense-FP8 + lm_head=FP8) : PPL={m_arm_b['ppl']:.5f} | KL={m_arm_b['kl']:.6f} "
            f"| Top1={m_arm_b['top1_pct']:.2f}% | NeedleKL={m_arm_b['needle_kl']:.6f}",
            flush=True,
        )

        # Restore lm_head to BF16, then test EXP-072a (arXiv:2609.04098): ALL 30 GDN linear projections -> NVFP4 E2M1 block-16!
        for n, m in lm_head_targets:
            m.weight.data.copy_(saved_lm[n].to(m.weight.device))
        gdn_targets = [
            (n, m)
            for n, m in bf16_dense_targets
            if any(tag in n.lower() for tag in ("linear_attn", "in_proj_qkv", "in_proj_z", "gdn"))
            or ("out_proj" in n.lower() and "self_attn" not in n.lower())
        ]
        gdn_params = sum(m.weight.numel() for _, m in gdn_targets)
        for n, m in gdn_targets:
            m.weight.data.copy_(nvfp4_e2m1_block16_roundtrip(saved_dense[n].to(m.weight.device)))
        m_arm_c, _ = eval_prefill_metrics(model, tok, oracle_logits)
        print(
            f"  Arm C (EXP-072a GDN-NVFP4 + rest Dense-FP8, {len(gdn_targets)} GDN projs, {gdn_params/1e9:.3f}B): "
            f"PPL={m_arm_c['ppl']:.5f} | KL={m_arm_c['kl']:.6f} | Top1={m_arm_c['top1_pct']:.2f}% | NeedleKL={m_arm_c['needle_kl']:.6f}",
            flush=True,
        )
    finally:
        for n, m in bf16_dense_targets:
            m.weight.data.copy_(saved_dense[n].to(m.weight.device))
        for n, m in lm_head_targets:
            m.weight.data.copy_(saved_lm[n].to(m.weight.device))
        del saved_dense, saved_lm
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "n_dense_layers": len(bf16_dense_targets),
        "dense_params_B": round(dense_params / 1e9, 3),
        "lm_head_params_B": round(lm_params / 1e9, 3),
        "n_gdn_nvfp4_layers": len(gdn_targets),
        "gdn_nvfp4_params_B": round(gdn_params / 1e9, 3),
        "arm_a_lm_bf16": m_arm_a,
        "arm_b_lm_fp8": m_arm_b,
        "arm_c_exp072a_gdn_nvfp4": m_arm_c,
    }


# ---------------------------------------------------------------------------
# TEST 2: EXP-061b — Real 30-Layer Gated DeltaNet State Quantization Sweep
# ---------------------------------------------------------------------------

def quantize_gdn_state(state: torch.Tensor, policy: str, layer_idx: int) -> torch.Tensor:
    if policy == "fp32":
        return state
    if policy.endswith("_l0fp32") and layer_idx == 0:
        return state
    base_pol = policy.replace("_l0fp32", "")
    sf = state.float()
    if base_pol == "bf16":
        return sf.to(torch.bfloat16).to(state.dtype)
    if base_pol == "fp8":
        amax = sf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = 448.0 / amax
        q = (sf * sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return (q.float() / sc).to(state.dtype)
    if base_pol == "int8":
        amax = sf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = amax / 127.0
        q = torch.round(sf / sc).clamp(-127.0, 127.0)
        return (q * sc).to(state.dtype)
    if base_pol == "int10":
        amax = sf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = amax / 511.0
        q = torch.round(sf / sc).clamp(-511.0, 511.0)
        return (q * sc).to(state.dtype)
    if base_pol == "int6":
        amax = sf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        sc = amax / 31.0
        q = torch.round(sf / sc).clamp(-31.0, 31.0)
        return (q * sc).to(state.dtype)
    raise ValueError(policy)


def run_exp061b_real_gdn_sweep(model: nn.Module, tok: Any) -> dict[str, Any]:
    print("\n================ TEST 2: EXP-061b (REAL 30-LAYER QWEN4 GDN STATE SWEEP) ================", flush=True)
    dev = get_input_device(model)
    # Test on the 1k needle prompt + math prompt via step-by-step / chunk-K cached decode so GDN state is actually written & read!
    test_items = [EVAL_ITEMS[0], EVAL_ITEMS[2], EVAL_ITEMS[4]]  # math, code, needle_1k

    def apply_gdn_quant(past: Any, policy: str, seen_info: list[bool]) -> int:
        n_q = 0
        if past is None:
            return 0
        # Transformers v5 DynamicCache stores per-layer cache objects in past.layers
        layers = getattr(past, "layers", None)
        if layers is not None:
            for li, layer in enumerate(layers):
                rstates = getattr(layer, "recurrent_states", None)
                if rstates is not None and len(rstates) > 0 and rstates[0] is not None:
                    if not seen_info[0]:
                        print(
                            f"[EXP-061b] Hooked live DynamicCache GDN layer {li}: "
                            f"shape={tuple(rstates[0].shape)} dtype={rstates[0].dtype}",
                            flush=True,
                        )
                        seen_info[0] = True
                    rstates[0] = quantize_gdn_state(rstates[0], policy, li)
                    n_q += 1
        elif hasattr(past, "recurrent_states"):
            for li, st in enumerate(past.recurrent_states):
                if st is not None:
                    past.recurrent_states[li] = quantize_gdn_state(st, policy, li)
                    n_q += 1
        return n_q

    seen_info = [False]

    def run_cached_decode(policy: str, chunk_k: int, ref_logits: dict[str, torch.Tensor] | None = None):
        nll_sum, tok_cnt = 0.0, 0
        kl_sum, top1_ok, kl_cnt = 0.0, 0, 0
        needle_kl = 0.0
        out_logits: dict[str, torch.Tensor] = {}

        with torch.no_grad():
            for name, prompt, cont in test_items:
                p_ids = tok.encode(prompt, add_special_tokens=True)
                c_ids = tok.encode(cont, add_special_tokens=False)
                # Prefill prompt in chunks of 64 (quantizing recurrent states between chunks!)
                past = None
                for i in range(0, len(p_ids), 64):
                    sub = torch.tensor([p_ids[i : i + 64]], dtype=torch.long, device=dev)
                    out = model(input_ids=sub, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nq = apply_gdn_quant(past, policy, seen_info)
                    if nq == 0:
                        raise RuntimeError("Failed to hook any GDN recurrent states in DynamicCache!")

                # Decode continuation in steps of chunk_k (K=1 autoregressive or K=6 speculative chunk!)
                preds = [out.logits[0, -1:].float()]  # predicts c_ids[0]
                for i in range(0, len(c_ids) - 1, chunk_k):
                    sub = torch.tensor([c_ids[i : min(len(c_ids) - 1, i + chunk_k)]], dtype=torch.long, device=dev)
                    out = model(input_ids=sub, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    apply_gdn_quant(past, policy, seen_info)
                    preds.append(out.logits[0].float())

                pred = torch.cat(preds, dim=0)[: len(c_ids)]
                tgt = torch.tensor(c_ids, dtype=torch.long, device=pred.device)
                nll_sum += float(F.cross_entropy(pred, tgt, reduction="sum").item())
                tok_cnt += int(tgt.numel())

                if ref_logits is None:
                    out_logits[name] = pred.cpu()
                else:
                    ref = ref_logits[name].to(pred.device)
                    p_ref = F.softmax(ref, dim=-1)
                    kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                    kl_sum += float(kl.sum().item())
                    top1_ok += int((pred.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                    kl_cnt += int(kl.numel())
                    if name == "needle_1k":
                        needle_kl = float(kl.mean().item())
                del past
                torch.cuda.empty_cache()

        return (
            {
                "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
                "kl": round(kl_sum / max(1, kl_cnt), 6) if ref_logits is not None else 0.0,
                "top1_pct": round(top1_ok / max(1, kl_cnt) * 100.0, 2) if ref_logits is not None else 100.0,
                "needle_kl": round(needle_kl, 6),
            },
            out_logits,
        )

    m_fp32, ref_k1 = run_cached_decode("fp32", chunk_k=1, ref_logits=None)
    print(f"  FP32 Ref (K=1, 2048 KB/L)          : PPL={m_fp32['ppl']:.5f}", flush=True)

    results = {"fp32_k1": m_fp32}
    configs = [
        ("bf16", 1, "BF16 (K=1, 1024 KB/L)"),
        ("fp8", 1, "FP8 E4M3 (K=1, 520 KB/L)"),
        ("int6", 1, "Naive INT6 (K=1, 392 KB/L)"),
        ("int8", 1, "Plain INT8 (K=1, 520 KB/L)"),
        ("int8_l0fp32", 1, "L0-FP32 + 29L INT8 (K=1, 520 KB/L)"),
        ("int8", 6, "Chunk K=6 Native INT8 (520 KB/L)"),
        ("int10", 1, "Plain INT10 (K=1, 648 KB/L)"),
    ]
    for pol, ck, label in configs:
        m, _ = run_cached_decode(pol, chunk_k=ck, ref_logits=ref_k1)
        results[f"{pol}_k{ck}"] = m
        print(
            f"  {label:35s}: PPL={m['ppl']:.5f} | KL={m['kl']:.6f} | Top1={m['top1_pct']:6.2f}% | NeedleKL={m['needle_kl']:.6f}",
            flush=True,
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--json-out", default="/tmp/exp054_061_qwen4_results.json")
    args = ap.parse_args()

    tok, model = load_qwen4(args.model)
    m_ora, ora_logits = eval_prefill_metrics(model, tok, None)
    print(f"[Official Qwen4-35B-A3B-FP8 Oracle] PPL={m_ora['ppl']:.5f}", flush=True)

    r54 = run_exp054_dense_fp8(model, tok, ora_logits)
    r61b = run_exp061b_real_gdn_sweep(model, tok)

    out = {"oracle": m_ora, "exp054_dense_fp8": r54, "exp061b_real_gdn": r61b}
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
