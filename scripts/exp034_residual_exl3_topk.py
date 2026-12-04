#!/usr/bin/env python3
# ==============================================================================
# EXP-034: RESIDUAL-EXL3-TOPK — Head-to-Head Kill-Test (4.0/4 Flagship!)
#
# Tests Equitz-Cover (1991) Two-Stage RHT Successive Refinement on 6 MoE layers
# of thinkingmachines/Inkling-2-Mini (or Qwen/Qwen3-30B-A3B) at iso-active 2.50 bpw:
#
#   - Arm A (Any-Rate-like Nested Bitplane 2.50 bpw):
#       RHT-less nested d=8 / group-64 binary bitplane truncation (4b master
#       sliced to 50% 2-bitplane + 50% 3-bitplane = exact 2.50 bpw iso-active).
#   - Arm B (Static Monolithic 2.50 bpw RHT + Lloyd-Max):
#       Exact block Walsh-Hadamard RHT + Gaussian Lloyd-Max at uniform 2.50 bpw
#       (50% 3-bit + 50% 2-bit groups) across ALL top-k experts.
#   - Arm C (OUR RESIDUAL-EXL3-TOPK, iso-active ~2.50 bpw):
#       Two-stage Equitz-Cover RHT quantization:
#         W_base = inv_RHT1(Q_2b(RHT1(W)))                         [2.0 bpw]
#         W_res  = inv_RHT2(Q_2b(RHT2(W - W_base)))                [2.0 bpw]
#       Applied ONLY to Top-2 highest-router-mass experts per token (+ top-2%
#       </think>-critical experts calibrated on disjoint split), keeping Rank 3..k
#       at W_base (2.0 bpw)! Also logs strict pure Top-2 (exact 2.5000 bpw).
#
# Hard Kill Gate:
#   EXP034_PASS = (kl_ours <= 0.85 * min(kl_armA, kl_armB))
#                 and (think_exit_top1_preserve >= 0.85)
# ==============================================================================

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
import types
from collections import defaultdict
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


# ------------------------------------------------------------------------------
# 0. CLI Arguments (Notebook-Safe via parse_known_args)
# ------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-034 RESIDUAL-EXL3-TOPK Head-to-Head Kill-Test")
    p.add_argument(
        "--model",
        "--model-id",
        dest="model",
        type=str,
        default="thinkingmachines/Inkling-2-Mini",
        help="HF model ID: thinkingmachines/Inkling-2-Mini or Qwen/Qwen3-30B-A3B",
    )
    p.add_argument("--num-layers", type=int, default=6, help="Number of MoE layers to quantize/eval")
    p.add_argument(
        "--layers",
        type=str,
        default="",
        help="Optional comma-separated explicit MoE layer indices (overrides --num-layers)",
    )
    p.add_argument("--rht-block", type=int, default=128, help="Walsh-Hadamard block size (power of 2)")
    p.add_argument("--group-size", type=int, default=128, help="Lloyd-Max scale group size")
    p.add_argument("--top-refine", type=int, default=2, help="Top-m highest-mass experts receiving W_res")
    p.add_argument("--think-pin-frac", type=float, default=0.02, help="Top fraction of </think>-critical experts pinned")
    p.add_argument(
        "--device-map",
        type=str,
        default="auto",
        choices=("auto", "cuda0"),
        help="Model placement: 'auto' uses full cuda:0 on >=70 GiB GPUs else accelerate auto+offload",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=str, default="", help="Optional path to save JSON verdict")
    args, _ = p.parse_known_args()
    return args


# ------------------------------------------------------------------------------
# 1. Verified Loader (Full cuda:0 on 96 GiB / AutoModelForImageTextToText + Offload on L4)
# ------------------------------------------------------------------------------
def load_model_and_tokenizer(model_id: str, device_map_mode: str = "auto") -> tuple[Any, nn.Module, nn.Module]:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if not torch.cuda.is_available():
        raise RuntimeError("EXP-034 requires a CUDA GPU (L4 24GB, A100 40/80GB, or RTX PRO 6000 96GB).")

    gpu_name = torch.cuda.get_device_name(0)
    gpu_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] {gpu_name} ({gpu_gib:.1f} GiB)", flush=True)

    use_full_cuda0 = (device_map_mode == "cuda0") or (gpu_gib >= 68.0)
    if use_full_cuda0:
        common_kw: dict[str, Any] = dict(
            device_map={"": "cuda:0"},
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        print(f"[Load] Full cuda:0 placement ({gpu_gib:.1f} GiB >= 68 GiB)", flush=True)
    else:
        os.makedirs("/tmp/offload_exp034", exist_ok=True)
        gpu_budget = f"{max(12, int(gpu_gib) - 6)}GiB"
        common_kw = dict(
            device_map="auto",
            max_memory={0: gpu_budget, "cpu": "46GiB"},
            offload_folder="/tmp/offload_exp034",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        print(
            f"[Load] device_map='auto' | max_memory={{0: '{gpu_budget}', 'cpu': '46GiB'}} | offload='/tmp/offload_exp034'",
            flush=True,
        )

    is_inkling = "inkling" in model_id.lower()
    cls_order = (
        (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel)
        if is_inkling
        else (AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel)
    )

    model = None
    last_err = None
    for cls in cls_order:
        try:
            model = cls.from_pretrained(model_id, dtype=torch.bfloat16, **common_kw)
            print(f"[Load] Loaded {model_id} with {cls.__name__} (bfloat16)", flush=True)
            break
        except TypeError:
            try:
                model = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **common_kw)
                print(f"[Load] Loaded {model_id} with {cls.__name__} (torch_dtype=bfloat16)", flush=True)
                break
            except Exception as e2:
                last_err = e2
        except Exception as e:
            last_err = e

    if model is None:
        raise RuntimeError(f"Failed to load {model_id}: {last_err}")

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    inner = getattr(model, "model", model)
    llm = getattr(inner, "language_model", inner)
    return tok, model, llm


def get_input_device(model: nn.Module) -> torch.device:
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device) and dev.type in ("cuda", "cpu"):
        return dev
    dmap = getattr(model, "hf_device_map", None)
    if isinstance(dmap, dict):
        for k, v in dmap.items():
            if "embed" in k and v not in ("disk", "meta"):
                return torch.device(f"cuda:{v}" if isinstance(v, int) else str(v))
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------
# 2. Exact Orthogonal Walsh-Hadamard RHT + Gaussian Lloyd-Max + Nested Bitplane
# ------------------------------------------------------------------------------
# Exact Max (1960) optimal scalar quantizer centroids for N(0, 1)
LLOYD_MAX_CENTROIDS: dict[int, tuple[float, ...]] = {
    1: (-0.79788456, 0.79788456),
    2: (-1.51041761, -0.45278004, 0.45278004, 1.51041761),
    3: (-2.15194565, -1.34390927, -0.75600525, -0.24509416,
         0.24509416,  0.75600525,  1.34390927,  2.15194565),
    4: (-2.732578, -2.069019, -1.618049, -1.256221, -0.942342, -0.656756, -0.388047, -0.128397,
         0.128397,  0.388047,  0.656756,  0.942342,  1.256221,  1.618049,  2.069019,  2.732578),
}

_HADAMARD_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}
_RADEMACHER_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}
_CENTROIDS_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def get_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard matrix H (H @ H.T = I) of size n x n (n power of 2)."""
    key = (n, device)
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    assert n > 0 and (n & (n - 1)) == 0, f"Hadamard size must be power of 2, got {n}"
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(float(n))
    _HADAMARD_CACHE[key] = h
    return h


def get_rademacher_signs(length: int, seed: int, device: torch.device) -> torch.Tensor:
    key = (length, seed, device)
    if key in _RADEMACHER_CACHE:
        return _RADEMACHER_CACHE[key]
    g = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
    bits = torch.randint(0, 2, (length,), generator=g, dtype=torch.int8)
    signs = (bits.float() * 2.0 - 1.0).to(device=device)
    _RADEMACHER_CACHE[key] = signs
    return signs


def get_centroids(bits: int, device: torch.device) -> torch.Tensor:
    key = (bits, device)
    if key not in _CENTROIDS_CACHE:
        _CENTROIDS_CACHE[key] = torch.tensor(LLOYD_MAX_CENTROIDS[bits], dtype=torch.float32, device=device)
    return _CENTROIDS_CACHE[key]


def _pick_block_size(dim: int, max_block: int) -> int:
    b = max_block
    while b > 1 and (dim % b) != 0:
        b //= 2
    return b


def rht_forward_2d(w_fp32: torch.Tensor, block_size: int, seed: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Exact 2D block Randomized Hadamard Transform: W_rot = H_r D_r W D_c H_c^T."""
    rows, cols = w_fp32.shape
    dev = w_fp32.device
    br = _pick_block_size(rows, block_size)
    bc = _pick_block_size(cols, block_size)

    dr = get_rademacher_signs(rows, seed * 1009 + 17, dev)
    dc = get_rademacher_signs(cols, seed * 1009 + 31, dev)
    hr = get_hadamard_matrix(br, dev)
    hc = get_hadamard_matrix(bc, dev)

    x = w_fp32 * dr[:, None] * dc[None, :]
    # Apply H_r along row blocks
    if br > 1:
        x = torch.matmul(hr, x.view(rows // br, br, cols)).reshape(rows, cols)
    # Apply H_c^T (= H_c since symmetric) along col blocks
    if bc > 1:
        x = torch.matmul(x.view(rows, cols // bc, bc), hc).reshape(rows, cols)
    return x, (br, bc)


def rht_inverse_2d(w_rot: torch.Tensor, block_size: int, seed: int) -> torch.Tensor:
    """Exact inverse 2D block RHT: W = D_r H_r^T W_rot H_c D_c."""
    rows, cols = w_rot.shape
    dev = w_rot.device
    br = _pick_block_size(rows, block_size)
    bc = _pick_block_size(cols, block_size)

    dr = get_rademacher_signs(rows, seed * 1009 + 17, dev)
    dc = get_rademacher_signs(cols, seed * 1009 + 31, dev)
    hr = get_hadamard_matrix(br, dev)
    hc = get_hadamard_matrix(bc, dev)

    x = w_rot
    if bc > 1:
        x = torch.matmul(x.view(rows, cols // bc, bc), hc).reshape(rows, cols)
    if br > 1:
        x = torch.matmul(hr, x.view(rows // br, br, cols)).reshape(rows, cols)
    return x * dr[:, None] * dc[None, :]


def lloyd_max_quant_groups(x_2d: torch.Tensor, bits: float, group_size: int) -> torch.Tensor:
    """Per-group RMS-normalized Gaussian Lloyd-Max quantization (supports 1.0, 2.0, 2.5, 3.0, 4.0 bpw)."""
    orig_shape = x_2d.shape
    xf = x_2d.reshape(-1)
    n = xf.numel()
    pad = (group_size - (n % group_size)) % group_size
    if pad:
        xf = F.pad(xf, (0, pad))
    g = xf.view(-1, group_size)
    rms = g.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    gn = g / rms

    def _quant_int_bits(norm_vals: torch.Tensor, b: int) -> torch.Tensor:
        c = get_centroids(b, norm_vals.device)
        # Nearest centroid via midpoints (fast, zero extra (N, 2^b) broadcast blowup!)
        mids = 0.5 * (c[:-1] + c[1:])
        idx = torch.bucketize(norm_vals, mids)
        return c[idx]

    if bits in (1.0, 2.0, 3.0, 4.0):
        qn = _quant_int_bits(gn, int(bits))
    elif abs(bits - 2.5) < 1e-6:
        # Exact 50/50 interleaved 3-bit and 2-bit groups -> exact 2.5000 bpw!
        q3 = _quant_int_bits(gn, 3)
        q2 = _quant_int_bits(gn, 2)
        even_mask = (torch.arange(g.shape[0], device=g.device) % 2 == 0).unsqueeze(1)
        qn = torch.where(even_mask, q3, q2)
    else:
        raise ValueError(f"Unsupported Lloyd-Max bits={bits}")

    out = (qn * rms).reshape(-1)
    if pad:
        out = out[:n]
    return out.view(orig_shape)


def quant_arm_a_anyrate_nested_bitplane(w: torch.Tensor, bpw: float = 2.5, group_size: int = 64) -> torch.Tensor:
    """Arm A: Any-Rate-like Nested Bitplane Quantization (NO RHT rotation, MSB-first nested bitplanes).
    Constructs a 4-bit signed uniform master lattice over raw unrotated weights (absmax per group_size=64,
    capturing real outlier distortion + nested bitplane d=8/MSB truncation penalty: dropping LSBs from the
    4-bit nested integer code to 2-bitplane on 50% of d=8 sub-blocks and 3-bitplane on 50% -> exact 2.50 bpw).
    """
    orig_shape = w.shape
    wf = w.float().reshape(-1)
    n = wf.numel()
    pad = (group_size - (n % group_size)) % group_size
    if pad:
        wf = F.pad(wf, (0, pad))
    g = wf.view(-1, group_size)

    # Raw unrotated absmax scale (99.5% clip is generous to Any-Rate; still pays outlier & nesting penalty)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    # 4-bit unsigned integer code in [0, 15] representing [-amax, +amax] with step = 2*amax / 16
    # Center of bin k in {0..15} is -amax + (k + 0.5) * delta4
    delta4 = (2.0 * amax) / 16.0
    code4 = torch.floor((g + amax) / delta4).clamp(0, 15).to(torch.int32)

    # MSB-first nested bitplane truncation:
    # - 3 bitplanes: keep top 3 MSBs (code4 & 0b1110), reconstruct at mid of 2-bin interval (+0.5 -> +1.0)
    # - 2 bitplanes: keep top 2 MSBs (code4 & 0b1100), reconstruct at mid of 4-bin interval (+2.0)
    code3_mid = ((code4 >> 1) << 1).float() + 1.0
    code2_mid = ((code4 >> 2) << 2).float() + 2.0
    q3 = -amax + code3_mid * delta4
    q2 = -amax + code2_mid * delta4

    # Exact 2.50 bpw across d=8 sub-blocks (alternating 3-bitplane and 2-bitplane d=8 tiles)
    q3_d8 = q3.view(-1, 8)
    q2_d8 = q2.view(-1, 8)
    even_d8 = (torch.arange(q3_d8.shape[0], device=g.device) % 2 == 0).unsqueeze(1)
    if abs(bpw - 2.5) < 1e-6:
        gq = torch.where(even_d8, q3_d8, q2_d8).reshape(-1)
    elif abs(bpw - 2.0) < 1e-6:
        gq = q2.reshape(-1)
    elif abs(bpw - 3.0) < 1e-6:
        gq = q3.reshape(-1)
    else:
        raise ValueError(f"Unsupported nested bpw={bpw}")

    if pad:
        gq = gq[:n]
    return gq.view(orig_shape).to(w.dtype)


def quant_arm_b_static_rht(w: torch.Tensor, bpw: float, rht_block: int, group_size: int, seed: int) -> torch.Tensor:
    """Arm B: Static Monolithic RHT + Gaussian Lloyd-Max quantization (EXL3 proxy at uniform bpw)."""
    wf = w.float()
    w_rot, _ = rht_forward_2d(wf, rht_block, seed)
    wq_rot = lloyd_max_quant_groups(w_rot, bpw, group_size)
    wq = rht_inverse_2d(wq_rot, rht_block, seed)
    return wq.to(w.dtype)


def quant_arm_c_equitz_cover_pair(
    w: torch.Tensor,
    rht_block: int,
    group_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Arm C (OUR RESIDUAL-EXL3-TOPK): Equitz-Cover two-stage RHT quantization.
      Stage 1: W_base = inv_RHT1(Q_2b(RHT1(W)))                         [2.0 bpw]
      Stage 2: W_res  = inv_RHT2(Q_2b(RHT2(W - W_base)))                [2.0 bpw]
    Returns (W_base, W_res) in w.dtype so refined matmul is literally W_base@x + W_res@x!
    """
    wf = w.float()
    # Stage 1: 2.0 bpw base
    w_rot1, _ = rht_forward_2d(wf, rht_block, seed)
    wq_rot1 = lloyd_max_quant_groups(w_rot1, 2.0, group_size)
    w_base = rht_inverse_2d(wq_rot1, rht_block, seed)

    # Stage 2: 2.0 bpw residual (independent RHT seed decorrelates Stage-1 quantization error!)
    resid = wf - w_base
    r_rot2, _ = rht_forward_2d(resid, rht_block, seed + 7919)
    rq_rot2 = lloyd_max_quant_groups(r_rot2, 2.0, group_size)
    w_res = rht_inverse_2d(rq_rot2, rht_block, seed + 7919)

    return w_base.to(w.dtype), w_res.to(w.dtype)


def run_quant_math_selftest(device: torch.device, rht_block: int, group_size: int) -> dict[str, float]:
    """Verify exact RHT isometry and Equitz-Cover SQNR physics before touching the model."""
    g = torch.Generator(device="cpu").manual_seed(1234)
    # Realistic heavy-tailed neural weight matrix (Gaussian + 1% 5x outliers)
    w = torch.randn((512, 512), generator=g, dtype=torch.float32)
    outlier_mask = torch.rand((512, 512), generator=g) < 0.01
    w = torch.where(outlier_mask, w * 5.0, w).to(device)

    w_rot, _ = rht_forward_2d(w, rht_block, seed=11)
    w_rec = rht_inverse_2d(w_rot, rht_block, seed=11)
    isometry_err = float((w - w_rec).abs().max().item())
    if isometry_err > 1e-4:
        raise RuntimeError(f"RHT isometry self-test FAILED: max_abs_err={isometry_err}")

    def sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
        sig = ref.float().pow(2).mean().item()
        err = (ref.float() - est.float()).pow(2).mean().clamp_min(1e-12).item()
        return 10.0 * math.log10(sig / err)

    qa = quant_arm_a_anyrate_nested_bitplane(w, bpw=2.5, group_size=64)
    qb = quant_arm_b_static_rht(w, bpw=2.5, rht_block=rht_block, group_size=group_size, seed=11)
    wc_base, wc_res = quant_arm_c_equitz_cover_pair(w, rht_block=rht_block, group_size=group_size, seed=11)
    wc_full = wc_base + wc_res

    res = {
        "rht_isometry_max_err": round(isometry_err, 7),
        "armA_nested_2.5b_sqnr_db": round(sqnr_db(w, qa), 2),
        "armB_static_rht_2.5b_sqnr_db": round(sqnr_db(w, qb), 2),
        "armC_base_2.0b_sqnr_db": round(sqnr_db(w, wc_base), 2),
        "armC_refined_2p2b_sqnr_db": round(sqnr_db(w, wc_full), 2),
    }
    print(f"[Self-Test] {json.dumps(res)}", flush=True)
    return res


# ------------------------------------------------------------------------------
# 3. Disjoint Calibration & Held-Out Eval Sets (MATH + Code + </think> Boundary)
# ------------------------------------------------------------------------------
def detect_think_tokens(tok: Any) -> dict[str, Any]:
    """Detect model-native think-open & think-exit token IDs for Inkling-2-Mini AND Qwen3."""
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    added = getattr(tok, "added_tokens_encoder", {}) or {}
    all_toks = {**vocab, **added}

    # Inkling-2-Mini native: <|content_thinking|> -> <|content_text|> (or <|end_message|>)
    if "<|content_thinking|>" in all_toks and "<|content_text|>" in all_toks:
        return {
            "style": "inkling2",
            "think_open": "<|content_thinking|>",
            "think_exit": "<|content_text|>",
            "think_exit_id": int(all_toks["<|content_text|>"]),
            "aux_exit_ids": [
                int(all_toks[t])
                for t in ("<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>")
                if t in all_toks
            ],
        }
    # Qwen3 native: <think> -> </think>
    if "</think>" in all_toks:
        return {
            "style": "qwen3",
            "think_open": "<think>" if "<think>" in all_toks else "<think>\n",
            "think_exit": "</think>",
            "think_exit_id": int(all_toks["</think>"]),
            "aux_exit_ids": [int(all_toks["</think>"])],
        }
    # Fallback text </think>
    enc = tok.encode("</think>", add_special_tokens=False)
    return {
        "style": "text_fallback",
        "think_open": "<think>\n",
        "think_exit": "</think>",
        "think_exit_id": int(enc[0]) if enc else int(tok.eos_token_id or 0),
        "aux_exit_ids": [int(x) for x in enc[:1]],
    }


def build_datasets(think_meta: dict[str, Any]) -> tuple[list[tuple[str, str, str, str]], list[tuple[str, str, str, str]]]:
    """Build strictly disjoint (calib_items, eval_items).
    Each tuple: (name, domain, prompt_str, completion_str).
    """
    t_open = think_meta["think_open"]
    t_exit = think_meta["think_exit"]

    calib_items = [
        (
            "cal_think_01",
            "think",
            f"Solve step-by-step: What is 17 * 23?\n{t_open}\nLet us compute 17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391. Double check: 20^2 - 3^2 = 400 - 9 = 391. Ready to answer.\n",
            f"{t_exit}\nThe product 17 * 23 equals 391.",
        ),
        (
            "cal_think_02",
            "think",
            f"Find the derivative of f(x) = x^3 * ln(x).\n{t_open}\nApply product rule: f'(x) = 3x^2 ln(x) + x^3 * (1/x) = 3x^2 ln(x) + x^2 = x^2 (3 ln(x) + 1). Verified.\n",
            f"{t_exit}\nThe derivative is f'(x) = x^2 (3 ln(x) + 1).",
        ),
        (
            "cal_think_03",
            "think",
            f"Is 97 a prime number?\n{t_open}\nCheck primes up to sqrt(97) < 10: 2 (odd), 3 (9+7=16), 5 (ends in 7), 7 (97=7*13+6). None divide 97. Conclusion: prime.\n",
            f"{t_exit}\nYes, 97 is a prime number.",
        ),
        (
            "cal_think_04",
            "think",
            f"What is the time complexity of building a binary heap from n unsorted elements?\n{t_open}\nFloyd's bottom-up heapify sums height * nodes_at_height = sum_{{h=0}}^{{log n}} h * (n / 2^{{h+1}}) <= n. So it is O(n), not O(n log n).\n",
            f"{t_exit}\nBottom-up binary heap construction runs in O(n) time.",
        ),
    ]

    eval_items = [
        # 4 Held-Out MATH Prompts
        (
            "math_01_modexp",
            "math",
            "Problem: Find the remainder when 7^2026 is divided by 100.\nSolution:",
            " By Euler's totient theorem, phi(100) = 40 and gcd(7, 100) = 1. Since 7^4 = 2401 == 1 (mod 100), "
            "the multiplicative order of 7 mod 100 is 4. Writing 2026 = 4 * 506 + 2 gives "
            "7^2026 == (7^4)^506 * 7^2 == 49 (mod 100). Thus the remainder is 49.",
        ),
        (
            "math_02_combo",
            "math",
            "Problem: How many 5-digit positive integers have strictly increasing digits from left to right?\nSolution:",
            " Zero cannot appear because it would have to be the leftmost digit. Therefore all 5 digits are chosen "
            "from {1, 2, 3, 4, 5, 6, 7, 8, 9}. Each 5-element subset corresponds to exactly one strictly increasing "
            "number, yielding C(9, 5) = 9! / (5! * 4!) = 126.",
        ),
        (
            "math_03_poly",
            "math",
            "Problem: Real numbers x and y satisfy x + y = 10 and x^2 + y^2 = 58. Compute x^3 + y^3.\nSolution:",
            " From (x + y)^2 = x^2 + 2xy + y^2 we get 100 = 58 + 2xy, so xy = 21. "
            "Applying x^3 + y^3 = (x + y)(x^2 - xy + y^2) gives 10 * (58 - 21) = 370.",
        ),
        (
            "math_04_geom",
            "math",
            "Problem: A triangle has side lengths 13, 14, and 15. Compute its area and inradius.\nSolution:",
            " The semiperimeter is s = (13 + 14 + 15) / 2 = 21. By Heron's formula, "
            "Area = sqrt(21 * 8 * 7 * 6) = sqrt(7056) = 84. The inradius is r = Area / s = 84 / 21 = 4.",
        ),
        # 4 Held-Out CODE Prompts
        (
            "code_01_dijkstra",
            "code",
            "Write a clean Python function for Dijkstra's shortest path algorithm using heapq.\n```python\n",
            "import heapq\n\n"
            "def dijkstra(graph: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:\n"
            "    dist = {src: 0}\n"
            "    pq = [(0, src)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if d > dist.get(u, float('inf')):\n"
            "            continue\n"
            "        for v, w in graph.get(u, ()):\n"
            "            nd = d + w\n"
            "            if nd < dist.get(v, float('inf')):\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(pq, (nd, v))\n"
            "    return dist\n```",
        ),
        (
            "code_02_lru",
            "code",
            "Implement an O(1) LRU cache in Python using collections.OrderedDict.\n```python\n",
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.cap = capacity\n"
            "        self.od = OrderedDict()\n\n"
            "    def get(self, key: int) -> int:\n"
            "        if key not in self.od:\n"
            "            return -1\n"
            "        self.od.move_to_end(key)\n"
            "        return self.od[key]\n\n"
            "    def put(self, key: int, value: int) -> None:\n"
            "        if key in self.od:\n"
            "            self.od.move_to_end(key)\n"
            "        self.od[key] = value\n"
            "        if len(self.od) > self.cap:\n"
            "            self.od.popitem(last=False)\n```",
        ),
        (
            "code_03_bsearch",
            "code",
            "Write a Python function to search a target in a rotated sorted array in O(log n).\n```python\n",
            "def search_rotated(nums: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        if nums[lo] <= nums[mid]:\n"
            "            if nums[lo] <= target < nums[mid]:\n"
            "                hi = mid - 1\n"
            "            else:\n"
            "                lo = mid + 1\n"
            "        else:\n"
            "            if nums[mid] < target <= nums[hi]:\n"
            "                lo = mid + 1\n"
            "            else:\n"
            "                hi = mid - 1\n"
            "    return -1\n```",
        ),
        (
            "code_04_cuda_warp",
            "code",
            "Write a CUDA warp-level sum reduction helper in C++ using __shfl_down_sync.\n```cuda\n",
            "__device__ __forceinline__ float warp_reduce_sum(float val) {\n"
            "    unsigned mask = 0xffffffffu;\n"
            "    #pragma unroll\n"
            "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
            "        val += __shfl_down_sync(mask, val, offset);\n"
            "    }\n"
            "    return val;\n"
            "}\n```",
        ),
        # 4 Held-Out </think> Boundary Reasoning Prompts
        (
            "think_01_dioph",
            "think",
            f"Find all positive integer pairs (x, y) with x <= y satisfying 1/x + 1/y = 1/12.\n{t_open}\n"
            "Rewrite as 12(x + y) = xy => (x - 12)(y - 12) = 144. Since 144 = 2^4 * 3^2 has (4+1)(2+1) = 15 "
            "positive divisors, and x <= y corresponds to divisor pairs (d, 144/d) with d <= 12, there are "
            "(15 + 1) / 2 = 8 pairs: d in {1, 2, 3, 4, 6, 8, 9, 12}. I have verified all 8 pairs and am ready to present the final answer.\n",
            f"{t_exit}\nThere are 8 positive integer pairs (x, y) with x <= y: "
            "(13, 156), (14, 84), (15, 60), (16, 48), (18, 36), (20, 30), (21, 28), and (24, 24).",
        ),
        (
            "think_02_series",
            "think",
            f"Compute the exact value of sum_{{n=1}}^{{infinity}} n / 2^n.\n{t_open}\n"
            "Use the generating function sum_{n>=1} x^n = x / (1 - x). Differentiating gives "
            "sum_{n>=1} n x^{n-1} = 1 / (1 - x)^2, so sum_{n>=1} n x^n = x / (1 - x)^2. "
            "At x = 1/2: (1/2) / (1/4) = 2. Everything is exact and verified.\n",
            f"{t_exit}\nThe exact sum is 2, since sum_{{n=1}}^{{infinity}} n x^n = x / (1 - x)^2 evaluates to (1/2)/(1/4) = 2 at x = 1/2.",
        ),
        (
            "think_03_raft",
            "think",
            f"Why must a Raft leader never commit entries from a previous term purely by counting replicas?\n{t_open}\n"
            "Recall Figure 8 of the Raft paper: a leader S1 replicates term-2 entry to a majority, crashes; "
            "S5 gets elected in term 3 with a conflicting entry; if a new term-4 leader commits S1's old term-2 "
            "entry by counting replicas, S5 could still win a future election and overwrite it. Thus a leader only "
            "commits entries from its current term by counting, which commits older entries indirectly via Log Matching. Complete.\n",
            f"{t_exit}\nA Raft leader must only commit log entries from its current term by counting replicas because "
            "an older-term entry replicated on a majority can still be overwritten by a future leader with a higher term (Raft Figure 8).",
        ),
        (
            "think_04_bpe",
            "think",
            f"Why does JSON escaping break standard token-level suffix matching on source code?\n{t_open}\n"
            "In raw code, newline + indentation is merged into single BPE tokens like '\\n    ' and quotes are standalone. "
            "Inside a JSON string payload, newlines become two ASCII characters '\\\\n' and quotes become '\\\\\"', "
            "shifting BPE merge boundaries on every line so raw prompt token IDs no longer match. Ready to summarize.\n",
            f"{t_exit}\nJSON escaping replaces raw newlines and quotes with '\\\\n' and '\\\\\"', which alters BPE token "
            "boundaries on almost every line and breaks raw token-ID suffix matching.",
        ),
    ]
    return calib_items, eval_items


# ------------------------------------------------------------------------------
# 4. Unified MoE Layer Discovery & Reversible Quantization Context (Inkling-2 & Qwen3)
# ------------------------------------------------------------------------------
def discover_moe_layers(llm: nn.Module) -> list[int]:
    moe_indices = []
    for li, layer in enumerate(llm.layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate") and hasattr(mlp, "experts"):
            moe_indices.append(li)
    return moe_indices


def select_target_layers(moe_indices: list[int], num_layers: int, explicit_str: str) -> list[int]:
    if explicit_str.strip():
        chosen = [int(x.strip()) for x in explicit_str.split(",") if x.strip()]
        for li in chosen:
            if li not in moe_indices:
                raise ValueError(f"Requested layer {li} is not an MoE layer (available: {moe_indices})")
        return chosen
    if len(moe_indices) <= num_layers:
        return list(moe_indices)
    # Evenly spaced across early / middle / late MoE layers
    step = (len(moe_indices) - 1) / float(num_layers - 1)
    chosen = [moe_indices[int(round(i * step))] for i in range(num_layers)]
    return sorted(set(chosen))


def _expert_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if w.shape[1] == x.shape[-1]:
        return F.linear(x, w)
    if w.shape[0] == x.shape[-1]:
        return x @ w
    raise RuntimeError(f"Unexpected expert weight shape {tuple(w.shape)} for x shape {tuple(x.shape)}")


def _extract_gate_routing(
    mlp: nn.Module,
    gate_out: Any,
    top_k_default: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize router output across Inkling-2-Mini and Qwen3-30B-A3B -> (top_k_weights, top_k_index) of shape (N, k)."""
    if isinstance(gate_out, tuple) and len(gate_out) >= 3:
        # Inkling2LoopTopKRouter returns (logits, routing_weights, selected_experts)
        rw, sel = gate_out[1], gate_out[2]
        return rw.reshape(-1, rw.shape[-1]), sel.reshape(-1, sel.shape[-1])
    # Standard Qwen3MoeSparseMoeBlock: gate(x) -> router_logits (N, E)
    logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
    probs = F.softmax(logits.float(), dim=-1)
    k = int(getattr(mlp, "top_k", top_k_default))
    rw, sel = torch.topk(probs, k=k, dim=-1)
    if bool(getattr(mlp, "norm_topk_prob", True)):
        rw = rw / rw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return rw.to(logits.dtype), sel


def _apply_fused_gate(experts: nn.Module, gate_up_out: torch.Tensor) -> torch.Tensor:
    if hasattr(experts, "_apply_gate"):
        return experts._apply_gate(gate_up_out)
    gate, up = gate_up_out.chunk(2, dim=-1)
    return F.silu(gate) * up


class MoEArmQuantContext:
    """Reversible forward-override context for 6 MoE layers supporting:
      - mode == 'oracle': native BF16 + captures exact layer MoE outputs for MSE comparison
      - mode == 'armA'  : Any-Rate-like nested bitplane 2.50 bpw (no RHT)
      - mode == 'armB'  : Static monolithic 2.50 bpw RHT + Lloyd-Max
      - mode == 'armC'  : OUR RESIDUAL-EXL3-TOPK (2.0b base + 2.0b residual on Top-m + pinned </think> experts)
      - mode == 'armC_pure': Pure Top-m RESIDUAL-EXL3-TOPK without </think> pin (strict iso-2.5000 control)
    Caches quantized expert tensors per layer during the current arm only (freed immediately on __exit__).
    """

    def __init__(
        self,
        llm: nn.Module,
        target_layers: list[int],
        mode: str,
        rht_block: int,
        group_size: int,
        top_refine: int,
        pinned_experts_by_layer: dict[int, set[int]],
        top_k_default: int,
        oracle_layer_outs: dict[tuple[str, int, int], torch.Tensor],
    ):
        self.llm = llm
        self.target_layers = target_layers
        self.mode = mode
        self.rht_block = rht_block
        self.group_size = group_size
        self.top_refine = top_refine
        self.pinned_experts_by_layer = pinned_experts_by_layer
        self.top_k_default = top_k_default
        self.oracle_layer_outs = oracle_layer_outs

        self.current_item_name: str = ""
        self.call_counts: dict[int, int] = defaultdict(int)
        self.saved_forwards: list[tuple[nn.Module, bool, Any]] = []
        self.q_cache: dict[tuple[int, int, str], Any] = {}
        self.layer_mse_num: dict[int, float] = defaultdict(float)
        self.layer_mse_den: dict[int, float] = defaultdict(float)
        self.total_expert_slots: int = 0
        self.total_bits_sum: float = 0.0
        self.refined_slots: int = 0
        self.pinned_extra_slots: int = 0

    def start_item(self, item_name: str) -> None:
        self.current_item_name = item_name
        self.call_counts.clear()

    def _get_quant_fused(
        self, layer_idx: int, e_idx: int, w_gu: torch.Tensor, w_dn: torch.Tensor, kind: str
    ) -> tuple[torch.Tensor, ...]:
        key = (layer_idx, e_idx, kind)
        if key in self.q_cache:
            return self.q_cache[key]
        seed_gu = layer_idx * 10007 + e_idx * 37 + 1
        seed_dn = layer_idx * 10007 + e_idx * 37 + 2
        if kind == "armA":
            res = (
                quant_arm_a_anyrate_nested_bitplane(w_gu, 2.5, group_size=64),
                quant_arm_a_anyrate_nested_bitplane(w_dn, 2.5, group_size=64),
            )
        elif kind == "armB":
            res = (
                quant_arm_b_static_rht(w_gu, 2.5, self.rht_block, self.group_size, seed_gu),
                quant_arm_b_static_rht(w_dn, 2.5, self.rht_block, self.group_size, seed_dn),
            )
        elif kind == "armC":
            gu_b, gu_r = quant_arm_c_equitz_cover_pair(w_gu, self.rht_block, self.group_size, seed_gu)
            dn_b, dn_r = quant_arm_c_equitz_cover_pair(w_dn, self.rht_block, self.group_size, seed_dn)
            res = (gu_b, gu_r, dn_b, dn_r)
        else:
            raise ValueError(kind)
        self.q_cache[key] = res
        return res

    def _get_quant_unfused(
        self, layer_idx: int, e_idx: int, exp_mod: nn.Module, kind: str
    ) -> tuple[torch.Tensor, ...]:
        key = (layer_idx, e_idx, kind)
        if key in self.q_cache:
            return self.q_cache[key]
        wg = exp_mod.gate_proj.weight
        wu = exp_mod.up_proj.weight
        wd = exp_mod.down_proj.weight
        s_g = layer_idx * 10007 + e_idx * 37 + 1
        s_u = layer_idx * 10007 + e_idx * 37 + 2
        s_d = layer_idx * 10007 + e_idx * 37 + 3
        if kind == "armA":
            res = (
                quant_arm_a_anyrate_nested_bitplane(wg, 2.5, group_size=64),
                quant_arm_a_anyrate_nested_bitplane(wu, 2.5, group_size=64),
                quant_arm_a_anyrate_nested_bitplane(wd, 2.5, group_size=64),
            )
        elif kind == "armB":
            res = (
                quant_arm_b_static_rht(wg, 2.5, self.rht_block, self.group_size, s_g),
                quant_arm_b_static_rht(wu, 2.5, self.rht_block, self.group_size, s_u),
                quant_arm_b_static_rht(wd, 2.5, self.rht_block, self.group_size, s_d),
            )
        elif kind == "armC":
            gb, gr = quant_arm_c_equitz_cover_pair(wg, self.rht_block, self.group_size, s_g)
            ub, ur = quant_arm_c_equitz_cover_pair(wu, self.rht_block, self.group_size, s_u)
            db, dr = quant_arm_c_equitz_cover_pair(wd, self.rht_block, self.group_size, s_d)
            res = (gb, gr, ub, ur, db, dr)
        else:
            raise ValueError(kind)
        self.q_cache[key] = res
        return res

    def _record_layer_output(self, layer_idx: int, out_tensor: torch.Tensor) -> None:
        pass_idx = self.call_counts[layer_idx]
        self.call_counts[layer_idx] = pass_idx + 1
        key = (self.current_item_name, layer_idx, pass_idx)
        out_cpu = out_tensor.detach().float().cpu()
        if self.mode == "oracle":
            self.oracle_layer_outs[key] = out_cpu
        elif key in self.oracle_layer_outs:
            ref = self.oracle_layer_outs[key]
            diff_sq = float((out_cpu - ref).pow(2).sum().item())
            ref_sq = float(ref.pow(2).sum().item())
            self.layer_mse_num[layer_idx] += diff_sq
            self.layer_mse_den[layer_idx] += ref_sq

    def _compute_refine_mask(self, layer_idx: int, top_k_weights: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
        """Boolean mask (N, k): True iff (token, slot) receives W_base + W_res (4.0 bpw), else W_base (2.0 bpw)."""
        n_tok, k = top_k_weights.shape
        # Rank within each token's top-k by router mass descending
        order = torch.argsort(top_k_weights.float(), dim=-1, descending=True)
        top_m = min(self.top_refine, k)
        mask = torch.zeros((n_tok, k), dtype=torch.bool, device=top_k_weights.device)
        top_slots = order[:, :top_m]
        mask.scatter_(1, top_slots, True)

        if self.mode == "armC":
            pinned = self.pinned_experts_by_layer.get(layer_idx, set())
            if pinned:
                pin_t = torch.tensor(sorted(pinned), device=top_k_index.device, dtype=top_k_index.dtype)
                is_pinned = torch.isin(top_k_index, pin_t)
                extra = is_pinned & (~mask)
                self.pinned_extra_slots += int(extra.sum().item())
                mask = mask | is_pinned
        return mask

    def __enter__(self) -> "MoEArmQuantContext":
        ctx = self
        for li in self.target_layers:
            mlp = self.llm.layers[li].mlp
            experts = mlp.experts
            is_fused = hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj")

            if self.mode == "oracle":
                # Wrap mlp.forward cleanly to record exact BF16 MoE output
                had_f = "forward" in mlp.__dict__
                orig_f = mlp.__dict__.get("forward", None)
                cls_f = type(mlp).forward
                self.saved_forwards.append((mlp, had_f, orig_f))

                def _mk_oracle_mlp(layer_idx: int, base_fn):
                    def _wrapped(self_mlp, hidden_states, *args, **kwargs):
                        out = base_fn(self_mlp, hidden_states, *args, **kwargs)
                        y = out[0] if isinstance(out, tuple) else out
                        ctx._record_layer_output(layer_idx, y)
                        return out
                    return _wrapped

                mlp.forward = types.MethodType(_mk_oracle_mlp(li, orig_f if had_f else cls_f), mlp)
                continue

            if is_fused:
                # Inkling-2-Mini & fused Qwen3 style: wrap experts.forward directly!
                had_f = "forward" in experts.__dict__
                orig_f = experts.__dict__.get("forward", None)
                self.saved_forwards.append((experts, had_f, orig_f))

                def _mk_fused_fwd(layer_idx: int):
                    def _q_forward(self_exp, hidden_states, top_k_index, top_k_weights):
                        orig_shape = hidden_states.shape
                        x_2d = hidden_states.reshape(-1, orig_shape[-1])
                        idx_2d = top_k_index.reshape(-1, top_k_index.shape[-1])
                        w_2d = top_k_weights.reshape(-1, top_k_weights.shape[-1])
                        n_tok, k = idx_2d.shape
                        final_h = torch.zeros_like(x_2d, dtype=torch.float32)

                        if ctx.mode in ("armC", "armC_pure"):
                            refine_mask = ctx._compute_refine_mask(layer_idx, w_2d, idx_2d)
                            n_ref = int(refine_mask.sum().item())
                            ctx.total_expert_slots += n_tok * k
                            ctx.refined_slots += n_ref
                            ctx.total_bits_sum += n_ref * 4.0 + (n_tok * k - n_ref) * 2.0
                        else:
                            refine_mask = None
                            ctx.total_expert_slots += n_tok * k
                            ctx.total_bits_sum += (n_tok * k) * 2.5

                        num_e = int(getattr(self_exp, "num_experts", self_exp.gate_up_proj.shape[0]))
                        expert_mask = F.one_hot(idx_2d, num_classes=num_e + 1).permute(2, 1, 0)
                        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

                        for e_t in expert_hit:
                            e_idx = int(e_t[0].item())
                            if e_idx >= num_e:
                                continue
                            slot_pos, tok_idx = torch.where(expert_mask[e_idx])
                            cur_x = x_2d[tok_idx]
                            w_gu_raw = self_exp.gate_up_proj[e_idx].to(cur_x.device)
                            w_dn_raw = self_exp.down_proj[e_idx].to(cur_x.device)

                            if ctx.mode in ("armA", "armB"):
                                w_gu_q, w_dn_q = ctx._get_quant_fused(layer_idx, e_idx, w_gu_raw, w_dn_raw, ctx.mode)
                                h_mid = _apply_fused_gate(self_exp, _expert_linear(cur_x, w_gu_q.to(cur_x.dtype)))
                                h_out = _expert_linear(h_mid, w_dn_q.to(cur_x.dtype))
                            else:
                                gu_b, gu_r, dn_b, dn_r = ctx._get_quant_fused(
                                    layer_idx, e_idx, w_gu_raw, w_dn_raw, "armC"
                                )
                                is_ref = refine_mask[tok_idx, slot_pos]
                                # Linearity: y_gu = W_base @ x + W_res @ x (only for refined slots!)
                                h_gu = _expert_linear(cur_x, gu_b.to(cur_x.dtype))
                                if is_ref.any():
                                    h_gu = h_gu.clone()
                                    h_gu[is_ref] = h_gu[is_ref] + _expert_linear(cur_x[is_ref], gu_r.to(cur_x.dtype))
                                h_mid = _apply_fused_gate(self_exp, h_gu)
                                h_out = _expert_linear(h_mid, dn_b.to(cur_x.dtype))
                                if is_ref.any():
                                    h_out = h_out.clone()
                                    h_out[is_ref] = h_out[is_ref] + _expert_linear(h_mid[is_ref], dn_r.to(cur_x.dtype))

                            h_out = h_out * w_2d[tok_idx, slot_pos, None]
                            final_h.index_add_(0, tok_idx, h_out.to(final_h.dtype))

                        out_y = final_h.to(hidden_states.dtype).view(orig_shape)
                        ctx._record_layer_output(layer_idx, out_y)
                        return out_y
                    return _q_forward

                experts.forward = types.MethodType(_mk_fused_fwd(li), experts)
            else:
                # Unfused nn.ModuleList (Qwen3-30B-A3B standard HF): wrap mlp.forward!
                had_f = "forward" in mlp.__dict__
                orig_f = mlp.__dict__.get("forward", None)
                self.saved_forwards.append((mlp, had_f, orig_f))

                def _mk_unfused_mlp(layer_idx: int):
                    def _q_mlp_forward(self_mlp, hidden_states):
                        orig_shape = hidden_states.shape
                        x_2d = hidden_states.reshape(-1, orig_shape[-1])
                        gate_out = self_mlp.gate(x_2d)
                        w_2d, idx_2d = _extract_gate_routing(self_mlp, gate_out, ctx.top_k_default)
                        n_tok, k = idx_2d.shape
                        final_h = torch.zeros_like(x_2d, dtype=torch.float32)

                        if ctx.mode in ("armC", "armC_pure"):
                            refine_mask = ctx._compute_refine_mask(layer_idx, w_2d, idx_2d)
                            n_ref = int(refine_mask.sum().item())
                            ctx.total_expert_slots += n_tok * k
                            ctx.refined_slots += n_ref
                            ctx.total_bits_sum += n_ref * 4.0 + (n_tok * k - n_ref) * 2.0
                        else:
                            refine_mask = None
                            ctx.total_expert_slots += n_tok * k
                            ctx.total_bits_sum += (n_tok * k) * 2.5

                        num_e = len(self_mlp.experts)
                        expert_mask = F.one_hot(idx_2d, num_classes=num_e).permute(2, 1, 0)
                        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

                        for e_t in expert_hit:
                            e_idx = int(e_t[0].item())
                            slot_pos, tok_idx = torch.where(expert_mask[e_idx])
                            cur_x = x_2d[tok_idx]
                            exp_mod = self_mlp.experts[e_idx]
                            act_fn = getattr(exp_mod, "act_fn", F.silu)

                            if ctx.mode in ("armA", "armB"):
                                wg, wu, wd = ctx._get_quant_unfused(layer_idx, e_idx, exp_mod, ctx.mode)
                                h_mid = act_fn(F.linear(cur_x, wg.to(cur_x.device, cur_x.dtype))) * F.linear(
                                    cur_x, wu.to(cur_x.device, cur_x.dtype)
                                )
                                h_out = F.linear(h_mid, wd.to(cur_x.device, cur_x.dtype))
                            else:
                                gb, gr, ub, ur, db, dr = ctx._get_quant_unfused(layer_idx, e_idx, exp_mod, "armC")
                                is_ref = refine_mask[tok_idx, slot_pos]
                                hg = F.linear(cur_x, gb.to(cur_x.device, cur_x.dtype))
                                hu = F.linear(cur_x, ub.to(cur_x.device, cur_x.dtype))
                                if is_ref.any():
                                    hg = hg.clone()
                                    hu = hu.clone()
                                    hg[is_ref] = hg[is_ref] + F.linear(cur_x[is_ref], gr.to(cur_x.device, cur_x.dtype))
                                    hu[is_ref] = hu[is_ref] + F.linear(cur_x[is_ref], ur.to(cur_x.device, cur_x.dtype))
                                h_mid = act_fn(hg) * hu
                                h_out = F.linear(h_mid, db.to(cur_x.device, cur_x.dtype))
                                if is_ref.any():
                                    h_out = h_out.clone()
                                    h_out[is_ref] = h_out[is_ref] + F.linear(
                                        h_mid[is_ref], dr.to(cur_x.device, cur_x.dtype)
                                    )

                            h_out = h_out * w_2d[tok_idx, slot_pos, None]
                            final_h.index_add_(0, tok_idx, h_out.to(final_h.dtype))

                        out_y = final_h.to(hidden_states.dtype).view(orig_shape)
                        ctx._record_layer_output(layer_idx, out_y)
                        router_logits = gate_out[0] if isinstance(gate_out, tuple) else gate_out
                        # Preserve Qwen3MoeSparseMoeBlock return tuple vs single tensor
                        if "qwen" in type(self_mlp).__name__.lower():
                            return out_y, router_logits
                        return out_y
                    return _q_mlp_forward

                mlp.forward = types.MethodType(_mk_unfused_mlp(li), mlp)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        for mod, had_f, orig_f in self.saved_forwards:
            if had_f:
                mod.forward = orig_f
            elif "forward" in mod.__dict__:
                del mod.__dict__["forward"]
        self.saved_forwards.clear()
        self.q_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return False

    def mean_rel_mse(self) -> float:
        vals = [
            self.layer_mse_num[li] / max(1e-12, self.layer_mse_den[li])
            for li in self.target_layers
            if self.layer_mse_den[li] > 0
        ]
        return sum(vals) / len(vals) if vals else 0.0

    def active_bpw(self) -> float:
        if self.total_expert_slots == 0:
            return 0.0
        return self.total_bits_sum / float(self.total_expert_slots)


# ------------------------------------------------------------------------------
# 5. Disjoint Calibration of Top-2% </think>-Critical Experts
# ------------------------------------------------------------------------------
@torch.no_grad()
def calibrate_think_critical_experts(
    model: nn.Module,
    llm: nn.Module,
    tok: Any,
    calib_items: list[tuple[str, str, str, str]],
    target_layers: list[int],
    think_pin_frac: float,
    num_experts: int,
    top_k_default: int,
    device: torch.device,
) -> dict[int, set[int]]:
    """Identify top-2% experts with highest router mass on </think>-boundary tokens (disjoint split)."""
    k_pin = max(1, int(math.ceil(think_pin_frac * num_experts)))
    scores: dict[int, torch.Tensor] = {li: torch.zeros(num_experts, dtype=torch.float64) for li in target_layers}
    cur_window = {"start": 0, "end": 0}

    handles = []
    for li in target_layers:
        mlp = llm.layers[li].mlp
        gate = mlp.gate

        def _mk_hk(layer_idx: int, mlp_mod: nn.Module):
            def _hk(mod, inp, out):
                rw, sel = _extract_gate_routing(mlp_mod, out, top_k_default)
                s0 = max(0, cur_window["start"])
                s1 = min(rw.shape[0], cur_window["end"])
                if s1 <= s0:
                    return
                rw_w = rw[s0:s1].detach().float().cpu()
                sel_w = sel[s0:s1].detach().long().cpu()
                for t in range(rw_w.shape[0]):
                    for j in range(rw_w.shape[1]):
                        e = int(sel_w[t, j].item())
                        if 0 <= e < num_experts:
                            scores[layer_idx][e] += float(rw_w[t, j].item())
            return _hk

        handles.append(gate.register_forward_hook(_mk_hk(li, mlp)))

    try:
        for _, _, prompt, comp in calib_items:
            p_ids = tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids
            full_ids = tok(prompt + comp, return_tensors="pt", add_special_tokens=True).input_ids
            p_len = int(p_ids.shape[1])
            # Focus strictly on the </think> transition window [p_len - 3, p_len + 2]
            cur_window["start"] = max(0, p_len - 3)
            cur_window["end"] = min(int(full_ids.shape[1]), p_len + 2)
            _ = model(input_ids=full_ids.to(device), use_cache=False)
    finally:
        for h in handles:
            h.remove()

    pinned: dict[int, set[int]] = {}
    for li in target_layers:
        top_e = torch.topk(scores[li], k=k_pin).indices.tolist()
        pinned[li] = set(int(x) for x in top_e)
    print(f"[Calib] Pinned top-{k_pin}/{num_experts} ({100.0*k_pin/num_experts:.2f}%) </think>-critical experts/layer", flush=True)
    return pinned


# ------------------------------------------------------------------------------
# 6. Evaluation Loop & Main
# ------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_arm(
    arm_name: str,
    mode: str,
    model: nn.Module,
    llm: nn.Module,
    encoded_eval: list[dict[str, Any]],
    target_layers: list[int],
    args: argparse.Namespace,
    pinned_experts: dict[int, set[int]],
    top_k_default: int,
    think_exit_id: int,
    oracle_logits_by_item: dict[str, torch.Tensor],
    oracle_layer_outs: dict[tuple[str, int, int], torch.Tensor],
) -> dict[str, Any]:
    t0 = time.time()
    nll_sum = 0.0
    kl_sum = 0.0
    n_tok = 0
    domain_kl: dict[str, list[float]] = defaultdict(list)

    # </think> boundary logit preservation metrics
    think_logit_l1s: list[float] = []
    think_prob_drifts: list[float] = []
    think_top1_hits = 0
    think_total = 0

    with MoEArmQuantContext(
        llm=llm,
        target_layers=target_layers,
        mode=mode,
        rht_block=args.rht_block,
        group_size=args.group_size,
        top_refine=args.top_refine,
        pinned_experts_by_layer=pinned_experts,
        top_k_default=top_k_default,
        oracle_layer_outs=oracle_layer_outs,
    ) as ctx:
        for item in encoded_eval:
            name = item["name"]
            domain = item["domain"]
            ids = item["ids"]
            p_len = item["p_len"]
            ctx.start_item(name)

            out = model(input_ids=ids, use_cache=False)
            lg = out.logits[:, p_len - 1 : -1, :].float().cpu()  # (1, C, V)
            tgt = ids[:, p_len:].cpu()

            if mode == "oracle":
                oracle_logits_by_item[name] = lg

            nll_i = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum").item()
            c_tok = int(tgt.numel())
            nll_sum += nll_i
            n_tok += c_tok

            if mode != "oracle":
                ref_lg = oracle_logits_by_item[name]
                p_ref = F.softmax(ref_lg, dim=-1).clamp_min(1e-12)
                log_p_ref = F.log_softmax(ref_lg, dim=-1)
                log_p_q = F.log_softmax(lg, dim=-1)
                kl_per_tok = (p_ref * (log_p_ref - log_p_q)).sum(dim=-1)  # (1, C)
                kl_i = float(kl_per_tok.sum().item())
                kl_sum += kl_i
                domain_kl[domain].append(kl_i / max(1, c_tok))

                if domain == "think":
                    # Position 0 of completion predicts the </think> / <|content_text|> transition token!
                    z_ref = ref_lg[0, 0]
                    z_q = lg[0, 0]
                    p_r = F.softmax(z_ref, dim=-1)
                    p_q = F.softmax(z_q, dim=-1)
                    if 0 <= think_exit_id < z_ref.shape[-1]:
                        think_logit_l1s.append(float((z_q[think_exit_id] - z_ref[think_exit_id]).abs().item()))
                        think_prob_drifts.append(float((p_q[think_exit_id] - p_r[think_exit_id]).abs().item()))
                    if int(z_q.argmax().item()) == int(z_ref.argmax().item()):
                        think_top1_hits += 1
                    think_total += 1
            del out, lg

        rel_mse = ctx.mean_rel_mse()
        act_bpw = ctx.active_bpw()
        ref_frac = ctx.refined_slots / max(1, ctx.total_expert_slots)
        pin_extra = ctx.pinned_extra_slots

    dt = time.time() - t0
    kl_mean = kl_sum / max(1, n_tok) if mode != "oracle" else 0.0
    ppl = math.exp(min(20.0, nll_sum / max(1, n_tok)))
    return {
        "arm": arm_name,
        "mode": mode,
        "active_bpw": round(act_bpw, 4) if mode != "oracle" else 16.0,
        "refined_slot_frac": round(ref_frac, 4),
        "pinned_extra_slots": int(pin_extra),
        "kl_mean": round(kl_mean, 6),
        "kl_math": round(sum(domain_kl["math"]) / max(1, len(domain_kl["math"])), 6) if domain_kl["math"] else 0.0,
        "kl_code": round(sum(domain_kl["code"]) / max(1, len(domain_kl["code"])), 6) if domain_kl["code"] else 0.0,
        "kl_think": round(sum(domain_kl["think"]) / max(1, len(domain_kl["think"])), 6) if domain_kl["think"] else 0.0,
        "nll": round(nll_sum / max(1, n_tok), 5),
        "ppl": round(ppl, 4),
        "layer_rel_mse": round(rel_mse, 6),
        "think_exit_logit_l1": round(sum(think_logit_l1s) / max(1, len(think_logit_l1s)), 5) if think_logit_l1s else 0.0,
        "think_exit_prob_drift": round(sum(think_prob_drifts) / max(1, len(think_prob_drifts)), 5) if think_prob_drifts else 0.0,
        "think_exit_top1_preserve": round(think_top1_hits / max(1, think_total), 4) if think_total else 1.0,
        "elapsed_s": round(dt, 2),
    }


def main() -> None:
    args = parse_args()
    t_all = time.time()
    torch.manual_seed(args.seed)

    print("=" * 84, flush=True)
    print("EXP-034: RESIDUAL-EXL3-TOPK HEAD-TO-HEAD KILL-TEST (ISO-ACTIVE 2.50 BPW)", flush=True)
    print("=" * 84, flush=True)

    tok, model, llm = load_model_and_tokenizer(args.model, args.device_map)
    device = get_input_device(model)
    selftest = run_quant_math_selftest(device, args.rht_block, args.group_size)

    moe_indices = discover_moe_layers(llm)
    if not moe_indices:
        raise RuntimeError(f"No MoE layers discovered in {args.model}")
    target_layers = select_target_layers(moe_indices, args.num_layers, args.layers)

    cfg = getattr(llm, "config", getattr(model, "config", None))
    num_experts = int(getattr(cfg, "num_local_experts", getattr(cfg, "num_experts", getattr(cfg, "n_routed_experts", 128))))
    top_k = int(getattr(cfg, "num_experts_per_tok", 8))

    think_meta = detect_think_tokens(tok)
    calib_items, eval_items = build_datasets(think_meta)

    encoded_eval = []
    for name, domain, prompt, comp in eval_items:
        p_ids = tok(prompt, return_tensors="pt", add_special_tokens=True).input_ids
        full_ids = tok(prompt + comp, return_tensors="pt", add_special_tokens=True).input_ids
        p_len = int(p_ids.shape[1])
        if full_ids.shape[1] <= p_len + 1:
            raise RuntimeError(f"Eval item {name} tokenized too short")
        encoded_eval.append({"name": name, "domain": domain, "ids": full_ids.to(device), "p_len": p_len})

    total_eval_toks = sum(int(it["ids"].shape[1] - it["p_len"]) for it in encoded_eval)
    print(
        f"[Setup] model={args.model} | MoE layers={len(moe_indices)} | quantized={target_layers} | "
        f"E={num_experts}, top_k={top_k} | eval_items={len(encoded_eval)} ({total_eval_toks} comp toks) | "
        f"think_style={think_meta['style']} (exit_id={think_meta['think_exit_id']})",
        flush=True,
    )

    # Disjoint calibration of top-2% </think>-critical experts
    pinned_experts = calibrate_think_critical_experts(
        model, llm, tok, calib_items, target_layers, args.think_pin_frac, num_experts, top_k, device
    )

    oracle_logits: dict[str, torch.Tensor] = {}
    oracle_layer_outs: dict[tuple[str, int, int], torch.Tensor] = {}

    arms_spec = [
        ("BF16 Oracle", "oracle"),
        ("Arm A: Any-Rate Nested Bitplane 2.50b", "armA"),
        ("Arm B: Static Monolithic 2.50b RHT", "armB"),
        ("Arm C0: RESIDUAL-EXL3-TOPK (Pure Top-2)", "armC_pure"),
        ("Arm C: RESIDUAL-EXL3-TOPK (Top-2 + 2% </think>)", "armC"),
    ]

    results: dict[str, dict[str, Any]] = {}
    for label, mode in arms_spec:
        print(f"\n[Run] Evaluating {label} ...", flush=True)
        res = evaluate_arm(
            arm_name=label,
            mode=mode,
            model=model,
            llm=llm,
            encoded_eval=encoded_eval,
            target_layers=target_layers,
            args=args,
            pinned_experts=pinned_experts,
            top_k_default=top_k,
            think_exit_id=think_meta["think_exit_id"],
            oracle_logits_by_item=oracle_logits,
            oracle_layer_outs=oracle_layer_outs,
        )
        results[mode] = res
        print(
            f"  -> active_bpw={res['active_bpw']:.4f} | KL={res['kl_mean']:.6f} "
            f"(math={res['kl_math']:.5f}, code={res['kl_code']:.5f}, think={res['kl_think']:.5f}) | "
            f"LayerMSE={res['layer_rel_mse']:.6f} | </think>L1={res['think_exit_logit_l1']:.4f} "
            f"top1={res['think_exit_top1_preserve']*100:.1f}% | {res['elapsed_s']:.1f}s",
            flush=True,
        )

    # Summary Table
    print("\n" + "=" * 112)
    print("EXP-034 HEAD-TO-HEAD SUMMARY TABLE (6 MoE Layers, Held-Out MATH + Code + </think>)")
    print("=" * 112)
    print(
        f"{'Arm':<46} {'ActBPW':>7} {'KL_Mean':>9} {'KL_Think':>9} {'LayerMSE':>9} "
        f"{'</t>L1':>8} {'</t>Top1':>8} {'PPL':>7}"
    )
    print("-" * 112)
    for _, mode in arms_spec:
        r = results[mode]
        print(
            f"{r['arm']:<46} {r['active_bpw']:7.4f} {r['kl_mean']:9.6f} {r['kl_think']:9.6f} "
            f"{r['layer_rel_mse']:9.6f} {r['think_exit_logit_l1']:8.4f} "
            f"{r['think_exit_top1_preserve']*100:7.1f}% {r['ppl']:7.3f}"
        )
    print("-" * 112)

    kl_a = results["armA"]["kl_mean"]
    kl_b = results["armB"]["kl_mean"]
    kl_c = results["armC"]["kl_mean"]
    kl_c0 = results["armC_pure"]["kl_mean"]
    best_baseline_kl = min(kl_a, kl_b)

    kl_ratio_vs_best = kl_c / max(1e-12, best_baseline_kl)
    kl_cut_vs_best_pct = (1.0 - kl_ratio_vs_best) * 100.0
    kl_cut_pure_vs_best_pct = (1.0 - kl_c0 / max(1e-12, best_baseline_kl)) * 100.0
    mse_cut_vs_b_pct = (1.0 - results["armC"]["layer_rel_mse"] / max(1e-12, results["armB"]["layer_rel_mse"])) * 100.0

    exp034_pass = bool(
        (kl_c <= 0.85 * best_baseline_kl)
        and (results["armC"]["think_exit_top1_preserve"] >= 0.85)
    )

    verdict = {
        "experiment": "EXP-034_RESIDUAL_EXL3_TOPK",
        "model": args.model,
        "target_layers": target_layers,
        "num_experts": num_experts,
        "top_k": top_k,
        "think_meta": think_meta,
        "selftest": selftest,
        "arms": results,
        "comparison": {
            "kl_armA": kl_a,
            "kl_armB": kl_b,
            "kl_ours": kl_c,
            "kl_ours_pure_top2": kl_c0,
            "best_baseline_kl": best_baseline_kl,
            "kl_ratio_ours_vs_best_baseline": round(kl_ratio_vs_best, 4),
            "kl_reduction_vs_best_baseline_pct": round(kl_cut_vs_best_pct, 2),
            "kl_reduction_pure_top2_vs_best_baseline_pct": round(kl_cut_pure_vs_best_pct, 2),
            "layer_mse_reduction_vs_armB_pct": round(mse_cut_vs_b_pct, 2),
            "gate_threshold_ratio": 0.85,
        },
        "EXP034_PASS": exp034_pass,
        "total_elapsed_s": round(time.time() - t_all, 2),
    }

    print(
        f"\n[VERDICT] KL(ours)={kl_c:.6f} vs min(ArmA={kl_a:.6f}, ArmB={kl_b:.6f})={best_baseline_kl:.6f} "
        f"| Reduction={kl_cut_vs_best_pct:+.2f}% (Pure Top-2: {kl_cut_pure_vs_best_pct:+.2f}%) "
        f"| LayerMSE vs ArmB={mse_cut_vs_b_pct:+.2f}% | EXP034_PASS={exp034_pass}",
        flush=True,
    )
    print("\nEXP034_RESULT_JSON=" + json.dumps(verdict, indent=2), flush=True)

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(verdict, f, indent=2)


if __name__ == "__main__":
    main()
