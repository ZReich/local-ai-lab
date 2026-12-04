#!/usr/bin/env python3
# ==============================================================================
# EXP-022: BENICE-LOOP-KV-MICRO — Colab A100 Kill-Test for thinkingmachines/Inkling-2-Mini
#
# Tests:
#   - Dynamic architecture inspection of Inkling-2-Mini (global vs sliding layers,
#     looped core L6..L17 x 3 passes, exact q/k/v/o projection shapes, cross-pass KV R^2).
#   - Arm 0 (Baseline): Native 3-pass Inkling-2-Mini on N=24 held-out math/code/reasoning
#     sequences (256-512 tokens each).
#   - Arm 1 (Untrained KV-Tying Control — reproduces EXP-013): Pass 1 & Pass 2 on looped
#     global layers reuse Pass 0 K/V directly with ZERO adapter.
#   - Arm 2 (EXP-022 BeNice! Rank-16 Pass-Specific Q-Rotation LoRA): Freeze ALL base
#     weights; attach ONLY zero-init rank-16 LoRA (B=0) to q_proj for Pass 1 & Pass 2
#     on looped global layers (~0.344M params = 0.69 MB BF16). Train 300 steps of pure
#     self-distillation against native 3-pass teacher on 200 diverse built-in prompts.
#   - Arm 2b (Optional Q+O Rank-16 LoRA): Runs automatically if Q-only is borderline/fails
#     (or always via --qo-mode always).
#   - Arm 3 (Bonus Layer-17 R=4 Stability Check from @tryingET): Native K=4 loops vs
#     K=4 + ~0.5M zero-init RMSNorm-gated residual damper at the loop-back boundary
#     trained for 100 steps of self-distillation.
#
# Hard Kill Gate:
#   EXP-022 PASS iff KL(Arm2_tied || Arm0_native) <= 0.04 AND top1_agreement >= 96.0%
#   on held-out prompts (cutting looped global KV -50% -> 7.33x stacked with EXP-009).
# ==============================================================================

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
import types
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


# ------------------------------------------------------------------------------
# 0. CLI Arguments (Notebook-Safe via parse_known_args)
# ------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="EXP-022 BeNice! Loop-KV Kill-Test on Inkling-2-Mini")
    p.add_argument("--model-id", type=str, default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--train-seq-len", type=int, default=0, help="0 = auto (160 on <=28GB L4, 256 on A100)")
    p.add_argument("--eval-min-len", type=int, default=256)
    p.add_argument("--eval-max-len", type=int, default=0, help="0 = auto (384 on <=28GB L4, 512 on A100)")
    p.add_argument("--qo-mode", type=str, default="auto", choices=["auto", "always", "never"])
    p.add_argument("--r4-steps", type=int, default=100)
    p.add_argument("--r4-lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42)
    args, _ = p.parse_known_args()
    return args


def load_inkling2_mini(model_id: str) -> tuple[Any, nn.Module, nn.Module]:
    """Load thinkingmachines/Inkling-2-Mini via AutoModelForImageTextToText with verified
    Colab L4 (22.03 GiB) & A100 device_map='auto' + CPU/disk offload (zero OOM on ~49 GB BF16 upcast)."""
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    os.makedirs("/tmp/offload", exist_ok=True)
    gpu_gib = int(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3))
    gpu_budget = f"{max(12, gpu_gib - 6)}GiB"  # 16GiB on L4, 34GiB on A100-40GB, 72GiB on A100-80GB
    print(f"[Load] device_map='auto' | max_memory={{0: '{gpu_budget}', 'cpu': '46GiB'}} | offload='/tmp/offload'", flush=True)

    common_kw = dict(
        device_map="auto",
        max_memory={0: gpu_budget, "cpu": "46GiB"},
        offload_folder="/tmp/offload",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    model = None
    last_err = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel):
        try:
            model = cls.from_pretrained(model_id, dtype=torch.bfloat16, **common_kw)
            print(f"[Load] Loaded with {cls.__name__} (dtype=bfloat16, device_map=auto)", flush=True)
            break
        except TypeError:
            try:
                model = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **common_kw)
                print(f"[Load] Loaded with {cls.__name__} (torch_dtype=bfloat16, device_map=auto)", flush=True)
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
    dmap = getattr(model, "hf_device_map", {})
    if isinstance(dmap, dict) and dmap:
        counts: dict[str, int] = {}
        for v in dmap.values():
            k = str(v)
            counts[k] = counts.get(k, 0) + 1
        print(f"[Load] hf_device_map module placement summary: {counts}", flush=True)
    return tok, model, llm


def get_input_device(model: nn.Module) -> torch.device:
    """Return safe input_ids device compatible with accelerate device_map='auto' + CPU/disk offload."""
    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device) and dev.type in ("cuda", "cpu"):
        return dev
    dmap = getattr(model, "hf_device_map", None)
    if isinstance(dmap, dict):
        for k, v in dmap.items():
            if "embed" in k and v not in ("disk", "meta"):
                return torch.device(f"cuda:{v}" if isinstance(v, int) else str(v))
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class MLPCheckpointContext:
    """Stateless gradient checkpointing on CUDA-resident layer.mlp only (preserves accelerate offload hooks
    and avoids touching self_attn pass-counter hooks)."""

    def __init__(self, llm: nn.Module):
        self.llm = llm
        self.saved: list[tuple[nn.Module, bool, Any]] = []

    def __enter__(self):
        for layer in self.llm.layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            had_inst = "forward" in mlp.__dict__
            orig_fwd = mlp.__dict__.get("forward", None)
            base_fwd = mlp.forward
            self.saved.append((mlp, had_inst, orig_fwd))

            def _mk_ckpt_fwd(orig_fn):
                def _ckpt_forward(self_mlp, hidden_states, *args, **kwargs):
                    if (
                        torch.is_grad_enabled()
                        and torch.is_tensor(hidden_states)
                        and hidden_states.requires_grad
                        and hidden_states.is_cuda
                    ):
                        if not args and not kwargs:
                            return grad_checkpoint(orig_fn, hidden_states, use_reentrant=False)
                        return grad_checkpoint(lambda h: orig_fn(h, *args, **kwargs), hidden_states, use_reentrant=False)
                    return orig_fn(hidden_states, *args, **kwargs)
                return _ckpt_forward

            mlp.forward = types.MethodType(_mk_ckpt_fwd(base_fwd), mlp)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for mlp, had_inst, orig_fwd in self.saved:
            if had_inst:
                mlp.forward = orig_fwd
            elif "forward" in mlp.__dict__:
                del mlp.__dict__["forward"]
        self.saved.clear()
        return False


# ------------------------------------------------------------------------------
# 1. Built-In Rich Zero-Dependency Corpus (24 Disjoint Held-Out Eval + 200 Train)
# ------------------------------------------------------------------------------
HELD_OUT_EVAL_TEXTS: list[tuple[str, str]] = [
    # --- 8 Competition Math Derivations (260-420 tokens each) ---
    (
        "eval_math_01_crt",
        "Problem: Find the smallest positive integer n such that n == 3 (mod 7), n == 5 (mod 11), "
        "and n == 9 (mod 13), and then prove uniqueness modulo 1001.\n"
        "Solution: Since 7, 11, and 13 are pairwise coprime primes, their product is M = 7 * 11 * 13 = 1001. "
        "By the Chinese Remainder Theorem, there is a unique residue class modulo 1001 satisfying all three congruences. "
        "First solve the pair n == 3 (mod 7) and n == 5 (mod 11). Write n = 11k + 5. "
        "Substituting into the first congruence gives 11k + 5 == 3 (mod 7), so 4k == -2 == 5 (mod 7). "
        "Since 4 * 2 = 8 == 1 (mod 7), multiply both sides by 2 to obtain k == 10 == 3 (mod 7). "
        "Thus k = 7m + 3, which yields n = 11(7m + 3) + 5 = 77m + 38. "
        "Next enforce the third congruence 77m + 38 == 9 (mod 13). "
        "Reduce coefficients modulo 13: 77 = 5 * 13 + 12 == -1 (mod 13), and 38 = 3 * 13 - 1 == -1 (mod 13). "
        "Therefore -m - 1 == 9 (mod 13), so -m == 10 (mod 13) and m == -10 == 3 (mod 13). "
        "Writing m = 13t + 3 gives n = 77(13t + 3) + 38 = 1001t + 231 + 38 = 1001t + 269. "
        "Verification: 269 = 38 * 7 + 3, 269 = 24 * 11 + 5, and 269 = 20 * 13 + 9. "
        "If another integer n' satisfies the same three congruences, then n' - n is divisible by 7, 11, and 13. "
        "Because gcd(7, 11) = gcd(7, 13) = gcd(11, 13) = 1, their least common multiple is 1001, so 1001 divides n' - n. "
        "Hence 269 is the unique smallest positive solution, and every solution has the form 269 + 1001t for integer t >= 0.",
    ),
    (
        "eval_math_02_catalan",
        "Problem: Derive the closed-form formula for the n-th Catalan number C_n using Andre's reflection principle, "
        "and verify it for n = 5 by listing the recurrence terms.\n"
        "Solution: Model a valid parenthesization of n pairs as a lattice path from (0, 0) to (2n, 0) taking steps "
        "U = (+1, +1) and D = (+1, -1) that never drops below the horizontal line y = 0. "
        "The total number of unconstrained paths from (0, 0) to (2n, 0) consists of choosing n positions for U steps "
        "out of 2n total steps, which equals binomial(2n, n). "
        "Call a path bad if it touches the line y = -1 at least once. For any bad path, locate the first index k where "
        "the path hits y = -1. Reflect the entire suffix after step k across the line y = -1, swapping every subsequent "
        "U step with a D step and vice versa. Because the original path ended at y = 0, which is 1 unit above y = -1, "
        "the reflected path ends at y = -2, which is 1 unit below y = -1. "
        "Conversely, any path from (0, 0) to (2n, -2) must cross y = -1 at least once by discrete continuity; reflecting "
        "the suffix after its first visit to y = -1 uniquely recovers a bad path to (2n, 0). "
        "A path from (0, 0) to (2n, -2) contains n - 1 U steps and n + 1 D steps, so there are binomial(2n, n - 1) bad paths. "
        "Subtracting gives C_n = binomial(2n, n) - binomial(2n, n - 1) = (1 / (n + 1)) * binomial(2n, n). "
        "Check via recurrence C_{k+1} = sum_{i=0}^{k} C_i C_{k-i}: C_0 = 1, C_1 = 1, C_2 = 2, C_3 = 5, C_4 = 14, "
        "and C_5 = 1*14 + 1*5 + 2*2 + 5*1 + 14*1 = 42. Formula check: (1/6) * binomial(10, 5) = 252 / 6 = 42.",
    ),
    (
        "eval_math_03_eigen",
        "Problem: Let A be a 3x3 real symmetric matrix with trace 12, sum of principal 2x2 minors equal to 41, "
        "and determinant 42. Determine all eigenvalues of A and compute trace(A^3) and trace(A^{-1}).\n"
        "Solution: The characteristic polynomial of a 3x3 matrix A is p(lambda) = lambda^3 - e_1 lambda^2 + e_2 lambda - e_3, "
        "where e_1 = trace(A) = 12, e_2 = 41 is the sum of principal 2x2 minors, and e_3 = det(A) = 42. "
        "Thus we solve lambda^3 - 12 lambda^2 + 41 lambda - 42 = 0. "
        "By the Rational Root Theorem, integer roots must divide 42, so we test divisors +-1, +-2, +-3, +-6, +-7. "
        "Testing lambda = 2: 8 - 48 + 82 - 42 = 0, so (lambda - 2) is a factor. "
        "Dividing the cubic by (lambda - 2) gives lambda^2 - 10 lambda + 21 = 0, which factors cleanly as (lambda - 3)(lambda - 7) = 0. "
        "Therefore the eigenvalues of A are lambda_1 = 2, lambda_2 = 3, and lambda_3 = 7. "
        "Since A is real symmetric, it is orthogonally diagonalizable, so A^3 has eigenvalues 2^3 = 8, 3^3 = 27, and 7^3 = 343. "
        "Hence trace(A^3) = 8 + 27 + 343 = 378. We can verify this via Newton's identities: "
        "p_1 = 12, p_2 = e_1 p_1 - 2 e_2 = 144 - 82 = 62 (check: 4 + 9 + 49 = 62), "
        "and p_3 = e_1 p_2 - e_2 p_1 + 3 e_3 = 12 * 62 - 41 * 12 + 126 = 744 - 492 + 126 = 378. "
        "Finally, because det(A) = 42 != 0, A is invertible and A^{-1} has eigenvalues 1/2, 1/3, and 1/7. "
        "Therefore trace(A^{-1}) = 1/2 + 1/3 + 1/7 = (21 + 14 + 6) / 42 = 41 / 42, which equals e_2 / e_3 as expected.",
    ),
    (
        "eval_math_04_markov",
        "Problem: A fair six-sided die is rolled repeatedly until the sequence 6-5-6 appears as three consecutive rolls. "
        "Compute the expected number of rolls required using martingale stopping times.\n"
        "Solution: Imagine a casino where before every roll t = 1, 2, 3, ..., a fresh gambler arrives with $1 and bets "
        "the entire bankroll on the first target digit 6 at fair 6-to-1 odds. If roll t is 6, the gambler now holds $6 "
        "and bets all $6 on roll t + 1 being 5. If roll t + 1 is 5, the gambler holds $36 and bets all $36 on roll t + 2 "
        "being 6. If roll t + 2 is 6, the gambler wins $216 and stops. Whenever a bet fails, the gambler loses everything "
        "and exits. Because every individual wager is fair, the total net profit across all gamblers after T rolls is a "
        "martingale with zero expectation. Let tau be the stopping time when 6-5-6 first occurs. "
        "Since E[tau] < infinity and increments are bounded, the Optional Stopping Theorem guarantees that "
        "E[total payout at tau] = E[total stakes wagered up to tau] = E[tau], because exactly $1 enters each round. "
        "At the exact stopping time tau, the last three rolls are 6, 5, 6. Which gamblers hold nonzero wealth at tau? "
        "First, the gambler who entered at step tau - 2 bet on 6, then 5, then 6, winning all three bets for $216. "
        "Second, the gambler who entered at step tau - 1 saw 5 first (needed 6), so that gambler was wiped out immediately. "
        "Third, the gambler who entered at step tau bet $1 on 6 and won, holding $6 at the moment the game stops. "
        "All earlier gamblers who entered before tau - 2 must already have lost, otherwise 6-5-6 would have occurred earlier. "
        "Thus the deterministic total payout at tau is 216 + 6 = 222, so E[tau] = 222 rolls.",
    ),
    (
        "eval_math_05_integral",
        "Problem: Evaluate the improper integral I(a) = integral from 0 to infinity of (sin(a*x) / x) * exp(-x) dx "
        "for real parameter a > 0, using differentiation under the integral sign.\n"
        "Solution: For any a >= 0, note that |sin(a*x) / x| <= a for all x > 0, so the integrand is dominated by a * exp(-x), "
        "which is integrable on [0, infinity). Thus I(a) converges absolutely and uniformly on compact subsets of [0, infinity). "
        "Differentiating with respect to a under the integral sign is justified by the dominated convergence theorem because "
        "|cos(a*x) * exp(-x)| <= exp(-x). We obtain I'(a) = integral from 0 to infinity of cos(a*x) * exp(-x) dx. "
        "Evaluate I'(a) via complex exponentials: cos(a*x) * exp(-x) = Re(exp((-1 + i*a)*x)). "
        "Integrating from 0 to infinity gives Re( [exp((-1 + i*a)*x) / (-1 + i*a)]_0^inf ) = Re( 1 / (1 - i*a) ). "
        "Multiply numerator and denominator by (1 + i*a): (1 + i*a) / (1 + a^2), whose real part is 1 / (1 + a^2). "
        "Therefore I'(a) = 1 / (1 + a^2) for all a >= 0. "
        "Integrating with respect to a gives I(a) = arctan(a) + C for some constant C. "
        "At a = 0, sin(0) = 0 identically, so I(0) = 0, which forces C = 0. "
        "Hence I(a) = arctan(a). As a bonus sanity check, letting a -> infinity and substituting u = a*x recovers the "
        "famous Dirichlet integral: integral from 0 to infinity of sin(u) / u du = lim_{a -> inf} arctan(a) = pi / 2. "
        "At a = 1, the integral equals arctan(1) = pi / 4.",
    ),
    (
        "eval_math_06_recurrence",
        "Problem: Solve the linear inhomogeneous recurrence a_n = 5 a_{n-1} - 6 a_{n-2} + 4 * 2^n for n >= 2 "
        "with initial conditions a_0 = 1 and a_1 = 7, and verify a_2, a_3, and a_4.\n"
        "Solution: First solve the homogeneous recurrence h_n - 5 h_{n-1} + 6 h_{n-2} = 0. "
        "Its characteristic equation is r^2 - 5r + 6 = (r - 2)(r - 3) = 0, with roots r = 2 and r = 3. "
        "Therefore the homogeneous solution is h_n = A * 2^n + B * 3^n. "
        "Notice that the forcing term 4 * 2^n shares base 2 with a simple root of the characteristic polynomial, "
        "so we must multiply the ansatz by n and try a particular solution p_n = C * n * 2^n. "
        "Substitute p_n into the recurrence: "
        "C * n * 2^n - 5 * C * (n - 1) * 2^{n-1} + 6 * C * (n - 2) * 2^{n-2} = 4 * 2^n. "
        "Divide both sides by 2^{n-2}: 4 C n - 10 C (n - 1) + 6 C (n - 2) = 16. "
        "Collect terms: (4 - 10 + 6) C n + (10 - 12) C = 16, which simplifies to -2 C = 16, giving C = -8. "
        "Thus the general solution is a_n = (A - 8n) * 2^n + B * 3^n. "
        "Apply initial conditions: at n = 0, A + B = 1; at n = 1, (A - 8) * 2 + 3 B = 7, so 2A + 3B = 23. "
        "Substitute B = 1 - A: 2A + 3 - 3A = 23, hence -A = 20, A = -20, and B = 21. "
        "Closed form: a_n = 21 * 3^n - (20 + 8n) * 2^n. "
        "Direct recurrence check: a_2 = 5*7 - 6*1 + 16 = 45; formula gives 21*9 - 36*4 = 189 - 144 = 45. "
        "a_3 = 5*45 - 6*7 + 32 = 215; formula gives 21*27 - 44*8 = 567 - 352 = 215. "
        "a_4 = 5*215 - 6*45 + 64 = 869; formula gives 21*81 - 52*16 = 1701 - 832 = 869.",
    ),
    (
        "eval_math_07_inequality",
        "Problem: For positive real numbers x, y, z satisfying x + y + z = 3, prove that "
        "x^2 / (x + 2y^2) + y^2 / (y + 2z^2) + z^2 / (z + 2x^2) >= 1, and determine all equality cases.\n"
        "Solution: Apply the Engel form of Cauchy-Schwarz (Titu's Lemma) after rewriting each fraction or apply "
        "reverse Cauchy-Schwarz via the identity x^2 / (x + 2y^2) = x - (2 x y^2) / (x + 2 y^2). "
        "Let us use the subtraction trick, which avoids awkward cross terms cleanly. "
        "Summing cyclically over (x, y, z) gives LHS = (x + y + z) - 2 * sum_{cyc} (x y^2) / (x + 2 y^2) "
        "= 3 - 2 * sum_{cyc} (x y^2) / (x + 2 y^2). "
        "Thus it suffices to prove that sum_{cyc} (x y^2) / (x + 2 y^2) <= 1. "
        "By the three-term AM-GM inequality on each denominator: "
        "x + 2 y^2 = x + y^2 + y^2 >= 3 * (x * y^4)^{1/3}. "
        "Therefore (x y^2) / (x + 2 y^2) <= (x y^2) / (3 * x^{1/3} y^{4/3}) = (1/3) * x^{2/3} y^{2/3}. "
        "Summing cyclically gives sum_{cyc} (x y^2) / (x + 2 y^2) <= (1/3) * ((xy)^{2/3} + (yz)^{2/3} + (zx)^{2/3}). "
        "Now apply AM-GM again to each term (xy)^{2/3} = (xy * xy * 1)^{1/3} <= (2 xy + 1) / 3? Wait: check equality at x=y=z=1! "
        "Yes, at x=y=z=1, (2*1 + 1)/3 = 1! Even tighter: by power-mean / Holder, "
        "(xy)^{2/3} + (yz)^{2/3} + (zx)^{2/3} <= 3^{1/3} * (xy + yz + zx)^{2/3}. "
        "Since 3(xy + yz + zx) <= (x + y + z)^2 = 9, we have xy + yz + zx <= 3, so "
        "3^{1/3} * (xy + yz + zx)^{2/3} <= 3^{1/3} * 3^{2/3} = 3. "
        "Dividing by 3 yields sum_{cyc} (x y^2)/(x + 2y^2) <= 1, so LHS >= 3 - 2 = 1. "
        "Equality holds iff x = y^2, y = z^2, z = x^2 and x = y = z, uniquely at (x, y, z) = (1, 1, 1).",
    ),
    (
        "eval_math_08_graph_euler",
        "Problem: A connected planar graph has 12 vertices, and every face in its planar embedding is bounded by "
        "either a triangle (3 edges) or a pentagon (5 edges). Suppose there are exactly 8 triangular faces and "
        "every vertex has degree at least 3. Find the number of pentagonal faces and total edges.\n"
        "Solution: Let V = 12 be the number of vertices, E the number of edges, F_3 = 8 the number of triangular faces, "
        "and F_5 the number of pentagonal faces. Total faces F = F_3 + F_5 = 8 + F_5. "
        "By Euler's polyhedral formula for connected planar graphs, V - E + F = 2, so 12 - E + 8 + F_5 = 2, "
        "which simplifies to E = 18 + F_5. "
        "Next apply the face-edge handshaking identity: every edge lies on the boundary of exactly two faces "
        "(assuming a 2-connected embedding without bridges; if bridges existed they would still contribute 2 to the sum "
        "of face boundary lengths). Therefore 2E = 3 F_3 + 5 F_5 = 24 + 5 F_5. "
        "Substitute E = 18 + F_5 into this equation: 2(18 + F_5) = 24 + 5 F_5, giving 36 + 2 F_5 = 24 + 5 F_5. "
        "Solving gives 3 F_5 = 12, hence F_5 = 4 pentagonal faces! "
        "Then E = 18 + 4 = 22 edges and F = 8 + 4 = 12 faces. "
        "Check vertex degree constraint: the sum of vertex degrees is 2E = 44 across V = 12 vertices, "
        "giving an average degree of 44 / 12 = 3.667 >= 3, which is realizable (for example, 8 vertices of degree 4 "
        "and 4 vertices of degree 3: 8*4 + 4*3 = 44). "
        "Euler check: V - E + F = 12 - 22 + 12 = 2, and face-edge check: 3*8 + 5*4 = 44 = 2*22.",
    ),
    # --- 8 Rich Code Implementations (Python, C++, CUDA, SQL, Rust) ---
    (
        "eval_code_01_segtree",
        "Write a production-ready iterative segment tree in Python supporting range sum queries and lazy range addition "
        "updates in O(log n) time, including a self-test against a naive reference implementation.\n"
        "```python\n"
        "class LazySegmentTree:\n"
        "    def __init__(self, values: list[int]):\n"
        "        self.n = len(values)\n"
        "        self.size = 1\n"
        "        self.height = 0\n"
        "        while self.size < self.n:\n"
        "            self.size <<= 1\n"
        "            self.height += 1\n"
        "        self.tree = [0] * (2 * self.size)\n"
        "        self.lazy = [0] * self.size\n"
        "        self.length = [1] * (2 * self.size)\n"
        "        for i, v in enumerate(values):\n"
        "            self.tree[self.size + i] = v\n"
        "        for idx in range(self.size - 1, 0, -1):\n"
        "            self.tree[idx] = self.tree[2 * idx] + self.tree[2 * idx + 1]\n"
        "            self.length[idx] = self.length[2 * idx] + self.length[2 * idx + 1]\n\n"
        "    def _apply(self, idx: int, delta: int) -> None:\n"
        "        self.tree[idx] += delta * self.length[idx]\n"
        "        if idx < self.size:\n"
        "            self.lazy[idx] += delta\n\n"
        "    def _push(self, idx: int) -> None:\n"
        "        for shift in range(self.height, 0, -1):\n"
        "            parent = idx >> shift\n"
        "            if self.lazy[parent] != 0:\n"
        "                d = self.lazy[parent]\n"
        "                self._apply(2 * parent, d)\n"
        "                self._apply(2 * parent + 1, d)\n"
        "                self.lazy[parent] = 0\n\n"
        "    def _pull(self, idx: int) -> None:\n"
        "        while idx > 1:\n"
        "            idx >>= 1\n"
        "            self.tree[idx] = (\n"
        "                self.tree[2 * idx] + self.tree[2 * idx + 1] + self.lazy[idx] * self.length[idx]\n"
        "            )\n\n"
        "    def range_add(self, left: int, right: int, delta: int) -> None:\n"
        "        l0 = left + self.size\n"
        "        r0 = right + self.size\n"
        "        l, r = l0, r0\n"
        "        while l < r:\n"
        "            if l & 1:\n"
        "                self._apply(l, delta)\n"
        "                l += 1\n"
        "            if r & 1:\n"
        "                r -= 1\n"
        "                self._apply(r, delta)\n"
        "            l >>= 1\n"
        "            r >>= 1\n"
        "        self._pull(l0)\n"
        "        self._pull(r0 - 1)\n\n"
        "    def range_sum(self, left: int, right: int) -> int:\n"
        "        l = left + self.size\n"
        "        r = right + self.size\n"
        "        self._push(l)\n"
        "        self._push(r - 1)\n"
        "        ans = 0\n"
        "        while l < r:\n"
        "            if l & 1:\n"
        "                ans += self.tree[l]\n"
        "                l += 1\n"
        "            if r & 1:\n"
        "                r -= 1\n"
        "                ans += self.tree[r]\n"
        "            l >>= 1\n"
        "            r >>= 1\n"
        "        return ans\n"
        "```",
    ),
    (
        "eval_code_02_tarjan",
        "Implement Tarjan's strongly connected components algorithm in Python without recursion so it handles deep "
        "graphs of 200,000 vertices without hitting Python's recursion limit.\n"
        "```python\n"
        "def tarjan_scc_iterative(num_nodes: int, adj: list[list[int]]) -> list[list[int]]:\n"
        "    index = [-1] * num_nodes\n"
        "    lowlink = [0] * num_nodes\n"
        "    on_stack = [False] * num_nodes\n"
        "    scc_stack: list[int] = []\n"
        "    components: list[list[int]] = []\n"
        "    timer = 0\n\n"
        "    for start in range(num_nodes):\n"
        "        if index[start] != -1:\n"
        "            continue\n"
        "        call_stack: list[tuple[int, int]] = [(start, 0)]\n"
        "        index[start] = lowlink[start] = timer\n"
        "        timer += 1\n"
        "        scc_stack.append(start)\n"
        "        on_stack[start] = True\n\n"
        "        while call_stack:\n"
        "            u, edge_pos = call_stack[-1]\n"
        "            neighbors = adj[u]\n"
        "            if edge_pos < len(neighbors):\n"
        "                call_stack[-1] = (u, edge_pos + 1)\n"
        "                v = neighbors[edge_pos]\n"
        "                if index[v] == -1:\n"
        "                    index[v] = lowlink[v] = timer\n"
        "                    timer += 1\n"
        "                    scc_stack.append(v)\n"
        "                    on_stack[v] = True\n"
        "                    call_stack.append((v, 0))\n"
        "                elif on_stack[v]:\n"
        "                    if index[v] < lowlink[u]:\n"
        "                        lowlink[u] = index[v]\n"
        "            else:\n"
        "                call_stack.pop()\n"
        "                if call_stack:\n"
        "                    parent = call_stack[-1][0]\n"
        "                    if lowlink[u] < lowlink[parent]:\n"
        "                        lowlink[parent] = lowlink[u]\n"
        "                if lowlink[u] == index[u]:\n"
        "                    comp: list[int] = []\n"
        "                    while True:\n"
        "                        w = scc_stack.pop()\n"
        "                        on_stack[w] = False\n"
        "                        comp.append(w)\n"
        "                        if w == u:\n"
        "                            break\n"
        "                    components.append(comp)\n"
        "    return components\n"
        "```",
    ),
    (
        "eval_code_03_cuda_rmsnorm",
        "Write a clean warp-reduced CUDA kernel for fused RMSNorm on BF16 rows with float32 accumulation, "
        "explaining thread-block mapping and shared-memory synchronization.\n"
        "```cuda\n"
        "#include <cuda_bf16.h>\n"
        "#include <cuda_runtime.h>\n\n"
        "__device__ __forceinline__ float warp_reduce_sum(float val) {\n"
        "    #pragma unroll\n"
        "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
        "        val += __shfl_down_sync(0xffffffffu, val, offset);\n"
        "    }\n"
        "    return val;\n"
        "}\n\n"
        "__global__ void rmsnorm_bf16_kernel(\n"
        "    const __nv_bfloat16* __restrict__ x,\n"
        "    const __nv_bfloat16* __restrict__ weight,\n"
        "    __nv_bfloat16* __restrict__ out,\n"
        "    int hidden_dim,\n"
        "    float eps\n"
        ") {\n"
        "    const int row = blockIdx.x;\n"
        "    const int tid = threadIdx.x;\n"
        "    const int stride = blockDim.x;\n"
        "    const __nv_bfloat16* x_row = x + (size_t)row * hidden_dim;\n"
        "    __nv_bfloat16* y_row = out + (size_t)row * hidden_dim;\n\n"
        "    float sum_sq = 0.0f;\n"
        "    for (int c = tid; c < hidden_dim; c += stride) {\n"
        "        float v = __bfloat162float(x_row[c]);\n"
        "        sum_sq += v * v;\n"
        "    }\n"
        "    sum_sq = warp_reduce_sum(sum_sq);\n\n"
        "    __shared__ float warp_sums[32];\n"
        "    const int lane = tid & 31;\n"
        "    const int warp_id = tid >> 5;\n"
        "    if (lane == 0) warp_sums[warp_id] = sum_sq;\n"
        "    __syncthreads();\n\n"
        "    __shared__ float inv_rms;\n"
        "    if (warp_id == 0) {\n"
        "        int num_warps = (blockDim.x + 31) >> 5;\n"
        "        float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;\n"
        "        block_sum = warp_reduce_sum(block_sum);\n"
        "        if (lane == 0) {\n"
        "            inv_rms = rsqrtf(block_sum / (float)hidden_dim + eps);\n"
        "        }\n"
        "    }\n"
        "    __syncthreads();\n\n"
        "    const float scale = inv_rms;\n"
        "    for (int c = tid; c < hidden_dim; c += stride) {\n"
        "        float v = __bfloat162float(x_row[c]) * scale;\n"
        "        float w = __bfloat162float(weight[c]);\n"
        "        y_row[c] = __float2bfloat16(v * w);\n"
        "    }\n"
        "}\n"
        "```",
    ),
    (
        "eval_code_04_bpe_merge",
        "Write a fast Python byte-pair encoding trainer using a max-heap and doubly-linked token indices so "
        "repeated pair frequency updates avoid rescanning the full corpus on every merge.\n"
        "```python\n"
        "import heapq\n"
        "from collections import defaultdict\n\n"
        "def train_bpe_fast(corpus: list[list[int]], num_merges: int, next_id: int = 256) -> list[tuple[int, int, int]]:\n"
        "    # Flatten corpus into linked nodes separated by sentinel -1 boundaries\n"
        "    tokens: list[int] = []\n"
        "    prev_idx: list[int] = []\n"
        "    next_idx: list[int] = []\n"
        "    alive: list[bool] = []\n"
        "    for seq in corpus:\n"
        "        start = len(tokens)\n"
        "        for i, tok in enumerate(seq):\n"
        "            idx = len(tokens)\n"
        "            tokens.append(tok)\n"
        "            prev_idx.append(idx - 1 if i > 0 else -1)\n"
        "            next_idx.append(idx + 1 if i + 1 < len(seq) else -1)\n"
        "            alive.append(True)\n\n"
        "    pair_pos: dict[tuple[int, int], set[int]] = defaultdict(set)\n"
        "    for i in range(len(tokens)):\n"
        "        nxt = next_idx[i]\n"
        "        if nxt != -1:\n"
        "            pair_pos[(tokens[i], tokens[nxt])].add(i)\n\n"
        "    heap = [(-len(pos), pair) for pair, pos in pair_pos.items() if pos]\n"
        "    heapq.heapify(heap)\n"
        "    merges: list[tuple[int, int, int]] = []\n\n"
        "    for _ in range(num_merges):\n"
        "        best_pair = None\n"
        "        while heap:\n"
        "            neg_cnt, pair = heapq.heappop(heap)\n"
        "            actual = len(pair_pos.get(pair, ()))\n"
        "            if actual == -neg_cnt and actual > 0:\n"
        "                best_pair = pair\n"
        "                break\n"
        "        if best_pair is None:\n"
        "            break\n"
        "        new_tok = next_id\n"
        "        next_id += 1\n"
        "        merges.append((best_pair[0], best_pair[1], new_tok))\n"
        "        positions = sorted(pair_pos.pop(best_pair))\n"
        "        touched: set[tuple[int, int]] = set()\n"
        "        for i in positions:\n"
        "            j = next_idx[i]\n"
        "            if not alive[i] or j == -1 or not alive[j]:\n"
        "                continue\n"
        "            if (tokens[i], tokens[j]) != best_pair:\n"
        "                continue\n"
        "            p = prev_idx[i]\n"
        "            q = next_idx[j]\n"
        "            if p != -1:\n"
        "                old_l = (tokens[p], tokens[i])\n"
        "                pair_pos[old_l].discard(p)\n"
        "                touched.add(old_l)\n"
        "            if q != -1:\n"
        "                old_r = (tokens[j], tokens[q])\n"
        "                pair_pos[old_r].discard(j)\n"
        "                touched.add(old_r)\n"
        "            tokens[i] = new_tok\n"
        "            alive[j] = False\n"
        "            next_idx[i] = q\n"
        "            if q != -1:\n"
        "                prev_idx[q] = i\n"
        "            if p != -1:\n"
        "                new_l = (tokens[p], new_tok)\n"
        "                pair_pos[new_l].add(p)\n"
        "                touched.add(new_l)\n"
        "            if q != -1:\n"
        "                new_r = (new_tok, tokens[q])\n"
        "                pair_pos[new_r].add(i)\n"
        "                touched.add(new_r)\n"
        "        for pair in touched:\n"
        "            cnt = len(pair_pos[pair])\n"
        "            if cnt > 0:\n"
        "                heapq.heappush(heap, (-cnt, pair))\n"
        "    return merges\n"
        "```",
    ),
    (
        "eval_code_05_ring_buffer",
        "Implement a lock-free single-producer single-consumer (SPSC) ring buffer in C++20 with acquire-release "
        "atomics and cache-line padding to eliminate false sharing.\n"
        "```cpp\n"
        "#include <atomic>\n"
        "#include <cstddef>\n"
        "#include <new>\n"
        "#include <optional>\n"
        "#include <vector>\n\n"
        "template <typename T>\n"
        "class SpscRingBuffer {\n"
        "public:\n"
        "    explicit SpscRingBuffer(size_t capacity_pow2)\n"
        "        : mask_(capacity_pow2 - 1), buffer_(capacity_pow2) {}\n\n"
        "    bool try_push(const T& item) {\n"
        "        const size_t head = head_.load(std::memory_order_relaxed);\n"
        "        const size_t next = head + 1;\n"
        "        if (next - cached_tail_ > buffer_.size()) {\n"
        "            cached_tail_ = tail_.load(std::memory_order_acquire);\n"
        "            if (next - cached_tail_ > buffer_.size()) {\n"
        "                return false;\n"
        "            }\n"
        "        }\n"
        "        buffer_[head & mask_] = item;\n"
        "        head_.store(next, std::memory_order_release);\n"
        "        return true;\n"
        "    }\n\n"
        "    std::optional<T> try_pop() {\n"
        "        const size_t tail = tail_.load(std::memory_order_relaxed);\n"
        "        if (tail == cached_head_) {\n"
        "            cached_head_ = head_.load(std::memory_order_acquire);\n"
        "            if (tail == cached_head_) {\n"
        "                return std::nullopt;\n"
        "            }\n"
        "        }\n"
        "        T value = std::move(buffer_[tail & mask_]);\n"
        "        tail_.store(tail + 1, std::memory_order_release);\n"
        "        return value;\n"
        "    }\n\n"
        "private:\n"
        "    static constexpr size_t kCacheLine = 64;\n"
        "    const size_t mask_;\n"
        "    std::vector<T> buffer_;\n"
        "    alignas(kCacheLine) std::atomic<size_t> head_{0};\n"
        "    alignas(kCacheLine) size_t cached_tail_{0};\n"
        "    alignas(kCacheLine) std::atomic<size_t> tail_{0};\n"
        "    alignas(kCacheLine) size_t cached_head_{0};\n"
        "};\n"
        "```",
    ),
    (
        "eval_code_06_dinic",
        "Write Dinic's maximum flow algorithm in Python using BFS level graphs and current-arc DFS pointers, "
        "achieving O(E * sqrt(V)) on unit networks and O(V^2 * E) in general.\n"
        "```python\n"
        "from collections import deque\n\n"
        "class Dinic:\n"
        "    def __init__(self, n: int):\n"
        "        self.n = n\n"
        "        self.graph: list[list[list[int]]] = [[] for _ in range(n)]\n\n"
        "    def add_edge(self, u: int, v: int, cap: int) -> None:\n"
        "        fwd = [v, cap, len(self.graph[v])]\n"
        "        rev = [u, 0, len(self.graph[u])]\n"
        "        self.graph[u].append(fwd)\n"
        "        self.graph[v].append(rev)\n\n"
        "    def _bfs(self, src: int, sink: int, level: list[int]) -> bool:\n"
        "        for i in range(self.n):\n"
        "            level[i] = -1\n"
        "        level[src] = 0\n"
        "        q = deque([src])\n"
        "        while q:\n"
        "            u = q.popleft()\n"
        "            for v, cap, _ in self.graph[u]:\n"
        "                if cap > 0 and level[v] == -1:\n"
        "                    level[v] = level[u] + 1\n"
        "                    q.append(v)\n"
        "        return level[sink] != -1\n\n"
        "    def _dfs(self, u: int, sink: int, pushed: int, level: list[int], ptr: list[int]) -> int:\n"
        "        if u == sink or pushed == 0:\n"
        "            return pushed\n"
        "        edges = self.graph[u]\n"
        "        while ptr[u] < len(edges):\n"
        "            edge = edges[ptr[u]]\n"
        "            v, cap, rev_idx = edge\n"
        "            if cap > 0 and level[v] == level[u] + 1:\n"
        "                tr = self._dfs(v, sink, min(pushed, cap), level, ptr)\n"
        "                if tr > 0:\n"
        "                    edge[1] -= tr\n"
        "                    self.graph[v][rev_idx][1] += tr\n"
        "                    return tr\n"
        "            ptr[u] += 1\n"
        "        return 0\n\n"
        "    def max_flow(self, src: int, sink: int) -> int:\n"
        "        flow = 0\n"
        "        level = [-1] * self.n\n"
        "        INF = 10**18\n"
        "        while self._bfs(src, sink, level):\n"
        "            ptr = [0] * self.n\n"
        "            while True:\n"
        "                pushed = self._dfs(src, sink, INF, level, ptr)\n"
        "                if pushed == 0:\n"
        "                    break\n"
        "                flow += pushed\n"
        "        return flow\n"
        "```",
    ),
    (
        "eval_code_07_sql_analytics",
        "Write an ANSI SQL query that detects user sessions with a 30-minute inactivity gap, computes per-session "
        "funnel conversion metrics, and ranks the top 3 acquisition channels by 7-day rolling revenue.\n"
        "```sql\n"
        "WITH ordered_events AS (\n"
        "    SELECT\n"
        "        user_id,\n"
        "        channel,\n"
        "        event_type,\n"
        "        event_ts,\n"
        "        COALESCE(order_amount, 0.0) AS order_amount,\n"
        "        LAG(event_ts) OVER (PARTITION BY user_id ORDER BY event_ts) AS prev_ts\n"
        "    FROM raw_clickstream\n"
        "    WHERE event_ts >= CURRENT_DATE - INTERVAL '30 days'\n"
        "),\n"
        "session_flags AS (\n"
        "    SELECT\n"
        "        *,\n"
        "        CASE\n"
        "            WHEN prev_ts IS NULL OR event_ts - prev_ts > INTERVAL '30 minutes' THEN 1\n"
        "            ELSE 0\n"
        "        END AS is_new_session\n"
        "    FROM ordered_events\n"
        "),\n"
        "sessionized AS (\n"
        "    SELECT\n"
        "        *,\n"
        "        SUM(is_new_session) OVER (PARTITION BY user_id ORDER BY event_ts ROWS UNBOUNDED PRECEDING) AS session_num\n"
        "    FROM session_flags\n"
        "),\n"
        "daily_channel AS (\n"
        "    SELECT\n"
        "        CAST(event_ts AS DATE) AS event_day,\n"
        "        channel,\n"
        "        COUNT(DISTINCT CONCAT(user_id, '-', session_num)) AS total_sessions,\n"
        "        COUNT(DISTINCT CASE WHEN event_type = 'purchase' THEN CONCAT(user_id, '-', session_num) END) AS converted_sessions,\n"
        "        SUM(CASE WHEN event_type = 'purchase' THEN order_amount ELSE 0.0 END) AS daily_revenue\n"
        "    FROM sessionized\n"
        "    GROUP BY 1, 2\n"
        "),\n"
        "rolling AS (\n"
        "    SELECT\n"
        "        event_day,\n"
        "        channel,\n"
        "        total_sessions,\n"
        "        converted_sessions,\n"
        "        ROUND(100.0 * converted_sessions / NULLIF(total_sessions, 0), 2) AS conv_rate_pct,\n"
        "        SUM(daily_revenue) OVER (\n"
        "            PARTITION BY channel ORDER BY event_day\n"
        "            RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW\n"
        "        ) AS rev_7d\n"
        "    FROM daily_channel\n"
        "),\n"
        "ranked AS (\n"
        "    SELECT *, DENSE_RANK() OVER (PARTITION BY event_day ORDER BY rev_7d DESC) AS rnk\n"
        "    FROM rolling\n"
        ")\n"
        "SELECT event_day, channel, total_sessions, conv_rate_pct, rev_7d, rnk\n"
        "FROM ranked\n"
        "WHERE rnk <= 3\n"
        "ORDER BY event_day DESC, rnk ASC;\n"
        "```",
    ),
    (
        "eval_code_08_rust_trie",
        "Write an idiomatic Rust radix-compressed prefix trie supporting insert, exact lookup, and top-k autocomplete "
        "suggestions ordered by frequency.\n"
        "```rust\n"
        "use std::collections::{BTreeMap, BinaryHeap};\n"
        "use std::cmp::Reverse;\n\n"
        "#[derive(Default)]\n"
        "struct TrieNode {\n"
        "    children: BTreeMap<char, TrieNode>,\n"
        "    freq: u64,\n"
        "}\n\n"
        "#[derive(Default)]\n"
        "pub struct AutocompleteTrie {\n"
        "    root: TrieNode,\n"
        "}\n\n"
        "impl AutocompleteTrie {\n"
        "    pub fn insert(&mut self, word: &str, weight: u64) {\n"
        "        let mut cur = &mut self.root;\n"
        "        for ch in word.chars() {\n"
        "            cur = cur.children.entry(ch).or_default();\n"
        "        }\n"
        "        cur.freq = cur.freq.saturating_add(weight);\n"
        "    }\n\n"
        "    pub fn get_frequency(&self, word: &str) -> u64 {\n"
        "        let mut cur = &self.root;\n"
        "        for ch in word.chars() {\n"
        "            match cur.children.get(&ch) {\n"
        "                Some(next) => cur = next,\n"
        "                None => return 0,\n"
        "            }\n"
        "        }\n"
        "        cur.freq\n"
        "    }\n\n"
        "    pub fn top_k(&self, prefix: &str, k: usize) -> Vec<(String, u64)> {\n"
        "        if k == 0 { return Vec::new(); }\n"
        "        let mut cur = &self.root;\n"
        "        for ch in prefix.chars() {\n"
        "            match cur.children.get(&ch) {\n"
        "                Some(next) => cur = next,\n"
        "                None => return Vec::new(),\n"
        "            }\n"
        "        }\n"
        "        let mut buf = prefix.to_string();\n"
        "        let mut heap: BinaryHeap<Reverse<(u64, String)>> = BinaryHeap::new();\n"
        "        Self::dfs(cur, &mut buf, k, &mut heap);\n"
        "        let mut out: Vec<(String, u64)> = heap.into_iter().map(|Reverse((f, s))| (s, f)).collect();\n"
        "        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));\n"
        "        out\n"
        "    }\n\n"
        "    fn dfs(node: &TrieNode, buf: &mut String, k: usize, heap: &mut BinaryHeap<Reverse<(u64, String)>>) {\n"
        "        if node.freq > 0 {\n"
        "            heap.push(Reverse((node.freq, buf.clone())));\n"
        "            if heap.len() > k { heap.pop(); }\n"
        "        }\n"
        "        for (&ch, child) in &node.children {\n"
        "            buf.push(ch);\n"
        "            Self::dfs(child, buf, k, heap);\n"
        "            buf.pop();\n"
        "        }\n"
        "    }\n"
        "}\n"
        "```",
    ),
    # --- 8 Deep Reasoning / Systems / Architecture / Logic Explanations ---
    (
        "eval_reason_01_raft",
        "Question: Why does the Raft consensus algorithm forbid a newly elected leader from committing log entries "
        "from previous terms purely by counting replicas, and how does the Figure 8 scenario demonstrate the bug?\n"
        "Analysis: Suppose a 5-node cluster runs Raft. In term 2, leader S1 appends entry X at index 2 and replicates it "
        "only to S2 before crashing. In term 3, S5 is elected leader using votes from S3, S4, and S5, appends a conflicting "
        "entry Y at index 2 in term 3, and crashes before replicating Y. Next, in term 4, S1 returns and wins election with "
        "votes from S1, S2, S3, and S4. Now S1 replicates its old term-2 entry X to S3, so X is stored on a majority "
        "(S1, S2, S3). If Raft allowed S1 to commit entry X from term 2 merely because it is present on three servers, "
        "then S1 would apply X to its state machine and acknowledge the client. However, if S1 immediately crashes, "
        "S5 can still win a term-5 election with votes from S2, S3, S4, and S5! Why? Because Raft's election restriction "
        "compares the last log entry's term first: S5's last entry has term 3, whereas S2, S3, and S4 only have term 2 "
        "at index 2. Once elected in term 5, S5 overwrites index 2 on every follower with Y, violating State Machine Safety "
        "because committed entry X was erased! Raft prevents this subtle anomaly with a simple rule: a leader only commits "
        "entries from its OWN current term by counting replicas. Once a current-term entry at a higher index is replicated "
        "to a majority, all preceding entries (including old-term entries like X) are committed indirectly by the Log Matching "
        "Property, and no server with an older last term like S5 can ever win an election thereafter.",
    ),
    (
        "eval_reason_02_gpu_roofline",
        "Question: Explain why autoregressive single-batch LLM decoding is almost always memory-bandwidth bound on "
        "modern GPUs while long-context prefill transitions to compute-bound, and quantify the exact arithmetic intensity.\n"
        "Analysis: Consider a linear projection y = x W where W has shape (N, K) stored in b bytes per weight, and the "
        "batch contains M token rows. Total floating-point operations equal 2 * M * N * K (one multiply and one add per "
        "MAC). Total weight memory transferred from HBM/GDDR is approximately N * K * b bytes, plus activation traffic "
        "(M * K + M * N) * 2 bytes in BF16. When M is small relative to N and K, activation bytes are negligible compared "
        "to weight bytes, so the arithmetic intensity is simply AI = (2 * M * N * K) / (N * K * b) = 2 * M / b FLOP/byte. "
        "For single-sequence decode (M = 1) with BF16 weights (b = 2), AI = 1.0 FLOP/byte. Even with 4-bit quantization "
        "(b = 0.5), AI is only 4.0 FLOP/byte. Contrast this with a modern Blackwell or Hopper GPU whose dense BF16/FP8 "
        "Tensor Core ridge point is 250 to 500 FLOP/byte (for instance, 450 TFLOPS divided by 1.5 TB/s equals 300 FLOP/byte). "
        "Because 4.0 << 300, the Tensor Cores sit idle over 98% of the time waiting on weight reads; decode speed scales "
        "almost linearly with memory bandwidth divided by active bytes per token. During prefill, M jumps to 512..4096 "
        "tokens per chunk, lifting AI to 2 * 1024 / 0.5 = 4,096 FLOP/byte, well past the ridge point so Tensor Core "
        "throughput and collective communication dominate. Speculative decoding works precisely by turning M = 1 into "
        "M = 8..16 during verification, reusing each loaded weight across multiple draft tokens essentially for free.",
    ),
    (
        "eval_reason_03_mvcc",
        "Question: Compare Snapshot Isolation (SI) with Serializable Snapshot Isolation (SSI) in PostgreSQL, giving "
        "a concrete write-skew anomaly that SI permits and explaining how SSI's SIREAD locks detect it.\n"
        "Analysis: Under standard Snapshot Isolation, every transaction reads from a consistent point-in-time snapshot "
        "taken at transaction start, and concurrent writers are only aborted under the First-Committer-Wins rule when "
        "they modify the exact same row. This eliminates dirty reads, non-repeatable reads, and phantom reads on single "
        "rows, yet it allows write skew across two disjoint rows linked by a multi-row invariant. "
        "Classic example: a hospital requires at least one doctor on call for shift 42. Initially both Alice and Bob "
        "have on_call = true. Transaction T1 reads the count of on-call doctors (2) and updates Alice's row to false. "
        "Concurrently, Transaction T2 reads the same snapshot count (2) and updates Bob's row to false. Because T1 modifies "
        "Alice's row and T2 modifies Bob's row, their write sets are completely disjoint, so First-Committer-Wins allows "
        "both transactions to commit, leaving zero doctors on call! "
        "Serializable Snapshot Isolation (SSI) eliminates write skew without full two-phase locking by tracking "
        "rw-antidependency edges (T_a reads a version that T_b subsequently overwrites) using lightweight non-blocking "
        "SIREAD predicate locks. Cahill et al. proved that every non-serializable schedule under SI contains a dangerous "
        "structure consisting of two adjacent rw-antidependency edges T1 -> T2 -> T3 where T3 commits first. In the "
        "doctor example, T1 reads Bob's row (written by T2) and T2 reads Alice's row (written by T1), forming a mutual "
        "rw-conflict cycle. As soon as one commits, PostgreSQL aborts the second with serialization failure 40001.",
    ),
    (
        "eval_reason_04_kv_cache",
        "Question: Why do looped transformers with shared core weights face a quadratic-times-passes KV-cache pressure "
        "at long context, and why does zero-training KV-tying across passes fail without a pass-specific Q rotation?\n"
        "Analysis: In a standard transformer of L layers, every global attention layer stores its own Key and Value cache "
        "across sequence length N. In a looped transformer that executes a shared core of L_core layers across K recurrent "
        "passes (for example, 12 layers executed 3 times), each global layer inside the core sees a qualitatively different "
        "hidden representation on Pass 0, Pass 1, and Pass 2 because the recurrent residual stream refines features on every "
        "iteration. Consequently, native inference allocates K independent KV slots per looped global layer, multiplying "
        "global KV VRAM and long-context decode bandwidth by K. "
        "One might hope that K_1 and K_2 are nearly collinear with K_0 so Pass 1 and Pass 2 can simply reuse Pass 0's "
        "cached K_0 and V_0 without retraining. Empirically, however, cross-pass Key projections are nearly orthogonal "
        "(R^2 near zero): the shared W_K matrix maps the rotated hidden state h^(1) into a different subspace than h^(0), "
        "and W_Q maps h^(1) to query vectors aligned with K_1 rather than K_0. Replacing K_1 with K_0 causes attention "
        "dot-products Q_1 K_0^T to lose semantic alignment, collapsing attention entropy and spiking perplexity. "
        "Attaching a tiny zero-initialized pass-specific low-rank Q-rotation adapter (Delta W_Q^(p) = B_p A_p) on Pass 1 "
        "and Pass 2 solves this directly: it learns an orthogonal/low-rank coordinate transformation that re-aligns Pass p's "
        "queries to attend accurately over frozen Pass-0 Keys and Values while preserving 100% of Pass 0's representations.",
    ),
    (
        "eval_reason_05_speculative",
        "Question: Prove why speculative rejection sampling preserves the exact target distribution P even when the "
        "draft model Q is severely miscalibrated, and analyze what happens when Q assigns zero probability to a token.\n"
        "Analysis: Suppose at a given prefix, the target distribution is P(x) and the draft distribution is Q(x). "
        "The verifier draws a candidate token y from Q, then accepts y with probability alpha(y) = min(1, P(y) / Q(y)). "
        "If y is rejected, the verifier samples a replacement token from the adjusted residual distribution "
        "P_res(x) = max(0, P(x) - Q(x)) / Z, where Z = sum_z max(0, P(z) - Q(z)). "
        "First verify that the total rejection probability equals Z: "
        "P(reject) = sum_y Q(y) * (1 - min(1, P(y)/Q(y))) = sum_y (Q(y) - min(Q(y), P(y))) "
        "= 1 - sum_y min(Q(y), P(y)) = sum_y (P(y) - min(Q(y), P(y))) = sum_y max(0, P(y) - Q(y)) = Z. "
        "Now compute the exact probability that the procedure outputs any token x: "
        "P(output = x) = P(y = x and accepted) + P(rejected) * P_res(x) "
        "= Q(x) * min(1, P(x) / Q(x)) + Z * (max(0, P(x) - Q(x)) / Z) "
        "= min(Q(x), P(x)) + max(0, P(x) - Q(x)) = P(x). "
        "Notice what happens if Q(x) = 0 while P(x) > 0: token x is never drafted (first term is 0), and its full "
        "target mass P(x) sits inside max(0, P(x) - 0) = P(x), so the residual draw emits x with exact probability P(x). "
        "Conversely, if Q(x) > 0 while P(x) = 0, then alpha(x) = 0 so x is always rejected and never emitted. "
        "Thus zero distortion occurs regardless of how poor Q is; poor Q only reduces speedup, never output fidelity.",
    ),
    (
        "eval_reason_06_logic_knights",
        "Question: On an island of Knights (always tell the truth), Knaves (always lie), and Normals (may either tell "
        "the truth or lie), you meet three residents A, B, and C, knowing that exactly one is a Knight, one is a Knave, "
        "and one is a Normal. A says: 'I am Normal.' B says: 'That is true.' C says: 'I am not Normal.' "
        "Determine the exact identity of A, B, and C with complete case analysis.\n"
        "Analysis: Start with A's statement: 'I am Normal.' Could A be the Knight? No, because a Knight always tells "
        "the truth, so a Knight could never claim to be Normal (that would be a lie). Thus A is either the Knave or "
        "the Normal. Next examine B's statement: 'That is true,' meaning B endorses A's claim that A is Normal. "
        "Case 1: Suppose A is the Normal. Then A's statement 'I am Normal' is TRUE, so B's statement 'That is true' is "
        "also TRUE. Since the three roles are distinct and A is Normal, B and C must be the Knight and the Knave in some "
        "order. Because B spoke truthfully, B cannot be the Knave, so B must be the Knight and C must be the Knave. "
        "Now check C's statement: C says 'I am not Normal.' Since C is the Knave, C is indeed not Normal, making C's "
        "statement TRUE! That contradicts the rule that a Knave always lies. Therefore Case 1 is impossible. "
        "Case 2: A must be the Knave. Then A's claim 'I am Normal' is FALSE, which is completely consistent with A being "
        "a Knave. Consequently, B's endorsement 'That is true' is FALSE. Since A is already the Knave, B cannot be the "
        "Knight (who cannot lie), so B must be the Normal (who is permitted to lie). "
        "That leaves C as the Knight. Check C's statement 'I am not Normal': true for a Knight! "
        "Unique solution: A = Knave, B = Normal, C = Knight.",
    ),
    (
        "eval_reason_07_tcp_bbr",
        "Question: Why do loss-based TCP congestion control algorithms such as CUBIC suffer from bufferbloat on deep "
        "bottleneck queues, and how does BBR decouple throughput from packet loss?\n"
        "Analysis: Loss-based algorithms treat packet drops as the primary signal of network congestion. On a link with "
        "bottleneck bandwidth BtlBw and round-trip propagation delay RTprop, the bandwidth-delay product BDP = BtlBw * RTprop "
        "is the minimum amount of in-flight data needed to keep the pipe 100% full without building a queue. "
        "However, CUBIC continues growing its congestion window cwnd well beyond BDP until the bottleneck router's buffer "
        "completely overflows and drops packets. On modern access routers or WAN links equipped with 100 ms to 500 ms "
        "of buffer memory, filling the queue adds hundreds of milliseconds of standing latency while yielding zero extra "
        "throughput once the bottleneck is already saturated! Conversely, on shallow-buffered datacenter switches or lossy "
        "wireless links, random non-congestive drops cause CUBIC to slash cwnd prematurely, severely underutilizing the link. "
        "BBR (Bottleneck Bandwidth and Round-trip propagation time) operates at Kleinrock's optimal operating point: "
        "in-flight data approximately equal to BDP. It continuously estimates max delivery rate (BtlBw) over a sliding "
        "window and min round-trip time (RTprop) during periodic ProbeRTT pauses where in-flight data is briefly drained "
        "to expose true propagation delay. Instead of pacing solely by cwnd, BBR paces packets directly at BtlBw * pacing_gain, "
        "briefly probing at 1.25x to discover newly available capacity and draining at 0.75x to clear any transient queue.",
    ),
    (
        "eval_reason_08_quantization",
        "Question: Explain why per-channel or group-32 weight quantization dramatically outperforms per-tensor quantization "
        "in LLM MoE layers, and why Hadamard rotation improves low-bit KV-cache and activation quantization.\n"
        "Analysis: In uniform k-bit quantization with symmetric range [-alpha, +alpha], the quantization step size is "
        "Delta = 2 * alpha / (2^k - 1), and the expected squared rounding error scales as Delta^2 / 12. "
        "In large language models, weight matrices and hidden activations exhibit heavy-tailed outliers: a tiny fraction "
        "of channels carry magnitudes 10x to 50x larger than the median channel. Under coarse per-tensor quantization, "
        "a single outlier forces alpha to expand globally, wasting almost all 2^k representation levels on empty space "
        "and crushing normal weights to zero. Grouping weights into small contiguous blocks of 32 elements isolates "
        "any local outlier to its own tiny 32-element scale factor, cutting dynamic range waste by an order of magnitude "
        "at a storage cost of only 0.25 to 0.5 bits per weight for the group scale. "
        "For activations and Key caches, however, outliers are often aligned along fixed hidden-dimension channels across "
        "tokens, so grouping along the head dimension still collides with channel spikes. Multiplying vectors by an "
        "orthogonal Walsh-Hadamard matrix H (where H^T H = I) preserves all inner products (Hq)^T (Hk) = q^T k exactly "
        "while spreading every coordinate outlier uniformly across all dimensions via the Central Limit Theorem. "
        "The rotated coordinates become nearly Gaussian with dramatically lower kurtosis, allowing 2-to-4-bit quantizers "
        "to operate near the theoretical Gaussian rate-distortion bound.",
    ),
]


def build_training_corpus(n_prompts: int = 200, seed: int = 42) -> list[str]:
    """Generate 200 diverse, rich (~220-320 token) built-in prompts across math, code, and reasoning.
    Completely disjoint from HELD_OUT_EVAL_TEXTS and 100% offline / zero-download-failure.
    """
    rng = random.Random(seed)
    texts: list[str] = []

    # 1) 70 diverse multi-step math problems & derivations
    for i in range(70):
        kind = i % 7
        if kind == 0:
            a = rng.randint(3, 19)
            b = rng.randint(2, 17)
            c = rng.randint(5, 29)
            d = rng.randint(1, 15)
            det = a * d - b * c
            if det == 0:
                d += 1
                det = a * d - b * c
            x_true = rng.randint(-9, 12)
            y_true = rng.randint(-9, 12)
            r1 = a * x_true + b * y_true
            r2 = c * x_true + d * y_true
            txt = (
                f"Problem #{i+1}: Solve the linear system {a}x + {b}y = {r1} and {c}x + {d}y = {r2}, "
                f"compute the determinant of the coefficient matrix, and evaluate x^2 + y^2.\n"
                f"Solution: Form the 2x2 coefficient matrix M = [[{a}, {b}], [{c}, {d}]]. "
                f"Its determinant is det(M) = ({a})*({d}) - ({b})*({c}) = {a*d} - {b*c} = {det}. "
                f"Because det(M) = {det} != 0, the system has a unique solution given by Cramer's rule. "
                f"Compute det_x = ({r1})*({d}) - ({b})*({r2}) = {r1*d} - {b*r2} = {r1*d - b*r2}, "
                f"so x = {r1*d - b*r2} / {det} = {x_true}. "
                f"Next compute det_y = ({a})*({r2}) - ({r1})*({c}) = {a*r2} - {r1*c} = {a*r2 - r1*c}, "
                f"so y = {a*r2 - r1*c} / {det} = {y_true}. "
                f"Verify both equations: {a}*({x_true}) + {b}*({y_true}) = {a*x_true + b*y_true} == {r1}, and "
                f"{c}*({x_true}) + {d}*({y_true}) = {c*x_true + d*y_true} == {r2}. "
                f"Finally, compute the squared Euclidean norm of the solution vector: "
                f"x^2 + y^2 = ({x_true})^2 + ({y_true})^2 = {x_true**2} + {y_true**2} = {x_true**2 + y_true**2}. "
                f"Notice also that the sum x + y = {x_true + y_true} and product x*y = {x_true * y_true}, "
                f"so (x + y)^2 - 2xy = {(x_true + y_true)**2} - {2*x_true*y_true} = {x_true**2 + y_true**2}, matching cleanly."
            )
        elif kind == 1:
            r1 = rng.randint(2, 11)
            r2 = rng.randint(r1 + 1, 16)
            s = r1 + r2
            p = r1 * r2
            p2 = s * s - 2 * p
            p3 = s * p2 - p * s
            p4 = s * p3 - p * p2
            txt = (
                f"Problem #{i+1}: The roots alpha and beta of t^2 - {s}t + {p} = 0 are real and distinct. "
                f"Use Newton's power-sum identities to compute S_2 = alpha^2 + beta^2, S_3 = alpha^3 + beta^3, "
                f"and S_4 = alpha^4 + beta^4, then cross-check by finding alpha and beta explicitly.\n"
                f"Solution: By Vieta's formulas, e_1 = alpha + beta = {s} and e_2 = alpha * beta = {p}. "
                f"Start with S_1 = {s}. For k = 2, S_2 = e_1 * S_1 - 2 * e_2 = {s}^2 - 2*{p} = {s*s} - {2*p} = {p2}. "
                f"For k >= 3, multiplying t^2 = {s}t - {p} by t^{{k-2}} and summing over both roots gives the recurrence "
                f"S_k = {s} * S_{{k-1}} - {p} * S_{{k-2}}. "
                f"Applying this for k = 3 yields S_3 = {s}*{p2} - {p}*{s} = {s*p2} - {p*s} = {p3}. "
                f"Applying it for k = 4 yields S_4 = {s}*{p3} - {p}*{p2} = {s*p3} - {p*p2} = {p4}. "
                f"Explicit factorization check: t^2 - {s}t + {p} = (t - {r1})(t - {r2}) = 0, so roots are {r1} and {r2}. "
                f"Direct powers: {r1}^2 + {r2}^2 = {r1**2 + r2**2}, {r1}^3 + {r2}^3 = {r1**3 + r2**3}, "
                f"and {r1}^4 + {r2}^4 = {r1**4 + r2**4}. All three match Newton's recurrence identically."
            )
        elif kind == 2:
            base = rng.choice([3, 5, 7, 11, 13])
            mod = rng.choice([17, 19, 23, 29, 31, 37, 41])
            exp = rng.randint(150, 999)
            phi = mod - 1
            q_exp, r_exp = divmod(exp, phi)
            ans = pow(base, exp, mod)
            ans_r = pow(base, r_exp, mod)
            txt = (
                f"Problem #{i+1}: Compute the remainder when {base}^{exp} is divided by the prime {mod} using "
                f"Fermat's Little Theorem and binary exponentiation.\n"
                f"Solution: Because {mod} is prime and does not divide {base}, gcd({base}, {mod}) = 1. "
                f"By Fermat's Little Theorem, {base}^{phi} == 1 (mod {mod}). "
                f"Divide the exponent {exp} by {phi}: {exp} = {phi} * {q_exp} + {r_exp}. "
                f"Therefore {base}^{exp} = ({base}^{phi})^{q_exp} * {base}^{r_exp} == 1^{q_exp} * {base}^{r_exp} == {base}^{r_exp} (mod {mod}). "
                f"Now evaluate {base}^{r_exp} mod {mod} by repeated squaring. "
                f"Write {r_exp} in binary as {bin(r_exp)}. Starting from accumulator acc = 1 and power cur = {base % mod}, "
                f"at each bit from least significant to most significant we multiply acc by cur mod {mod} whenever the bit is 1, "
                f"and square cur mod {mod} after every step. Carrying out the modular multiplications produces "
                f"{base}^{r_exp} == {ans_r} (mod {mod}). "
                f"Double-check: pow({base}, {exp}, {mod}) = {ans}, confirming the remainder is {ans}. "
                f"This reduction cuts the exponent from {exp} down to {r_exp} in O(1) modular steps."
            )
        elif kind == 3:
            n_val = rng.randint(8, 14)
            k_val = rng.randint(3, 6)
            comb = math.comb(n_val, k_val)
            comb_prev = math.comb(n_val - 1, k_val - 1)
            comb_same = math.comb(n_val - 1, k_val)
            txt = (
                f"Problem #{i+1}: A committee of {k_val} engineers is chosen from {n_val} candidates, one of whom is Maya. "
                f"Compute the total number of committees, the count including Maya, and the count excluding Maya, "
                f"and verify Pascal's identity.\n"
                f"Solution: Choosing an unordered subset of size {k_val} from {n_val} distinct people gives "
                f"C({n_val}, {k_val}) = {n_val}! / ({k_val}! * {n_val - k_val}!) = {comb}. "
                f"Every valid committee either contains Maya or does not contain Maya, partitioning all {comb} committees "
                f"into two disjoint sets. "
                f"If Maya is included, we must select the remaining {k_val - 1} members from the other {n_val - 1} candidates, "
                f"which can be done in C({n_val - 1}, {k_val - 1}) = {comb_prev} ways. "
                f"If Maya is excluded, all {k_val} members must come from the other {n_val - 1} candidates, "
                f"giving C({n_val - 1}, {k_val}) = {comb_same} ways. "
                f"By the addition principle, C({n_val - 1}, {k_val - 1}) + C({n_val - 1}, {k_val}) = {comb_prev} + {comb_same} = {comb} "
                f"= C({n_val}, {k_val}), verifying Pascal's identity combinatorially. "
                f"Moreover, the probability that Maya is selected uniformly at random is {comb_prev}/{comb} = {k_val}/{n_val} "
                f"= {k_val / n_val:.4f}, which matches symmetry directly."
            )
        elif kind == 4:
            a0 = rng.randint(2, 12)
            diff = rng.randint(3, 9)
            n_terms = rng.randint(15, 35)
            an = a0 + (n_terms - 1) * diff
            total = n_terms * (a0 + an) // 2
            txt = (
                f"Problem #{i+1}: An arithmetic progression begins with a_1 = {a0} and has common difference d = {diff}. "
                f"Find the {n_terms}-th term, the sum of the first {n_terms} terms, and the mean of the sequence.\n"
                f"Solution: The k-th term of an arithmetic progression is given by a_k = a_1 + (k - 1)*d. "
                f"Substituting k = {n_terms}, a_1 = {a0}, and d = {diff} gives a_{n_terms} = {a0} + {n_terms - 1}*{diff} "
                f"= {a0} + {(n_terms - 1)*diff} = {an}. "
                f"To compute S_{n_terms} = sum_{{k=1}}^{{{n_terms}}} a_k, pair the k-th term from the start with the k-th "
                f"term from the end (Gauss's trick): each pair sums to a_1 + a_{n_terms} = {a0} + {an} = {a0 + an}. "
                f"Writing S_{n_terms} forward and backward and adding yields 2 * S_{n_terms} = {n_terms} * ({a0 + an}) = {2 * total}. "
                f"Dividing by 2 gives S_{n_terms} = {total}. "
                f"As an independent check via summation formulas: S_{n_terms} = {n_terms}*{a0} + {diff}*{n_terms - 1}*{n_terms}//2 "
                f"= {n_terms*a0} + {diff*(n_terms - 1)*n_terms//2} = {total}. "
                f"The arithmetic mean of all {n_terms} terms equals S_{n_terms} / {n_terms} = {total / n_terms:.2f}, "
                f"which also equals (a_1 + a_{n_terms}) / 2 = {(a0 + an) / 2:.2f}."
            )
        elif kind == 5:
            p_num = rng.randint(2, 6)
            p_den = rng.randint(p_num + 2, 11)
            n_trials = rng.randint(5, 9)
            mean_v = n_trials * p_num / p_den
            var_v = mean_v * (1.0 - p_num / p_den)
            txt = (
                f"Problem #{i+1}: A biased coin lands heads with probability p = {p_num}/{p_den} and is tossed independently "
                f"n = {n_trials} times. Compute E[X], Var(X), and E[X^2] where X is the number of heads.\n"
                f"Solution: Write X = I_1 + I_2 + ... + I_{n_trials}, where each indicator variable I_k equals 1 if toss k "
                f"is heads and 0 otherwise. Each I_k follows Bernoulli(p) with E[I_k] = p = {p_num}/{p_den} and "
                f"Var(I_k) = p*(1 - p) = ({p_num}/{p_den})*({p_den - p_num}/{p_den}) = {p_num*(p_den - p_num)}/{p_den*p_den}. "
                f"By linearity of expectation, E[X] = sum E[I_k] = {n_trials} * {p_num}/{p_den} = {n_trials*p_num}/{p_den} "
                f"= {mean_v:.4f}. "
                f"Because the {n_trials} coin tosses are mutually independent, all pairwise covariances Cov(I_j, I_k) vanish "
                f"for j != k, so variances add directly: Var(X) = {n_trials} * {p_num*(p_den - p_num)}/{p_den*p_den} "
                f"= {n_trials*p_num*(p_den - p_num)}/{p_den*p_den} = {var_v:.4f}. "
                f"Using the identity Var(X) = E[X^2] - (E[X])^2, we recover the second moment "
                f"E[X^2] = Var(X) + (E[X])^2 = {var_v:.4f} + {mean_v**2:.4f} = {var_v + mean_v**2:.4f}. "
                f"For sanity, check the probability of zero heads: (1 - p)^n = ({p_den - p_num}/{p_den})^{n_trials} "
                f"= {((p_den - p_num)/p_den)**n_trials:.5f}."
            )
        else:
            ax, ay = rng.randint(-5, 5), rng.randint(-5, 5)
            bx, by = ax + rng.randint(2, 8), ay + rng.randint(-4, 6)
            cx, cy = ax + rng.randint(-3, 5), ay + rng.randint(3, 9)
            area2 = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
            if area2 == 0:
                cy += 2
                area2 = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
            txt = (
                f"Problem #{i+1}: Compute the area, centroid, and edge vectors of the triangle with vertices "
                f"A=({ax}, {ay}), B=({bx}, {by}), and C=({cx}, {cy}).\n"
                f"Solution: First form the two edge vectors emanating from A: "
                f"u = B - A = ({bx - ax}, {by - ay}) and v = C - A = ({cx - ax}, {cy - ay}). "
                f"The signed area of the parallelogram spanned by u and v is the 2D cross product "
                f"u_x * v_y - u_y * v_x = ({bx - ax})*({cy - ay}) - ({by - ay})*({cx - ax}) "
                f"= {(bx - ax)*(cy - ay)} - {(by - ay)*(cx - ax)} = {(bx - ax)*(cy - ay) - (by - ay)*(cx - ax)}. "
                f"Taking half the absolute value gives the triangle area Area = {area2} / 2 = {area2 / 2:.1f}. "
                f"We can verify this via the shoelace formula: 0.5 * |x_A(y_B - y_C) + x_B(y_C - y_A) + x_C(y_A - y_B)| "
                f"= 0.5 * |{ax}*({by - cy}) + {bx}*({cy - ay}) + {cx}*({ay - by})| = {area2 / 2:.1f}. "
                f"The squared side lengths are |AB|^2 = {(bx-ax)**2 + (by-ay)**2}, |AC|^2 = {(cx-ax)**2 + (cy-ay)**2}, "
                f"and |BC|^2 = {(cx-bx)**2 + (cy-by)**2}. "
                f"Finally, the centroid G is the average of the three vertices: "
                f"G = (({ax + bx + cx})/3, ({ay + by + cy})/3) = ({(ax+bx+cx)/3:.3f}, {(ay+by+cy)/3:.3f})."
            )
        texts.append(txt)

    # 2) 70 diverse code implementations & algorithmic explanations
    code_templates = [
        (
            "binary_heap",
            "Implement a custom min-heap in Python supporting push, pop, and O(n) heapify, then analyze sift-up vs sift-down.",
            "class MinHeap:\n"
            "    def __init__(self, items=None):\n"
            "        self.data = list(items) if items is not None else []\n"
            "        for idx in range(len(self.data) // 2 - 1, -1, -1):\n"
            "            self._sift_down(idx)\n\n"
            "    def push(self, val):\n"
            "        self.data.append(val)\n"
            "        self._sift_up(len(self.data) - 1)\n\n"
            "    def pop(self):\n"
            "        if not self.data:\n"
            "            raise IndexError('empty heap')\n"
            "        top = self.data[0]\n"
            "        last = self.data.pop()\n"
            "        if self.data:\n"
            "            self.data[0] = last\n"
            "            self._sift_down(0)\n"
            "        return top\n\n"
            "    def _sift_up(self, i):\n"
            "        while i > 0:\n"
            "            p = (i - 1) >> 1\n"
            "            if self.data[i] < self.data[p]:\n"
            "                self.data[i], self.data[p] = self.data[p], self.data[i]\n"
            "                i = p\n"
            "            else:\n"
            "                break\n\n"
            "    def _sift_down(self, i):\n"
            "        n = len(self.data)\n"
            "        while True:\n"
            "            l = (i << 1) + 1\n"
            "            r = l + 1\n"
            "            smallest = i\n"
            "            if l < n and self.data[l] < self.data[smallest]: smallest = l\n"
            "            if r < n and self.data[r] < self.data[smallest]: smallest = r\n"
            "            if smallest == i: break\n"
            "            self.data[i], self.data[smallest] = self.data[smallest], self.data[i]\n"
            "            i = smallest\n",
            "Bottom-up heapify runs in O(n) time because half the nodes are leaves requiring 0 swaps, a quarter require at most 1 swap, and the geometric series sum(k / 2^(k+1)) converges to 1.",
        ),
        (
            "union_find",
            "Write a Disjoint Set Union (Union-Find) data structure with path halving and union by size, plus Kruskal MST.",
            "class DSU:\n"
            "    def __init__(self, n: int):\n"
            "        self.parent = list(range(n))\n"
            "        self.size = [1] * n\n"
            "        self.components = n\n\n"
            "    def find(self, x: int) -> int:\n"
            "        while self.parent[x] != x:\n"
            "            self.parent[x] = self.parent[self.parent[x]]\n"
            "            x = self.parent[x]\n"
            "        return x\n\n"
            "    def union(self, a: int, b: int) -> bool:\n"
            "        ra, rb = self.find(a), self.find(b)\n"
            "        if ra == rb:\n"
            "            return False\n"
            "        if self.size[ra] < self.size[rb]:\n"
            "            ra, rb = rb, ra\n"
            "        self.parent[rb] = ra\n"
            "        self.size[ra] += self.size[rb]\n"
            "        self.components -= 1\n"
            "        return True\n\n"
            "def kruskal_mst(n: int, edges: list[tuple[int, int, int]]) -> int:\n"
            "    dsu = DSU(n)\n"
            "    total_weight = 0\n"
            "    for w, u, v in sorted(edges):\n"
            "        if dsu.union(u, v):\n"
            "            total_weight += w\n"
            "            if dsu.components == 1:\n"
            "                break\n"
            "    return total_weight\n",
            "Amortized time per find/union is O(alpha(n)) where alpha is the inverse Ackermann function, practically constant for all realistic graph sizes.",
        ),
        (
            "kmp_search",
            "Implement Knuth-Morris-Pratt (KMP) substring search in Python with prefix-function computation and proof of O(n+m) time.",
            "def prefix_function(pattern: str) -> list[int]:\n"
            "    pi = [0] * len(pattern)\n"
            "    k = 0\n"
            "    for i in range(1, len(pattern)):\n"
            "        while k > 0 and pattern[k] != pattern[i]:\n"
            "            k = pi[k - 1]\n"
            "        if pattern[k] == pattern[i]:\n"
            "            k += 1\n"
            "        pi[i] = k\n"
            "    return pi\n\n"
            "def kmp_find_all(text: str, pattern: str) -> list[int]:\n"
            "    if not pattern:\n"
            "        return list(range(len(text) + 1))\n"
            "    pi = prefix_function(pattern)\n"
            "    hits = []\n"
            "    q = 0\n"
            "    for i, ch in enumerate(text):\n"
            "        while q > 0 and pattern[q] != ch:\n"
            "            q = pi[q - 1]\n"
            "        if pattern[q] == ch:\n"
            "            q += 1\n"
            "        if q == len(pattern):\n"
            "            hits.append(i - len(pattern) + 1)\n"
            "            q = pi[q - 1]\n"
            "    return hits\n",
            "Each iteration increases q by at most 1, while each while-loop step strictly decreases q >= 0, bounding total fallback transitions by len(text) + len(pattern).",
        ),
        (
            "fenwick_tree",
            "Implement a Fenwick Tree (Binary Indexed Tree) with O(log n) point updates, prefix queries, and binary lifting lower_bound.",
            "class FenwickTree:\n"
            "    def __init__(self, n: int):\n"
            "        self.n = n\n"
            "        self.bit = [0] * (n + 1)\n\n"
            "    def add(self, idx: int, delta: int) -> None:\n"
            "        i = idx + 1\n"
            "        while i <= self.n:\n"
            "            self.bit[i] += delta\n"
            "            i += i & -i\n\n"
            "    def prefix_sum(self, idx: int) -> int:\n"
            "        s = 0\n"
            "        i = idx + 1\n"
            "        while i > 0:\n"
            "            s += self.bit[i]\n"
            "            i -= i & -i\n"
            "        return s\n\n"
            "    def lower_bound(self, target: int) -> int:\n"
            "        pos = 0\n"
            "        acc = 0\n"
            "        step = 1 << (self.n.bit_length() - 1)\n"
            "        while step > 0:\n"
            "            nxt = pos + step\n"
            "            if nxt <= self.n and acc + self.bit[nxt] < target:\n"
            "                acc += self.bit[nxt]\n"
            "                pos = nxt\n"
            "            step >>= 1\n"
            "        return pos\n",
            "Binary lifting over power-of-two blocks locates the first index whose prefix sum reaches target in a single O(log n) pass without nested binary search.",
        ),
        (
            "toposort_kahn",
            "Write Kahn's topological sort with lexicographically smallest tie-breaking and cycle detection in Python.",
            "import heapq\n\n"
            "def lex_toposort(n: int, edges: list[tuple[int, int]]) -> list[int]:\n"
            "    adj = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    pq = [u for u in range(n) if indeg[u] == 0]\n"
            "    heapq.heapify(pq)\n"
            "    order = []\n"
            "    while pq:\n"
            "        u = heapq.heappop(pq)\n"
            "        order.append(u)\n"
            "        for v in adj[u]:\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                heapq.heappush(pq, v)\n"
            "    if len(order) != n:\n"
            "        raise ValueError('Graph contains a directed cycle')\n"
            "    return order\n",
            "Replacing the FIFO queue with a min-heap yields the unique lexicographically minimal topological order in O((V + E) log V) time while detecting any cycle when len(order) < n.",
        ),
        (
            "mergesort_inv",
            "Count inversions in an integer array in O(n log n) time using bottom-up merge sort without modifying the input list.",
            "def count_inversions(nums: list[int]) -> int:\n"
            "    arr = list(nums)\n"
            "    buf = [0] * len(arr)\n"
            "    n = len(arr)\n"
            "    inv = 0\n"
            "    width = 1\n"
            "    while width < n:\n"
            "        for left in range(0, n, 2 * width):\n"
            "            mid = min(left + width, n)\n"
            "            right = min(left + 2 * width, n)\n"
            "            i, j, k = left, mid, left\n"
            "            while i < mid and j < right:\n"
            "                if arr[i] <= arr[j]:\n"
            "                    buf[k] = arr[i]; i += 1\n"
            "                else:\n"
            "                    buf[k] = arr[j]; j += 1\n"
            "                    inv += mid - i\n"
            "                k += 1\n"
            "            while i < mid:\n"
            "                buf[k] = arr[i]; i += 1; k += 1\n"
            "            while j < right:\n"
            "                buf[k] = arr[j]; j += 1; k += 1\n"
            "            arr[left:right] = buf[left:right]\n"
            "        width <<= 1\n"
            "    return inv\n",
            "Whenever an element from the right half is placed ahead of arr[i], it is strictly smaller than all remaining elements arr[i..mid-1], contributing exactly mid - i inversions.",
        ),
        (
            "monotonic_deque",
            "Compute sliding window maximum and minimum simultaneously in O(n) time using two monotonic deques.",
            "from collections import deque\n\n"
            "def sliding_window_minmax(nums: list[int], k: int) -> list[tuple[int, int]]:\n"
            "    if k <= 0 or k > len(nums):\n"
            "        return []\n"
            "    dq_max, dq_min = deque(), deque()\n"
            "    out = []\n"
            "    for i, x in enumerate(nums):\n"
            "        while dq_max and nums[dq_max[-1]] <= x:\n"
            "            dq_max.pop()\n"
            "        dq_max.append(i)\n"
            "        if dq_max[0] <= i - k:\n"
            "            dq_max.popleft()\n"
            "        while dq_min and nums[dq_min[-1]] >= x:\n"
            "            dq_min.pop()\n"
            "        dq_min.append(i)\n"
            "        if dq_min[0] <= i - k:\n"
            "            dq_min.popleft()\n"
            "        if i >= k - 1:\n"
            "            out.append((nums[dq_min[0]], nums[dq_max[0]]))\n"
            "    return out\n",
            "Each index enters and leaves each deque at most once, guaranteeing strict O(n) worst-case runtime independent of window width k.",
        ),
    ]
    variants = [
        "Focus on clean invariants, edge cases for empty inputs, and defensive assertions.",
        "Include memory-layout notes and benchmark considerations for N = 10^5 elements.",
        "Explain how to adapt the implementation for streaming workloads with bounded latency.",
        "Compare cache locality and branch misprediction behavior against tree-based alternatives.",
        "Discuss thread-safety boundaries and how to wrap this module behind an immutable API.",
        "Walk through a concrete 6-element dry-run trace showing intermediate state transitions.",
        "Highlight common off-by-one bugs and write a compact property-based verification strategy.",
        "Analyze worst-case vs amortized complexity and constant-factor overhead in CPython.",
        "Describe how to extend this implementation to support weighted keys or custom comparators.",
        "Summarize production debugging hooks and invariants to assert in unit tests.",
    ]
    for i in range(70):
        name, task, code, note = code_templates[i % len(code_templates)]
        v_note = variants[(i // len(code_templates)) % len(variants)]
        txt = (
            f"Coding Task ({name}_v{i}): {task} {v_note}\n"
            f"```python\n{code}```\n"
            f"Complexity & Engineering Notes: {note} "
            f"When testing variant #{i+1}, validate boundary inputs (n=0, n=1, duplicate keys, strictly reverse-sorted "
            f"inputs, and randomized fuzz cases against a brute-force oracle of size n=64) to guarantee exact functional equivalence."
        )
        texts.append(txt)

    # 3) 60 diverse systems, ML, physics, compilers, and database explanations
    topics = [
        (
            "FlashAttention online softmax tiling",
            "FlashAttention avoids materializing the O(N^2) attention score matrix in HBM by tiling Q, K, and V into "
            "SRAM blocks and maintaining running row-wise maximum m_i and partition sum l_i. Whenever a new key-value "
            "tile produces a larger local maximum m_new, the previous accumulator is rescaled by exp(m_old - m_new) "
            "before adding the new tile's weighted values. Because memory traffic drops from O(N^2) HBM reads/writes "
            "to O(N^2 * d^2 / M_sram), wall-clock speed improves 2x to 4x while staying bit-accurate up to FP rounding.",
        ),
        (
            "Mixture-of-Experts load balancing and routing collapse",
            "Sparse MoE layers route each token to top-k out of E experts using a lightweight linear router. Without "
            "load balancing, positive feedback causes a small subset of experts to receive most gradients and dominate "
            "routing, wasting model capacity. Auxiliary load-balancing losses penalize the dot product of mean router "
            "probability and hard assignment fraction, while bias-based auxiliary-free balancing adjusts per-expert "
            "routing offsets outside the gradient path so routing stays balanced without distorting the language modeling objective.",
        ),
        (
            "Rotary Position Embeddings (RoPE) and NTK/YaRN context extension",
            "RoPE encodes relative token distance by rotating paired query and key dimensions by angles m * theta_i, "
            "where theta_i = base^(-2i/d). Because rotation matrices satisfy R_m^T R_n = R_{n-m}, attention logits "
            "depend purely on relative offset n - m. Extending context length beyond pretraining requires rescaling "
            "low-frequency wavelengths without crushing high-frequency local resolution; YaRN partitions frequency bands "
            "into untouched high frequencies, interpolated low frequencies, and a smooth ramp in between, plus temperature scaling.",
        ),
        (
            "PagedAttention and prefix KV caching",
            "Static contiguous KV-cache reservation wastes over 60% of GPU memory through internal fragmentation and "
            "over-provisioned maximum sequence lengths. PagedAttention partitions each sequence's KV cache into fixed-size "
            "blocks (for example, 16 or 32 tokens) mapped via a logical-to-physical block table analogous to OS virtual memory. "
            "Blocks are allocated lazily as tokens arrive, and multiple requests sharing a common system prompt or tree-search "
            "prefix point to the exact same physical blocks using copy-on-write reference counting.",
        ),
        (
            "CUDA warp divergence and bank conflicts in shared memory",
            "All 32 threads in a CUDA warp execute in lockstep SIMT fashion; if a conditional branch splits a warp, both "
            "paths serialize with masked lanes, halving throughput. In on-chip shared memory, 32 banks of 4-byte words "
            "service simultaneous accesses in one cycle only if distinct threads hit distinct banks or broadcast the same "
            "address. Padding 2D shared-memory tile rows by 1 or 8 elements shifts consecutive column accesses across banks, "
            "eliminating 32-way bank conflicts during matrix transposes and reductions.",
        ),
        (
            "LSM-tree write amplification and leveled compaction",
            "Log-Structured Merge-trees convert random disk writes into sequential appends by buffering mutations in an "
            "in-memory MemTable backed by a write-ahead log, flushing immutable sorted SSTables to Level 0. Background "
            "compaction merges overlapping key ranges down through geometrically growing levels (typically 10x per level). "
            "Leveled compaction minimizes space and read amplification via strict non-overlapping runs at L1+, trading "
            "higher write amplification than size-tiered compaction; Bloom filters per SSTable skip missing point lookups.",
        ),
        (
            "SSA form and dominance frontiers in optimizing compilers",
            "Static Single Assignment (SSA) form guarantees that every variable is assigned exactly once in the IR text, "
            "turning def-use chains into explicit pointers. Where control-flow paths merge, phi nodes select the incoming "
            "version based on the predecessor basic block. Cytron et al. showed that minimal phi placement occurs precisely "
            "at the iterated dominance frontier of each variable's definition blocks. SSA makes constant propagation, "
            "global value numbering, and dead-code elimination both simpler and asymptotically faster.",
        ),
        (
            "PCIe Gen5 peer-to-peer DMA and tensor-parallel all-reduce",
            "In 2-GPU tensor parallelism without NVLink, every transformer layer executes two BF16 all-reduce collectives "
            "across PCIe Gen5 x16 (~50-55 GB/s unidirectional effective payload). Synchronous collectives stall all SMs "
            "while waiting for wire transfers to complete. Splitting large prefill batches into two microbatches lets "
            "microbatch A's GEMMs overlap with microbatch B's P2P transfers on dedicated copy/compute streams, hiding "
            "most communication latency without altering numerical results.",
        ),
        (
            "AdamW decoupled weight decay and mixed-precision master weights",
            "In adaptive optimizers like Adam, L2 regularization added to the loss gets scaled inversely by the running "
            "second-moment estimate sqrt(v_t), weakening regularization on high-gradient coordinates. AdamW decouples weight "
            "decay directly into the parameter update step theta <- (1 - lr * wd) * theta - lr * m_hat / (sqrt(v_hat) + eps). "
            "Under BF16 training, tiny parameter updates fall below BF16's 7-bit mantissa precision and round to zero unless "
            "FP32 master weights or stochastic rounding are maintained.",
        ),
        (
            "Bayesian posterior updating and conjugate priors",
            "A prior distribution is conjugate to a likelihood family when the resulting posterior belongs to the same "
            "parametric family. For Bernoulli trials, a Beta(alpha, beta) prior updated with s successes and f failures "
            "yields Beta(alpha + s, beta + f), interpreting alpha and beta directly as pseudo-counts. For Gaussian "
            "observations with known variance, a Gaussian prior yields a Gaussian posterior whose precision equals the "
            "sum of prior precision and data precision, enabling exact O(1) online updates without numerical integration.",
        ),
    ]
    perspectives = [
        "Explain the first-principles bottleneck, key equations, and failure modes observed in production deployments.",
        "Contrast naive baselines with the optimized design, highlighting memory hierarchy and numerical stability.",
        "Detail concrete profiling signals used to verify whether this optimization is active and saturating hardware.",
        "Walk through an end-to-end numerical example with realistic dimensions and edge-case mitigations.",
        "Analyze how this mechanism interacts with quantization, batching, and long-sequence workloads.",
        "Summarize the engineering invariants required to ship this cleanly without regressing correctness.",
    ]
    for i in range(60):
        title, body = topics[i % len(topics)]
        persp = perspectives[(i // len(topics)) % len(perspectives)]
        txt = (
            f"Technical Deep-Dive #{i+1} — {title}:\n"
            f"Prompt: {persp}\n"
            f"Explanation: {body} "
            f"In practice, engineers validate {title} through deterministic microbenchmarks, unit tests comparing against "
            f"a high-precision reference implementation, and roofline utilization tracking across short and long contexts. "
            f"Careful instrumentation ensures that apparent speedups never come from silent precision loss, stale caches, "
            f"or unhandled boundary shapes, keeping end-to-end reliability and throughput aligned under heavy load."
        )
        texts.append(txt)

    rng.shuffle(texts)
    return texts[:n_prompts]


# ------------------------------------------------------------------------------
# 2. Inkling-2-Mini Architecture Discovery & Helpers
# ------------------------------------------------------------------------------
def resolve_proj_linear(mod: nn.Module) -> nn.Linear:
    """Resolve the underlying nn.Linear inside Inkling-2-Mini projection wrappers (e.g., q_proj.linear)."""
    if isinstance(mod, nn.Linear):
        return mod
    lin = getattr(mod, "linear", None)
    if isinstance(lin, nn.Linear):
        return lin
    for name, sub in mod.named_modules():
        if isinstance(sub, nn.Linear) and "sink" not in name and "gate" not in name:
            return sub
    raise RuntimeError(f"Could not find nn.Linear inside projection module {type(mod).__name__}")


def set_loop_passes(llm: nn.Module, k: int) -> None:
    if hasattr(llm.config, "loop_num_passes"):
        llm.config.loop_num_passes = int(k)
    if hasattr(llm, "loop_num_passes"):
        llm.loop_num_passes = int(k)


def is_global_layer(layer: nn.Module, layer_idx: int, llm_config: Any) -> bool:
    atype = getattr(layer, "attention_type", None)
    if isinstance(atype, str):
        return atype == "full_attention"
    ltypes = getattr(llm_config, "layer_types", None)
    if isinstance(ltypes, (list, tuple)) and layer_idx < len(ltypes):
        return ltypes[layer_idx] == "full_attention"
    sa = getattr(layer, "self_attn", None)
    if sa is not None and hasattr(sa, "sliding_window"):
        return sa.sliding_window is None
    return False


def clone_detach_output(out: Any) -> Any:
    if torch.is_tensor(out):
        return out.detach()
    if isinstance(out, tuple):
        return tuple(clone_detach_output(x) for x in out)
    if isinstance(out, list):
        return [clone_detach_output(x) for x in out]
    return out


def extract_primary_tensor(out: Any) -> torch.Tensor:
    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
        return out[0]
    raise RuntimeError(f"Unexpected projection output type: {type(out)}")


def inspect_architecture(llm: nn.Module, model: nn.Module, sample_ids: torch.Tensor) -> dict[str, Any]:
    """Dynamically verify layer layout, global vs sliding layers, loop passes, and q/k/v/o shapes."""
    loop_start = int(getattr(llm.config, "loop_layer_index_start", getattr(llm.config, "loop_start_layer", 6)))
    loop_end = int(getattr(llm.config, "loop_layer_index_end", getattr(llm.config, "loop_end_layer", 18)))
    orig_passes = int(getattr(llm.config, "loop_num_passes", 3))
    num_layers = len(llm.layers)

    global_layers = [i for i in range(num_layers) if is_global_layer(llm.layers[i], i, llm.config)]
    sliding_layers = [i for i in range(num_layers) if i not in global_layers]
    looped_global_layers = [i for i in global_layers if loop_start <= i < loop_end]

    if not looped_global_layers:
        raise RuntimeError(
            f"No looped global layers found in L{loop_start}..L{loop_end-1}! global_layers={global_layers}"
        )

    # Inspect projection modules & shapes on every looped global layer
    proj_shapes = {}
    for li in looped_global_layers:
        sa = llm.layers[li].self_attn
        info = {"self_attn_class": type(sa).__name__, "children": list(sa._modules.keys())}
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            pmod = getattr(sa, pname, None)
            if pmod is not None:
                lin = resolve_proj_linear(pmod)
                info[pname] = {
                    "wrapper_class": type(pmod).__name__,
                    "in_features": int(lin.in_features),
                    "out_features": int(lin.out_features),
                }
        proj_shapes[f"L{li}"] = info

    # Probe exact pass execution counts & cross-pass K/V orthogonality (EXP-013 reproduction)
    pass_counts = {li: 0 for li in looped_global_layers}
    k_by_layer: dict[int, list[torch.Tensor]] = {li: [] for li in looped_global_layers}
    v_by_layer: dict[int, list[torch.Tensor]] = {li: [] for li in looped_global_layers}
    handles = []
    for li in looped_global_layers:
        sa = llm.layers[li].self_attn

        def _mk_cnt(idx):
            def _hk(mod, inp, out):
                pass_counts[idx] += 1
            return _hk

        def _mk_kv(idx, store):
            def _hk(mod, inp, out):
                store[idx].append(extract_primary_tensor(out).detach().float().cpu().reshape(-1))
            return _hk

        handles.append(llm.layers[li].register_forward_hook(_mk_cnt(li)))
        handles.append(sa.k_proj.register_forward_hook(_mk_kv(li, k_by_layer)))
        handles.append(sa.v_proj.register_forward_hook(_mk_kv(li, v_by_layer)))

    try:
        with torch.no_grad():
            _ = model(input_ids=sample_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    for li in looped_global_layers:
        if pass_counts[li] != orig_passes:
            raise RuntimeError(f"Expected {orig_passes} passes on L{li}, observed {pass_counts[li]}")

    cross_pass_kv_stats = {}
    for li in looped_global_layers:
        ks = k_by_layer[li]
        vs = v_by_layer[li]
        k01_cos = F.cosine_similarity(ks[0].unsqueeze(0), ks[1].unsqueeze(0)).item()
        k02_cos = F.cosine_similarity(ks[0].unsqueeze(0), ks[2].unsqueeze(0)).item()
        v01_cos = F.cosine_similarity(vs[0].unsqueeze(0), vs[1].unsqueeze(0)).item()
        v02_cos = F.cosine_similarity(vs[0].unsqueeze(0), vs[2].unsqueeze(0)).item()
        cross_pass_kv_stats[f"L{li}"] = {
            "K_cos_p0_p1": round(k01_cos, 4),
            "K_cos_p0_p2": round(k02_cos, 4),
            "V_cos_p0_p1": round(v01_cos, 4),
            "V_cos_p0_p2": round(v02_cos, 4),
        }

    return {
        "num_layers": num_layers,
        "loop_start": loop_start,
        "loop_end": loop_end,
        "orig_num_passes": orig_passes,
        "hidden_size": int(getattr(llm.config, "hidden_size", proj_shapes[f"L{looped_global_layers[0]}"]["q_proj"]["in_features"])),
        "global_layers": global_layers,
        "sliding_layers": sliding_layers,
        "looped_global_layers": looped_global_layers,
        "proj_shapes": proj_shapes,
        "verified_pass_counts": {f"L{k}": v for k, v in pass_counts.items()},
        "cross_pass_kv_cosine": cross_pass_kv_stats,
    }


def move_like_output(src: Any, ref: Any) -> Any:
    """Safely align cached Pass-0 tensor/tuple to Pass-1/2 current device & dtype (supports CPU-offloaded layers)."""
    if torch.is_tensor(src) and torch.is_tensor(ref):
        return src.to(device=ref.device, dtype=ref.dtype)
    if isinstance(src, tuple) and isinstance(ref, tuple):
        return tuple(move_like_output(s, r) for s, r in zip(src, ref))
    if isinstance(src, list) and isinstance(ref, list):
        return [move_like_output(s, r) for s, r in zip(src, ref)]
    return src


# ------------------------------------------------------------------------------
# 3. Pass-Specific Zero-Init LoRA + Looped Global KV-Tying Controller
# ------------------------------------------------------------------------------
class PassLoRAAdapter(nn.Module):
    """FP32 master-weight rank-r zero-init LoRA adapter: delta = (x @ A^T) @ B^T * (alpha / r).
    Device-agnostic: safely handles CPU-offloaded attention modules under device_map='auto'."""

    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dev = x.device
        orig_dtype = x.dtype
        p_dev = self.A.device
        xf = x.to(device=p_dev, dtype=torch.float32)
        delta = F.linear(F.linear(xf, self.A), self.B) * self.scale
        return delta.to(device=orig_dev, dtype=orig_dtype)


class BeNiceKVController:
    """Manages KV-tying (Pass 1 & 2 reuse Pass 0 K/V) + pass-specific LoRA on looped global layers."""

    def __init__(
        self,
        llm: nn.Module,
        looped_global_layers: list[int],
        num_passes: int,
        tie_kv: bool = True,
        attach_q_lora: bool = False,
        attach_o_lora: bool = False,
        rank: int = 16,
        alpha: float = 32.0,
        device: torch.device = torch.device("cuda:0"),
    ):
        self.llm = llm
        self.looped_global_layers = list(looped_global_layers)
        self.num_passes = num_passes
        self.tie_kv = tie_kv
        self.attach_q_lora = attach_q_lora
        self.attach_o_lora = attach_o_lora
        self.rank = rank
        self.alpha = alpha
        self.enabled = True

        self.adapters = nn.ModuleDict()
        self.handles: list[Any] = []
        self._call_counts: dict[tuple[int, str], int] = {}
        self._k0_cache: dict[int, Any] = {}
        self._v0_cache: dict[int, Any] = {}

        if attach_q_lora or attach_o_lora:
            for li in self.looped_global_layers:
                sa = llm.layers[li].self_attn
                for p_idx in range(1, num_passes):
                    if attach_q_lora:
                        qlin = resolve_proj_linear(sa.q_proj)
                        self.adapters[f"L{li}_p{p_idx}_q"] = PassLoRAAdapter(
                            qlin.in_features, qlin.out_features, rank=rank, alpha=alpha
                        )
                    if attach_o_lora:
                        olin = resolve_proj_linear(sa.o_proj)
                        self.adapters[f"L{li}_p{p_idx}_o"] = PassLoRAAdapter(
                            olin.in_features, olin.out_features, rank=rank, alpha=alpha
                        )
            self.adapters.to(device)

    def reset_forward_state(self) -> None:
        self._call_counts.clear()
        self._k0_cache.clear()
        self._v0_cache.clear()

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.adapters.parameters() if p.requires_grad)

    def install(self) -> None:
        self.remove()
        # Reset counters automatically at the start of every llm.forward(...)
        self.handles.append(self.llm.register_forward_pre_hook(lambda mod, inp: self.reset_forward_state()))

        for li in self.looped_global_layers:
            sa = self.llm.layers[li].self_attn

            if self.tie_kv:
                def _mk_kv_hook(layer_idx: int, which: str, cache_dict: dict[int, Any]):
                    def _hk(mod, inp, out):
                        if not self.enabled:
                            return out
                        key = (layer_idx, which)
                        p = self._call_counts.get(key, 0)
                        self._call_counts[key] = p + 1
                        if p == 0:
                            cache_dict[layer_idx] = clone_detach_output(out)
                            return out
                        return move_like_output(cache_dict[layer_idx], out)
                    return _hk

                self.handles.append(sa.k_proj.register_forward_hook(_mk_kv_hook(li, "k", self._k0_cache)))
                self.handles.append(sa.v_proj.register_forward_hook(_mk_kv_hook(li, "v", self._v0_cache)))

            if self.attach_q_lora:
                qlin = resolve_proj_linear(sa.q_proj)

                def _mk_lora_hook(layer_idx: int, proj_tag: str):
                    def _hk(mod, inp, out):
                        if not self.enabled:
                            return out
                        key = (layer_idx, proj_tag)
                        p = self._call_counts.get(key, 0)
                        self._call_counts[key] = p + 1
                        if p == 0:
                            return out
                        ad_name = f"L{layer_idx}_p{p}_{proj_tag}"
                        if ad_name in self.adapters:
                            return out + self.adapters[ad_name](inp[0])
                        return out
                    return _hk

                self.handles.append(qlin.register_forward_hook(_mk_lora_hook(li, "q")))

            if self.attach_o_lora:
                olin = resolve_proj_linear(sa.o_proj)

                def _mk_o_hook(layer_idx: int, proj_tag: str):
                    def _hk(mod, inp, out):
                        if not self.enabled:
                            return out
                        key = (layer_idx, proj_tag)
                        p = self._call_counts.get(key, 0)
                        self._call_counts[key] = p + 1
                        if p == 0:
                            return out
                        ad_name = f"L{layer_idx}_p{p}_{proj_tag}"
                        if ad_name in self.adapters:
                            return out + self.adapters[ad_name](inp[0])
                        return out
                    return _hk

                self.handles.append(olin.register_forward_hook(_mk_o_hook(li, "o")))

    def remove(self) -> None:
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles.clear()
        self.reset_forward_state()


# ------------------------------------------------------------------------------
# 4. Arm 3: ~0.5M Zero-Init RMSNorm-Gated Residual Damper for Layer-17 R=4 Check
# ------------------------------------------------------------------------------
class Layer17R4Damper(nn.Module):
    """~0.50M-param zero-init RMSNorm-gated SwiGLU residual damper at the L17 loop-back boundary for Pass 4 (p == 3)."""

    def __init__(self, hidden_size: int, target_params: int = 500_000):
        super().__init__()
        # SwiGLU bottleneck: 3 * hidden_size * bottleneck + 2 * hidden_size (norm + channel_gate)
        bottleneck = max(16, int(round((target_params - 2 * hidden_size) / (3 * hidden_size))))
        self.hidden_size = hidden_size
        self.bottleneck = bottleneck
        self.rms_weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.w_gate = nn.Parameter(torch.empty(bottleneck, hidden_size, dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty(bottleneck, hidden_size, dtype=torch.float32))
        self.w_down = nn.Parameter(torch.zeros(hidden_size, bottleneck, dtype=torch.float32))
        # Per-channel residual damper gate on raw Pass-4 increment (h_p3 - h_p2), init sigmoid(-2.0) ~= 0.119
        self.step_gate_logit = nn.Parameter(torch.full((hidden_size,), -2.0, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.w_gate, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_up, a=math.sqrt(5))

    def _rmsnorm(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (x / rms) * self.rms_weight

    def forward(self, h_p2: torch.Tensor, h_p3: torch.Tensor) -> torch.Tensor:
        orig_dev = h_p3.device
        orig_dtype = h_p3.dtype
        p_dev = self.rms_weight.device
        h2 = h_p2.to(device=p_dev, dtype=torch.float32)
        h3 = h_p3.to(device=p_dev, dtype=torch.float32)
        alpha = torch.sigmoid(self.step_gate_logit)
        # Damped Pass-4 update + zero-init RMSNorm-gated corrective residual
        h_blend = h2 + alpha * (h3 - h2)
        xn = self._rmsnorm(h3)
        corr = F.linear(F.silu(F.linear(xn, self.w_gate)) * F.linear(xn, self.w_up), self.w_down)
        return (h_blend + corr).to(device=orig_dev, dtype=orig_dtype)


# ------------------------------------------------------------------------------
# 5. Chunked Exact Full-Vocab KL & Evaluation Utilities (OOM-Proof FP32)
# ------------------------------------------------------------------------------
@torch.no_grad()
def teacher_log_probs_to_cpu(teacher_logits: torch.Tensor, chunk_tokens: int = 32) -> torch.Tensor:
    """Compute exact FP32 log_softmax in small chunks and store on CPU in FP16 (zero GPU teacher VRAM during backward!)."""
    t_flat = teacher_logits[:, :-1, :].reshape(-1, teacher_logits.size(-1))
    n_tok = t_flat.size(0)
    chunks = []
    for start in range(0, n_tok, chunk_tokens):
        end = min(n_tok, start + chunk_tokens)
        chunks.append(F.log_softmax(t_flat[start:end].float(), dim=-1).to(torch.float16).cpu())
    return torch.cat(chunks, dim=0)


def compute_symmetric_kl_loss_from_cpu_teacher(
    student_logits: torch.Tensor,
    teacher_logp_cpu: torch.Tensor,
    chunk_tokens: int = 32,
) -> tuple[torch.Tensor, float, float]:
    """Compute exact full-vocab 0.5*(KL(student||teacher) + KL(teacher||student)) streaming teacher chunks from CPU."""
    s_flat = student_logits[:, :-1, :].reshape(-1, student_logits.size(-1))
    n_tok = s_flat.size(0)

    total_loss = s_flat.new_zeros((), dtype=torch.float32)
    kl_st_sum = 0.0
    kl_ts_sum = 0.0

    for start in range(0, n_tok, chunk_tokens):
        end = min(n_tok, start + chunk_tokens)
        ls = F.log_softmax(s_flat[start:end].float(), dim=-1)
        lt = teacher_logp_cpu[start:end].to(s_flat.device, dtype=torch.float32)
        ps = ls.exp()
        pt = lt.exp()
        kl_st = (ps * (ls - lt)).sum(dim=-1).sum()
        kl_ts = (pt * (lt - ls)).sum(dim=-1).sum()
        total_loss = total_loss + 0.5 * (kl_st + kl_ts)
        kl_st_sum += float(kl_st.detach().item())
        kl_ts_sum += float(kl_ts.detach().item())

    return total_loss / float(n_tok), kl_st_sum / float(n_tok), kl_ts_sum / float(n_tok)


@torch.no_grad()
def evaluate_against_teacher(
    model: nn.Module,
    eval_items: list[tuple[str, torch.Tensor]],
    teacher_ref: list[dict[str, torch.Tensor]],
    chunk_tokens: int = 32,
) -> dict[str, float]:
    """Compute exact held-out KL(student||native), KL(native||student), top-1 agreement, NLL, and PPL."""
    tot_tok = 0
    nll_sum = 0.0
    kl_st_sum = 0.0  # KL(P_student || P_native)
    kl_ts_sum = 0.0  # KL(P_native || P_student)
    top1_hits = 0

    for (_, ids), ref in zip(eval_items, teacher_ref):
        out = model(input_ids=ids, use_cache=False)
        lg = out.logits[:, :-1, :].reshape(-1, out.logits.size(-1))
        tgt = ids[:, 1:].reshape(-1).to(lg.device)
        t_logp_cpu = ref["log_probs"]  # float16 on CPU (N, V)
        t_top1 = ref["top1"].to(lg.device)

        n_tok = lg.size(0)
        tot_tok += n_tok
        top1_hits += int((lg.argmax(dim=-1) == t_top1).sum().item())

        for start in range(0, n_tok, chunk_tokens):
            end = min(n_tok, start + chunk_tokens)
            l_chunk = lg[start:end].float()
            ls = F.log_softmax(l_chunk, dim=-1)
            lt = t_logp_cpu[start:end].to(lg.device, dtype=torch.float32)
            ps = ls.exp()
            pt = lt.exp()
            nll_sum += float(F.cross_entropy(l_chunk, tgt[start:end], reduction="sum").item())
            kl_st_sum += float((ps * (ls - lt)).sum(dim=-1).sum().item())
            kl_ts_sum += float((pt * (lt - ls)).sum(dim=-1).sum().item())
        del out, lg

    mean_nll = nll_sum / tot_tok
    return {
        "n_tokens": int(tot_tok),
        "nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(20.0, mean_nll)), 4),
        "kl_tied_vs_native": round(kl_st_sum / tot_tok, 5),
        "kl_native_vs_tied": round(kl_ts_sum / tot_tok, 5),
        "top1_agreement_pct": round(100.0 * top1_hits / tot_tok, 3),
    }


def train_benice_arm(
    arm_name: str,
    model: nn.Module,
    llm: nn.Module,
    controller: BeNiceKVController,
    train_ids_list: list[torch.Tensor],
    eval_items: list[tuple[str, torch.Tensor]],
    teacher_ref: list[dict[str, torch.Tensor]],
    steps: int,
    lr: float,
    seed: int,
    chunk_tokens: int = 32,
) -> dict[str, Any]:
    """Train a BeNice! pass-specific LoRA arm with pure KL self-distillation (MLP-checkpointed for 23.7GB L4)."""
    t0 = time.time()
    n_params = controller.trainable_param_count()
    mb_bf16 = n_params * 2 / 1e6
    print(
        f"\n[{arm_name}] Installing hooks + MLP checkpointing | trainable_params={n_params:,} "
        f"({n_params/1e6:.4f}M) | BF16_size={mb_bf16:.3f} MB | steps={steps} | lr={lr}",
        flush=True,
    )

    controller.install()
    optimizer = torch.optim.AdamW(controller.adapters.parameters(), lr=lr, weight_decay=0.0)
    warmup = max(10, steps // 15)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    rng = random.Random(seed)
    order = list(range(len(train_ids_list)))
    loss_log = []
    torch.cuda.reset_peak_memory_stats()

    try:
        model.eval()  # Keep frozen base deterministic (no dropout noise)
        with MLPCheckpointContext(llm):
            for step in range(1, steps + 1):
                idx = order[(step - 1) % len(order)]
                if (step - 1) % len(order) == 0:
                    rng.shuffle(order)
                    idx = order[0]
                ids = train_ids_list[idx]

                # 1) Exact native 3-pass teacher logits -> offload FP16 log_probs to CPU before student forward!
                controller.enabled = False
                with torch.no_grad():
                    t_out = model(input_ids=ids, use_cache=False)
                    t_logp_cpu = teacher_log_probs_to_cpu(t_out.logits, chunk_tokens=chunk_tokens)
                    del t_out

                # 2) KV-tied + LoRA student logits (controller enabled, MLP checkpointed, grad on LoRA only)
                controller.enabled = True
                optimizer.zero_grad(set_to_none=True)
                s_out = model(input_ids=ids, use_cache=False)
                loss, kl_st, kl_ts = compute_symmetric_kl_loss_from_cpu_teacher(
                    s_out.logits, t_logp_cpu, chunk_tokens=chunk_tokens
                )
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(controller.adapters.parameters(), 1.0).item())
                optimizer.step()
                scheduler.step()

                del s_out, t_logp_cpu, loss
                if step % 25 == 0:
                    torch.cuda.empty_cache()

                if step == 1 or step % 50 == 0 or step == steps:
                    cur_lr = scheduler.get_last_lr()[0]
                    vram_gb = torch.cuda.max_memory_allocated() / 1e9
                    loss_log.append(
                        {
                            "step": step,
                            "kl_tied_vs_native": round(kl_st, 5),
                            "kl_native_vs_tied": round(kl_ts, 5),
                            "grad_norm": round(grad_norm, 4),
                            "lr": round(cur_lr, 6),
                        }
                    )
                    print(
                        f"  [{arm_name} step {step:3d}/{steps}] KL(tied||nat)={kl_st:.4f} | "
                        f"KL(nat||tied)={kl_ts:.4f} | gnorm={grad_norm:.3f} | lr={cur_lr:.5f} | "
                        f"peakVRAM={vram_gb:.2f} GB | elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )

        # Held-out N=24 evaluation
        torch.cuda.empty_cache()
        controller.enabled = True
        eval_metrics = evaluate_against_teacher(model, eval_items, teacher_ref, chunk_tokens=chunk_tokens)
        eval_metrics["trainable_params"] = int(n_params)
        eval_metrics["trainable_params_M"] = round(n_params / 1e6, 4)
        eval_metrics["trainable_mb_bf16"] = round(mb_bf16, 3)
        eval_metrics["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        eval_metrics["train_wall_sec"] = round(time.time() - t0, 1)
        eval_metrics["train_curve"] = loss_log
        print(
            f"  [{arm_name} HELD-OUT] KL(tied||nat)={eval_metrics['kl_tied_vs_native']:.5f} | "
            f"KL(nat||tied)={eval_metrics['kl_native_vs_tied']:.5f} | "
            f"top1={eval_metrics['top1_agreement_pct']:.2f}% | "
            f"PPL={eval_metrics['ppl']:.4f} (NLL={eval_metrics['nll']:.5f}) | "
            f"peakVRAM={eval_metrics['peak_vram_gb']:.2f} GB",
            flush=True,
        )
        return eval_metrics
    finally:
        controller.remove()
        gc.collect()
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------
# 6. Main Execution
# ------------------------------------------------------------------------------
def main():
    args = parse_args()
    t_all = time.time()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    print("=" * 78, flush=True)
    print("EXP-022: BENICE-LOOP-KV-MICRO + BONUS L17 R=4 STABILITY KILL-TEST", flush=True)
    print("=" * 78, flush=True)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] {gpu_name} ({gpu_gb:.1f} GB)", flush=True)
    else:
        raise RuntimeError("EXP-022 requires a CUDA GPU (Colab L4 23.7GB or A100 40GB/80GB).")

    is_l4_class = gpu_gb <= 28.0
    train_seq_len = args.train_seq_len if args.train_seq_len > 0 else (160 if is_l4_class else 256)
    eval_max_len = args.eval_max_len if args.eval_max_len > 0 else (384 if is_l4_class else 512)
    chunk_tokens = 32 if is_l4_class else 64
    print(
        f"[Config] L4_memory_guard={is_l4_class} | train_seq_len={train_seq_len} | "
        f"eval_len=[{args.eval_min_len}, {eval_max_len}] | kl_chunk={chunk_tokens}",
        flush=True,
    )

    # Load thinkingmachines/Inkling-2-Mini via AutoModelForImageTextToText + device_map='auto'
    t_load = time.time()
    tok, model, llm = load_inkling2_mini(args.model_id)
    input_device = get_input_device(model)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(
        f"[Load] {args.model_id} ready in {time.time()-t_load:.1f}s | "
        f"input_device={input_device} | adapter_device={device} | "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    # 1) Tokenize N=24 held-out eval (256-384/512 tokens) & 200 training prompts
    eval_items: list[tuple[str, torch.Tensor]] = []
    eval_lens = []
    for name, text in HELD_OUT_EVAL_TEXTS:
        ids = tok(text, return_tensors="pt", add_special_tokens=True).input_ids
        if ids.shape[1] < args.eval_min_len:
            pad_ext = (
                "\nSummary Verification: Re-check every intermediate step, boundary condition, and invariant "
                "above to confirm complete mathematical and algorithmic rigor across all edge cases."
            )
            while ids.shape[1] < args.eval_min_len:
                text = text + pad_ext
                ids = tok(text, return_tensors="pt", add_special_tokens=True).input_ids
        if ids.shape[1] > eval_max_len:
            ids = ids[:, :eval_max_len]
        eval_lens.append(int(ids.shape[1]))
        eval_items.append((name, ids.to(input_device)))

    raw_train_texts = build_training_corpus(n_prompts=200, seed=args.seed)
    train_ids_list: list[torch.Tensor] = []
    train_lens = []
    for txt in raw_train_texts:
        ids = tok(txt, return_tensors="pt", add_special_tokens=True, truncation=True, max_length=train_seq_len).input_ids
        train_lens.append(int(ids.shape[1]))
        train_ids_list.append(ids.to(input_device))

    print(
        f"[Data] Held-out eval: N={len(eval_items)} seqs (len min={min(eval_lens)}, "
        f"mean={sum(eval_lens)/len(eval_lens):.1f}, max={max(eval_lens)}, total_tok={sum(eval_lens)}) | "
        f"Train: N={len(train_ids_list)} seqs (mean_len={sum(train_lens)/len(train_lens):.1f})",
        flush=True,
    )

    # 2) Dynamic Architecture Inspection
    arch = inspect_architecture(llm, model, eval_items[0][1][:, :64])
    loop_start = arch["loop_start"]
    loop_end = arch["loop_end"]
    orig_passes = arch["orig_num_passes"]
    looped_global = arch["looped_global_layers"]
    print(
        f"[Arch] layers={arch['num_layers']} | core=L{loop_start}..L{loop_end-1} x {orig_passes} passes | "
        f"global={arch['global_layers']} | looped_global={looped_global}",
        flush=True,
    )
    print(f"[Arch] Looped global projections: {json.dumps(arch['proj_shapes'])}", flush=True)
    print(f"[Arch] Untrained cross-pass KV cosine (EXP-013 check): {json.dumps(arch['cross_pass_kv_cosine'])}", flush=True)

    results: dict[str, Any] = {
        "experiment": "EXP-022_BENICE_LOOP_KV_MICRO",
        "model_id": args.model_id,
        "gpu": torch.cuda.get_device_name(0),
        "architecture": arch,
        "dataset": {
            "eval_n": len(eval_items),
            "eval_len_min": min(eval_lens),
            "eval_len_mean": round(sum(eval_lens) / len(eval_lens), 1),
            "eval_len_max": max(eval_lens),
            "train_n": len(train_ids_list),
            "train_len_mean": round(sum(train_lens) / len(train_lens), 1),
        },
    }

    try:
        # ======================================================================
        # ARM 0: Native 3-pass Baseline (cache FP16 log-probs on CPU as exact teacher oracle)
        # ======================================================================
        print("\n" + "-" * 78, flush=True)
        print("ARM 0: Native 3-pass Inkling-2-Mini Baseline (Held-Out N=24)", flush=True)
        print("-" * 78, flush=True)
        set_loop_passes(llm, orig_passes)
        t0 = time.time()
        teacher_ref: list[dict[str, torch.Tensor]] = []
        tot_tok_0 = 0
        nll_sum_0 = 0.0
        with torch.no_grad():
            for _, ids in eval_items:
                out = model(input_ids=ids, use_cache=False)
                lg = out.logits[:, :-1, :].reshape(-1, out.logits.size(-1))
                tgt = ids[:, 1:].reshape(-1).to(lg.device)
                n_tok = lg.size(0)
                tot_tok_0 += n_tok
                top1_cpu = lg.argmax(dim=-1).cpu()
                chunks_lp = []
                for start in range(0, n_tok, chunk_tokens):
                    end = min(n_tok, start + chunk_tokens)
                    l_ch = lg[start:end].float()
                    nll_sum_0 += float(F.cross_entropy(l_ch, tgt[start:end], reduction="sum").item())
                    chunks_lp.append(F.log_softmax(l_ch, dim=-1).to(torch.float16).cpu())
                teacher_ref.append({"log_probs": torch.cat(chunks_lp, dim=0), "top1": top1_cpu})
                del out, lg, chunks_lp
        torch.cuda.empty_cache()

        arm0_nll = nll_sum_0 / tot_tok_0
        arm0 = {
            "n_tokens": int(tot_tok_0),
            "nll": round(arm0_nll, 5),
            "ppl": round(math.exp(min(20.0, arm0_nll)), 4),
            "eval_wall_sec": round(time.time() - t0, 1),
        }
        results["arm0_native_baseline"] = arm0
        print(f"  [Arm 0 Native] NLL={arm0['nll']:.5f} | PPL={arm0['ppl']:.4f} | tokens={tot_tok_0} ({arm0['eval_wall_sec']}s)", flush=True)

        # ======================================================================
        # ARM 1: Untrained KV-Tying Control (reproduces EXP-013)
        # ======================================================================
        print("\n" + "-" * 78, flush=True)
        print("ARM 1: Untrained KV-Tying Control (Reproduces EXP-013)", flush=True)
        print("-" * 78, flush=True)
        ctrl_arm1 = BeNiceKVController(
            llm, looped_global, orig_passes, tie_kv=True, attach_q_lora=False, attach_o_lora=False, device=device
        )
        ctrl_arm1.install()
        try:
            arm1 = evaluate_against_teacher(model, eval_items, teacher_ref, chunk_tokens=chunk_tokens)
            arm1["delta_nll_vs_native"] = round(arm1["nll"] - arm0["nll"], 5)
        finally:
            ctrl_arm1.remove()
        results["arm1_untrained_kv_tying"] = arm1
        print(
            f"  [Arm 1 Untrained KV-Tied] KL(tied||nat)={arm1['kl_tied_vs_native']:.5f} | "
            f"KL(nat||tied)={arm1['kl_native_vs_tied']:.5f} | top1={arm1['top1_agreement_pct']:.2f}% | "
            f"PPL={arm1['ppl']:.4f} (dNLL={arm1['delta_nll_vs_native']:+.5f})",
            flush=True,
        )

        # ======================================================================
        # ARM 2: EXP-022 BeNice! Rank-16 Pass-Specific Q-Rotation LoRA (300 steps)
        # ======================================================================
        print("\n" + "-" * 78, flush=True)
        print(f"ARM 2: EXP-022 BeNice! Rank-{args.lora_rank} Pass-1/2 Q-Rotation LoRA ({args.steps} steps)", flush=True)
        print("-" * 78, flush=True)
        ctrl_arm2 = BeNiceKVController(
            llm,
            looped_global,
            orig_passes,
            tie_kv=True,
            attach_q_lora=True,
            attach_o_lora=False,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            device=device,
        )
        arm2 = train_benice_arm(
            "Arm2_Q_LoRA",
            model,
            llm,
            ctrl_arm2,
            train_ids_list,
            eval_items,
            teacher_ref,
            steps=args.steps,
            lr=args.lr,
            seed=args.seed,
            chunk_tokens=chunk_tokens,
        )
        arm2["delta_nll_vs_native"] = round(arm2["nll"] - arm0["nll"], 5)
        arm2["kl_reduction_vs_arm1_pct"] = round(
            (1.0 - arm2["kl_tied_vs_native"] / max(1e-9, arm1["kl_tied_vs_native"])) * 100.0, 2
        )
        results["arm2_benice_q_lora"] = arm2
        del ctrl_arm2
        gc.collect()
        torch.cuda.empty_cache()

        # Optional Arm 2b: Q+O Rank-16 LoRA (auto if Q-only is borderline/fails, or always)
        q_only_pass = (arm2["kl_tied_vs_native"] <= 0.04) and (arm2["top1_agreement_pct"] >= 96.0)
        q_only_borderline = (arm2["kl_tied_vs_native"] > 0.032) or (arm2["top1_agreement_pct"] < 96.5)
        run_qo = (args.qo_mode == "always") or (args.qo_mode == "auto" and (not q_only_pass or q_only_borderline))
        arm2b = None
        if run_qo:
            print("\n" + "-" * 78, flush=True)
            print(f"ARM 2b (Optional): Rank-{args.lora_rank} Pass-1/2 Q+O LoRA ({args.steps} steps)", flush=True)
            print("-" * 78, flush=True)
            ctrl_arm2b = BeNiceKVController(
                llm,
                looped_global,
                orig_passes,
                tie_kv=True,
                attach_q_lora=True,
                attach_o_lora=True,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                device=device,
            )
            arm2b = train_benice_arm(
                "Arm2b_QO_LoRA",
                model,
                llm,
                ctrl_arm2b,
                train_ids_list,
                eval_items,
                teacher_ref,
                steps=args.steps,
                lr=args.lr,
                seed=args.seed + 1,
                chunk_tokens=chunk_tokens,
            )
            arm2b["delta_nll_vs_native"] = round(arm2b["nll"] - arm0["nll"], 5)
            arm2b["kl_reduction_vs_arm1_pct"] = round(
                (1.0 - arm2b["kl_tied_vs_native"] / max(1e-9, arm1["kl_tied_vs_native"])) * 100.0, 2
            )
            results["arm2b_benice_qo_lora"] = arm2b
            del ctrl_arm2b
            gc.collect()
            torch.cuda.empty_cache()

        # ======================================================================
        # ARM 3: Bonus Layer-17 R=4 Stability Check (@tryingET)
        # ======================================================================
        print("\n" + "-" * 78, flush=True)
        print(f"ARM 3 (Bonus @tryingET): Native K=4 vs ~0.5M RMSNorm-Gated L17 Residual Damper ({args.r4_steps} steps)", flush=True)
        print("-" * 78, flush=True)
        t_r4 = time.time()
        # 3a) Evaluate Native K=4 (expected blowup from EXP-005)
        set_loop_passes(llm, orig_passes + 1)
        arm3_native_k4 = evaluate_against_teacher(model, eval_items, teacher_ref, chunk_tokens=chunk_tokens)
        print(
            f"  [Arm 3a Native K=4] KL(K4||K3)={arm3_native_k4['kl_tied_vs_native']:.5f} | "
            f"top1={arm3_native_k4['top1_agreement_pct']:.2f}% | "
            f"PPL={arm3_native_k4['ppl']:.4f} (vs K=3 PPL={arm0['ppl']:.4f})",
            flush=True,
        )

        # 3b) Train ~0.5M zero-init RMSNorm-gated residual damper on L17 loop-back boundary for K=4
        damper = Layer17R4Damper(arch["hidden_size"], target_params=500_000).to(device)
        damper_params = sum(p.numel() for p in damper.parameters())
        damper_mb = damper_params * 2 / 1e6
        print(
            f"  [Arm 3b Damper] params={damper_params:,} ({damper_params/1e6:.4f}M, {damper_mb:.3f} MB BF16) | "
            f"bottleneck={damper.bottleneck} | training {args.r4_steps} steps...",
            flush=True,
        )

        r4_state = {"enabled": True, "call_idx": 0, "h_p2": None}

        def _r4_reset(mod, inp):
            r4_state["call_idx"] = 0
            r4_state["h_p2"] = None

        def _r4_l17_hook(mod, inp, out):
            if not r4_state["enabled"]:
                return out
            p = r4_state["call_idx"]
            r4_state["call_idx"] = p + 1
            if p == orig_passes - 1:  # Pass 2 exit (K=3 output)
                r4_state["h_p2"] = out.detach()
                return out
            if p == orig_passes:      # Pass 3 exit (K=4 output)
                return damper(r4_state["h_p2"], out)
            return out

        h_r4_reset = llm.register_forward_pre_hook(_r4_reset)
        h_r4_l17 = llm.layers[loop_end - 1].register_forward_hook(_r4_l17_hook)
        opt_r4 = torch.optim.AdamW(damper.parameters(), lr=args.r4_lr, weight_decay=0.0)
        rng_r4 = random.Random(args.seed + 7)
        try:
            with MLPCheckpointContext(llm):
                for step in range(1, args.r4_steps + 1):
                    ids = train_ids_list[rng_r4.randrange(len(train_ids_list))]

                    # Native K=3 teacher -> offload log_probs to CPU before student forward
                    r4_state["enabled"] = False
                    set_loop_passes(llm, orig_passes)
                    with torch.no_grad():
                        t_out = model(input_ids=ids, use_cache=False)
                        t_logp_cpu = teacher_log_probs_to_cpu(t_out.logits, chunk_tokens=chunk_tokens)
                        del t_out

                    # Damped K=4 student (MLP checkpointed)
                    r4_state["enabled"] = True
                    set_loop_passes(llm, orig_passes + 1)
                    opt_r4.zero_grad(set_to_none=True)
                    s_out = model(input_ids=ids, use_cache=False)
                    kl_loss, kl_st, _ = compute_symmetric_kl_loss_from_cpu_teacher(
                        s_out.logits, t_logp_cpu, chunk_tokens=chunk_tokens
                    )
                    # Chunked CE term (0.15) so damper preserves language quality without FP32 full-seq logit spike
                    s_flat = s_out.logits[:, :-1, :].reshape(-1, s_out.logits.size(-1))
                    tgt_flat = ids[:, 1:].reshape(-1).to(s_flat.device)
                    ce_sum = s_flat.new_zeros((), dtype=torch.float32)
                    for st_i in range(0, s_flat.size(0), chunk_tokens):
                        en_i = min(s_flat.size(0), st_i + chunk_tokens)
                        ce_sum = ce_sum + F.cross_entropy(s_flat[st_i:en_i].float(), tgt_flat[st_i:en_i], reduction="sum")
                    ce_loss = ce_sum / float(s_flat.size(0))
                    loss = 0.85 * kl_loss + 0.15 * ce_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(damper.parameters(), 1.0)
                    opt_r4.step()
                    del s_out, s_flat, t_logp_cpu, kl_loss, ce_loss, loss
                    if step % 25 == 0:
                        torch.cuda.empty_cache()

                    if step == 1 or step % 25 == 0 or step == args.r4_steps:
                        g_mean = float(torch.sigmoid(damper.step_gate_logit).mean().item())
                        print(
                            f"  [Arm3b step {step:3d}/{args.r4_steps}] KL(K4d||K3)={kl_st:.4f} | "
                            f"mean_pass4_gate={g_mean:.4f} | elapsed={time.time()-t_r4:.1f}s",
                            flush=True,
                        )

            r4_state["enabled"] = True
            set_loop_passes(llm, orig_passes + 1)
            arm3_damped_k4 = evaluate_against_teacher(model, eval_items, teacher_ref, chunk_tokens=chunk_tokens)
            arm3_damped_k4["trainable_params"] = int(damper_params)
            arm3_damped_k4["trainable_params_M"] = round(damper_params / 1e6, 4)
            arm3_damped_k4["trainable_mb_bf16"] = round(damper_mb, 3)
            arm3_damped_k4["mean_pass4_gate"] = round(float(torch.sigmoid(damper.step_gate_logit).mean().item()), 4)
            arm3_damped_k4["wall_sec"] = round(time.time() - t_r4, 1)
            print(
                f"  [Arm 3b Damped K=4 HELD-OUT] KL(K4d||K3)={arm3_damped_k4['kl_tied_vs_native']:.5f} | "
                f"top1={arm3_damped_k4['top1_agreement_pct']:.2f}% | "
                f"PPL={arm3_damped_k4['ppl']:.4f} (vs Native K=4 PPL={arm3_native_k4['ppl']:.4f}, "
                f"K=3 PPL={arm0['ppl']:.4f}) | mean_pass4_gate={arm3_damped_k4['mean_pass4_gate']:.4f}",
                flush=True,
            )
            results["arm3_layer17_r4_stability"] = {
                "k3_native_ppl": arm0["ppl"],
                "k4_native": arm3_native_k4,
                "k4_damped": arm3_damped_k4,
                "stabilized": bool(
                    arm3_damped_k4["ppl"] < arm3_native_k4["ppl"] and arm3_damped_k4["kl_tied_vs_native"] < 0.15
                ),
            }
        finally:
            h_r4_reset.remove()
            h_r4_l17.remove()
            set_loop_passes(llm, orig_passes)
            del damper

        # ======================================================================
        # HARD KILL GATE VERDICT
        # ======================================================================
        gate_kl_ok = bool(arm2["kl_tied_vs_native"] <= 0.04)
        gate_top1_ok = bool(arm2["top1_agreement_pct"] >= 96.0)
        exp022_pass = bool(gate_kl_ok and gate_top1_ok)

        qo_pass = None
        if arm2b is not None:
            qo_pass = bool((arm2b["kl_tied_vs_native"] <= 0.04) and (arm2b["top1_agreement_pct"] >= 96.0))

        # KV compression arithmetic (8 -> 4 global slots on Inkling-2 = -50% global KV; stacked w/ EXP-009 2.25 bpp)
        n_global_total = len(arch["global_layers"])
        n_looped_global = len(looped_global)
        slots_native = (n_global_total - n_looped_global) + n_looped_global * orig_passes
        slots_tied = n_global_total
        kv_slot_reduction_pct = round((1.0 - slots_tied / slots_native) * 100.0, 2)

        results["kill_gate"] = {
            "criterion": "KL(Arm2_tied || Arm0_native) <= 0.04 AND top1_agreement >= 96.0%",
            "arm2_q_only_kl_tied_vs_native": arm2["kl_tied_vs_native"],
            "arm2_q_only_top1_agreement_pct": arm2["top1_agreement_pct"],
            "gate_kl_le_0_04": gate_kl_ok,
            "gate_top1_ge_96_0": gate_top1_ok,
            "EXP022_PASS": exp022_pass,
            "arm2b_qo_pass": qo_pass,
            "verdict": "PASS" if exp022_pass else ("PASS_WITH_QO_ONLY" if qo_pass else "FAIL_KILL"),
            "global_kv_slots_native": slots_native,
            "global_kv_slots_tied": slots_tied,
            "global_kv_reduction_pct": kv_slot_reduction_pct,
            "stacked_kv_compression_vs_fp8_with_exp009": round((8.0 / 2.25) * (slots_native / slots_tied), 2),
        }
        results["total_wall_sec"] = round(time.time() - t_all, 1)

        print("\n" + "=" * 78, flush=True)
        print(
            f"EXP-022 VERDICT: {results['kill_gate']['verdict']} | "
            f"KL(tied||nat)={arm2['kl_tied_vs_native']:.5f} (<=0.04: {gate_kl_ok}) | "
            f"top1={arm2['top1_agreement_pct']:.2f}% (>=96.0%: {gate_top1_ok}) | "
            f"KV slots {slots_native}->{slots_tied} (-{kv_slot_reduction_pct:.1f}%) | "
            f"Total wall={results['total_wall_sec']}s",
            flush=True,
        )
        print("=" * 78, flush=True)
        print("EXP022_RESULT_JSON_START", flush=True)
        print(json.dumps(results, indent=2), flush=True)
        print("EXP022_RESULT_JSON_END", flush=True)

    finally:
        set_loop_passes(llm, orig_passes)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
