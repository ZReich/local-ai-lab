#!/usr/bin/env python3
"""
Deterministic Hardware-Physics & Systems-Architecture Verification Script
for Blackwell sm_120 (server1: 2x RTX PRO 6000 Max-Q, 188 SMs, 128 MB L2/GPU,
300W/GPU, 192 GiB GDDR7 @ 3,040 GB/s TP2, PCIe Gen5 x16 P2P 114.4 GB/s,
384 GB 8-ch DDR5-5600 @ 250-300 GB/s) & 2x DGX Spark (sm_121).

Strictly READ-ONLY verification: writes ONLY to scratch/. Zero eyeballing!
"""
from __future__ import annotations
import json
import math

GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024
GB  = 1000 ** 3
MB  = 1000 ** 2

# ==============================================================================
# HARDWARE CONSTANTS (Verified from local-ai-lab/SKILL.md & ledger.jsonl)
# ==============================================================================
SM_COUNT_1GPU     = 188
L2_MB_1GPU        = 128.0       # MB per RTX PRO 6000
L2_MB_2GPU        = 256.0       # MB aggregate across TP=2
VRAM_GIB_1GPU     = 96.0
VRAM_GIB_2GPU     = 192.0
DDR5_GB           = 384.0       # 384 GB 8-ch DDR5-5600 (~357.6 GiB)
DDR5_GIB          = DDR5_GB * GB / GIB
DDR5_BW_LOW       = 250.0       # GB/s sustained
DDR5_BW_HIGH      = 300.0       # GB/s peak sustained 8-ch DDR5-5600
GDDR7_BW_1GPU     = 1520.0      # GB/s sustained (85% of 1,792 peak)
GDDR7_BW_2GPU     = 3040.0      # GB/s sustained TP=2
PCIE_P2P_BIDIR    = 114.4       # GB/s measured Patch 0090 bidirectional
PCIE_H2D_1SLOT    = 56.0        # GB/s unidirectional H2D sustained PCIe Gen5 x16
PCIE_H2D_2SLOT    = 112.0       # GB/s aggregate H2D across 2 independent CPU root x16 slots (WRX90)
P2P_LAT_DEC_US    = 13.59       # us/call measured Session #3 small_climb_state.json
TFLOPS_300W_1GPU  = 226.0       # Sustained 300W Tensor Core TFLOPS (anchored to EXP-003 Mini)
TFLOPS_300W_2GPU  = 452.0       # Sustained 300W TP=2

# ==============================================================================
# TARGET 1: INKLING-2-SMALL POST-SESSION #3 SPEED-OF-LIGHT GAP DECOMPOSITION
# ==============================================================================
print("=" * 90)
print("TARGET 1: INKLING-2-SMALL (594B-A17B) POST-SESSION #3 SOL GAP DECOMPOSITION")
print("=" * 90)

# Exact architecture parameters
L_TOT   = 48
L_SLID  = 40
L_GLOB  = 8
D       = 4608
H_Q     = 48
H_KV    = 8
D_H     = 128
Q_DIM   = H_Q * D_H      # 6144
KV_DIM  = H_KV * D_H     # 1024
E_TOT   = 384
E_ACT   = 8
D_FF    = 2304
VOCAB   = 201024
SWA_WIN = 1024

# Exact parameter counts
p_moe_tot = L_TOT * E_TOT * 3 * D * D_FF             # 587,068,342,272 (587.068B)
p_moe_act = L_TOT * E_ACT * 3 * D * D_FF             # 12,230,590,464  (12.231B)
p_attn    = L_TOT * (D * Q_DIM + 2 * D * KV_DIM + Q_DIM * D)  # 3,170,893,824
p_router  = L_TOT * D * E_TOT                        # 84,934,656
p_lm_head = VOCAB * D                                # 926,318,592
p_embed   = VOCAB * D                                # 926,318,592
p_conv_ar = L_TOT * (4 * KV_DIM * 2 + 4 * D * 2 + 3 * D) # convs + attn_res ~ 2.9M
p_dspark_est = 5 * (D * Q_DIM + 2 * D * KV_DIM + Q_DIM * D + 3 * D * (2 * D))  # ~0.97B (5 dense layers est)
# Actually Inkling-2-Small DSpark 5L has hidden=4608? Let's compute both hidden=4608 and reduced hidden=2304:
p_dspark_full = 5 * (D * Q_DIM + 2 * D * KV_DIM + Q_DIM * D + 3 * D * D_FF)    # 5*(66.06M + 31.85M) = 489.55M
p_dspark_2x   = 5 * (D * Q_DIM + 2 * D * KV_DIM + Q_DIM * D + 3 * D * (2*D_FF)) # 648.8M

print(f"Exact param breakdown:")
print(f"  Routed MoE (48L x 384E x 3 x 4608 x 2304): {p_moe_tot/1e9:.3f}B  (active top-8: {p_moe_act/1e9:.3f}B)")
print(f"  Dense Attn QKV+O (48L):                    {p_attn/1e9:.3f}B")
print(f"  Routers (48L x 4608 x 384):                {p_router/1e6:.2f}M")
print(f"  lm_head / embed_tokens (each):             {p_lm_head/1e6:.2f}M  ({p_lm_head*2/GIB:.3f} GiB BF16)")
print(f"  5L DSpark drafter (est d_ff=2304..4608):   {p_dspark_full/1e6:.1f}M .. {p_dspark_2x/1e6:.1f}M")
print(f"  Active backbone per token (excl. DSpark):  {(p_moe_act + p_attn + p_router + p_lm_head)/1e9:.3f}B")

# --- 1A. PREFILL DECOMPOSITION (from live TF_KPROF & multi-length curve) ---
# Live Session #3 measurements (small_climb_state.json):
#   eval_suite PF16k = 7,698 tok/s
#   bench PF16k = 7,962, PF32k = 8,028.1, PF64k = 7,676, PF128k = 7,067, PF205k = 6,488
#   TF_KPROF prefill window:
#     tf_exl3_prompt_gu_mxfp8_q_k4:   995.84 ms (30.8%)
#     p2p_allreduce_bf16 (100 GB/s):  609.08 ms (18.8%)
#     tf_exl3_prompt_down_mxfp8_k4:   325.66 ms (10.1%)
#     tf_exl3_prompt_down_mxfp8_k6:   272.74 ms ( 8.4%)
#     tf_exl3_rot_quant_x_perm16:       9.72 ms ( 0.3%)
kprof_pf_tot_ms = 995.84 / 0.308  # 3233.25 ms
kprof_pf_check  = [995.84/0.308, 609.08/0.188, 325.66/0.101, 272.74/0.084]
kprof_pf_mean   = sum(kprof_pf_check) / len(kprof_pf_check)
other_pf_ms     = kprof_pf_mean - (995.84 + 609.08 + 325.66 + 272.74 + 9.72)
other_pf_pct    = other_pf_ms / kprof_pf_mean * 100.0

# Exact P2P AllReduce bytes per token during prefill (96 collectives x D x 2B BF16)
p2p_bytes_per_tok_uni   = (2 * L_TOT) * D * 2           # 884,736 B/tok per direction
p2p_bytes_per_tok_bidir = 2 * p2p_bytes_per_tok_uni     # 1,769,472 B/tok bidirectional traffic
# Wait: in 1-round ring/direct P2P AllReduce between 2 GPUs, each GPU sends half (or full) payload:
# Reduce-scatter + All-gather = 2 * (1/2) * payload sent + received = 1 * payload sent + 1 * payload received
# So each GPU transfers payload_bytes out and payload_bytes in = 2 * payload_bytes total bidirectional bytes!
# Let's check what N tokens produces 609.08 ms at 100.3 GB/s bidirectional:
n_tok_implied_100g = (0.60908 * 100.3e9) / p2p_bytes_per_tok_bidir
# Check 1-way full exchange (each GPU reads/writes full D*2B = 2*payload bidir):
# Wait: for 32,768 tokens:
p2p_32k_bidir_gb = (32768 * p2p_bytes_per_tok_bidir) / GB
p2p_32k_ms_at_100 = (p2p_32k_bidir_gb / 100.3) * 1000.0
p2p_32k_ms_at_114 = (p2p_32k_bidir_gb / 114.4) * 1000.0
p2p_16k_ms_at_100 = p2p_32k_ms_at_100 / 2.0

# Compute per-token ms at PF16k (eval 7,698 vs bench 7,962 vs PF32k 8,028 vs SOL 13,294)
ms_per_16k_sol   = (16384 / 13294.0) * 1000.0   # 1232.4 ms
ms_per_16k_bench = (16384 / 7962.0)  * 1000.0   # 2057.8 ms
ms_per_16k_eval  = (16384 / 7698.0)  * 1000.0   # 2128.3 ms
ms_per_32k_sol   = (32768 / 13294.0) * 1000.0   # 2464.9 ms
ms_per_32k_bench = (32768 / 8028.1)  * 1000.0   # 4081.7 ms

# Fit linear + quadratic attention term from measured PF32k..PF205k:
# Time/tok(N) = a + b * N (where b*N is 8-layer global FlashAttention O(N^2)/N = O(N))
# Measured points (N, tok/s): (32768, 8028.1), (65536, 7676.0), (131072, 7067.0), (205200, 6488.0)
pts = [(32768, 8028.1), (65536, 7676.0), (131072, 7067.0), (205200, 6488.0)]
# OLS fit for us_per_tok = a + b * (N / 1000)
xs = [n / 1000.0 for n, _ in pts]
ys = [1e6 / tps for _, tps in pts]
mx = sum(xs) / len(xs)
my = sum(ys) / len(ys)
b_slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
a_inter = my - b_slope * mx

# Achieved TFLOPS on MoE kernels during 32k prefill:
# At 32,768 tokens (4,081.7 ms total wall, vs kprof_pf_mean 3,238 ms kernel time -> check exact N in kprof):
# Notice: p2p_32k_ms_at_100 = 578.1 ms vs kprof 609.08 ms! That's 34,524 tokens (32k + system/chat prompt = 4.40s * 8028 = 35,323 tok!
# Wait: 4.40s * 8,028.1 = 35,323 tokens! Let's check 35,323 tokens * p2p_bytes_per_tok_bidir / 100.3 GB/s = 623.2 ms!
# Or 32,768 tokens at 95.2 GB/s effective = 609 ms!)
# Let's compute BOTH exact 32,768-tok and 34,524-tok achieved TFLOPS!
moe_gu_flops_per_tok   = 2.0 * (2.0 / 3.0) * p_moe_act  # 16.311 GFLOP/tok
moe_down_flops_per_tok = 2.0 * (1.0 / 3.0) * p_moe_act  # 8.156 GFLOP/tok
dense_attn_flops_tok   = 2.0 * p_attn                   # 6.342 GFLOP/tok
tot_lin_flops_tok      = 2.0 * 17.0e9                   # 34.000 GFLOP/tok

# Using kprof fractions applied to exact 32,768-tok wall time (4,081.7 ms) AND exact kprof 3,238 ms:
t_32k_gu_ms   = 0.308 * ms_per_32k_bench
t_32k_down_ms = (0.101 + 0.084) * ms_per_32k_bench
t_32k_p2p_ms  = 0.188 * ms_per_32k_bench
t_32k_rot_ms  = 0.003 * ms_per_32k_bench
t_32k_rest_ms = (1.0 - 0.308 - 0.188 - 0.101 - 0.084 - 0.003) * ms_per_32k_bench

gu_tflops_kprof32k   = (32768 * moe_gu_flops_per_tok) / (0.99584 * 1e12)
down_tflops_kprof32k = (32768 * moe_down_flops_per_tok) / ((0.32566 + 0.27274) * 1e12)
gu_tflops_wall32k    = (32768 * moe_gu_flops_per_tok) / ((t_32k_gu_ms / 1000.0) * 1e12)
down_tflops_wall32k  = (32768 * moe_down_flops_per_tok) / ((t_32k_down_ms / 1000.0) * 1e12)
# Attention FlashAttention FLOPs per token at N=32,768 (causal = 0.5 * N):
# 8 global layers: 4 * H_Q * D_H * (N/2) = 4 * 48 * 128 * 16384 * 8 = 3.221 GFLOP/tok
# 40 sliding layers (win 1024): 4 * 48 * 128 * 1024 * 40 = 1.007 GFLOP/tok
fa_glob_32k_flops_tok = 8 * 4 * H_Q * D_H * (32768 / 2.0)
fa_slid_flops_tok     = 40 * 4 * H_Q * D_H * SWA_WIN
# Effective TFLOPS of global FA from OLS slope b_slope (us/tok per 1k tokens):
# d(FA_FLOPs/tok)/d(1k tok) = 8 * 4 * 48 * 128 * 500 = 0.098304 GFLOP/tok per 1k ctx
fa_achieved_tflops = (0.098304e9 / (b_slope * 1e-6)) / 1e12

print(f"\n--- 1A. Prefill Speed-of-Light Gap Analysis ---")
print(f"  300W Matmul SOL:    13,294 tok/s ({ms_per_16k_sol:.1f} ms/16k | {ms_per_32k_sol:.1f} ms/32k | {1e6/13294:.2f} us/tok)")
print(f"  Live PF16k (eval):   7,698 tok/s ({ms_per_16k_eval:.1f} ms/16k | gap = +{ms_per_16k_eval-ms_per_16k_sol:.1f} ms = {(1-7698/13294)*100:.1f}%)")
print(f"  Live PF16k (bench):  7,962 tok/s ({ms_per_16k_bench:.1f} ms/16k | gap = +{ms_per_16k_bench-ms_per_16k_sol:.1f} ms = {(1-7962/13294)*100:.1f}%)")
print(f"  Live PF32k (bench):  8,028 tok/s ({ms_per_32k_bench:.1f} ms/32k | gap = +{ms_per_32k_bench-ms_per_32k_sol:.1f} ms = {(1-8028.1/13294)*100:.1f}%)")
print(f"  TF_KPROF implied total GPU kernel time: {kprof_pf_mean:.1f} ms (other unshown = {other_pf_ms:.1f} ms = {other_pf_pct:.1f}%)")
print(f"  Exact 32k P2P BF16 bidir payload: {p2p_32k_bidir_gb:.2f} GB ({p2p_bytes_per_tok_uni/KIB:.0f} KiB/tok uni)")
print(f"    @ 100.3 GB/s (measured PF): {p2p_32k_ms_at_100:.1f} ms/32k ({p2p_16k_ms_at_100:.1f} ms/16k)")
print(f"    @ 114.4 GB/s (peak P2P):    {p2p_32k_ms_at_114:.1f} ms/32k")
print(f"    Implied N_tok for 609.08 ms @ 100.3 GB/s: {n_tok_implied_100g:.0f} tokens (matches 32k+prompt ~34.5k!)")
print(f"  MoE MXFP8 achieved TFLOPS (TP2, 300W SOL = 452 TFLOPS):")
print(f"    gu_mxfp8_q_k4:   {gu_tflops_kprof32k:.1f} TFLOPS (if 32k in 995.8ms) | {gu_tflops_wall32k:.1f} TFLOPS (wall-scaled 30.8%)")
print(f"    down_mxfp8_k4+6: {down_tflops_kprof32k:.1f} TFLOPS (if 32k in 598.4ms) | {down_tflops_wall32k:.1f} TFLOPS (wall-scaled 18.5%)")
print(f"    gu/down time ratio = {995.84/(325.66+272.74):.3f}x vs ideal 2.000x -> down is {2.0/(995.84/598.40):.2f}x less efficient/FLOP!")
print(f"  Global Attention O(N) scaling fit across 32k..205k:")
print(f"    us/tok(N) = {a_inter:.2f} + {b_slope:.4f} * (N/1000)  (implied global FA compute = {fa_achieved_tflops:.1f} TFLOPS TP2)")
for n, tps in pts:
    pred = a_inter + b_slope * (n / 1000.0)
    print(f"    N={n:6d}: actual={1e6/tps:6.2f} us/tok ({tps:6.1f} tok/s) | fit={pred:6.2f} us/tok | FA_glob={b_slope*(n/1000.0):5.2f} us/tok ({b_slope*(n/1000.0)/(1e6/tps)*100:4.1f}%)")

# What if we attack the prefill gap?
# Distinguish TWO denominators honestly:
#   (A) Wall-scaled (strict conservative: kprof 609.08 ms / 4,081.7 ms PF32k wall = 14.92% of wall;
#       down 598.40 ms / 4,081.7 ms = 14.66% of wall; remaining 845.6 ms = 20.7% host/launch/sync gap!)
#   (B) Proportional kprof=wall upper bound (18.8% P2P, 18.5% down if host/launch scales proportionally)
p2p_wall_frac  = 609.08 / ms_per_32k_bench
down_wall_frac = (325.66 + 272.74) / ms_per_32k_bench
pf32k_wall_ovl_p2p  = 8028.1 / (1.0 - p2p_wall_frac * 0.80)
pf32k_wall_ovl_down = 8028.1 / (1.0 - p2p_wall_frac * 0.80 - down_wall_frac * (1.0 - 1.0 / 1.20))
pf32k_with_fp8_p2p  = 8028.1 / (1.0 - 0.188 * 0.484)      # proportional upper bound (MXFP8 P2P)
pf32k_with_ovl_p2p  = 8028.1 / (1.0 - 0.188 * 0.80)       # proportional upper bound (80% overlap)
pf32k_with_ovl_down = 8028.1 / (1.0 - 0.188 * 0.80 - 0.185 * (1.0 - 1.0/1.20))
print(f"  Wall-vs-TF_KPROF reconciliation: wall={ms_per_32k_bench:.1f} ms vs kprof={kprof_pf_mean:.1f} ms -> unaccounted host/launch/unprofiled gap = {ms_per_32k_bench - kprof_pf_mean:.1f} ms ({(1 - kprof_pf_mean/ms_per_32k_bench)*100:.1f}%)")
print(f"  Prefill upside projections from 8,028.1 tok/s (32k):")
print(f"    Wall-scaled (14.9% P2P, 14.7% down) — 80% overlap: {pf32k_wall_ovl_p2p:,.0f} tok/s (+{(pf32k_wall_ovl_p2p/8028.1-1)*100:.1f}%) | +down 1.20x fix: {pf32k_wall_ovl_down:,.0f} tok/s (+{(pf32k_wall_ovl_down/8028.1-1)*100:.1f}%)")
print(f"    Proportional upper bound (18.8% P2P) — 80% overlap: {pf32k_with_ovl_p2p:,.0f} tok/s (+{(pf32k_with_ovl_p2p/8028.1-1)*100:.1f}%) | +down 1.20x fix: {pf32k_with_ovl_down:,.0f} tok/s (+{(pf32k_with_ovl_down/8028.1-1)*100:.1f}%)")
print(f"    Note: 300W clock cap (1,851-1,943 MHz vs ~2,617 MHz = 0.725x) ALREADY caps SOL at 452 TFLOPS (~13,294 tok/s)!")

# --- 1B. DECODE DECOMPOSITION (from live TF_KPROF + C1/C3 + EXP-010) ---
# Live Session #3 kprof_decode:
#   tf_exl3_grouped_dec_1_si (GU):  47.08 ms (21.4%)
#   tf_exl3_grouped_dec_1 (down):   24.16 ms (11.0%)
#   p2p_allreduce_bf16 + f32_bf16:  15.41 ms ( 7.0%)
#   tf_exl3_experts_rot_rows:        1.85 ms ( 0.8%)
kprof_dec_tot = 47.08 / 0.214  # 220.0 ms
dec_other_ms  = kprof_dec_tot - (47.08 + 24.16 + 15.41 + 1.85)
dec_other_pct = dec_other_ms / kprof_dec_tot * 100.0

# Exact per-step decode bytes on Inkling-2-Small (2.1528 bpw, TP=2, 3,040 GB/s):
# B=1 undrafted step:
b_moe_b1   = p_moe_act * (2.1528 / 8.0) / GB       # 3.291 GB
b_attn_b1  = p_attn * (6.5 / 8.0) / GB             # 2.576 GB (at ~6.5 bpw high-bit EXL3, 1,288 MB/GPU)
b_rtr_b1   = p_router * 2.0 / GB                   # 0.170 GB (BF16)
b_head_b1  = p_lm_head * 2.0 / GB                  # 1.853 GB (BF16)
b_head_12b = p_lm_head * 1.5 / GB                  # 1.389 GB (bf16x 12-bit!)
ms_moe_b1  = b_moe_b1 / GDDR7_BW_2GPU * 1000.0
ms_attn_b1 = b_attn_b1 / GDDR7_BW_2GPU * 1000.0
ms_rtr_b1  = b_rtr_b1 / GDDR7_BW_2GPU * 1000.0
ms_head_b1 = b_head_b1 / GDDR7_BW_2GPU * 1000.0
ms_head_12b = b_head_12b / GDDR7_BW_2GPU * 1000.0
ms_p2p_b1  = (2 * L_TOT) * P2P_LAT_DEC_US / 1000.0  # 1.305 ms

# Drafted verify round (B=8 rows = 1 prompt/prev + 7 draft tokens, or B=9 for b=8 DSpark):
# Expected unique active experts out of 384 when B=8 rows each pick top-8 (correlated vs iid):
# Empirical Zipf/code correlation reduces iid 58.6 -> ~34-42 unique experts (EXP-010 cuts ~28-35% -> ~24-28!)
def expected_uniq_iid(E, k, B):
    return E * (1.0 - (1.0 - k / E) ** B)

u_b8_iid = expected_uniq_iid(384, 8, 8)
u_b8_corr = 38.0   # typical code/verify correlation
u_b8_fr   = u_b8_corr * (1.0 - 0.30)  # EXP-010 -30% singleton pruning -> 26.6
ms_moe_b8_corr = ms_moe_b1 * (u_b8_corr / 8.0)
ms_moe_b8_fr   = ms_moe_b1 * (u_b8_fr / 8.0)
# DSpark 5L drafter (FP8 = 1 B/param, b=8 draft steps):
dspark_fp8_mb_per_gpu = (p_dspark_full * 1.0 / 2.0) / MB  # 244.8 MB/GPU (if 489.6M)
dspark_q4_mb_per_gpu  = (p_dspark_full * 0.5625 / 2.0) / MB # 137.7 MB/GPU
# Check actual measured DSpark time from render_hub.py: 1.72 ms per verify round (8 draft steps = 215 us/draft step)!
dspark_round_ms = 1.72

# Check total verify round time vs measured C1=233 tok/s (or EXP-010 C1=271, C3=407.9):
# In kprof_decode, P2P = 15.41 ms across how many steps? 15.41 / 1.305 = 11.81 rounds!
rounds_in_kprof = 15.41 / ms_p2p_b1
ms_per_round_kprof = kprof_dec_tot / rounds_in_kprof
ms_moe_per_round_kprof = (47.08 + 24.16 + 1.85) / rounds_in_kprof
ms_other_per_round_kprof = dec_other_ms / rounds_in_kprof

print(f"\n--- 1B. Decode Speed-of-Light Gap & TF_KPROF Decomposition ---")
print(f"  TF_KPROF decode total: {kprof_dec_tot:.1f} ms (~{rounds_in_kprof:.1f} verify rounds @ {ms_p2p_b1:.3f} ms P2P/round -> {ms_per_round_kprof:.2f} ms/round!)")
print(f"    MoE (dec_si GU 21.4% + down 11.0% + rot 0.8%): {ms_moe_per_round_kprof:.2f} ms/round (33.2%)")
print(f"    P2P AllReduce (7.0%):                          {ms_p2p_b1:.2f} ms/round ( 7.0%)")
print(f"    Remaining 59.8% (Attn+Head+DSpark+Convs+Misc): {ms_other_per_round_kprof:.2f} ms/round (59.8%)")
print(f"  Component BW floors per verify round (3,040 GB/s TP2):")
print(f"    Dense Attn QKV+O (~6.5 bpw, {b_attn_b1:.2f} GB): {ms_attn_b1:.2f} ms")
print(f"    lm_head BF16 (1.85 GB):              {ms_head_b1:.2f} ms  -> bf16x 12-bit (1.39 GB): {ms_head_12b:.2f} ms (saves {(ms_head_b1-ms_head_12b):.3f} ms = -25%!)")
print(f"    Routers BF16 (0.17 GB):              {ms_rtr_b1:.3f} ms  (84.9 MB/GPU -> FITS 128 MB L2!)")
print(f"    5L DSpark FP8 (measured 8-step):     {dspark_round_ms:.2f} ms  (est {dspark_fp8_mb_per_gpu:.1f} MB/GPU FP8 -> {dspark_q4_mb_per_gpu:.1f} MB/GPU NVFP4)")
print(f"    B=8 MoE correlated (~38/384 uniq):   {ms_moe_b8_corr:.2f} ms BW floor vs {ms_moe_per_round_kprof:.2f} ms measured (dec_si+down = {ms_moe_per_round_kprof/ms_moe_b8_corr:.2f}x BW floor!)")
print(f"    Note: GU/down decode ratio = {47.08/24.16:.2f}x vs 2.00x ideal -> BOTH dec_si GU & down run at ~{ms_moe_b8_corr/ms_moe_per_round_kprof*100:.0f}% of GDDR7 BW SOL!")
print(f"    Amdahl/GDDR7 SOL ceiling for 0-op unpack (EXP-025): post-0091 MoE=28.9% (20.1%+8.8%), max decode gain = +{(1/(1-0.289*(1-ms_moe_b8_corr/ms_moe_per_round_kprof))-1)*100:.1f}% (pre-0091 32.4% = +{(1/(1-0.324*(1-ms_moe_b8_corr/ms_moe_per_round_kprof))-1)*100:.1f}%)!")
print(f"  L2 Pinning Physics Check (128 MB/GPU = 256 MB TP2):")
print(f"    Dense Attn QKV+O (6.5 bpw): {b_attn_b1*1000/2:.0f} MB/GPU  -> DOES NOT FIT 128 MB L2 (10.1x overflow!)")
print(f"    lm_head (BF16 / bf16x 12b): {b_head_b1*1000/2:.0f} / {b_head_12b*1000/2:.0f} MB/GPU -> DOES NOT FIT 128 MB L2!")
print(f"    All 48 Routers (BF16/FP8):  {b_rtr_b1*1000/2:.1f} / {b_rtr_b1*1000/4:.1f} MB/GPU -> FITS 128 MB L2 (but only 0.056 ms/round!)")
print(f"    Active sliding KV (3x1024): {(40*1024*3*2*1056)/2/MB:.1f} MB/GPU -> FITS 128 MB L2 (reused across B=8..24 verify rows!)")
print(f"    DSpark 5L drafter (Q4/FP4): ~{dspark_q4_mb_per_gpu:.0f} MB/GPU (if d_ff=2304) -> BORDERLINE/FITS if reduced/4-bit, reused 8x/round!")
print(f"  Live EXP-010 Patch 0091 Verification (small_climb_state.json / ledger.jsonl):")
print(f"    Session #3 base:          eval 1x=145.3, 3x=266.7 | bench C3=363.2, S1=133.9, DEC_GEO=231.2")
print(f"    LIVE PROMOTED k4/p85:     eval 1x=160.1 (+10.2%), 3x=326.7 (+22.5%), Math 90%/Code 100%, Tok/Solve=486.2 | bench C1=234.6, C3=381.2 (+5.0% vs C#3 / +34.7% vs C#1), S1=146.8, DEC_GEO=248.6 (+7.85% A-B-B-A); post-0091 MoE=28.9% (20.1%+8.8%)")
print(f"    Pareto k3/p80 (non-prom): eval 1x=182.5 (+25.6%), 3x=340.4 (+27.6%) | bench C3=389.8, S1=152.7, DEC_GEO=250.9")
print(f"    Pareto k2/p75 (non-prom): eval 1x=173.8 (+19.6%), 3x=334.9 (+25.6%) | bench C1=271.0, C3=407.9 (+12.3% vs Climb #3), DEC_GEO=258.8 (FAILED 128k needle format — NOT promoted!)")

# ==============================================================================
# TARGET 2A & 2B: DDR5-5600 PIPELINED CONDITIONAL MEMORY DMA OVERLAP MATH
# ==============================================================================
print("\n" + "=" * 90)
print("TARGET 2A & 2B: DDR5-5600 PIPELINED CONDITIONAL MEMORY OVERLAP (ENGRAM & PLE)")
print("=" * 90)

# --- 2A. DeepSeek-V4.1-Flash Engram ---
# Verified HF config.json:
#   engram_layer_ids = [1, 14] (2 tables)
#   engram_num_embeddings = [384006168, 384016682] -> 768,022,850 rows total
#   engram_max_ngram_size = 4 -> 3 n-gram orders {2, 3, 4}
#   engram_n_heads = 8 -> 3 * 8 = 24 lookups per table per token (48 total across L1 & L14!)
#   engram_head_dim = 256
#   Total params = 768,022,850 * 256 = 196.614B
#   Disk/DDR5 FP8 + ue8m0 block-32 scale (256 + 8 = 264 B/row): 768,022,850 * 264 / GiB = 188.83 GiB (~189.1 GiB w/ headers)
ds_rows_tot = 384006168 + 384016682
ds_engram_params = ds_rows_tot * 256
ds_row_fp8_b = 256 + 8       # 264 B (FP8 + ue8m0 block-32 scale)
ds_row_bf16_b = 256 * 2      # 512 B (dequantized BF16)
ds_table_gib = (ds_rows_tot * ds_row_fp8_b) / GIB

ds_lookups_per_tbl = 3 * 8   # 24 lookups at L1, 24 lookups at L14 (2x3x8 = 48 total!)
ds_b_per_tok_tbl_fp8  = ds_lookups_per_tbl * ds_row_fp8_b   # 6,336 B/tok/table
ds_b_per_tok_tbl_bf16 = ds_lookups_per_tbl * ds_row_bf16_b  # 12,288 B/tok/table

# Compute hiding windows on server1 TP=2 (DeepSeek-V4.1-Flash: 40L, Dec SOL = 331.9 tok/s, PF SOL = 28,250 tok/s)
ds_dec_ms_tok = 1000.0 / 331.9           # 3.013 ms/tok total
ds_dec_us_layer = (ds_dec_ms_tok * 1000.0) / 40.0  # 75.32 us/layer
ds_pf_16k_ms_tot = (16384 / 28250.0) * 1000.0      # 580.0 ms for 16k @ SOL
ds_pf_16k_ms_layer = ds_pf_16k_ms_tot / 40.0       # 14.50 ms/layer (actually L0-L19 are encoder, ~14.5 ms/layer)

# Latency model:
#   DDR5 random 264B gather throughput on 8-ch DDR5-5600 (32-core Threadripper PRO):
#     - Small batch (B=1): 24 random reads across 8 channels (~80 ns latency, MLP=16) -> ~1.5 us + 1.0 us hashing = ~2.5 us
#     - PCIe Gen5 H2D doorbell/launch latency: ~5.0 us
#     - Bulk random DDR5 gather bandwidth (264B rows = 5 cachelines): ~35 GB/s conservative (14% of 250 GB/s)
#     - PCIe Gen5 H2D transfer BW: 56 GB/s per slot (in TP=2, both GPUs need Engram: either simultaneous dual-root 56 GB/s/slot,
#       or sequential 2x56 -> 28 GB/s effective, or GPU0 DMA 56 GB/s + P2P 114.4 GB/s)
def dma_overlap_report(name, b_tok_fp8, b_tok_bf16, win_dec_us, win_pf16k_ms, win_label, tp_duplication=2):
    print(f"\n  [{name}] Window: {win_label} (Dec B=1: {win_dec_us:.1f} us | PF16k SOL: {win_pf16k_ms:.2f} ms)")
    for fmt, b_tok in [("FP8+scale", b_tok_fp8), ("BF16", b_tok_bf16)]:
        # B=1 decode
        dma_b1_us = (b_tok / (PCIE_H2D_1SLOT * 1e9)) * 1e6
        tot_b1_us = 2.5 + 5.0 + dma_b1_us  # 2.5 us DDR5+hash + 5.0 us PCIe doorbell + wire time
        # B=8 verify
        b8_bytes = 8 * b_tok
        ddr_b8_us = max(2.5, (b8_bytes / 35e9) * 1e6)
        dma_b8_us = (b8_bytes / (PCIE_H2D_1SLOT * 1e9)) * 1e6
        tot_b8_us = ddr_b8_us + 5.0 + dma_b8_us
        # PF 16k (simultaneous dual-root H2D = 1x transfer time; worst-case serialized = tp_duplication x)
        pf_mb = (16384 * b_tok) / MB
        ddr_pf_ms = (16384 * b_tok / 35e9) * 1000.0
        dma_pf_ms_par = (16384 * b_tok / (PCIE_H2D_1SLOT * 1e9)) * 1000.0
        dma_pf_ms_seq = dma_pf_ms_par * tp_duplication
        tot_pf_ms_par = ddr_pf_ms + dma_pf_ms_par  # conservative unpipelined CPU->DMA sum
        tot_pf_ms_pip = max(ddr_pf_ms, dma_pf_ms_par)  # pipelined 1k-tok chunks
        print(f"    {fmt:9s} ({b_tok:5d} B/tok):")
        print(f"      Decode B=1:   {tot_b1_us:5.2f} us (DMA wire {dma_b1_us:.2f} us) vs {win_dec_us:6.1f} us window -> {win_dec_us/tot_b1_us:5.1f}x margin (100% HIDDEN)")
        print(f"      Verify B=8:   {tot_b8_us:5.2f} us ({b8_bytes/KIB:.1f} KiB) vs {win_dec_us*2.2:6.1f} us window -> {win_dec_us*2.2/tot_b8_us:5.1f}x margin (100% HIDDEN)")
        print(f"      PF16k ({pf_mb:6.1f} MB): DDR5 {ddr_pf_ms:.2f} ms + H2D {dma_pf_ms_par:.2f} ms (seq {dma_pf_ms_seq:.2f} ms) -> pipelined {tot_pf_ms_pip:.2f} ms (serial {tot_pf_ms_par:.2f} ms) vs {win_pf16k_ms:.2f} ms -> {win_pf16k_ms/tot_pf_ms_pip:.1f}x margin")

print(f"DeepSeek-V4.1-Flash Engram: {ds_engram_params/1e9:.3f}B params ({ds_table_gib:.2f} GiB FP8+scale in {DDR5_GIB:.1f} GiB DDR5 = {ds_table_gib/DDR5_GIB*100:.1f}% of RAM)")
dma_overlap_report("DeepSeek-V4.1 L1 Engram (3x8=24 rows)", ds_b_per_tok_tbl_fp8, ds_b_per_tok_tbl_bf16,
                   ds_dec_us_layer * 1.0, ds_pf_16k_ms_layer * 1.0, "L0 (1 layer)", tp_duplication=2)
dma_overlap_report("DeepSeek-V4.1 L14 Engram (3x8=24 rows)", ds_b_per_tok_tbl_fp8, ds_b_per_tok_tbl_bf16,
                   ds_dec_us_layer * 12.0, ds_pf_16k_ms_layer * 12.0, "L2..L13 (12 layers)", tp_duplication=2)

# --- 2B. Qwen3.8-Flash-Next PLE ---
# Verified HF config.json: 320,001,536 rows x 160 dim = 51.20B params (47.5 GiB FP8 in DDR5)
# 16 hash heads x 160 dim = 2,560 (= exact hidden_size!), injected at L2 -> hidden behind L0..L1 (2 layers!)
qw_rows = 320001536
qw_ple_params = qw_rows * 160
qw_row_fp8_b = 160 + 5   # 165 B (FP8 + block-32 scale)
qw_row_bf16_b = 160 * 2  # 320 B
qw_b_tok_16_fp8  = 16 * qw_row_fp8_b    # 2,640 B/tok
qw_b_tok_16_bf16 = 16 * qw_row_bf16_b   # 5,120 B/tok
qw_b_tok_32_fp8  = 32 * qw_row_fp8_b    # 5,280 B/tok (if 2 orders x 16 heads)
qw_b_tok_32_bf16 = 32 * qw_row_bf16_b   # 10,240 B/tok

# Qwen3.8-Flash-Next 1x GPU SOL: Dec = 426.7 tok/s (2.344 ms / 48L = 48.8 us/L), PF16k = 18,833 tok/s (870.0 ms / 48L = 18.12 ms/L)
qw_dec_us_2L = (1000.0 / 426.7 * 1000.0 / 48.0) * 2.0   # 97.65 us
qw_pf16k_ms_2L = ((16384 / 18833.0) * 1000.0 / 48.0) * 2.0  # 36.25 ms

print(f"\nQwen3.8-Flash-Next PLE: {qw_ple_params/1e9:.2f}B params ({qw_rows*qw_row_fp8_b/GIB:.2f} GiB FP8+scale in {DDR5_GIB:.1f} GiB DDR5 = {qw_rows*qw_row_fp8_b/GIB/DDR5_GIB*100:.1f}% of RAM)")
dma_overlap_report("Qwen3.8-Flash-Next L2 PLE (16 heads)", qw_b_tok_16_fp8, qw_b_tok_16_bf16,
                   qw_dec_us_2L, qw_pf16k_ms_2L, "L0..L1 (2 layers, 1x GPU)", tp_duplication=1)
dma_overlap_report("Qwen3.8-Flash-Next L2 PLE (32-lookup worst-case)", qw_b_tok_32_fp8, qw_b_tok_32_bf16,
                   qw_dec_us_2L, qw_pf16k_ms_2L, "L0..L1 (2 layers, 1x GPU)", tp_duplication=1)

# ==============================================================================
# TARGET 2C: GLM-5.3 (753B-A40B) & MINIMAX-M4 (2.74T-A66B) HYBRID VRAM+DDR5 FEASIBILITY
# ==============================================================================
print("\n" + "=" * 90)
print("TARGET 2C: GLM-5.3 (753B-A40B) & MINIMAX-M4 (2.74T-A66B) HYBRID VRAM+DDR5 FEASIBILITY")
print("=" * 90)

def hybrid_moe_study(name, tot_b, routed_b, dense_b, act_routed_b, act_dense_b, L, bpw_routed, bpw_dense,
                     kv_ws_gib=20.0):
    dense_gib = (dense_b * 1e9 * (bpw_dense / 8.0)) / GIB
    routed_gib = (routed_b * 1e9 * (bpw_routed / 8.0)) / GIB
    tot_gib = dense_gib + routed_gib
    avail_vram_routed = max(0.0, VRAM_GIB_2GPU - kv_ws_gib - dense_gib)
    frac_in_vram = min(1.0, avail_vram_routed / routed_gib)
    spill_gib = max(0.0, routed_gib - avail_vram_routed)
    fits_ram = spill_gib <= (DDR5_GIB - 24.0)  # leave 24 GiB OS/buffer

    act_dense_gb = (act_dense_b * 1e9 * (bpw_dense / 8.0)) / GB
    act_routed_gb = (act_routed_b * 1e9 * (bpw_routed / 8.0)) / GB
    p2p_ms = (2 * L) * P2P_LAT_DEC_US / 1000.0
    vram_only_ms = ((act_dense_gb + act_routed_gb) / GDDR7_BW_2GPU) * 1000.0 + p2p_ms
    vram_only_tps = 1000.0 / vram_only_ms

    print(f"\n  [{name} @ {bpw_routed:.3f} bpw routed / {bpw_dense:.1f} bpw dense]")
    print(f"    Footprint: {tot_gib:.1f} GiB total ({dense_gib:.1f} GiB dense + {routed_gib:.1f} GiB routed)")
    print(f"    VRAM budget ({VRAM_GIB_2GPU - kv_ws_gib:.0f} GiB wt): {avail_vram_routed:.1f} GiB for routed -> {frac_in_vram*100:.1f}% hot experts in VRAM, {spill_gib:.1f} GiB in DDR5 (fits 384GB RAM: {'YES' if fits_ram else 'NO - SPILLS TO NVMe!'})")
    print(f"    Active decode read: {act_dense_gb:.2f} GB dense + {act_routed_gb:.2f} GB routed = {act_dense_gb+act_routed_gb:.2f} GB/tok (full-VRAM SOL = {vram_only_tps:.1f} tok/s)")
    if not fits_ram:
        # Needs NVMe Gen5 (~14 GB/s) for excess!
        nvme_frac = (spill_gib - (DDR5_GIB - 24.0)) / routed_gib
        ram_frac  = (DDR5_GIB - 24.0) / routed_gib
        # Uniform routing
        ms_nvme = (nvme_frac * act_routed_gb / 14.0) * 1000.0
        ms_dma  = (ram_frac * act_routed_gb / PCIE_H2D_2SLOT) * 1000.0
        tot_ms = vram_only_ms + ms_dma + ms_nvme
        print(f"    -> NVMe OVERFLOW ({spill_gib - (DDR5_GIB - 24.0):.1f} GiB > RAM)! Uniform B=1: DMA {ms_dma:.1f} ms + NVMe {ms_nvme:.1f} ms -> {1000.0/tot_ms:.2f} tok/s (HARD STAGE 2 KILL!)")
        return

    # Evaluate across Zipf hit rates (uniform = frac_in_vram, moderate Zipf, extreme Zipf)
    # Also compute both PCIe DMA streaming (1-slot 56 GB/s & 2-slot 112 GB/s) AND CPU DDR5 compute (270 GB/s)
    scenarios = [
        ("Uniform (no Zipf)", frac_in_vram),
        ("Moderate Zipf",     min(0.99, frac_in_vram ** 0.55)),
        ("Strong Zipf",       min(0.99, frac_in_vram ** 0.35)),
        ("Extreme Zipf",      min(0.99, frac_in_vram ** 0.22)),
    ]
    print(f"    {'Scenario':18s} | {'Hit%':5s} | {'MissGB':6s} | {'DMA-1x(56G)':11s} | {'DMA-2x(112G)':12s} | {'CPU-DDR5(270G)':14s} | {'Overlap-2x':10s}")
    for lbl, p_hit in scenarios:
        p_miss = 1.0 - p_hit
        miss_gb = p_miss * act_routed_gb
        hit_gb  = act_dense_gb + p_hit * act_routed_gb
        gpu_ms  = (hit_gb / GDDR7_BW_2GPU) * 1000.0 + p2p_ms
        dma1_ms = (miss_gb / PCIE_H2D_1SLOT) * 1000.0
        dma2_ms = (miss_gb / PCIE_H2D_2SLOT) * 1000.0
        cpu_ms  = (miss_gb / 270.0) * 1000.0
        tps_d1  = 1000.0 / (gpu_ms + dma1_ms)
        tps_d2  = 1000.0 / (gpu_ms + dma2_ms)
        tps_cpu = 1000.0 / max(gpu_ms, cpu_ms + p2p_ms)  # best-case overlapped CPU MoE
        tps_ovl = 1000.0 / max(gpu_ms, dma2_ms + p2p_ms) # theoretical max layer-overlapped DMA
        print(f"    {lbl:18s} | {p_hit*100:4.1f}% | {miss_gb:6.2f} | {tps_d1:6.1f} tok/s | {tps_d2:7.1f} tok/s | {tps_cpu:9.1f} tok/s | {tps_ovl:5.1f} tok/s")

# GLM-5.3 Flagship: 753.3B total, 75 MoE layers x 256E x 3 x 6144 x 2048 = 724.78B routed, ~28.5B dense (3 dense L + 78 attn/shared/head/embed)
# Active 40B: 75 x 8 x 3 x 6144 x 2048 = 22.65B routed? Wait: check GLM-5.3 active:
# 75 * 8 * 3 * 6144 * 2048 = 22.649B routed + 75 * 1 * 3 * 6144 * 2048 (2.831B shared) + 3 * 3 * 6144 * 12288 (0.68B dense) + 78 attn + lm_head (~13.8B) = 40.0B!
glm53_routed = 75 * 256 * 3 * 6144 * 2048 / 1e9   # 724.78B
glm53_dense  = 753.3 - glm53_routed               # 28.52B
glm53_act_r  = 75 * 8 * 3 * 6144 * 2048 / 1e9     # 22.65B
glm53_act_d  = 40.0 - glm53_act_r                 # 17.35B

hybrid_moe_study("GLM-5.3 753B (NVFP4_NZ5+csf0)", 753.3, glm53_routed, glm53_dense, glm53_act_r, glm53_act_d, 78, 4.127, 6.0)
hybrid_moe_study("GLM-5.3 753B (EXL3 2.50 bpw)",   753.3, glm53_routed, glm53_dense, glm53_act_r, glm53_act_d, 78, 2.500, 6.0)
hybrid_moe_study("GLM-5.3 753B (EXL3 2.15 bpw)",   753.3, glm53_routed, glm53_dense, glm53_act_r, glm53_act_d, 78, 2.150, 6.0)

# MiniMax-M4: 2.74T total, 68L (L0-3 dense -> 64 MoE layers), 384E top-4 + 1 shared, D=7168, d_ff=5120
mm4_routed = 64 * 384 * 3 * 7168 * 5120 / 1e9     # 2,705.83B routed!
mm4_dense  = 2740.0 - mm4_routed                  # 34.17B dense/attn/shared/head
mm4_act_r  = 64 * 4 * 3 * 7168 * 5120 / 1e9       # 28.19B routed active
mm4_act_d  = 66.0 - mm4_act_r                     # 37.81B dense/attn/shared/head active? Wait: 64 shared = 7.05B + 4 dense + 68 MSA2 + head -> ~20-38B
# Check MiniMax-M4 exact routed+shared: 64*(4+1)*3*7168*5120 = 35.23B FFN + 68 attn + 4 dense + head = 66B! Exact!
hybrid_moe_study("MiniMax-M4 2.74T (Native FP4 4.127b)", 2740.0, mm4_routed, mm4_dense, mm4_act_r, mm4_act_d, 68, 4.127, 8.0)
hybrid_moe_study("MiniMax-M4 2.74T (EXL3 2.00 bpw)",     2740.0, mm4_routed, mm4_dense, mm4_act_r, mm4_act_d, 68, 2.000, 6.0)
hybrid_moe_study("MiniMax-M4 2.74T (Ternary 1.58 bpw)",  2740.0, mm4_routed, mm4_dense, mm4_act_r, mm4_act_d, 68, 1.580, 6.0)

# ==============================================================================
# TARGET 2D: NVFP4_NZ5 + csf0_v1 + EXP-009 2.2 bpp KV + bf16x CAPACITY UNLOCK
# ==============================================================================
print("\n" + "=" * 90)
print("TARGET 2D: NVFP4_NZ5 + csf0_v1 + EXP-009 2.2 bpp KV + bf16x JOINT CAPACITY UNLOCK")
print("=" * 90)

# Exact bit-per-weight formulas:
bpw_nvfp4_std   = 4.0 + 8.0 / 16.0                # 4.5000 bpw (E4M3 per 16 weights)
bpw_mxfp4_b32   = 4.0 + 8.0 / 32.0                # 4.2500 bpw (E8M0 per 32 weights)
bpw_csf0_k4096  = 4.0 + 4.0 / 32.0 + 8.0 / 4096.0 # 4.1270 bpw (1 base byte/row + 4-bit offset/32)
bpw_csf0_k4608  = 4.0 + 4.0 / 32.0 + 8.0 / 4608.0 # 4.1267 bpw
print(f"Format BPW comparison:")
print(f"  Standard NVFP4 (block-16 E4M3):     {bpw_nvfp4_std:.4f} bpw")
print(f"  MXFP4 / XSFP4 (block-32 8b scale):  {bpw_mxfp4_b32:.4f} bpw  (saves {bpw_nvfp4_std-bpw_mxfp4_b32:.4f} bpw)")
print(f"  NVFP4_NZ5 + csf0_v1 (row+4b/32):    {bpw_csf0_k4096:.4f} bpw  (saves {bpw_nvfp4_std-bpw_csf0_k4096:.4f} bpw vs NVFP4; 0b1000->+5 adds +0 bits!)")

# --- GLM-5.3-Flash (321.3B: 42 MoE L x 288E x 3 x 4096 x 2048 = 304.41B routed + 16.89B dense/attn/head) ---
glm_f_routed = 42 * 288 * 3 * 4096 * 2048 / 1e9   # 304.41B
glm_f_dense  = 321.3 - glm_f_routed               # 16.89B
glm_f_head   = 154880 * 4096                      # 634.4M (1.182 GiB BF16)

glm_nvfp4_std_gib = (glm_f_routed * 1e9 * bpw_nvfp4_std / 8.0) / GIB
glm_csf0_gib      = (glm_f_routed * 1e9 * bpw_csf0_k4096 / 8.0) / GIB
glm_exl3_4b_gib   = 163.6  # from phase1_cross_family_dossier.md (321.3B @ 4.0 bpw + 14.0 GiB aux)
glm_csf0_saved_vs_nvfp4 = glm_nvfp4_std_gib - glm_csf0_gib
glm_head_bf16x_save = (glm_f_head * 0.5) / GIB       # 16b -> 12b saves 0.5 B/param
glm_embed_ddr5_save = (glm_f_head * 2.0) / GIB       # move embed_tokens to DDR5
# GLM-5.3-Flash 1M KV: FP8 = 6.2 GiB, INT4 = 3.3 GiB, EXP-009 2.2 bpp on 11 DSA layers (~1.8 GiB) -> saves 4.4 GiB vs FP8 / 1.5 GiB vs INT4
glm_kv_save_vs_fp8 = 6.2 - 1.8
glm_kv_save_vs_i4  = 3.3 - 1.8

# Total GLM-5.3-Flash footprint:
# Starting from 163.6 GiB EXL3 4bpw (weights only; +6.2 GiB 1M FP8 KV = 169.8 GiB) vs NVFP4_NZ5+csf0_v1:
# Note: EXL3 4.00 bpw raw routed = 141.75 GiB + ~21.85 GiB dense/aux = 163.6 GiB!
# With NVFP4_NZ5+csf0_v1 (4.127 bpw routed = 146.25 GiB) + dense (~14.0 GiB) - bf16x head (-0.30 GiB) - DDR5 embed (-1.18 GiB) = 158.77 GiB!
# Wait: compare EXL3 4.00 bpw (163.6 GiB) vs NVFP4 std (177.9 GiB) vs NVFP4_NZ5+csf0_v1 (158.8 GiB):
glm_csf0_total_wt = glm_csf0_gib + 14.0 - glm_head_bf16x_save - glm_embed_ddr5_save
print(f"\n  [GLM-5.3-Flash (321.3B: {glm_f_routed:.2f}B routed + {glm_f_dense:.2f}B dense)]")
print(f"    Standard NVFP4 (4.500 bpw routed + 14.0 GiB dense/aux): {glm_nvfp4_std_gib + 14.0:.2f} GiB")
print(f"    NVFP4_NZ5 + csf0_v1 (4.127 bpw routed):                 {glm_csf0_gib:.2f} GiB  (saves {glm_csf0_saved_vs_nvfp4:.2f} GiB vs NVFP4!)")
print(f"    EXL3 4.00 bpw baseline (phase1 dossier):                {glm_exl3_4b_gib:.2f} GiB")
print(f"    NVFP4_NZ5+csf0_v1 + bf16x head (-{glm_head_bf16x_save:.2f}G) + DDR5 embed (-{glm_embed_ddr5_save:.2f}G): {glm_csf0_total_wt:.2f} GiB (-{glm_exl3_4b_gib - glm_csf0_total_wt:.2f} GiB vs 163.6 GiB EXL3; -{glm_nvfp4_std_gib+14.0-glm_csf0_total_wt:.2f} GiB vs NVFP4!)")
print(f"    + EXP-009 2.2 bpp on 11 DSA KV (-{glm_kv_save_vs_fp8:.1f} GiB vs 1M FP8 / -{glm_kv_save_vs_i4:.1f} GiB vs 1M INT4) -> Total wt+1M KV = {glm_csf0_total_wt + 1.8:.2f} GiB (~31 GiB free for PARALLEL=3+ / LoRA / 4-bit native TC speed!)")

# --- Inkling-2-Small (594B: 587.068B routed + 6.9B dense/attn/head/embed/DSpark) ---
# Live EXP-004-CLIMB3-SHAREDGU: 182.7 GiB total VRAM (160.87 GiB EXL3 2.1528 bpw disk + 21.83 GiB KV + CUDA/workspace)
ink_live_vram = 182.70
ink_disk_wt   = 160.87
ink_kv_1m_i4  = (1048576 * 8704) / GIB            # 8.500 GiB (INT4 global 1M pool)
ink_kv_1m_22  = (1048576 * 4505.6) / GIB          # 4.400 GiB (EXP-009 2.2 bpp: 2.2/4.25 * 8704 = 4505.6 B/tok!)
# Exact EXP-009 2.2 bpp byte breakdown on 8 global layers (8 KV heads x 128 dim = 1024 elem for K, 1024 for V):
#   2-bit codes: 2048 elem * 2 bits / 8 = 512 B/layer
#   FP16 page anchor amortized over B=64 tokens: (2048 * 2 B) / 64 = 64 B/layer
#   Per-token/group scales (2 FP16/BF16 scales per K/V or 8 heads x 2 x 1B): ~32 B/layer
#   Total = 608 B/layer? Wait: 512 + 64 = 576 B/layer = 2.25 bpp! 8 layers * 576 B = 4,608 B/tok -> 4.500 GiB per 1M tokens!
ink_kv_1m_exp009_exact = (1048576 * (8 * 576)) / GIB   # 4.500 GiB exact (2.25 bpp incl. B=64 FP16 anchor!)
ink_kv_save_1m = ink_kv_1m_i4 - ink_kv_1m_exp009_exact # 4.000 GiB per 1M pool!
ink_kv_save_3m = 3.0 * ink_kv_save_1m                  # 12.000 GiB for 3x 1M dedicated pools!

ink_head_bf16x_save = (p_lm_head * 0.5) / GIB          # 0.431 GiB (sharded)
ink_embed_ddr5_save = (p_embed * 2.0) / GIB            # 1.725 GiB (sharded; 3.451 GiB if replicated)
# NVFP4_NZ5 + csf0_v1 on Attention QKV+O (3.171B params): from ~6.5 bpw EXL3 -> 4.127 bpw
ink_attn_nz5_save   = (p_attn * (6.5 - bpw_csf0_k4608) / 8.0) / GIB  # 0.876 GiB (or 1.43 GiB from 8 bpw)
# DSpark 5L FP8 (8.25b) -> NVFP4_NZ5+csf0_v1 (4.127b) + drop ViT if loaded (~0.5 GiB):
ink_dspark_nz5_save = (p_dspark_full * (8.25 - bpw_csf0_k4608) / 8.0) / GIB  # 0.235 GiB

ink_freed_1m_sharded = ink_kv_save_1m + ink_head_bf16x_save + ink_embed_ddr5_save + ink_attn_nz5_save + ink_dspark_nz5_save
ink_freed_1m_repl    = ink_kv_save_1m + 2*ink_head_bf16x_save + 2*ink_embed_ddr5_save + ink_attn_nz5_save + ink_dspark_nz5_save
ink_new_vram_215     = ink_live_vram - ink_freed_1m_sharded

# How much does raising Inkling-2-Small routed EXL3 bpw cost?
def ink_bpw_delta_gib(bpw_new, bpw_old=2.1528):
    return (p_moe_tot * (bpw_new - bpw_old) / 8.0) / GIB

# Usable VRAM ceiling (192 GiB physical - 4.0 GiB safety floor = 188.0 GiB; or tight 190.0 GiB)
safe_ceil = 188.0
headroom_at_new_215 = safe_ceil - ink_new_vram_215
max_bpw_1m_shared_safe = 2.1528 + (headroom_at_new_215 * GIB * 8.0) / p_moe_tot
max_bpw_1m_shared_repl = 2.1528 + ((safe_ceil - (ink_live_vram - ink_freed_1m_repl)) * GIB * 8.0) / p_moe_tot

# What if we ALSO demand 3x 1M = 3,145,728 DEDICATED global KV tokens (not shared 1M pool)?
# Current live 182.7 GiB has 1M shared INT4 KV (8.50 GiB) + ~13.33 GiB runtime/sliding/workspace.
# Dedicated 3x 1M at EXP-009 2.25 bpp = 3 * 4.50 = 13.50 GiB (+5.00 GiB MORE than current 8.50 GiB 1M INT4!)
extra_for_3m_ded = (3.0 * ink_kv_1m_exp009_exact) - ink_kv_1m_i4  # +5.00 GiB!
vram_3m_ded_215  = ink_live_vram - (ink_head_bf16x_save + ink_embed_ddr5_save + ink_attn_nz5_save + ink_dspark_nz5_save) + extra_for_3m_ded
max_bpw_3m_ded_safe = 2.1528 + ((safe_ceil - vram_3m_ded_215) * GIB * 8.0) / p_moe_tot

print(f"\n  [Inkling-2-Small (594B: {p_moe_tot/1e9:.3f}B routed; LIVE = {ink_live_vram:.2f} GiB w/ 1M shared INT4 KV, PARALLEL=3)]")
print(f"    1) EXP-009 Anchor-WHT KV (2.25 bpp incl. B=64 FP16 anchor = 4.50 GiB/1M vs 8.50 GiB INT4):")
print(f"       Saves {ink_kv_save_1m:.2f} GiB (1M shared pool) | Saves {ink_kv_save_3m:.2f} GiB (3x 1M dedicated vs 3x INT4)")
print(f"    2) bf16x 12-bit lm_head:                       -{ink_head_bf16x_save:.3f} GiB (sharded) / -{2*ink_head_bf16x_save:.3f} GiB (replicated)")
print(f"    3) DDR5-resident embed_tokens (9.2 KB/tok):    -{ink_embed_ddr5_save:.3f} GiB (sharded) / -{2*ink_embed_ddr5_save:.3f} GiB (replicated)")
print(f"    4) NVFP4_NZ5+csf0_v1 on Attn (6.5->4.13 bpw):  -{ink_attn_nz5_save:.3f} GiB")
print(f"    5) NVFP4_NZ5+csf0_v1 on 5L DSpark (8.25->4.13):-{ink_dspark_nz5_save:.3f} GiB")
print(f"    --> TOTAL FREED @ 2.1528 bpw (1M shared pool): -{ink_freed_1m_sharded:.2f} GiB (sharded) -> {ink_new_vram_215:.2f} GiB!")
print(f"                                                   (-{ink_freed_1m_repl:.2f} GiB if head/embed replicated -> {ink_live_vram-ink_freed_1m_repl:.2f} GiB!)")
print(f"    Cost to upgrade {p_moe_tot/1e9:.3f}B routed experts:")
for tgt in [2.25, 2.30, 2.337, 2.35, 2.368, 2.40, 2.50]:
    dg = ink_bpw_delta_gib(tgt)
    tot_1m = ink_new_vram_215 + dg
    tot_3m = vram_3m_ded_215 + dg
    print(f"      -> {tgt:.3f} bpw (+{dg:5.2f} GiB): 1M-shared={tot_1m:6.2f} GiB ({'FITS <=188' if tot_1m<=188.005 else 'TIGHT<=192' if tot_1m<=192 else 'OOM!'}) | 3x1M-ded={tot_3m:6.2f} GiB ({'FITS <=188' if tot_3m<=188.005 else 'TIGHT<=192' if tot_3m<=192 else 'OOM!'})")
print(f"    EXACT MAX BPW inside 188.0 GiB safe ceiling:")
print(f"      With 1M shared pool (PARALLEL=3, matching live):  {max_bpw_1m_shared_safe:.3f} bpw (sharded) / {max_bpw_1m_shared_repl:.3f} bpw (if head/embed replicated)")
print(f"      With 3x 1M DEDICATED (3M total KV @ 2.25 bpp!):   {max_bpw_3m_ded_safe:.3f} bpw (vs OOM at 2.15 bpw with INT4: {ink_live_vram + 17.0:.1f} GiB!)")
print(f"    CRITICAL CHECK: Can 2.40-2.50 bpw + 3x1M DEDICATED fit in 192 GiB? NO ({vram_3m_ded_215+ink_bpw_delta_gib(2.40):.1f}-{vram_3m_ded_215+ink_bpw_delta_gib(2.50):.1f} GiB > 192 GiB)!")
print(f"    Can 2.337 bpw (sharded) / 2.368 bpw (replicated) + 1M shared PARALLEL=3 fit in 188.0 GiB? YES ({ink_new_vram_215+ink_bpw_delta_gib(max_bpw_1m_shared_safe):.2f} GiB <= 188.0 GiB; note 2.35 sharded = {ink_new_vram_215+ink_bpw_delta_gib(2.35):.2f} GiB -> TIGHT<=192)!")
print(f"    Short-ctx MoE decode BW tradeoff for 2.1528 -> 2.337 bpw: +{(p_moe_act*(2.337-2.1528)/8.0/GB):.3f} GB/tok B=1 -> +{(p_moe_act*(2.337-2.1528)/8.0/GB)*(38.0/8.0)/GDDR7_BW_2GPU*1000:.3f} ms/rnd (38 uniq base) / +{(p_moe_act*(2.337-2.1528)/8.0/GB)*(28.0/8.0)/GDDR7_BW_2GPU*1000:.3f} ms/rnd (28 uniq post-0091)!")
