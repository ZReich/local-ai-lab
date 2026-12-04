#!/usr/bin/env python3
"""
Wave-5 Unified Deterministic Dual-Hardware Physics & Capacity Model
===================================================================
Self-contained (stdlib + numpy) roofline, bandwidth, cache, and capacity model
covering BOTH lab hardware targets:
  1. 2x RTX PRO 6000 Blackwell Max-Q 300 W (sm_120)
  2. 2x DGX Spark GB10 (sm_121)

Every sm_120 silicon number is anchored directly to empirical lab microbench logs:
  - GDDR7 cold-L2 pure read:         1,481.1 GB/s/GPU (97.4% of 1,520 GB/s spec; 3,040 GB/s TP=2)
  - EXL3 / FITQ 3.0 bpw M=1..16:     1,033 - 1,281 GB/s SIMT; 992 - 1,036 GB/s FP8 TC
  - PCIe Gen5 P2P (TF_P2P=1):        114.4 GB/s bidir (57.2 GB/s/dir peak; 97.2 GB/s @ 9.44 MB),
                                     decode AllReduce latency 13.59 us/call
  - PCIe Gen5 H2D (1-GPU, 103.8 MB): 56.09 GB/s
  - Host DDR5 random gather (16T):   43.51 GB/s (32T degrades to 17.32 GB/s; pipelined Gather+H2D = 38.34 GB/s)
  - 300 W Max-Q telemetry:           21.3-21.9 W idle/P2P @ 2,306 MHz; 302.5-306.0 W FP8 GEMM (throttles to 2,182 MHz)

Verified Models:
  - Inkling-2-Small (594B): 48 distinct physical layers, H=4608, 48Q/8KV (d=128), 384E top-8 (F=2304),
                            40 SWA (W=1024) + 8 Global (L5,11,17,23,29,35,41,47), native NVFP4 L0-39 + MXFP8 L40-47,
                            1M INT4 KV = 9.00 GiB/slot.
  - Inkling-2-Mini (26.4B): 24 physical layers, L6-17 looped x3 (48 logical visits), 128E top-8 (H=2304, F=1152).
  - Qwen4-35B-A3B (56.823B total / 35.038B backbone / 3.323B compute-active + 20.48B PLE):
                            30 GDN + 10 QSA (16Q:2KV, d=256, 4-tok FP8 indexer 320 B/tok, budget 2048),
                            256E top-8 (F=512), 4 HC streams.

Evaluates: EXP-043, EXP-044, EXP-045, EXP-046, EXP-047, EXP-048, EXP-050, EXP-053, EXP-054.
Deterministic (seed=42). Exits 0 only if all physical invariants pass.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np

RNG = np.random.default_rng(42)

KIB = 1024.0
MIB = 1024.0 ** 2
GIB = 1024.0 ** 3
MB = 1e6
GB = 1e9


# ==============================================================================
# 0. EMPIRICAL HARDWARE & ARCHITECTURE CONSTANTS
# ==============================================================================
@dataclass(frozen=True)
class HW:
    name: str
    short: str
    bw_1gpu_gbs: float
    bw_tp2_gbs: float
    gddr_cold_1gpu_gbs: float
    bw_eff_moe: float
    bw_eff_dense: float
    l2_mb_per_gpu: float
    vram_total_gib: float
    vram_usable_gib: float
    p2p_bidir_gbs: float
    p2p_uni_gbs: float
    comm_lat_us: float
    pcie_h2d_1gpu_gbs: float
    ddr5_gather_16t_gbs: float
    ddr5_pipe_gbs: float
    tdp_w: float
    idle_p2p_w: float
    tflops_tp2: float
    launch_us_per_layer: float


PRO6000_TP2 = HW(
    name="2x RTX PRO 6000 Blackwell Max-Q 300W (sm_120)",
    short="PRO6000-TP2",
    bw_1gpu_gbs=1520.0,
    bw_tp2_gbs=3040.0,
    gddr_cold_1gpu_gbs=1481.1,   # Empirical Bench 2
    bw_eff_moe=0.83,
    bw_eff_dense=0.85,
    l2_mb_per_gpu=128.0,
    vram_total_gib=192.0,
    vram_usable_gib=188.0,
    p2p_bidir_gbs=114.4,         # Empirical TF_P2P=1
    p2p_uni_gbs=57.2,
    comm_lat_us=13.59,           # Empirical Session #3
    pcie_h2d_1gpu_gbs=56.09,     # Empirical Bench 3 (EXP-027)
    ddr5_gather_16t_gbs=43.51,   # Empirical Bench 3 (EXP-027)
    ddr5_pipe_gbs=38.34,         # Empirical Bench 3 (EXP-027)
    tdp_w=300.0,
    idle_p2p_w=21.6,             # Empirical Bench 1 mean(21.9, 21.3)
    tflops_tp2=452.0,
    launch_us_per_layer=12.0,
)

SPARK_TP2 = HW(
    name="2x DGX Spark GB10 (sm_121)",
    short="Spark-TP2",
    bw_1gpu_gbs=232.0,
    bw_tp2_gbs=464.0,
    gddr_cold_1gpu_gbs=232.0,
    bw_eff_moe=0.83,
    bw_eff_dense=0.85,
    l2_mb_per_gpu=24.0,
    vram_total_gib=256.0,
    vram_usable_gib=220.0,
    p2p_bidir_gbs=44.0,          # 200G RoCE bidir sustained
    p2p_uni_gbs=22.0,
    comm_lat_us=18.0,
    pcie_h2d_1gpu_gbs=0.0,       # Unified LPDDR5X (no discrete PCIe offload)
    ddr5_gather_16t_gbs=0.0,
    ddr5_pipe_gbs=0.0,
    tdp_w=170.0,                 # GB10 package envelope
    idle_p2p_w=25.0,
    tflops_tp2=82.4,
    launch_us_per_layer=28.0,
)


def zipf_probs(n: int, s: float = 0.85) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=np.float64)
    w = ranks ** (-s)
    return w / w.sum()


def analytical_zipf_unique(E: int, k: int, B: int, s: float = 0.85) -> float:
    """
    Exact expected unique experts touched across B independent top-k draws from Zipf(s).
    Using marginal inclusion probability p_inc(i) calibrated so sum_i p_inc(i) = k.
    """
    p = zipf_probs(E, s)
    # Approximate top-k without-replacement marginal inclusion probabilities via Plackett-Luce /
    # iterative proportional scaling so p_inc in [0, 1] and sum(p_inc) == k.
    lo, hi = 1.0, float(k) * 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        inc = 1.0 - np.exp(-mid * p)
        if inc.sum() < k:
            lo = mid
        else:
            hi = mid
    p_inc = 1.0 - np.exp(-0.5 * (lo + hi) * p)
    return float(np.sum(1.0 - (1.0 - p_inc) ** B))


def mc_zipf_unique(E: int, k: int, B: int, s: float = 0.85, trials: int = 2000, corr: float = 0.0) -> float:
    """
    Seeded Monte Carlo unique experts over B tokens (top-k without replacement).
    corr in [0, 1) optionally blends a shared sequence topic boost (realistic contiguous tokens).
    """
    base_p = zipf_probs(E, s)
    uniq_counts = np.empty(trials, dtype=np.float64)
    for t in range(trials):
        if corr > 0.0:
            # Random sequence-level topic permutation boosting ~24 topic experts
            topic_idx = RNG.choice(E, size=24, replace=False, p=base_p)
            p_seq = (1.0 - corr) * base_p
            p_seq[topic_idx] += corr / 24.0
            p_seq /= p_seq.sum()
        else:
            p_seq = base_p
        # Fast Gumbel-top-k without replacement for B rows simultaneously
        u = RNG.uniform(1e-12, 1.0, size=(B, E))
        keys = np.log(p_seq)[None, :] - np.log(-np.log(u))
        topk = np.argpartition(keys, -k, axis=1)[:, -k:]
        uniq_counts[t] = np.unique(topk).size
    return float(uniq_counts.mean())


def banner(title: str) -> None:
    print("\n" + "=" * 96)
    print(title)
    print("=" * 96)


# ==============================================================================
# ARCHITECTURE VERIFICATION
# ==============================================================================
def verify_architectures() -> dict[str, dict[str, float]]:
    banner("WAVE-5 UNIFIED DUAL-HARDWARE PHYSICS & CAPACITY MODEL (SEED=42)")
    print("\n[0. VERIFIED SILICON ANCHORS & MODEL ARCHITECTURES]")
    print(f"  sm_120 (PRO6000 TP=2): BW={PRO6000_TP2.bw_tp2_gbs:.0f} GB/s (cold read={PRO6000_TP2.gddr_cold_1gpu_gbs:.1f}/GPU), "
          f"L2={PRO6000_TP2.l2_mb_per_gpu:.0f} MB/GPU, Usable={PRO6000_TP2.vram_usable_gib:.0f} GiB")
    print(f"                         P2P={PRO6000_TP2.p2p_bidir_gbs:.1f} GB/s bidir ({PRO6000_TP2.comm_lat_us:.2f} us), "
          f"H2D={PRO6000_TP2.pcie_h2d_1gpu_gbs:.2f} GB/s, DDR5-16T={PRO6000_TP2.ddr5_gather_16t_gbs:.2f} GB/s "
          f"(piped={PRO6000_TP2.ddr5_pipe_gbs:.2f} GB/s)")
    print(f"  sm_121 (2x Spark TP2): BW={SPARK_TP2.bw_tp2_gbs:.0f} GB/s ({SPARK_TP2.bw_1gpu_gbs:.0f}/node), "
          f"L2={SPARK_TP2.l2_mb_per_gpu:.0f} MB/node, Usable={SPARK_TP2.vram_usable_gib:.0f} GiB, "
          f"RoCE={SPARK_TP2.p2p_uni_gbs:.1f} GB/s uni ({SPARK_TP2.comm_lat_us:.1f} us)")

    # --- Inkling-2-Small (594B) ---
    ink_s_L = 48
    ink_s_H, ink_s_F = 4608, 2304
    ink_s_E, ink_s_k = 384, 8
    ink_s_params_per_E = 3 * ink_s_H * ink_s_F  # 31,850,496
    ink_s_moe_total_B = (ink_s_L * ink_s_E * ink_s_params_per_E) / 1e9  # 587.068B
    ink_s_moe_act_B = (ink_s_L * ink_s_k * ink_s_params_per_E) / 1e9    # 12.231B
    ink_s_mb_per_E_gpu_215 = (ink_s_params_per_E / 2.0) * (2.15 / 8.0) / MB
    ink_s_mb_per_E_gpu_255 = (ink_s_params_per_E / 2.0) * (2.55 / 8.0) / MB
    # 1M (2^20) INT4 KV (4.5 bpe = INT4 + per-64 FP16 scale/zero): 8 global layers x 2(KV) x 8 heads x 128 d
    ink_s_kv_1m_gib = (8 * 2 * 8 * 128 * 0.5625 * (1024 ** 2)) / GIB
    assert abs(ink_s_mb_per_E_gpu_215 - 4.28) < 0.005, f"Expert size mismatch: {ink_s_mb_per_E_gpu_215}"
    assert abs(ink_s_kv_1m_gib - 9.00) < 1e-6, f"1M INT4 KV mismatch: {ink_s_kv_1m_gib}"

    # --- Inkling-2-Mini (26.4B) ---
    ink_m_L_phys, ink_m_L_log = 24, 48  # L6-17 (12 layers) looped x3: 6 + 12*3 + 6 = 48
    ink_m_H, ink_m_F = 2304, 1152
    ink_m_E, ink_m_k = 128, 8
    ink_m_params_per_E = 3 * ink_m_H * ink_m_F  # 7,962,624
    ink_m_moe_phys_B = (ink_m_L_phys * ink_m_E * ink_m_params_per_E) / 1e9  # 24.461B
    ink_m_moe_act_log_B = (ink_m_L_log * ink_m_k * ink_m_params_per_E) / 1e9  # 3.058B

    # --- Qwen4-35B-A3B (56.823B total / 35.038B backbone / 3.323B compute-active + 20.48B PLE) ---
    q4_L, q4_L_gdn, q4_L_qsa = 40, 30, 10
    q4_H, q4_F = 2048, 512
    q4_E, q4_k = 256, 8
    q4_params_per_E = 3 * q4_H * q4_F  # 3,145,728
    q4_moe_total_B = (q4_L * q4_E * q4_params_per_E) / 1e9  # 32.212B
    q4_moe_act_B = (q4_L * q4_k * q4_params_per_E) / 1e9    # 1.0066B
    q4_dense_act_B = 3.323 - q4_moe_act_B                   # 2.3164B

    print(f"\n  Inkling-2-Small (594B):  48 physical layers (40 SWA W=1024 + 8 Global L5..47), 384E top-8")
    print(f"                           MoE total={ink_s_moe_total_B:.3f}B | active routed={ink_s_moe_act_B:.3f}B | "
          f"expert={ink_s_mb_per_E_gpu_215:.3f} MB/E/GPU @ 2.15 bpw TP=2 ({ink_s_mb_per_E_gpu_255:.3f} @ 2.55 bpw)")
    print(f"                           Native precision: NVFP4 L0-39 + MXFP8 L40-47 | 1M INT4 KV={ink_s_kv_1m_gib:.2f} GiB/slot")
    print(f"  Inkling-2-Mini (26.4B):  24 physical layers, L6-17 looped x3 (48 logical visits), 128E top-8 (H=2304, F=1152)")
    print(f"                           MoE phys={ink_m_moe_phys_B:.3f}B | logical active routed={ink_m_moe_act_log_B:.3f}B | "
          f"expert={ink_m_params_per_E * 3.0 / 8.0 / MB:.3f} MB/E @ 3.0 bpw (1-GPU)")
    print(f"  Qwen4-35B-A3B (56.823B): 35.038B backbone + 20.48B PLE | 30 GDN + 10 QSA (16Q:2KV d=256, idx=320 B/tok, bud=2048)")
    print(f"                           256E top-8 (F=512, 4 HC) | MoE total={q4_moe_total_B:.3f}B | active={q4_moe_act_B:.3f}B MoE + {q4_dense_act_B:.3f}B dense = 3.323B")

    return {
        "ink_s": {
            "L": ink_s_L, "H": ink_s_H, "F": ink_s_F, "E": ink_s_E, "k": ink_s_k,
            "params_per_E": ink_s_params_per_E, "moe_total_B": ink_s_moe_total_B,
            "moe_act_B": ink_s_moe_act_B, "mb_per_E_gpu_215": ink_s_mb_per_E_gpu_215,
            "mb_per_E_gpu_255": ink_s_mb_per_E_gpu_255, "kv_1m_gib": ink_s_kv_1m_gib,
        },
        "ink_m": {
            "L_phys": ink_m_L_phys, "L_log": ink_m_L_log, "H": ink_m_H, "F": ink_m_F,
            "E": ink_m_E, "k": ink_m_k, "params_per_E": ink_m_params_per_E,
            "moe_phys_B": ink_m_moe_phys_B, "moe_act_log_B": ink_m_moe_act_log_B,
        },
        "q4": {
            "L": q4_L, "L_gdn": q4_L_gdn, "L_qsa": q4_L_qsa, "H": q4_H, "F": q4_F,
            "E": q4_E, "k": q4_k, "params_per_E": q4_params_per_E,
            "moe_total_B": q4_moe_total_B, "moe_act_B": q4_moe_act_B, "dense_act_B": q4_dense_act_B,
        },
    }


def inkling_small_step_ms(hw: HW, uniq_e_per_layer: float, bpw_moe: float,
                          batch_tokens: int = 1, dense_bpw: float = 6.5,
                          head_bpw: float = 16.0, kv_gb: float = 0.04) -> dict[str, float]:
    """Component-exact decode/verify step latency (ms) for Inkling-2-Small TP=2."""
    params_per_E = 3 * 4608 * 2304
    moe_gb = 48.0 * uniq_e_per_layer * params_per_E * (bpw_moe / 8.0) / GB
    dense_gb = 3.256 * (dense_bpw / 8.0)  # Attn (3.171B) + Router (0.085B)
    head_gb = 0.926 * (head_bpw / 8.0)    # lm_head (201024 x 4608)
    t_moe = (moe_gb / (hw.bw_tp2_gbs * hw.bw_eff_moe)) * 1000.0
    t_dense = (dense_gb / (hw.bw_tp2_gbs * hw.bw_eff_dense)) * 1000.0
    t_head = (head_gb / (hw.bw_tp2_gbs * hw.bw_eff_dense)) * 1000.0
    t_kv = (kv_gb / (hw.bw_tp2_gbs * hw.bw_eff_dense)) * 1000.0
    payload_b = batch_tokens * 4608.0 * 2.0
    wire_us = (payload_b / (hw.p2p_uni_gbs * GB)) * 1e6
    t_comm = (2 * 48) * (hw.comm_lat_us + wire_us) / 1000.0
    t_misc = 48 * hw.launch_us_per_layer / 1000.0
    t_tot = t_moe + t_dense + t_head + t_kv + t_comm + t_misc
    return {
        "moe_gb": moe_gb, "tot_gb": moe_gb + dense_gb + head_gb + kv_gb,
        "moe_ms": t_moe, "dense_ms": t_dense + t_head + t_kv, "comm_ms": t_comm,
        "misc_ms": t_misc, "tot_ms": t_tot, "tps_step": 1000.0 / t_tot,
    }


# ==============================================================================
# 1. EXP-043: K=1 -> K=3 SPARSE MoE UNION COLLAPSE
# ==============================================================================
def run_exp043(arch: dict) -> None:
    banner("1. EXP-043: K=1 -> K=3 SPARSE MoE UNION COLLAPSE (SMALL vs MINI)")
    # Evaluate B=1->3 (undrafted) and B=8->24 (drafted) with Zipf(0.85) + realistic sequence correlation (0.20)
    u_s_b1 = 8.0
    u_s_b3 = mc_zipf_unique(384, 8, 3, s=0.85, trials=1500, corr=0.20)
    u_s_b8 = mc_zipf_unique(384, 8, 8, s=0.85, trials=1500, corr=0.20)
    u_s_b24 = mc_zipf_unique(384, 8, 24, s=0.85, trials=1500, corr=0.20)

    # Inkling-2-Mini: 128E top-8, 24 physical layers (L6-17 looped x3 -> effective 3*K draws on physical L6-17!)
    u_m_b1 = 8.0
    u_m_b3 = mc_zipf_unique(128, 8, 3, s=0.85, trials=1500, corr=0.20)
    u_m_loop_k1 = mc_zipf_unique(128, 8, 3, s=0.85, trials=1500, corr=0.20)  # 3 loop visits for K=1
    u_m_loop_k3 = mc_zipf_unique(128, 8, 9, s=0.85, trials=1500, corr=0.20)  # 3 loop visits x K=3

    print(f"  [Inkling-2-Small 384E top-8, 48 distinct physical layers]")
    print(f"    Undrafted K=1 (B=1) -> K=3 (B=3):   U = {u_s_b1:5.1f} -> {u_s_b3:5.1f} experts/L ({u_s_b3/u_s_b1:.2f}x MoE HBM reads!)")
    print(f"    Drafted   K=1 (B=8) -> K=3 (B=24):  U = {u_s_b8:5.1f} -> {u_s_b24:5.1f} experts/L ({u_s_b24/u_s_b8:.2f}x MoE HBM reads!)")
    for hw, bpw in [(PRO6000_TP2, 2.15), (SPARK_TP2, 2.55)]:
        s1 = inkling_small_step_ms(hw, u_s_b1, bpw, batch_tokens=1)
        s3 = inkling_small_step_ms(hw, u_s_b3, bpw, batch_tokens=3)
        d1 = inkling_small_step_ms(hw, u_s_b8, bpw, batch_tokens=8)
        d3 = inkling_small_step_ms(hw, u_s_b24, bpw, batch_tokens=24)
        print(f"    {hw.short:11s} | Undrafted K=1->3: {s1['tot_ms']:5.2f} -> {s3['tot_ms']:5.2f} ms ({s3['tot_ms']/s1['tot_ms']:.2f}x latency/step, "
              f"MoE={s3['moe_gb']*1000/2:.0f} MB/GPU = {s3['moe_gb']*1000/2/hw.l2_mb_per_gpu:.1f}x L2)")
        print(f"    {hw.short:11s} | Drafted   K=1->3: {d1['tot_ms']:5.2f} -> {d3['tot_ms']:5.2f} ms ({d3['tot_ms']/d1['tot_ms']:.2f}x latency/step, "
              f"MoE={d3['moe_gb']:.2f} GB/step)")

    # Inkling-2-Mini (1x PRO 6000 or 1x Spark, 3.0 bpw MoE, 1.94B dense @ 6.0 bpw + head BF16)
    def mini_step_ms(hw: HW, u_per_visit: float) -> float:
        moe_gb = 48.0 * u_per_visit * arch["ink_m"]["params_per_E"] * (3.0 / 8.0) / GB
        dense_gb = 1.48 * (6.0 / 8.0) + 0.46 * (16.0 / 8.0)  # Attn+norm+lm_head
        t_moe = (moe_gb / (hw.bw_1gpu_gbs * hw.bw_eff_moe)) * 1000.0
        t_dense = (dense_gb / (hw.bw_1gpu_gbs * hw.bw_eff_dense)) * 1000.0
        t_misc = 48 * hw.launch_us_per_layer / 1000.0
        return t_moe + t_dense + t_misc

    m_s1_k1, m_s1_k3 = mini_step_ms(PRO6000_TP2, u_m_b1), mini_step_ms(PRO6000_TP2, u_m_b3)
    m_sp_k1, m_sp_k3 = mini_step_ms(SPARK_TP2, u_m_b1), mini_step_ms(SPARK_TP2, u_m_b3)
    print(f"\n  [Inkling-2-Mini 128E top-8, 24 physical layers, L6-17 looped x3]")
    print(f"    Per-visit K=1 -> K=3: U = {u_m_b1:.1f} -> {u_m_b3:.1f} ({u_m_b3/u_m_b1:.2f}x); "
          f"3-loop physical union = {u_m_loop_k1:.1f} -> {u_m_loop_k3:.1f} / 128E ({u_m_loop_k3/128*100:.1f}% pool)")
    print(f"    1x PRO6000: K=1 {m_s1_k1:.2f} ms ({1000/m_s1_k1:.0f} tok/s) -> K=3 {m_s1_k3:.2f} ms "
          f"({m_s1_k3/m_s1_k1:.2f}x latency, {3000/m_s1_k3:.0f} agg tok/s)")
    print(f"    1x Spark:   K=1 {m_sp_k1:.2f} ms ({1000/m_sp_k1:.0f} tok/s) -> K=3 {m_sp_k3:.2f} ms "
          f"({m_sp_k3/m_sp_k1:.2f}x latency, {3000/m_sp_k3:.0f} agg tok/s)")
    print("  => VERDICT EXP-043: HARD KILL on Inkling-2-Small (union explodes 2.2-2.7x, obliterating batch")
    print("     amortization & thrashing L2 32x+); MARGINAL on Mini (smaller 128E pool + higher dense/launch share).")


# ==============================================================================
# 2. EXP-044: SURGICAL L40-47 DELTA KV -> PRECISION REALLOCATION vs UNIFORM 2.45 BPW
# ==============================================================================
def run_exp044(arch: dict) -> None:
    banner("2. EXP-044: SURGICAL L40-47 PRECISION REALLOCATION vs UNIFORM 2.45 BPW KILL")
    moe_B = arch["ink_s"]["moe_total_B"]  # 587.068B
    tail8_B = moe_B * (8.0 / 48.0)        # 97.845B (native MXFP8 L40-47)
    non_moe_gib = 11.00                   # Attn 6.5b + embed/lm_head/router BF16 + vision + CUDA graphs/ws
    kv_1m_int4 = arch["ink_s"]["kv_1m_gib"]  # 9.00 GiB/slot
    kv_1m_delta = 4.50                       # 2.25-bit / Delta-KV compressed 1M slot (50% of INT4)

    configs = [
        ("Baseline 2.1528 bpw (all 48L)",              2.1528, 2.1528),
        ("Uniform 2.45 bpw (KILL TEST)",               2.4500, 2.4500),
        ("Surgical L40-47 @ 2.75 bpw (+0.60 tail)",    2.1528, 2.7500),
        ("Surgical L40-47 @ 3.00 bpw (+0.85 tail)",    2.1528, 3.0000),
        ("Spark Baseline 2.55 bpw (all 48L)",          2.5500, 2.5500),
    ]
    print(f"  {'Config':42s} | {'AvgBPW':>6s} | {'TotVRAM':>8s} | {'PRO6000 Free':>12s} | {'1M INT4':>7s} | {'1M Delta':>8s} | {'B1 MoE d%':>9s}")
    print("  " + "-" * 108)
    base_avg = 2.1528
    for label, b_head, b_tail in configs:
        avg_bpw = (40.0 * b_head + 8.0 * b_tail) / 48.0
        moe_gib = (moe_B * 1e9 * (avg_bpw / 8.0)) / GIB
        tot_gib = moe_gib + non_moe_gib
        free_s1 = PRO6000_TP2.vram_usable_gib - tot_gib
        slots_int4 = free_s1 / kv_1m_int4
        slots_delta = free_s1 / kv_1m_delta
        moe_delta_pct = (avg_bpw / base_avg - 1.0) * 100.0
        print(f"  {label:42s} | {avg_bpw:6.4f} | {tot_gib:6.2f} G | {free_s1:+10.2f} G | {slots_int4:6.2f}x | {slots_delta:7.2f}x | {moe_delta_pct:+8.2f}%")

    # Compute exact B=1 step latency impact on PRO 6000
    b_base = inkling_small_step_ms(PRO6000_TP2, 8.0, 2.1528)
    b_unif = inkling_small_step_ms(PRO6000_TP2, 8.0, 2.4500)
    b_s275 = inkling_small_step_ms(PRO6000_TP2, 8.0, (40 * 2.1528 + 8 * 2.75) / 48.0)
    b_s300 = inkling_small_step_ms(PRO6000_TP2, 8.0, (40 * 2.1528 + 8 * 3.00) / 48.0)
    d275_pct = (b_s275['tot_ms'] / b_base['tot_ms'] - 1.0) * 100.0
    d300_pct = (b_s300['tot_ms'] / b_base['tot_ms'] - 1.0) * 100.0
    free_unif = PRO6000_TP2.vram_usable_gib - ((moe_B * 1e9 * (2.45 / 8.0)) / GIB + non_moe_gib)
    print(f"\n  PRO6000 B=1 decode step: base={b_base['tot_ms']:.3f} ms | unif2.45={b_unif['tot_ms']:.3f} ms (+{(b_unif['tot_ms']/b_base['tot_ms']-1)*100:.2f}%) | "
          f"L40-47@2.75={b_s275['tot_ms']:.3f} ms (+{d275_pct:.2f}%) | "
          f"L40-47@3.00={b_s300['tot_ms']:.3f} ms (+{d300_pct:.2f}%)")
    print(f"  Delta-KV funding check: 2x 1M slots INT4 ({2*kv_1m_int4:.1f} GiB) -> Delta-KV ({2*kv_1m_delta:.1f} GiB) frees +{2*(kv_1m_int4-kv_1m_delta):.1f} GiB,")
    print(f"  fully funding L40-47 @ 3.00 bpw (+{(tail8_B*1e9*(3.00-2.1528)/8.0)/GIB:.2f} GiB) while keeping >=2.2x 1M INT4 slots (4.5x Delta-KV)!")
    print(f"  => VERDICT EXP-044: UNIFORM 2.45 bpw KILLED on PRO6000 (leaves only {free_unif:.2f} GiB = {free_unif/kv_1m_int4:.2f}x 1M slot, OOM at C=2);")
    print(f"     SURGICAL L40-47 @ 2.75-3.00 bpw PASSES (targets exact 8 native-MXFP8 layers for only +{d275_pct:.2f}%..+{d300_pct:.2f}% B=1 step time).")


# ==============================================================================
# 3. EXP-045: 128 MB L2 CAPACITY KILL ON 594B
# ==============================================================================
def run_exp045(arch: dict) -> None:
    banner("3. EXP-045: 128 MB L2 CAPACITY KILL ON INKLING-2-SMALL (594B)")
    mb_per_E_gpu_s1 = arch["ink_s"]["mb_per_E_gpu_215"]  # 4.280 MB/E/GPU
    mb_per_E_gpu_sp = arch["ink_s"]["mb_per_E_gpu_255"]  # 5.076 MB/E/GPU
    pass_mb_s1 = 48 * 8 * mb_per_E_gpu_s1  # 1,643.5 MB/GPU
    pass_mb_sp = 48 * 8 * mb_per_E_gpu_sp  # 1,949.2 MB/node
    ratio_l2_s1 = pass_mb_s1 / PRO6000_TP2.l2_mb_per_gpu
    ratio_l2_sp = pass_mb_sp / SPARK_TP2.l2_mb_per_gpu
    assert abs(pass_mb_s1 - 1643.5) < 1.0
    assert abs(ratio_l2_s1 - 12.84) < 0.05

    # Exact Zipf(0.85) upper-bound hit rate if 100% of L2 pins globally hottest experts across 48 layers
    p_zipf = zipf_probs(384, s=0.85)
    # Monte Carlo top-8 without replacement frequency per expert
    hits_pin_s1 = 0
    hits_pin_sp = 0
    total_draws = 0
    slots_s1 = int(PRO6000_TP2.l2_mb_per_gpu // mb_per_E_gpu_s1)  # 29 experts across 48 layers!
    slots_sp = int(SPARK_TP2.l2_mb_per_gpu // mb_per_E_gpu_sp)    # 4 experts across 48 layers!
    # Optimal pinning assigns 1 slot to top-1 expert of `slots` layers (0 slots to remaining 48 - slots layers)
    # Compute exact top-1 inclusion probability in top-8 without replacement via 20,000 draws
    n_mc = 20000
    u = RNG.uniform(1e-12, 1.0, size=(n_mc, 384))
    keys = np.log(p_zipf)[None, :] - np.log(-np.log(u))
    topk = np.argpartition(keys, -8, axis=1)[:, -8:]
    # Probability that rank-0 (hottest) expert is among the 8 selected experts, divided by 8 = fraction of expert loads saved in a pinned layer
    p_rank0_in_top8 = float(np.mean(np.any(topk == 0, axis=1)))
    hit_rate_s1 = (slots_s1 / 48.0) * (p_rank0_in_top8 / 8.0)
    hit_rate_sp = (slots_sp / 48.0) * (p_rank0_in_top8 / 8.0)

    # Analytical top-1 Zipf mass across pinned slots (s=0.85 -> 5.04%, s=0.90 -> 5.83%)
    hit_zipf_mass_s1 = (slots_s1 / 48.0) * float(p_zipf[0])
    hit_zipf90_s1 = (slots_s1 / 48.0) * float(zipf_probs(384, s=0.90)[0])
    print(f"  PRO 6000 (128 MB L2/GPU): B=1 MoE pass = {pass_mb_s1:.1f} MB/GPU = {ratio_l2_s1:.2f}x L2 capacity!")
    print(f"    Max experts fitting in 100% of L2: {slots_s1} / 18,432 layer-experts ({slots_s1/48:.2f} E/layer)")
    print(f"    Pinned L2 upper-bound hit: {hit_rate_s1*100:.2f}% (MC top-8 w/o repl, s=0.85) | "
          f"{hit_zipf_mass_s1*100:.2f}%-{hit_zipf90_s1*100:.2f}% (Zipf s=0.85..0.90 mass)")
    print(f"    Realistic LRU cross-token hit rate: 0.00% ({ratio_l2_s1:.2f}x L2 thrash per token)")
    print(f"  DGX Spark (24 MB L2/node): B=1 MoE pass = {pass_mb_sp:.1f} MB/node = {ratio_l2_sp:.2f}x L2 capacity!")
    print(f"    Max experts fitting in 100% of L2: {slots_sp} / 18,432 layer-experts => Pinned L2 upper-bound hit: {hit_rate_sp*100:.2f}%")
    print(f"  => VERDICT EXP-045: HARD KILL on 594B ({pass_mb_s1:.1f} MB = {ratio_l2_s1:.2f}x L2, {hit_rate_s1*100:.2f}%-{hit_zipf90_s1*100:.2f}% theoretical")
    print(f"     Zipf pinning ceiling, 0% LRU hit; pinning L2 also starves attention/activation working set).")


# ==============================================================================
# 4. EXP-046: 300W MAX-Q THERMAL BANKING (P ~ f^2.45) + ZERO-SPIN P2P + c=128+1 PIGGYBACK
# ==============================================================================
def run_exp046(arch: dict) -> None:
    banner("4. EXP-046: 300W MAX-Q THERMAL BANKING (P ~ f^2.45) + ZERO-SPIN P2P + c=128+1 PIGGYBACK")
    alpha = 2.45
    p_tdp = PRO6000_TP2.tdp_w        # 300.0 W
    p_static = PRO6000_TP2.idle_p2p_w  # 21.6 W (measured Bench 1 zero-spin P2P floor!)
    f_throttled = 2182.0             # Measured Bench 1 FP8 2x512 throttled clock (MHz)
    f_boost_cap = 2340.0             # Measured Bench 1 light-load boost clock (MHz)

    print("  [4A. 300W Max-Q Thermal Banking Physics (Anchored to Bench 1 Telemetry)]")
    print(f"    Empirical Bench 1 clocks: 2,340 MHz light -> 2,182 MHz under 300 W FP8 cap (-{(1-f_throttled/f_boost_cap)*100:.1f}% droop)")
    print(f"    Empirical Bench 1 power:  {p_static:.1f} W zero-spin P2P vs ~200 W busy-spin P2P vs 302.5 W sustained FP8")
    print(f"    {'CommFrac':>8s} | {'SpinW':>6s} | {'ZeroSpinW':>9s} | {'BankedW':>7s} | {'P_comp_new':>10s} | {'FreqLift':>8s} | {'EffClock':>9s}")
    print("    " + "-" * 74)
    for rho in [0.10, 0.18, 0.25, 0.35]:
        # Average power constraint: (1 - rho)*P_comp + rho*P_comm <= 300 W
        p_spin = 200.0
        # Under spin-wait, P_comp is capped at (300 - rho*200)/(1-rho) or 300 W steady
        p_comp_spin = min(300.0, (p_tdp - rho * p_spin) / (1.0 - rho))
        # Under zero-spin (21.6 W during comm), power available during compute rises:
        p_comp_zero = (p_tdp - rho * p_static) / (1.0 - rho)
        banked_w = rho * (p_spin - p_static)
        # Dynamic power scaling: P_dyn = P - P_static ~ f^2.45
        f_ratio = ((p_comp_zero - p_static) / (p_comp_spin - p_static)) ** (1.0 / alpha)
        eff_mhz = min(f_boost_cap, f_throttled * f_ratio)
        realized_lift = (eff_mhz / f_throttled - 1.0) * 100.0
        print(f"    {rho*100:7.0f}% | {p_spin:5.0f}W | {p_static:8.1f}W | +{banked_w:5.1f}W | {p_comp_zero:8.1f} W | +{realized_lift:6.2f}% | {eff_mhz:6.0f} MHz")

    print("    NOTE: Clock lift boosts compute-bound prefill / FP8 verify (M>=32) & SIMT ALU kernels;")
    print("          pure GDDR7-bound B=1 sweeps see 0% BW lift (GDDR7 clock fixed), only -25..60W lower power.")

    # 4B. c=128+1 MoE Piggybacking
    u_128_unif = 384.0 * (1.0 - (1.0 - 8.0 / 384.0) ** 128)
    u_129_unif = 384.0 * (1.0 - (1.0 - 8.0 / 384.0) ** 129)
    delta_unif = u_129_unif - u_128_unif

    u_128_zipf = analytical_zipf_unique(384, 8, 128, s=0.85)
    u_129_zipf = analytical_zipf_unique(384, 8, 129, s=0.85)
    delta_zipf = u_129_zipf - u_128_zipf

    # Realistic Zipf(0.85) + mild sequence correlation (prefill chunk has corr=0.20, piggybacked decode is independent!)
    p_base = zipf_probs(384, s=0.85)
    deltas_mc = np.empty(2000, dtype=np.float64)
    u128_mc = np.empty(2000, dtype=np.float64)
    for t in range(2000):
        topic = RNG.choice(384, size=32, replace=False, p=p_base)
        p_pf = 0.80 * p_base
        p_pf[topic] += 0.20 / 32.0
        p_pf /= p_pf.sum()
        u_pf = RNG.uniform(1e-12, 1.0, size=(128, 384))
        k_pf = np.log(p_pf)[None, :] - np.log(-np.log(u_pf))
        sel_pf = np.unique(np.argpartition(k_pf, -8, axis=1)[:, -8:])
        # Independent decode token (+1) drawn from p_base
        u_dec = RNG.uniform(1e-12, 1.0, size=(384,))
        k_dec = np.log(p_base) - np.log(-np.log(u_dec))
        sel_dec = np.argpartition(k_dec, -8)[-8:]
        u128_mc[t] = sel_pf.size
        deltas_mc[t] = np.setdiff1d(sel_dec, sel_pf, assume_unique=True).size

    delta_mc_mean = float(deltas_mc.mean())
    print(f"\n  [4B. c=128+1 Chunked-Prefill + Decode MoE Piggybacking (Inkling-2-Small 384E top-8)]")
    print(f"    Uniform routing:            U(128) = {u_128_unif:6.2f} -> U(129) = {u_129_unif:6.2f} (+{delta_unif:.2f} E/layer)")
    print(f"    Zipf(0.85) analytical:      U(128) = {u_128_zipf:6.2f} -> U(129) = {u_129_zipf:6.2f} (+{delta_zipf:.2f} E/layer)")
    print(f"    Zipf(0.85)+corr MC (2000x): U(128) = {u128_mc.mean():6.2f} -> +1 ind decode adds +{delta_mc_mean:.2f} E/layer "
          f"(-{(1.0 - delta_mc_mean/8.0)*100:.1f}% vs 8.0 E standalone!)")
    for hw, bpw in [(PRO6000_TP2, 2.15), (SPARK_TP2, 2.55)]:
        saved_mb = 48 * (8.0 - delta_mc_mean) * (3 * 4608 * 2304) * (bpw / 8.0) / MB
        saved_ms = (saved_mb / 1000.0) / (hw.bw_tp2_gbs * hw.bw_eff_moe) * 1000.0
        print(f"    {hw.short:11s}: Marginal decode MoE cost drops from 8.00E to +{delta_mc_mean:.2f}E -> saves {saved_mb:.0f} MB ({saved_ms:.2f} ms/tok)!")
    print(f"  => VERDICT EXP-046: PASS (Zero-spin P2P recovers +4.4..7.2% Max-Q clock during compute-bound steps;")
    print(f"     c=128+1 piggybacking adds only +{delta_zipf:.2f}E analytical / +{delta_mc_mean:.2f}E ind-MC (-{(1-delta_zipf/8.0)*100:.1f}% / -{(1-delta_mc_mean/8.0)*100:.1f}% MoE reads)!).")


# ==============================================================================
# 5. EXP-047: LIVE-ROUTER CAUSAL MoE TRIM (VERIFY SPEEDUP + NET END-TO-END TOK/S)
# ==============================================================================
def run_exp047(arch: dict) -> None:
    banner("5. EXP-047: LIVE-ROUTER CAUSAL MoE TRIM (VERIFY SPEEDUP vs TRUE NET TOK/S)")
    # Analytical check across N=16 suffix draft (t_draft=0.05 ms) and N=7 DSpark (t_draft=1.50/7.20 ms)
    # Full Monte Carlo Pareto sweep is executed in wave5_cpu_simulations.py (Sim A).
    regimes = [
        ("Suffix N=16 (p_tok=0.80, E[tau]=3.88)", 16, 0.80, 0.05, 0.05),
        ("DSpark N=7  (p_tok=0.76, E[tau]=2.67)",  7, 0.76, 1.50, 7.20),
    ]
    for label, N, p_tok, td_s1, td_sp in regimes:
        # Geometric prefix acceptance: tau in {0..N}, E[tau] = sum_{j=1}^N p_tok^j, emitted = E[tau] + 1
        e_tau_full = sum(p_tok ** j for j in range(1, N + 1))
        emitted_full = e_tau_full + 1.0
        # Oracle causal trim at L=12 keeps exact prefix tau+1 tokens for layers 12..47 (36/48 = 75% of layers)
        # Realistic calibrated live-router trim keeps ~min(N, E[tau] + 2.5) tokens on average with 98% E[tau] retention
        b_full = N + 1
        b_trim_cons = min(b_full, emitted_full + 2.5)   # Conservative trim (98.5% E[tau] retained)
        b_trim_aggr = min(b_full, emitted_full + 0.8)   # Aggressive trim (91.0% E[tau] retained)
        u_full = analytical_zipf_unique(384, 8, b_full, s=0.85)
        u_cons = (12 * u_full + 36 * analytical_zipf_unique(384, 8, int(round(b_trim_cons)), s=0.85)) / 48.0
        u_aggr = (12 * u_full + 36 * analytical_zipf_unique(384, 8, int(round(b_trim_aggr)), s=0.85)) / 48.0

        print(f"\n  [{label}]  B_full={b_full} (U={u_full:.1f}E) | B_cons~{b_trim_cons:.1f} (U_avg={u_cons:.1f}E) | B_aggr~{b_trim_aggr:.1f} (U_avg={u_aggr:.1f}E)")
        for hw, bpw, td in [(PRO6000_TP2, 2.15, td_s1), (SPARK_TP2, 2.55, td_sp)]:
            v_full = inkling_small_step_ms(hw, u_full, bpw, batch_tokens=b_full)["tot_ms"]
            v_cons = inkling_small_step_ms(hw, u_cons, bpw, batch_tokens=int(round(b_trim_cons)))["tot_ms"]
            v_aggr = inkling_small_step_ms(hw, u_aggr, bpw, batch_tokens=int(round(b_trim_aggr)))["tot_ms"]
            tps_full = emitted_full * 1000.0 / (td + v_full)
            tps_cons = (e_tau_full * 0.985 + 1.0) * 1000.0 / (td + v_cons)
            tps_aggr = (e_tau_full * 0.910 + 1.0) * 1000.0 / (td + v_aggr)
            print(f"    {hw.short:11s} | Full: v={v_full:5.2f}ms, net={tps_full:6.1f} tok/s | "
                  f"Cons(98.5% tau): v={v_cons:5.2f}ms ({v_full/v_cons:.2f}x ver), net={tps_cons:6.1f} ({(tps_cons/tps_full-1)*100:+5.1f}%) | "
                  f"Aggr(91% tau): v={v_aggr:5.2f}ms ({v_full/v_aggr:.2f}x ver), net={tps_aggr:6.1f} ({(tps_aggr/tps_full-1)*100:+5.1f}%)")
    print("  => VERDICT EXP-047: STRONG PASS on Suffix N=16 (+25..40% net tok/s on both HW); MODEST PASS (+6..14%)")
    print("     on DSpark N=7 ONLY if E[tau] retention stays >=97% (over-trimming clips accepted tokens & hurts net tok/s).")


# ==============================================================================
# 6. EXP-048: ASYNC PCIe5 TAIL-8 RESIDUAL-EXL3 CASCADE (L40-47) — DUAL-REGIME
# ==============================================================================
def run_exp048(arch: dict) -> None:
    banner("6. EXP-048: ASYNC PCIe5 TAIL-8 RESIDUAL-EXL3 CASCADE (L40-47) — DUAL-REGIME CHECK")
    params_per_E = arch["ink_s"]["params_per_E"]  # 31,850,496 (total across TP=2)
    mb_per_E_1bpw = params_per_E * (1.0 / 8.0) / MB    # 3.981 MB/E total (1.991 MB/E/GPU)
    mb_per_E_085 = params_per_E * (0.85 / 8.0) / MB    # 3.384 MB/E total

    bw_opt = 110.0                                     # Optimistic 2x independent PCIe5 links (55 GB/s/GPU)
    bw_ddr5 = PRO6000_TP2.ddr5_gather_16t_gbs          # 43.51 GB/s empirical EXP-027 DDR5 gather cap!
    bw_pipe = PRO6000_TP2.ddr5_pipe_gbs                # 38.34 GB/s empirical EXP-027 pipelined Gather+H2D!

    # Compute L0-39 (40/48 layers) compute window on PRO 6000 TP=2
    s_b1 = inkling_small_step_ms(PRO6000_TP2, 8.0, 2.15)
    u_b8 = analytical_zipf_unique(384, 8, 8, s=0.85)
    s_b8 = inkling_small_step_ms(PRO6000_TP2, u_b8, 2.15, batch_tokens=8)
    win_b1 = s_b1["tot_ms"] * (40.0 / 48.0)
    win_b8 = s_b8["tot_ms"] * (40.0 / 48.0)

    print(f"  PRO6000 TP=2 L0-39 overlap window: B=1 -> {win_b1:.2f} ms (full step {s_b1['tot_ms']:.2f} ms) | "
          f"B=8 -> {win_b8:.2f} ms (full step {s_b8['tot_ms']:.2f} ms, U={u_b8:.1f}E/L)")
    print(f"  Transfer regimes: Optimistic 2xPCIe5 = {bw_opt:.1f} GB/s | Measured EXP-027 DDR5-16T = {bw_ddr5:.2f} GB/s | Pipelined = {bw_pipe:.2f} GB/s")
    print(f"\n  {'Workload (L40-47 Residual)':36s} | {'Bytes':>8s} | {'110 GB/s':>9s} | {'43.51 GB/s':>10s} | {'38.34 GB/s':>10s} | {'Net tok/s (Opt / DDR5)':>24s}")
    print("  " + "-" * 112)

    cases = [
        ("B=1 All-8E (+1.00 bpw)",   8.0,        mb_per_E_1bpw, s_b1["tot_ms"], win_b1, 1.0, 0.0),
        ("B=1 All-8E (+0.85 bpw)",   8.0,        mb_per_E_085,  s_b1["tot_ms"], win_b1, 1.0, 0.0),
        ("B=1 Top-2E (+1.00 bpw)",   2.0,        mb_per_E_1bpw, s_b1["tot_ms"], win_b1, 1.0, 0.0),
        ("B=8 All-U  (+1.00 bpw)",   u_b8,       mb_per_E_1bpw, s_b8["tot_ms"], win_b8, 3.8, 1.5),
        ("B=8 Top-2E (+1.00 bpw)",   u_b8 * 0.25, mb_per_E_1bpw, s_b8["tot_ms"], win_b8, 3.8, 1.5),
    ]
    res_map = {}
    for label, e_per_l, mb_e, t_base, win, emit, td in cases:
        tot_mb = 8.0 * e_per_l * mb_e
        t_opt = (tot_mb / 1000.0) / bw_opt * 1000.0
        t_ddr = (tot_mb / 1000.0) / bw_ddr5 * 1000.0
        t_pip = (tot_mb / 1000.0) / bw_pipe * 1000.0
        tps_base = emit * 1000.0 / (td + t_base)
        tps_opt = emit * 1000.0 / (td + t_base + max(0.0, t_opt - win))
        tps_ddr = emit * 1000.0 / (td + t_base + max(0.0, t_ddr - win))
        res_map[label] = (tot_mb, t_opt, t_ddr, t_pip, tps_base, tps_opt, tps_ddr)
        print(f"  {label:36s} | {tot_mb:6.1f}MB | {t_opt:7.2f}ms | {t_ddr:8.2f}ms | {t_pip:8.2f}ms | "
              f"{tps_opt:5.1f} / {tps_ddr:5.1f} (base {tps_base:5.1f})")

    b1_all = res_map["B=1 All-8E (+1.00 bpw)"]
    b1_t2  = res_map["B=1 Top-2E (+1.00 bpw)"]
    b8_all = res_map["B=8 All-U  (+1.00 bpw)"]
    b8_t2  = res_map["B=8 Top-2E (+1.00 bpw)"]
    print("\n  [CRITICAL DUAL-REGIME SURPRISE & SPARK CHECK]")
    print(f"    1. Under optimistic 110 GB/s: B=1 All-8E ({b1_all[1]:.2f} ms) fits inside L0-39 ({win_b1:.2f} ms), "
          f"BUT B=8 All-U ({b8_all[1]:.2f} ms vs {win_b8:.2f} ms) STILL STALLS ({b8_all[4]:.1f} -> {b8_all[5]:.1f} tok/s)!")
    print(f"    2. Under REAL measured EXP-027 DDR5 cap (43.51 GB/s shared across both GPUs): "
          f"B=1 All-8E takes {b1_all[2]:.2f} ms (>{win_b1:.2f} ms -> {b1_all[4]:.1f} to {b1_all[6]:.1f} tok/s, {(b1_all[6]/b1_all[4]-1)*100:.1f}%)")
    print(f"       and B=8 All-U takes {b8_all[2]:.2f} ms ({b8_all[3]:.2f} ms pipelined!) -> COLLAPSES drafted decode "
          f"from {b8_all[4]:.1f} to {b8_all[6]:.1f} tok/s ({(b8_all[6]/b8_all[4]-1)*100:.1f}%)!")
    print(f"    3. ONLY Top-2E sparse residual streaming survives 43.51 GB/s (B=1: {b1_t2[2]:.2f} ms, B=8: {b8_t2[2]:.2f} ms vs {win_b8:.2f} ms window; "
          f"{b8_t2[3]:.2f} ms pipelined barely over window),")
    print(f"       AND requires speculative cross-layer router prediction (real L40 router is unavailable until L39 finishes!).")
    print(f"    4. On 2x DGX Spark (220 GiB unified LPDDR5X): L40-47 @ 3.0 bpw already fits in RAM (+9.65 GiB) -> PCIe cascade is N/A.")
    print("  => VERDICT EXP-048: KILL for full All-8E / All-U streaming under measured 43.51 GB/s DDR5 cap;")
    print("     ONLY Top-2E (+1 bpw) is bandwidth-feasible, and EXP-044 in-VRAM surgical L40-47 strictly dominates it!")


# ==============================================================================
# 7. EXP-050: HYBRIDSEAL-Q4 (QWEN4 QSA SEALKV 3b/2b + L0-PROTECTED INT6-EF GDN)
# ==============================================================================
def run_exp050(arch: dict) -> None:
    banner("7. EXP-050: HYBRIDSEAL-Q4 (QWEN4-35B-A3B QSA SEALKV 3b/2b + INT6-EF GDN STATE)")
    # QSA: 10 layers, 2 KV heads, d=256 -> 10 * 2(KV) * 2 * 256 = 10,240 elems/tok
    qsa_elems_per_tok = 10 * 2 * 2 * 256
    idx_b_per_tok = 320.0  # 4-tok compressed FP8 indexer
    qsa_budget = 2048

    # GDN: 30 layers, 32 heads x 128 x 128 state = 15,728,640 elems/slot
    gdn_elems = 30 * 32 * 128 * 128
    gdn_fp32_mb = gdn_elems * 4.0 / MB
    gdn_bf16_mb = gdn_elems * 2.0 / MB
    # L0-protected (1L FP32 + 29L INT6 w/ per-row FP16 scale = 6.25 bpe)
    gdn_int6_chunk_mb = (1 * 32 * 128 * 128 * 4.0 + 29 * 32 * 128 * 128 * (6.25 / 8.0)) / MB
    # Cross-step persistent compact INT4 error residual (+4 bpe on 29L)
    gdn_int6_ef4_mb = (1 * 32 * 128 * 128 * 4.0 + 29 * 32 * 128 * 128 * (10.25 / 8.0)) / MB

    print("  [7A. Qwen4-35B-A3B Memory Footprint per Slot (1M Context = 1,048,576 tok)]")
    modes = [
        ("BF16 QSA KV + FP32 GDN (Baseline)",       16.00, gdn_fp32_mb),
        ("FP8  QSA KV + BF16 GDN",                   8.00, gdn_bf16_mb),
        ("SealKV-3b (3.25b) + INT6-EF (chunk SRAM)", 3.25, gdn_int6_chunk_mb),
        ("SealKV-3b (3.25b) + INT6-EF (4b res HBM)", 3.25, gdn_int6_ef4_mb),
        ("SealKV-2b (2.25b) + INT6-EF (chunk SRAM)", 2.25, gdn_int6_chunk_mb),
    ]
    print(f"    {'Mode':42s} | {'1M QSA+Idx':>10s} | {'GDN/slot':>9s} | {'Tot/1M':>8s} | {'QSA+GDN Read/tok':>16s} | {'C_max(1xPRO/1xSpk)':>18s}")
    print("    " + "-" * 116)
    # 1x PRO6000 usable 94 GiB - 24 GiB Qwen4 weights = 70 GiB KV/state headroom
    # 1x Spark usable 110 GiB - 24 GiB weights = 86 GiB headroom
    for label, bpe, gdn_mb in modes:
        qsa_1m_gib = (qsa_elems_per_tok * (bpe / 8.0) * (1024 ** 2)) / GIB
        idx_1m_gib = (idx_b_per_tok * (1024 ** 2)) / GIB
        tot_1m_gib = qsa_1m_gib + idx_1m_gib + gdn_mb / 1024.0
        # Per-token decode read: 2048-tok sparse QSA KV + GDN state read+write (2x state traffic!)
        read_qsa_mb = (qsa_budget * qsa_elems_per_tok * (bpe / 8.0)) / MB
        bw_tot_mb = read_qsa_mb + 2.0 * gdn_mb
        c_pro = int(70.0 // tot_1m_gib)
        c_spk = int(86.0 // tot_1m_gib)
        print(f"    {label:42s} | {qsa_1m_gib+idx_1m_gib:8.2f} G | {gdn_mb:7.1f}MB | {tot_1m_gib:6.2f} G | {bw_tot_mb:13.1f} MB | {c_pro:6d} / {c_spk:<6d}")

    # Bandwidth impact on 1x PRO6000 (1,520 GB/s) and 1x Spark (232 GB/s) at C=1 and C=8 concurrent streams
    print("\n  [7B. Decode Bandwidth Savings (1x RTX PRO 6000 @ 1,520 GB/s vs 1x DGX Spark @ 232 GB/s)]")
    base_state_mb = (qsa_budget * qsa_elems_per_tok * 2.0) / MB + 2.0 * gdn_fp32_mb  # 41.9 + 125.8 = 167.8 MB/tok
    seal3_state_mb = (qsa_budget * qsa_elems_per_tok * 3.25 / 8.0) / MB + 2.0 * gdn_int6_chunk_mb  # 8.5 + 27.8 = 36.3 MB/tok
    seal2_state_mb = (qsa_budget * qsa_elems_per_tok * 2.25 / 8.0) / MB + 2.0 * gdn_int6_chunk_mb  # 5.9 + 27.8 = 33.7 MB/tok
    print(f"    State+KV traffic/slot/tok: BF16+FP32 = {base_state_mb:.1f} MB -> Seal3+INT6-EF = {seal3_state_mb:.1f} MB ({base_state_mb/seal3_state_mb:.2f}x) "
          f"| Seal2+INT6-EF = {seal2_state_mb:.1f} MB ({base_state_mb/seal2_state_mb:.2f}x)")
    for hw_name, bw in [("1x PRO 6000", PRO6000_TP2.bw_1gpu_gbs), ("1x DGX Spark", SPARK_TP2.bw_1gpu_gbs)]:
        eff_bw = bw * 0.85
        for C in [1, 8]:
            t_base_ms = (C * base_state_mb / 1000.0) / eff_bw * 1000.0
            t_s3_ms = (C * seal3_state_mb / 1000.0) / eff_bw * 1000.0
            print(f"    {hw_name:12s} (C={C}): State+KV read time {t_base_ms:6.2f} ms -> {t_s3_ms:5.2f} ms (saves {t_base_ms-t_s3_ms:5.2f} ms/step)")
    print("  => VERDICT EXP-050: STRONG PASS (4.6x smaller 1M KV+state memory -> 15-19x concurrent 1M slots on 1 GPU/Spark;")
    print("     cuts per-slot state+KV decode traffic 4.6x, saving 5.3 ms/step at C=8 on 1x Spark!).")


# ==============================================================================
# 8. EXP-053: ZERO-RETRAIN FP8 KEY-CENTROID SPARSE INDEX SHARING (INKLING-2-SMALL)
# ==============================================================================
def run_exp053(arch: dict) -> None:
    banner("8. EXP-053: ZERO-RETRAIN FP8 KEY-CENTROID SPARSE INDEX SHARING (INKLING-2-SMALL 8 GLOBAL L)")
    # 8 Global layers (L5,11,17,23,29,35,41,47), 8 KV heads, d=128, page size B_p=64
    # Per-layer FP8 centroid + 2x FP16 radius metadata = (128 + 4) B / 64 tok / head * 8 heads = 16.5 B/tok/layer
    idx_b_per_tok_8L = 8 * 8 * (128 + 4) / 64.0  # 132.0 B/tok across all 8 global layers
    kv_b_per_tok_8L = 8 * 2 * 8 * 128 * 0.5625   # 9,216 B/tok (9.00 KiB/tok -> 9.00 GiB @ 1M)
    k_sel_tokens = 4096                           # Top-64 pages (4096 tok) + 1024 sink/recent -> 5120 tok fetched

    print(f"  {'Context':>8s} | {'Full INT4 KV':>12s} | {'8L FP8 Idx':>10s} | {'Sparse Fetch':>12s} | "
          f"{'PRO6000 Full->Sp(8L/4L)':>24s} | {'Spark2 Full->Sp(8L/4L)':>24s}")
    print("  " + "-" * 104)
    for ctx_label, N in [("128k", 131072), ("512k", 524288), ("1M", 1048576)]:
        full_kv_mb = (N * kv_b_per_tok_8L) / MB
        idx_8L_mb = (N * idx_b_per_tok_8L) / MB
        idx_4L_mb = idx_8L_mb * 0.5  # 2-way cross-layer index sharing
        sp_kv_mb = (5120 * kv_b_per_tok_8L) / MB  # 47.19 MB
        s1_bw = PRO6000_TP2.bw_tp2_gbs * 0.85
        sp_bw = SPARK_TP2.bw_tp2_gbs * 0.85
        t_s1_full = (full_kv_mb / 1000.0) / s1_bw * 1000.0
        t_s1_8L = ((idx_8L_mb + sp_kv_mb) / 1000.0) / s1_bw * 1000.0
        t_s1_4L = ((idx_4L_mb + sp_kv_mb) / 1000.0) / s1_bw * 1000.0
        t_sp_full = (full_kv_mb / 1000.0) / sp_bw * 1000.0
        t_sp_8L = ((idx_8L_mb + sp_kv_mb) / 1000.0) / sp_bw * 1000.0
        t_sp_4L = ((idx_4L_mb + sp_kv_mb) / 1000.0) / sp_bw * 1000.0
        print(f"  {ctx_label:>8s} | {full_kv_mb:10.1f}MB | {idx_8L_mb:8.2f}MB | {sp_kv_mb:10.2f}MB | "
              f"{t_s1_full:5.2f} -> {t_s1_8L:4.2f} / {t_s1_4L:4.2f} ms | {t_sp_full:5.2f} -> {t_sp_8L:4.2f} / {t_sp_4L:4.2f} ms")

    print("\n  [CRITICAL NUANCE ON ZERO-RETRAIN CROSS-LAYER SHARING]")
    print("    - Per-layer FP8 key-centroid index at 1M is ALREADY tiny: 138.4 MB (1.43% of 9.00 GiB KV) ->")
    print("      slashing 1M KV decode stall from 3.74 ms -> 0.072 ms (52x) on PRO6000 and 24.50 ms -> 0.47 ms (52x) on Spark!")
    print("    - Sharing indices 2-way across global layers (6 layers apart: L5->L11, ..., L41->L47) saves ONLY")
    print("      0.027 ms on PRO6000 (0.18 ms on Spark) while risking cross-layer needle-recall drop (EXP-008 risk)!")
    print("  => VERDICT EXP-053: PER-LAYER FP8 CENTROID INDEX IS A MASSIVE PASS (52x KV speedup @ 1M);")
    print("     HARD CROSS-LAYER SHARING IS UNNECESSARY (0.027 ms gain not worth needle-recall risk).")


# ==============================================================================
# 9. EXP-054: DENSE-FP8 + ELEVATED down_proj QUANTIZATION
# ==============================================================================
def run_exp054(arch: dict) -> None:
    banner("9. EXP-054: DENSE-FP8 + ELEVATED down_proj QUANT (QWEN4-35B-A3B vs INKLING-2-SMALL)")
    # --- Qwen4-35B-A3B exact active breakdown (3.323B compute-active) ---
    q4_dense_gemm_B = 2.194     # GDN + QSA + shared expert + lm_head (quantizable BF16 -> FP8)
    q4_dense_sens_B = 0.1224    # Norms + HC + convs + router (stays BF16)
    q4_moe_gu_B = arch["q4"]["moe_act_B"] * (2.0 / 3.0)   # 0.6711B (gate+up)
    q4_moe_dn_B = arch["q4"]["moe_act_B"] * (1.0 / 3.0)   # 0.3355B (down_proj)
    q4_state_kv_gb = 0.148      # 30L FP32 GDN (62.9 MB) + 10L QSA 2048 KV (41.9 MB) + 128k idx (43.2 MB)
    assert abs((q4_dense_gemm_B + q4_dense_sens_B + q4_moe_gu_B + q4_moe_dn_B) - 3.323) < 0.001

    q4_base_gb = (q4_dense_gemm_B * 2.0 + q4_dense_sens_B * 2.0 +
                  (q4_moe_gu_B + q4_moe_dn_B) * (4.50 / 8.0) + q4_state_kv_gb)
    q4_exp54_gb = (q4_dense_gemm_B * 1.0 + q4_dense_sens_B * 2.0 +
                   q4_moe_gu_B * (4.50 / 8.0) + q4_moe_dn_B * (6.50 / 8.0) + q4_state_kv_gb)
    q4_ratio = q4_base_gb / q4_exp54_gb
    assert abs(q4_base_gb - 5.346) < 0.002, f"Qwen4 base GB={q4_base_gb}"
    assert abs(q4_exp54_gb - 3.236) < 0.002, f"Qwen4 EXP-054 GB={q4_exp54_gb}"

    print(f"  [Qwen4-35B-A3B: Dense-Dominated (69.7% Dense Active / 30.3% Routed MoE)]")
    print(f"    Baseline (BF16 Dense + 4.5b MoE + State/KV):          {q4_base_gb:.3f} GB/tok")
    print(f"    EXP-054  (FP8 Dense  + 4.5b gu / 6.5b down + State):  {q4_exp54_gb:.3f} GB/tok  => {q4_ratio:.3f}x ({(1-1/q4_ratio)*100:.1f}% bytes saved!)")
    for hw_name, bw, launch_us in [("1x PRO 6000", PRO6000_TP2.bw_1gpu_gbs, 12.0), ("1x DGX Spark", SPARK_TP2.bw_1gpu_gbs, 28.0)]:
        t_b = (q4_base_gb / (bw * 0.84)) * 1000.0 + 40 * launch_us / 1000.0
        t_e = (q4_exp54_gb / (bw * 0.84)) * 1000.0 + 40 * launch_us / 1000.0
        print(f"    {hw_name:12s} B=1 decode: {1000/t_b:6.1f} -> {1000/t_e:6.1f} tok/s ({t_b/t_e:.2f}x speedup)")

    # --- Inkling-2-Small contrast (16.413B active: only 19.3% Attn dense!) ---
    ink_attn_B = 3.171
    ink_router_B = 0.085
    ink_head_B = 0.926
    ink_moe_B = arch["ink_s"]["moe_act_B"]  # 12.231B
    ink_tot_act_B = ink_attn_B + ink_router_B + ink_head_B + ink_moe_B  # 16.413B
    attn_share = ink_attn_B / ink_tot_act_B

    # Case A: vs BF16 Attn baseline
    ink_bf16_gb = ink_attn_B * 2.0 + ink_router_B * 2.0 + ink_head_B * 2.0 + ink_moe_B * (2.1528 / 8.0)
    ink_bf16_exp54 = (ink_attn_B * 1.0 + ink_router_B * 2.0 + ink_head_B * 2.0 +
                      ink_moe_B * (2.0 / 3.0) * (2.1528 / 8.0) + ink_moe_B * (1.0 / 3.0) * (4.1528 / 8.0))
    # Case B: vs Production server1 (Attn already 6.5 bpw!)
    ink_prod_gb = ink_attn_B * (6.5 / 8.0) + ink_router_B * 2.0 + ink_head_B * 2.0 + ink_moe_B * (2.1528 / 8.0)
    ink_prod_exp54 = (ink_attn_B * 1.0 + ink_router_B * 2.0 + ink_head_B * 1.0 +
                      ink_moe_B * (2.0 / 3.0) * (2.1528 / 8.0) + ink_moe_B * (1.0 / 3.0) * (3.1528 / 8.0))

    print(f"\n  [Inkling-2-Small (594B): MoE-Dominated (Attn dense = {attn_share*100:.1f}% of {ink_tot_act_B:.3f}B active, MoE = {ink_moe_B/ink_tot_act_B*100:.1f}%)]")
    print(f"    vs BF16-Attn baseline:  {ink_bf16_gb:.3f} -> {ink_bf16_exp54:.3f} GB/tok ({ink_bf16_gb/ink_bf16_exp54:.3f}x; +2b down_proj eats 32% of Attn-FP8 gain)")
    print(f"    vs Prod 6.5b Attn base: {ink_prod_gb:.3f} -> {ink_prod_exp54:.3f} GB/tok ({ink_prod_gb/ink_prod_exp54:.3f}x; SLOWER even with lm_head->FP8!)")
    print("  => VERDICT EXP-054: MASSIVE PASS (1.65x bytes, 1.54-1.61x B=1 tok/s) on dense-heavy Qwen4-35B-A3B;")
    print("     LOW/NEGATIVE ROI on MoE-heavy Inkling-2-Small (Attn is only 19.3% of active and already 6.5 bpw in prod).")


def main() -> None:
    arch = verify_architectures()
    run_exp043(arch)
    run_exp044(arch)
    run_exp045(arch)
    run_exp046(arch)
    run_exp047(arch)
    run_exp048(arch)
    run_exp050(arch)
    run_exp053(arch)
    run_exp054(arch)
    print("\n" + "=" * 96)
    print("ALL WAVE-5 UNIFIED PHYSICS INVARIANTS VERIFIED — EXIT 0")
    print("=" * 96)


if __name__ == "__main__":
    main()
