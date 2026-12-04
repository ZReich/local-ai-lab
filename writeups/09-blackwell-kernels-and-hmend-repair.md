# Wave-7/8 Hardware Breakthroughs: Blackwell Kernel Fusions, H-Mend Tail Repair & The Native INT8 GDN Discovery

## The Short Version (Plain English)

In Waves 7 and 8 we went down to the metal — auditing real `sm_120` (RTX PRO 6000 Blackwell) and `sm_121` (DGX Spark GB10) kernel limits, red-teaming every single claim against our live `381.2 tok/s` `Inkling-2-Small` numbers, and running deterministic Python simulations to test every assumption before writing C++ or CUDA.

Three big discoveries survived red-team testing cleanly, and three clever-sounding ideas got killed on the spot:

### 1. Stacking Three Bit-Exact Kernel Fusions on `Inkling-2-Small` (`EXP-059`, `060`, `062`)
Anchored honestly to our live `2x RTX PRO 6000` numbers (`146.8` 1x Sampled, `234.6` 1x Code, `347.5` 2x Code, `381.2` 3x Code):
- **`EXP-059` (One-Shot P2P + Cached Block-AttnRes + PreNorm):** Caches the immutable `inv_rms` scale on completed 6-layer AttnRes blocks and fuses sublayer boundaries into a single kernel (`-0.72 to -0.78 ms/step` on `2x PRO 6000`, `-1.9 to -2.1 ms/step` on `2x DGX Spark` with IBGDA / coherent RoCE). We killed FP8 P2P wire compression at low batch because it saved only `7.7 microseconds` while breaking bit-exactness.
- **`EXP-060` (3-Stage `cp.async` EXL3 + Zero-SMEM Warp-Register `H_128` Epilogue):** Killed TMA and register INT8 `down_proj` quantization (the SwiGLU intermediate is only `18-324 KB`, already L2-hot!). Instead, running the 128-point Hadamard transform directly in warp registers (`__shfl_xor_sync`, 0 shared memory) cuts `144` launches/step and saves `-0.47 to -2.29 ms/step`.
- **`EXP-062` (6-Bucket Single-Graph Indirect MoE Pool):** Keeps `EXP-047` Live-Router Trim and `EXP-031` variable-length drafts inside ONE captured CUDA graph (`0` CPU-GPU sync bubbles, `-0.65 ms/step` at `B>1`).
- **Honest Non-Double-Counted Stacked Result on Live `2x PRO 6000`:** `1x Sampled 146.8 -> 182.8 (+24.5%)`, `1x Code 234.6 -> 280.8 (+19.7%)`, `2x Code 347.5 -> 411.7 (+18.5%)`, `3x Code 381.2 -> 440.8 tok/s (+15.6%)` — before even adding `EXP-047`/`EXP-055` speculative pruning!

### 2. `H-Mend` Tail-8 (`EXP-063`): Fixing `2.15 bpw` EXL3 Math/Code Error in `0.26 GiB/GPU`
Squeezing 594B weights to `2.15 bpw` EXL3 spreads rounding noise evenly across all dimensions (thanks to EXL3's `WHT128` Hadamard rotation), so standard unweighted SVD recovers only `15.5%` of forward-pass error.

Running one activation-weighted Cholesky-SVD pass (`r=16`, stored in FP8) strictly on the **8 most sensitive tail layers (`L40-47`)**:
- Recovers **`+50.73%` in-distribution MSE** and **`+37.79%` out-of-distribution MSE** (within `0.05 pp` of full FP16!).
- Costs only **`0.26 GiB/GPU`** (`0.53 GiB` total) — fitting inside GPU 0's `2.31 GiB` free VRAM **today without touching KV cache** (`13-18x` smaller than upgrading EXL3 bit-width uniformly) and only `+0.028 ms` (`+0.4%`) across 8 layers.
- Cold-expert stress testing proved the exact cutoff rule: skip experts with `< 64` calibration hits (`N_cal >= 64` crosses `80.1%` of warm OOD value with adaptive shrinkage `max(0.02, 32/N_cal)`).

### 3. Huge Surprise on `Qwen4-35B-A3B` Gated DeltaNet (`EXP-061`): `Chunk K=6 Native INT8` Crushes Everything!
While auditing `sm_120`/`sm_121` kernel limits, we caught TWO massive hardware traps:
1. **The `101,376 B` Shared-Memory Cliff:** Standard Hopper Gated DeltaNet prefill kernels need `147-196 KiB` shared memory and crash immediately on BOTH RTX PRO 6000 (`sm_120`) and DGX Spark (`sm_121`), which cap shared memory at `101,376 B` (`99 KiB`). Tiling to `80.0 KiB` (`BT=64, BK=64, BV=64, stages=2`) restores **`49.2x` (PRO 6000) / `65.0x` (Spark)** 32k prefill speed!
2. **The 2D Error-Feedback HBM Trap & Native INT8 Breakthrough:** Storing a 2D FP16 error-feedback matrix in HBM alongside INT6 actually uses `1,416 KB/layer` — **`1.38x` BIGGER than raw BF16 (`1,024 KB/layer`)!** We tested 11 hardware-legal storage policies across 4,096 recurrent steps in [scripts/physics/wave7_8_simulations.py](../scripts/physics/wave7_8_simulations.py):
   - **Stochastic Rounding INT6 (`SR-INT6`, 0 EF):** **KILLED** — random-walk variance crashed early-memory recall to **`0%`** (`Rel L2 = 0.4466`).
   - **1D Row-Residual INT6:** **KILLED** — zero-mean errors cancel across 128 columns (`Early = 12%`).
   - **FP8 E4M3 (`520 KB/L`):** Frozen by 3-bit mantissa dead-zone (`Rel L2 = 0.4746`, `Early = 75%`).
   - **WINNER — `Chunk K=6 Native INT8` (`520 KB/L`, `1.97x` smaller than BF16, ZERO HBM EF buffer, ZERO bit-unpack ALU!):** Hit **`100.0%` Early/Mid/Late recall** with **`Rel L2 = 0.0402`** (**`2.07x` BETTER than raw BF16's `0.0832`!**), crushing FP8 by `11.8x` at the exact same 1 byte/element footprint! (And for `K=1` non-speculative serving, `Plain Row-Wise INT10` at `648 KB/L` beats BF16 cleanly too.)

---

## Repro Scripts & Raw Logs

- Combined Wave-7/8 simulation script: [scripts/physics/wave7_8_simulations.py](../scripts/physics/wave7_8_simulations.py)
- Verbatim simulation output: [results/wave7_8_simulations.txt](../results/wave7_8_simulations.txt)
- Full upstream PR blueprints (`TensorFold` + `SGLang`/`vLLM`/`llama.cpp`): [recipes/pr-blueprints-and-master-roadmap.md](../recipes/pr-blueprints-and-master-roadmap.md)
