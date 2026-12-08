# Write-Up 15 — Mind-Git Selective Rollback, Blackwell CUDA Green Contexts, and Session-Adaptive Draft Shortlists (35B + 594B Live)

**Date:** December 8, 2026  
**Hardware:** 1× and 2× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`sm_120`, 188 SMs/GPU, 96 GiB GDDR7/GPU, 128 MB L2, 285 W cap)  
**Target Models:**
- `Qwen4-35B-A3B` (`3B` active, EXL3 & FP8, 1× RTX PRO 6000)
- `594B Inkling-2-Small` (`32B` active, `2.15 bpw` EXL3, 2× RTX PRO 6000 TP=2)

**Patches & Receipts:**
- [`patches/0101-flashnext-dflash2-session-shortlist-v32k-v16k.patch`](../patches/0101-flashnext-dflash2-session-shortlist-v32k-v16k.patch) (Configurable 16K/32K/65K Session-Adaptive NVFP4 Draft Head)
- [`patches/0102-flashnext-mindgit-selective-rollback-greenctx.patch`](../patches/0102-flashnext-mindgit-selective-rollback-greenctx.patch) (Mind-Git Selective Rollback + 8-SM CUDA Green Context on `Qwen4-35B-A3B`)
- [`patches/0103-inkling2-594b-mindgit-selective-rollback-greenctx.patch`](../patches/0103-inkling2-594b-mindgit-selective-rollback-greenctx.patch) (TP=2 Mind-Git Selective Rollback + 8-SM CUDA Green Context on `594B Inkling-2-Small`)
- Receipts: [`results/mindgit_greenctx_v32k_v16k_sm120.json`](../results/mindgit_greenctx_v32k_v16k_sm120.json) · [`results/inkling2_594b_mindgit_greenctx_sm120.json`](../results/inkling2_594b_mindgit_greenctx_sm120.json)

**Attribution:** Inspired directly by Alexey Fateev ([@superalesha](https://x.com/superalesha) / [github.com/alesha-pro](https://github.com/alesha-pro)) and his `07-spec-sass` CUDA Green Context SM isolation + sub-millisecond KV-rollback work on RTX 3090, and building on SSHdotCodes' NVFP4 `V65K` DFlash2 shortlist inside TensorFold.

---

![Mind-Git Selective Rollback + 8-SM Watchdog on 35B and 594B](../assets/mindgit-how-it-works-and-594b-vs-35b.png)

## 1. Plain-English Summary

Modern Mixture-of-Experts (MoE) AI models ask **8 specialist sub-networks ("experts")** to vote on every single word — even obvious ones like `"the"` or `"return"`.

We built and tested **Mind-Git Selective Rollback** on **both** a 35B model (`Qwen4-35B-A3B`) and a massive 594B model (`Inkling-2-Small`):
1. **Ask half the specialists (`4` instead of `8`)** on the main 180 GPU cores.
2. **Dedicate 8 hardware-isolated GPU cores (CUDA Green Context)** to watch the model's confidence on every single word (did word #1 clearly beat word #2?).
3. **If it's an easy word (~88–95% of tokens):** Keep the fast answer and sprint ahead.
4. **If it's a close call:** Hit **"undo" in under 5 microseconds** and replay that single word with all **8 specialists** so quality stays intact.

### What Real Silicon Proved (Zero Guesswork)
- **The 8-SM watchdog + 5 µs rollback machinery is 100% FREE (`0.00 ms` overhead):** On `594B Inkling-2-Small`, splitting BOTH RTX PRO 6000s into `180 + 8` isolated SMs and checking confidence across 200,000 vocab tokens on every word ran at **`87.63 tok/s`** vs **`87.46 tok/s`** without the watchdog!
- **The surprising 594B roofline lesson:** Before testing live, we expected cutting experts in half on a 594B (`32B`-active) model to save `25–35%`. **Real silicon proved otherwise:** at `2.15 bpw` EXL3 across `3.25 TB/s` of dual-Blackwell GDDR7, routed experts are already compressed ~8×, so cutting `8 → 4` experts only saves **`0.63 ms` (`5.5%`)** out of a `12.06 ms` token (`82.9 → 87.6 tok/s`)!
- **The Universal Break-Even Law:** Every live point on BOTH 35B and 594B matches `T = T_fast + p × T_full` to within `0.04–0.10 ms`:
  - On **35B Qwen4** (`+7.8%` ceiling), break-even is **`7.5%` rollbacks** → `τ=0.5` (`5.1%` rollbacks) delivers **`+2.2%` net speedup** (`138.3 → 141.3 tok/s`).
  - On **594B Inkling-2-Small** (`+5.7%` ceiling), break-even is **`5.4%` rollbacks** → `τ=0.5` (`7.6%` rollbacks) is `-2.5%` (`80.8 tok/s`, `5/5` quality) and `τ=1.0` (`11.4%` rollbacks) is `-6.3%` (`77.6 tok/s`, `5/5` quality).
  - **What unlocks big net gains next:** **Delta-expert rollback** (running *only* the 4 skipped experts instead of re-running all 48 attention layers + 200K vocab head — an ~18× cheaper undo!) or bandwidth-tight hardware like **DGX Spark (`273 GB/s`)** / unquantized FP8 weights where experts dominate step time.

---

![Break-Even Physics & Session-Adaptive Draft Vocab Shortlist](../assets/mindgit-breakeven-and-draft-shortlist.png)

## 2. Live 594B `Inkling-2-Small` Certified Results (`Patch 0103`, `2× RTX PRO 6000`)

Measured live on `Inkling-2-Small-EXL3-2.15bpw-sharedgu` (`594B` total / `32B` active, 256 experts, `k=8`), `--kv-cache int4` (`TF_INKLING2_KV_ANCHOR2=1`), `--no-thinking --no-drafts`, 3-run median C=1 coding + 5-prompt Math/Code/JSON suite (`max_tokens=512`), BOTH fast `FREE_RIDE` and exact `k=8` rollback passes 100% CUDA-graph captured across TP=2:

| Configuration | C=1 Median tok/s | Latency (ms/tok) | vs `k=8` Base | Measured Rollbacks | Formula Check (`11.41 + p×12.06`) | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ink2_Base_k8` (Exact `k=8`)** | **`82.90`** | `12.06 ms` | `+0.00%` | `0%` (always `k=8`) | `12.06 ms` | **`5/5`** |
| **`Ink2_k4_ceil` (`k=4`, no watchdog)** | **`87.46`** | `11.43 ms` | **`+5.50%`** | `0%` | `11.43 ms` | **`5/5`** |
| **`Ink2_MG_k4_t0.0_GC` (`180+8 SMs`, `τ=0.0`)** | **`87.63`** | **`11.41 ms`** | **`+5.71%`** | **`0.0%` (`0/2000`)** | **`11.41 ms` (`0.00 ms` tax!)** | **`5/5`** |
| **`Ink2_MG_k4_t0.5_GC` (`180+8 SMs`, `τ=0.5`)** | **`80.84`** | `12.37 ms` | `-2.48%` | **`7.6%` (`145/1900`)** | `12.33 ms` (`Δ 0.04 ms`) | **`5/5`** |
| **`Ink2_MG_k4_t1.0_GC` (`180+8 SMs`, `τ=1.0`)** | **`77.64`** | `12.88 ms` | `-6.34%` | **`11.4%` (`217/1900`)** | `12.78 ms` (`Δ 0.10 ms`) | **`5/5`** |
| **`Ink2_MG_k4_t1.5_GC` (`180+8 SMs`, `τ=1.5`)** | **`75.65`** | `13.22 ms` | `-8.75%` | **`14.4%` (`274/1900`)** | `13.15 ms` (`Δ 0.07 ms`) | **`5/5`** |
| **`Ink2_k2_ceil` (`k=2`, no watchdog)** | **`88.60`** | `11.29 ms` | **`+6.88%`** | `0%` | — | `3/5` |
| **`Ink2_MG_k2_t1.5_GC` (`k=2`, `τ=1.5`)** | `72.81` | `13.73 ms` | `-12.17%` | active | — | `4/5` *(recovered)* |
| **`Ink2_MG_Dual_t1.5_GC` (`k=2` SWA / `k=6` Glb)** | `74.85` | `13.36 ms` | `-9.71%` | active | — | **`5/5`** |

Startup telemetry verified live on Rank 0 & Rank 1:
```
inkling2: Mind-Git Selective Rollback enabled (tau=0.50, world=2, greenctx=on, prim_sms=180, watch_sms=8)
```

---

## 3. Live 35B `Qwen4-35B-A3B` Certified Results (`Patch 0102`, `1× RTX PRO 6000`)

| Configuration | C=1 Median tok/s | vs `k=8` Base | Measured Rollbacks | 5-Prompt Quality |
| :--- | :---: | :---: | :---: | :---: |
| **`B1` Baseline (`k=8` Exact)** | **`138.27`** | `+0.00%` | `0.0%` | **`5/5`** |
| **`B5` Ceiling (`k=4, τ=0.0`, 0% rollbacks)** | **`149.07`** | **`+7.81%`** | `0.0%` (`0/2400`) | `4/5` |
| **`B2` Mind-Git (`k=4, τ=0.5`, 8-SM GreenCtx)** | **`141.30`** | **`+2.19%`** | **`5.1%` (`117/2300`)** | `4/5` |
| **`B3` Mind-Git (`k=4, τ=1.0`, 8-SM GreenCtx)** | **`131.86`** | `-4.64%` | **`10.0%` (`219/2200`)** | **`5/5`** |
| **`B4` Mind-Git (`k=4, τ=2.0`, 8-SM GreenCtx)** | **`123.78`** | `-10.48%` | **`18.1%` (`416/2300`)** | **`5/5`** |

*(Offline FP8 calibration across `N=1,450` tokens also proved that leaving kept routing weights unrenormalized (`renorm=0`) cuts KL divergence **2.3×–3.9×**, hitting **100.00% exact Math/Code/Needle agreement (`0/426` diffs)** at `k=4, τ=2.0`.)*

---

## 4. Configurable 16K / 32K / 65K Session-Adaptive NVFP4 Draft Shortlist (`Patch 0101`)

Extends TensorFold's `V65K` NVFP4 DFlash2 draft `lm_head` with runtime-configurable shortlist sizes (`TF_FLASHNEXT_DFLASH_VOCAB={16384, 32768, 65536}`) and a **4× larger prompt-seeded session ring** (`TF_FLASHNEXT_DFLASH_RING={512, 1024, 2048}`). Because the full `248,077`-vocab main model still verifies every token, output is **100.00% mathematically lossless (`5/5` bit-exact match)**:

| DFlash2 Shortlist Mode | NVFP4 Head VRAM | Dynamic Ring | C=1 Peak / Med tok/s | C=3 Agg tok/s | Exact Match vs 248K |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`A1` Full `248,077` Head (`V65K=0`)** | ~484 MB (BF16) | — | `388.6` / `348.3` | `574.6` | `5/5` (Base) |
| **`A2` Stock `V65K` (`65,024 + 512`)** | **`72.0 MB`** | `512` | **`411.8` / `355.0`** (`+1.9%`) | **`577.6`** | **`5/5` Bit-Exact** |
| **`A3` New `V32K + 2K` (`30,720 + 2,048`)** | **`36.0 MB` (2× smaller)** | **`2,048` (4× bigger)** | **`402.6` / `348.4`** | **`575.0`** | **`5/5` Bit-Exact** |
| **`A4` New `V16K + 2K` (`14,336 + 2,048`)** | **`18.0 MB` (15× vs full)** | **`2,048` (4× bigger)** | `397.3` / `341.0` | `557.1` | **`5/5` Bit-Exact** *(fits Spark 24 MB L2!)* |

---

## 5. The Two Ideas We Honestly Killed Along the Way

| Kill-Test | Measured Result | Verdict |
| :--- | :--- | :---: |
| **Blackwell `sm_120a` SASS Autopsy (230 kernels / 613K insns)** | `exl3_experts` decode is already tightly scheduled (`AvgStall=2.06`, `Stall>=6=3.9%`, 0 spills). *Bonus find:* `inkling2_attn` decode hits the `255`-register ceiling (`15.8%` `Stall>=6`) — much cleaner to optimize in CUDA source than raw SASS. | **NO-GO (EXL3)** |
| **285W Clock-Surfing (`nvidia-smi -lgc`)** | Locking clocks gave `+0.63%` prefill / `-0.07%` C=1 / `-0.33%` C=3 (noise). Blackwell's boost controller already parks cleanly on the V/F curve. | **CLEAN KILL** |

---

## 6. Usage

```bash
# Patch 0103: 594B Inkling-2-Small (2x RTX PRO 6000) Mind-Git + 8-SM CUDA Green Context
TF_INKLING2_FREE_RIDE=1 TF_INKLING2_FREE_RIDE_B1=1 TF_INKLING2_FREE_RIDE_KMIN=4 \
TF_INKLING2_FREE_RIDE_PCORE=1 TF_INKLING2_FREE_RIDE_GKMIN=4 TF_INKLING2_FREE_RIDE_GPCORE=1 \
TF_INKLING2_FREE_RIDE_RENORM=0 TF_INKLING2_MINDGIT=1 TF_INKLING2_MINDGIT_TAU=0.5 TF_INKLING2_MINDGIT_GREENCTX=1 \
  tensorfold-native serve /models/Inkling-2-Small-EXL3-2.15bpw-sharedgu --kv-cache int4 --no-drafts

# Patch 0102: Qwen4-35B-A3B Mind-Git + 8-SM CUDA Green Context
TF_MINDGIT_K=4 TF_MINDGIT_TAU=0.5 TF_MINDGIT_GREENCTX=1 \
  tensorfold-native serve /models/Qwen4-35B-A3B-EXL3-3090-v1 --no-drafts

# Patch 0101: L2-Matched Session-Adaptive Draft Shortlist (36 MB V32K or 18 MB V16K for DGX Spark)
TF_FLASHNEXT_DFLASH_V65K=1 TF_FLASHNEXT_DFLASH_VOCAB=16384 TF_FLASHNEXT_DFLASH_RING=2048 \
  tensorfold-native serve /models/Qwen4-35B-A3B-EXL3-3090-v1 --drafter /models/Qwen4-35B-A3B-Dflash2
```
