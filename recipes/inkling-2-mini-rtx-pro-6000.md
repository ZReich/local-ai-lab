# Recipe: Inkling-2-Mini (C4 NVFP4) on RTX PRO 6000 Blackwell (300 W Cap)

This recipe documents our 100% bit-exact speed climb for `Inkling-2-Mini` (C4 NVFP4) on NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 300 W cap) with a **1M-token FP8 KV context window**.

All five kept wins below are verified bit-exact (`6/6` + `1k-pad` `exact.py PASS`) and open upstream:
- **Upstream PR #1 (Patch 0051 — `sm_120` Cost Tables):** [MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold#1](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/1)
- **Upstream PR #2 (Patches 0052 + 0053 — `cp.async` + Templated Loop/Mix Fusion):** [MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold#2](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/2)

---

## Verified Numbers (100% Bit-Exact)

- **Single RTX PRO 6000 (`PARALLEL=3`, 1M FP8 KV):**
  - **1x Code Stream (`C1`):** `332.2 tok/s`
  - **2x Code Batch (`C2`):** `616.7 tok/s`
  - **3x Code Batch (`C3`):** `768.8 tok/s`
  - **16k Prompt Prefill (`PF16k`):** `20,940 tok/s`
  - **64k Cached Decode:** `155.6 tok/s`
- **Dual RTX PRO 6000 (2x Independent 1M Pools with Prefix-Affinity Routing):** `1,028.6+ tok/s` aggregate throughput
- **Exactness & Long-Context Proof:**
  - `6/6` + `1k-pad` `exact.py` bit-exact PASS
  - **200k Needle-in-a-Haystack @ 60% depth:** PASS

---

## What We Kept (5 Verified Wins)

| # | Optimization | Measured Gain | Plain-English Reason It Worked |
| :---: | :--- | :---: | :--- |
| 1 | **Patch 0051 (`sm_120` Cost Tables)** | **+2.6% to +26.4%** | Beat the default v3.5 schedule on **18/18 workloads** and fixed a GB10-tuned EMA collapse when running on Blackwell `sm_120`. |
| 2 | **`GLOBAL_ZCAP=128` (1M Context)** | **+1.2% to +1.6%** | Cut 896 empty global-attention z-blocks at 1M context (`C3 730 -> 739`, 64k decode `154.5 -> 155.6 tok/s`). |
| 3 | **`DFLASH2_CHANCES_SHARED=1`** | **+0.9% to +3.7%** | Calibrated per-draft probabilities pay off cleanly on shared verification rounds once paired with `sm_120` cost tables. |
| 4 | **Patch 0052 (`cp.async D=2 + wg=256`)** | **+1.1% GEO · -7.3% MoE** | Halved NVFP4 static shared memory (`34 -> 17 KiB`, hitting 5 CTAs/SM); cut `softcap` by `-7.3%` and `down` by `-5.8%`. |
| 5 | **Patch 0053 (Templated Loop/Mix Fusion)** | **+2.1% GEO · +5.3% C2 · +2.3% PF** | Templated `loopMixRowImpl<NQ>` (9 passes -> 2) and register-cached `mixRowsImpl<NQ>` with 0 B register spills. |

We also tested and **reverted 4 other candidates** that did not clear our strict A-B-B-A + bit-exact gate — including closing a global TensorFold PR cleanly after receipt testing caught a `-7.2%` regression on narrow `Qwen3.6` MoE layers. Speedups only stay if they are honest and reproducible.
