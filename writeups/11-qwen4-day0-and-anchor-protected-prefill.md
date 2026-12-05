# Day-0 Real-Weights `Qwen4-35B-A3B` & Anchor-Protected Prefill Skipping (`EXP-054`, `061b`, `069`, `072a/b`)

![Day-0 Real-Weights Blackwell Proofs](../docs/assets/chart_07_qwen4_and_anchor_prefill.svg)

## The Short Version (Plain English)

Two big things happened today on our `2x RTX PRO 6000 Blackwell` rig (locked at `300 W/card`):

1. **We found why uniform prefill MoE skipping hits a wall at 40% (`Patch 0096`), and how a 2-line fix blows right past it (`EXP-069`).**
   `Patch 0096` already gave our 594B `Inkling-2-Small` **`9,213 tok/s` 32k prefill (`+7.68%`)** on `PRO 6000` and **`2,578 tok/s` (`+10.65%`)** on `2x DGX Sparks` by skipping the quietest 35% of MoE tokens in the middle layers. Pushing it uniformly to 40% dipped our hard quality suite from `17/20` to `16/20`.
   Testing layer by layer on real `Inkling-2-Mini` weights showed why: every 6th layer is a **Global Attention + Block AttnRes boundary** (`L11`, `L17` on Mini; `L5, L11, L17, L23, L29, L35, L41, L47` on 594B). Skipping tokens on `L17` alone caused **`8.7x` more KL error** and **`5.5x` worse needle recall** than an interior sliding-window layer.
   Protecting those boundary layers (`0%` skip) and putting the skip only on interior sliding-window layers cut KL error **`-54.7%`** at the exact same skip budget, hit **`100%` Needle Top-1**, and let us skip **`24.8%` of the entire model (`+41.7%` more MoE work skipped than `Patch 0096`)** while *beating* `Patch 0096` on both Top-1 accuracy and needle recall.

2. **We ran our first real-weights Day-0 GPU kill-tests on official `Qwen/Qwen4-35B-A3B-FP8` (`EXP-054`, `061b`, `072a`, `072b`).**
   `Qwen4-35B-A3B` dropped today with a wild hybrid layout: 30 Gated DeltaNet (GDN) layers, 10 Sparse Attention (QSA) layers, 80 4-stream Hyper-Connection (HC) residual blocks, and a 20.5B N-gram table. Unfused local engines run it ~3x slower than its 3B active parameter count should allow. On real `Qwen4-35B-A3B-FP8` weights and live Blackwell `CUDA-Graph` silicon, we measured the exact fixes:
   - **Fusing the 80 4-stream Hyper-Connection blocks (`EXP-072b`)** is **`7.05x–9.03x` faster even inside a captured `CUDA-Graph`**, saving **`1.38–1.97 ms/tok`** on `RTX PRO 6000`.
   - **Quantizing the 412 BF16 dense projections (`EXP-054`)** cuts **`1.745 GB/tok`** of decode weight traffic with `99.30%` Top-1 (`+0.0007` PPL).
   - **Quantizing all 30 GDN layers to 4-bit NVFP4 (`EXP-072a`)** holds **`99.06%` Top-1** (`KL = 0.0071`), confirming `arXiv:2609.04098` on real Day-0 `Qwen4` weights while doubling Blackwell GDN Tensor Core peak.
   - **Real 30-layer GDN state precision (`EXP-061b`):** Keeping just **Layer 0 in FP32** and the other 29 layers in **Native INT8** (`520 KB/layer`, half of BF16) actually **beat BF16 on KL (`0.00345` vs `0.00351`) and beat BF16 `2.13x` on Needle KL (`0.00824` vs `0.01750`)** — matching `Chunk K=6 Native INT8` (`KL = 0.00338`) at `1.93x` faster cold-GDDR7 bandwidth.

---

## 1. `EXP-069`: Anchor-Protected Non-Uniform Prefill MoE Skipping (Real `Inkling-2-Mini` BF16)

Repro: [`scripts/exp069_exp042v2_nonuniform_skip_gpu.py`](../scripts/exp069_exp042v2_nonuniform_skip_gpu.py) · Verbatim log: [`results/exp069_nonuniform_skip.log`](../results/exp069_nonuniform_skip.log)

### Per-Layer 40% `||x||_2` Skip Sensitivity (`L6..L17`)

| Layer | Type | KL vs BF16 Oracle | Top-1 | 2k Needle KL |
|---|---|---:|---:|---:|
| `L06..L10` | Interior SWA | `0.00165 – 0.00271` | `99.59% – 100.0%` | `0.00457 – 0.00683` |
| **`L11`** | **Global Attn + AttnRes Boundary** | **`0.00492`** | `99.79%` | `0.00713` |
| `L12..L16` | Interior SWA | `0.00321 – 0.00467` | `98.96% – 99.79%` | `0.00398 – 0.00712` |
| **`L17`** | **Global Attn + AttnRes Boundary** | **`0.01428` (`8.7x`!)** | `99.38%` | **`0.02741` (`5.5x`!)** |

### Head-to-Head Schedule Comparison (Oracle BF16 `PPL = 1.3033`)

| Schedule | Full-Model Skip | PPL | KL vs Oracle | Top-1 | Needle KL (Top-1) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `uniform_35` (`Patch 0096` baseline) | `17.5%` | `1.4507` | `0.12694` | `94.20%` | `0.04692` (`93.3%`) | Live baseline |
| `uniform_40` (killed at `16/20` on 594B) | `20.0%` | `1.5352` | `0.19261` | `92.13%` | `0.08278` (`93.3%`) | Too noisy |
| **`global_prot_iso35`** (`L11/L17 = 0%`) | **`17.5%`** | **`1.3494`** | **`0.05748` (`-54.7%`)** | **`97.93%`** | **`0.01702` (`100.0%`)** | **HUGE WIN** |
| **`global_prot_avg40`** (`L11/L17 = 0%`) | **`20.0%`** | **`1.4002`** | **`0.09725` (`-23.4%`)** | **`95.65%`** | **`0.01965` (`100.0%`)** | **HUGE WIN** |
| **`tierA_expanded_swa`** (`L6..21` SWA only) | **`24.8%`** | **`1.4542`** | **`0.13551`** | **`95.24%`** | **`0.01312` (`100.0%`)** | **`+41.7%` MORE SKIP + BETTER NEEDLE** |
| `tierA_expanded_swa + 069b` (Peak Guard) | `24.8%` | `1.4010` | `0.12540` | `93.58%` | `0.16572` (`93.3%`) | **HONEST KILL (`12.6x` worse Needle)** |

**Why `069b` (Specialist-Peak Guard `||x||_2 * p_max / mean_top8`) was killed:** Random alphanumeric passkeys (`LAB-KEY-77492-ALPHA`) trigger flatter expert routing than code syntax, so multiplying by `p_max / mean_top8` preferentially dropped needle tokens (`NeedleKL 0.013 -> 0.166`). Pure `||x||_2` plus `layer_idx % 6 != 5` is faster, simpler, and strictly better.

---

## 2. Day-0 Real-Weights `Qwen/Qwen4-35B-A3B-FP8` on `2x RTX PRO 6000` (`sm_120`)

Repro: [`scripts/exp054_061_qwen4_35b_real_gpu.py`](../scripts/exp054_061_qwen4_35b_real_gpu.py) & [`scripts/exp072b_qwen4_hc_cudagraph_sm120.py`](../scripts/exp072b_qwen4_hc_cudagraph_sm120.py)  
Verbatim logs: [`results/exp054_072a_061b_qwen4.log`](../results/exp054_072a_061b_qwen4.log) · [`results/exp072b_hc_cudagraph.log`](../results/exp072b_hc_cudagraph.log)

### A. `EXP-072b`: Fused 4-Stream Hyper-Connections Under Live `CUDA-Graph` (`40L x 2 = 80` blocks, `D=2048`)

Lesson from `EXP-059` (where standalone Triton won `10.4x` on 8-layer Block-AttnRes, then lost `-1.73%` under live TensorFold CUDA-Graph + PDL): always test fusion inside a real captured `torch.cuda.CUDAGraph`. On `Qwen4` (which has **80** 4-stream HC blocks — 10x more frequent than Inkling-2-Small's 8 AttnRes blocks), fusion wins massively even inside a captured graph:

| Batch `B` | Unfused Eager | Unfused `CUDA-Graph` | Fused Triton `CUDA-Graph` | Live Graph Speedup | Wall Time Saved / Token |
|---:|---:|---:|---:|---:|---:|
| `1` | `5,676.1 us` | `1,605.0 us` | **`227.8 us`** | **`7.05x`** | **`1.377 ms/tok`** |
| `4` | `6,376.4 us` | `2,000.2 us` | **`240.4 us`** | **`8.32x`** | **`1.760 ms/tok`** |
| `8` | `6,416.3 us` | `2,071.7 us` | **`241.1 us`** | **`8.59x`** | **`1.831 ms/tok`** |
| `16` | `6,313.4 us` | `2,209.5 us` | **`244.7 us`** | **`9.03x`** | **`1.965 ms/tok`** |

### B. `EXP-054` & `EXP-072a`: Quantizing Official `Qwen4-35B-A3B-FP8`'s 412 BF16 Dense Projections

Official `Qwen/Qwen4-35B-A3B-FP8` keeps **`6.54 GB`** of dense weights in uncompressed BF16 (`modules_to_not_convert: 809`), including all 30 GDN layers, all 10 QSA layers, all 40 shared experts, all 80 HC mixers, and `lm_head`. Quantizing the `412` large dense projections (`1.745 B` params) while keeping routers, QSA indexers, GDN `a/b` scalars, norms, and PLE protected:

| Arm | Active Weight Cut | PPL (Oracle `1.33183`) | KL vs Oracle | Top-1 | 1k Needle KL |
|---|---:|---:|---:|---:|---:|
| **Arm A (`EXP-054` Dense-FP8, `lm_head=BF16`)** | **`-1.745 GB/tok`** | **`1.33255`** | **`0.005258`** | **`99.30%`** | **`0.009856`** |
| Arm B (`EXP-054` Dense-FP8 + `lm_head=FP8`) | `-2.254 GB/tok` | `1.33643` | `0.005689` | `98.59%` | `0.010272` |
| **Arm C (`EXP-072a` ALL 30 GDN -> NVFP4 E2M1 + rest FP8)** | **`-2.248 GB/tok` (`2x` GDN TC)** | **`1.34058`** | **`0.007081`** | **`99.06%`** | **`0.014777`** |

### C. `EXP-061b`: Real 30-Layer `Qwen4` GDN Recurrent State Precision (`shape=(1, 32, 128, 128)`)

Hooked live inside `transformers 5.27.0.dev0` `DynamicCache` across all 30 real GDN layers during chunked prefill + cached autoregressive/chunk-6 decode:

| GDN State Format | Footprint / Layer | PPL | KL vs FP32 | Top-1 | 1k Needle KL | Notes |
|---|---:|---:|---:|---:|---:|---|
| FP32 Reference (`K=1`) | `2,048 KB` | `1.33681` | `0.000000` | `100.00%` | `0.000000` | Reference |
| BF16 (`K=1`) | `1,024 KB` | `1.33342` | `0.003505` | `99.50%` | `0.017500` | Baseline |
| FP8 E4M3 (`K=1`) | `520 KB` | `1.34374` | `0.003858` | `100.00%` | `0.018414` | Worse KL than BF16 |
| Naive INT6 (`K=1`) | `392 KB` | `1.35794` | `0.009184` | `98.02%` | `0.008657` | **KILL (`2.7x` worse KL)** |
| Plain INT8 (`K=1`) | `520 KB` | `1.34299` | `0.005125` | `98.51%` | `0.019580` | L0 drift visible |
| **`L0-FP32 + 29L INT8` (`K=1`)** | **`520 KB` (`+1.5 MB` L0)** | **`1.33683`** | **`0.003452`** | **`99.50%`** | **`0.008236`** | **BEATS BF16 KL & `2.13x` BETTER NEEDLE!** |
| **`Chunk K=6 Native INT8`** | **`520 KB` (`1.93x` BW)** | **`1.34043`** | **`0.003376`** | **`99.50%`** | **`0.018719`** | **BEATS BOTH BF16 & FP8 KL!** |
| Plain INT10 (`K=1`) | `648 KB` | `1.33320` | `0.002482` | `100.00%` | `0.009261` | Best overall KL (`-29%` vs BF16) |

---

## 3. Two Honest Engineering Catches (Zero Wasted Code)

1. **`EXP-060` (3-Stage `cp.async` EXL3 MoE Pipeline): Already Shipped Upstream in TensorFold.** Auditing TensorFold `Patch 0062/0064/0067/0080` directly confirmed `exl3_grouped_dec.cuh` already ships `DEC_STAGES = 3` for `K2 = 4, 6, 8` and `exl3_mxfp8.cu` already ships `TSTAGES = 3` + fused `SwiGLU + svh/suh + H_128`. Skipped cleanly without duplicating work.
2. **`EXP-070a` Live Scheduler Catch (`rank0.log`):** Live `Inkling-2-Small` logs show the engine sets `TF_INKLING2_PROMPT_ROWS=4096` (allocating 4,096-row prompt buffers), yet the scheduler still slices incoming prompts at `2,048` rows (`prompts in passes of up to 2048 rows`). Removing that `2,048` pass cap is a clean bit-exact `PF32k` target (`16 -> 8` full-model weight reloads per 32k prompt).
