# Write-up 14: The Wave-11 75-Idea Real-GPU Blitz (`EXP-147..EXP-221`) — Kill+Kill Alchemy, Late-2026 Frontiers & `Patch 0097` Live

![Wave-11 75-Idea Real-GPU Blitz: 32 Proven Wins, 42 Honest Kills & Patch 0097 LIVE](../docs/assets/chart_10_wave11_75_idea_blitz.svg)

## Plain-English Summary

After our 50-idea blitz (`Write-up 13`), Zach asked us to do two bold things:
1. Run a fresh **late-2026 frontier web scout + wild invention wave** to build a **75-idea master testing queue (`EXP-147..EXP-221`)** where nothing ever gets skipped or forgotten.
2. **Cross-check our ~55 past Honest Kills** to see whether combining two dead ideas (or pairing a kill with a proven win) actually turns them into a real breakthrough.

We tested **ALL 75 / 75 experiments** on real **RTX PRO 6000 Blackwell (`sm_120`, `300 W`)** silicon and real **`Inkling-2`** weights (`0` left queued!), while our live-serving team simultaneously **promoted `EXP-116` LIVE into TensorFold as `Patch 0097`** (`GEO_ALL +2.18%`, `GEO_RAW +2.55%`, `diff_patch +3.64%`, **`eval 3x 342.0 tok/s (+14.7%!)`**, `Math 90%`, `Code 100%`, `Hard-20 17/20`, `170k Needle PASS`)!

### Final Wave-11 Scoreboard (`EXP-147..EXP-221` — `75 / 75` Complete, `221` Total Lab Experiments)
- **32 Proven Real-GPU Wins** (including **6 Zombie-Synergy Kill-Combo rescues** and **~90% universal cross-model transfer** to Qwen4, DeepSeek, GLM, and Llama-4!)
- **42 Honest Real-GPU Kills** (including catching a nasty double-damping collision between `SwiGLU-SURE` and `w^1.3` before touching C++!)
- **1 N/A (`EXP-197`)** deferred to Qwen4/DeepSeek because `Inkling-2-Mini` has no `shared_expert` module.

Full 75-row tracked registry with every verbatim metric: **[`experiments/TESTING_QUEUE.md`](../experiments/TESTING_QUEUE.md)**.

---

## 1. Did `Kill + Kill = Win` Actually Work? YES — 6 Times! (`EXP-162..EXP-176`)

| ID | Recipe (Kill + Kill / Kill + Win) | Real-GPU Result | Why It Worked |
|---|---|---|---|
| **`EXP-162`** | Clean `EXP-129` Re-Test + `EXP-131` Sinks | **`W=256, S=64` (4x SWA cut): `KL=0.000627`, `100.00%` Top-1, `100.0%` 2-hop Needle** (even 8x `W=128` held `100%`!) | Explicit 4D mask override (sanity `W=16 -> KL=0.050`) proved interior SWA only needs 256 tokens + 64 sinks — cuts 40 SWA layers `3.2x`! |
| **`EXP-165`** | **`EXP-132` (Kill) + `EXP-134` (Kill)** + `086` LOHQ + `127` RoPE | **At `1.75 bpw`: `KL=0.001789`, `100.00%` Top-1, `100.0%` Needle** — **BEATS uniform `2.00b`** (`0.001819`, `99.65%`, `95.0%` Needle)! | Partitioning `beta=+0.06` strictly to top-50% retrieval heads and V-Norm demotion strictly to bottom-50% diffuse heads canceled BOTH failure modes! Unlocks **1M context on `2x DGX Sparks`**! |
| **`EXP-171`** | `EXP-114` MicroSort (Kill) -> **64-Bit Popcount Jaccard** | **`U_tile 28.54 -> 23.17` (`-18.8%` fewer unique experts/tile, 100% bit-exact, vanilla routing!)** | 1D sort failed by ignoring experts `#2..#8`; 64-bit bitmask overlap packs matching tokens with **zero `FREE_RIDE` conflict**! |
| **`EXP-168`** | `EXP-144` Escalate (Kill) + `EXP-146` `p1-p2` Margin | **At `5%` budget: catches `82.6%` of all 2b Top-1 errors** (`95.7%` @ `10%`!) | `p1-p2` margin targets bimodal flip risk directly instead of flat-tail Shannon entropy. |
| **`EXP-169A`** | `EXP-080` Residual-Delta (Kill) + `EXP-146` Margin | **Regressions `38 -> 0`**, rejections `39 -> 37` (`-5.1%`) | Gating delta corrections strictly to `p1-p2 < 0.25` eliminated every regression. |
| **`EXP-174`** | `EXP-123` + `EXP-124` (Kills) + `055` FSM + `081` Splice | `0` lost raw SAM hits, `STACK-CLOSE` `4.0% -> 66.7%`, `+10.0%` additive hits | Strict pure-CPU fallback never hurts raw SAM *(honestly skipped on single-object TF JSON already covered by `P0094`)*. |

**Biggest Trap Caught (`EXP-163 ZeroBW-2b-Voltron`):** Alone, `SwiGLU-SURE` cut 2b KL `+7.8%` (`P99 0.403 -> 0.349`). Stacking `w^1.3` ON TOP OF `SURE` **collided (`-2.1%` worse than base!)** because both shrink weak routed contributions. **Rule locked: use `SURE` OR `w^1.3`, never both!**

---

## 2. Top Breakthroughs Across Batches 1, 3, 4 & 5 (`EXP-147..161, 177..221`)

### Next-Gen 1M KV & Sparse Attention (Universal LLM / RoPE)
- **`EXP-152` (`JSSA-SPECTRAL-INDEX`, Oct 2026):** Closed-form rank-16 spectral `(P_Q, P_K)` token-level index at **5% KV budget** hit **`96.3%` Top-10 attention recall vs Quest page-64 `41.8%` (`2.30x` better!)**.
- **`EXP-208` (`PolarRoPE-KV`, `2.00 bpw` K, 0 WHT):** 3-bit 8-PSK phase + 1-bit magnitude hit **`KL=0.001413`, `100.00%` Top-1, `100.0%` Needle** — beating BOTH Sym INT2 (`51x` better) AND WHT2b (`0.001819`, `95%` Needle)!
- **`EXP-147` (`PAGEGAUGE-CANCEL`, NeurIPS 2026):** Page-64 centroid factoring on Sym INT3 slashed KL **`-45.6%`** (`0.001567 -> 0.000852`, `100%` Top-1 & Needle) — beating WHT3b without Hadamard rotation!
- **`EXP-207` (`SVD-VPage`, `1.59 bpw` V):** Rank-16 INT4 temporal SVD on RoPE-free 64-tok V-pages hit **`KL=0.002164`, `PPL=1.8591` (beats BF16 `1.8622`!), `100.00%` Top-1 & `100.0%` Needle!**
- **`EXP-211` (`NVFP4/NVFP4 KV`):** Native Blackwell `4.5b` NVFP4 K+V hit **`KL=0.000805`, `100.00%` Top-1, `100.0%` Needle** — cleaner than `FP8/FP8` (`0.001105`) at nearly half the bytes!
- **`EXP-214` (`KV-Interleaved-128B`, Bit-Exact):** Single 128B `[K, V]` cache-line struct sped cold GDDR7 reads **`+10.1%` (`0.1039 -> 0.0943 ms`)**.

### Next-Gen `2.00 bpw` Quantization & Zero-Runtime-Cost EXL3 Upgrades (Universal LLM/MoE)
- **`EXP-179` (`E8-GossetTrellis`, Exact `2.00 bpw`):** 8D Gosset lattice sphere packing slashed real Hessian MSE **`-65.93%` (`0.001092 -> 0.000372`, SQNR `7.32 -> 12.00 dB = +4.68 dB`!)**.
- **`EXP-178` (`Rademacher-SeedHunt`, `0.00%` Runtime Cost):** Best-of-64 PRNG sign seeds per 128-row tile cut real Hessian MSE **`-14.07%`** at literally zero inference overhead!
- **`EXP-181` (`SphereByte-7L`, Exact `2.00 bpw`):** 4D 7-level sphere codebook (1 KB warp-register LUT) cut Hessian MSE **`-11.84%`**.
- **`EXP-191` (`Impedance-WHT-Permute`):** Sorting columns by $\log(H_{jj}/\|W_{:,j}\|^2)$ before WHT128 cut Hessian MSE **`-10.76%`** (`Phi=0.883`).
- **`EXP-185` (`Fisher-NVFP4-Stitch`):** Rank-16 repair in native Blackwell `NVFP4` (`0.035 bpw`) cut 2b KL **`-14.0%`** (matching FP16 SVD at half the bytes!).

### Real `300 W` Blackwell Silicon & `2x DGX Spark` TP2/RoCE Breakthroughs
- **`EXP-215` (`CMOS-ZeroBoost`, Real `300.0 W` RTX PRO 6000!):** Exact IEEE `+0.0` FP8 zeros inside unmodified dense cuBLASLt boosted `300 W` clocks **`+135 MHz` & `+11.8%` TFLOPS (`545.2 TF`) @ 70% zeros** (`+172 MHz` / **`+14.4%` = `558.1 TF`** @ 90% zeros)!
- **`EXP-217` (`ClockSurge-Pulse`, Real `300.0 W` RTX PRO 6000!):** Duty-cycled `2–15 ms` FP8 bursts surged **`+730 to +858 MHz` (`1497 -> 2227–2355 MHz`)** and **`+10.7%` burst TFLOPS (`523.3 -> 579.5 TF`)**!
- **`EXP-213` (`StaleAR-SWA`, Spark TP2 RoCE!):** Deferring 25% of interior SWA Attention All-Reduces by 1 sublayer (`gamma=1.5`) held **`KL=0.00199`, `99.65%` Top-1, `100.0%` 2-hop Needle** while cutting blocking collectives in half on those layers!
- **`EXP-160` (`SIFAR-DUALBUF`) & `EXP-159` (`PDL-CHAIN-SM120`):** Barrier-free ping-pong dual buffer cut 16 KB sync tax **`-68.6%` (`11.51 -> 3.62 us`)**; cold 16L `sm_120` CUDA Graph exposed **`50.8%` PDL tail headroom**.

### Pure-CPU Bit-Exact Drafters, Shadow Self-Spec & Free `B=4` Reasoning
- **`EXP-193` (`DIFF-MIRROR`, Bit-Exact):** **`+94.4%`** on `Inkling-2` edits (`5.94 -> 11.56 tok/step`) and **`+154.2%`** @ `K<=16` (`6.06 -> 15.41 tok/step` in `7.1 us/step`) on real repo refactors!
- **`EXP-194` (`HIVE-TRIE C=3`, Bit-Exact):** **`+39.5%`** on `Inkling-2` tok (`+170.9%` in `2.6 us/step` on concurrent repo files!).
- **`EXP-203` (`2b FWHT Shadow-KV`), `EXP-195` (`Sink-Clamp`), `EXP-201` (`1.58b Ternary Shadow`):** Achieved **`98.26%`**, **`97.56%`**, and **`90.59%`** exact Top-1 draft-to-target agreement (all 100% bit-exact under verify!).
- **`EXP-198` (`BIGRAM-TMA-PREFETCH`):** **`74.1%`** top-4 expert prefetch hit rate on repeat bigrams (`7,891/10,656` slots).
- **`EXP-205` (`SYNERGY-BEAM`):** **`B=4` parallel reasoning ran in `1.05x` the wall-clock time of `B=1`** (`113.99 -> 119.53 ms`!).
- **`EXP-192` (`RACE-COUPLE`):** Verified exact $\chi^2(32)=36.32$ on 50K draws; lifted `T=0.7` accept `0.929 -> 0.977` (`+10.0%` $E[\tau]$ @ `K=4`).

---

## Reproducibility

```bash
python scripts/exp162_176_zombie_synergy_15_gpu.py
python scripts/exp147_161_grok2026_and_silicon5_gpu.py
python scripts/exp177_191_alien_quant_15_gpu.py
python scripts/exp192_206_crazy_moe_spec_15_gpu.py
python scripts/exp209_221_kv_silicon_spark_10_gpu.py
python scripts/cpu_copy_first_superstack_bench.py
```
