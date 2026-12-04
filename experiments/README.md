# Experiment Archive & Verification Index

This is the complete index of experiments, silicon microbenchmarks, self-tested prototypes, honest kill-tests, and physics models run in **Local AI Lab** across `2x NVIDIA RTX PRO 6000 Blackwell Max-Q (300 W/card, sm_120)` and `2x NVIDIA DGX Spark GB10 (sm_121)`.

We keep the main [README.md](../README.md) focused on production recipes, Quick Start commands, and top-level findings, while every individual `EXP-xxx` proof, log, and script lives right here.

> Prefer filtering interactively? Open the live dashboard at **[zreich.github.io/local-ai-lab](https://zreich.github.io/local-ai-lab/)** and click **Lab Experiments** (with **Plain English / Engineer Mode** toggle).

---

## 1. Shipped into Live Serving Patches (`Inkling-2-Small` & `Inkling-2-Mini`)

| ID | What We Built | Verified Result | Code / Patch / Write-up |
|---|---|---|---|
| **`Patch 0051–0053`** | `sm_120` verify/hold cost tables, `cp.async D=2`, `wide_graph_cap=256`, templated loop/mix fusion | `768.8 tok/s` 1-GPU C3 (`1,028.6+` 2-GPU), `20,940` PF16k, **100% bit-exact** (`6/6 + 1k-pad`) | [Inkling-2-Mini Recipe](../recipes/inkling-2-mini-rtx-pro-6000.md) · [Mia PR #1](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/1) · [PR #2](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/2) |
| **`Patch 0087–0089`** | Q4 DSpark `reduced()` OOB fix, `TF_KPROF` profiler, `mix_cl_rows=32` on `>=96`-SM GPUs | Eliminated GDDR7 OOB crash + 3x mix cliff (`+11.2%` `C3`), **100% bit-exact**, `0 B` spills | [patches/README.md](../patches/README.md) · [Dual-Cluster Report](../writeups/dual_cluster_speed_climb_report.md) |
| **`Patch 0090 + 0092`** | Direct PCIe Gen5 CUDA IPC BAR1 P2P (`TF_P2P=1`) + Hardware DMA prefill (`TF_P2P_DMA=1`) | **`114.4 GB/s` bidir P2P** (92.3% SOL), prefill P2P cut **13.6x** (`609 -> 44.8 ms`), **100% bit-exact** | [patches/0090](../patches/0090-cuda-p2p-ipc-allreduce-bf16.patch) · [patches/0092](../patches/0092-cuda-p2p-dma-prefill-overlap.patch) |
| **`Patch 0093`** | Static MXFP8 dense weight cache (`TF_INKLING2_MXFP8_CACHE=1`) | Eliminates 1,156 conversions/prefill (`+1.08%–1.52%` on `sm_120`, `+4.0%` `PF16k` Sparks), **100% bit-exact** | [patches/0093](../patches/0093-inkling2-small-mxfp8-weight-cache.patch) |
| **`EXP-030` (`Patch 0091`)** | Unrescaled Free-Ride-MoE (`RENORM=0`, `k2/p75`) | Rescued `Math 90% / Code 100% / 135k Needle PASS`; `414.6` `C3` (`sm_120`), `+45.8%` `DEC_GEO` (Sparks) | [Write-up 02](../writeups/02-freeride-decoupled-k2.md) · [Script](../scripts/exp030_freeride_k1k2_rscale.py) · [Log](../results/exp030_inkling2_mini.log) |
| **`EXP-031` (`Patch 0094`)** | `JSON-DUAL-SAM16` coding-agent suffix drafter (`window_rows=16`, dual raw + JSON index) | **`+51.0%` JSON (`525–565 tok/s` 1x)** & **`+69.2%` refactor** (`sm_120`); **`106.4 tok/s`** Sparks (**9/9 & 8/8 SHA-256**) | [Write-up 03](../writeups/03-json-suffix-and-draft-head.md) · [Script](../scripts/exp031_032_json_sam16_and_shortlist.py) · [JSON](../results/exp031_032_rust_tok_results.json) |
| **`EXP-009` (`Patch 0095-v2`)** | 2.25-bit Sink-Protected Page-0 Anchor-WHT Global KV (causality-fixed) | Freed **`-4.48 GiB`** (`1M` ctx, `PF32k 8,660`, `135k` PASS) on `sm_120`; **doubled `2x Sparks` `262K -> 512K`** (`101.7` `C3`) | [patches/0095-v2](../patches/0095-inkling2-small-kv-anchor2.patch) · [Dual-Cluster Report](../writeups/dual_cluster_speed_climb_report.md) |

---

## 2. Proven Real-Hardware & Real-Weights GPU Experiments

| ID | Idea | Hardware / Model | Key Measured Result | Artifacts |
|---|---|---|---|---|
| **`EXP-061`** | `80 KiB` Chunk-WY GDN prefill + 30L cold-L2 Native INT8 decode | `RTX PRO 6000` (`sm_120` Triton) + 4,096-step GDN sim | Verified `max_smem_optin = 101,376 B`; **`122,453 tok/s`** prefill (`177x–181x`); INT8 **`1.93x` faster** (`1,456 GB/s`), `100%` recall (`2.07x < BF16` error) | [GPU Script](../scripts/exp061_059_046_sm120_silicon_bench.py) · [Log](../results/exp061_059_046_sm120_silicon.log) · [Sim Log](../results/wave7_8_simulations.txt) |
| **`EXP-059`** | Triton fused cached-`inv_rms` Block-AttnRes + PreNorm + 2-GPU PCIe5 P2P | `2x RTX PRO 6000` (`sm_120`) | **`10.1x–10.4x` faster** (`61.8 -> 5.9 us`, `max_diff = 0.00000` at `B=1`, real P2P `8.4 us`) | [GPU Script](../scripts/exp061_059_046_sm120_silicon_bench.py) · [Log](../results/exp061_059_046_sm120_silicon.log) |
| **`EXP-046`** | `c=128+1` MoE weight piggybacking on `sm_120` | `RTX PRO 6000` (`sm_120`) | **`+0` extra experts** (`267/267`) and **`73.8%–76.9%`** decode hidden inside prefill (`+0.135 vs 0.517 ms`) | [GPU Script](../scripts/exp061_059_046_sm120_silicon_bench.py) · [Log](../results/exp061_059_046_sm120_silicon.log) |
| **`EXP-047`** | Live-router causal MoE trim (`theta=0.10`, `N=16 -> 8`) | `Inkling-2-Mini` BF16 + 48L prototype | **`-30.6%` real MoE experts** (`40.0 -> 27.75`), **`100.00%` Top-1**, `max_abs_diff == 0.0` | [Prototype](../scripts/exp047_live_router_trim_prototype.py) · [GPU Script](../scripts/exp047_053_061a_sm120_gpu.py) · [Log](../results/exp047_053_061a_sm120_gpu.log) |
| **`EXP-053`** | Post-RoPE Quest FP8 Min/Max vs mean-pool 1M index | `Inkling-2-Mini` L23 post-RoPE | **`4.0x` needle capture** (`50.0%` vs `12.5%` mean-pool at 10% page budget) | [GPU Script](../scripts/exp047_053_061a_sm120_gpu.py) · [Log](../results/exp047_053_061a_sm120_gpu.log) |
| **`EXP-063`** | `H-Mend` Tail-6/8 FP8 `r=16` Cholesky-SVD EXL3 repair | `Inkling-2-Mini` 2b `WHT128` | **`-21.5%` KL** vs 2b Base (`-14.8%` vs unweighted SVD, `2.6x` stronger); Tail-8 on 594B = `0.26 GiB/GPU` | [GPU Script](../scripts/exp063_038_042_inkling2_mini_gpu.py) · [Log](../results/exp063_038_042_inkling2_mini.log) · [Write-up 09](../writeups/09-blackwell-kernels-and-hmend-repair.md) |
| **`EXP-042-Norm`** | Input `||x||_2` middle-layer MoE prefill skip | `Inkling-2-Mini` BF16 | **`-67% to -70%` KL** vs random at 30%–40% skip (`99.34%–99.51%` Top-1, beats oracle at 40%) | [GPU Script](../scripts/exp063_038_042_inkling2_mini_gpu.py) · [Log](../results/exp063_038_042_inkling2_mini.log) |
| **`EXP-034`** | Two-piece Residual-EXL3 Top-2 gate-mass (`+` real 24L nuance) | `Inkling-2-Mini` BF16 & 24L `exllamav3` | `-35.6% to -43.3%` KL at `2.50` active bpw; 24L check showed single-piece layer-wise wins at `>=2.25 bpw`, keeping `EXP-034` for `2.00b`-locked setups | [Write-up 01](../writeups/01-residual-exl3-topk.md) · [Recipe](../recipes/exp034_residual_exl3_topk.md) · [Script](../scripts/exp034_residual_exl3_topk.py) · [Log](../results/exp034_inkling2_mini.log) |
| **`EXP-032`** | `28K+4K` session-dynamic draft vocabulary shortlist | Real 200K `Inkling-2` Rust BPE | **`-78.0%` overall misses** (`-92.2%` on JSON edits), `70.3 MB/GPU` FP8, **100% bit-exact** | [Write-up 03](../writeups/03-json-suffix-and-draft-head.md) · [Script](../scripts/exp031_032_json_sam16_and_shortlist.py) · [JSON](../results/exp031_032_rust_tok_results.json) |
| **`EXP-023` & `027`** | 2-stream ping-pong P2P & hugepage DDR5 Engram streaming | `2x RTX PRO 6000` + Threadripper 9955WX | `78%–91%` P2P hidden (`+32.6%` BF16 / `+50.2%` FP8); `+1.66%` decode / `+0.04%` PF16k stall (`16c = 2.51x` vs 32t) | [Write-up 05](../writeups/05-sm120-pingpong-and-ddr5-engram.md) · [Log](../results/server1_sm120_microbench_results.txt) |
| **`EXP-022-Arm3`** | `1 MB` Layer-17 `K=4` gated residual damper | `Inkling-2-Mini` BF16 | Trained in **58s**; stabilized 4th loop `PPL 3.192 -> 2.081` (beats stock `K=3` `2.101`) | [Write-up 04](../writeups/04-looped-models-and-honest-kills.md) · [Script](../scripts/exp022_benice_and_k4_damper.py) · [Log](../results/exp022_inkling2_mini.log) |
| **`EXP-065/066` (Live 594B)** | Live 594B endpoint evaluation (`CortexScrub` / `PivotCheck` baseline) | `2x RTX PRO 6000` 594B | Greedy already hit `10/10` math in `25.5s` (proving BoN must be entropy-gated); `EXP-065` cut prompt tokens **`-89.6%`** (`-33.1%` wall-clock) | [Live Eval Script](../scripts/exp065_066_live_594b_eval.py) · [JSON](../results/exp065_066_live_594b.json) |

---

## 3. Ready-Next Self-Tested Prototypes & Upstream PR Blueprints

| ID | Prototype / Blueprint | Status & Self-Test | Target Impact | Files |
|---|---|---|---|---|
| **`EXP-055`** | Pre-Layer-0 incremental JSON FSM speculative pruning | **Self-test PASS** (`500/500` exact rollback, zero distribution shift) | **`+65%` JSON/tool**, **`+25.6%` blended** | [Prototype](../scripts/exp055_prelayer0_fsm_pruner.py) · [Write-up 08](../writeups/08-wave6-dual-rig-and-grammar-pruning.md) |
| **`EXP-058`** | Async dual-role `2x DGX Spark` + `2x PRO 6000` daemon | **Self-test PASS** (`0` stale hits, `7/7` path-traversal blocks) | **`1.85x` agent wall-clock**, **`+9.6 pp` pass@1** | [Prototype](../scripts/exp058_spark_async_prefetch_daemon.py) · [Write-up 08](../writeups/08-wave6-dual-rig-and-grammar-pruning.md) |
| **`EXP-065 / 066`** | `CortexScrub` (DeltaNet + `40 MiB` DDR5 SWA-1024 rewind) + `PivotCheck` | **Self-test PASS** (`0.069s`, `max_abs_diff == 0.0`, fixes 40L SWA overwrite) | Clean dead-end erase + `1.30x` counterfactual verify | [Prototype](../scripts/exp065_cortexscrub_and_pivotcheck.py) · [Write-up 10](../writeups/10-cortexscrub-and-2026-architecture-map.md) |
| **`EXP-060 / 062`** | 3-stage `cp.async` MoE + warp-`H_128` epilogue + 6-bucket graph pool | Red-team verified blueprint (`PR-2` & `PR-3`) | Stacked w/ `EXP-059`: `+15.6% to +24.5%` on live 594B | [Master Blueprints](../recipes/pr-blueprints-and-master-roadmap.md) · [Write-up 09](../writeups/09-blackwell-kernels-and-hmend-repair.md) |
| **`EXP-050 / 054 / 067`** | `Qwen4-35B-A3B` Day-0 stack (`SealKV-3b`, 4-tier Dense-FP8, `DFlash2` KV decouple) | Verified weight census + 4,096-step simulation (`PR-Q1..Q3`) | `1.65x` less decode traffic, `4.39 GiB` 1M slot, Spark unblocked | [Write-up 06](../writeups/06-qwen4-35b-and-hybrid-serving.md) · [Master Blueprints](../recipes/pr-blueprints-and-master-roadmap.md) |

---

## 4. Honest Kill-Tests & Holds (Ideas Tested & Rejected)

| ID | Idea Tested | Hardware / Method | Why It Was Killed or Held | Artifacts |
|---|---|---|---|---|
| **`EXP-014-Ctrl`** | Looped `Qwen3.8-27B` 4-arm ablation | Colab L4 (4-bit) | **HOLD:** `90.1%` of NLL gain came from `T=1` LoRA alone; true loop added only `9.9%` (`+0.0056` nats) at `~2x` compute. | [Write-up 04](../writeups/04-looped-models-and-honest-kills.md) · [Script](../scripts/exp014_qwen38_27b_4arm_control.py) |
| **`EXP-015 / 017 / 018`** | Pass-1 early exit gate, hidden `LoopCD`, static Zipf bit tiers | `Inkling-2-Mini` BF16 | **KILL:** AUROC `0.40–0.53` (coin flip); `-0.0026` nats; Zipf tiers `-161%` worse iso-active MSE (rare experts collapsed). | [Write-up 04](../writeups/04-looped-models-and-honest-kills.md) · [Log](../results/exp015_017_018_inkling2_mini.log) |
| **`EXP-022-KV`** | `BeNice!` Q/O LoRA cross-loop KV tying | `Inkling-2-Mini` BF16 | **KILL (near miss):** Reached KL `0.0459` / `95.04%` top-1, missing strict `<=0.04 / >=96%` bar. | [Write-up 04](../writeups/04-looped-models-and-honest-kills.md) · [Script](../scripts/exp022_benice_and_k4_damper.py) · [Log](../results/exp022_inkling2_mini.log) |
| **`EXP-025`** | `FITQ` 0.97-op unpack vs EXL3 on `sm_120` | `RTX PRO 6000` cold-L2 SASS | **KILL:** Only `1.043x` at `M=4..16` and `1.020x` at `M=64` FP8 Tensor Cores; 188 SMs bury unpack behind GDDR7. | [Write-up 05](../writeups/05-sm120-pingpong-and-ddr5-engram.md) · [Log](../results/server1_sm120_microbench_results.txt) |
| **`EXP-026`** | `UBTree` branching speculative tree on MoE | `Inkling-2-Mini` BF16 | **KILL:** `+16.1%` accept offset by `+20.8%` unique MoE experts = **`-1.74%` net speed**. | [Write-up 04](../writeups/04-looped-models-and-honest-kills.md) · [Script](../scripts/exp026_ubtree_replay.py) · [Log](../results/exp026_inkling2_mini.log) |
| **`EXP-029 / 032A / 033 / 034-FRFUSE`** | P2P L2 prefetch, draft temp `!=1.0`, P2P reg-cache + vec4 route, fused `free_ride_plan` | Live 594B `2x RTX PRO 6000` A-B-B-A | **KILL:** `EXP-029` won microbench `-18.2%` but regressed E2E `-0.74%` GEO (300 W TDP + L2 eviction); `T_d=1.00` strictly won; `vec4` broke SHA; `FRFUSE` `+0.02%` flat. | [Dual-Cluster Report](../writeups/dual_cluster_speed_climb_report.md) |
| **`EXP-038`** | `SLOT` test-time prompt delta | `Inkling-2-Mini` BF16 GPU | **KILL:** Only `-0.0042` nats (`4/6` prompts regressed) at `11.12 ms` adapt cost on 200K vocab. | [GPU Script](../scripts/exp063_038_042_inkling2_mini_gpu.py) · [Log](../results/exp063_038_042_inkling2_mini.log) |
| **`EXP-043 (594B 2.22 bpw)`** | Surgical top-9 `down_proj` `2.15 -> 2.22 bpw` upgrade | Live 594B `2x RTX PRO 6000` | **MEASURED / KEPT 2.15:** Cut layer MSE `4x`, but dipped `17/20 -> 16/20` hard suite and cost `-4.5%` decode. | [Dual-Cluster Report](../writeups/dual_cluster_speed_climb_report.md) |
| **`EXP-043 / 045` (Wave 5)** | Loop `K=1 -> 3` MoE self-draft & `128 MB` L2 expert pinning | Dual-hardware physics | **KILL:** `Small` is unlooped (`R=1`), Mini `U(3)=20.2E` (`0.98x`); 1 pass = `1,643.5 MB` (`12.84x` L2, `4.37%` hit). | [Write-up 07](../writeups/07-wave5-live-router-trim-and-tail-precision.md) · [Physics](../scripts/physics/wave5_unified_physics.py) |
| **`EXP-057`** | Zero-retrain 16-channel dynamic `down_proj` skipping | Dual-hardware physics | **KILL:** Killed by 5 walls (`WHT128` smearing `2.9e-39`, NVFP4 `0.0015%`, spec-decode union, `K=64` MMA, dense AR). | [Write-up 08](../writeups/08-wave6-dual-rig-and-grammar-pruning.md) |
| **`EXP-061b` INT6-EF variants** | `2D FP16 EF`, `1D Row-Res INT6`, `SR-INT6 (K=1)`, `FP8 E4M3` GDN state | 4,096-step GDN simulation | **KILL:** `2D EF` = `1.38x > BF16`; `1D` = `12%` early recall; `SR-INT6` = **`0%`** early recall; replaced by `Chunk K=6 Native INT8`. | [Write-up 09](../writeups/09-blackwell-kernels-and-hmend-repair.md) · [Sim Script](../scripts/physics/wave7_8_simulations.py) |

---

## 5. Deterministic Physics & Simulation Scripts (`scripts/physics/`)

All CPU-only reproducible models live in [`scripts/physics/`](../scripts/physics/):
- [`sm120_hardware_physics.py`](../scripts/physics/sm120_hardware_physics.py): Blackwell `sm_120` roofline & P2P overlap model
- [`wave3_dual_hardware_physics.py`](../scripts/physics/wave3_dual_hardware_physics.py) & [`wave3_moonshot_math.py`](../scripts/physics/wave3_moonshot_math.py)
- [`wave4_intelligence_physics.py`](../scripts/physics/wave4_intelligence_physics.py) & [`wave4_longctx_physics.py`](../scripts/physics/wave4_longctx_physics.py)
- [`wave5_cpu_simulations.py`](../scripts/physics/wave5_cpu_simulations.py) & [`wave5_unified_physics.py`](../scripts/physics/wave5_unified_physics.py) (raw log: [`results/wave5_physics_and_sims.txt`](../results/wave5_physics_and_sims.txt))
- [`wave7_8_simulations.py`](../scripts/physics/wave7_8_simulations.py) (raw log: [`results/wave7_8_simulations.txt`](../results/wave7_8_simulations.txt))
