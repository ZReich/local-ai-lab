<div align="center">

# Local AI Lab

**Blackwell (`sm_120` / `sm_121`) inference recipes, installable TensorFold patches, and silicon-verified GPU experiments**

[Quick Start](#quick-start) | [Turnkey Inkling-2-Small Repo](https://github.com/ZReich/Inkling-2-Small-Blackwell-TensorFold) | [Patches 0086–0105](patches/README.md) | [Write-Up 16: Dual-GPU Paged MoE & Speculative Offload](writeups/16-dual-gpu-paged-moe-and-speculative-offload.md) | [Receipt Index (203)](experiments/README.md) | [Live Dashboard](https://zreich.github.io/local-ai-lab/) | [Credits](CREDITS.md)

</div>

---

Running big open-source AI models on local hardware is way more fun than paying cloud APIs, and there is still a ton of real performance left on the table.

This repo is my open R&D lab and single-source receipt ledger (`docs/data/experiments.json`). Everything here gets tested on real weights and real silicon before we spend weeks writing production C++ or CUDA. Half the value of a lab is killing bad ideas fast — including closing our own upstream PRs when real silicon shows a regression — so we publish every win and every dead end with raw logs and runnable checks.

> **Interactive Dashboard:** Browse the live Honest Instrument Panel & clickable Receipt Ledger at **[zreich.github.io/local-ai-lab](https://zreich.github.io/local-ai-lab/)** (with a persisted **Plain English / Engineer Mode** toggle).
>
> **Just want to run 594B `Inkling-2-Small` on `2x RTX PRO 6000` or `2x DGX Spark`?** Use the slim turnkey deployment repo: **[ZReich/Inkling-2-Small-Blackwell-TensorFold](https://github.com/ZReich/Inkling-2-Small-Blackwell-TensorFold)** (Dockerfile + `start-sm120.sh` + `2x DGX Spark` launcher + unified `0001..0100` patch stack).

## Lab Hardware

| Rig | GPUs / Architecture | Memory & Interconnect | Power Envelope |
|---|---|---|---|
| **Workstation** | 2x NVIDIA RTX PRO 6000 Blackwell Max-Q (`sm_120`, 188 SMs each) | 192 GiB GDDR7 (`1,792 GB/s`/GPU) + 384 GB DDR5, PCIe Gen5 P2P (**114.4 GB/s** bidir) | **300 W/GPU** cap (strictly locked) |
| **Compact Cluster** | 2x NVIDIA DGX Spark GB10 (`sm_121`) | 256 GB unified LPDDR5X (`273 GB/s`/node), 200 GbE RoCE v2 | Compact desktop |

Built standing on the shoulders of [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), [`MiaAI-Lab`](https://github.com/MiaAI-Lab), and independent builders across the local AI community. Full attribution lives in [CREDITS.md](CREDITS.md).

---

## Production Recipes & Live Models

Speed numbers only count if you can actually run them on real models and verify that output quality did not quietly break. Here are the three setups we run every day:

| Model & Hardware | Live Tuned Throughput | Quality & Exactness Gate | Recipe & Patches |
|---|---|---|---|
| **35B-A3B `Qwen4-35B-A3B` (`sm_120 <= 300 W`, Overnight v2)** (`Official FP8` & `EXL3-3090-v1` `2.633 bpw <= 24 GiB` on 2x RTX PRO 6000, `-pl 285`) | **Official FP8 (`1x` first):** **`339.84 tok/s`** `1x C1@1024` (`340.41` pk, `0` flips) · **`667.7`** `1x GEO_ALL` · **`826.2`** `1x GEO_JSON` (`995.6` refactor) · **`15,426 / 15,305 (+16.8%) / 13,750`** Cold PF `8K / 16K / 128K`<br>**`EXL3-3090-v1` (`<= 24 GiB`, `1x` first):** **`297.97 tok/s`** `1x C1@1024` (`299.53` pk, `0` flips) · **`653.8`** `1x GEO_ALL` · **`828.0`** `1x GEO_JSON` (**`1,030.0`** JSON edit) · **`10,535 / 10,265 (+30.3%) / 9,486`** Cold PF `8K / 16K / 128K` | **FP8 `19/20` Hard-20** (`10/10` Math, `5/5` Code), **`980K (~1M)` Needle PASS** (`87.5 tok/s` dec) · **EXL3 `18/20` Hard-20**, **`255K` Needle PASS in `22.40 GiB <= 24 GiB`** · **`49/49` 7-SM `0/0/0 B` spills** · **`memcheck 0/0`** · **`<= 291.84 W` (`0` spikes `> 300 W`)** | **[Qwen4 Blackwell Repo](https://github.com/ZReich/Qwen4-35B-A3B-Blackwell)** · [v2 Patch Stack (`0001–0004`)](https://github.com/ZReich/Qwen4-35B-A3B-Blackwell/tree/main/patches/sm120_overnight_v2) · [Cert JSON](results/qwen4_sm120_overnight_v2_cert.json) |
| **594B `Inkling-2-Small`** (`2.15 bpw` EXL3 on 2x RTX PRO 6000, 300 W · `2.55 bpw` on 2x DGX Spark) | **PRO 6000 (`0001–0098`, `1M` KV):** **`370.5–375.6 tok/s` `GEO_ALL`** (`diff_patch_zig 372.5`, `+63.5%` via `0098`) · **`384.9` `GEO_JSON`** (`525–565` 1x bursts) · **`422.5`** 3x code · **`9,758` PF16k · `9,760–9,792` (`9,811+` pk) PF32k · `8,505` PF128k**<br>**DGX Sparks (`spark-r11`, `1M` KV = `4.0x` Mia!):** **`104.1` avg / `114.8` pk 3x code** · **`111.4–113.2` `GEO_JSON`** (`+57.2%`) · **`113.0` Zig diffs** (`+57.8%`) · **`2,903` (`2,918` pk, `eval 2,929` `+25.7%`) PF16k** · **`72.2–72.7`** decode geomean (`+45.8%`) | **100% Code (5/5) · 90% Math (9/10)** · `17/20` Hard-20 PASS · **PRO 6000 `512K` (`56.1 tok/s` dec) & `~1M` (`35.7 tok/s` dec) Needles PASS** · **Sparks `6/6` Needles PASS up to `~1M` (`981k` tok, `4.98 GiB` min free RAM)** · Upstream [`TensorFold#6089`](https://github.com/ashhart/TensorFold/pull/6089) **READY to land**! | **[Turnkey Blackwell Repo](https://github.com/ZReich/Inkling-2-Small-Blackwell-TensorFold)** · [Patches 0086–0100](patches/README.md) · [Dual-Cluster Report](writeups/dual_cluster_speed_climb_report.md) · [Recipe](recipes/inkling-2-small-2x-rtx-pro-6000.md) · [Mia PR #11](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/11) · [PR #12](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/12) |
| **`Inkling-2-Mini`** (`C4 NVFP4`, 1x & 2x RTX PRO 6000, 300 W, 1M FP8 KV) | **1-GPU:** `768.8 tok/s` 3x code · `332.2` 1x code · `20,940` 16k prefill · `155.6` 64k decode<br>**2-GPU (2x 1M pools):** `1,028.6+ tok/s` aggregate | **100% Bit-Exact (`6/6` + `1k-pad` `exact.py` PASS)** · `200k` Needle @ 60% PASS · Beat default on 18/18 workloads | [Recipe](recipes/inkling-2-mini-rtx-pro-6000.md) · [Mia PR #1](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/1) · [PR #2](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/2) |

---

## Quick Start

### 1. Verify Any Local LLM Endpoint (Zero Dependencies)

`scripts/verify_endpoint.py` runs `1x/2x/3x` concurrent SSE throughput, pinned-seed determinism, 5 deterministic Code/Math/JSON checks, and verbatim `4k/16k` Needle-in-a-Haystack recall against any OpenAI-compatible server (`TensorFold`, `vLLM`, `SGLang`, `llama.cpp`):

```bash
git clone https://github.com/ZReich/local-ai-lab.git
cd local-ai-lab

# Test the suite locally with its built-in mock server (no GPU required):
python scripts/verify_endpoint.py --self-test

# Benchmark and verify your own running server:
python scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --concurrency 1,2,3
```

### 2. Apply Patches `0086`–`0100` onto TensorFold

On a `TensorFold@29b5f9385` tree with [`MiaAI-Lab/Inkling-2-Small-DGX-Sparks`](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks) base patches (`0001`–`0085`) applied (or clone the turnkey **[ZReich/Inkling-2-Small-Blackwell-TensorFold](https://github.com/ZReich/Inkling-2-Small-Blackwell-TensorFold)** repo with all patches pre-assembled):

```bash
cd /path/to/your/TensorFold
for p in /path/to/local-ai-lab/patches/008[6-9]-*.patch /path/to/local-ai-lab/patches/009[0-9]-*.patch /path/to/local-ai-lab/patches/0100-*.patch; do
  git apply --check "$p" && git apply "$p"
done

# Build for RTX PRO 6000 (sm_120) or DGX Spark GB10 (sm_121)
zig build native install -Dsm=120 -Dstrip=true
```

For full runtime environment flags, VRAM budgets, and launch walkthroughs, jump directly into:
- **[Turnkey 594B Inkling-2-Small Blackwell Repo (`2x RTX PRO 6000` + `2x DGX Spark`)](https://github.com/ZReich/Inkling-2-Small-Blackwell-TensorFold)**
- **[594B Inkling-2-Small Lab Recipe](recipes/inkling-2-small-2x-rtx-pro-6000.md)**
- **[Inkling-2-Mini Recipe (1x & 2x RTX PRO 6000)](recipes/inkling-2-mini-rtx-pro-6000.md)**

---

## Live 594B Speed Climb (`Patches 0086–0100`)

After shipping **15 original Blackwell patches** ([`patches/README.md`](patches/README.md)) on top of MiaAI-Lab's `0001–0085` base, **BOTH clusters now run full `1,048,576` (`1M`) context**: `2x RTX PRO 6000` (`0001–0098`, `300.00 W/card`) hits **`370.5–375.6 tok/s` `GEO_ALL`**, **`422.5` 3x code**, **`9,760–9,792` (`9,811+` pk) `PF32k`**, and **`35.7 tok/s` decode AT `~1M` context**, while `2x DGX Sparks` (`spark-r11`, `0098` + `0099` + `0100`) **quadrupled context `262K -> 1M (4.0x Mia)`** with **`6/6` Needles PASS up to `981k`**, **`104.1` avg / `114.8` pk C3**, **`111.4–113.2` `GEO_JSON`**, and **`2,903` (`eval 2,929` `+25.7%`) `PF16k`**!

![594B Inkling-2-Small Speed Climb: Patches 0086-0100 Live](docs/assets/chart_01_speed_climb.svg)

| Benchmark | 2x DGX Spark (`spark-r11`, **`1M` = `4x` Mia!**) | 2x RTX PRO 6000 Baseline | 2x RTX PRO 6000 (`0001–0098`, **`1M`**) | Gain vs Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **JSON Tool Calls (`Patch 0094`)** | **111.4–113.2 tok/s** *(+57.2% vs Mia 72.0)* | ~243.7 geo | **384.2–384.9 geo · 525–565 1x bursts** | **+57.9% (Bit-Exact)** |
| **3x Code Batch (`0091 + 0095 + 0097/0099`)** | **104.1 avg / 114.8 pk** *(+73% pk vs 66.2!)* | 283.1 tok/s | **422.5 tok/s** | **+49.2%** |
| **`diff_patch` Zig / Avg (`Patch 0098`)** | **113.0 Zig (+57.8%) / 102.9 avg (+49.8%)** | 227.9 / 225.8 | **372.5 Zig (+63.5%) / 338–346 avg (+49.7%)** | **+49.7%..+63.5% (Lossless)** |
| **8-Task Agentic `GEO_ALL` (`Patch 0098`)** | **108.3–110.1 tok/s** *(AGG 110.4)* | 227.7 tok/s | **370.5–375.6 tok/s** | **+62.7%..+65.0%** |
| **Decode Geomean (`DEC_GEO`)** | **72.2–72.7 tok/s** *(+45.8% vs Mia 49.9)* | 204.1 tok/s | **256.7–261.0 (267.1 pk)** | **+27.9%..+30.9%** |
| **16k / 32k / 64k Prefill (`0096-v2` + `0100`)** | **2,903 (2,918 pk, eval 2,929 +25.7%) / 2,901–2,924 / 2,827–2,873** | 5,530 / 5,544 / 5,358 | **9,758 / 9,760–9,792 (9,811+ pk) / 9,368 · PF128k 8,505** | **+76.5%..+77.0%** |
| **Long Context & Quality** | **`1M` ctx · `6/6` Needles PASS (`78.5k..981k`, `4.98 GiB` min free RAM!) · Math `90%` / Code `100%` (`Tok/Solve 462.9`)** | `1M` INT4 KV | **Math `90%` (9/10) · Code `100%` (5/5) · Hard-20 `17/20` (85%)** | **`512K` (`56.1` dec) & `~1M` (`35.7` dec) Needles PASS** |

### What Actually Drove Those Numbers
1. **Pure-Zig `DIFF-MIRROR` Edit-Cursor Drafter (`Patch 0098`, `EXP-193`, 100% lossless, live BOTH clusters):** Tracks a dual edit cursor inside TensorFold's CPU drafter (`0` CUDA changes, `0` VRAM, mathematically target-verified lossless) — lifting `diff_patch` `+49.7%` (`338–346`, Zig `372.5` `+63.5%`) on `sm_120` and `+49.8%` (`102.9`, Zig `113.0` `+57.8%`) on `2x DGX Sparks`.
2. **Coalesced `LAPR-AR` RoCE Prefill Compression (`Patch 0100`, `EXP-139`, `0 B` spills `sm_80..sm_121a`):** Cuts 200 GbE RoCE wire traffic `3.56x` on SWA/MLP and `1.88x` on global attention while keeping L0/L47 exact BF16 — jumping `2x DGX Sparks` prefill to **`2,903` avg / `2,918` pk (`eval PF16k 2,929`, `+25.7%` vs Mia)** and cutting `78.5k` Needle to `28.39s`!
3. **`sm_121a` 128-Col L2-Cached EXL3 Kernel (`Patch 0099`, `EXP-045-V2`, `0 B` spills):** Custom `down_proj` decode kernel driving `2x DGX Sparks` `spark-r11` to **`104.1` avg / `114.8` pk C3** and **`80.0–82.4` C1** *(kept off on 188-SM `sm_120`, where 64-col is optimal)*.
4. **Anchor-Protected Prefill Skip (`Patch 0096-v2`, `EXP-069 TIERA=2`) & Dual `FREE_RIDE` (`Patch 0097`, `EXP-116`):** Leaves the 9 Global-Attention & AttnRes anchor layers protected while pruning/skipping the 39 local SWA layers (`PF32k 9,760–9,792`, `9,811+` pk, `C3 422.5`, `Hard-20 17/20`).
5. **2.25-bit Anchor KV (`Patch 0095-v2`), JSON Drafter (`Patch 0094`), Free-Ride (`Patch 0091`) & PCIe5 P2P/DMA (`0086–0093`):** Freed `-4.48 GiB` at `1M` on `sm_120` (`512K` & `~1M` Needles PASS), **quadrupled `2x DGX Sparks` `262K -> 1M` (`6/6` Needles PASS up to `981k`!)**, hit `114.4 GB/s` direct PCIe5 P2P (`13.6x` faster prefill P2P via DMA), and lifted JSON tool calls `+57%` on BOTH clusters. *(Plus upstream [`ashhart/TensorFold#6089`](https://github.com/ashhart/TensorFold/pull/6089) marked **`READY to land`**!)*

Full patch-by-patch progression and Spark breakdown: [`writeups/dual_cluster_speed_climb_report.md`](writeups/dual_cluster_speed_climb_report.md).

---

## Standout Research Wins & Ready Prototypes

Every write-up starts in plain English, then keeps full raw GPU logs, Python repro scripts, and self-tests attached. For all **194 indexed receipts** (auto-generated directly from [`docs/data/experiments.json`](docs/data/experiments.json) across `EXP-001..EXP-221 + PR-6088`), see **[`experiments/README.md`](experiments/README.md)** and the **75/75 Wave-11 checklist** in **[`experiments/TESTING_QUEUE.md`](experiments/TESTING_QUEUE.md)**.

![Wave-11 75-Idea Real-GPU Blitz: 32 Proven Wins, 42 Kills & Patch 0097 LIVE](docs/assets/chart_10_wave11_75_idea_blitz.svg)

| Area | Key Finding (Plain English) | Verified Result | Write-up & Code |
|---|---|---|---|
| **Mind-Git Selective Rollback, Green Contexts & Session-Adaptive Shortlists** (`Patches 0101–0102`) | Built two production Blackwell (`sm_120`) TensorFold patches inspired by `@superalesha`: (1) **8-SM CUDA Green Context watchdog** (`180+8 SMs`, `0` overlap, `+0.010%` overhead) + unrenormalized `k=4` MoE pruning with `<10 µs` zero-replay GDN rewind (`Patch 0102`), and (2) configurable **`16K/32K/65K + 2K` prompt-seeded NVFP4 DFlash2 shortlist** (`Patch 0101`, `100%` lossless `5/5` bit-exact). Also honestly killed `sm_120` EXL3 SASS evolution (`AvgStall=2.06`) and `285W` clock-surfing (`+0.6%` noise). | **GreenCtx `+0.010%`** (`0.010 ms` D2D / `0.59 ms` DDR5 rollback); **FP8 `k=4 (renorm=0) τ=2.0`: `85.2%` fast @ `100.0%` exact Math/Code**; **Live `35B-EXL3`: `+7.8%` ceil / `+2.2%` @ `τ=0.5`** (`7.5%` break-even roofline); **`V32K+2K` `36 MB` (`5/5` bit-exact)** & **`V16K+2K` `18 MB`** (fits Spark 24 MB L2) | [Write-up 15](writeups/15-mindgit-greenctx-and-session-shortlist.md) · [Patch 0101](patches/0101-flashnext-dflash2-session-shortlist-v32k-v16k.patch) · [Patch 0102](patches/0102-flashnext-mindgit-selective-rollback-greenctx.patch) · [Cert JSON](results/mindgit_greenctx_v32k_v16k_sm120.json) · [X Drafts](drafts/x-post-mindgit-greenctx-session-shortlist.md) |
| **Wave-11 75-Idea Real-GPU Blitz + `Patch 0097` LIVE** (`EXP-147..221`, `EXP-116`) | Promoted `EXP-116` LIVE as `Patch 0097` (`+14.7%` 3x eval, `GEO +2.18%` A-B-B-A, `170k` Needle PASS), plus **32 new real-GPU wins**: `Kill+Kill` `1.75b` KV (`EXP-165`), `4x` SWA shrink (`EXP-162`), `JSSA` rank-16 sparse attn (`96.3%` vs `41.8%` Quest), `PolarRoPE` `2.0b` K, `E8` `2.0b` lattice (`-65.9%` H-MSE), `300 W` CMOS-ZeroBoost (`+14.4%` TF) & ClockSurge (`+858 MHz`), `StaleAR-SWA`, and `DIFF-MIRROR` (`+94%..+154%`)! | **`Patch 0097` LIVE (`eval 3x 342.0`)**; **`JSSA` `96.3%` @ 5% KV**; **`4x` SWA & `1.75b` KV (`100%` Top-1 & Needle)**; **`E8` `-65.9%` H-MSE**; **`SeedHunt` `-14.1%` (`0%` cost)**; **`300 W` `+14.4%` TF / `+858 MHz`**; **`Popcount Jaccard` `-18.8%` `U_tile` (bit-exact)** | [Write-up 14](writeups/14-wave11-75-idea-blitz-and-kill-combos.md) · [75/75 Queue](experiments/TESTING_QUEUE.md) · [PR Blueprints](recipes/wave11_tensorfold_pr_blueprints.md) · [Log](results/wave11_batches2_to_5_60.log) |
| **50-Idea Real-GPU Blitz: Blackwell L2, 300 W, JSON & RoCE** (`EXP-141`, `142`, `122`, `139`, `120`, `126`) | Pinning 50 MB hot weights in Blackwell's 128 MB L2 (`L2-Pin`), sweeping 300 W FP8 chunk size (`WattCurve-M`), cloning JSON array schemas (`SCHEMA-CLONE`), and layer-adaptive Spark RoCE (`LAPR-AR`). **~88% transfer universally to DeepSeek/Qwen/GLM/Llama-4!** | **`LAPR-AR` `2.70x` RoCE cut** (`100%` Top-1 & Needle -> Sparks Round 10!); **`RoPE hi3/lo1.5` `2.48x` Needle KL**; **`Ghost-Router` `94.7%` R@16**; **2b `w^1.3` `-13.6%` KL (`0%` BW)** | [Write-up 13](writeups/13-50-idea-real-gpu-blitz.md) · [Suite C Script](scripts/exp137_146_systems_300w_moonshots_10_gpu.py) · [Log A+B](results/blitz50_suiteA_and_B.log) · [JSON C](results/blitz50_suiteC.json) |
| **50-Idea Blitz: RoPE KV, Ghost-Router & Zero-BW 2b Repair** (`EXP-127`, `136`, `107`, `111`, `113`, `116`, `131`, `133`, `146`) | Giving high-freq RoPE channels 3b vs 1.5b low-freq, quantizing K pre-RoPE, 1-layer-ahead MoE prefetching (`Ghost-Router`), zero-BW 2-bit router sharpening (`w^1.3`) + rogue-expert norm firewall (`c=3`), and zero-FLOP `p1-p2` bug detection. | **`RoPE hi3/lo1.5` `2.48x` lower Needle KL (`100%`)**; **Pre-RoPE `2.11x` cleaner**; **`Ghost-Router` `94.7%` Recall@16**; **2b `w^1.3` `-13.6%` KL** & **Firewall `-12.2%` `P99_KL` (`0%` BW)**; **`CodePulse` `0.958` AUROC** | [Write-up 13](writeups/13-50-idea-real-gpu-blitz.md) · [Suite A Script](scripts/exp097_116_quant_and_moe_20_gpu.py) · [Suite B Script](scripts/exp117_136_spec_and_kv_20_gpu.py) |
| **100% Bit-Exact Spec-Decode Stack** (`EXP-079`, `081`, `083`, `084`, `088`) | Tested on 2,114 live 594B code/JSON tokens: smart bucket stopping (`BUCKSTOP`), 1-pass `SAM16` audit (`SPLICE-GATE`), rejection shift-salvage (`PHOENIX-CACHE`), and `N=32` confidence sprints (`TRUST-SPRINT`). | **`+26.4%` (`sm_121`) / `+26.2%` (`sm_120`)**; **`88.8%`** early SAM16 rejects caught (`1.4%` false veto); **`86.3%`** shift-salvage; **`0.0%` rollback @16+**; **`1.42x`** Spark ARM `SAM16` | [Write-up 12](writeups/12-23-wild-ideas-inkling2-blitz.md) · [Suite 2 Script](scripts/exp079_092_spark_spec_longctx_gpu.py) · [Log](results/suite2_spark_spec_longctx.log) |
| **Spark 2.51x RoCE AR & 1.69b 1M KV** (`EXP-085`, `086`, `087`, `089`) | `WHT32` 2-step `Hybrid FP8/INT4` All-Reduce (No-EF!) cuts Spark RoCE wire `2.51x` at `100%` Top-1; `111x` LOHQ head spread unlocks `1.688b` Global KV beating uniform `2.0b` on 2-hop needle! | **RoCE `-132 ms`/4k chunk (`100%` Top-1 & Needle)**; **`1.688b` KV (`1.39x` better Needle -> 1M Sparks!)**; `Echo-Pages` `81%–90.5%`; `FP8 300W` `439 TFLOPS` (`1.88x`) | [Write-up 12](writeups/12-23-wild-ideas-inkling2-blitz.md) · [Suite 2 Log](results/suite2_spark_spec_longctx.log) |
| **Zero-Retrellis 2-Bit Repair & Routing** (`EXP-076`, `074`, `077`, `092`) | 4 fused instructions (`SwiGLU-SURE`) kill dead-neuron 2b noise; elastic `Super-K` (`k in {4,8,12}`) is faster AND smarter; causal router gravity collapses spec expert unions. | **`SwiGLU-SURE` `-15.9%` KL (`0%` BW)**; **`Super-K` `-14.2%` KL iso-speed / `-5.6%` KL faster (`k=7.42`)**; **Gravity `U(8) -26.7%` w/ better PPL**; `MoE-Spec` `-31.6%` | [Write-up 12](writeups/12-23-wild-ideas-inkling2-blitz.md) · [Suite 1 Script](scripts/exp073_078_093_095_wild_moe_quant_gpu.py) · [Log](results/suite1_wild_moe_quant.log) |
| **Anchor-Protected Prefill MoE Skip** (`EXP-069` / `Patch 0097` candidate) | Uniform 40% prefill skip breaks because Global-Attn/AttnRes boundary layers (`L17`) spike `8.7x` KL. Skipping only interior SWA layers (`layer % 6 != 5`) slashes error and unlocks 24.8% full-model skip. | **`-54.7%` KL** at iso-35% (`97.93%` Top-1, `100%` Needle); **Tier-A `24.8%` model skip** (`+41.7%` more skipped than `Patch 0096`) at `100%` Needle | [Write-up 11](writeups/11-qwen4-day0-and-anchor-protected-prefill.md) · [Script](scripts/exp069_exp042v2_nonuniform_skip_gpu.py) · [Log](results/exp069_nonuniform_skip.log) |
| **Day-0 Real `Qwen4-35B-A3B-FP8` on `sm_120`** (`EXP-054`, `061b`, `072a/b`) | Official `Qwen4` leaves 412 dense projections in BF16 and pays 80 unfused 4-stream HC blocks/tok. Fusing HC under live `CUDA-Graph`, quantizing dense/GDN layers to FP8/NVFP4, and running `L0-FP32 + 29L INT8` GDN states closes the local speed gap cleanly. | **HC Graph `7.05x–9.03x`** (`-1.38 to -1.97 ms/tok`); Dense-FP8 `-1.75 GB/tok` (`99.30%` Top-1); **ALL 30 GDN NVFP4 `99.06%`**; `L0-FP32+29L INT8` **beats BF16 KL & `2.13x` Needle** | [Write-up 11](writeups/11-qwen4-day0-and-anchor-protected-prefill.md) · [Qwen4 Script](scripts/exp054_061_qwen4_35b_real_gpu.py) · [HC Graph Script](scripts/exp072b_qwen4_hc_cudagraph_sm120.py) · [Log](results/exp054_072a_061b_qwen4.log) |
| **Qwen4 GDN Kernels on Blackwell** (`EXP-061` + `050`) | Hopper GDN kernels need 147 KiB SMEM and crash on `sm_120`/`sm_121` (`101,376 B` cap). Tiling to `80 KiB` + cold-GDDR7 `Native INT8` state fixes prefill, decode, and 1M Spark crashes. | `122,453 tok/s` (`180x`) 30L prefill; Native INT8 `1.93x` faster (`1,456 GB/s`, `98.3%` GDDR7 ceiling); `4.39 GiB` 1M slot | [Write-up 06](writeups/06-qwen4-35b-and-hybrid-serving.md) · [Write-up 09](writeups/09-blackwell-kernels-and-hmend-repair.md) · [Silicon Log](results/exp061_059_046_sm120_silicon.log) |
| **Top-2 Residual EXL3** (`EXP-034` + honest 24L check) | Adding a tiny precision residual just for the Top-2 experts per token cuts rounding error without custom kernels, though 24-layer `exllamav3` testing proved layer-wise single-piece wins above `2.25 bpw`. | `-35.6% to -43.3%` KL at `2.50` active bpw (`PPL 1.450` vs `1.453` BF16); real 24L check guides `<=2.25 bpw` use | [Write-up 01](writeups/01-residual-exl3-topk.md) · [Recipe](recipes/exp034_residual_exl3_topk.md) · [Script](scripts/exp034_residual_exl3_topk.py) |
| **Tail-6/8 `H-Mend` Cholesky-SVD Repair** (`EXP-063`) | Hessian-weighted (`H`-Cholesky) FP8 `r=16` low-rank repair on just the last 6–8 layers repairs `2b WHT128` EXL3 drift in `0.26 GiB/GPU`. | **`-21.5%` KL** vs 2b Base (`-14.8%` vs unweighted SVD, `2.6x` stronger) on real `Inkling-2-Mini` | [Write-up 09](writeups/09-blackwell-kernels-and-hmend-repair.md) · [GPU Log](results/exp063_038_042_inkling2_mini.log) |
| **Bit-Exact Trimming & Grammar Pruning** (`EXP-047` + `EXP-055`) | Live-router causal suffix truncation (`theta=0.10`) + Pre-Layer-0 JSON FSM pruning drop dead draft tokens before MoE or Layer 0 ever load weights. | `-30.6%` real MoE experts (`100%` Top-1, `0.0` diff); FSM `500/500` exact rollback (`+65%` JSON / `+25.6%` blended) | [EXP-047 Prototype](scripts/exp047_live_router_trim_prototype.py) · [EXP-055 Prototype](scripts/exp055_prelayer0_fsm_pruner.py) |
| **Dual-Rig Async Team & `CortexScrub`** (`EXP-058` + `EXP-065`) | Run `Qwen4-35B` on `2x DGX Spark` as repo cartographer + shadow test critic for `2x PRO 6000`, and rewind dead-end reasoning safely across both 8 Global and 40 SWA-1024 layers. | `EXP-058`: `1.85x` wall-clock (`+9.6 pp` pass@1, `0` stale hits); `CortexScrub`: `0.0` exact rewind fixing SWA-1024 overwrite | [EXP-058 Prototype](scripts/exp058_spark_async_prefetch_daemon.py) · [CortexScrub Prototype](scripts/exp065_cortexscrub_and_pivotcheck.py) · [Write-up 10](writeups/10-cortexscrub-and-2026-architecture-map.md) |
| **DDR5 Streaming & Ping-Pong P2P** (`EXP-023` + `EXP-027`) | Two-stream ping-pong hides PCIe5 P2P stalls at `300 W`; hugepage DDR5 streaming feeds 189 GB tables cleanly when pinned to physical cores (not SMT). | `78%–91%` P2P hidden (`+33% to +50%` net, bit-exact); `+1.66%` decode stall (`16c = 2.51x` vs 32T SMT) | [Write-up 05](writeups/05-sm120-pingpong-and-ddr5-engram.md) · [Silicon Log](results/server1_sm120_microbench_results.txt) |

---

## Honest Kill-Tests (Ideas Tested & Rejected)

Publishing negative results saves everybody weeks of dead-end CUDA work. Every hypothesis below was held to strict pre-registered quality and A-B-B-A speed gates:

| Test | What Sounded Good | What Actually Happened on Real Silicon / Weights | Breakdown |
|---|---|---|---|
| **Self-Closed Upstream [`TensorFold PR #6088`](https://github.com/ashhart/TensorFold/pull/6088)** | 2-stage `cp.async` ring on `sm_120` `nvfp4_experts` | Passed bit-exactness, but `tools/perf_receipt.py` measured **`172.47 -> 160.01 tok/s (-7.22%)`** on `nvidia/Qwen3.6-35B-A3B-NVFP4`. **We closed our own PR immediately** rather than merge a regression. | [Closed PR #6088](https://github.com/ashhart/TensorFold/pull/6088) · [Receipt Index](experiments/README.md) |
| **Live 594B Silicon Kills (`EXP-162`, `171`, `194`)** | SWA shrink `W=256`, Jaccard tile-pack & Hive-Trie on live 594B | `W=256` regressed decode **`-2.98%`** (logit shift hurt DSpark accept); `EXP-171` was already global in `experts.zig`; `HIVE-TRIE` was flat (`+0.15%`) on concurrent `C2/C3`. | [Write-up 14](writeups/14-wave11-75-idea-blitz-and-kill-combos.md) · [Queue](experiments/TESTING_QUEUE.md) |
| **Looped `Qwen3.8-27B` 4-Arm Control** (`EXP-014`) | Do looped adapters gain intelligence from recurrence? | **90.1%** of the perplexity gain came from plain single-pass `T=1` LoRA; looping added **9.9%** (`+0.0056` nats) at `~2x` compute. | [Write-up 04](writeups/04-looped-models-and-honest-kills.md) |
| **Custom Low-Op Unpack (`FITQ`)** (`EXP-025`) | Cutting unpack math `5.26 -> 0.97 ops/wt` on Blackwell | Only **`1.043x`** at `M=4..16` and **`1.020x`** at `M=64` on real 188-SM `sm_120`. Spare ALU sits behind GDDR7 bandwidth. | [Write-up 05](writeups/05-sm120-pingpong-and-ddr5-engram.md) |
| **`UBTree` Speculative Trees on MoE** (`EXP-026`) | 14-node confidence trees vs 8-token chains | Accepted tokens rose `+16.1%`, but woke up `+20.8%` more MoE experts = **`-1.74%` net slowdown**. | [Write-up 04](writeups/04-looped-models-and-honest-kills.md) |
| **Surgical `2.15 -> 2.22 bpw` Upgrade** (`EXP-043`) | Investing freed `4.48 GiB` VRAM into 9 top `down_proj` layers | Cut layer MSE `4x`, but dipped `17/20 -> 16/20` on the hard suite and cost `-4.5%` decode. Proved `2.15 bpw` is the sweet spot. | [Dual-Cluster Report](writeups/dual_cluster_speed_climb_report.md) |
| **`SLOT` Prompt Delta & `down_proj` Skip** (`EXP-038`, `057`) | Test-time logit delta & 16-ch channel skipping | `SLOT` moved only `-0.0042` nats (`4/6` regressed, `11.1 ms`); `down_proj` skip died to `WHT128` smearing (`2.9e-39`) and NVFP4 blocks. | [Write-up 08](writeups/08-wave6-dual-rig-and-grammar-pruning.md) · [Archive](experiments/README.md) |
| **Live 8L AttnRes Fusion & Router-Peak Skip Guard** (`EXP-059`, `069b`) | Fusing 8L Block-AttnRes on 594B & weighting prefill skip by `p_max/mean_top8` | `EXP-059` won `10.4x` in standalone eager Triton, but regressed **`-1.73%`** under live TensorFold CUDA-Graph + PDL (unlike `EXP-072b` on Qwen4's 80 HC blocks, which won `7.05x–9.03x` in-graph!). `069b` blew Needle KL `8–12x` (`100% -> 93.3%`). | [Write-up 11](writeups/11-qwen4-day0-and-anchor-protected-prefill.md) · [Archive](experiments/README.md) |
| **Wild Blitz 10 Honest Kills** (`EXP-073, 075, 078, 080, 082, 085-EF, 090, 091, 093, 095, 096`) | CurveTQ/Butterfly3 vs WHT128, SimHash memoizer, RoCE Error-Feedback, SWA-Wormholes, early `</think>`, ATC `o_proj` | `WHT128` crushed `CurveTQ` (`+88–140%`) & `Butterfly3` (`+21–46%`); SimHash hit `0.00%` (`D<=8`); RoCE EF hurt `4.4x–46x`; `SWA-Wormholes` `-0.032` nats; `EXP-091` flipped `2/6` math answers. | [Write-up 12](writeups/12-23-wild-ideas-inkling2-blitz.md) · [Archive](experiments/README.md) |

---

## Repository Layout

```text
README.md                  Hub overview, Quick Start, live recipes, and dual-cluster scoreboard
docs/data/experiments.json Single source of truth powering both the live dashboard and experiments/README.md
experiments/README.md      Auto-generated index of all 194 receipts (verified in CI by sync_lab_views.py)
recipes/                   Runnable model recipes (Inkling-2-Small, Inkling-2-Mini, EXP-034) + PR blueprints
patches/                   15 clean LF TensorFold patches (0086-0100, 0 B register spills sm_80..sm_121)
scripts/                   verify_endpoint.py, sync_lab_views.py, prototypes, GPU benchmarks & scripts/physics/
results/                   Verbatim GPU logs and JSON receipts
writeups/                  Plain-English stories + math/repro commands (01-14 + dual-cluster report)
docs/                      Honest Instrument Panel dashboard (zreich.github.io/local-ai-lab) & unified SVG charts
.github/workflows/ci.yml   CI gate: verify_endpoint --self-test, JSON schema/sync, SVG XML, privacy check
CREDITS.md                 Open-source attribution across engines, weights, repos, and papers
```

---

## License & Upstream Plan

Everything original here is **Apache-2.0** ([LICENSE](LICENSE)). Whenever an optimization fits cleanly into `TensorFold`, `MiaAI-Lab`, `SGLang`, or `vLLM`, we open narrow upstream PRs there. Open an issue if you find a bug, want to reproduce a run, or port an idea to your own rig.
