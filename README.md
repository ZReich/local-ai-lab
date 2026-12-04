# Local AI Lab

Running giant open-source AI models on local workstation hardware is way more fun than paying cloud APIs, and there is still a ton of performance left on the table.

> **Prefer an interactive dashboard over markdown?**
> Open the live dark-mode lab dashboard: **[zreich.github.io/local-ai-lab](https://zreich.github.io/local-ai-lab/)**
> It includes interactive 594B speed-test charts, filterable experiment cards, and a one-click **Plain English / Engineer Mode** toggle.

This repo is my open lab notebook. I test new ideas for making big local models (DeepSeek, GLM, Qwen, MiniMax, and Inkling) faster and smarter on two real home/workstation rigs:

- **Main box:** 2x NVIDIA RTX PRO 6000 Blackwell Max-Q (192 GiB VRAM, 300 W power cap per card, 384 GB DDR5 RAM)
- **Compact box:** 2x NVIDIA DGX Spark GB10 (256 GB unified memory, 200G network link)

Every idea here gets tested on real weights and real silicon before we spend weeks writing production C++ or CUDA. Half the value of a lab is killing bad ideas fast, so I publish both the wins and the dead ends with full raw logs and runnable scripts.

Built standing on the shoulders of `ashhart/TensorFold`, `MiaAI-Lab`, and a bunch of sharp independent builders on X. Full attribution lives in [CREDITS.md](CREDITS.md).

---

## Live 594B Speed Tests: 2x RTX PRO 6000 vs 2x DGX Spark

Before diving into the new research experiments, here is where **both live 594-billion-parameter `Inkling-2-Small` clusters** stand after shipping all **9 installable TensorFold patches ([`patches/0087-0095-v2`](patches/README.md))** — including `EXP-030` unrescaled Free-Ride-MoE pruning, `EXP-031` JSON-Dual-SAM16 drafting, and `Patch 0095-v2` causality-fixed 2.25-bit Sink-Protected Anchor KV (**both RTX PRO 6000 GPUs strictly locked at `300 W`, 1M context; 2x DGX Sparks doubled from `262K -> 512K` context for `+0.297 GiB` RAM!**):

> **Installable Patches & Full Report:**
> - **9 clean LF patches (`0087-0095-v2`, `0 B` spills `sm_80..sm_121`):** [`patches/README.md`](patches/README.md)
> - **Full Dual-Cluster Speed Climb & Honest Kill-Test Report:** [`writeups/dual_cluster_speed_climb_report.md`](writeups/dual_cluster_speed_climb_report.md)
> - **Readable X Threads (`@Drain29`):** [`drafts/x_posts_readable.md`](drafts/x_posts_readable.md)

![594B Inkling-2-Small Speed Climb: Patches 0001-0095 Live](assets/chart_01_speed_climb.svg)

| Benchmark | 2x DGX Spark Live (`0095-v2`, **512K**) | 2x RTX PRO 6000 Untuned | 2x RTX PRO 6000 Live (`0095-v2`, **1M**) | Gain |
| :--- | :---: | :---: | :---: | :---: |
| **1x JSON Tool Calls (`Patch 0094 / EXP-031`)** | **106.4 tok/s** *(+47.9%, 8/8 SHA)* | ~360 tok/s | **525-565 tok/s** *(9/9 SHA256 exact!)* | **+51.0% (100% Bit-Exact)** |
| **3x Code Batch (`Patch 0091 + 0095-v2`)** | **101.7 tok/s** *(+53.6%, 100+!)* | 283.1 tok/s | **414.6 tok/s** | **+46.5% vs base** |
| **2x Code Batch** | **94.2 tok/s** *(+107.3%!)* | 294.2 tok/s | **376.7 tok/s** | **+28.0% vs base** |
| **Decode Geomean (`DEC_GEO`)** | **72.7 tok/s** *(+45.8% vs stock!)* | 204.1 tok/s | **267.1 tok/s** | **+30.9% vs base** |
| **1x Code Stream** | **76.3 tok/s** *(+23.1%)* | 206.9 tok/s | **251.8 tok/s** | **+21.7% vs base** |
| **1x Sampled (T=0.7)** | **44.7 tok/s** *(S2 62.1)* | 102.2 tok/s | **150.0 tok/s** *(S2 229.6)* | **+46.8% vs base** |
| **32k Prompt Read (`Patch 0095-v2`)** | **2,459.6 tok/s** *(32k)* | 5,530 tok/s | **8,660 tok/s** *(PF16k 8,605 / eval 8,375)* | **+56.6% · -4.48 GiB KV** |
| **Long Context & Quality** | **512K ctx (`+0.297 GiB`!) · 78.5k & 135k PASS** | 1M INT4 KV | **100% Code (5/5) / 90% Math (9/10)** | **135k Needle PASS @ 7,573** |

What actually drove those numbers (all 9 patches now open in [`patches/`](patches/README.md)):
- **`Patch 0095-v2` (`EXP-009` 2.25-bit Sink-Protected Page-0 Anchor-WHT Global KV, causality-fixed):** Keeps the first 64 "attention sink" tokens + 128-token tail in lossless BF16 and packs page-anchored rotated residuals into 2-bit codes (`0 B` spills `sm_80..sm_121`). Freed **`-4.48 GiB` VRAM** at `1M` context on `2x RTX PRO 6000` (`PF32k 8,660`, `eval PF16k 8,375`, `135k` Needle PASS @ `7,573 tok/s`) and **doubled `2x DGX Sparks` from `262K -> 512K` context for `+0.297 GiB` RAM** — jumping Sparks to **`DEC_GEO 72.7 (+45.8%)`**, **`C3 101.7`**, **`C2 94.2 (+107.3%)`**, `78.5k` & `135k` Needles PASS (`~35+ tok/s` pure decode at 135k), `Math 90% / Code 100%`!
- **`Patch 0094` (`EXP-031` JSON-Dual-SAM16, pure Zig, 100% bit-exact):** Fixed `@bebuu_ai`'s JSON-escape BPE bug (`32.5% -> 99.6%` match rate), jumping JSON tool calls **`+51.0%` (`525-565 tok/s` 1x)** and code refactors **`+69.2%`** (`9/9` identical SHA256; `eval 1x 232.1`) — and on `2x DGX Sparks`, **`106.4 tok/s` JSON (`+47.9%`)** and **`106.4 tok/s` code refactor (`+58.5%`, `8/8` bit-exact)**!
- **`Patch 0091` (`EXP-030` `RENORM=0` Free-Ride-MoE):** Turning off naive weight re-scaling rescued aggressive `k2/p75` singleton-tail pruning to `Math 90% / Code 100% / 135k Needle PASS`, lifting `2x RTX PRO 6000` to **`414.6 tok/s` `C3`** (`267.1` GEO, `eval 3x 359.3`) and unlocking `L2_STAGE`/`PREFETCH`/`EXL3_DEC_SWAP` on `2x DGX Sparks`.
- **`Patches 0087, 0089, 0090, 0092, 0093` (100% bit-exact foundation):** Fixed Patch `0063`'s Q4 OOB GDDR7 crash (`0087`), fixed the `>=96`-SM `mix_cl_rows` cliff (`0089`), unlocked **`114.4 GB/s`** zero-NCCL PCIe Gen5 P2P + zero-SM Hardware DMA prefill (`0090`+`0092`, cutting prefill P2P `13.6x`), and cached static MXFP8 dense weights (`0093`, eliminating `1,156` redundant conversions/prefill).

---

## Runnable Recipes & Model Verification Tests

Speed numbers only matter if you can actually run them on real models and verify that quality did not quietly break. Here are our live serving recipes, verification gates, and upstream PRs for the two models we run every day:

| Model & Hardware | Live Tuned Throughput | Quality & Exactness Proof | Recipe & Upstream PRs |
| :--- | :--- | :--- | :--- |
| **594B `Inkling-2-Small`** (`2.15 bpw EXL3`, 2x RTX PRO 6000, 300 W · `2.55 bpw`, 2x DGX Spark) | **414.6 tok/s** `C3` · **525-565 tok/s** JSON · **8,660 tok/s** `PF32k` (`1M` 2.25b KV) \| Sparks: **101.7 `C3`** · **106.4 JSON** · **512K KV** | **100% Code (5/5) · 90% Math (9/10)** · `78.5k`/`135k`/`205k` Needles PASS · `9/9` & `8/8` JSON bit-exact | [Patches 0087-0095](patches/README.md) · [Dual-Cluster Report](writeups/dual_cluster_speed_climb_report.md) · [Recipe](recipes/inkling-2-small-2x-rtx-pro-6000.md) · [MiaAI-Lab PR #11](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/11) · [PR #12](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/12) |
| **`Inkling-2-Mini`** (`C4 NVFP4`, 1x & 2x RTX PRO 6000, 300 W) | **768.8 tok/s** 1-GPU C3 · **1,028.6+ tok/s** 2-GPU · **20,940 tok/s** PF16k · 1M FP8 KV | **100% Bit-Exact (`6/6` + `1k-pad` `exact.py` PASS)** · 200k Needle @ 60% PASS · Beat default on 18/18 workloads | [Recipe](recipes/inkling-2-mini-rtx-pro-6000.md) · [MiaAI-Lab PR #1](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/1) · [PR #2](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/2) |

For the brand-new research wins below (`EXP-034`, `EXP-030`, `EXP-031`, `EXP-032`, `EXP-023`, `EXP-022-Arm3`), every single one already includes a standalone Python repro script and raw GPU log. As each one lands in `TensorFold`, we will publish an updated plug-and-play recipe with full before/after model tests right here.

**Verify your own local server (zero pip dependencies):**
```bash
python scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --concurrency 1,2,3
# Or run the built-in self-test with a local mock server:
python scripts/verify_endpoint.py --self-test
```
It runs `1x/2x/3x` SSE throughput, pinned-seed determinism, 5 deterministic Code/Math/JSON quality checks, and 4k/16k verbatim Needle-in-a-Haystack recall, outputting a GitHub-ready Markdown scorecard.

---

## What Actually Worked (7 Real-Hardware Research Wins)

Each write-up starts in plain English so you do not need a PhD to follow what happened, then puts the exact math and commands at the bottom if you want to reproduce it.

### 1. Spending extra precision only on the two experts that matter most (`EXP-034`)

Big "Mixture of Experts" models pick about 8 small specialist networks for every word they generate, but the top 2 specialists do most of the heavy lifting. Instead of storing all 8 at the same quality, we store a fast 2-bit base plus a second precision layer that only turns on for the top 2 experts.

On real `Inkling-2-Mini` weights, this cut error by **36% to 43%** compared to both static quantization and nested bit-plane methods at the exact same memory speed, and it needs **zero new custom GPU kernels**.

![EXP-034 Residual-EXL3 Top-2 Gate-Mass Results](assets/chart_02_residual_exl3_topk.svg)

- Read the plain-English story: [writeups/01-residual-exl3-topk.md](writeups/01-residual-exl3-topk.md) | Quantization Recipe + Real 24L `exllamav3` Update: [recipes/exp034_residual_exl3_topk.md](recipes/exp034_residual_exl3_topk.md)
- Repro script: [scripts/exp034_residual_exl3_topk.py](scripts/exp034_residual_exl3_topk.py) | Raw log: [results/exp034_inkling2_mini.log](results/exp034_inkling2_mini.log)

### 2. Fixing coding-agent JSON speedups, MoE pruning, and Blackwell silicon stalls (`EXP-031`, `032`, `023`, `030`, `027`)

![Coding Agent JSON Speedups and Blackwell Silicon Wins](assets/chart_03_coding_and_silicon.svg)

- **Fixing coding-agent speedups inside JSON tool calls (`EXP-031` + `EXP-032`):** Coding agents edit files inside JSON tool calls, where backslashes (`\"`, `\n`) break standard text-matching drafters. Indexing both raw text and JSON-escaped text, and capping bursts at 16 tokens so MoE does not thrash, delivered a **75% to 87% speedup** on the real 200,000-word `Inkling-2` tokenizer. Pairing that with a `28K+4K` session-dynamic word shortlist cut vocabulary misses by **78%** overall and **92%** on JSON file edits, with zero loss in output quality.
  - Plain-English story: [writeups/03-json-suffix-and-draft-head.md](writeups/03-json-suffix-and-draft-head.md) | Script: [scripts/exp031_032_json_sam16_and_shortlist.py](scripts/exp031_032_json_sam16_and_shortlist.py) | Raw JSON: [results/exp031_032_rust_tok_results.json](results/exp031_032_rust_tok_results.json)
- **Fixing a tiny math bug that broke expert pruning (`EXP-030`):** Rescaling pruned router weights to sum to 1 broke `Inkling-2` (perplexity spiked from 1.26 to 33.0) because its router does not normalize to 1 in the first place. Leaving the original scale alone fixed it immediately, letting us drop **43.4% of unique experts** in batch checks (1.259 perplexity) and cut **30.3% of MoE memory traffic** during normal single-user generation.
  - Plain-English story: [writeups/02-freeride-decoupled-k2.md](writeups/02-freeride-decoupled-k2.md) | Script: [scripts/exp030_freeride_k1k2_rscale.py](scripts/exp030_freeride_k1k2_rscale.py) | Raw log: [results/exp030_inkling2_mini.log](results/exp030_inkling2_mini.log)
- **Hiding multi-GPU wait time & streaming huge tables from system RAM (`EXP-023` + `EXP-027`):** Splitting prompt chunks into two streams so one half computes while the other talks over PCIe hid **78% to 91%** of multi-GPU wait time at the 300 W cap (**+33% to +50%** speedup, 100% bit-exact). Streaming massive 189 GB conditional lookup tables from DDR5 over PCIe Gen5 added only **1.66%** decode stall and **0.04%** prompt-read stall (and pinning CPU reads to 16 physical cores ran **2.51x faster** than 32 hyperthreads: 43.5 vs 17.3 GB/s).
  - Plain-English story: [writeups/05-sm120-pingpong-and-ddr5-engram.md](writeups/05-sm120-pingpong-and-ddr5-engram.md) | Raw silicon log: [results/server1_sm120_microbench_results.txt](results/server1_sm120_microbench_results.txt)

---

## Honest Kill-Tests & The 58-Second 4th Loop Fix

Publishing dead ends saves everybody time. Every one of these sounded great on paper and got tested honestly on real hardware, alongside one tiny 1 MB patch that actually worked:

![Honest Kill-Tests and the 58-Second 4th Loop Fix](assets/chart_04_honest_kills.svg)

- **Stabilizing a 4th reasoning loop in 58 seconds (`EXP-022-Arm3`, WIN):** Running a 3-loop model (`Inkling-2-Mini`) for a 4th loop normally blows up its output (perplexity spikes from 2.10 to 3.19). Adding a tiny **1 MB gated damper** at the loop boundary and training it for 58 seconds stabilized the 4th loop completely and brought perplexity down to **2.08**, beating the stock 3-loop model.
- **Looped Qwen3.8-27B 4-arm control (`EXP-014`, HOLD):** People on X argued over whether a looped adapter's gains came from looping or just regular fine-tuning. We ran all 4 controls on Colab L4. **90.1%** of the perplexity gain came from the single-pass LoRA with zero looping; looping added **9.9%** (mostly recovering final-answer accuracy) at a steep speed cost.
- **Custom low-op unpack kernels on Blackwell (`EXP-025` FITQ, KILL):** Replacing EXL3's 5.26-op unpack with a 0.97-op unpack looked huge on paper, but on real 188-SM RTX PRO 6000 silicon the Tensor Core speedup at batch 4 to 64 was only **1.02x to 1.04x**. Blackwell has so much spare math behind memory bandwidth that writing a brand-new PTX format for speed is not worth it.
- **Tree speculative decoding on MoE (`EXP-026` UBTree, KILL):** Checking 14 tree tokens instead of an 8-token chain raised accepted tokens by 16.1%, but woke up 20.8% more MoE experts, ending at **-1.7% net speed**. Our JSON suffix drafter (`EXP-031`) beat it cleanly without touching attention masks.
- **Pass-1 loop gates (`EXP-015`), hidden-state LoopCD (`EXP-017`), static frequency quant tiers (`EXP-018`), and Q-only loop KV tying (`EXP-022-KV`):** All tested on real `Inkling-2-Mini` BF16 weights and cleanly killed. Full breakdown in [writeups/04-looped-models-and-honest-kills.md](writeups/04-looped-models-and-honest-kills.md).

---

## Full Scorecard (For Engineers)

<details>
<summary>Click to expand the 13-experiment empirical summary table</summary>

| ID | Idea | Hardware Tested | Key Measured Result | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| `EXP-023` | 2-Stream Ping-Pong P2P Prefill | 2x RTX PRO 6000 (`sm_120`, 300 W) | 77.5% to 90.8% P2P hidden; +32.6% BF16 / +50.2% FP8 net | **PASS** |
| `EXP-034` | Residual-EXL3 Top-2 Gate-Mass | 1x RTX PRO 6000 (`Inkling-2-Mini` BF16) | -35.6% to -43.3% KL, -41.7% MSE vs baselines at 2.50 bpw | **PASS** |
| `EXP-030` | Free-Ride Decoupled `k2` + Adaptive-K | 1x RTX PRO 6000 (`Inkling-2-Mini` BF16) | `k2/p75` KL 3.30 -> 0.0095 (PPL 1.259); B=1 -30.3% MoE bytes | **PASS** |
| `EXP-027` | Hugepage DDR5 Engram Pipeline | Threadripper 9955WX + RTX PRO 6000 | +1.66% decode stall, +0.04% PF16k stall (16c = 2.51x vs 32t) | **PASS** |
| `EXP-031` | Dual Raw+JSON Suffix Automaton (`B=16`) | Real 200K `Inkling-2` Rust BPE | 65.9% to 77.0% JSON accept; +74.6% to +86.8% vs Vanilla `B=32` | **PASS** |
| `EXP-032` | `28K+4K` Session-Dynamic Draft Head | Real 200K `Inkling-2` Rust BPE | -78.0% overall miss cut (-92.2% JSON edits), 70.3 MB/GPU FP8 | **PASS** |
| `EXP-022-Arm3` | 1 MB Layer-17 `K=4` Residual Damper | 1x RTX PRO 6000 (`Inkling-2-Mini` BF16) | Trained in 58s; `K=4` PPL 3.192 -> 2.081 (beats stock `K=3` 2.101) | **PASS** |
| `EXP-014-Ctrl` | `Qwen3.8-27B` 4-Arm Loop Control | Colab L4 (4-bit) | 90.1% of NLL win is `T=1` LoRA; true loop adds 9.9% (+0.0056) | **HOLD** |
| `EXP-025` | `sm_120` FITQ vs EXL3 Unpack SASS | 1x RTX PRO 6000 (`sm_120` cold-L2) | `M=4..16` FP8 TC only 1.043x (`M=64`: 1.020x) | **KILL** |
| `EXP-026` | `UBTree` Speculative Tree on MoE | 1x RTX PRO 6000 (`Inkling-2-Mini` BF16) | `E[tau]` 1.161x vs +20.8% unique experts (-1.74% net BW) | **KILL** |
| `EXP-022-KV` | `BeNice!` Q/O LoRA Loop KV Tying | 1x RTX PRO 6000 (`Inkling-2-Mini` BF16) | KL 0.0874 -> 0.0459, top-1 95.04% (missed <=0.04 / >=96%) | **KILL** |
| `EXP-015/17/18` | Pass-1 Gate / Hidden LoopCD / Zipf Tiers | 1x RTX PRO 6000 (`Inkling-2-Mini` BF16) | AUROC 0.40-0.53; -0.0026 nats; -161% iso-active MSE | **KILL** |

</details>

---

## Latest Real Blackwell `sm_120` & Real-Weights GPU Kill-Tests (14 Total GPU Wins · 10 Kills/Holds)

We just ran 10 more experiments directly on our `2x RTX PRO 6000 (300 W)` silicon and real `Inkling-2-Mini` / live 594B `Inkling-2-Small` weights — **7 clear GPU passes, 1 honest real-weights kill, and 1 nuanced live 594B finding**:

![Real Blackwell sm_120 GPU Proofs: GDN INT8, Fused AttnRes and H-Mend](assets/chart_06_overnight_breakthroughs.svg)

- **`EXP-061` (`Qwen4-35B` Real `sm_120` Chunk-WY Prefill + 30L Cold-L2 Triton GDN `Native INT8` vs `BF16`, PASS):** Verified hardware `max_smem_optin = 101,376 B` (`99.0 KiB`) directly on `sm_120` (Hopper `147 KiB` FLA crashes OOR; our `80 KiB` tile is legal!). Real `sm_120` Chunk-WY (`BT=64`) 30L GDN prefill hit **`122,453 tok/s` (`177x–181x` faster than sequential)** at `4k–32k`. Real cold-L2 30L decode (`>128 MB` L2) with `Native INT8` (`520 KB/L`, `1.97x` smaller than BF16) ran **`1.78x` (`B=16`), `1.89x` (`B=32`), and `1.93x` (`B=64`, `2.713 -> 1.405 ms`, `1,456 GB/s` = `98.3%` GDDR7 ceiling!)** faster than BF16 while hitting `100%` 4,096-step recall (`2.07x` lower error than BF16).
- **`EXP-047` (Real `Inkling-2-Mini` MoE Router Trim, PASS):** Trimming `N=16 -> K_kept=8` on real `Inkling-2-Mini` BF16 weights cut mean unique experts/visit **`40.00 -> 27.75` (`-30.6%` MoE HBM)** with **`100.00%` Top-1 agreement** across all 69 surviving prefix+kept positions (plus executable `0.0` bit-identical 48L proof in [scripts/exp047_live_router_trim_prototype.py](scripts/exp047_live_router_trim_prototype.py)).
- **`EXP-053` (Real Layer-23 Post-RoPE Quest FP8 Min/Max vs Mean-Pool, PASS):** On real `Inkling-2-Mini` Layer-23 post-RoPE K/Q (`T=3,347`, 10% page budget = `10x` KV compression), naive post-RoPE mean-pooling collapsed needle head capture to **`12.5%`** (RoPE phase cancellation!), while Quest FP8 Min/Max jumped **`4.0x` (`12.5% -> 50.0%`)**!
- **`EXP-059` (Triton Fused Cached-`inv_rms` Block-AttnRes + PreNorm + 2-GPU PCIe5 P2P, PASS):** Ran **`10.1x to 10.4x` faster** than unfused PyTorch (`61.8 -> 5.9 us`, `max_diff = 0.00000` at `B=1`, real 2-GPU PCIe5 P2P `8.4 us`).
- **`EXP-046` (`c=128+1` MoE Weight Piggybacking on Real `sm_120`, PASS):** Slipping `B=1` decode into a 128-token prefill chunk activated **`+0` extra experts (`267/267`)** and hid **`73.8% to 76.9%`** of decode latency inside prefill (`+0.135 ms` vs `0.517 ms` solo).
- **`EXP-063` (`H-Mend` Tail-6 FP8 `r=16` on Real `Inkling-2-Mini` 2b `WHT128` Weights, PASS):** Cut held-out KL divergence by **`-21.5%`** vs 2.0b Base and **`-14.8%`** vs Unweighted SVD (`2.6x` stronger KL cut than Unweighted SVD) using only `0.26 GiB/GPU` on Tail-8!
- **`EXP-042-Norm` (Input `||x||_2` Middle-Layer MoE Prefill Skip on Real `Inkling-2-Mini`, PASS):** While zero-shot `attn_delta`/`router_energy` heuristics failed, plain input hidden-state norm `||x||_2` cut 30%–40% MoE prefill skip KL by **`-67% to -70%`** vs random (`KL = 0.00455–0.00625`, **`99.34%–99.51%` Top-1**, beating the `||MoE(x)||_2` oracle at 40%!).
- **`EXP-038` (`SLOT` Test-Time Prompt Delta on Real `Inkling-2-Mini`, HONEST KILL):** Only `-0.0042 nats` average (4/6 prompts regressed!) at `11.12 ms` adaptation time on a 200K vocab `lm_head`. Cleanly killed.
- **`EXP-065/066` (Live 594B `Inkling-2-Small` Endpoint):** Live 594B Greedy already scored **`10/10` (`100%`)** on competition math in `25.5 s`, proving that unconditional LLM verification (`2.81x`) loses to Parallel BoN-3 (`2.50x`) unless strictly gated by zero-cost internal entropy; `EXP-065` cut prompt tokens **`-89.6%`** (`-33.1%` wall-clock on completed `C1`).
- *(Honest `EXP-034` update: real `exllamav3` `mcg` 24-layer testing confirmed single-piece beats two-piece at `2.25–2.50 bpw`; `EXP-034` shines specifically when locked to a uniform `2.00b` base.)*

Verbatim real-silicon GPU logs: [results/exp061_059_046_sm120_silicon.log](results/exp061_059_046_sm120_silicon.log) | [results/exp063_038_042_inkling2_mini.log](results/exp063_038_042_inkling2_mini.log) | [results/exp047_053_061a_sm120_gpu.log](results/exp047_053_061a_sm120_gpu.log) | [results/exp065_066_live_594b.json](results/exp065_066_live_594b.json)

![Wave-5 Frontier Proofs: Live-Router Trim and Qwen4-35B Hybrids](assets/chart_05_wave5_frontiers.svg)

1. **Bit-Exact Blackwell Kernel Stack (`EXP-059`, `060`, `062`):** Re-anchored honestly to our live `2x RTX PRO 6000` serving numbers (`146.8 -> 182.8` 1x Sampled, `234.6 -> 280.8` 1x Code, `381.2 -> 440.8 tok/s` 3x Code, `+15.6% to +24.5%` before FSM/Router Trim) via fused One-Shot P2P + Cached-`inv_rms` Block-AttnRes, 3-stage `cp.async` + 0-SMEM warp-`H_128` epilogue, and a 6-bucket Single-Graph Persistent Indirect MoE Pool.
   - Plain-English story: [writeups/09-blackwell-kernels-and-hmend-repair.md](writeups/09-blackwell-kernels-and-hmend-repair.md) | Upstream PR Blueprints & 68-Exp Ledger: [recipes/pr-blueprints-and-master-roadmap.md](recipes/pr-blueprints-and-master-roadmap.md)
2. **Hardware-Legal `Qwen4-35B-A3B` Breakthrough (`EXP-061` + `EXP-050` + `EXP-054` + `EXP-067`):** Caught the `101,376 B` `sm_120`/`sm_121` shared-memory crash in Hopper GDN kernels (`49-65x` 32k prefill via `80 KiB` Chunk-WY tiling), killed `SR-INT6` (`0%` early recall) & `2D HBM EF` (`1.38x` bloat), and proved **`Chunk K=6 Native INT8` (`520 KB/L`, `1.97x` < BF16, `0` HBM EF, `0` bit-unpack)** hits **`100.0%` 4,096-step recall** at **`2.07x` lower error than raw BF16** (crushing `FP8` by `11.8x`!). Paired with `SealKV-3b` (`20.37 -> 4.39 GiB` 1M slot), `EXP-054` (`1.65x` dense-weight cut), and `EXP-067` `DFlash2` KV decoupling.
   - Plain-English stories: [writeups/06-qwen4-35b-and-hybrid-serving.md](writeups/06-qwen4-35b-and-hybrid-serving.md) & [writeups/09-blackwell-kernels-and-hmend-repair.md](writeups/09-blackwell-kernels-and-hmend-repair.md)
3. **`H-Mend` Tail-8 (`EXP-063`) + `CortexScrub` (`EXP-065`) + `PivotCheck` (`EXP-066`):** `H-Mend` FP8 `r=16` on `L40-47` recovers `+50.7%` ID / `+37.8%` OOD MSE under `WHT128` in only **`0.26 GiB/GPU`** (fits GPU 0's `2.31 GiB` free VRAM today!). `CortexScrub` fixes dead-end memory poisoning on both `Qwen4` DeltaNet (`0.0` exact rewind) and `Inkling-2-Small` (catching & fixing the 40-layer SWA-1024 overwrite bug via a `40 MiB` DDR5 snapshot!).
   - Plain-English story: [writeups/10-cortexscrub-and-2026-architecture-map.md](writeups/10-cortexscrub-and-2026-architecture-map.md) | Runnable proof (`--self-test`): [scripts/exp065_cortexscrub_and_pivotcheck.py](scripts/exp065_cortexscrub_and_pivotcheck.py)
4. **Live-Router Causal MoE Trim (`EXP-047`, 100% Bit-Exact) + Pre-Layer-0 FSM Pruning (`EXP-055`) + Dual-Rig Async Collaboration (`EXP-058`):** All three now ship with **standalone self-tested Python prototypes** (`--self-test` `exit 0`):
   - `EXP-047` (`+43.3%` PRO 6000 / `+53.0%` Spark on `N=16`, `max_abs_diff == 0.0`): [scripts/exp047_live_router_trim_prototype.py](scripts/exp047_live_router_trim_prototype.py)
   - `EXP-055` (`500/500` exact rollback, `+65%` JSON / `+25.6%` blended): [scripts/exp055_prelayer0_fsm_pruner.py](scripts/exp055_prelayer0_fsm_pruner.py)
   - `EXP-058` (`2x Spark` + `2x PRO 6000` `1.85x` agent wall-clock, `+9.6 pp` pass@1, `0` stale hits): [scripts/exp058_spark_async_prefetch_daemon.py](scripts/exp058_spark_async_prefetch_daemon.py)
   - Plain-English stories: [writeups/07-wave5-live-router-trim-and-tail-precision.md](writeups/07-wave5-live-router-trim-and-tail-precision.md) & [writeups/08-wave6-dual-rig-and-grammar-pruning.md](writeups/08-wave6-dual-rig-and-grammar-pruning.md)
5. **Honest Physics Kills Caught Before Writing CUDA:** 128 MB L2 Expert Pinning (`EXP-045`), `K=1 -> K=3` Loop Self-Drafting on Sparse MoE (`EXP-043`), 16-Channel Dynamic `down_proj` Skipping (`EXP-057`), `SR-INT6` & `1D-EF` GDN (`EXP-061b`), and `ByteFork` Mode A co-resident VRAM OOM (`EXP-064`).

All deterministic physics & simulation scripts live in [scripts/physics/](scripts/physics/) (verbatim logs: [results/wave5_physics_and_sims.txt](results/wave5_physics_and_sims.txt) and [results/wave7_8_simulations.txt](results/wave7_8_simulations.txt)).

---

## License & Upstream Plan

Everything original here is **Apache-2.0**. When an optimization fits cleanly into `TensorFold`, `MiaAI-Lab`, or `vLLM`, I will also open narrow upstream PRs there. Feel free to run any script in `scripts/`, explore the live dashboard at [zreich.github.io/local-ai-lab](https://zreich.github.io/local-ai-lab/), open an issue if you find a bug, or port an idea to your own engine.
