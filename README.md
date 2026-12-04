# Local AI Lab

Running giant open-source AI models on local workstation hardware is way more fun than paying cloud APIs, and there is still a ton of performance left on the table.

This repo is my open lab notebook. I test new ideas for making big local models (DeepSeek, GLM, Qwen, MiniMax, and Inkling) faster and smarter on two real home/workstation rigs:

- **Main box:** 2x NVIDIA RTX PRO 6000 Blackwell Max-Q (192 GiB VRAM, 300 W power cap per card, 384 GB DDR5 RAM)
- **Compact box:** 2x NVIDIA DGX Spark GB10 (256 GB unified memory, 200G network link)

Every idea here gets tested on real weights and real silicon before we spend weeks writing production C++ or CUDA. Half the value of a lab is killing bad ideas fast, so I publish both the wins and the dead ends with full raw logs and runnable scripts.

Built standing on the shoulders of `ashhart/TensorFold`, `MiaAI-Lab`, and a bunch of sharp independent builders on X. Full attribution lives in [CREDITS.md](CREDITS.md).

---

## What Actually Worked (Tested on Real Hardware)

Each write-up starts in plain English so you do not need a PhD to follow what happened, then puts the exact math and commands at the bottom if you want to reproduce it.

### 1. Spending extra precision only on the two experts that matter most
Big "Mixture of Experts" models pick about 8 small specialist networks for every word they generate, but the top 2 specialists do most of the heavy lifting. Instead of storing all 8 at the same quality, we store a fast 2-bit base plus a second precision layer that only turns on for the top 2 experts.

On real `Inkling-2-Mini` weights, this cut error by **36% to 43%** compared to both static quantization and nested bit-plane methods at the exact same memory speed, and it needs **zero new custom GPU kernels**.
- Read the plain-English story: [writeups/01-residual-exl3-topk.md](writeups/01-residual-exl3-topk.md)
- Repro script: [scripts/exp034_residual_exl3_topk.py](scripts/exp034_residual_exl3_topk.py) | Raw log: [results/exp034_inkling2_mini.log](results/exp034_inkling2_mini.log)

### 2. Fixing a tiny math bug that broke expert pruning
When you drop weak experts to speed up a model, the standard move is to rescale the remaining weights so they add back up to 1. Turns out `Inkling-2` does not normalize its router weights to 1 in the first place, so rescaling them blew up accuracy (perplexity jumped from 1.26 to 33.0).

Leaving the original scale alone fixed it immediately. That lets us drop **43% of unique experts** in batch verification (matching the unpruned model at 1.259 perplexity) and cut **30% of MoE memory traffic** during normal single-user generation.
- Read the plain-English story: [writeups/02-freeride-decoupled-k2.md](writeups/02-freeride-decoupled-k2.md)
- Repro script: [scripts/exp030_freeride_k1k2_rscale.py](scripts/exp030_freeride_k1k2_rscale.py) | Raw log: [results/exp030_inkling2_mini.log](results/exp030_inkling2_mini.log)

### 3. Fixing coding-agent speedups inside JSON tool calls
Coding agents spend most of their time editing files inside JSON tool calls. Standard text-matching drafters fall apart there because JSON adds backslashes (`\"`, `\n`) that break how the model splits words. On top of that, drafting 32 tokens at once on a big MoE model wakes up too many experts and actually runs slower than normal.

Indexing both raw text and JSON-escaped text, and capping bursts at 16 tokens, flipped it into a **75% to 87% speedup** over standard suffix matching on the real 200,000-word `Inkling-2` tokenizer. Pairing that with a small dynamic vocabulary list (28,000 common words + 4,000 words from the current prompt) cut vocabulary misses by **78%** overall and **92%** on JSON file edits, with zero loss in output quality.
- Read the plain-English story: [writeups/03-json-suffix-and-draft-head.md](writeups/03-json-suffix-and-draft-head.md)
- Repro script: [scripts/exp031_032_json_sam16_and_shortlist.py](scripts/exp031_032_json_sam16_and_shortlist.py) | Raw JSON: [results/exp031_032_rust_tok_results.json](results/exp031_032_rust_tok_results.json)

### 4. Hiding multi-GPU wait time and streaming huge lookup tables from system RAM
On a 2-GPU workstation, reading a long prompt stalls both cards while they trade data over PCIe. Splitting chunks in half so one half computes while the other half talks hid **78% to 91%** of that wait time right at the 300 W power limit, giving a **33% to 50%** speedup on real Blackwell GPUs with bit-exact results.

We also tested streaming massive conditional memory tables (like DeepSeek-V4.1's 189 GB Engram table) from system DDR5 RAM over PCIe Gen5. Total exposed stall was **1.66%** during generation and **0.04%** during long prompt reads. Fun hardware catch: pinning CPU reads to 16 physical cores ran **2.51x faster** than using all 32 hyperthreads (43.5 GB/s vs 17.3 GB/s).
- Read the plain-English story: [writeups/05-sm120-pingpong-and-ddr5-engram.md](writeups/05-sm120-pingpong-and-ddr5-engram.md)
- Raw silicon logs: [results/server1_sm120_microbench_results.txt](results/server1_sm120_microbench_results.txt)

### 5. Stabilizing a 4th reasoning loop in 58 seconds with a 1 MB patch
Running a 3-loop model (`Inkling-2-Mini`) for a 4th loop normally blows up its output (perplexity spikes from 2.10 to 3.19). Adding a tiny 1 MB gated damper at the loop boundary and training it for 58 seconds stabilized the 4th loop completely and brought perplexity down to **2.08**, beating the stock 3-loop model.
- Read the plain-English story: [writeups/04-looped-models-and-honest-kills.md](writeups/04-looped-models-and-honest-kills.md)
- Repro script: [scripts/exp022_benice_and_k4_damper.py](scripts/exp022_benice_and_k4_damper.py) | Raw log: [results/exp022_inkling2_mini.log](results/exp022_inkling2_mini.log)

---

## What We Tested and Killed (Honest Dead Ends)

Publishing dead ends saves everybody time. Every one of these sounded great on paper and failed on real hardware:

- **Looped Qwen3.8-27B 4-arm control (`EXP-014` check):** People on X argued over whether a looped adapter's gains came from looping or just regular fine-tuning. We ran all 4 controls on Colab L4. **90.1%** of the perplexity gain came from the single-pass LoRA with zero looping; looping added **9.9%** (mostly recovering final-answer accuracy) at a steep speed cost. Good to know before spending money training static loop adapters.
- **Custom low-op unpack kernels on Blackwell (`EXP-025` FITQ check):** Replacing EXL3's 5.26-op unpack with a 0.97-op unpack looked huge on paper, but on real 188-SM RTX PRO 6000 silicon the Tensor Core speedup at batch 4 to 64 was only **1.02x to 1.04x**. Blackwell has so much spare math capacity behind memory bandwidth that writing a brand-new PTX format for speed is not worth it.
- **Tree speculative decoding on MoE (`EXP-026` UBTree):** Checking 14 tree tokens instead of an 8-token chain raised accepted tokens by 16.1%, but woke up 20.8% more MoE experts, ending at **-1.7% net speed**. Our JSON suffix drafter (`EXP-031`) beat it cleanly without touching attention masks.
- **Simple heuristics for dynamic loop depth (`EXP-015`), hidden-state LoopCD (`EXP-017`), static frequency quant tiers (`EXP-018`), and Q-only loop KV tying (`EXP-022`):** All tested on real `Inkling-2-Mini` BF16 weights and cleanly killed. Details in [writeups/04-looped-models-and-honest-kills.md](writeups/04-looped-models-and-honest-kills.md).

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

## What We Are Testing Next

Our next round of scripts targets two things most inference benchmarks ignore:

1. **Higher accuracy in less wall-clock time (`EXP-038` + `EXP-037`):** A tiny L2-cached test-time prompt tweak (0.09 ms, zero weight edits) paired with router-churn steering to cut wasted overthinking by 20% to 30%, plus racing 3 parallel streams on shared prefix KV so the fastest correct path wins.
2. **2x faster 1M-token prompt reading (`EXP-040` + `EXP-042`):** Reusing `EXP-009` page anchors as a near-free block-sparse attention filter and skipping MoE FFN on redundant middle-layer tokens with zero KV cache holes.

Deterministic physics models for both are already in [scripts/physics/](scripts/physics/).

---

## License & Upstream Plan

Everything original here is **Apache-2.0**. When an optimization fits cleanly into `TensorFold`, `MiaAI-Lab`, or `vLLM`, I will also open narrow upstream PRs there. Feel free to run any script in `scripts/`, open an issue if you find a bug, or port an idea to your own engine.
