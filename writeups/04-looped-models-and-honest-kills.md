# Looped Models, a 1 MB 4-Loop Fix, and 6 Honest Dead Ends

## Why We Publish Kills

Most AI threads only post cherry-picked wins. Half the value of running a fast kill-test lab is catching ideas that look great on paper and fail on real weights, before anyone spends two weeks writing custom CUDA for them.

Here is everything we tested on looped models (`Qwen3.8-27B` and `Inkling-2-Mini`) and MoE inference — one surprising win, and six clean kills.

---

## The Surprising Win: Fixing 4-Loop Instability in 58 Seconds (`EXP-022-Arm3`)

`Inkling-2-Mini` is natively trained to loop its middle layers 3 times (`K=3`). If you simply tell it to run a 4th loop (`K=4`), the hidden states drift out of distribution and output quality falls off a cliff (perplexity spikes from **2.101 to 3.192**, and top-1 agreement drops to 81.5%).

Inspired by `@tryingET`'s `Inkblot-2-mini` observations, we froze the entire 53 GB model, attached a tiny **1.0 MB (`0.50M` param) RMSNorm-gated residual damper** at the layer-17 loop boundary, and trained it for just **100 steps (58 seconds)** on a single RTX PRO 6000.

**Result:** Perplexity dropped from **3.192 down to 2.081** (KL dropped 99.3% to 0.0112, top-1 hit 97.52%), strictly beating the stock 3-loop model (`2.101`).

---

## Six Honest Kills (What Did Not Beat the Bar)

### 1. Looped `Qwen3.8-27B` 4-Arm Control (`EXP-014` Pre-Training Check)
After Jason Titus's looped DeepSeek adapter sparked a wave of community loop adapters, `@Daniel00Higgins` raised a sharp question on X: how much of `Looped-Qwen3.8-27B`'s gain actually comes from looping, versus just single-pass LoRA fine-tuning?

We ran all 4 controls on Colab L4 (4-bit, exact layer-replay parity `max|diff| = 0.000000`) across 8 math and coding reasoning prompts:
- Stock `T=1`: NLL `0.5700` (PPL `1.768`)
- Single-pass `T=1` + LoRA (zero looping, zero latency cost): NLL `0.5193` (PPL `1.681`) -> **90.1% of the total gain**
- Looped `T=2` + LoRA: NLL `0.5137` (PPL `1.671`) -> **9.9% true loop gain (+0.0056 nats)**

To be fair, looping was real: the `T=1` LoRA slightly overfit thinking prose and drifted on final answers (`0.1573 -> 0.1754`), and the `T=2` loop pulled final-answer NLL back down (`0.1664`). Still, paying 35% to 50% extra latency for 10% of the NLL gain is a bad trade unless you gate looping only to hard tokens.

### 2. Custom `FITQ` 0.97-Op Unpack on Blackwell Tensor Cores (`EXP-025`)
Replacing EXL3's 5.26-op trellis unpack with a 0.97-op unpack looked huge on paper. On real 188-SM RTX PRO 6000 silicon (SASS-verified, cold L2 at 1,481 GB/s):
- At `M=1` SIMT decode, FITQ won **1.24x** on the kernel (~5% max end-to-end by Amdahl's Law).
- At **`M=4..16` FP8 Tensor Core**, speedup was only **1.043x**, shrinking to **1.020x at `M=64`**.
Blackwell's 188 SMs have ~20+ spare integer ALU ops per weight hidden behind GDDR7 latency. Clean kill — saved weeks of custom PTX work.

### 3. `UBTree` Speculative Trees on MoE (`EXP-026`)
Testing 14-node confidence-gated width-2 trees vs 8-token chains on 140 `T=0.7` anchors on `Inkling-2-Mini`: sibling branches really do share experts (51.3% overlap, so +65.7% nodes only woke up +20.8% unique experts). **However**, accepted tokens only rose **1.161x** (3.40 -> 3.95), giving a **-1.74% net bandwidth slowdown**. Our JSON suffix drafter (`EXP-031`) won cleanly with much simpler code.

### 4. `BeNice!` Q/O-Only Loop KV Tying (`EXP-022` Arms 1–2b)
Trying to tie Pass 0, 1, and 2 global KV caches (cutting global KV in half) using a 0.69 MB rank-16 Q-rotation LoRA cut KL by 47.5% (0.0874 -> 0.0459, top-1 95.04%), just missing our `KL <= 0.04 / top-1 >= 96%` bar. Adding O-proj LoRA did not help because Pass-2 Value vectors drift too far (`cos = 0.700`) for Q/O rotation alone.

### 5. Untrained Pass-1 Depth Heuristics (`EXP-015`) & Hidden-Space LoopCD (`EXP-017`)
- **`EXP-015`:** The top 20% hardest tokens really do hold **85.6%** of the `K=1 -> K=3` gain, **but** all 5 cheap Pass-1 heuristics (`step_l2`, `step_rel`, `cos_dist`, `hidden_norm`, `router_entropy`) scored **0.40 to 0.53 AUROC** (coin flip). Dynamic looping needs a trained gate.
- **`EXP-017`:** Confirmed `@MichaelHutu`'s monotonic `omega` law (`0.0 -> 0.0 -> 0.10 -> 0.30` as quantization drops to 2-bit), but hidden-space NLL rescue was tiny (-0.0026 nats).

### 6. Static Zipf Expert Quant Tiers (`EXP-018`)
Static hot/warm/cold bit allocation (`3b/2b/1b`) only cut MSE by 9% while *increasing* active bytes by 12%, and collapsed **-161%** when forced to iso-active bytes. Our dynamic per-token `EXP-034` (`-41.7%` MSE at iso-active bytes) completely replaces it.

---

## Reproduction Scripts & Raw Logs

- `Qwen3.8-27B` 4-arm control: [scripts/exp014_qwen38_27b_4arm_control.py](../scripts/exp014_qwen38_27b_4arm_control.py)
- `EXP-022` KV-tying + 1 MB `K=4` damper: [scripts/exp022_benice_and_k4_damper.py](../scripts/exp022_benice_and_k4_damper.py) | [results/exp022_inkling2_mini.log](../results/exp022_inkling2_mini.log)
- `EXP-026` UBTree: [scripts/exp026_ubtree_replay.py](../scripts/exp026_ubtree_replay.py) | [results/exp026_inkling2_mini.log](../results/exp026_inkling2_mini.log)
- `EXP-015/017/018` logs: [results/exp015_017_018_inkling2_mini.log](../results/exp015_017_018_inkling2_mini.log)
- `EXP-025` `sm_120` SASS logs: [results/server1_sm120_microbench_results.txt](../results/server1_sm120_microbench_results.txt)
