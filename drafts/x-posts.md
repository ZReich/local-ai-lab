# Draft X Posts (Ready to Copy / Tweak)

Written in plain English, short sentences, no hype, no emoji walls. Link each post to the matching write-up in `https://github.com/ZReich/local-ai-lab`.

---

## Post 1: Real Silicon Receipts on Looped Models (Myth-Busting + 1 MB Fix)

> Spent the day running real kill-tests on looped models and a bunch of recent local AI ideas before writing any big CUDA patches. Sharing both what worked and what flopped so nobody else wastes a week on it.
>
> First, we ran `@Daniel00Higgins`'s 4-arm control on `Qwen3.8-27B` + `Looped-Qwen3.8-27B` on Colab L4:
> - Single-pass `T=1` LoRA (zero looping, zero extra latency): **90.1%** of the total perplexity gain.
> - True `T=2` loop: **9.9%** (+0.0056 nats). It did help recover final-answer accuracy that the LoRA drifted on, so looping is real, just not worth a 40% speed hit unless you gate it carefully.
>
> Then we tested 7 ideas on real `Inkling-2-Mini` BF16 weights on 2x RTX PRO 6000 (`sm_120`):
> - **Worked:** A 1 MB gated damper at layer 17 (inspired by `@tryingET`) trained in 58 seconds stabilized a 4th loop completely (perplexity dropped from 3.19 down to 2.08, beating stock 3-loop at 2.10).
> - **Killed:** `UBTree` speculative trees woke up +20.8% more MoE experts for only +16.1% accepted tokens (-1.7% net speed). And `FITQ`'s 0.97-op unpack only beat EXL3 by 1.04x on Blackwell Tensor Cores at M=4..16 because 188 SMs hide register unpack behind memory bandwidth anyway.
>
> Full scripts and raw logs are up in my new open lab repo: https://github.com/ZReich/local-ai-lab

---

## Post 2: Our First Original Invention (`RESIDUAL-EXL3-TOPK`)

> You cannot bit-split EXL3 weights because the trellis state breaks if you slice off the lower bits.
>
> So we tried something simpler: store each MoE expert as two normal EXL3 tensors (a fast 2-bit base plus a second precision residual) and only run the second tensor on the top 2 highest-weight experts per token, plus the ~2% of experts that handle thinking exit tags.
>
> Same exact memory speed (2.50 bits per active weight) and zero new CUDA kernels.
>
> Tested head-to-head on real `Inkling-2-Mini` weights:
> - **43.3% lower KL error** than nested bit-planes (`Any-Rate` style)
> - **35.6% to 39.5% lower KL error** and **41.7% lower layer MSE** than static 2.5-bit rotated quantization
> - **54.6% lower error on coding prompts**, and perplexity actually matched the unquantized BF16 model (1.450 vs 1.453)
>
> Pretty clean result for zero new PTX. Write-up, script, and raw log here: https://github.com/ZReich/local-ai-lab/blob/main/writeups/01-residual-exl3-topk.md

---

## Post 3: Fixing Expert Pruning + Coding Agent JSON Speedups (Shoutout to TensorFold & MiaAI-Lab)

> Two fun wins we just proved for running giant MoE models locally on 2x RTX PRO 6000 and 2x DGX Spark (huge credit to `@ashxhart`'s TensorFold and `@MiaAILab` for the base stack we are building on):
>
> **1. Fixing a tiny math bug in expert pruning (`EXP-030`):**
> Aggressive expert pruning (`k2/p75`) had been blowing up long-context needle tests because standard pruning rescales the remaining router weights to sum to 1. Turns out `Inkling-2` uses un-normalized sigmoid router weights, so rescaling wrecked the output (KL 3.30, PPL 33.0).
> Leaving the original scale alone (`arXiv:2609.04575` style) dropped KL to **0.0095** (PPL 1.259, 96.9% needle match) while cutting **43% of unique experts**. Same fix cut single-stream MoE traffic by **30.3%** at KL 0.012, which is huge on DGX Spark memory bandwidth.
>
> **2. Fixing coding-agent suffix drafting inside JSON (`EXP-031` + `EXP-032`):**
> `@bebuu_ai` pointed out that suffix drafters break inside JSON tool calls because `\"` and `\n` split tokens differently. Indexing both raw and JSON-escaped text, capping bursts at 16 tokens (32 wakes up too many MoE experts), and using a 28K+4K session-dynamic draft head cut vocab misses **92%** on JSON edits and beat vanilla suffix decoding by **75% to 87%**.
>
> All scripts and raw logs are public here (and we will send clean PRs upstream where they fit): https://github.com/ZReich/local-ai-lab
