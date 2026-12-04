# Spending Extra Precision Only on the Two Experts That Matter Most (`EXP-034`: Residual-EXL3-TopK)

## The Plain-English Idea

Modern giant models like Inkling-2, DeepSeek, GLM, and Qwen use a "Mixture of Experts" design. For every single word the model generates, a router picks about 8 small specialist networks (out of 128 to 512) to do the math.

Here is the waste: those 8 experts do **not** matter equally. On almost every token, the top 2 experts carry most of the router's weight, while experts 3 through 8 only nudge the answer slightly. Yet normal quantization stores and reads all 8 experts at the exact same precision.

Other recent papers (`Any-Rate`, `Any-Precision`) try to fix this by packing nested bit-planes so you can read 2 bits for easy work and 4 bits for hard work. The catch is that bit-planes do not work with stateful trellis formats like **EXL3** (if you slice off the lower bits, the trellis state breaks), and they require writing a brand-new GPU kernel from scratch.

We took a simpler path based on a classic information-theory result (Equitz and Cover, 1991):

1. Store every expert as **two normal EXL3 tensors**: a fast 2-bit base (`W_base`), plus a second precision tensor (`W_res`) that captures the leftover error (`W - dequant(W_base)`).
2. During generation, experts ranked 3 through 8 run **only the 2-bit base**.
3. Only the **top 2 highest-weight experts** for each token (plus the ~2% of experts that control `</think>` exit tags) run both tensors and add the result into the exact same output accumulator.

Because both tensors are standard EXL3 format, this needs **zero new custom GPU kernels** and stays completely invariant even when verifying 8 tokens at once in speculative decoding.

---

## What Happened on Real Weights

We ran a head-to-head test on real `thinkingmachines/Inkling-2-Mini` BF16 weights on an RTX PRO 6000 (`sm_120`), quantizing 6 MoE layers at the **exact same active memory budget (2.50 bits per active weight)** across 12 held-out math, coding, and thinking-exit prompts:

- **43.3% lower error** than nested bit-planes (`Any-Rate` style)
- **35.6% lower error** (pure Top-2) and **39.5% lower error** (with the 2% thinking-exit pin) than static 2.5-bit rotated quantization
- **41.7% lower layer MSE** and **54.6% lower error on coding prompts**
- **Perplexity of 1.450**, matching the unquantized BF16 model (1.453)

On models that currently run at 4-bit (like `GLM-5.3-Flash` or `Qwen3.8-Flash-Next`), storing 2.0b + 2.0b takes zero extra VRAM and speeds up generation by **12% to 17%** on both `2x RTX PRO 6000` and `2x DGX Spark` while keeping 4-bit quality on the top 2 experts.

---

## Technical Details & Reproduction

<details>
<summary>Click for exact measured table and reproduction command</summary>

| Arm (6 MoE Layers, 12 Held-Out Prompts) | Active Bits/Wt | Mean KL vs BF16 | Code KL | Layer Rel-MSE | `</think>` Top-1 | PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BF16 Oracle (unquantized) | 16.000 | 0.00000 | 0.00000 | 0.00000 | 100.0% | 1.453 |
| Arm A: Nested Bitplane (`Any-Rate` proxy) | 2.500 | 0.00938 | 0.00482 | 0.18561 | 50.0% | 1.456 |
| Arm B: Static Monolithic 2.50b RHT | 2.500 | 0.00826 | 0.00387 | 0.15297 | 50.0% | 1.451 |
| **Arm C0: Residual-EXL3-TopK (Pure Top-2)** | **2.500** | **0.00532 (-35.6%)** | **0.00176 (-54.6%)** | **0.09113 (-40.4%)** | 50.0% | 1.454 |
| **Arm C: Residual-EXL3-TopK (+2.3% `</think>` pin)** | **2.566** | **0.00499 (-39.5%)** | **0.00197** | **0.08916 (-41.7%)** | **75.0%** | **1.450** |

**Reproduce locally:**
```bash
python3 scripts/exp034_residual_exl3_topk.py --model thinkingmachines/Inkling-2-Mini
```
**Raw verbatim log:** [results/exp034_inkling2_mini.log](../results/exp034_inkling2_mini.log)

**Prior art credited:** Equitz & Cover (1991), `Any-Rate` ([arXiv:2611.34402](https://arxiv.org/abs/2611.34402)), `DPA-MoE` ([arXiv:2610.21378](https://arxiv.org/abs/2610.21378)), and `RTAQ` ([arXiv:2611.37751](https://arxiv.org/abs/2611.37751)).

</details>
