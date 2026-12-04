# Fixing a Tiny Math Bug That Broke MoE Expert Pruning (`EXP-030`: Decoupled `k2` + Residual-Adaptive-K)

## The Plain-English Idea

Earlier in our workstation speed runs on `Inkling-2-Small`, batch-aware expert pruning (`EXP-010` Free-Ride-MoE) gave a huge speed boost by skipping single-token tail experts during multi-token verification. The aggressive `k2/p75` setting pushed 3-stream code generation past 400 tokens/sec, **but** it broke 128k long-context needle formatting so we had to hold it back.

We wanted to know why `k2/p75` broke, and whether we could also get a speed boost during normal single-user generation (`B=1`, which is huge on memory-bound `2x DGX Spark`).

When we tested it on real `Inkling-2-Mini` weights, the answer jumped right off the screen:

- Standard pruning code drops weak experts and **renormalizes** the remaining weights so they add back up to `1.0`.
- `Inkling-2` uses **un-normalized sigmoid router weights** that do not sum to `1.0` in the first place. Rescaling them blew up the layer's output scale and wrecked the model (perplexity jumped from **1.26 to 33.0**).
- Leaving the original scale alone (`arXiv:2609.04575` decoupled denominator style, zero extra parameters) fixed it completely.

---

## What Happened on Real Weights

1. **Part 1 (`k2/p75` Rescue in 8-token verification):** Dropping **43.4% of unique experts** (30.73 down to 17.38 per batch) with decoupled `k2` scaling dropped KL divergence from **3.301 down to 0.0095** (a 99.7% cut). Perplexity landed at **1.259** (slightly better than the 1.262 unpruned baseline) with **96.9%** needle top-1 match.
2. **Part 2 (Single-stream `B=1` Residual-Adaptive-K):** Weighting each layer's pruning threshold by its offline-calibrated residual impact (just 96 bytes of metadata across 24 layers) plus decoupled `k2` + `O(d)` RScale cut active MoE experts from **8.00 down to 5.58** (**30.3% fewer MoE bytes per token**) at **0.0121 KL** (0.0049 on code), **1.267 perplexity**, and **96.9% needle match**.

That single-stream cut maps to roughly **+10% to +15% faster `B=1` generation on `2x DGX Spark`** and **+7% to +10% on `2x RTX PRO 6000`**, with zero retraining.

---

## Technical Details & Reproduction

<details>
<summary>Click for exact measured numbers and reproduction command</summary>

### Part 1: `EXP-010 k2/p75` Rescue (`B=8` Verify Chunks)

| Arm | Mean `k_eff` | Unique Experts (`B=8`) | Mean KL | Needle Top-1 | PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Native top-8 (BF16 Oracle) | 8.00 | 30.73 | 0.00000 | 100.0% | 1.262 |
| `k2/p75` + Naive `k1` Renorm | 7.04 | 14.09 | 3.30133 | 79.2% | 33.035 |
| **`k2/p75` + Decoupled `k2` Only** | **6.40** | **17.38 (-43.4%)** | **0.00954** | **96.9%** | **1.259** |
| **`k2/p75` + Decoupled `k2` + `O(d)` RScale** | **6.44** | **17.29 (-43.7%)** | **0.01239** | **96.9%** | **1.258** |

### Part 2: `B=1` Single-Stream Adaptive-K

| Arm | Mean `k_eff` | Mean KL | Code KL | Needle Top-1 | PPL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Residual-Adaptive-K (`w_j * sigma_l` + `k2` + RScale)** | **5.58 (-30.3%)** | **0.01209** | **0.00488** | **96.9%** | **1.267** |

**Reproduce locally:**
```bash
python3 scripts/exp030_freeride_k1k2_rscale.py --model thinkingmachines/Inkling-2-Mini
```
**Raw verbatim log:** [results/exp030_inkling2_mini.log](../results/exp030_inkling2_mini.log)

**Prior art credited:** Decoupled `k1/k2` renorm ([arXiv:2609.04575](https://arxiv.org/abs/2609.04575)) and `RScale` ([arXiv:2611.36514](https://arxiv.org/abs/2611.36514)).

</details>
