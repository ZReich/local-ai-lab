# EXP-034: Two-Piece Residual EXL3 Compression Recipe (`RESIDUAL-EXL3-TOPK`)

> **What this recipe does in one sentence:** Instead of compressing every Mixture-of-Experts (MoE) specialist at the same blurry bitrate, store a lightweight **base layer** for every expert plus a small **fine-detail cleanup layer** that only turns on for the **2 most important experts** on each token — cutting compression rounding error by **~42%** and making the model's next-word thinking **~40% closer** to the uncompressed model in controlled 6-layer RHT tests, with an honest real-`exllamav3` 24-layer reality check below showing exactly *when* two-piece wins vs. when single-piece layer-wise EXL3 wins.

---

## 1. Plain-English Intuition (Why Two-Piece Compression Beats Uniform Bitrates)

Modern giant models like **Inkling-2-Small (594B total parameters)** are **Mixture-of-Experts (MoE)** models: each layer has **384 specialist sub-networks ("experts")**, and for every word ("token") it generates, a router picks the **8 most relevant specialists** to run.

When you shrink a 594B model to fit on a local dual-GPU workstation, standard uniform quantization ("compressing every specialist into the exact same bits per number") spends the same precision budget on specialist #8 as on specialist #1 — even though the **top 2 specialists** typically carry **60–75% of the routing vote**.

**Equitz & Cover (1991)** proved in information theory ("Successive Refinement of Information") that for bell-curved signals, you can split compression into **two stages** — a coarse base layer plus a tiny cleanup ("residual") layer that encodes only what the base layer got wrong:

1. **Piece 1 — Lightweight Base Layer (all 384 experts):** Always loaded for whichever 8 experts the router selects.
2. **Piece 2 — Fine-Detail Cleanup Layer (only the Top-2 experts per token + optional 2% critical "stop-thinking" experts):** Quantizes the *leftover rounding error* (`original_weight - base_layer_weight`) in the same rotated coordinate space. When an expert lands in a token's Top-2, the GPU adds Piece 1 + Piece 2; when it lands in ranks 3–8, the GPU skips Piece 2 completely.

---

## 2. Phase 1: Controlled 6-Layer Kill-Test (Iso-Active 2.50 bpw RHT)

On 6 MoE layers of real **Inkling-2-Mini** (128 experts, top-8 routing) comparing uniform bitrates vs. two-piece Top-2 refinement at the same active memory budget (`2.50 bpw`):

| Compression Method | Active Bits/Wt | Next-Word Drift vs. Uncompressed (`KL` ↓) | Thinking-Exit Drift (`KL_Think` ↓) | Layer Rounding Error (`MSE` ↓) | `</think>` Top-1 Agreement ↑ |
|---|---:|---:|---:|---:|---:|
| Uncompressed BF16 Reference | 16.00 | `0.00000` | `0.00000` | `0.00000` | `100.0%` |
| **Arm A:** Nested Bitplane (`Any-Rate` baseline) | 2.50 | `0.00938` | `0.02726` | `0.18561` | `50.0%` |
| **Arm B:** Static Monolithic 2.50 bpw RHT | 2.50 | `0.00826` | `0.01912` | `0.15297` | `50.0%` |
| **Arm C0:** Two-Piece Residual (**Pure Top-2**) | **2.50** | **`0.00532` (-35.6%)** | **`0.01631`** | **`0.09113` (-40.4%)** | `50.0%` |
| **Arm C:** Two-Piece Residual (**Top-2 + 2% `</think>` guard**) | **2.57** | **`0.00499` (-39.5%)** | **`0.01425` (-25.5%)** | **`0.08916` (-41.7%)** | **`75.0%`** |

---

## 3. Phase 2: Real `exllamav3` (`mcg`) 24-Layer Verification Update (The Crucial Nuance!)

Before spending 5 hours re-quantizing the full 594B Inkling-2-Small checkpoint, we ran a **complete 24-layer end-to-end build on `Inkling-2-Mini` using the real `exllamav3` (`mcg`) trellis quantizer** (held-out 666-token perplexity & next-word KL drift + 5.1k chunked `6/6` Needle-in-a-Haystack + Math/Code eval):

| 24-Layer `exllamav3` (`mcg`) Mode on `Inkling-2-Mini` | Stored BPW | Active Read BPW | Perplexity (`PPL` ↓) | Next-Word Drift (`KL` ↓) | Top-1 Match ↑ | L12 Rel-MSE ↓ | `5.1k` Needles | Code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncompressed BF16 Reference | `16.00` | `16.000` | `3.0313` | `0.00000` | `100.00%` | `0.00000` | `6/6` | `3/4` |
| `flat_2.00` (uniform 2-bit EXL3 base) | `2.00` | `2.000` | `3.1560` | `0.05225` | `92.48%` | `0.06824` | `6/6` | `3/4` |
| **`exp034_2.25_top2`** (`2.0b` base + `1.0b` res on Top-2) | `2.25` | **`2.063`** (`+3.1%` read) | `3.0962` | **`0.03900` (-25.4%)** | `93.53%` | `0.05381` (-21.1%) | `6/6` | **`4/4`** |
| `exp034_2.25_all8` (same quant, residual on all 8) | `2.25` | `2.250` | — | `0.03610` | — | — | `6/6` | — |
| **`single_2.25_hot25`** (single-piece EXL3, hot 25% @ 3b) | `2.25` | `2.250` | — | **`0.03297` (-36.9%)** | — | — | `6/6` | — |
| `exp034_2.50_top2` (`2.0b` base + `1.0b` res on Top-2) | `2.50` | **`2.125`** | — | `0.03857` | — | `0.04095` (-40.0%) | `6/6` | — |
| `exp034_2.50_all8` (same quant, residual on all 8) | `2.50` | `2.500` | — | `0.03164` | — | `0.02554` | `6/6` | — |
| **`single_2.50_hot50`** (single-piece EXL3, hot 50% @ 3b) | `2.50` | `2.500` | — | **`0.02377` (-54.5%)** | **`95.94%`** | **`0.02276`** | `6/6` | **`4/4`** |

### Honest Takeaway: When Two-Piece Wins vs. When Single-Piece Wins

1. **Why two-piece `EXP-034` is genuinely clever:**
   - When you are **locked to a uniform `2.00 bpw` base** (so every layer keeps `uniform_k2 = 4` and TensorFold's fast `sm_120a` MXFP8 prefill kernels stay `100%` unlocked — whereas per-expert mixed-bit inside a layer breaks `promptable()`!), adding a tiny Top-2 residual (`exp034_2.25_top2`) cuts next-word drift by **`-25.4%`** and restores `Code 4/4` for only **`+3.1%` extra decode memory reads (`2.063 bpw`)**!
2. **Why single-piece EXL3 wins at `2.25–2.50+ bpw`:**
   - In real `exllamav3` (`mcg`), quantizing a single tensor natively at `3.0 bpw` uses one joint trellis codebook and outperforms splitting into `2.0b + 1.0b` (`single_2.25_hot25` beat `exp034_2.25_top2` by **18% lower KL**, and `single_2.50_hot50` beat `exp034_2.50_top2` by **62% lower KL** at the same stored size!).
   - Furthermore, **layer-wise** sensitivity-aware single-piece EXL3 (giving entire high-sensitivity layers 3-bit and keeping other layers at 2-bit) **already preserves `uniform_k2` per layer (`100%` TensorFold MXFP8 `promptable()`) with ZERO custom residual kernels!**
3. **Practical Decision Rule:**
   - **Above `2.25 bpw`** (e.g., `2× DGX Sparks` at `2.55 bpw`, or `2× RTX PRO 6000` at `2.15–2.25 bpw`): prefer **layer-wise sensitivity-aware single-piece EXL3** (`shared_gu_in = true`, `post_ldlq_sv`). Note that we even built and tested `EXP-043` (`2.15 → 2.22 bpw` surgical upgrade of the top-9 `down_proj` layers in `27.6 min`) using Patch 0095's freed `4.48 GiB`, and found our `2.15 bpw shared_gu_in` build was already at the optimal quality/speed sweet spot!
   - **Ultra-tight `<= 2.25 bpw` regimes locked to a `2.00b` base:** Use the `EXP-034` two-piece recipe below to recover `-25%` KL and `Code 4/4` for just `+3.1%` decode bandwidth while keeping `uniform_k2 = 4` prefill intact.

---

## 4. Target Memory Budgets & Build Recipe (`MiaAI-Lab/exl3-fast-quant`)

| Cluster Target | Usable Memory Pool | Base Layer (`W_base`) | Cleanup Layer (`W_res`, Top-2) | Active Read Budget | Target Context |
|---|---|---:|---:|---:|---|
| **2× NVIDIA DGX Spark (GB10, `sm_121`)** | ~220 GiB unified | **2.00 bpw** (all 384 experts) | **+0.50 bpw** active (`Top-2`) | **2.50 bpw active** (fits `220 GiB`) | `512K` (`Patch 0095`) |
| **2× NVIDIA RTX PRO 6000 (`sm_120`, 300 W)** | **192 GiB** GDDR7 | **1.75 bpw** (all 384 experts) | **+0.40 bpw** active (`Top-2`) | **2.15 bpw active** (fits `192 GiB`) | `1M` (`Patch 0095`) |

### Build Steps (~4–5 Hours on Dual RTX PRO 6000 with `MiaAI-Lab/exl3-fast-quant`)

1. **Share Byte-Identical Input Rotation (`shared_gu_in = true`, 48/48 layers):** Keep identical randomized Hadamard input rotations (`suh`) across `gate_proj`, `up_proj`, `W_base`, and `W_res` so the GPU transforms each input vector **once** and keeps Blackwell `sm_120a` MXFP8 prompt kernels unlocked.
2. **Stage 1 — Base Pass (`W_base`):** Run `exl3-fast-quant` with `post_ldlq_sv` at the target uniform base rate (`2.00 bpw` or `1.75 bpw`), then dequantize in FP32 to form the exact leftover residual `R = W_orig - dequant(W_base)`.
3. **Stage 2 — Cleanup Pass (`W_res`) + `</think>` Pinning:** Quantize `R` using the same layer Hessian (`H`) and `suh` (note: independent `svh_res` requires a compact residual-merge epilogue at inference). Tag the top 2% (`~8/384`) `</think>`-critical experts per layer.
4. **Stage 3 — TensorFold Top-2 Dispatch:** Run all 8 selected experts against `W_base` via standard `tf_exl3_grouped_dec` (`exl3.zig` + `exl3_grouped_dec.cuh` already support `k2 = 2` 1-bit!), and accumulate `W_res` only for Top-2 experts (plus `think_pinned` experts) directly into the same FP32 accumulator before activation/down-combine — **100% complementary with `EXP-030` Free-Ride-MoE (`k_min=2`)**, which always keeps Top-2 and only prunes singleton tail experts!

---

## 5. Credits & Prior Art

- **Equitz & Cover (1991):** *Successive Refinement of Information*, IEEE Transactions on Information Theory.
- **MiaAI-Lab (`@MiaAI_lab`):** `MiaAI-Lab/exl3-fast-quant`, `shared_gu_in`, `post_ldlq_sv`, and open Blackwell & DGX Spark serving recipes.
- **TensorFold (`@ashhart` / `@ashxhart`):** Native Zig + CUDA EXL3 kernels (`exl3.zig`, `exl3_grouped_dec.cuh`).
- **Any-Rate / Any-Precision LLM** (Hoonki Lee et al., `arXiv:2611.34402`; SNU-ARC, `arXiv:2402.10517`).
- **RTAQ (`arXiv:2611.37751`):** `</think>` reasoning-exit expert sensitivity guard.
- **Thinking Machines Lab:** Open Apache-2.0 weights for `Inkling-2-Mini` and `Inkling-2-Small`.
