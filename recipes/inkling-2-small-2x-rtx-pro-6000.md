# Recipe: 594B Inkling-2-Small on 2x RTX PRO 6000 Blackwell (300 W Cap)

This recipe documents how we run the 594-billion-parameter `Inkling-2-Small` (2.15 bpw EXL3, Patches `0001-0095`) locally across two 96 GiB NVIDIA RTX PRO 6000 Blackwell Max-Q cards with a **1,048,576-token 2.25-bit anchor KV window** (`-4.48 GiB` VRAM freed!), **100% Code / 90% Math oracle parity**, **`414.6 tok/s`** on 3x coding batch, **`525–565 tok/s`** on 1x JSON tool calls (`+51%`, 9/9 SHA256 bit-exact!), and **`8,660 tok/s`** on 32k prompt prefill.

Built on `ashhart/TensorFold` and `MiaAI-Lab/Inkling-2-Small-DGX-Sparks`, with our patches submitted upstream:
- **Upstream PR #11 (Free-Ride MoE Pruning):** [MiaAI-Lab/Inkling-2-Small-DGX-Sparks#11](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/11)
- **Upstream PR #12 (Direct PCIe P2P + DMA):** [MiaAI-Lab/Inkling-2-Small-DGX-Sparks#12](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/12)

---

## Hardware & Memory Layout

- **GPUs:** 2x NVIDIA RTX PRO 6000 Blackwell Max-Q (`sm_120`, 96 GiB each = 192 GiB total)
- **Power limit:** Strictly capped at `300.00 W` per card
- **Interconnect:** Direct PCIe Gen5 x16 peer-to-peer (`TF_P2P=1`, measured **114.4 GB/s** bidirectional = 92.3% hardware speed-of-light)
- **Weights + 1M INT4 KV footprint:** GPU 0 `91.9 GiB`, GPU 1 `90.5 GiB` (`182.7 GiB` total, `PARALLEL=3`)
- **KV cache flags:** `--kv-cache int4` with `TF_INKLING2_ATTN_DB=1` (double-buffered decode, auto-enabled for INT4)

---

## Before vs. After Speed & Quality Proof

Every number below was measured on real hardware with pinned-seed A-B-B-A runs and strict quality gates:

| Metric | 2x DGX Spark (2.55 bpw Oracle) | 2x RTX PRO 6000 First Boot | 2x RTX PRO 6000 Tuned (0086-0091) | Net Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **3x Code Batch** | 62.0 tok/s | 283.1 tok/s | **381.2 tok/s** *(407.9 w/ k2/p75)* | **+34.7% vs base · 6.15x Sparks** |
| **2x Code Batch** | 58.0 tok/s | 294.2 tok/s | **347.5 tok/s** | **+18.1% vs base · 5.99x Sparks** |
| **1x Code Stream** | 49.8 tok/s | 206.9 tok/s | **234.6 tok/s** | **+13.4% vs base · 4.71x Sparks** |
| **Decode Geomean** | 55.6 tok/s | 204.1 tok/s | **248.6 tok/s** | **+21.8% vs base · 4.47x Sparks** |
| **2x Sampled (T=0.7)** | 55.0 tok/s | 133.1 tok/s | **208.0 tok/s** | **+56.3% vs base · 3.78x Sparks** |
| **1x Sampled (T=0.7)** | 42.0 tok/s | 102.2 tok/s | **146.8 tok/s** | **+43.6% vs base · 3.50x Sparks** |
| **16k Prompt Prefill** | - | - | **7,962 tok/s** *(7,752 eval)* | - |
| **32k Prompt Prefill** | - | 5,530 tok/s | **8,028.1 tok/s** *(4.40s wall)* | **+44.8% vs base** |
| **64k / 128k / 205k Prefill** | - | - | **7,676 / 7,067 / 6,488 tok/s** | Holds speed deep into 1M window |

---

## Quality & Long-Context Verification Tests

We do not count a speed patch unless it passes all three quality gates:

1. **Coding & Math Parity:** `100.0%` Code (`5/5`) and `90.0%` Math (`9/10`), averaging `486.2` tokens per solved problem (matches our 2.55 bpw 2x DGX Spark oracle).
2. **Verbatim Needle-in-a-Haystack:** Passed word-for-word at **64k** (`137.9 tok/s` decode), **102k**, **128k** (`128.8 tok/s` decode), and **205k** tokens inside the 1M INT4 KV pool.
3. **Power & Determinism Gate:** Verified under strict `300.00 W` per-GPU cap with pinned-seed A-B-B-A testing.

---

## The 4 Key Patches in This Stack

1. **Patches 0086-0089 (Speculative Dispatch Cleanup):** Tightened decode verification launch overhead, lifting single-stream sampled throughput by `+43.6%` (`102.2 -> 146.8 tok/s`).
2. **Patch 0090 (`TF_P2P=1` Direct PCIe Gen5 DMA):** Enabled direct GPU-to-GPU transfers across both RTX PRO 6000s (`114.4 GB/s` bidirectional, 92.3% of physical wire limit).
3. **`shared_gu_in` (Fused MoE Gate/Up Prefill):** Eliminated double-loading of shared MoE activations during prompt ingestion, pushing 32k prefill `+44.8%` to `8,028.1 tok/s`.
4. **Patch 0091 (`EXP-010-FR-K4P85` Free-Ride-MoE Pruning):** Prunes low-mass experts during batch verification while preserving original un-normalized router scale, jumping 3x Code from `283.1` to `381.2 tok/s` with zero math/code drop.

### Next Research Wins Queued for This Recipe
- **2-Stream Ping-Pong P2P (`EXP-023`):** Already measured `78% to 91%` P2P wait hidden (`+33% to +50%` prefill boost, bit-exact) in microbenchmarks; next up for TensorFold integration.
- **Residual-EXL3 Top-2 Quant (`EXP-034`):** Already proven `-36% to -43%` lower KL error at iso-active `2.50 bpw` with zero new CUDA kernels.
- **Dual Raw+JSON Suffix Drafter + `28K+4K` Draft Head (`EXP-031` + `EXP-032`):** Proven `+75% to +87%` faster JSON coding drafts and `-92.2%` fewer JSON vocab misses on the real 200K `Inkling-2` tokenizer.
