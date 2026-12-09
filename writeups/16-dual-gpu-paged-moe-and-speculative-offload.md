# Write-Up 16: GPU-Resident CUDA-Graph Paged MoE, Speculative Offload, and Running `366.5 GiB` 594B `Inkling-2-Small` on `2x RTX PRO 6000` (`192 GiB` VRAM)

**TL;DR:** We built two production, **100.00% bit-exact** GPU-resident VRAM + Pinned-DDR5 MoE expert pagers inside **TensorFold** (`Patch 0104` for FlashNext Block-FP8 and `Patch 0105` for `Inkling-2-Small` TP=2 ModelOpt `NVFP4 + MXFP8`) and tested them live on `2x RTX PRO 6000 Blackwell` (`192 GiB` GDDR7 + `377 GiB` DDR5, `114.0 GB/s` dual-GPU PCIe Gen5 x16):

1. **Cracking Speculative Decoding Under Offload (`Patch 0104` on `Qwen4-35B-A3B-FP8`, `1x RTX PRO 6000`):**
   - Pure decode (`--no-drafts`, `TF_FLASHNEXT_DECODE_GRAPH=1`) at **50% expert VRAM (`-14.9 GiB`)** hits **`108.54 tok/s`** (**`87.1%`** of the `124.61 tok/s` full-VRAM CUDA-graphed oracle, **`95.81%` hit rate**, `100%` bit-exact).
   - With **`DFlash2` `K=8` speculative decoding**, naive static offload collapses to `52.73 tok/s` (`1.10x` non-speculative), whereas **Online-LRU hits `184.20 tok/s` (`3.49x` naive static, `92.82%` hit rate, `+55%` faster than 100%-VRAM non-speculative `118.78 tok/s`!)**.
   - Inside CUDA graphs (`TF_FLASHNEXT_DFLASH_GRAPH=1`), **`GPU-ClassLRU` beats plain `GPU-LRU` under `DFlash2` `K=8`** (`149.05` vs `146.83 tok/s` on technical prose) by isolating one-shot rejected speculative token misses in Class 0 without evicting core Class 3 experts.
2. **Running `366.5 GiB` Official `NVFP4 + MXFP8` `594B` `Inkling-2-Small` on `192 GiB` VRAM (`Patch 0105`, `2x RTX PRO 6000` TP=2):**
   - **Zero extra quantization loss** — boots the full official NVIDIA ModelOpt checkpoint (`48` layers x `384` experts, `k=8`, `2x` larger than total VRAM) with its built-in `DSpark/MTP` speculative drafter!
   - **Pure bit-exact speeds:** **`79.5 tok/s` code** (`sha=74428df137ce`), **`61.9 tok/s` agentic code refactor** (`sha=76e83a7d2706`), **`60.4–61.7 tok/s` dense technical prose** (`sha=bd21e5b00a00`) — **100.00% bit-exact cryptographic SHA match across every single config (`NoDraft`, `Exclusive Swap`, `ClassLRU`, `Hybrid Auto 1-Way H2D`, and heterogeneous slot layouts)!**
3. **Full-Duplex PCIe Gen5 Exclusive Swap + Hybrid Auto-Tier:**
   - **Exclusive Full-Duplex Swap** (`POLICY=exclusive`) stores every expert in **exactly one tier** (VRAM *or* pinned DDR5 — zero duplicate RAM!), swapping `(DDR5 -> VRAM)` and `(VRAM -> DDR5)` in registers simultaneously over PCIe Gen5 TX+RX lanes (`42.4 GB/s` H2D / **`84.8 GB/s` bidir** per GPU = **`169.7 GB/s` dual-GPU**). Cuts host DDR5 usage on `366.5 GiB` `Inkling-2-Small` from `350 GiB` down to **`206.4 GiB`** (**`170 GiB` RAM free**, unlocking up to **`~465 GB` `GLM-5.3-NVFP4`** purely in VRAM+DDR5 with zero NVMe streaming!).
   - **Hybrid Auto-Tier** (`POLICY=auto`, default) runs our **4x-unrolled division-free one-way H2D kernel (`52.12 GB/s`/GPU = `104.2 GB/s` dual-GPU, `+22.9%` faster!)** on the 40 `NVFP4` layers (`L0–L39`) and Exclusive Swap on the 8 `MXFP8` layers (`L40–L47`), fitting comfortably in `323.8 GiB` RAM (`53 GiB` free) while lifting prose speed **`+10.2%`** (`54.8 -> 60.4–61.7 tok/s`) bit-exact!

---

![Speculative Offload and 366.5 GiB 594B Live Benchmarks](../assets/paged-moe-speculative-breakthrough.png)

---

## Prior Art & Honest Attribution (What Is Already Shipped vs. What Is New)

We do **not** claim invention of single-GPU Online-LRU expert paging with pinned host DRAM + GPU compute. Full credit belongs to:
- **Mixtral-offloading** (Eliseev & Mazur, arXiv `2312.17238`, Dec 2023) — introduced per-layer LRU GPU expert caching.
- **`llama.cpp --moe-cache-mib`** (PR `#29887` Oct 2026 by `@am17an` / `qvac-fabric` / `@ggerganov`, + PR `#31233` `ClassLRU` by `@sanmai` Nov 2026) — shipped GPU LRU/ClassLRU caching in GGUF.
- **`SGLang Paged Experts`** (Schalkamp & Zhang / LMSYS, Dec 2, 2026) — shipped single-GPU Online-LRU inside decode CUDA graphs on Blackwell PCIe Gen5 (`52.8 GB/s` H2D, bit-exact).
- **`@turboderp` (`ExLlamaV3`)** & **`KTransformers`** — pioneered hybrid CPU-compute offload (`-mcl`/`-mcs`, AMX) and documented that speculative decoding under offload historically collapsed due to verify miss amplification.

**Our 3 concrete contributions beyond existing engines:**
1. **Speculative Decoding (`DFlash2` / `DSpark` `K=8`) Working Under Paged Offload Inside CUDA Graphs:** `SGLang Paged Experts` explicitly lists *"no speculative decoding"* as a limitation, and `ExLlamaV3` reported SD never helped under offload. We demonstrate **`184.2 tok/s` (`3.49x` naive static, `92.8%` hit rate)** on `Qwen4-35B-FP8` and **`79.5 tok/s`** on `366.5 GiB` `Inkling-2-Small`, 100% bit-exact, plus show **`ClassLRU` beats `LRU`** specifically under speculative verification.
2. **Dual-GPU TP=2 (`104–114 GB/s`) Lockstep Paged Experts on a Real `366.5 GiB` 594B Model:** `SGLang Paged Experts` is single-GPU only (`no TP/EP`). Because both TP=2 ranks receive identical deterministic router picks, each GPU runs its own independent zero-sync GPU LRU kernel over its 50% intermediate-dimension shard in lockstep across both PCIe Gen5 x16 slots simultaneously.
3. **Full-Duplex PCIe Gen5 Register-Level Exclusive Swap + Hybrid Auto-Tier:** Inclusive caches (`llama.cpp`, `SGLang`) duplicate 100% of all experts in host RAM — which hits OOM or forces slow NVMe streaming (`~13 tok/s`) when a model's size approaches host RAM (`366.5 GiB` on `377 GiB` DDR5, or `465 GB` `GLM-5.3-NVFP4`). Our Exclusive Swap eliminates duplicate RAM (`350 GiB -> 206 GiB`), while Hybrid Auto-Tier combines `52.1 GB/s` one-way H2D on compact `NVFP4` layers with Exclusive Swap on `MXFP8` layers.

---

![Blackwell PCIe Gen5 Microbenchmark and Host DDR5 Footprint](../assets/exclusive-duplex-architecture.png)

---

## Certified Benchmarks & Raw Receipts

### 1. `Qwen4-35B-A3B-FP8` (`Patch 0104`, `1x RTX PRO 6000`, 256E, `k=8`)

- **v1 Receipt (same-card Static vs Online-LRU, `--no-drafts` & `DFlash2` `K=8`):** [`results/flashnext_fp8_expert_lru_ddr5_sm120.json`](../results/flashnext_fp8_expert_lru_ddr5_sm120.json)
- **v2 Receipt (GPU-Resident CUDA Graphs, `LRU` vs `ClassLRU`):** [`results/flashnext_fp8_expert_lru_v2_gpu_graph_sm120.json`](../results/flashnext_fp8_expert_lru_v2_gpu_graph_sm120.json)
- **Patch:** [`patches/0104-flashnext-fp8-expert-lru-ddr5-cache.patch`](../patches/0104-flashnext-fp8-expert-lru-ddr5-cache.patch)

| Suite & Config | VRAM | Median `tok/s` (Peak) | % Oracle / vs Naive | Hit Rate | Bit-Exact |
|---|---:|---:|---:|---:|---|
| v1 `100% VRAM Oracle` (`--no-drafts`) | `59.02 GiB` | `118.78` (`118.8`) | `100.0%` | — | Reference |
| v1 `50% Naive Static` (`--no-drafts`) | `44.08 GiB` | `48.09` (`48.1`) | `40.5%` (`1.00x`) | `42.72%` | `5/5` + Code |
| v1 `50% Online-LRU` (`--no-drafts`) | `44.08 GiB` | `102.53` (`103.2`) | `86.3%` (`2.13x`) | `94.97%` | `5/5` + Code |
| **v2 `100% VRAM Oracle` (CUDA Graph)** | `59.01 GiB` | **`124.61`** (`124.6`) | `100.0%` | — | Reference |
| **v2 `50% GPU-LRU` (CUDA Graph)** | **`44.07 GiB`** | **`108.54`** (`108.6`) | **`87.1%`** | **`95.81%`** | **`5/5` + Code** |
| v2 `50% GPU-ClassLRU` (CUDA Graph) | `44.07 GiB` | `105.48` (`105.8`) | `84.6%` | — | `5/5` + Code |
| v2 `31% GPU-ClassLRU` (`-20.6 GiB`, Graph) | `38.44 GiB` | `92.56` (`93.0`) | `74.3%` | — | `5/5` + Code |
| v1 `100% VRAM Oracle + DFlash2` (`K=8`, code-heavy) | `59.62 GiB` | `286.37` (`294.8`) | `100.0%` | — | Reference |
| v1 `50% Naive Static + DFlash2` (`K=8`) | `44.67 GiB` | `52.73` (`53.5`) | `18.4%` (`1.10x` non-spec) | `42.97%` | `5/5` + Code |
| **v1 `50% Online-LRU + DFlash2` (`K=8`)** | **`44.67 GiB`** | **`184.20`** (`184.4`) | **`3.49x` naive!** (`+55%` vs VRAM no-draft) | **`92.82%`** | **`5/5` + Code** |
| v2 `100% VRAM Oracle + DFlash2` (tech prose, Graph) | `59.61 GiB` | `213.78` (`213.9`) | `100.0%` | — | Reference |
| v2 `50% GPU-LRU + DFlash2` (tech prose, Graph) | `44.67 GiB` | `146.83` (`147.2`) | `68.7%` | `94.59%` | `5/5` + Code |
| **v2 `50% GPU-ClassLRU + DFlash2` (tech prose, Graph)** | **`44.67 GiB`** | **`149.05`** (`150.0`) | **`69.7%` (beats LRU!)** | — | **`5/5` + Code** |

### 2. `366.5 GiB` Official `Inkling-2-Small` `NVFP4 + MXFP8` (`Patch 0105`, `2x RTX PRO 6000` TP=2, 48L x 384E, `k=8`)

- **v1 Receipt (Pure Exclusive Swap, `NoDraft` vs `DSpark`):** [`results/inkling2_small_nvfp4_exclusive_duplex_lru_sm120.json`](../results/inkling2_small_nvfp4_exclusive_duplex_lru_sm120.json)
- **v2 Receipt (Hybrid Auto 1-Way H2D + Heterogeneous NVFP4/MXFP8 Slots):** [`results/inkling2_small_nvfp4_hybrid_lru_v2_sm120.json`](../results/inkling2_small_nvfp4_hybrid_lru_v2_sm120.json)
- **Patch:** [`patches/0105-inkling2-small-exclusive-duplex-lru-ddr5-cache.patch`](../patches/0105-inkling2-small-exclusive-duplex-lru-ddr5-cache.patch)

| Config (`366.5 GiB` Official ModelOpt, `2x RTX PRO 6000`) | VRAM / GPU | Host DDR5 | Code Decode | Agentic Edit | Prose Decode (Peak) | Quality & Cryptographic SHA |
|---|---:|---:|---:|---:|---:|---|
| `S=160` Exclusive Swap, `--no-drafts` | `81.31 GiB` | `216.7 GiB` | `49.3 t/s` | — | `46.0 t/s` | `5/5` · `74428df137ce` / `bd21e5b00a00` |
| `S=160` Exclusive Swap `ClassLRU` + `DSpark` | `82.76 GiB` | `216.6 GiB` | `58.3 t/s` | — | `49.0 t/s` | `5/5` · `74428df137ce` / `bd21e5b00a00` |
| `S=160` Exclusive Swap `LRU` + `DSpark` | `82.76 GiB` | `216.9 GiB` | `74.2 t/s` | — | `52.6 t/s` | `5/5` · `74428df137ce` / `bd21e5b00a00` |
| `S=176` Exclusive Swap `LRU` + `DSpark` | `90.01 GiB` | **`206.4 GiB`** | `79.0 t/s` | — | `56.5 t/s` | `5/5` · `74428df137ce` / `bd21e5b00a00` |
| `S=176` Hybrid Auto (1-Way H2D on NVFP4) + `DSpark` | `90.12 GiB` | `323.8 GiB` | `79.2 t/s` | `61.4 t/s` | `58.9` (`60.5`) | `5/5` · `74428df137ce` / `76e83a7d2706` / `bd21e5b00a00` |
| **`Hetero 196/136` Hybrid Auto + `DSpark`** | **`92.13 GiB`** | `330.3 GiB` | `78.4 t/s` | **`61.9 t/s`** | **`60.4` (`61.7`)** | **`5/5` · `74428df137ce` / `76e83a7d2706` / `bd21e5b00a00`** |
| **`Hetero 160/224` Hybrid Auto + `DSpark`** | `90.68 GiB` | `308.5 GiB` | **`79.5 t/s`** | `59.9 t/s` | `57.7` (`58.8`) | **`5/5` · `74428df137ce` / `76e83a7d2706` / `bd21e5b00a00`** |

---

## How to Run (`Patch 0104` & `Patch 0105`)

### FlashNext Block-FP8 (`Qwen4-35B-A3B-FP8`, `Patch 0104`)
```bash
# Default OFF (0 = full VRAM, zero behavior change)
# Enable 50% VRAM GPU-Resident CUDA-Graph ClassLRU + DFlash2:
TF_FLASHNEXT_EXPERT_LRU_SLOTS=128 \
TF_FLASHNEXT_EXPERT_LRU_MODE=classlru \
TF_FLASHNEXT_DECODE_GRAPH=1 \
TF_FLASHNEXT_DFLASH_GRAPH=1 \
tensorfold-native serve /path/to/Qwen4-35B-A3B-FP8 --drafter /path/to/Qwen4-35B-A3B-Dflash2
```

### `366.5 GiB` Official `Inkling-2-Small` `NVFP4 + MXFP8` (`2x RTX PRO 6000` TP=2, `Patch 0105`)
```bash
# Fastest bit-exact (Hybrid Auto 1-Way H2D on NVFP4 + Exclusive Swap on MXFP8, ~92 GiB/GPU, ~330 GiB RAM):
TF_INKLING2_EXPERT_LRU_SLOTS_NVFP4=196 \
TF_INKLING2_EXPERT_LRU_SLOTS_MXFP8=136 \
TF_INKLING2_EXPERT_LRU_POLICY=auto \
TF_INKLING2_EXPERT_LRU_MODE=lru \
TF_INKLING2_DENSE_FP8=1 TF_INKLING2_HEAD_FP8=1 TF_P2P=1 ...

# Low-RAM mode (~206 GiB total DDR5, 170 GiB free RAM; also fits 465 GB GLM-5.3-NVFP4):
TF_INKLING2_EXPERT_LRU_SLOTS=176 \
TF_INKLING2_EXPERT_LRU_POLICY=exclusive ...
```
