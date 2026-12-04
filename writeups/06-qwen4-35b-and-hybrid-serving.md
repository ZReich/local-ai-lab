# Breaking Down Qwen4-35B-A3B (And Two Big Speed/Memory Fixes We Found on Day One)

## The Short Version (Plain English)

`Qwen4-35B-A3B` just dropped (Apache-2.0, 1M context, native multimodal), and its architecture is genuinely different from standard transformers. Out of 40 layers, **30 use Gated DeltaNet** (a fast recurrent memory layer) and only **10 use Qwen Sparse Attention** (which picks just 2,048 important tokens out of a million using a tiny compressed index). It also bolts on a massive **20.5-billion-parameter lookup table** (like DeepSeek's Engram) meant to live in system RAM.

When we tore down its exact weights and checked how it behaves on `2x RTX PRO 6000 Blackwell` and `2x DGX Spark`, we found **two huge bottlenecks that nobody has fixed yet**:

1. **The "Dense-Weight Wall" (`EXP-054`):** Official FP8 and NVFP4 checkpoints only shrink the MoE experts and leave all the dense layers in full 16-bit BF16. Because only 3.3B parameters are active per word, **70% to 89% of the memory traffic per word is still stuck reading heavy BF16 dense weights!** Shrinking those large dense projections to FP8 while keeping the sensitive `down_proj` layer in FP8 cuts total memory traffic by **1.65x** (`5.35 -> 3.24 GB/tok`) and should actually *improve* accuracy compared to naive 4-bit.
2. **Broken 4-bit KV on DGX Spark + Silent Recurrent State Bloat (`EXP-050`):** On day one, vLLM's 4-bit KV cache (`cake_qsa_nvfp4`) works on RTX PRO 6000 (`sm_120a`) but crashes on DGX Spark (`sm_121`). Meanwhile, the 30 Gated DeltaNet layers store their state in full 32-bit FP32 (`64.4 MB` per conversation), and naively compressing that state to 6-bit or 8-bit wrecks math and memory recall.

We ran a **4,096-step associative-recall simulation** of the exact Gated DeltaNet recurrence right on CPU to test a fix: **first-order store-time error feedback** (keeping track of the tiny rounding error on each write and feeding it into the next step, while keeping Layer 0 protected).
- Naive 6-bit GDN state crashed early-memory recall from **100% down to 38%** (`79.2%` overall).
- Naive 8-bit GDN state still dropped early-memory recall to **62%** (`87.5%` overall).
- **Error-Feedback 6-bit GDN state hit 100.0% recall across all 4,096 steps** (`11.8x` lower state error than naive 6-bit, and **`3.4x` lower error than raw BF16!**).

Pairing that with 3-bit trellis KV compression (`SealKV`, aligned to Qwen4's 4-token sparse groups) shrinks a full **1-million-token conversation from `20.37 GiB` down to `4.39 GiB` (`4.6x` smaller)** and unblocks DGX Spark immediately.

---

## Two Hardware Gotchas We Found for DGX Spark & Blackwell

- **DGX Spark `nvfp4` KV Crash (`vllm#71760`):** `cake_qsa_nvfp4` targets `sm_120a` (RTX PRO 6000) and excludes `sm_121` (DGX Spark). Use `--kv-cache-dtype fp8` on Sparks until `sm_121` or `SealKV` register-dequant lands.
- **DGX Spark Page-Cache Startup Stall (`vllm#71760`):** On unified memory, if the 65 GiB checkpoint sits in Linux page cache when vLLM boots, memory pressure spikes to 87% and startup stalls for 4 to 12 minutes. Running `sync; echo 1 > /proc/sys/vm/drop_caches` before launch cuts startup under 3 minutes cleanly.
- **Keep the 20.5B RAM Lookup Table at 8-bit:** Dropping Qwen4's offloaded PLE table from `Q8_0` to `IQ4_NL` increases error (KLD) by **+33%**. System RAM is cheap; keep it 8-bit.

---

## The Engineering Details

<details>
<summary>Click to expand exact verified Qwen4-35B-A3B census, roofline numbers, and simulation table</summary>

### Exact Parameter Accounting (`56.823 B` total = exact match to HF `safetensors.total`)
- **Backbone:** `35.038 B` total, `3.323 B` compute-active (`30` GDN + `10` QSA + `40` MoE `256E` top-8 + `40` 4-stream Gated Residual / Hyper-Connections `hc_count=4` + `lm_head`).
- **Offloaded PLE N-gram Table (Layer 2):** `20.480 B` (16 hashed prime tables, 16-row gather/tok).
- **MTP Module:** `0.859 B` verified (`1` QSA + MoE + HC layer) + **Vision Encoder:** `0.447 B`.

### `EXP-054` (4-Tier Asymmetric Dense-FP8 + Elevated `down_proj`)
- **Baseline (`RadixArk NVFP4`):** `0.566 GB` routed NVFP4 + **`4.634 GB` BF16 dense** + `0.146 GB` state = **`5.347 GB/tok`** (`214.2 tok/s` B=1 raw on 1x PRO 6000; `35.0 tok/s` on 1x Spark).
- **`EXP-054` (Tier-0 BF16 routers/indexer `0.120 GB`, Tier-1 FP8 dense `2.257 GB`, Tier-2 FP8 routed `down_proj` `0.336 GB`, Tier-3 NVFP4 `gate_up_proj` `0.377 GB`):** **`3.237 GB/tok` (`1.652x` bandwidth reduction)** -> **`331.7 tok/s` (`1.55x`) on 1x PRO 6000**, **`56.4 tok/s` (`1.61x`) on 1x DGX Spark**, `+2.44 GB` VRAM (`28.83 GB` GPU excl. PLE).
- **Honest Cross-Model Check:** Does *not* transfer as a raw speed win to 594B `Inkling-2-Small`, because `Inkling-2-Small`'s dense attention is only `19.3%` of active parameters and already runs quantized in TensorFold (`0.978x` vs production 6.5 bpw Attn).

### `EXP-050` (4,096-Step Gated DeltaNet Error-Feedback Simulation)
Run via [scripts/physics/wave5_cpu_simulations.py](../scripts/physics/wave5_cpu_simulations.py) (raw log: [results/wave5_physics_and_sims.txt](../results/wave5_physics_and_sims.txt)):

| GDN State Policy (`T=4,096`, 24-key / 256-way recall) | Rel L2 State Error | Output Cosine | Overall Recall | Early-Memory Recall |
| :--- | :---: | :---: | :---: | :---: |
| FP32 Reference | `0.0000` | `1.00000` | **100.0%** | 100% |
| BF16 Reference | `0.0832` | `0.99876` | **100.0%** | 100% |
| Naive INT8 (no error feedback) | `0.0883` | `0.99593` | 87.5% | 62% |
| Naive INT6 (no error feedback) | `0.2873` | `0.96176` | 79.2% | 38% |
| **`EXP-050` 1st-Order EF INT8** | **`0.0060`** | **`0.99998`** | **100.0%** | **100%** |
| **`EXP-050` 1st-Order EF INT6** | **`0.0243`** | **`0.99959`** | **100.0%** | **100%** |
| **`EXP-050` EF INT6 + 4-bit Residual** | **`0.0363`** | **`0.99920`** | **100.0%** | **100%** |

- **1M-Context Slot Footprint:** Drops from **`20.37 GiB`** (BF16 QSA + FP32 GDN) to **`4.39 GiB`** (`SealKV-3b` + L0-protected `INT6-EF` GDN; **`3.14 GiB`** at 2-bit), boosting 1M concurrency from `3 / 4` -> **`15 / 19` slots** on `1x PRO 6000 / 1x Spark`.

</details>
