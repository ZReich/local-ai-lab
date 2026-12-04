# Wave-11 Zero-Sync TensorFold PR Blueprints (`EXP-162`, `EXP-165`, `EXP-171`, `EXP-139` & CPU `copy_first` Superstack)

Every blueprint below was filtered strictly against our real-silicon live TensorFold gate rules:
- **Zero CPU-GPU pipeline syncs** (no `chances_on` / `held()` / D2H stalls inside CUDA Graphs)
- **Zero conflict with `Patch 0091` `FREE_RIDE (RENORM=0)` or 1-pass parallel `DSpark`**
- **Zero touch to `copy_first=true` fast paths** (pure CPU extensions only)
- **Cross-model portable** across `Inkling-2-Small`, `Qwen4-35B-A3B`, `DeepSeek`, `GLM`, and `Llama-4`.

---

## PR-W11-1: `EXP-162` — 4× Interior SWA Window Shrinking (`W=256, S=64`)

### Plain-English Pitch
`Inkling-2-Small` has **48 layers: 40 Sliding-Window Attention (`SWA-1024`) layers and 8 Global Attention layers**. Real-weights GPU testing (`EXP-162`, verified non-no-op with `W=16 -> KL=0.04997`) proved that shrinking interior SWA windows **4× (`1024 -> 256`) while keeping the first `64` sink tokens unmasked** holds **`KL = 0.000627`, `100.00%` Top-1, and `100.0%` 2-hop Needle (`NeedleKL = 0.00899`)** — and even an **8× shrink (`W=128, S=16`)** kept `100.00%` Top-1 & `100.0%` Needle!

### Exact `594B Inkling-2-Small` Memory & Bandwidth Impact
- Interior SWA layers eligible: **34 of 40 SWA layers** (preserving `L0`, `L47`, and all 8 Global layers `L5, 11, 17, 23, 29, 35, 41, 47` untouched).
- **SWA KV Cache VRAM cut (per concurrent stream):**
  - Default `W=1024`: `34 layers × 1024 toks × 2(K,V) × 8 heads × 128d × 2B (BF16)` = **`142.6 MiB/stream`** (`428 MiB` @ `C=3`, `1.14 GiB` @ `C=8`).
  - `EXP-162` (`W=256 + 64 sinks = 320 slots`): **`44.6 MiB/stream`** (**`-98 MiB/stream`**, **`3.20×` smaller SWA ring buffer**; fits hotter in `128 MB` L2!).
- **SWA Decode Attention Bandwidth cut:** **`3.20×` fewer KV bytes read** across 34 of 48 layers on every single decode & spec-verify token!
- **TensorFold Hook:** Add opt-in env flag `TF_SWA_INTERIOR_WINDOW=256` + `TF_SWA_SINK_TOKENS=64` inside the SWA ring-buffer indexer & FlashDecode loop (`pos < 64 || (cur_pos - pos) < W_interior`). Zero CPU sync, zero CUDA Graph change, **0 B register spills**.
- **Gate:** `100%` Code (5/5), `90%` Math (9/10), `135k` & `205k` Needles PASS, A-B-B-A decode & `C=3` latency win.

---

## PR-W11-2: `EXP-165` — `1.75 bpw` Needle-Triad Global KV (**Unlocks 1M Context on `2× DGX Sparks`!**)

### Plain-English Pitch
Combining two previously killed ideas (`EXP-132` V-Norm page demotion + `EXP-134` `beta=+0.06` attention logit sharpening) partitioned cleanly across `EXP-086`'s `111×` LOHQ head-sensitivity map + `EXP-127` RoPE frequency split (`Pre-RoPE`, `EXP-136`) achieved **`KL = 0.001789`, `100.00%` Top-1, and `100.0%` 2-hop Needle (`0.01622`) at `1.75 bpw`** — literally **beating uniform `2.00 bpw`** (`KL = 0.001819`, `99.65%` Top-1, `95.0%` Needle) on every single metric while using **12.5% fewer bits**!

### Exact `2× DGX Spark` `1M` Context Math (`594B Inkling-2-Small`, 8 Global Layers)
- `Patch 0095-v2` (`2.25 bpw` uniform Global KV) doubled `2× DGX Sparks` from `262K -> 512K` context (`~15.1 GiB` KV total across 2 nodes at `512K`).
- `EXP-165` (`1.75 bpw` Global KV, `22.2%` smaller than `2.25 bpw`, paired with `EXP-162` 4× SWA shrink):
  - Cuts `1M`-context Global KV across `2× DGX Sparks` from `~30.2 GiB` down to **`~23.5 GiB` (`11.75 GiB`/Spark)** — fitting **`1M` context (`4×` Mia baseline!)** inside `256 GB` UMA with comfortable OS/runtime headroom!
- **TensorFold Kernel Design (Zero Runtime Overhead):**
  - Offline 1-time 32-head LOHQ sensitivity bitmask (8 bits per Global layer = **8 bytes total!**).
  - Top-50% High-LOHQ heads: `RoPE hi-64 @ 2.5b / lo-64 @ 1.5b` (avg `2.0b`) + multiply `softmax_scale` by `1.06` (`EXP-134`, literally 1 compile-time scalar!).
  - Bottom-50% Low-LOHQ heads: `RoPE hi-64 @ 2.0b / lo-64 @ 1.0b` (avg `1.5b`) + `EXP-132` V-Norm page tier (`1.0b`/`2.0b` avg `1.5b`).
  - Keep `S=64` BF16 sink tokens (`EXP-131`) + Pre-RoPE K quantization (`EXP-136`).

---

## PR-W11-3: `EXP-171` — 64-Bit Popcount Greedy Jaccard MoE Tile-Packing (100% Bit-Exact!)

### Plain-English Pitch
Unlike `EXP-077` (Expert-Gravity, which conflicted with `Patch 0091 FREE_RIDE`), **`EXP-171` changes ZERO router choices and ZERO outputs — it is 100% mathematically bit-exact!** Before grouping tokens into `M=8` MoE tiles during batched prefill, `C=3` decode, or spec-verify, packing tokens by 64-bit bitmask-popcount overlap cut unique experts per tile **`28.54 -> 23.17` (`-18.8%` fewer unique experts/tile!)** on vanilla routing.

### Exact GPU Implementation (<5 us, Zero CPU Sync!)
- Input: router top-8 indices `idx[B, 8]` for batch `B ∈ [16..64]` (`E=384` -> six `uint64_t` bitmasks per token!).
- Single warp-cooperative GPU kernel (1 CTA, `< 5 us`):
  1. Build 384-bit mask `M[t][0..5]` per token `t` via `1ULL << (e & 63)`.
  2. Greedy pack `M=8` tiles: maintain `union_mask[0..5]`, score remaining tokens by `sum_{w=0..5} __popcll(M[t][w] & union_mask[w])`, emit permutation `perm[0..B-1]`.
  3. Permute MoE input rows with `perm`, run exact MoE GEMM, unpermute with `inv_perm` on residual add.
- **Compatibility:** 100% bit-exact (`max_abs_diff == 0.0`), **100% compatible with `FREE_RIDE` and `DSpark`**, transfers universally to EVERY MoE (`Inkling-2`, `Qwen4`, `DeepSeek`, `GLM`, `Llama-4`).

---

## PR-W11-4: `EXP-139` — `LAPR-AR` Layer-Adaptive Precision Spark RoCE All-Reduce (`2.70×` Wire Cut!)

### Plain-English Pitch
On `2× DGX Sparks` (`200 GbE RoCE v2`), `roce_allreduce_bf16` is the **`#1` prefill bottleneck (`18.92%`, `2,984 ms` at `16k`)** and **`#2` decode bottleneck (`15.0%`)**. `EXP-139` beats `EXP-085` (`2.51×`) all the way to **`2.70×` wire reduction (`5.93 bpe`)** at **`KL = 0.00142`, `100.00%` Top-1, and `100.0%` 2-hop Needle** — with **NO Error-Feedback** (which `EXP-085` proved hurts `4.4×–46×`).

### Exact Layer Schedule (594B `Inkling-2-Small`, 48 Layers)
- `L0` & `L47`: Exact `BF16` (`16.0 bpe`) — protects input embedding & final logit head.
- Global/AttnRes Boundaries (`L5, 11, 17, 23, 29, 35, 41`): `o_proj` in `FP8` (`8.25 bpe`), `mlp` in `WHT32 INT4` (`4.25 bpe`).
- Interior SWA (`39` layers): Both `o_proj` and `mlp` in `WHT32 INT4` (`4.25 bpe`).
- **Expected `2× DGX Spark` `16k` Prefill Gain:** Cuts `2,984 ms` RoCE wait by `~1,850 ms` (**`+12%–14%` end-to-end `PF16k`** on top of `2,578 tok/s` -> **`~2,900+ tok/s`**!).

---

## PR-W11-5: Pure-CPU `copy_first` Superstack (`EXP-122` + `EXP-120` + `EXP-174` + `EXP-193` + `EXP-194` + `EXP-202`)

- Strictly CPU-side inside TensorFold's existing `copy_first=true` branch (`depth.zig` / `Patch 0094`).
- **Zero GPU sync**, **zero `DSpark` call on winning streaks**, **100% SHA-256 bit-exact** across all temperatures (`T=0` and `T>0`!).
- Verified CPU latency & multi-workload acceptance gains logged in [`results/cpu_copy_first_superstack.json`](../results/cpu_copy_first_superstack.json).
