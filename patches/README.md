# TensorFold Patches (`0087`–`0095-v2`) for Inkling-2-Small (594B)

Nine clean, audited patches built on top of `@ashxhart`'s **TensorFold** (`TensorFold@29b5f9385`) and `@MiaAI_lab`'s **Inkling-2-Small** patch stack (`0001`–`0086`). Every CUDA kernel here compiles with **0 bytes stack frame and 0 bytes register spills** across `sm_80`, `sm_90`, `sm_120` (RTX PRO 6000 Blackwell), and `sm_121` (NVIDIA DGX Spark GB10).

All opt-in lossy features (`Patch 0091` Free-Ride-MoE and `Patch 0095-v2` 2.25-bit Anchor KV) default to **`0` (OFF)** in the compiled binary so default behavior stays **100% bit-exact** unless you turn them on.

---

## Patch Overview (Plain English)

| Patch | File | What It Does (Plain English) | Bit-Exact? | Key Runtime Flag(s) |
|---|---|---|---:|---|
| **`0087`** | [`0087-inkling2-small-dspark-q4-reduced-f32.patch`](0087-inkling2-small-dspark-q4-reduced-f32.patch) | **Bugfix:** Fixes a Patch `0063` out-of-bounds GPU memory read (`CUDA_ERROR_ILLEGAL_ADDRESS`) on discrete GDDR7 when running Q4 DSpark weights in non-RoCE TP=2 mode by adding FP32-output INT4 kernels (`tf_ink2s_q4_tcf_m1`/`m2`). | **100%** | Automatic when Q4 weights active |
| **`0088`** | [`0088-cuda-kprof-event-profiler.patch`](0088-cuda-kprof-event-profiler.patch) | **Profiler:** Lightweight per-kernel CUDA event timer (`TF_KPROF`) that measures exact GPU microseconds per kernel launch so every optimization is backed by hard numbers. | **100%** | `TF_KPROF=1` (default `0`), `TF_KPROF_EVERY=20000` |
| **`0089`** | [`0089-inkling2-small-mix-cl-rows-sm120.patch`](0089-inkling2-small-mix-cl-rows-sm120.patch) | **Multi-stream fix (`>=96` SMs):** Lifts the attention-residual mix row cap from `12 -> 32` on high-SM GPUs (like 188-SM `sm_120`) while keeping GB10 at `12`, fixing a 3x latency cliff (`53.5 -> 17.4 us`, **`+11.2%` `C3`**). | **100%** | Automatic on `>=96`-SM GPUs (`TF_INKLING2_MIX_CL_ROWS`) |
| **`0090`** | [`0090-cuda-p2p-ipc-allreduce-bf16.patch`](0090-cuda-p2p-ipc-allreduce-bf16.patch) | **Direct PCIe Gen5 GPU-to-GPU highway:** Replaces NCCL on single-host 2-GPU boxes with direct CUDA IPC BAR1 writes + graph-safe spin sync (**`114.4 GB/s` bidirectional = 92.3% PCIe Gen5 SOL**, `13.6 us/call`, `+4.85%` decode, `+5.7%` prefill). Leaves `TF_ROCE=1` DGX Sparks untouched. | **100%** | `TF_P2P=1` (default `1` on non-RoCE TP=2; `0` keeps NCCL) |
| **`0091`** | [`0091-inkling2-small-free-ride-moe.patch`](0091-inkling2-small-free-ride-moe.patch) | **Batch-aware expert pruning (`EXP-010` / `EXP-030`):** Keeps every MoE expert already needed by 2+ tokens in a batch ("free-riders", zero extra memory reads) and prunes only low-mass singleton tail experts. With weight re-scaling off (`RENORM=0`), pushes `2x RTX PRO 6000` to **`414.6 tok/s` `C3`** and `2x DGX Sparks` up **`+35% to +45%`** at `Math 90% / Code 100%`. | Default `0` (**100%**); Opt-in `1` (lossy) | `TF_INKLING2_FREE_RIDE=1` `TF_INKLING2_FREE_RIDE_KMIN=2` `TF_INKLING2_FREE_RIDE_PCORE=75` `TF_INKLING2_FREE_RIDE_RENORM=0` |
| **`0092`** | [`0092-cuda-p2p-dma-prefill-overlap.patch`](0092-cuda-p2p-dma-prefill-overlap.patch) | **Zero-SM Hardware DMA P2P Prefill:** Uses the GPU's dedicated PCIe DMA Copy Engine (`cuMemcpyDtoDAsync_v2`) on unused IPC slots 2–3 overlapped with boundary work, cutting prefill P2P **13.6x (`609 -> 44.8 ms`)** with **`0` extra VRAM** (`+2.4%–2.7%` prefill -> `8,758` peak). | **100%** | `TF_P2P_DMA=1` (default `1` when `TF_P2P=1`) |
| **`0093`** | [`0093-inkling2-small-mxfp8-weight-cache.patch`](0093-inkling2-small-mxfp8-weight-cache.patch) | **Static MXFP8 Dense Cache:** Converts static Q8 dense weights (`q`, `r`, `gate`, `o`; `2.04 GiB/GPU`) to MXFP8 once at startup instead of 1,156 times per prefill (**`+1.08%–1.52%`** across `16k–128k` on `sm_120`, **`+4.0%`** `PF16k` on Sparks, zero CUDA changes). | **100%** | `TF_INKLING2_MXFP8_CACHE=1` (default `0`) |
| **`0094`** | [`0094-inkling2-small-json-dual-sam16.patch`](0094-inkling2-small-json-dual-sam16.patch) | **Coding-Agent JSON Drafter (`EXP-031`):** Fixes `@bebuu_ai`'s JSON-escape BPE split bug (`32.5% -> 99.6%` match rate) with a dual raw + JSON-escaped prompt suffix index + `window_rows=16` (`+2 MiB` VRAM, zero CUDA changes): **`+51.0%` JSON (`525–565 tok/s` 1x)** and **`+69.2%` code refactor** on `sm_120`; **`106.4 tok/s` (`+47.9%` JSON / `+58.5%` refactor)** on `2x DGX Sparks`. | **100%** (`9/9` & `8/8` SHA-256) | `TF_INKLING2_COPY_DRAFTS=1` `TF_INKLING2_JSON_COPY=1` (default `0`) |
| **`0095-v2`** | [`0095-inkling2-small-kv-anchor2.patch`](0095-inkling2-small-kv-anchor2.patch) | **2.25-Bit Sink-Protected Page-0 Anchor KV (`EXP-009`, causality-fixed):** Keeps the first 64 "attention sink" tokens + 128-token tail in lossless 16-bit BF16, subtracts an 8-bit shared page anchor per 64-token page, and packs rotated residuals into 2-bit codes. Frees **`-4.48 GiB`** at `1M` ctx on `sm_120` (`PF32k 8,660`, `135k` Needle PASS) and **doubles `2x DGX Sparks` from `262K -> 512K` context for `+0.297 GiB` RAM** (**`DEC_GEO 72.7 (+45.8%)`**, **`C3 101.7`**, **`C2 94.2`**, `78.5k` & `135k` Needles PASS). | Default `0` (**100%**); Opt-in `1` (`draft=False` cached/uncached bit-exact) | `TF_INKLING2_KV_ANCHOR2=1` (requires `--kv-cache int4`; default `0`) |

> Note on `TF_INKLING2_FREE_RIDE_PCORE`: in Zig (`zig/src/families/inkling2/ops.zig`), `PCORE` is an integer percentage (`0` to `100`, e.g., `75` for 75%, default `80`).

---

## How to Apply & Verify

1. **Apply cleanly onto a patched TensorFold tree** (e.g., `TensorFold@29b5f9385` with `MiaAI-Lab/Inkling-2-Small-DGX-Sparks` base patches `0001`–`0086` applied):

```bash
# Dry-run every patch first
for p in patches/008[7-9]-*.patch patches/009[0-5]-*.patch; do
  echo "Checking $p ..."
  git apply --check "$p"
done

# Apply in order
for p in patches/008[7-9]-*.patch patches/009[0-5]-*.patch; do
  git apply "$p"
done
```

2. **Compile & verify bit-exact default behavior:**
   - Build TensorFold for your target architecture (`-Dsm=120` for RTX PRO 6000 Blackwell, `-Dsm=121` for DGX Spark GB10).
   - Run with all opt-in lossy flags at `0` (`TF_INKLING2_FREE_RIDE=0 TF_INKLING2_KV_ANCHOR2=0`) to confirm identical SHA-256 token hashes against stock.
   - Verify throughput, determinism, Math/Code accuracy, and Needle-in-a-Haystack recall with [`../scripts/verify_endpoint.py`](../scripts/verify_endpoint.py):

```bash
python scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --concurrency 1,2,3
```

3. **Full walkthroughs:**
   - Serving recipe (2x RTX PRO 6000 + 2x DGX Spark comparison): [`../recipes/inkling-2-small-2x-rtx-pro-6000.md`](../recipes/inkling-2-small-2x-rtx-pro-6000.md)
   - Dual-cluster benchmark report & honest kill-tests: [`../writeups/dual_cluster_speed_climb_report.md`](../writeups/dual_cluster_speed_climb_report.md)
