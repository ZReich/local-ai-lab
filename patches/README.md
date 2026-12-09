# TensorFold Patches (`0086`–`0100`) for Inkling-2-Small (594B)

Fifteen clean, pure-LF, audited patches built on top of `@ashhart`'s **TensorFold** (`TensorFold@29b5f9385`) and `@MiaAI_lab`'s **Inkling-2-Small** base patch stack (`0001`–`0085`). Every CUDA kernel here compiles with **0 bytes stack frame and 0 bytes register spills** across `sm_80`, `sm_90`, `sm_120` (RTX PRO 6000 Blackwell), and `sm_121` (NVIDIA DGX Spark GB10).

> **Want the complete turnkey deployment bundle (`0001`–`0100` + Dockerfile + `start-sm120.sh` + `2x DGX Spark` launcher)?** Clone **[ZReich/Inkling-2-Small-Blackwell-TensorFold](https://github.com/ZReich/Inkling-2-Small-Blackwell-TensorFold)**.

All opt-in lossy features (`Patch 0091`, `0095-v2`, `0096-v2`, `0097`, `0100`) default to **`0` (OFF)** in the compiled binary so default behavior stays **100% bit-exact** unless you turn them on.

---

## Patch Overview (Plain English)

| Patch | File | Target | What It Does (Plain English) | Bit-Exact? | Key Runtime Flag(s) |
|---|---|---|---|---:|---|
| **`0086`** | [`0086-inkling2-small-admit-sm120.patch`](0086-inkling2-small-admit-sm120.patch) | `sm_120` | **Desktop Blackwell Bring-Up:** Admits RTX PRO 6000 (`sm_120`) in the Inkling-2-Small architecture gate alongside DGX Spark (`sm_121`). | **100%** | Automatic on `sm_120` |
| **`0087`** | [`0087-inkling2-small-dspark-q4-reduced-f32.patch`](0087-inkling2-small-dspark-q4-reduced-f32.patch) | `sm_120` | **Bugfix:** Fixes a Patch `0063` out-of-bounds GPU memory read (`CUDA_ERROR_ILLEGAL_ADDRESS`) on discrete GDDR7 when running Q4 DSpark weights in non-RoCE TP=2 mode by adding FP32-output INT4 kernels (`tf_ink2s_q4_tcf_m1`/`m2`). | **100%** | Automatic when Q4 weights active |
| **`0088`** | [`0088-cuda-kprof-event-profiler.patch`](0088-cuda-kprof-event-profiler.patch) | Both | **Profiler:** Lightweight per-kernel CUDA event timer (`TF_KPROF`) that measures exact GPU microseconds per kernel launch so every optimization is backed by hard numbers. | **100%** | `TF_KPROF=1` (default `0`), `TF_KPROF_EVERY=20000` |
| **`0089`** | [`0089-inkling2-small-mix-cl-rows-sm120.patch`](0089-inkling2-small-mix-cl-rows-sm120.patch) | `sm_120` | **Multi-stream fix (`>=96` SMs):** Lifts the attention-residual mix row cap from `12 -> 32` on high-SM GPUs (188-SM `sm_120`) while keeping GB10 at `12`, fixing a 3x latency cliff (`53.5 -> 17.4 us`, **`+11.2%` `C3`**). | **100%** | Automatic on `>=96`-SM GPUs (`TF_INKLING2_MIX_CL_ROWS`) |
| **`0090`** | [`0090-cuda-p2p-ipc-allreduce-bf16.patch`](0090-cuda-p2p-ipc-allreduce-bf16.patch) | `sm_120` | **Direct PCIe Gen5 GPU-to-GPU highway:** Replaces NCCL on single-host 2-GPU boxes with direct CUDA IPC BAR1 writes + graph-safe spin sync (**`114.4 GB/s` bidirectional = 92.3% PCIe Gen5 SOL**, `13.6 us/call`, `+4.85%` decode, `+5.7%` prefill). Leaves `TF_ROCE=1` DGX Sparks untouched. | **100%** | `TF_P2P=1` (default `1` on non-RoCE TP=2; `0` keeps NCCL) |
| **`0091`** | [`0091-inkling2-small-free-ride-moe.patch`](0091-inkling2-small-free-ride-moe.patch) | Both | **Batch-aware expert pruning (`EXP-030`):** Keeps every MoE expert already needed by 2+ tokens in a batch ("free-riders") and prunes only low-mass singleton tail experts. With weight re-scaling off (`RENORM=0`), lifts `2x RTX PRO 6000` to **`422.5 tok/s` `C3`** and `2x DGX Sparks` up **`+45.8%`** `DEC_GEO` (`C3 104.1` avg / `114.8` pk) at `Math 90% / Code 100%`. | Default `0` (**100%**); Opt-in `1` | `TF_INKLING2_FREE_RIDE=1` `TF_INKLING2_FREE_RIDE_KMIN=2` `TF_INKLING2_FREE_RIDE_PCORE=75` `TF_INKLING2_FREE_RIDE_RENORM=0` |
| **`0092`** | [`0092-cuda-p2p-dma-prefill-overlap.patch`](0092-cuda-p2p-dma-prefill-overlap.patch) | `sm_120` | **Zero-SM Hardware DMA P2P Prefill:** Uses the GPU's dedicated PCIe DMA Copy Engine (`cuMemcpyDtoDAsync_v2`) on unused IPC slots 2–3 overlapped with boundary work, cutting prefill P2P **13.6x (`609 -> 44.8 ms`)** with **`0` extra VRAM**. | **100%** | `TF_P2P_DMA=1` (default `1` when `TF_P2P=1`) |
| **`0093`** | [`0093-inkling2-small-mxfp8-weight-cache.patch`](0093-inkling2-small-mxfp8-weight-cache.patch) | Both | **Static MXFP8 Dense Cache:** Converts static Q8 dense weights (`q`, `r`, `gate`, `o`; `2.04 GiB/GPU`) to MXFP8 once at startup instead of 1,156 times per prefill (**`+1.08%–1.52%`** on `sm_120`, **`+4.0%`** `PF16k` on Sparks, zero CUDA changes). | **100%** | `TF_INKLING2_MXFP8_CACHE=1` (default `0`) |
| **`0094`** | [`0094-inkling2-small-json-dual-sam16.patch`](0094-inkling2-small-json-dual-sam16.patch) | Both | **Coding-Agent JSON Drafter (`EXP-031`):** Fixes `@bebuu_ai`'s JSON-escape BPE split bug (`32.5% -> 99.6%` match rate) with a dual raw + JSON-escaped prompt suffix index + `window_rows=16` (`+2 MiB` VRAM, zero CUDA changes): **`GEO_JSON 384.2–384.9`** (`525–565` 1x bursts) on `sm_120`; **`GEO_JSON 111.4–113.2` (`+57.2%`)** on `2x DGX Sparks`. | **100%** (`9/9` & `8/8` SHA-256) | `TF_INKLING2_COPY_DRAFTS=1` `TF_INKLING2_JSON_COPY=1` (default `0`) |
| **`0095-v2`** | [`0095-inkling2-small-kv-anchor2.patch`](0095-inkling2-small-kv-anchor2.patch) | Both | **2.25-Bit Sink-Protected Anchor KV (`EXP-009`, causality-fixed):** Keeps the first 64 sink tokens + 128-token tail in BF16, subtracts an FP8 page anchor per 64-token page, and packs rotated residuals into 2-bit codes. Frees **`-4.48 GiB`** at `1M` on `sm_120` (**512K & ~1M Needles PASS**) and **quadruples `2x DGX Sparks` `262K -> 1,048,576 (1M)`** (**6/6 Needles PASS up to `981k`** with `4.98 GiB` min free RAM!). | Default `0` (**100%**); Opt-in `1` | `TF_INKLING2_KV_ANCHOR2=1` (requires `--kv-cache int4`; default `0`) |
| **`0096-v2`** | [`0096-inkling2-small-prefill-moe-skip.patch`](0096-inkling2-small-prefill-moe-skip.patch) | Both | **Anchor-Protected Prefill MoE Skip (`EXP-069 TIERA=2`):** Skips low-`||x||_2` tokens during prefill on interior SWA layers while keeping all 9 Global-Attention & AttnRes anchor layers at `0%` skip (**`PF32k 9,760–9,792`**, pk `9,811+`, `PF64k 9,350–9,368`, `PF128k 8,505` on `sm_120`; live on BOTH clusters). | Default `0` (**100%**); Opt-in | `TF_INKLING2_PREFILL_SKIP` (Tier-A profile) |
| **`0097`** | [`0097-inkling2-small-dual-free-ride.patch`](0097-inkling2-small-dual-free-ride.patch) | `sm_120` | **Dual-Threshold `FREE_RIDE` (`EXP-116`, pure Zig):** Applies `k1/p65` on the 39 SWA layers and protects the 9 anchor layers at `k6/p90` (`renorm=0`). Live on `2x RTX PRO 6000`: **`GEO_ALL +2.18%`**, **`eval 3x 342.0 (+14.7%)`**, `Math 90%`, `Code 100%`, `Hard-20 17/20`, `512K` & `~1M` Needles PASS. | Default `0` (**100%**); Opt-in | `TF_INKLING2_FREE_RIDE=1` (dual-threshold active on `sm_120`) |
| **`0098`** | [`0098-inkling2-small-diff-mirror.patch`](0098-inkling2-small-diff-mirror.patch) | Both | **`DIFF-MIRROR` Edit-Cursor Drafter (`EXP-193`, pure Zig, 0 CUDA, 0 VRAM):** Tracks a dual edit cursor inside TensorFold's CPU drafter for code edits. Live on BOTH clusters: `sm_120` **`diff_patch 338–346 (+49.7%, Zig 372.5 +63.5%)`**, `GEO_ALL 370.5–375.6`; `2x DGX Sparks` **`diff_patch 102.9 (+49.8%, Zig 113.0 +57.8%)`**, `GEO_ALL 108.3–110.1`. | **100%** (target-verified lossless) | `TF_INKLING2_DIFF_MIRROR=1` |
| **`0099`** | [`0099-inkling2-exl3-dec-down-nk128.patch`](0099-inkling2-exl3-dec-down-nk128.patch) | `sm_121` | **DGX Spark `sm_121a` 128-Col L2-Cached EXL3 `down_proj` Kernel (`EXP-045-V2`):** Custom 4-N-warp zero-SMEM-epilogue decode kernel (`0 B` spills `sm_80..sm_121a`, 6/6 deterministic legs) tuned specifically for 20-SM GB10 (`2x DGX Spark` **`C3 104.1` avg / `114.8` pk**). *(Kept off on 188-SM `sm_120` where 64-col is optimal.)* | **100%** | `TF_INKLING2_EXL3_DEC_DOWN_NK=1` (`sm_121a`) |
| **`0100`** | [`0100-inkling2-roce-prefill-comp.patch`](0100-inkling2-roce-prefill-comp.patch) | `sm_121` | **Coalesced `LAPR-AR` RoCE Prefill Compression (`EXP-139`):** Cuts 200 GbE RoCE prefill wire traffic with 256-block CTA-coalesced WHT32-INT4 (`3.56x` wire cut) on SWA/MLP + 128-block FP8-E4M3 (`1.88x` cut) on global attention + exact BF16 on L0/L47 (`0 B` spills `sm_80..sm_121a`, bit-identical across ranks). Lifts `2x DGX Sparks` to **`PF16k 2,903` avg / `2,918` pk (`eval PF16k 2,929`, `+25.7%` vs Mia)**, **`PF32k 2,901–2,924`**, **`PF64k 2,827–2,873`**, and **6/6 Needles PASS up to `~1M`**! | Default `0` (**100%**); Opt-in `2` (bit-identical across ranks) | `TF_ROCE_COMP=2` (`sm_121` `TF_ROCE=1`) |
| **`0104`** | [`0104-flashnext-fp8-expert-lru-ddr5-cache.patch`](0104-flashnext-fp8-expert-lru-ddr5-cache.patch) | `sm_120` | **GPU-Resident CUDA-Graph Online-LRU & ClassLRU Paged MoE (FlashNext FP8):** Keeps `TF_FLASHNEXT_EXPERT_LRU_SLOTS` hot experts in VRAM and backs all 256 experts in `DEVICEMAP` pinned DDR5 (`52.1 GB/s` zero-copy `uint4` GPU copy kernel, zero CPU syncs, CUDA-graph capturable). Live on `Qwen4-35B-FP8`: **`108.5 tok/s` (`87.1%` oracle, `95.8%` hit)** pure decode and **`184.2 tok/s` (`3.49x` naive static, `92.8%` hit)** with **`DFlash2` `K=8`** (`ClassLRU` beats `LRU` under `DFlash2`). | **100%** (default `0` off) | `TF_FLASHNEXT_EXPERT_LRU_SLOTS=128` `TF_FLASHNEXT_EXPERT_LRU_MODE=lru\|classlru` |
| **`0105`** | [`0105-inkling2-small-exclusive-duplex-lru-ddr5-cache.patch`](0105-inkling2-small-exclusive-duplex-lru-ddr5-cache.patch) | `sm_120` TP=2 | **Dual-GPU TP=2 Hybrid 1-Way H2D + Exclusive Full-Duplex Swap Paged MoE (`366.5 GiB` `Inkling-2-Small` `NVFP4+MXFP8`):** Runs the full official `366.5 GiB` 594B ModelOpt checkpoint (`48L x 384E`, `k=8`) + `DSpark/MTP` across `2x RTX PRO 6000` (`192 GiB` VRAM) at **`79.5 tok/s` code / `61.9` edit / `61.7` prose**, 100% SHA bit-exact. Exclusive mode cuts DDR5 usage to **`206.4 GiB`** (`170 GiB` free); Hybrid Auto mode uses `52.1 GB/s`/GPU 1-way H2D on NVFP4 + Exclusive Swap on MXFP8 with heterogeneous slots (`196/136`). | **100%** (default `0` off) | `TF_INKLING2_EXPERT_LRU_SLOTS_NVFP4=196` `TF_INKLING2_EXPERT_LRU_SLOTS_MXFP8=136` `TF_INKLING2_EXPERT_LRU_POLICY=auto\|exclusive` |

> Note on `TF_INKLING2_FREE_RIDE_PCORE`: in Zig (`zig/src/families/inkling2/ops.zig`), `PCORE` is an integer percentage (`0` to `100`, e.g., `75` for 75%, default `80`).

---

## How to Apply & Verify

1. **Apply cleanly onto a patched TensorFold tree** (e.g., `TensorFold@29b5f9385` with `MiaAI-Lab/Inkling-2-Small-DGX-Sparks` base patches `0001`–`0086` applied):

```bash
# Dry-run every patch first
for p in patches/008[7-9]-*.patch patches/009[0-9]-*.patch patches/0100-*.patch; do
  echo "Checking $p ..."
  git apply --check "$p"
done

# Apply in order
for p in patches/008[7-9]-*.patch patches/009[0-9]-*.patch patches/0100-*.patch; do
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
