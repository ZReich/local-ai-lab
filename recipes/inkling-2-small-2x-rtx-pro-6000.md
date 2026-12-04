# Recipe: 594B Inkling-2-Small on 2x RTX PRO 6000 Blackwell (300 W Cap)

Serve the 594-billion-parameter **[Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)** locally across **2x NVIDIA RTX PRO 6000 Blackwell Max-Q** cards (`sm_120`, 192 GiB total VRAM, 300 W/card cap) with a **1M-token (1,048,576) 2.25-bit sink-protected KV window** (`-4.48 GiB` VRAM freed), **`414.6 tok/s`** 3-stream code batch, **`525–565 tok/s`** 1-stream JSON tool calls (`9/9` SHA-256 bit-exact), and **`8,660 tok/s`** 32k prompt prefill.

Built on [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`TensorFold@29b5f9385`) and [`MiaAI-Lab/Inkling-2-Small-DGX-Sparks`](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks) (`0001`–`0086`), plus our 9 installable patches in [`patches/`](../patches/README.md):
- **Patch Stack (`0087`–`0095-v2`):** [`patches/README.md`](../patches/README.md) (`0 B` stack frame, `0 B` register spills across `sm_80..sm_121`)
- **Dual-Cluster Engineering Report:** [`writeups/dual_cluster_speed_climb_report.md`](../writeups/dual_cluster_speed_climb_report.md)
- **Upstream PRs:** [PR #11 (Free-Ride MoE Pruning)](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/11) · [PR #12 (sm_120 + Q4 OOB Fix + Direct PCIe P2P + DMA)](https://github.com/MiaAI-Lab/Inkling-2-Small-DGX-Sparks/pull/12)

---

## Hardware, Weights & Memory Budget

| Item | 2x RTX PRO 6000 (`sm_120`, Primary) | 2x DGX Spark (`sm_121`, Cross-Cluster) |
|---|---|---|
| **GPUs / Memory** | 2x 96 GiB GDDR7 (192 GiB total) | 2x 128 GB unified LPDDR5X (256 GB total) |
| **Power / Interconnect** | `300.00 W`/card cap, PCIe Gen5 x16 P2P (**114.4 GB/s** bidir, 92.3% SOL) | Compact desktop, 200 GbE ConnectX-7 RoCE v2 (`TF_ROCE=1`) |
| **Quantization** | `2.1528 bpw` EXL3 (`mcg`, 48/48 `shared_gu_in=true`, `post_ldlq_sv`) | [`Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw`](https://huggingface.co/Mia-AiLab/Inkling-2-Small-EXL3-2.55bpw) (`2.55 bpw`) |
| **KV Cache (`0095-v2`)** | **`1,048,576` (1M) tokens** (`--kv-cache int4` + `TF_INKLING2_KV_ANCHOR2=1`, `PARALLEL=3`) | **`524,288` (512K) tokens** (`--kv-cache int4` + `TF_INKLING2_KV_ANCHOR2=1`, doubled from 262K) |
| **Resident Footprint** | **`182.3 GiB`** (`-4.48 GiB` freed vs INT4 KV; `7.86 GiB` free across both GPUs) | **`102.14 GiB/Spark`** (`+0.297 GiB` RAM total for 2x context!) |

**Prerequisites:** CUDA Toolkit 13+, Zig `0.17.0`, Docker with NVIDIA Container Toolkit (or native Linux build), and a `shared_gu_in=true` EXL3 checkpoint (if quantizing with [`MiaAI-Lab/exl3-fast-quant`](https://github.com/MiaAI-Lab/exl3-fast-quant), ensure every MoE layer shares one `suh` across `gate_proj` and `up_proj` so Blackwell `sm_120a` MXFP8 prompt kernels and `down_fuse` stay enabled).

---

## Verified Performance (`Patches 0087–0095-v2`)

Every metric below was measured on real silicon using mirrored A-B-B-A runs, SHA-256 determinism checks, Math/Code suites, and verbatim long-context needles:

| Benchmark | 2x DGX Spark Live (`0095-v2`, **512K**) | 2x RTX PRO 6000 Untuned | 2x RTX PRO 6000 Live (`0095-v2`, **1M**) | Gain vs Untuned |
| :--- | :---: | :---: | :---: | :---: |
| **1x JSON Tool Calls (`Patch 0094`)** | **106.4 tok/s** *(+47.9%, 8/8 SHA)* | ~360 tok/s | **525–565 tok/s** *(9/9 SHA-256 exact)* | **+51.0% (Bit-Exact)** |
| **3x Code Batch (`Patch 0091 + 0095-v2`)** | **101.7 tok/s** *(+53.6%)* | 283.1 tok/s | **414.6 tok/s** *(406.4 ABBA mean)* | **+46.5%** |
| **2x Code Batch** | **94.2 tok/s** *(+107.3%)* | 294.2 tok/s | **376.7 tok/s** | **+28.0%** |
| **Decode Geomean (`DEC_GEO`)** | **72.7 tok/s** *(+45.8%)* | 204.1 tok/s | **267.1 tok/s** | **+30.9%** |
| **1x Code Stream** | **76.3 tok/s** *(+23.1%)* | 206.9 tok/s | **251.8 tok/s** | **+21.7%** |
| **1x Sampled (T=0.7)** | **44.7 tok/s** *(S2 62.1)* | 102.2 tok/s | **150.0 tok/s** *(S2 229.6)* | **+46.8%** |
| **16k / 32k / 64k Prefill** | **2,244 / 2,460 / 2,345 tok/s** | `5,530` (32k) | **8,605 / 8,660 / 8,273 tok/s** | **+56.6%** (32k) |
| **135k / 205k Prefill & Needles** | **78.5k & 135k PASS** (`2,194 PF`, `~35+` dec) | 1M INT4 KV | **135k (`7,573 PF`) & 205k (`6,488 PF`) PASS** | **100% Code · 90% Math** |

---

## Quick Start

### 1. Apply Patches `0087`–`0095-v2` and Build `tensorfold-native`

Start from a `TensorFold@29b5f9385` checkout with `MiaAI-Lab/Inkling-2-Small-DGX-Sparks` base patches (`0001`–`0086`) applied, then apply our patches in order:

```bash
git clone https://github.com/ZReich/local-ai-lab.git
cd /path/to/your/TensorFold

# Dry-run first, then apply 0087 through 0095-v2
for p in /path/to/local-ai-lab/patches/008[7-9]-*.patch /path/to/local-ai-lab/patches/009[0-5]-*.patch; do
  git apply --check "$p" && git apply "$p"
done

# Build for 2x RTX PRO 6000 (sm_120); use -Dsm=121 for DGX Spark GB10
zig build native install -Dsm=120 -Dstrip=true
```

### 2. Launch Ranked Workers (TP=2)

First verify both RTX PRO 6000 GPUs are power-capped cleanly at 300 W (optional sanity check):

```bash
nvidia-smi --query-gpu=index,name,power.limit,memory.total --format=csv,noheader
```

Export the production environment flags and launch rank 1 then rank 0 (mounting your checkpoint directory at `/models/ink`):

```bash
# Shared performance + memory flags for 2x RTX PRO 6000 (Patches 0087-0095-v2)
export TF_P2P=1                          # Patch 0090: direct CUDA IPC PCIe5 P2P (set 0 on RoCE Sparks)
export TF_P2P_DMA=1                      # Patch 0092: hardware DMA Copy Engine prefill overlap
export TF_INKLING2_MXFP8_CACHE=1         # Patch 0093: pre-cache static Q8 dense weights as MXFP8
export TF_INKLING2_COPY_DRAFTS=1         # Prompt suffix drafting
export TF_INKLING2_JSON_COPY=1           # Patch 0094: dual raw + JSON-escaped suffix index (100% bit-exact)
export TF_INKLING2_GLOBAL_POOL_TOKENS=1048576

# Opt-in lossy speed/context wins (set both to 0 for 100% bit-exact baseline against stock)
export TF_INKLING2_FREE_RIDE=1           # Patch 0091 / EXP-030
export TF_INKLING2_FREE_RIDE_KMIN=2
export TF_INKLING2_FREE_RIDE_PCORE=75    # Integer percent (0..100 -> 75%)
export TF_INKLING2_FREE_RIDE_RENORM=0    # Mandatory EXP-030 fix: leave kept router weights untouched
export TF_INKLING2_KV_ANCHOR2=1          # Patch 0095-v2: 2.25-bit sink-protected anchor KV

# Example launch (single host, 2x RTX PRO 6000 on 127.0.0.1:8000):
# Rank 1 (worker) and Rank 0 (API server) share the same host IPC namespace (--ipc=host)
# Pass --kv-cache int4 --context 1048576 --parallel 3 --drafter /models/ink --vision
```

> **2x DGX Spark (`sm_121`) note:** Set `TF_ROCE=1` (leave `TF_P2P=0`), `CONTEXT=524288`, `PARALLEL=4`, `--kv-cache int4`, `TF_INKLING2_KV_ANCHOR2=1`, `TF_INKLING2_MXFP8_CACHE=1`, `TF_INKLING2_COPY_DRAFTS=1`, `TF_INKLING2_JSON_COPY=1`, and `TF_INKLING2_FREE_RIDE=1` (`KMIN=2`, `PCORE=75`, `RENORM=0`). Full Spark cluster scaffolding lives in `MiaAI-Lab/Inkling-2-Small-DGX-Sparks` (`start.sh` / `scripts/config.sh`).

### 3. Smoke Test & Full Endpoint Verification

```bash
curl -fsS http://127.0.0.1:8000/v1/models

curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Inkling-2-Small","messages":[{"role":"user","content":"Write a Python quicksort."}],"max_tokens":256,"temperature":0}'

# Full throughput (1x/2x/3x), determinism, quality (5/5), and 4k/16k needle check:
python scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --concurrency 1,2,3
```

---

## Key Runtime Flags (`patches/0087`–`0095-v2`)

| Variable | Default in Binary | Production Setting | Bit-Exact? | What It Controls |
|---|---:|---:|---:|---|
| `TF_P2P` | `1` (non-RoCE TP2) | `1` (`0` on Sparks) | **100%** | Direct CUDA IPC BAR1 P2P AllReduce (`114.4 GB/s` bidir) |
| `TF_P2P_DMA` | `1` (with `TF_P2P=1`) | `1` | **100%** | Hardware DMA Copy Engine prefill (`cuMemcpyDtoDAsync_v2`) |
| `TF_INKLING2_MIX_CL_ROWS` | `32` (`>=96` SM) / `12` | auto | **100%** | Fixes 3-stream `mix_cl` latency cliff on 188-SM `sm_120` |
| `TF_INKLING2_MXFP8_CACHE` | `0` | `1` (`+2.04 GiB/GPU`) | **100%** | Caches static Q8 dense weights (`q`, `r`, `gate`, `o`) as MXFP8 |
| `TF_INKLING2_JSON_COPY` | `0` | `1` (with `COPY_DRAFTS=1`) | **100%** | Dual raw + JSON-escaped suffix index (`window_rows=16`) |
| `TF_INKLING2_FREE_RIDE` | `0` | `1` (`KMIN=2`, `PCORE=75`, `RENORM=0`) | Opt-in lossy | Batch-aware singleton tail MoE pruning (leave `RENORM=0`) |
| `TF_INKLING2_KV_ANCHOR2` | `0` | `1` (with `--kv-cache int4`) | Opt-in lossy | 2.25-bit Sink-Protected Page-0 Anchor-WHT global KV |
| `TF_KPROF` / `TF_KPROF_EVERY` | `0` / `20000` | `0` (`1` for debug) | **100%** | Per-kernel CUDA event microsecond profiler |

---

## Next Upstream PR Blueprints Queued

Now that `Patches 0087`–`0095-v2` are live, the next wave of audited kernel and intelligence upgrades is detailed in [`pr-blueprints-and-master-roadmap.md`](pr-blueprints-and-master-roadmap.md):
- **PR-1 (`EXP-059`):** Fused BF16 One-Shot P2P/IBGDA AllReduce + Cached-`inv_rms` Block-AttnRes + PreNorm (`-0.75 ms/step` PRO 6000, `-2.0 ms/step` Spark, bit-exact)
- **PR-2 (`EXP-060`):** 3-stage `cp.async` EXL3 MoE + zero-SMEM warp-register `SwiGLU + down.suh + H_128` epilogue (`-1.05 to -2.29 ms/step`, bit-exact)
- **PR-3 (`EXP-062` + `EXP-055` + `EXP-047`):** 6-bucket single-graph persistent indirect MoE pool + Pre-Layer-0 JSON FSM pruning + bit-exact Live-Router MoE Trim
- **PR-4 (`EXP-063`):** Tail-8 `H-Mend` FP8 `r=16` Cholesky-SVD repair (`0.26 GiB/GPU`, fits inside existing VRAM headroom)
- **PR-5 (`EXP-058` + `EXP-065`):** Async dual-rig `2x DGX Spark` helper daemon + `CortexScrub` SWA-1024 DDR5 rewind
