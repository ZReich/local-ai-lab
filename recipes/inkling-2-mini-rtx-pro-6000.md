# Recipe: Inkling-2-Mini (C4 NVFP4) on RTX PRO 6000 Blackwell (300 W Cap)

Serve **[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (26.4B total / 3.4B active looped MoE + native vision) on **1x or 2x NVIDIA RTX PRO 6000 Blackwell** (`sm_120`, 96 GiB GDDR7/card, 300 W/card cap) with **three concurrent 1M-token FP8 KV windows per GPU** (`1,047,552` tokens/stream), **100% bit-exact** DFlash2 speculative decoding (`6/6` + `1k-pad` `exact.py PASS`), and **`768.8 tok/s`** 1-GPU (`1,028.6+ tok/s` 2-GPU) throughput.

Built on [`MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold`](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold) and [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), with all 5 verified `sm_120` improvements submitted upstream:
- **Upstream PR #1 (Patch `0051`):** [Calibrated `sm_120` verify & DFlash2 hold cost tables](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/1)
- **Upstream PR #2 (Patches `0052` + `0053`):** [NVFP4 `cp.async D=2`, `wide_graph_cap=256`, and templated loop/mix fusion](https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold/pull/2)

---

## Hardware, Prerequisites & VRAM Budget

- **GPU:** 1x or 2x **NVIDIA RTX PRO 6000 Blackwell** (96 GiB GDDR7, `sm_120`, 188 SMs, 300 W Max-Q cap)
- **System:** x86_64 Linux, NVIDIA driver with CUDA 13+, Docker + NVIDIA Container Toolkit, ~15 GB free under Docker root, ~21 GB disk for checkpoints (`thinkingmachines/Inkling-2-Mini` ~18.8 GB + `incoai/Inkling-2-Mini-DFlash2` ~1 GB)

### 96 GiB VRAM Breakdown (`CONTEXT=1047552`, `PARALLEL=3`, `KV_DTYPE=fp8`, `DRAFTER=dflash2`)
- **Model + Drafter + Vision weights:** `17.40 GiB` target + `1.52 GiB` DFlash2 + `0.59 GiB` `inkling2_vision`
- **3x 1M active KV streams (`fp8`):** `51.81 GiB` (`17.27 GiB`/stream x 3 = `3,142,656` served / `3,145,728` physical tokens)
- **Prompt cache + reserve:** `8.6 GiB` prompt cache + `4.0 GiB` VRAM reserve (`~83.0 GiB` total used on a 96 GiB GPU)
- **Higher concurrency option:** `CONTEXT=262144 PARALLEL=8` serves 8 concurrent 256k streams (`4.59 GiB`/stream)

---

## Verified Numbers (100% Bit-Exact)

All numbers below are measured on `RTX PRO 6000 Blackwell (300 W)` with pinned-seed A-B-B-A runs and strict bit-exact verification:

- **Single RTX PRO 6000 (`PARALLEL=3`, 1M FP8 KV):**
  - **1x Code Stream (`C1`):** `332.2 tok/s` (`+3.7%` via Patch `0053`)
  - **2x Code Batch (`C2`):** `616.7 tok/s` (`+5.3%` via Patch `0053`)
  - **3x Code Batch (`C3`):** `768.8 tok/s` (`+3.1%` via Patch `0053`)
  - **16k / 32k / 64k Prompt Prefill:** `20,940 / 20,228 / 17,997 tok/s`
  - **64k Cached Decode:** `155.6 tok/s`
- **Dual RTX PRO 6000 (2x Independent 1M Pools with Prefix-Affinity Routing):** `1,028.6+ tok/s` aggregate throughput
- **Exactness & Long-Context Proof:**
  - `tools/exact.py`: **`6/6` + `1k-pad` PASS** (`drafted` == `"draft": false` == 3-way concurrent)
  - **200k Needle-in-a-Haystack @ 60% depth:** PASS

---

## Quick Start

### Option A: Single RTX PRO 6000 (GPU 0 on `http://127.0.0.1:8000`)

```bash
# 1. Clone MiaAI-Lab's base recipe and pull PR #1 (0051) + PR #2 (0052-0053)
git clone https://github.com/MiaAI-Lab/Inkling-2-Mini-RTX-PRO-6000-TensorFold.git
cd Inkling-2-Mini-RTX-PRO-6000-TensorFold

git fetch origin pull/1/head:pr-0051 && git merge --no-edit pr-0051
git fetch origin pull/2/head:pr-0052-0053 && git merge --no-edit pr-0052-0053

# 2. Build image, download SHA-256 verified weights, and start on GPU 0 (port 8000)
PORT=8000 \
TF_INKLING2_GLOBAL_ZCAP=128 \
TF_INKLING2_DFLASH2_CHANCES_SHARED=1 \
./start.sh
```

> Note: `./start.sh` handles Docker build (`sm_120`, CUDA 13.3, Zig `0.17.0`, `libtfgrammar.so`), Hugging Face weight download, SHA-256 verification, and container startup automatically.

### Option B: Dual RTX PRO 6000 (2x Independent Replicas, Zero TP Overhead)

Because `Inkling-2-Mini` + 3x 1M FP8 KV fits comfortably inside a single 96 GiB card, running **two independent replicas** (`GPU_ID=0` and `GPU_ID=1`) avoids all cross-GPU PCIe synchronization and doubles prompt-cache capacity:

```bash
# Replica 0 on GPU 0 (port 8001)
GPU_ID=0 CONTAINER_NAME=inkling2-mini-gpu0 PORT=8001 \
TF_INKLING2_GLOBAL_ZCAP=128 TF_INKLING2_DFLASH2_CHANCES_SHARED=1 \
./start.sh

# Replica 1 on GPU 1 (port 8002)
GPU_ID=1 CONTAINER_NAME=inkling2-mini-gpu1 PORT=8002 \
TF_INKLING2_GLOBAL_ZCAP=128 TF_INKLING2_DFLASH2_CHANCES_SHARED=1 \
./start.sh
```

Route requests across `127.0.0.1:8001` and `127.0.0.1:8002` with any prefix-affinity HTTP router on port `8000` so multi-turn conversations stick to the same warm prompt cache.

### Smoke Test & Verification

```bash
curl -fsS http://127.0.0.1:8000/v1/models

curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Inkling-2-Mini","messages":[{"role":"user","content":"Write a Python fibonacci function."}],"max_tokens":256,"temperature":0}'

# Bit-exactness & long-context gates from Mia's tools/
API_URL=http://127.0.0.1:8000 python3 tools/exact.py
API_URL=http://127.0.0.1:8000 python3 tools/needle.py

# Or run Local AI Lab's zero-dependency OpenAI suite (throughput + determinism + 5/5 quality + needle):
python3 /path/to/local-ai-lab/scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1 --concurrency 1,2,3
```

---

## Key Configuration & `sm_120` Tunables

| Variable | Recommended Value | Role |
|---|---|---|
| `GPU_ID` / `SM` | `0` / `120` | Single GPU index and Blackwell SASS target |
| `CONTEXT` / `PARALLEL` | `1047552` / `3` | 1M physical KV ring across 3 concurrent streams (`262144` / `8` for high concurrency) |
| `KV_DTYPE` / `DRAFTER` | `fp8` / `dflash2` | FP8 target KV cache + `incoai/Inkling-2-Mini-DFlash2` block drafter |
| `TF_INKLING2_SM120_COSTS` | `1` (`Patch 0051`) | Enables `sm_120`-timed verify (`8.1–30.3 ms`) & DFlash2 hold (`0.80–1.26 ms`) tables |
| `TF_INKLING2_SHARED_COSTS` / `HOLD_COSTS` | `1` / `1` | Re-enables cost-calibrated planner (now safe on `sm_120` with `Patch 0051`) |
| `TF_INKLING2_GLOBAL_ZCAP` | `128` | Cuts 896 empty global-attention z-blocks at 1M context (`+1.2%–1.6%`) |
| `TF_INKLING2_DFLASH2_CHANCES_SHARED` | `1` | Calibrated per-draft probabilities on shared verify rounds (`+0.9%–3.7%`) |
| `TF_NVFP4_SPLIT_DOWN` / `TF_INKLING2_PDL` | `1` / `1` | 2-warp FP4 down-proj split across 188 SMs + Blackwell PDL |
| `TF_INKLING2_PREFILL_TC` / `ATTN_FP8_TC` | `1` / `1` | Blackwell native FP4/MXFP8 prefill experts & FP8 prompt attention |

---

## What We Kept vs. Honestly Reverted

### 5 Verified Wins Kept

| # | Optimization | Measured Gain | Plain-English Reason It Worked |
| :---: | :--- | :---: | :--- |
| 1 | **Patch `0051` (`sm_120` Cost Tables)** | **+2.6% to +26.4%** | Beat the default v3.5 schedule on **18/18 workloads** and fixed a GB10-tuned EMA collapse on `sm_120`. |
| 2 | **`GLOBAL_ZCAP=128` (1M Context)** | **+1.2% to +1.6%** | Cut 896 empty global-attention z-blocks at 1M context (`C3 730 -> 739`, 64k decode `154.5 -> 155.6 tok/s`). |
| 3 | **`DFLASH2_CHANCES_SHARED=1`** | **+0.9% to +3.7%** | Calibrated per-draft probabilities pay off cleanly on shared verification rounds once paired with `sm_120` cost tables. |
| 4 | **Patch `0052` (`cp.async D=2 + wg=256`)** | **+1.1% GEO · -7.3% MoE** | Halved NVFP4 static shared memory (`34 -> 17 KiB`, hitting 5 CTAs/SM); cut `softcap` by `-7.3%` and `down` by `-5.8%`. |
| 5 | **Patch `0053` (Templated Loop/Mix Fusion)** | **+2.1% GEO · +5.3% C2 · +2.3% PF** | Templated `loopMixRowImpl<NQ>` (9 passes -> 2) and register-cached `mixRowsImpl<NQ>` with `0 B` register spills. |

### 4 Candidates Honestly Reverted
We also tested and **reverted 4 other candidates** that did not clear our strict A-B-B-A + bit-exact gate, including closing a global TensorFold PR cleanly after receipt testing caught a `-7.2%` regression on narrow `Qwen3.6` MoE layers. Speedups only stay if they are honest and reproducible across shapes.
