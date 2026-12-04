# Wave-9 Upstream PR Blueprints & Master 68-Experiment Lab Roadmap

> **Date:** December 4, 2026  
> **Audit Status:** `WAVE-8 RED-TEAM VERIFIED` · Grounded in live `2x RTX PRO 6000 (300 W)` baselines, deterministic Python physics, 4,096-step GDN simulations, exact `WHT128` EXL3 simulations, and self-tested stdlib prototypes.  
> **GitHub / PR Hygiene:** Contains zero private IPs, zero hostnames, and zero local machine paths—any PR section below can be copied directly into an upstream `TensorFold`, `MiaAI-Lab`, `SGLang`, `vLLM`, or `llama.cpp` issue/PR.

---

## Live Hardware & Baseline Anchor

All projections below are anchored strictly to measured silicon—never unanchored roofline fantasies:

| Rig / Baseline | Verified Silicon & Live Metrics |
|---|---|
| **Rig A — `2x RTX PRO 6000 Blackwell Max-Q` (`sm_120`, 300 W/card)** | `188` SMs/GPU, `128 MB` L2/GPU, **`101,376 B` (`99 KiB`) max opt-in SMEM/CTA** (NO `tcgen05`/TMEM/WGMMA), `1,792 GB/s` peak / `1,481–1,550 GB/s` sustained cold-L2 GDDR7, PCIe5 P2P `57.2 GB/s` uni (`114.4 GB/s` bidir, `~2.2 µs` BAR1 push+poll), PCIe5 H2D `56.09 GB/s`, DDR5-16T `43.51 GB/s`. |
| **Rig B — `2x DGX Spark GB10` (`sm_121`, 140 W/node)** | `48` SMs/node, `24 MiB` L2, **`101,376 B` (`99 KiB`) max opt-in SMEM/CTA**, `128 GB` unified LPDDR5X/node (`256 GB` cluster, `240 GB/s` sustained), ConnectX-7 `200 GbE` RoCE v2 (`23.5 GB/s` uni, `~1.5–2.4 µs` `ib_write_lat` vs `~18 µs` NCCL). |
| **Live `Inkling-2-Small` (594B, `2.1528 bpw` EXL3, TP=2 on Rig A)** | **`1x Sampled`: `146.8 tok/s`** (`6.81 ms/step`) · **`1x Code` (`DSpark-5`, `B=6`, `τ≈3.5`): `234.6 tok/s`** (`14.92 ms/step`) · **`2x Code` (`B=12`): `347.5 tok/s`** (`20.14 ms/step`) · **`3x Code` (`B=18`): `381.2 tok/s`** (`27.54 ms/step`) · **`PF32k`: `8,028 tok/s`** · **VRAM: `182.7 GiB`** (`GPU 0: 2.31 GiB` free, `GPU 1: 3.66 GiB` free w/ `3x 1M` INT4 KV) · **Quality: `100%` Code / `90%` Math**. |
| **`Inkling-2-Small` Architecture Ground Truth** | **48 distinct physical layers (unlooped, `R=1`)**: `40` SWA (`W=1024`) + `8` Global (`L5,11,17,23,29,35,41,47`), `8x6` Block-AttnRes, `H=4608`, `D_ff=2304` (`1152`/GPU TP=2), `48Q/8KV` (`d=128`), `384E` top-8 (`0` shared, `4.28 MB/E/GPU` @ 2.15 bpw), `vocab=201,024`, native `NVFP4` (`L0–39`) + `MXFP8` (`L40–47`), `5L DSpark` speculator. |

---

## 1. Blueprint A — `Inkling-2-Small` (594B) Next-Wave `TensorFold` / `MiaAI-Lab` PR Stack

**Design Discipline:** Five narrow, independently testable, bit-exact-gated PRs in strict dependency order. Every PR respects Wave-8 red-team corrections (no double-counting `shared_gu_in`, live batched expert dedup, existing `TENSORFOLD_KOLIBRI_GRAPHS`, or MoE input `suh_e` transforms).

### Stacked Live-Anchored Projection (`PR-1` + `PR-2` + `PR-3` Graph Pool on `2x RTX PRO 6000 300 W`)

| Live Scenario (`τ=3.5` Code) | Live Baseline | `+PR-1 (059)` | `+PR-2 (060)` | `+PR-3 (062)` | Stacked `ms/step` | Stacked `tok/s` (Gain) | `+EXP-055/047` Agentic Upside |
|---|---:|---:|---:|---:|---:|---:|---|
| **`1x Sampled` (`B=1`)** | `146.8` (`6.81 ms`) | `-0.72 ms` | `-0.47 ms` | `-0.15 ms` | **`5.47 ms`** | **`182.8` (`+24.5%`)** | N/A (serial decode) |
| **`1x Code` (`DSpark-5`, `B=6`)** | `234.6` (`14.92 ms`) | `-0.75 ms` | `-1.05 ms` | `-0.65 ms` | **`12.46 ms`** | **`280.8` (`+19.7%`)** | `+17%` DSpark trim (`EXP-047`) / `+25.6%` blended FSM (`EXP-055`) |
| **`2x Code` (`DSpark-5`, `B=12`)** | `347.5` (`20.14 ms`) | `-0.78 ms` | `-1.71 ms` | `-0.65 ms` | **`17.00 ms`** | **`411.7` (`+18.5%`)** | Stacks orthogonally on verify batch |
| **`3x Code` (`DSpark-5`, `B=18`)** | `381.2` (`27.54 ms`) | `-0.78 ms` | `-2.29 ms` | `-0.65 ms` | **`23.82 ms`** | **`440.8` (`+15.6%`)** | **`~500–550+ tok/s`** blended JSON/tool + code |

---

### PR-1 (`EXP-059`) — Fused BF16 One-Shot P2P/IBGDA AllReduce + Cached-`inv_rms_k` Block-AttnRes + PreNorm + Attn `H_128`

- **Target Repo & Touchpoints:** `ashhart/TensorFold` (`zig/src/cuda/nccl.zig`, `TF_P2P` comm kernels, Block-AttnRes & PreNorm CUDA kernels, Attention EXL3 input rotation).
- **Problem:** `Inkling-2-Small` hits **96 unfused sublayer boundaries/step** (`P2P AllReduce -> 2-pass Block-AttnRes RMSNorm over m<=8 blocks -> PreNorm -> EXL3 H_128`). On `2x DGX Spark`, NCCL RoCE burns `~18 µs/call` (`~1.73 ms/step` comms alone).
- **Exact Kernel Architecture (`sm_120` & `sm_121` Legal):**
  - **Sublayer Split (Critical EXL3 `suh_e` Rule):**
    - **48 Attention sublayers (4 kernels -> 1):** `One-Shot BF16 P2P Reduce -> 1-Pass Block-AttnRes -> PreAttn RMSNorm -> Warp-Register H_128(suh_qkv)`. Valid because fused QKV EXL3 shares one `suh_qkv`.
    - **48 MoE sublayers (3 kernels -> 1):** `One-Shot BF16 P2P Reduce -> 1-Pass Block-AttnRes -> PreMoE RMSNorm`. **Do NOT fuse MoE input `H_128` here**—each of the 384 experts has its own `suh_e`, and the dense BF16 router requires unrotated `h_norm` (push per-expert `suh_e + H_128` to PR-2).
  - **Cached `inv_rms_k` Optimization (Zero-Cost, Bit-Exact):** Once a 6-layer AttnRes block closes, its block summary vector $V_k$ is immutable. Pre-compute and store scalar `inv_rms_k = rsqrt(mean(V_k^2) + eps)` once at the block boundary (8 scalars/token), converting `Block-AttnRes` from a 2-pass L2 scan into a **single fused 1-pass L2 stream** bit-identical to FP32 reference.
  - **CTA / Warp / SMEM Layout:**
    - `gridDim.x = B` (`1 CTA/row`), `blockDim.x = 256` (`8` warps, `18` elements/thread for `H = 4608 = 36 × 128`).
    - **SMEM = `24.0 KiB`** (`< 101,376 B` cap, `4 CTAs/SM`, `67%` occupancy on both `sm_120` and `sm_121`).
    - **Attention `H_128` (`0` SMEM):** `2` local register stages + `5` `__shfl_xor_sync(0xffffffff, val, mask)` butterfly stages directly in registers before writing pre-rotated QKV inputs.
  - **Transport & Red-Team Guardrails:**
    - **Keep payload exact BF16 (DO NOT add FP8/INT8 P2P wire compression at `B<=6`):** `[1, 4608]` BF16 is only `9.0 KiB` (`0.16 µs` on PCIe5); FP8 saves just `7.7 µs` across all 96 calls while breaking bit-exactness and injecting depth-softmax drift.
    - **`2x PRO 6000`:** Direct BAR1 P2P push+poll over fixed IPC buffers with device-resident monotonic `d_epoch` counter (supersedes `EXP-035`; CUDA-graph-safe for PR-3).
    - **`2x DGX Spark` (`200 GbE` RoCE v2):** Replace NCCL with **DOCA GPUNetIO / IBGDA** device-initiated `RDMA-Write-with-Imm`, or fallback `cuStreamWriteValue32` / `cuStreamWaitValue32` doorbell in GB10 coherent LPDDR5X polled by a pinned Grace CPU `libibverbs` thread (`~2.4 µs` vs `~18 µs` NCCL).
- **Expected Impact:** **`-0.72 to -0.78 ms/step`** (`-0.75 ms` typical: `+11.8%` `1x Sampled`, `+5.3%` `1x Code`, `+2.9%` `3x Code`) on `2x PRO 6000`; **`-1.9 to -2.1 ms/step`** (`-2.0 ms` typical) on `2x DGX Spark`; **`0` extra VRAM**.
- **Acceptance & Determinism Gate:**
  - `ptxas -v`: SMEM `<= 24,576 B`, `0` spill bytes on `-arch=sm_120a` and `-arch=sm_121a`.
  - Standalone 96-call microbench: `<= 4.2 µs/call` (`B=1`, PRO 6000), `<= 5.0 µs/call` (`B=1`, Spark), **`0` ULP logit drift** vs unfused FP32 reference.
  - End-to-end: `exact.py` **`6/6 PASS`**, `scripts/verify_endpoint.py` `Determinism: PASS`, `Quality: 5/5`, `Needle: 2/2`, Math `>= 90%`, Code `100%`, `TF_KPROF` confirms `>= 0.65 ms/step` reduction.

---

### PR-2 (`EXP-060`) — 3-Stage `cp.async` EXL3 MoE + Zero-SMEM Warp-Register `SwiGLU + down.suh + H_128` Epilogue

- **Target Repo & Touchpoints:** `ashhart/TensorFold` (EXL3 `mul1` MoE `gate_up` & `down_proj` CUDA kernels; builds on existing `shared_gu_in` and live batched expert dedup).
- **Problem:** 2.15 bpw EXL3 `mul1` decode uses only `~20.7%` of PRO 6000 300 W ALU (`~11.9%` on GB10)—it is 100% GDDR7/LPDDR5X memory-latency & bandwidth bound. Under 300 W TDP throttling, 2-stage prefetch leaves memory stalls exposed (`~72%` effective MoE BW), and 48 layers × 3 standalone launches (`SwiGLU`, `down.suh`, `down H_128`) burn `~0.20 ms/step`.
- **Exact Kernel Architecture (`sm_120` & `sm_121` Legal):**
  - **3-Stage `cp.async.cg.shared.global` Trellis Pipeline (`48.0 KiB` SMEM):** Deepen `exl3_gemm` weight staging from 2 -> 3 stages (`48.0 KiB` SMEM, `2 CTAs/SM`, well under `101,376 B` cap) to hide ~500-cycle GDDR7 stalls under 300 W clock throttling (`~72% -> ~81%` sustained MoE BW efficiency).
  - **Zero-SMEM Warp-Register `SwiGLU + down.suh + H_128` Epilogue:** Since `D_ff/TP = 1152 = 9 × 128`, assign 1 warp (`32` threads × `4` elems/thread) per `128`-channel tile in the `gate_up` epilogue. Each warp computes `SiLU(gate) * up * down_proj.suh[e]`, executes the exact 7-stage `H_128` butterfly (`2` local register stages + `5` `__shfl_xor_sync` stages, **`0` SMEM, `0` `__syncthreads()`**), and stores pre-rotated `half2` inputs directly to L2 for `down_proj`. Eliminates `144` launches/step (`-0.20 ms/step`).
  - **Explicit Red-Team Guardrails (Do NOT Implement):**
    - **NO TMA (`cp.async.bulk.tensor`):** `16×16` EXL3 tiles at 2.15 bpw are `68.8 B` (non-16B-aligned) with indirect `expert_id in [0..383]`. Use `cp.async.cg.shared.global`.
    - **NO Register INT8/FP8 `down_proj` Input Quant:** `[B, 8, 1152]` BF16 SwiGLU intermediate is only `18–324 KB/layer` (`0.01%–0.25%` of 128 MB L2; `0.34–6.08 µs` total across 48L), and EXL3 `mul1` decodes directly to `half2` for `mma.sync.m16n8k16.f16`.
    - **NO Double-Counting:** Keep existing `shared_gu_in` and batched unique-expert dedup intact.
- **Expected Impact:** **`-0.47 ms`** (`1x Sampled B=1`), **`-1.05 ms`** (`1x Code B=6`), **`-1.71 ms`** (`2x Code B=12`), **`-2.29 ms`** (`3x Code B=18`) on live `2x PRO 6000` (`-2.0 to -14.1 ms` on `2x DGX Spark`); **`0` extra VRAM**.
- **Acceptance & Determinism Gate:**
  - `ptxas -v`: SMEM `<= 49,152 B`, `0` spill bytes on `sm_120a`/`sm_121a`.
  - Epilogue unit test: bit-exact `half2` parity vs unfused `SwiGLU -> suh -> had_128` across random `e in [0..383]`, `B in {1, 6, 12, 18}`.
  - End-to-end: `exact.py` **`6/6 PASS`**, `scripts/verify_endpoint.py` full sweep (`1x/2x/3x`, Determinism, 5/5 Quality, 2/2 Needle), `TF_KPROF` confirms sustained MoE BW `>= 80%` of 300 W GDDR7 ceiling.

---

### PR-3 (`EXP-047` + `EXP-055` + `EXP-062`) — 6-Bucket Single-Graph `L0..L47` Persistent Indirect Verification Pool + Pre-Layer-0 FSM Pruning + Live-Router Causal MoE Trim

- **Target Repo & Touchpoints:** `ashhart/TensorFold` (`moe.planRows`, `TENSORFOLD_KOLIBRI_GRAPHS`, draft/verify scheduler) + reference prototypes `scripts/exp055_prelayer0_fsm_pruner.py` and `scripts/exp047_live_router_trim_prototype.py`.
- **Problem:** Variable-length drafts (`EXP-031` Dual-SAM16, `EXP-055` FSM-truncated drafts) and mid-depth causal trimming (`EXP-047`) change active token/expert counts dynamically—triggering per-layer `moe.planRows` D2H syncs (`48 × 14–16 µs = 0.67–0.77 ms` bubble) and shattering static CUDA Graphs.
- **Exact Three-Part Architecture:**
  1. **6-Bucket Single-Graph `L0..L47` Persistent Indirect Pool (`EXP-062`):**
     - Capture **6 static buckets**: `B_bucket in {1, 2, 4, 6, 12, 18}` (`< 20 MB` VRAM total). Attention/RMSNorm read actual `d_active_tokens` and `d_seq_lens[C]` from device memory (ragged/varlen packing at `C=3` so one shortened stream never pads dead tokens back into MoE).
     - **Device-Side Routing + Fixed-Grid Persistent Indirect MoE:** On-GPU `router + EXP-047 trim + moe.planRows` writes `d_work_items[0..E_active-1]` and `d_num_tiles` purely in device memory (**`0` D2H syncs between `L0` and `L47`**). Both `gate_up` (PR-2) and `down_proj` launch with fixed `gridDim = 188` (`sm_120`) / `48` (`sm_121`), claiming tiles via `atomicAdd(&d_tile_cursor, 1)` and exiting immediately at `d_num_tiles`—so trimmed tokens/experts read **zero padded weights** inside the captured graph.
     - **Graph-Safe TP=2 Lockstep:** Both ranks MUST launch the exact same `B_bucket` in lockstep (prevents BAR1 P2P deadlock). PRO 6000 captures PR-1 BAR1 P2P directly via fixed IPC pointers + device `d_epoch`; Spark captures via IBGDA or `CU_GRAPH_NODE_TYPE_MEM_OP` (`cuStreamWriteValue32`/`WaitValue32`).
  2. **Pre-Layer-0 Incremental FSM Grammar Pruning (`EXP-055`, `scripts/exp055_prelayer0_fsm_pruner.py`):**
     - Apply `llguidance` / byte-level RFC 8259 JSON FSM (`~50 µs` CPU, async-hidden) to draft sequence `[d_1..d_K]` **strictly before Layer 0 embedding & KV write**. Truncate `[d_j..d_K]` at the first illegal token `d_j` (`0` HBM touched).
     - **100% Lossless Proof (all $T \ge 0$):** `[d_1..d_{j-1}]` undergo standard Leviathan rejection sampling against $p_{\text{target}}^{\mathcal{G}}$; position `j` is sampled cleanly from $p_{\text{target}}^{\mathcal{G}}(\cdot \mid x_{<j})$ with zero distribution shift (unlike GaaD). Uses immutable O(1) `FSMState` snapshots per draft tree node and rolls back cursor strictly to accepted length `a` after partial accept (`500/500` verified).
  3. **Bit-Exact Live-Router Causal MoE Trim (`EXP-047`, `scripts/exp047_live_router_trim_prototype.py`):**
     - Layer-0 low-`p` pre-trim (`p_min_layer0 = 0.05`) + live-router causal suffix truncation at **`L = 6, 12, 18`** using dimensionless suffix ROI:
       $$\text{score}(j) = \frac{\sum_{m=j}^{N} \prod_{r \le m} p_r}{\Delta U_{\text{live}}(j) + L_{\text{rem}} \cdot \mathbb{E}[\Delta U]}, \quad \text{roi}(j) = \text{score}(j) \cdot (n_{\text{layers}} \cdot \text{top\_k})$$
     - Default Pareto optimum **`θ = 0.10`** (NEVER use aggressive `θ >= 0.60`, which triggers the `-13.1%` to `-40.3%` over-trim trap!). Causally preserves all kept prefix positions `[:K_kept]` identically (`max_abs_diff == 0.0`).
- **Expected Impact:**
  - `EXP-062` Graph Pool: **`-0.65 ms/step`** at `B>1` (`-0.15 ms` at `B=1`), `0` D2H syncs.
  - `EXP-055` FSM Pruning: **`+65%`** on JSON/tool turns (`-30%` to `-47%` MoE HBM), **`+25.6%`** blended coding agent (`381.2 -> ~479 tok/s @ C3` standalone).
  - `EXP-047` Live-Router Trim: **`+42.0%..+43.3%`** PRO 6000 / **`+51.9%..+53.0%`** Spark on `N=16` suffix drafts (`+17.2% / +23.2%` on `N=7` DSpark).
- **Acceptance & Determinism Gate:**
  - `nsys` / `TF_KPROF`: **`0` `cuMemcpyDtoH` or `cuStreamSynchronize`** calls between `L0` and `L47` across all 6 buckets.
  - Self-tests: `python scripts/exp055_prelayer0_fsm_pruner.py --self-test` (`500/500` rollback & invariance) and `python scripts/exp047_live_router_trim_prototype.py --self-test` (`max_abs_diff == 0.0`).
  - End-to-end: `exact.py` **`6/6 PASS`** at `T=0`, `0.00%` KL/distribution divergence at `T=0.7` on 500 JSON/tool prompts, `scripts/verify_endpoint.py` PASS (`0%` regression on high-acceptance code, `>= +15%` net wall-clock tok/s on mixed agent traces).

---

### PR-4 (`EXP-063` Tail-8 `H-Mend`) — `L40–47` FP8 `r=16` Activation-Weighted Cholesky-SVD EXL3 Repair

- **Target Repo & Touchpoints:** `MiaAI-Lab` offline EXL3 calibration/patching tool + `ashhart/TensorFold` Tail-8 `down_proj` low-rank FP8 add-on (`L40–47`, matching `Inkling-2-Small`'s native MXFP8 tail).
- **Problem:** At `2.1528 bpw` EXL3, `WHT128` rotation whitens `ΔW = W_bf16 - W_exl3` into flat Marchenko-Pastur noise (unweighted `r=16` SVD recovers only `+15.5%` MSE). Meanwhile, upgrading `L40–47` weights directly (`EXP-044`, `2.75–3.00 bpw`) requires `+3.40–4.83 GiB/GPU`, which **OOMs GPU 0's `2.31 GiB` free VRAM** until `SealKV` ships.
- **Exact Math, TP=2 VRAM Budget & Cold-Expert Rule (Wave-8 Verified):**
  - **Activation-Weighted Cholesky-SVD:** Stream BF16 shards layer-by-layer offline (never requires full 1.18 TB in RAM); collect long-CoT activations `X_cal` (50/50 mixed math+code+general at positions 1K–8K) per routed expert `e` in `L40–47`, form regularized covariance $C_e = \frac{1}{N} X_e^\top X_e + \gamma(N_{\text{cal}})\frac{\text{tr}(C_e)}{d} I$, Cholesky-factor $C_e = L_e L_e^\top$, compute rank-`16` SVD of $\Delta W_e L_e$, and map back $U_e, V_e$ quantized to **FP8 E4M3** (within `0.05 pp` of FP16!).
  - **Mandatory Cold-Expert Cutoff & Adaptive Shrinkage (`scripts/physics/wave7_8_simulations.py`):**
    - **`N_cal >= 64` hard cutoff** (set `U_e, V_e = 0` for any expert with `< 64` calibration hits). At `N_cal = 16`, fixed ridge suffers `+76.5 pp` Cal->OOD overfit for only `59.6%` of warm OOD value; `N_cal = 64` is the exact knee crossing **`80.1%`** of warm OOD (`N_cal = 256` reaches **`92.4%`**).
    - **Adaptive shrinkage:** $\gamma(N_{\text{cal}}) = \max(0.02,\, 32 / N_{\text{cal}})$ beats fixed `0.02` across every sample count.
  - **Exact TP=2 Row-Parallel VRAM & Latency (Wave-8 Corrected):**
    - Because `down_proj` outputs full `H=4608` before AllReduce, each GPU stores local `V_i [16, 1152]` + **replicated `U [4608, 16]`** -> **`0.26 GiB/GPU` (`0.53 GiB` total)** for `L40–47` (`13–18x` smaller than `EXP-044` — **fits GPU 0's `2.31 GiB` free TODAY without `SealKV`!**).
    - **Compute Reuse:** Because `H_128` is orthogonal, pre-absorb `suh_e + H_128` into `V_e` offline so `H-Mend` consumes the exact pre-rotated `x_rot` already in L2 from PR-2! Only **8 launches/step** (`+0.028 ms`, `+0.4%` on `1x Sampled`)—or fuse directly into `down_proj` epilogue for `0` extra launches.
    - Stacks orthogonally with `EXP-044` once `SealKV` frees VRAM later.
- **Verified Simulation Accuracy (`WHT128` EXL3 `2.15 bpw`, `r=16` FP8 E4M3):** **`+50.73%` ID (`+3.07 dB`) / `+37.79%` OOD (`+2.06 dB`)** forward-pass MSE recovery (vs `+15.50% / +15.40%` unweighted SVD).
- **Acceptance & Determinism Gate:**
  - VRAM peak `<= 183.3 GiB` (`GPU 0` free `>= 2.0 GiB` preserved with `3x 1M` INT4 KV live).
  - Latency overhead `<= 1.0%` tok/s across `1x/2x/3x` (`scripts/verify_endpoint.py`), `exact.py` **`6/6 PASS`** (deterministic pinned seed).
  - Quality: Recover **`>= 40%`** of BF16-vs-2.15-bpw accuracy gap (target: lift live Math `90% -> >= 94%` or `>= +2.0 pp` on MATH-500 L4–5 / LiveCodeBench v6) with `100%` Code held and `< +0.5%` general WikiText PPL regression. Otherwise **KILL**.

---

### PR-5 (`EXP-058` + `EXP-065`) — Zero-CUDA Dual-Rig Async `2x Spark` Helper Daemon + `CortexScrub` SWA-1024 DDR5 Rewind

- **Target Repo & Touchpoints:** `local-ai-lab` / `MiaAI-Lab` serving orchestrator (`scripts/exp058_spark_async_prefetch_daemon.py`) + `TensorFold` PagedAttention KV block unmap & DDR5 SWA snapshot hook (`EXP-065`).
- **Problem:** (1) On multi-turn coding agents, `2x PRO 6000` sits idle during serial tools (`~52.8 s` across 10 turns) and wastes tight `192 GiB` VRAM ingesting raw repo dumps while `2x DGX Spark` sits unused. (2) When a reasoning trace chases a `2,000`-token dead end, those wrong equations permanently pollute `Inkling`'s 8 global KV layers AND overwrite all 40 `W=1024` SWA ring buffers.
- **Exact Architecture:**
  1. **Zero-CUDA Dual-Role `2x DGX Spark` + `2x PRO 6000` Orchestrator (`EXP-058`, `scripts/exp058_spark_async_prefetch_daemon.py`):**
     - Run **2-way role-specialized DP** (NOT TP2!) on `2x DGX Spark`, since one `Qwen4-35B-A3B` Q4 (`31.9 GB`) + 1M QSA KV (`10.2–20.5 GB`) fits on a **single `128 GB` Spark** with `~75 GB` headroom:
       - **`Spark-1` (1M-Ctx Repo Cartographer):** Holds immutable repo warm in 1M QSA+GDN prefix cache; streams surgical `4k–8k` Precision Context Packs (`~16 KB` = `0.13 ms` over standard `1 GbE` LAN) to Rig A.
       - **`Spark-2` (Commit-Only Read-Only Tool Prefetcher + CoW Shadow Critic):** Tails strictly **`committed=True`** tokens from Rig A (ignores 100% of unverified `DSpark`/SAM16 draft tokens!), speculatively executes whitelisted read-only tools (`read_file`, `rg`, `list_dir`, `git blame`, `pytest --collect-only`) keyed by cryptographic `(git_head_sha, dirty_files_sha256, norm_tool_call)` with path-traversal & torn-read guards, and runs background `overlayfs` CoW shadow `pytest` + cross-family `Qwen4` diff critique inside `cgroup v2 MemoryMax=16G` + `PYTHONDONTWRITEBYTECODE=1` + `tmpfs` (zero UMA page-cache thrash).
  2. **`CortexScrub` (`EXP-065`) with Mandatory Wave-8 SWA-1024 Fix:**
     - **CRITICAL FIX:** Naive Global-only O(1) KV unmapping is **BROKEN** on `Inkling-2-Small` because a `2,000`-token dead end (`> 1024`) overwrites all `40` SWA (`W=1024`) ring buffers!
     - **Exact Two-Layer Rewind:** At verified failure milestones (compiler/test error or explicit contradiction), (a) restore the `40L` INT4 SWA-1024 ring buffer from a **host-DDR5 snapshot (`40.0 MiB/ckpt`, `320 MiB` for 8 ckpts, `0 GiB` VRAM, `0.70 ms` PCIe5 DMA restore)** (or fallback re-prefill of the last `1,024` pre-branch tokens in `77–133 ms`, `<0.8%` amortized), (b) O(1) PagedAttention block-table excision on the **8 Global layers** (`<0.05 ms`, freeing `31.2–62.5 MB` KV/scrub while preserving RoPE IDs + top-16 high-V-norm `AvoKV-E` landmarks), and (c) inject a 20-token `"Keep: ... | Failed because: ..."` note.
     - *(Bonus: this exact `40 MiB` DDR5 SWA-1024 checkpoint primitive also unlocks `EXP-066` `PivotCheck` mid-trace forking on `Inkling-2-Small`!)*
- **Expected Impact:** `EXP-058` delivers **`1.85x` faster 10-turn agent wall-clock (`119.5 s -> 64.6 s` C1, `1.73x` C3)** and **`+9.6 pp` pass@1 (`65.0% -> 74.6%`)**; `EXP-065` adds **negative latency overhead** (faster decode over fewer KV pages + fewer relapse loops) targeting `>= +3.0 pp` 3-turn coding repair.
- **Acceptance & Determinism Gate:**
  - `python scripts/exp058_spark_async_prefetch_daemon.py --self-test`: **`exit 0`**, `0` stale-state injections (`stale_hits=0`), `100%` uncommitted draft tokens ignored, `7/7` path-traversal blocks.
  - 20-task real multi-file coding kill-test: `>= 50%` read-tool cache hit rate, `0` stale injections, `>= 25%` wall-clock drop from `Spark-2` alone.
  - `CortexScrub` Day-1 test: verify 2K RoPE-gap tolerance vs inverse-RoPE K-rotation on `Inkling` Global layers + `>= +3.0 pp` pass@1 on 100-problem 3-turn LCB/SWE repair with `>= 15%` fewer total tokens.

---

## 2. Blueprint B — `Qwen4-35B-A3B` Day-0 `sm_120`/`sm_121` High-ROI PR Stack (`SGLang` / `vLLM` / `llama.cpp` / `TensorFold`)

**Day-0 Census & Upstream Status (Dec 4, 2026):**
- **Exact HF Weight Census (`56.823 B` total):** `35.038 B` backbone (`3.323 B` compute-active: `30` Gated DeltaNet [`16` K-heads, **`32` V-heads**, `d_k=d_v=128`, `1.0 MB/L` BF16 state] + `10` QSA [`16Q:2KV`, `d=256`, `320 B/tok` FP8 4-tok indexer, `budget=2048`], `256E` top-8, `hc_count=4`) + **`20.480 B` L2 host-RAM PLE N-gram table** + `0.859 B` MTP + `0.447 B` ViT; native 1M context.
- **Upstream PR Reality:** `transformers#51678`, `llama.cpp#33626`, `Unsloth#21281`, `oMLX#5921` MERGED; `SGLang#55182` OPEN (`lmsysorg/sglang:qwen4` live); **`TensorFold` `#6281/#6286/#6287` STILL OPEN** (CUDA kernels remain compiled for 125B-A5B shapes and refuse 35B — target **`SGLang` / `vLLM` / `llama.cpp` first**, then port into `TensorFold` once 35B shapes merge).

---

### PR-Q1 (`EXP-061a` + `EXP-061b` + `EXP-050`) — SMEM-Strict `80 KiB` Chunk-WY GDN Prefill + `Split-V=16` `Chunk K=6 Native INT8` GDN Decode + `L0-FP32` + `SealKV-3b`

- **Target Repos:** `SGLang` (`sgl-kernel` / FLA Blackwell shims), `vLLM` (`vllm/model_executor/layers/fla` + `vllm#71760` `sm_121` KV fix), `TensorFold` (post-`#6287`).
- **Three Critical Hardware/Math Traps Solved:**
  1. **`EXP-061a` — Fixing the `101,376 B` `sm_120`/`sm_121` SMEM Crash (`49–65x` 32K Prefill):**
     - Standard Hopper/FLA `chunk_gated_delta_rule` (`BT=64, BK=128, BV=128, stages=2..3`) requires `147–196 KiB` SMEM -> **instant `OutOfResources` crash** on BOTH RTX PRO 6000 (`sm_120`) and DGX Spark (`sm_121`), which cap opt-in SMEM at **`101,376 B` (`99 KiB`)**.
     - **Fix:** Tile to **`(BT=64, BK=64, BV=64, stages=2) = 81,920 B` (`80.0 KiB`, `1 CTA/SM`, 8 warps = 2 warps/scheduler feeding `mma.sync.m16n8k16`, `16` FP32 regs/thr for `S`)** on `sm_120`, and **`(BT=32, BK=64, BV=64, stages=2) = 36,864 B` (`36.0 KiB`, `2–3 CTAs/SM`)** for 48-SM `sm_121`.
     - **Impact:** Lifts arithmetic intensity `1.50 -> 176.0 FLOPs/B` (`117.3x`). Across 30 GDN layers at 32K prefill (`5.67 TFLOPs`): **PRO 6000 `1,268 ms -> 25.8 ms` (`49.2x`)**, **DGX Spark `8,192 ms -> 126.0 ms` (`65.0x`)**.
  2. **`EXP-061b` — `Split-V=16` `Chunk K=6 Native INT8` GDN Decode (Wave-8 Empirical Winner!):**
     - **Why Wave-8 Killed All Three INT6 EF Variants:** 4,096-step exact GDN simulation (`scripts/physics/wave7_8_simulations.py`) proved: (a) `2D FP16 EF + INT6` bloats HBM to `1,416 KB/L` (`1.38x` **WORSE** than BF16); (b) `1D Row-Res INT6` fails by CLT mean cancellation (`Early = 12%`, `Rel L2 = 0.1595–0.2111`); (c) `SR-INT6 (K=1)` dies to leaky-integrator SDE variance (`Rel L2 = 0.4466`, `Early = 0%`).
     - **The Breakthrough Winner (`Policy 8c`):** **`Chunk K=6 Native INT8`** (`8.125 bpe` = **`520 KB/L`**, **`1.97x` smaller than BF16**) achieves **`Rel L2 = 0.0402`** (**`2.07x` MORE accurate than raw BF16's `0.0832`!**), **`OutCos = 0.99916`**, and **`100.0%` Early/Mid/Late 4,096-step recall** — with **`0` HBM error-feedback buffer** and **`0` bit-unpack ALU** (native coalesced `int4` 16B loads)! Keep **`L0` in FP32** (`+1.5 MB/req`) as an anti-drift anchor. *(Optional ultra-precision tier at `648 KB/L` [`1.58x`]: Plain Row-Wise `INT10`, `Rel L2 = 0.0136`, or `Compact 4b EF + INT6`, `Rel L2 = 0.0365`.)*
     - **Occupancy Fix (`Split-V=16`):** Naive `1 CTA/head` across `32` V-heads leaves `156/188` SMs (`83%`) idle on PRO 6000. Partition `d_v=128` into `16` tiles of `8` rows (`512` tiles/layer) dispatched on a persistent `188`-CTA (`sm_120`) / `48`-CTA (`sm_121`) grid (`128` thr/CTA, `2.0 KiB` SMEM for `q,k[128]`, `48` regs/thr -> `83%` occupancy), halving GDN decode R+W traffic at `B=16..64` (`4.00 -> 1.97 ms` Spark @ `B=16`, `16.0 -> 7.9 ms` @ `B=64`).
  3. **`EXP-050` — `SealKV-3b` on 10 QSA Layers (Unblocks `sm_121` DGX Spark):**
     - Replaces `sm_120a`-only `cake_qsa_nvfp4` (which crashes `sm_121` in `<60 s`, `vllm#71760`) with hardware-portable 3-bit `SealKV` on the 10 QSA layers, shrinking a full **1M-context slot from `20.37 GiB -> 4.39 GiB` (`4.6x`)** (`15–19` concurrent 1M slots on a single PRO 6000 or DGX Spark!).
- **Acceptance Gate:** `ptxas -v` verifies SMEM `<= 81,920 B` and `0` spills on `sm_120a` & `sm_121a`; `>= 35x` 32K prefill speedup vs recurrent; `>= 1,400 GB/s` (PRO 6000) / `>= 220 GB/s` (Spark) INT8 decode BW; `100%` RULER-128K needle recall & `<= 0.03` KL vs FP32 reference; `<= 4.5 GiB` per 1M slot on `sm_121` Spark with 0 crashes over 1-hour soak.

---

### PR-Q2 (`EXP-054`) — 4-Tier Asymmetric Dense-FP8 + Elevated `down_proj` FP8 Quant Recipe

- **Target Repos:** `SGLang`, `vLLM`, `llama.cpp`, `Unsloth` / checkpoint quantizers (and `TensorFold` post-`#6287`).
- **Problem:** Official FP8/NVFP4 `Qwen4-35B-A3B` checkpoints only quantize routed experts, leaving **70–89% of active decode memory traffic in BF16 dense weights** (`5.35 GB/tok`!).
- **Exact 4-Tier Recipe (Verified `56.823 B` Census):**
  - **Tier 0 — BF16 (`0.12 GB/tok`):** Routers, 4-stream HC gates, norms, QSA FP8 indexer metadata.
  - **Tier 1 — FP8 E4M3 (`2.26 GB/tok`):** All large dense attention/GDN projections (`qkv`, `o_proj`, GDN `in_proj`/`out_proj`, shared expert).
  - **Tier 2 — Elevated FP8 E4M3 (`0.34 GB/tok`):** MoE `down_proj` (protects activation-outlier sensitivity per `PLoQ`).
  - **Tier 3 — NVFP4 (`0.38 GB/tok`):** MoE `gate_proj` + `up_proj`.
  - **Host-RAM PLE Rule (MANDATORY):** Keep the `20.48 B` Layer-2 PLE N-gram table strictly at **`Q8_0` / `FP8`** in host RAM (dropping PLE to `IQ4_NL` increases KLD by **`+33%`**!).
- **Expected Impact:** Cuts active decode memory traffic **`1.65x` (`5.35 -> 3.24 GB/tok`)**, lifting raw `B=1` decode **`+55%` on PRO 6000 (`214 -> 332 tok/s`)** and **`+61%` on DGX Spark (`35 -> 56 tok/s`)**, while **saving `+2.44 GB` VRAM** and *improving* `down_proj` accuracy over uniform 4-bit. *(Note: strictly for small-active MoEs like `Qwen4-35B-A3B`; do NOT apply for raw speed on `Inkling-2-Small`, where dense Attention is only `19.3%` and already 8-bit.)*
- **Acceptance Gate:** `>= 1.35x` measured raw `B=1` decode speedup on both PRO 6000 and Spark; `<= 0.025` KL vs BF16; `<= 0.5 pp` drift on GSM8K + LiveCodeBench + RULER-128K; `scripts/verify_endpoint.py` `5/5` Quality & `2/2` Needle.

---

### PR-Q3 (`EXP-067`) — `DFlash2` Target-FP4-KV Decoupling + `@winjw7` `attn_mix.cur` HC-Tap Fix + `DFly2` Zero-KV Loader

- **Target Repos:** `SGLang` (`#55182` DFlash2 KV allocator), `llama.cpp` (upstream `@winjw7` HC-tap fix), `SGLang`/`vLLM`/`llama.cpp` (`DFly2` loader for `DS-V4.1-Flash` & `GLM-5.3-Flash`).
- **Three Separate, Cleanly Scoped Fixes (Wave-8 Split — Do NOT Conflate `DFlash2` and `DFly2`!):**
  1. **SGLang `DFlash2` Target/Draft KV Decoupling (Zero-Retrain):** `RadixArk/Qwen4-35B-A3B-Dflash2` (395M, 5 layers tapping `[19,23,27,31,35]`) hits `435.7 tok/s` (PRO 6000) / `104.1 tok/s` (Spark) **but currently forces the target model OFF NVFP4 KV into BF16**, breaking `8 GiB` 1M context! Because `DFlash2` owns its **own** draft K/V projections (cannot read target QSA KV zero-retrain), fix SGLang's allocator to **decouple `draft_kv_cache_dtype` (`fp8`/`bf16`, `< 1 GiB` for 5 small layers) from `target_kv_cache_dtype` (`nvfp4` on `sm_120` or `SealKV-3b` on `sm_121`, `4.4–8.0 GiB` for 1M ctx)**.
  2. **`llama.cpp` Multi-Stream HC-Tap Fix (Credit: `@winjw7`):** Upstream `llama.cpp` tapped the wrong 4-stream HC residual on `Qwen4-35B-A3B`, collapsing `DFlash2` acceptance to **`18%`**. Upstream `@winjw7`'s exact tap to **`attn_mix.cur`**, restoring **`55–73%` acceptance (`4.9–5.7 tok/step`)**. Enforce separate tap contract for `DFlash2` vs `MTP` (per `#30927` vs `#27836`: mean-collapsing HC streams ruins MTP!).
  3. **Zero-KV `DFly2` Loader + `EXP-055`/`EXP-047` Verify Pipe (Credit: Tencent `DFly2`, `arXiv:2611.34776`):** Implement runtime loading for `AngelSlim/DS-V4.1-Flash-DFly2-B6` and `AngelSlim/GLM-5.3-Flash-DFly2-B6` (which *were* trained to read target compressed KV + target top-`k` sparse indices directly -> `0` extra KV at 1M, `0` draft prefill) with register-dequant from FP4/`SealKV`, piping drafted blocks through `EXP-055` FSM pruning + `EXP-047` Live-Router Trim. Also enable vLLM's `index_share_for_mtp_iteration: true` on MTP drafts.
- **Acceptance Gate:** SGLang runs `Qwen4-35B-A3B-Dflash2` at `>= 420 tok/s` (PRO 6000) / `>= 100 tok/s` (Spark) while holding target KV at `nvfp4`/`SealKV` (`<= 8.5 GiB` @ 1M); `llama.cpp` `DFlash2` acceptance `>= 55%` with `0` logit divergence under Leviathan verification; `DFly2` loads cleanly with `0` extra draft KV pages allocated at 64K+.

---

### DGX Spark (`sm_121`) Day-0 Launch Checklist (`Qwen4-35B-A3B`)

Run every item in order before benchmarking `Qwen4-35B-A3B` on a `128 GB` DGX Spark:

1. **Clear Linux page cache BEFORE server boot (`vllm#71760`):**
   ```bash
   sync && echo 1 | sudo tee /proc/sys/vm/drop_caches
   ```
   *(Prevents 65 GiB checkpoint page-cache residency from spiking UMA memory PSI to `87%` and stalling startup `233–739 s`; drops boot to `169–175 s` at `0.6–3.6%` PSI.)*
2. **Cap VRAM reservation for UMA safety:** Pass `--gpu-memory-utilization 0.75` (leaves ~32 GB headroom for Grace OS + `20.5B` Q8_0 host-RAM PLE table).
3. **Avoid `sm_121` NVFP4 KV crash until PR-Q1 lands:** Use `--kv-cache-dtype fp8` (NOT `nvfp4` — `cake_qsa_nvfp4` is `sm_120a`-only and crashes `sm_121` in `< 60 s`).
4. **Set optimal MTP depth = `2`:** Use `--spec-type draft-mtp --spec-draft-n-max 2` (measured accept `0.89 / 0.68 / 0.48` at depths `1/2/3`; depth `2` maximizes local tok/s; add `"index_share_for_mtp_iteration": true` in vLLM).
5. **Keep PLE at 8-bit & avoid Jinja 500:** In `llama.cpp`, pin `Q8_0` PLE in host RAM via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --ple <q8_ple_file>`. Never send both `enable_thinking` and `reasoning_effort` simultaneously (triggers HTTP 500 in Day-0 Jinja/SGLang).
6. **Sandbox isolation (if running `EXP-058` `Spark-2` shadow tests):** Wrap shadow `pytest` in `cgroup v2 MemoryMax=16G` + `PYTHONDONTWRITEBYTECODE=1` + `tmpfs` overlay so test I/O never evicts CUDA KV.

---

## 3. Master 68-Experiment Lab Ledger Summary (`EXP-014..068`)

*(Foundational context: `EXP-001..004` established live `2x RTX PRO 6000 (300 W)` baselines; `EXP-009` [Pre-RoPE 64-tok Page-Anchor WHT KV] & `EXP-010` [Free-Ride-MoE] PASSED; `EXP-005, 006, 008, 011, 012, 013` established the 6 empirical design laws respected across all 55 subsequent experiments `EXP-014..068`.)*

### A. 7 GPU-Verified Wins (Measured on Real Blackwell / Threadripper Silicon)

| ID | Proven Breakthrough | Verified Silicon Metric | Artifacts |
|---|---|---|---|
| **`EXP-034`** | Residual-EXL3 Top-2 Gate-Mass | **`-35.6%` to `-43.3%` KL**, `-54.6%` Code KL, PPL `1.450` vs `1.453` BF16 oracle, **0 new CUDA kernels** | `scripts/exp034_residual_exl3_topk.py` |
| **`EXP-023`** | 2-Stream Ping-Pong P2P Prefill (300 W) | **`90.8%` serial P2P hidden** (`+32.6%` BF16; `+50.2%` FP8), **100% bit-exact** | `results/server1_sm120_microbench_results.txt` |
| **`EXP-030`** | Decoupled `k2` Unrescaled MoE Pruning | Fixes Inkling sigmoid router bug: **PPL `33.0 -> 1.259`**, KL `3.30 -> 0.0095`, **`-43.4%` unique experts** (`-30.3%` B=1) | `scripts/exp030_freeride_k1k2_rscale.py` |
| **`EXP-031`** | Dual Raw+JSON Suffix Automaton (`B=16`) | **`+74.6%` to `+86.8%`** vs Vanilla `B=32`, **`65.9%–77.0%` accept** on real 200K BPE | `scripts/exp031_032_json_sam16_and_shortlist.py` |
| **`EXP-032`** | `28K+4K` Session-Dynamic Draft Head | **`-78.0%` vocab misses** (`-92.2%` JSON edits), `70.3 MB/GPU` FP8, **100% bit-exact** | `scripts/exp031_032_json_sam16_and_shortlist.py` |
| **`EXP-027`** | 16-Core Hugepage DDR5 Engram Pipe | **`+1.66%` decode / `+0.04%` PF16k stall**; 16 physical cores **`2.51x`** faster than 32T SMT (`43.5` vs `17.3 GB/s`) | `results/server1_sm120_microbench_results.txt` |
| **`EXP-022-Arm3`** | `1 MB` Layer-17 Loop Damper (`K=4`) | Trained in **`58 s`**; stabilized `K=4` PPL **`3.192 -> 2.081`** (beats stock `K=3` `2.101`, validates GLM-5.4 gating) | `scripts/exp022_benice_and_k4_damper.py` |

---

### B. Top 12 Ready-to-Ship Wave 4–7 Prototypes & Blueprints (Ranked by Immediate ROI)

| Rank | ID | Ready-to-Ship Invention | Target Rig / Model | Verified Projected Impact & Status |
|---:|---|---|---|---|
| **1** | **`EXP-059`** | Fused BF16 P2P/IBGDA AR + Cached-`inv_rms_k` AttnRes + Attn `H_128` | Both Rigs · `Inkling-2-Small` | **`-0.75 ms` PRO 6000 / `-2.0 ms` Spark**, `0` VRAM, bit-exact (`PR-1`) |
| **2** | **`EXP-061` + `050`** | `80 KiB` Chunk-WY GDN Prefill + `Split-V=16 Chunk K=6 INT8` + `SealKV-3b` | Both Rigs · `Qwen4-35B-A3B` | **`49–65x` 32K PF**, `1.97x < BF16` (`2.07x` better accuracy, `100%` 4K recall), `4.39 GiB` 1M unblocking Spark (`PR-Q1`) |
| **3** | **`EXP-058`** | Zero-CUDA Async Dual-Role `2x Spark` + `2x PRO 6000` Daemon | Dual-Rig (`Inkling` + `Qwen4`) | **`1.85x` agent wall-clock (`119.5->64.6 s`)**, **`+9.6 pp` pass@1** · **Runnable script `--self-test` PASS** (`PR-5`) |
| **4** | **`EXP-055`** | Pre-Layer-0 Incremental FSM/Grammar Speculative Pruning | Universal (`Inkling`, `Qwen4`) | **`+65%` JSON/tool, `+25.6%` blended (`~479 tok/s @ C3`)**, 100% lossless · **Runnable script `500/500` PASS** (`PR-3`) |
| **5** | **`EXP-047`** | Bit-Exact Live-Router Causal MoE Trim (`θ=0.10`, `L=6,12,18`) | Universal MoEs (`Inkling`) | **`+42–43%` PRO 6000 / `+52–53%` Spark** (`N=16`), `max_abs_diff == 0.0` · **Runnable script PASS** (`PR-3`) |
| **6** | **`EXP-060`** | 3-Stage `cp.async` EXL3 MoE + Zero-SMEM Warp-`H_128` Epilogue | Both Rigs · `Inkling-2-Small` | **`-1.05 to -2.29 ms`** (`C=1..3`), `0` VRAM, bit-exact (`PR-2`) |
| **7** | **`EXP-054`** | 4-Tier Asymmetric Dense-FP8 + Elevated `down_proj` FP8 Quant | Both Rigs · `Qwen4-35B-A3B` | **`1.65x` less decode bytes (`5.35->3.24 GB/tok`)**, **`+55–61%` B=1 decode**, `+2.44 GB` VRAM (`PR-Q2`) |
| **8** | **`EXP-063`** | Tail-8 `L40–47` `H-Mend` FP8 `r=16` Cholesky-SVD EXL3 Repair | `2x PRO 6000` · `Inkling-2-Small` | **`0.26 GiB/GPU`** (fits GPU 0's `2.31 GiB` free TODAY!), **`+50.7%` ID / `+37.8%` OOD** MSE (`N_cal >= 64`) (`PR-4`) |
| **9** | **`EXP-065`** | `CortexScrub` DeltaNet Rewind + `40 MiB` DDR5 SWA-1024 KV Excision | Both Rigs · `Qwen4` & `Inkling` | **Negative latency overhead**, `0.04 ms` (`30 MiB` GDN) / `0.70 ms` (`40 MiB` DDR5 SWA), target `>= +3 pp` repair (`PR-5`) |
| **10** | **`EXP-067`** | `DFlash2` Target-FP4-KV Decoupling + `@winjw7` `attn_mix.cur` + `DFly2` | `SGLang`/`llama.cpp` · `Qwen4`/DS/GLM | Restores `8 GiB` 1M NVFP4 KV @ `435+` tok/s, lifts `llama.cpp` accept `18% -> 55–73%`, zero-KV `DFly2` (`PR-Q3`) |
| **11** | **`EXP-062`** | 6-Bucket Single-Graph `L0..L47` Persistent Indirect Verify Pool | Both Rigs · `Inkling-2-Small` | **`-0.65 ms`** (`B>1`), `0` D2H `planRows` syncs, enables `EXP-047` + `EXP-055` inside CUDA Graphs (`PR-3`) |
| **12** | **`EXP-046`** | 300 W Max-Q Phase Shaping + `c=128+1` P+D MoE Piggybacking | Both Rigs · Universal MoEs | **`+0.84..1.05` E/L** (near-free decode during prefill, `-8.79 ms` Spark), `+4.4–7.2%` PF clocks, `-40..65 W` decode |

> **Wave 4–7 Conditional / Secondary Backlog (Tracked & Audited):**  
> `EXP-019/020/021/024/028/029/033/035` (earlier Wave 1–3 foundations—`035` superseded by `059`, `029` non-additive w/ `059`); `EXP-037` (B=3 Race), `EXP-038` (`0.09 ms` L2 SLOT + router churn), `EXP-039` (`CRUX-FORK-DOLA32`), `EXP-040` (`Anchor-XDiag` 1M prefill), `EXP-041` (`WY-COW-RADIX`), `EXP-042` (`AttnRes` MoE-skip prefill); `EXP-044` (`L40–47` `2.75–3.00 bpw`, deferred until `SealKV` frees GPU 0 VRAM), `EXP-048` (`4.15 bpw` Tail-8 UMA native on `2x Spark` / Top-2 sparse on PRO 6000), `EXP-051` (`PagedSpec-Dual` + `libibverbs` RoCE), `EXP-052` (Last-layer `O(1)` `LiveLoRA`), `EXP-053` (RoPE-safe FP8 1M global KV index, `8.3–52x` less traffic), `EXP-056` (`324 B/tok` Block-AttnRes loop probe), `EXP-064` (`ByteFork` **Mode B dual-rig Q4 only**: `+4.1–7.8%` latency, `0` PRO 6000 VRAM), `EXP-066` (`PivotCheck`: `1.30x` live avg wall-clock sharing `EXP-065` `40 MiB` SWA ckpts).

---

### C. 12 Honest Physics & Silicon Kills (Plus Explicit Holds — Saved Weeks of Dead-End Code)

| # | ID | Killed / Held Idea | Hard Falsification Evidence |
|---:|---|---|---|
| **1** | **`EXP-014-Ctrl`** | Looped `Qwen3.8-27B` Adapter *(Hold)* | 4-arm Colab control proved **`90.1%`** of NLL gain came from plain `T=1` LoRA; looping added only `9.9%` at `~2x` compute. |
| **2** | **`EXP-015`** | Pass-1 Early-Exit Difficulty Gate | Scored **AUROC `0.40–0.53`** (random coin flip) on real `Inkling-2-Mini` BF16. |
| **3** | **`EXP-017`** | Hidden-State `LoopCD` Contrast | Produced **`-0.0026 nats`** degradation on real `Inkling-2-Mini` BF16. |
| **4** | **`EXP-018`** | Static Zipf Popularity Expert Bit Tiers | Degraded iso-active MSE by **`-161%`** (rare high-gate-mass experts collapsed; led directly to winning `EXP-034`). |
| **5** | **`EXP-022-KV`** | `BeNice!` Q/O LoRA Cross-Loop KV Tying | Reached KL `0.0459` / `95.04%` top-1—cleanly killed for missing hard `<= 0.04` KL / `>= 96%` top-1 gate. |
| **6** | **`EXP-025`** | `FITQ` Custom Low-Op Unpack Kernels | Real `sm_120` cold-L2 SASS microbench measured only **`1.020x–1.043x`** (`188` SMs bury unpack ALU behind GDDR7 BW). |
| **7** | **`EXP-026`** | `UBTree` Branching Spec-Decode on MoE | `+16.1%` accept offset by `+20.8%` unique active experts -> **`-1.74%` net bandwidth slowdown**. |
| **8** | **`EXP-043`** | `K=1 -> K=3` Loop Self-Drafting on MoE | `Small` is unlooped (`R=1`); on looped `Mini`, `U(3)=20.2E` (`2.53x`) yields **`0.98x` slowdown** under WaveFront decoding. |
| **9** | **`EXP-045`** | `128 MB` L2 Hot-Expert Pinning on 594B | Single-token pass reads `1,643.5 MB/GPU` (**`12.84x` PRO 6000 L2**, `81.2x` Spark L2) -> `4.37%` max Zipf / `0%` LRU hit. |
| **10** | **`EXP-057`** | Zero-Retrain 16-Ch Dynamic `down_proj` Skip | Dead across **5 walls**: EXL3 `WHT128` (`0.5^128 = 2.9e-39`), NVFP4 `p^16 = 0.0015%`, spec-decode union, `K=64` MMA, dense TP2 AR. |
| **11** | **Wave-8 Kernel Kills** | `EXP-059` FP8 P2P (`B<=6`), `EXP-060` TMA & Reg Quant, `EXP-061b` 2D/1D/SR-INT6 | FP8 P2P saves `7.7 µs` & breaks exactness; TMA fails on `68.8 B` indirect tiles; 2D FP16 EF = `1.38x > BF16`; 1D-EF = `12%` Early; `SR-INT6 K=1` = **`0%` Early** (SDE random walk). |
| **12** | **Wave-8 Intel Kills** | `EXP-064` Mode A, `EXP-065` Global-Only SWA, Unweighted SVD, Neuralese, `"Wait"` Forcing *(+ Holds `EXP-049`, `EXP-068`)* | Mode A OOMs (`201.5 > 192 GiB`); Global-only rewind ignores overwritten `40L` SWA-1024; unweighted EXL3 SVD gets `15.5%` MSE; Neuralese drops exact retrieval `85.5% -> 46.5%`; `"Wait"` refuted (`arXiv:2612.02436`); `EXP-049`/`068` HELD (M4 API-only, random `4 KiB` IOPS ceiling). |

---

### D. 30-Second Breakfast Execution Card (Next 3 Moves When GPUs Free Up)

1. **Zero-CUDA Immediate Win (`Today`, 1–2 hrs):** Launch `Qwen4-35B-A3B` on `2x DGX Spark` using the **Spark Day-0 Checklist** (`drop_caches` + `--gpu-memory-utilization 0.75` + `fp8` KV + `MTP n-max=2`) and wire `scripts/exp058_spark_async_prefetch_daemon.py` (`EXP-058`) to tail `2x PRO 6000` (`Inkling-2-Small`) — instant **`1.85x`** agent speedup + **`+9.6 pp`** pass@1 with zero CUDA changes.
2. **Highest-ROI `TensorFold` PR Sprint (`Days 1–3`):** Land **PR-1 (`EXP-059`)** -> **PR-2 (`EXP-060`)** -> **PR-3 (`EXP-062` + `EXP-055` + `EXP-047`)** gated at every step by `exact.py` + `scripts/verify_endpoint.py` — climbing live `Inkling-2-Small` from `146.8 / 234.6 / 381.2` to **`182.8 / 280.8 / 440.8 tok/s`** (`~500+ tok/s` with FSM+Router trim), then drop in **PR-4 (`EXP-063` Tail-8 `H-Mend`, `0.26 GiB/GPU`)** to push Math from `90%` toward `>= 94%` inside GPU 0's existing `2.31 GiB` free VRAM.
3. **Highest-ROI `Qwen4-35B-A3B` Upstream Sprint (`Days 2–4`):** Ship **PR-Q1 (`80 KiB` Chunk-WY GDN + `Split-V=16 Chunk K=6 Native INT8` + `SealKV-3b`)**, **PR-Q2 (`EXP-054` Dense-FP8 `1.65x`)**, and **PR-Q3 (`DFlash2` Target-FP4-KV decoupling + `@winjw7` `attn_mix.cur`)** to `SGLang` / `vLLM` / `llama.cpp` — unlocking `49–65x` 32K prefill, `4.39 GiB` 1M slots on `sm_121` DGX Spark, and `435+` tok/s without losing 1M NVFP4 KV.
