# Dual-Cluster Speed Climb & Research Kill-Test Report

> **Open-hardware, pinned-seed A-B-B-A engineering report** on serving **Thinking Machines Lab's 594B Inkling-2-Small** at **full `1,048,576` (`1M`) context on BOTH clusters** — a **2× RTX PRO 6000 Blackwell Max-Q workstation (`sm_120`, 300.00 W/GPU cap, 192 GiB GDDR7, Patches `0086–0098`)** and a **2× NVIDIA DGX Spark cluster (`sm_121`, 273 GB/s LPDDR5X, 200 GbE RoCE, `spark-r11` + `0099` + `0100` + `0098`)**.
>
> Every single speedup below was tested with **mirrored A-B-B-A runs** (base → candidate → candidate → base, so thermal drift cannot fake a win), **exact token hash checks** wherever a change claims to be lossless, **Math + Code + Hard-20 accuracy evals**, and **long-context Needle-in-a-Haystack recall tests all the way to `~1M` tokens**. Every idea that failed its test — including Wave-7 300 W TDP roof kills, `sm_120` vs `sm_121` kernel trade-offs, and our self-closed upstream PR `#6088` — is documented honestly alongside the winners (and our upstream milestone: **`ashhart/TensorFold#6089` marked `READY to land`** by Synthena / `@ashhart`!).

---

## 1. Quick Glossary (Plain English)

- **Bit-exact (100% lossless):** The optimized GPU or CPU code produces the *exact same sequence of token IDs* (verified by SHA-256 hash) as the unmodified engine.
- **A-B-B-A benchmarking:** Running `Base → New → New → Base` on fixed prompts and random seeds. If `New` beats `Base` in both halves and exceeds base-to-base noise, the gain is real.
- **`DEC_GEO`:** Geometric mean across 5 decode benchmarks — 1-stream, 2-stream, and 3-stream greedy code (`C1`, `C2`, `C3`) plus 1-stream and 2-stream sampled prose at temperature 0.7 (`S1`, `S2`).
- **`PF16k` / `PF32k` / `PF64k` / `PF128k`:** Uncached prompt-reading ("prefill") speed in tokens per second on 16k to 128k-token prompts.
- **KV cache (long-term conversation memory):** Key/Value vectors stored for every past token so the model does not have to re-read the whole prompt on every new word. Compressing global KV cache saves gigabytes of memory and expands how long a conversation can get (up to **1,048,576 tokens on BOTH clusters**!).
- **Attention sinks (Page-0 tokens 0..63):** The very first tokens in a prompt that attention heads use as numerical compass needles to keep their bearings — protecting them in full 16-bit precision prevents long-context collapse.
- **Anchor layers vs. local SWA layers:** Inkling-2-Small alternates local Sliding-Window Attention (SWA) layers with 9 periodic Global-Attention / Block-AttnRes "anchor" layers (`layer % 6 == 5` plus Layer 0/47). Protecting anchor layers at full fidelity lets us safely accelerate the 39 interior SWA layers.
- **Speculative drafting (`DSpark`, `JSON-DUAL-SAM16`, `DIFF-MIRROR`):** Fast CPU/small-model helpers guess the next several tokens (including unchanged code, JSON-escaped strings, and unified diffs), and the big 594B model verifies all of them in one parallel pass — giving huge speedups with zero quality loss.
- **Weight re-scaling (`RENORM`):** When you drop minor MoE experts, "renorm" multiplies the surviving experts' weights back up so they sum to 100%. As `EXP-030` proved, turning that **OFF** (`RENORM=0`) actually preserves reasoning quality!
- **Coalesced `LAPR-AR` (RoCE compression):** Compressing inter-node prefill tensors across the 200 GbE RoCE link using layer-appropriate precision (4-bit rotated codes on interior layers, 8-bit FP8 on global attention, exact 16-bit BF16 on first/last layers) so both Sparks spend less time waiting on the network.

---

## 2. Cluster #1: 2× RTX PRO 6000 Blackwell Max-Q (`sm_120`, 300.00 W Cap, `2.15 bpw`, `1M` Context)

### Final Live Production Numbers (`98/98` Stack: `Patches 0001–0098`)

| Metric | First Boot Baseline (`0086` only) | Final Live Champion (`0001–0098`, `300.00 W`) | Gain | Exactness / Quality |
|---|---:|---:|---:|---|
| **3-Stream Code Decode (`C3`)** | `283.1 tok/s` | **`422.5 tok/s`** | **+49.2%** | Math `90%` / Code `100%` (5/5) |
| **Decode Geometric Mean (`DEC_GEO`)** | `204.1 tok/s` | **`256.7–261.0 tok/s` (`267.1` peak)** | **+27.9%–30.9%** | `Hard-20 = 17/20 (85.0%)` |
| **8-Task Agentic Geomean (`GEO_ALL`)** | `227.7 tok/s` | **`370.5–375.6 tok/s`** | **+62.7%–65.0%** | **100% lossless** (`0094` + `0098`) |
| **Agentic JSON Tool Calls (`GEO_JSON`)** | `243.7 tok/s` | **`384.2–384.9 tok/s` (`525–565` 1× bursts!)** | **+57.9%** | **100% bit-exact** (`Patch 0094`) |
| **Unified Diff Edits (`diff_patch` / Zig)** | `225.8 / 227.9` | **`338–346` (`+49.7%`) / Zig `372.5` (`+63.5%`!)** | **+49.7% / +63.5%** | **100% lossless** (`Patch 0098`) |
| **Uncached Prefill (`PF16k / PF32k`)** | `5,530 / 5,544` | **`9,758 / 9,760–9,792 tok/s` (`9,811+` peak!)** | **+76.5%–77.0%** | `Patch 0096-v2` (`EXP-069 TIERA=2`) |
| **Long Prefill (`PF64k / PF128k`)** | `5,358 / —` | **`9,350–9,368 / 8,505 tok/s`** | **+74.8%** | `0 B` spills across `sm_80..sm_121` |
| **`512K` Needle (`511,611` tok, `cached=0`)** | Untested | **PASS (`96.66s`, `5,293 tok/s` PF, `56.1 tok/s` decode AT `512K`!)** | **Full 512K** | Exact verbatim recall |
| **`~1M` Needle (`989,368` tok, `cached=0`)** | Untested | **PASS (`296.00s`, `3,343 tok/s` PF, `35.7 tok/s` decode AT `~1M`!)** | **Full ~1M** | Exact verbatim recall |
| **1M-Context VRAM Saved (`Patch 0095-v2`)** | `186.7 GiB` (`int4` KV) | **`182.3 GiB` (`-4.48 GiB` freed, `7.86 GiB` free!)** | **-4.48 GiB** | `100%` cached-vs-cold exact |
| **PCIe Gen5 GPU-to-GPU Bandwidth** | `~45 GB/s` (NCCL) | **`114.4 GB/s` bidir (92.3% PCIe Gen5 SOL)** | **2.54×** | **100% bit-exact** (`Patch 0090`) |
| **Quality Gate** | Math `90%`, Code `100%` | **Math `90.0%` (9/10) · Code `100.0%` (5/5) · Hard-20 `17/20` (85.0%)** | **Parity+** | **`512K` & `~1M` Needles PASS** |

### Complete Patch-by-Patch Climb (`Patches 0086–0098` on `sm_120`)

1. **`Patch 0086` — Admit `sm_120`:** Enabled RTX PRO 6000 Blackwell (`sm_120`) alongside GB10 (`sm_121`) in Inkling-2-Small's native CUDA backend.
2. **`Patch 0087` — Fix Patch `0063` DSpark Q4 Out-of-Bounds Bug (100% bit-exact):** Added dedicated FP32-output INT4 kernels (`tf_ink2s_q4_tcf_m1`/`m2`, **0 B stack / 0 B spills** across `sm_80..sm_121`) fixing an out-of-bounds memory read on discrete GDDR7 in non-RoCE TP=2 mode.
3. **`Patch 0088` — `TF_KPROF` Per-Kernel CUDA Event Profiler:** Lightweight kernel-by-kernel GPU microsecond timer backing every decision with hard silicon measurements.
4. **`Patch 0089` — Lift `mix_cl_rows 12 → 32` on `>=96`-SM GPUs (100% bit-exact):** Eliminated a 3× latency cliff (`53.5 → 17.4 µs`) on 188-SM `sm_120` while leaving 20-SM GB10 at `12` (`+11.2%` `C3`).
5. **`Patch 0090` — Zero-NCCL Direct PCIe Gen5 CUDA IPC P2P (`TF_P2P=1`, 100% bit-exact):** Direct BAR1 writes with graph-safe spin sync and fixed `rank0 + rank1` FP32 order → **`114.4 GB/s` bidirectional (92.3% PCIe Gen5 SOL)**, `13.6 µs/call` decode, `+4.85%` decode, `+5.7%` prefill.
6. **48-Layer `shared_gu_in` Re-Quant (`post_ldlq_sv`):** Byte-identical input Hadamard rotations (`suh`) across all 48 layers unlocked Blackwell `sm_120a` MXFP8 prompt kernels + BF16 fused down-projection (`PF32k 5,931 → 8,028 tok/s`, `+35.4%`).
7. **`Patch 0091` + `EXP-030` (`RENORM=0`) — Batch-Aware Free-Ride-MoE (opt-in, default `0` bit-exact):** Keeps every "free-rider" expert already loaded for 2+ tokens in a batch and prunes only low-mass singleton tail experts. Turning weight re-scaling **OFF** (`RENORM=0`) rescued `k2/p75` to `Math 90% / Code 100%` and lifted `C3` past `414+ tok/s`.
8. **`Patch 0092` — Hardware DMA Copy Engine P2P Prefill (`TF_P2P_DMA=1`, 100% bit-exact):** Offloaded prefill GPU-to-GPU transfers to dedicated PCIe DMA Copy Engines overlapped with `mixPre`, cutting prefill P2P **13.6× (`609 → 44.8 ms`)** with `0` extra VRAM.
9. **`Patch 0093` — Static MXFP8 Dense Weight Cache (`TF_INKLING2_MXFP8_CACHE=1`, 100% bit-exact):** Eliminated 1,156 redundant `q8_to_mxfp8` conversions per prefill (`2.04 GiB/GPU`, `0` CUDA kernel changes).
10. **`Patch 0094` (`EXP-031`) — `JSON-DUAL-SAM16` Coding-Agent Drafter (100% bit-exact):** Fixed `@bebuu_ai`'s JSON-escape BPE split bug (`32.5% → 99.6%` match rate) with a dual raw + JSON-escaped suffix index and `window_rows=16` (`+2 MiB`, `0` CUDA changes) → **`GEO_JSON 384.2–384.9`** (`525–565 tok/s` 1× bursts!).
11. **`Patch 0095-v2` (`EXP-009`, causality-fixed) — 2.25-Bit Sink-Protected Anchor KV (opt-in, default `0` bit-exact):** Keeps Page-0 attention sinks (`0..63`) and 128-token tail in lossless BF16 + 64-token FP8 page anchors + 2-bit rotated residuals → **`-4.48 GiB` VRAM freed** at `1M` context, passing **`512K` (`56.1 tok/s` decode!)** and **`~1M` (`35.7 tok/s` decode!)** Needles with `cached=0`!
12. **`Patch 0096-v2` (`EXP-069 TIERA=2`) — Anchor-Protected Prefill MoE Skip (opt-in, default `0` bit-exact):** Protects all 9 Global-Attention & AttnRes anchor layers at `0%` skip while skipping low-norm tokens on interior SWA layers (`rows >= 256`, `0 B` spills) → pushed prefill to **`PF16k 9,758`, `PF32k 9,760–9,792` (peak `9,811+`), `PF64k 9,350–9,368`, `PF128k 8,505`**, while holding `Hard-20 17/20 (85.0%)`!
13. **`Patch 0097` (`EXP-116`) — Dual-Threshold `FREE_RIDE` (pure Zig, opt-in):** Applies aggressive `k1/p65` on the 39 local SWA layers while protecting the 9 anchor layers at `k6/p90` (`renorm=0`) → strict A-B-B-A **`GEO_ALL +2.18%`**, `C3 422.5`, `Math 90%`, `Code 100%`, `Hard-20 17/20`, `512K` & `~1M` Needles PASS.
14. **`Patch 0098` (`EXP-193`) — `DIFF-MIRROR` Edit-Cursor Drafter (pure Zig, 0 CUDA, 0 VRAM, 100% lossless):** Tracks a dual edit cursor inside TensorFold's CPU drafter for unified diffs and file edits → strict 4-leg fresh-restart A-B-B-A **`diff_patch 338–346 (+49.7%)`**, **`diff_patch_zig 372.5 (+63.5%!)`**, **`GEO_ALL 370.5–375.6`**!

---

## 3. Cluster #2: 2× NVIDIA DGX Spark (`sm_121`, GB10, `2.55 bpw`, `1,048,576` [`1M`] Context = `4.0×` Mia!)

On `2× DGX Spark` (`273 GB/s` LPDDR5X per node, `200 GbE RoCE`), every byte saved across MoE weights, custom `sm_121a` kernels, RoCE prefill transfers, suffix/diff drafting, and 2.25-bit Anchor KV compounded into **quadrupling stock context from `262K → 1,048,576 (1M)` (`4.0×` Mia!) while breaking `104–115 tok/s` decode and `2,900+ tok/s` prefill on 594B Inkling-2-Small!**

### Complete End-of-Climb Progression on 2× DGX Sparks (`2.55 bpw`)

| Milestone Stack on 2× DGX Sparks (`sm_121`) | Context | `DEC_GEO` | `C1` | `C3` | `S2` | `GEO_JSON` | `PF16k / PF32k / PF64k` | Math / Code | Needles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline** (`FREE_RIDE=0`, stock Mia) | `262K` (`1×`) | `49.9` | `62.0` | `66.2` | `46.8` | `72.0` | `2,330 / ~2,365 / —` | `90% / 100%` | `78.5k` PASS |
| **R1–R3:** `EXP-030` + `0093` MXFP8 + `0094` `JSON-DUAL-SAM16` | `262K` (`1×`) | `65.5` | `70.6` | `84.1` | `64.0` | `106.4` | `2,452 / — / —` | `90% / 100%` | `78.5k` PASS |
| **R4B–R5:** `+ 0095-v2` Anchor2 KV + `0096` Prefill Skip | `512K` (`2×`) | `72.7` | `76.3` | `101.7` | `62.1` | `108.2` | `2,578 / 2,467 / 2,477` | `90% / 100%` | `78.5k, 135k` PASS |
| **R9:** `+ 0099` (`EXP-045-V2` 128-col `sm_121a` EXL3 `down_proj`) | `512K` (`2×`) | `71.2` | `76.8` | `105.2` pk | `64.5` | `109.4` | `2,673 pk / 2,545 / 2,576` | `90% / 100%` | `78.5k, 135k` PASS |
| **R10:** `+ 0100` (`EXP-139` Coalesced `LAPR-AR` `ROCE_COMP=2`) | `512K` (`2×`) | `72.4` | `78.9` | `105.4` | `64.9` | `109.4` | `2,903 / 2,886 pk / 2,873 pk` | `90% / 100%` | `78.5k` (`28.7s`), `135k` (`52.7s`) |
| **FINAL CHAMPION (`spark-r11` + `1M` ctx + `0098` `DIFF-MIRROR`):** | **`1,048,576` (`4.0×` Mia!)** | **`72.2–72.7` (`+45.8%`)** | **`80.0–82.4` (`+29–33%`)** | **`104.1` avg / `114.8` pk (`+73%` pk!)** | **`65.6` (`+40.2%`)** | **`111.4–113.2` (`+57.2%`!)** | **`2,903` avg (`2,918` pk, `eval 2,929` `+25.7%`) / `2,901–2,924` / `2,827–2,873`** | **`90.0% (9/10) / 100.0% (5/5)` (`Tok/Solve 462.9`)** | **ALL `6/6` PASS up to `~1M`!** |

### Final `2× DGX Spark` `1M`-Context Needle Sweep (`6/6` PASS!)

Running full `1,048,576`-token context (`4.0×` stock Mia's `262K`) with zero rebuild via `Patch 0095-v2` Anchor2 Global KV + `Patch 0100` Coalesced `LAPR-AR` + `Patch 0099` `sm_121a` EXL3 `down_proj` + `Patch 0098` `DIFF-MIRROR` (`GEO_ALL = 108.3–110.1`, `AGG = 110.4`, `diff_patch = 102.9` `+49.8%`, `diff_patch_zig = 113.0` `+57.8%`), **all 6 long-context needles passed verbatim** with **`4.98 GiB` minimum `MemAvailable`** on the primary Spark node (steady `5.1 GiB`, secondary node `10.5 GiB`):

| Needle Context Depth | Prompt Tokens | Wall Time | Effective Prefill Rate | Result |
|---:|---:|---:|---:|---|
| **`78.5k`** | `~78,500` | **`28.39 s`** *(sub-30s!)* | `2,764 tok/s` | **PASS** |
| **`135k`** | `~135,000` | **`52.65 s`** *(sub-55s!)* | `2,562 tok/s` | **PASS** |
| **`262k`** | `~262,000` | **`118.70 s`** | `2,208 tok/s` | **PASS** |
| **`350k`** | `~350,000` | **`168.40 s`** | `2,080 tok/s` | **PASS** |
| **`512K`** | **`511,135`** | **`280.05 s`** | **`1,825 tok/s`** | **PASS** |
| **`~1M`** | **`981,321`** | **`763.82 s`** | **`1,285 tok/s`** | **PASS (`min MemAvail 4.98 GiB`)** |

### Why Patches `0099` and `0100` Were So Big on `sm_121`

- **`Patch 0099` (`EXP-045-V2`, `sm_121a` 128-Col L2-Cached EXL3 `down_proj`, 100% bit-exact):** Custom 4-N-warp zero-SMEM-epilogue decode kernel (`0 B` spills across `sm_80..sm_121a`) tailored for GB10's 20 SMs and 24 MiB L2, pushing `C3` past `104–114.8 tok/s` and `C1` to `80.0–82.4 tok/s`.
- **`Patch 0100` (`EXP-139` Coalesced `LAPR-AR`, `TF_ROCE_COMP=2`, bit-identical across ranks):** Attacked the #1 Sparks prefill bottleneck (`roce_allreduce_bf16` at `18.92%` of prefill) using 256-block CTA-coalesced WHT32-INT4 (`3.56×` wire reduction) on SWA & MLP layers + 128-block FP8-E4M3 (`1.88×` reduction) on global attention + exact BF16 on L0/L47 (`grid=96`, `0 B` spills `sm_80..sm_121a`). Strict 4-leg A-B-B-A jumped **`PF16k +9.1%` (`2,903` avg / `2,918` pk, `eval PF16k 2,929`, `+25.7%` vs Mia `2,330`)**, **`PF32k +10.1%` (`2,901–2,924`)**, **`PF64k +9.8%` (`2,827–2,873`)**, and cut `78.5k` Needle to `28.39s`!

---

## 4. Upstream Milestone & Honest Kill-Tests (What Survived vs. What Died on Real Silicon)

Publishing negative results and architecture-specific trade-offs is just as valuable as publishing speed records. Every hypothesis below was held to strict pre-registered gates:

### Upstream Milestone (`ashhart/TensorFold`)

- **✅ [`ashhart/TensorFold#6089`](https://github.com/ashhart/TensorFold/pull/6089) (`tf_ink2_mix_rows` templated row cache, `0 B` spills across `sm_80..sm_121`):** Marked **`READY to land`** by Synthena / `@ashhart` after fixing dynamic-row fallback and register pressure to `0 B` spills!
- **🛑 Self-Closed [`ashhart/TensorFold#6088`](https://github.com/ashhart/TensorFold/pull/6088):** Our 2-stage `cp.async` ring on `sm_120` `nvfp4_experts` passed bit-exactness, but `tools/perf_receipt.py` measured **`172.47 → 160.01 tok/s (-7.22%)`** on `nvidia/Qwen3.6-35B-A3B-NVFP4`. We closed our own PR immediately rather than merge a regression.

### Complete Honest Kill-Test Ledger

| Experiment | What We Tested | Verified Silicon Result | Plain-English Engineering Verdict |
|---|---|---|---|
| **Wave-7 `sm_120` 300 W Roof Kills** (`GU-C32`, `GU-SK2`, `ROWDOT-VEC`, `MXFP8-KV`, `EXL3-MXFP8-S4`) | 5 deep CUDA optimizations targeting #1 `TF_KPROF` kernels (`exl3_mxfp8.cu` 57.9% of PF32k, 32-col decode tiles, Split-K=2, vectorized `rowdot`/`route`, cached MXFP8 `k/v`) | `EXL3-MXFP8-S4` removed runtime divisions, modulos, 2nd `cp16z` loop & software `tanhf` (bit-exact!), yet `PF32k` was absorbed by the **300.00 W TDP cap**; `GU-C32` lost (`cols=64` is exact `sm_120` Pareto optimum); `GU-SK2` flipped tie-break SHA; `ROWDOT-VEC` was flat under CUDA Graphs; `MXFP8-KV` serialized side-stream overlap (`-2.5%` PF) | Proves our live `98/98` `2× RTX PRO 6000` stack is **firmly pinned on the 300.00 W hardware energy-per-token ceiling** — micro-ALU cleanups are absorbed by power throttling, so zero dead code was kept. |
| **`EXP-045-V2` on `sm_120` vs `sm_121`** | Porting `Patch 0099` (`128`-col EXL3 `down_proj`) from 20-SM DGX Spark (`sm_121`) to 188-SM RTX PRO 6000 (`sm_120`) | **WIN on `sm_121`** (`C3 104.1` avg / `114.8` pk); **CLEAN KILL on `sm_120`** (`-3.19%` `DEC_GEO`, `-2.81%` `GEO_ALL`) | Architecture-specific physics: 20-SM GB10 wants wider `128`-col CTAs for L2 reuse; 188-SM PRO 6000 needs `64`-col CTAs to fill all 188 SMs! |
| **`EXP-116` Dual-FR on Sparks** | Porting `Patch 0097` (`k1/p65` SWA + `k6/p90` Anchor) from `sm_120` to `2× DGX Sparks` | **WIN on `sm_120`** (`GEO_ALL +2.18%`, `Hard-20 17/20`); **REVERTED on `sm_121`** where uniform `k2/p75` stayed faster & cleaner | Each cluster runs its own proven Pareto winner (`k1/p65+anchor` on `sm_120`, `k2/p75 R0` on `sm_121`). |
| **`EXP-214` Interleaved Anchor2 KV** | `[K_32B, V_32B]` 128B-aligned Anchor2 KV layout + LUT `deq8` on `sm_120` | **CLEAN KILL:** Existing strided layout already saturated bandwidth cleanly with zero overhead | Reverted cleanly. |
| **`EXP-223` NOWAIT & `EXP-229` Router-Pow** | Hesitation-token logit bias (`-4.0`/`-2.5`) and zero-BW router sharpening (`w^1.20`, `w^1.30`) on live 594B `sm_120` | **CLEAN KILL on both:** Both failed mandatory Hard-20 gate (`17/20 → 16/20`, code `6 → 5`) and regressed `DEC_GEO` (`-1.7%` to `-4.4%`) | Always validate zero-training logit/router tweaks on the live 594B Hard-20 gate — offline proxy gains did not survive on clean `2.15 bpw` + `Patch 0097`. |
| **`EXP-226B` DSpark-Fork-WideK** | Widening MoE `k=10` only on the rejected speculative fork row | **CAUSALLY INCOMPATIBLE:** Single-pass CUDA-graphed DSpark verify runs all 48 layers before the LM head learns which row rejected (`~2×` latency to rerun) | Audited before writing a line of CUDA; skipped cleanly. |
| **`EXP-R12-COSTS-SPARK`** | Re-calibrating `TF_INKLING2_LONE_COSTS` / `SHARED_COSTS` from live `spark-r11` `VERIFY_TRACE` medians | **REVERTED (4-leg A-B-B-A):** Stock calibrated table beat recalibrated (`DEC_GEO 71.9 vs 71.4`, `GEO_ALL 110.1 vs 109.2`, 4/4 identical SHA) | Kept the faster existing `spark-r11` cost table. |
| **`EXP-034` Real `exllamav3` 24L Proof & `EXP-043` `2.15 → 2.22 bpw`** | Two-piece Residual EXL3 vs single-piece `exllamav3` (`24L` Mini), plus investing freed `4.48 GiB` into top-9 `down_proj` layers on 594B | Single-piece beat two-piece KL by **18–62%** at `2.25–2.50 bpw`; `EXP-043` cut layer MSE `4.4×` but dipped Hard-20 `17/20 → 16/20` & `-4.5%` decode | Saved 5+ hours of re-quant and proved `2.15 bpw shared_gu_in` is the optimal `192 GiB` sweet spot. |
| **Earlier Clean Kills (`EXP-025`, `026`, `029`, `032A`, `037`, `059`)** | `FITQ` unpack, `UBTree` MoE trees, P2P-Shadow L2 prefetch, Draft Temp `T_d != 1.0`, `GEAR-RACE`, fused 8L Block-AttnRes under CUDA Graphs | All failed pre-registered E2E A-B-B-A or accuracy gates and were cleanly reverted (zero dead code in `0086–0100`!) | Tensor Cores hide unpack math (`1.02×` at `M=64`); `T_d=1.00` is the Gumbel-max optimum; CUDA Graphs + PDL already hide 1-CTA launches. |

---

## 5. Credits & Attribution

- **`@MiaAI_lab` (`MiaAI-Lab`):** Open Blackwell & DGX Spark Inkling-2 serving recipes, `exl3-fast-quant`, and v1.0–v1.2 base patch stacks (`0001–0085`).
- **`@ashhart` / `@ashxhart` (`ashhart/TensorFold`):** Native Zig + CUDA inference engine, bit-exact `tools/perf_receipt.py` verification discipline, and reviewing/approving `PR #6089`.
- **`@bebuu_ai`:** Identified the JSON-escape BPE tokenization split bug that inspired `Patch 0094` (`EXP-031`).
- **`@Drain29` (Zach Reichert):** Hardware lab engineering, dual-cluster speed climb (`Patches 0086–0100`), and open kill-test ledger.
- **Thinking Machines Lab:** Open Apache-2.0 `Inkling-2-Mini` and `Inkling-2-Small` weights.
- **Equitz & Cover (1991), `@Memoirs`, `@arnaudmercier`, `@Morrowmake`, Liang et al., Hoonki Lee et al., and all cited researchers** (full attribution table in [`../CREDITS.md`](../CREDITS.md)).
