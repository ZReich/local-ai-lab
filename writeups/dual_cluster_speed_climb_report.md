# Dual-Cluster Speed Climb & Research Kill-Test Report

> **Open-hardware, pinned-seed A-B-B-A engineering report** on serving **Thinking Machines Lab's 594B Inkling-2-Small** across two contrasting Blackwell clusters: a **2× RTX PRO 6000 Blackwell Max-Q workstation (`sm_120`, 300 W/GPU cap, 192 GiB GDDR7)** and a **2× NVIDIA DGX Spark cluster (`sm_121`, 273 GB/s LPDDR5X, 200G RoCE)**.
>
> Every single speedup below was tested with **mirrored A-B-B-A runs** (base → candidate → candidate → base, so thermal drift cannot fake a win), **exact token hash checks** wherever a change claims to be lossless, **Math + Code accuracy evals**, and **long-context Needle-in-a-Haystack recall tests**. Every idea that failed its test — including overnight re-quantization and residual-compression tests — is documented honestly alongside the winners.

---

## 1. Quick Glossary (Plain English)

- **Bit-exact (100% lossless):** The optimized GPU code produces the *exact same sequence of token IDs* (verified by SHA-256 hash) as the unmodified engine.
- **A-B-B-A benchmarking:** Running `Base → New → New → Base` on fixed prompts and random seeds. If `New` beats `Base` in both halves and exceeds base-to-base noise, the gain is real.
- **`DEC_GEO`:** Geometric mean across 5 decode benchmarks — 1-stream, 2-stream, and 3-stream greedy code (`C1`, `C2`, `C3`) plus 1-stream and 2-stream sampled prose at temperature 0.7 (`S1`, `S2`).
- **`PF16k` / `PF32k` / `PF64k` / `PF128k`:** Uncached prompt-reading ("prefill") speed in tokens per second on 16k to 128k-token prompts.
- **KV cache (long-term conversation memory):** Key/Value vectors stored for every past token so the model does not have to re-read the whole prompt on every new word. Compressing the KV cache saves memory and doubles how long a conversation can get.
- **Attention sinks (Page-0 tokens 0..63):** The very first tokens in a prompt that attention heads use as numerical anchors to keep their bearings — protecting them in full 16-bit precision prevents long-context collapse.
- **Speculative drafting (`DSpark` & suffix copy):** A fast helper guesses the next several tokens, and the big 594B model verifies all of them in one parallel pass — giving multiple tokens per step with zero quality loss when verification is exact.
- **Suffix lookup index (`SAM`):** A tiny CPU data structure that remembers phrases already in your prompt or code file so the model can instantly propose exact copies of unchanged code or JSON fields instead of guessing one token at a time.
- **Weight re-scaling (`RENORM`):** When you drop minor MoE experts, "renorm" multiplies the surviving experts' weights back up so they sum to 100%. As `EXP-030` proved, doing that actually *hurts* quality!

---

## 2. Cluster #1: 2× RTX PRO 6000 Blackwell Max-Q (`sm_120`, 300 W Cap, `2.15 bpw`, 1M KV)

### Headline Production Numbers (`Patches 0086–0095`)

| Metric | First Boot Baseline (`0086` only) | Current Production (`0086–0095`) | Gain | Exactness / Quality |
|---|---:|---:|---:|---|
| **3-Stream Code Decode (`C3`)** | `283.1 tok/s` | **`414.6 tok/s`** (`406.4` ABBA mean) | **+46.5%** | Math `90%` / Code `100%` (5/5) |
| **Decode Geometric Mean (`DEC_GEO`)** | `204.1 tok/s` | **`267.1 tok/s`** (`259.7` ABBA mean) | **+30.9%** | `135k` Needle PASS (`128.9 tok/s`) |
| **Eval Suite 1× Decode (`eval 1×`)** | `150.6 tok/s` | **`232.1 tok/s`** | **+54.1%** | **9/9 bit-exact** (`Patch 0094`) |
| **Eval Suite 3× Decode (`eval 3×`)** | `235.1 tok/s` | **`359.3 tok/s`** | **+52.8%** | Math `90%` / Code `100%` (5/5) |
| **Uncached Prefill (`PF16k / PF32k / PF64k`)** | `5,530 / 5,544 / 5,358` | **`8,605 / 8,660 / 8,273 tok/s`** (`8,758` pk) | **+55.6%** | `eval PF16k 8,375` (`Patch 0095`) |
| **Agentic JSON Tool Calls (`GEO_JSON`)** | `243.7 tok/s` | **`368.0 tok/s` (`525+ tok/s` 1× bursts!)** | **+51.0%** | **100% bit-exact** (`Patch 0094`) |
| **Agentic Code Refactor (`code_refactor`)** | baseline | **`+69.2%`** | **+69.2%** | **100% bit-exact** (`Patch 0094`) |
| **1M-Context VRAM Saved (`Patch 0095`)** | `186.7 GiB` (`int4` KV) | **`182.3 GiB` (`-4.48 GiB` freed, `7.86 GiB` free!)** | **-4.48 GiB** | `135k` Needle PASS (`7,573 tok/s` PF) |
| **PCIe Gen5 GPU-to-GPU Bandwidth** | `~45 GB/s` (NCCL) | **`114.4 GB/s` bidir (92.3% PCIe Gen5 SOL)** | **2.54×** | **100% bit-exact** (`Patch 0090`) |
| **Quality & Long Context** | Math `90%`, Code `100%` | **Math `90%` (9/10) · Code `100%` (5/5)** | Parity | **`135k` & `205.2k` Needles PASS** |

### Patch-by-Patch Climb (`Patches 0086–0095`)

1. **`Patch 0086` — Admit `sm_120`:** Enabled RTX PRO 6000 Blackwell (`sm_120`) alongside GB10 (`sm_121`) in Inkling-2-Small's native CUDA backend.
2. **`Patch 0087` — Fix Patch `0063` DSpark Q4 Out-of-Bounds Bug (100% bit-exact):** Patch `0063` quantized `l.o` and `l.down` to half-size INT4 (`q4`), but non-RoCE TP=2 `reduced()` still launched the FP8 kernel on those buffers, reading 2× past the allocation end (`CUDA_ERROR_ILLEGAL_ADDRESS` on discrete GDDR7). Added dedicated FP32-output INT4 kernels (`tf_ink2s_q4_tcf_m1`/`m2`, **0 B stack / 0 B register spills** across `sm_80..sm_121`).
3. **`Patch 0088` — `TF_KPROF` Per-Kernel CUDA Event Profiler:** Lightweight kernel-by-kernel GPU microsecond timing profiler used to guide every single optimization below (zero guesses, only hardware receipts).
4. **`Patch 0089` — Lift `mix_cl_rows 12 → 32` on `>=96`-SM GPUs (100% bit-exact):** Eliminated a 3× latency cliff (`17.4 → 53.5 µs`) in the attention-residual mix kernel on 188-SM `sm_120` cards while keeping GB10 at `12` → **`+11.2%` `C3`**, **`+1.7%` `DEC_GEO`**.
5. **`Patch 0090` — Zero-NCCL Direct PCIe Gen5 CUDA IPC P2P (`TF_P2P=1`, 100% bit-exact):** Replaced NCCL on single-host 2-GPU workstations with direct GPU-to-GPU BAR1 memory writes (`cuIpcOpenMemHandle`) and a graph-capture-safe spin flag, using a fixed `rank0 + rank1` FP32 addition order so both GPUs stay bit-identical → **`114.4 GB/s` bidirectional (92% PCIe Gen5 hardware ceiling)**, `13.6 µs/call` decode, **`+4.85%` A-B-B-A `DEC_GEO`**, **`+5.7%` prefill** vs 8-channel NCCL.
6. **48-Layer `shared_gu_in` Re-Quant (`post_ldlq_sv`):** Ensuring all 48 layers share byte-identical input Hadamard rotations (`suh`) between `gate` and `up` unlocked Blackwell `sm_120a` MXFP8 prompt kernels and direct BF16 fused down-projection into P2P → **`PF32k 5,931 → 8,028 tok/s` (`+35.4%`)**, `-7.0%` Layer 1 weight rounding error.
7. **`Patch 0091` + `EXP-030` (`RENORM=0`) — Batch-Aware Free-Ride-MoE (`TF_INKLING2_FREE_RIDE=1`, opt-in, default `0` bit-exact):**
   - During speculative verification (`rows >= 2`), `tf_ink2_free_ride` (`~6.7 µs/layer`, **0 B stack / 0 B spills**) keeps every "free-rider" expert already loaded for another token in the batch (`cnt[e] >= 2`, zero extra memory bandwidth) and prunes only low-mass singleton tail experts (`cnt[e] == 1`, rank `>= k_min`, cumulative mass `>= p_core`).
   - **The 3-line `EXP-030` breakthrough (`RENORM=0`):** Re-scaling surviving weights back up to 100% caused a `128k` Needle failure and dropped Code accuracy to `80%` at `k2/p75`. Turning re-scaling **OFF** (`RENORM=0`, inspired by decoupled `k1/k2` & RScale prior art) immediately rescued `k2/p75` to **Math `90%` / Code `100%` (5/5) / True `135k` Needle PASS (`128.9 tok/s`)** while pushing strict A-B-B-A **`DEC_GEO 243.40 → 259.65 (+6.68%, peak 267.1)`**, **`C3 406.4 (peak 414.6)`**, and **`eval 3× 359.3 tok/s`**!
8. **`Patch 0092` — Hardware DMA Copy Engine P2P Prefill (`TF_P2P_DMA=1`, 100% bit-exact):** Offloaded prefill GPU-to-GPU transfers to the dedicated PCIe Hardware DMA Copy Engine (`cuMemcpyDtoDAsync_v2`) on unused IPC slots 2–3, overlapped with boundary `mixPre` work → cut prefill P2P time **13.6× (`609 → 44.8 ms`)**, **`+2.4%–2.7%` A-B-B-A prefill** (`PF16k 8,758` peak, `0` extra VRAM, **0 B spills**).
9. **`Patch 0093` — Static MXFP8 Dense Weight Cache (`TF_INKLING2_MXFP8_CACHE=1`, 100% bit-exact):** Pre-converted all 48 layers' static Q8 dense weights (`q`, `r`, `gate`, `o`; `2.04 GiB/GPU`) to MXFP8 once at startup, eliminating **1,156 redundant `tf_ink2_q8_to_mxfp8` conversions (`126.14 ms` = `5.3%` of 32k prefill)** right on the 300 W power ceiling → **`+1.08%–1.52%` A-B-B-A across `16k–128k`** (`PF32k 8,475`, `PF64k 8,074`, `eval PF16k 8,269`, **0 CUDA kernel changes**).
10. **`Patch 0094` (`EXP-031`) — `JSON-DUAL-SAM16` Agentic & JSON Drafting (100% bit-exact):**
    - Solved the JSON-escape BPE tokenization split bug (originally surfaced by `@bebuu_ai` in vLLM) by lifting CUDA verify `window_rows 8 → 16` (`+2 MiB` VRAM, **0 CUDA changes**) and adding a lazy dual raw + JSON-escaped prompt suffix lookup index (`TF_INKLING2_JSON_COPY=1`), lifting 8-gram match rate from **`32.5% → 99.6%`**.
    - **Strict A-B-B-A (realistic 5k-token agentic suite, 9/9 bit-exact SHA-256 at `FREE_RIDE=0`):** `GEO_ALL 227.7 → 324.4 (+42.45%)`, **`GEO_JSON 243.7 → 368.0 (+51.02%, 525+ tok/s 1× bursts!)`** (vs stock `COPY_DRAFTS=1` `-0.4%`), **`code_refactor +69.15%`**, `edit_file_json +50.17%`, `write_file_json +51.82%`, `eval 1× 169.1 → 232.1 (+37.3%)`, `Math 90% / Code 100%`, `135k` Needle PASS.
11. **`Patch 0095-v2` (`EXP-009`) — 2.25-Bit Sink-Protected Page-0 Anchor-WHT Global KV (`TF_INKLING2_KV_ANCHOR2=1`, opt-in, default `0` bit-exact):**
    - Keeps the first 64 "attention sink" tokens (Page 0) plus a 128-token streaming tail in lossless 16-bit BF16, stores one shared 8-bit "page anchor" per 64-token page to subtract the common baseline, and packs the remaining rotated residuals into 2-bit Lloyd-Max codes (`~2.25 bits` per value — half the memory of 4-bit KV, **0 B stack / 0 B spills** across `sm_80..sm_121`).
    - **On `2× RTX PRO 6000 sm_120` (1M ctx):** Freed **`-4.48 GiB` VRAM** (`7.86 GiB` free across both GPUs), hit **NEW ALL-TIME PREFILL RECORDS** (`PF16k 8,605`, `PF32k 8,660`, `PF64k 8,273`, `eval PF16k 8,375`), **`135k` Needle PASS at `7,573 tok/s`**, **`Math 90% / Code 100%`**, `Tok/Solve 518.4`.

---

## 3. Cluster #2: 2× NVIDIA DGX Spark (`sm_121`, GB10, `2.55 bpw`, `200G RoCE`)

Because GB10 has **273 GB/s LPDDR5X** memory bandwidth per node (roughly `1/6th` of RTX PRO 6000's GDDR7), every single byte cut from MoE weights, static dense conversions, prompt copies, and global KV cache compounds dramatically — culminating in **doubling context from `262K → 512K` AND breaking `100+ tok/s` on 594B Inkling-2-Small!**

### Complete 4-Round Progression on 2× DGX Sparks (`2.55 bpw`)

| Round & Stack on 2× DGX Sparks (`sm_121`) | Context | `DEC_GEO` | `C1` | `C2` | `C3` | `S1 / S2` | `PF32k` | Math / Code | Tok/Solve | Needles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline** (`FREE_RIDE=0`, stock planner) | `262K` | `49.9` | `62.0` | `45.5` | `66.2` | `35.5 / 46.8` | `~2,365` | `90% / 100%` | `480.9` | `78.5k` PASS |
| **R1:** `EXP-030` (`k2/p75 R0`) + Calibrated Planner (`GRANT=1`) | `262K` | `61.9` (`eval 72.9`) | `63.2` (eval 1×) | `—` | `84.1` (eval 3×) | `43.2 / 61.5` | `2,403` (16k) | `90% / 100%` | `496.9` | `78.5k` PASS |
| **R2:** `+ 0093` MXFP8 Cache + `DSWAP/L2` (unlocked by `EXP-030`!) | `262K` | `65.5` (+31.4%) | `70.6` | `78.2` | `72.3` | `47.2 / 64.0` | `2,436` (16k) | `90% / 100%` | `498.5` | `78.5k` PASS (`2,321`) |
| **R3:** `+ 0094` `JSON-DUAL-SAM16` (100% bit-exact, 8/8 SHA) | `262K` | `65.0` | **JSON `106.4` (+47.9%)** | **Refactor `106.4` (+58.5%)** | `GEO_ALL 94.1` (+37.4%) | — | `2,346` (16k) | `90% / 100%` | `486.9` | `78.5k` PASS |
| **R4B CHAMPION:** `+ 0095-v2` Causality-Fixed 2.25b Anchor2 KV | **`512K` (2×!)** | **`72.7` (+45.8%!)** | **`76.3` (+23.1%)** | **`94.2` (+107.3%!)** | **`101.7` (+53.6% — 100+!)** | **`44.7 / 62.1`** | **`2,459.6`** | **`90% / 100%` (5/5)** | **`481.7`** | **`78.5k` & `135k` PASS!** |

### Key Sparks Overnight Highlights

- **Round 2 (`0093` MXFP8 Cache + `L2_STAGE` / `L2_PREFETCH` / `EXL3_DEC_SWAP`):** On stock unpruned MoE, L2 prefetch/staging had regressed; once `EXP-030` shrank the active MoE working set by ~40%, `EXL3_DEC_SWAP=1` + `L2_STAGE=1` + `L2_PREFETCH=1` + `0093` MXFP8 Cache stacked cleanly (`DEC_GEO 61.70 → 65.5`, `S1 47.2` `+33.1%`, `S2 64.0` `+36.8%`, `PF16k +4.0%`, `100%` bit-exact vs `EXP-030` SHA).
- **Round 3 (`Patch 0094` `JSON-DUAL-SAM16` on `sm_121`):** Strict A-B-B-A on the agentic suite delivered **`GEO_JSON 71.95 → 106.40 tok/s (+47.9%, peak 109.8)`**, **`code_refactor 67.10 → 106.35 tok/s (+58.5%, peak 109.2)`**, **`GEO_ALL 68.50 → 94.10 (+37.4%)`**, with **8/8 bit-exact SHA-256** and zero regression on non-copy decode (`64.90 → 65.00`).
- **Round 4 → 4B (`Patch 0095-v2` 512K Context + Speculative Causality Fix):**
  - **2× context for essentially free:** `262K` `int4` used `101.845 GiB/Spark` → `262K` `ANCHOR2` dropped to `101.297 GiB` (`-0.548 GiB/Spark`) → **`512K` (`524,288` ctx) `ANCHOR2` uses `102.142 GiB` (`+0.297 GiB` total for 2× context!)**.
  - **The critical bug we caught and fixed (`v1 → v2`):** Round 4 (`v1`) hit `DEC_GEO 68.4` and passed `135k` Needle, but dropped Code to `80%` (Code 05/5 hit the token cap). Root-causing it exposed a subtle **speculative-decode causality leak** in `attention.cu` when a drafted batch straddled a 64-token page boundary. Fixing the tail mirror in `tf_ink2_pack_anchor2`, pre-writing committed pages in `tf_ink2_prep_conv2`, and clamping `full_end = s.p0 & ~63` in `tf_ink2_attn_db2` restored **100% bit-exactness across cached vs. uncached runs (`draft=False` SHA `c8e258e00164`)**, restored **`Code 100% (5/5)`** (`Tok/Solve 481.7`), jumped **`DEC_GEO 68.4 → 72.7 (+45.8% vs stock)`**, broke **`C3 = 101.7 tok/s`**, and ran **`135k`-depth cached decode at `~35+ tok/s` pure decode (`23.8 tok/s` end-to-end including uncached tail)!**

---

## 4. Honest Kills & Overnight Scientific Verdicts (What Did NOT Win — and Why)

Publishing negative and nuanced results is just as valuable as publishing records. Every hypothesis below was held to strict pre-registered gates:

| Experiment | What We Tested | Verified Result | Plain-English Engineering Verdict |
|---|---|---|---|
| **`EXP-009 Gate-1b`** (Pre-Kernel Proof) | Keeping Page-0 attention sinks (`0..63`) in BF16 + 64-tok FP8 Page-Anchor + 2-bit Lloyd-Max rotated residuals on `Inkling-2-Mini` | **DECISIVE PASS:** **`6/6` Needles**, `KL = 0.00730` (**`-57.1%`** lower next-word drift than vanilla 2-bit `0.01702`, **`-38.6%`** lower than vanilla 2-bit + Sink64) | Directly graduated into **`Patch 0095`**, freeing `4.48 GiB` on `sm_120` and doubling `2× DGX Sparks` to **`512K` context**. |
| **`EXP-042` Zero-Shot Prefill MoE-Skip** | Skipping `30%–40%` of middle-layer (`L6..L17`) prefill MoE FFN tokens using attention-delta norm or router energy while keeping 100% Attention + KV writes intact | **CLEAN KILL on heuristics:** At 30% skip, `attn_delta` (`KL 0.0564`) and `router_energy` (`KL 0.0500`, missed 1 needle) failed to beat random skip (`KL 0.0506`). **Oracle silver lining:** true `||MLP(x)||_2` oracle **passed** (`KL 0.0189` at 30%, `-62.6%` vs random, `6/6` Needles; `KL 0.0298` at 40%, `6/6` Needles). | Redundancy genuinely exists in middle-layer prefill FFNs, **but** zero-shot heuristics cannot spot it — unlocking it will require a tiny learned `||MLP(x)||_2` magnitude predictor. |
| **`EXP-034` Real `exllamav3` 24-Layer Proof** | Full 24-layer `Inkling-2-Mini` build using the real `exllamav3` (`mcg`) quantizer comparing Two-Piece Residual EXL3 vs. Single-Piece sensitivity-weighted EXL3 at `2.25–2.50 bpw` | Two-piece `exp034_2.25_top2` cut KL **`-25.4%`** (`0.0523 → 0.0390`, `Code 4/4`, `6/6` Needles) for `+3.1%` decode bytes. **HOWEVER**, single-piece `exllamav3` beat it at the same stored budget: `single_2.25_hot25` (`KL 0.0330`, **18% lower**) and `single_2.50_hot50` (`KL 0.0238`, **62% lower** than `exp034_2.50_top2`'s `0.0386`)! | Saved a 5-hour 594B re-quant: layer-wise single-piece EXL3 preserves `100%` TensorFold MXFP8 `promptable()` with lower drift and zero custom kernels. Keep `EXP-034` specifically for VRAM-starved `<= 2.25 bpw` regimes locked to a uniform `2.00b` base. |
| **`EXP-043` Surgical `2.15 → 2.22 bpw` Upgrade** | Investing Patch 0095's freed `4.48 GiB` VRAM into upgrading the 9 highest-sensitivity `down_proj` layers (`[12,17..22,28,45]`) from 2-bit → 3-bit (`+4.27 GiB` disk, built in `27.6 min`) | Cut layer rounding error **`4.04×–4.44×`** on upgraded layers, preserved `48/48` `shared_gu_in` + `promptable`, passed `135k` Needle (`7,412 tok/s`) & `90%/100%` eval — **BUT** dipped `17/20 → 16/20` on the 20-task hard suite and cost **`-4.5%` decode** (`DEC_GEO 255.7 → 244.2`) | Proves our `2.15 bpw shared_gu_in` allocation is **already at the optimal quality/speed sweet spot** on `192 GiB` VRAM — keeping the freed `4.48 GiB` as clean KV/cache headroom wins! |
| **`EXP-032A` Draft Temperature Scaling** (`arXiv:2611.33111`) | Scaling drafter temperature (`T_d = 0.55..1.20`) to boost sampled decode (`S1`/`S2`) | **`T_d = 1.00` strictly won** (`39.56%` accept, `S1=150.7`, `S2=235.3`); both sharper (`-5.6%..-13.5%`) and flatter (`-5.7%..-8.0%`) regressed | Under TensorFold Patch `0079`'s **seed-coupled Gumbel-max racing** (shared random noise), `T_d = 1.00` is the unique variance-matched optimum. |
| **`EXP-029` P2P-Shadow L2 Prefetch** | Using idle warps during the `13–18 µs` PCIe P2P wait to pre-load next-layer weights into L2 | Standalone microbench won **`-18.2%` (`-4.93 µs`)**, **100% bit-exact**, yet full E2E A-B-B-A **regressed `-0.74%` GEO (`C3 -1.6%`)** | On a **300.00 W power-capped** GPU, speculative L2 prefetches burned power budget and **evicted hot shared MoE weights** already sitting in L2. |
| **`EXP-025` FITQ 3-Bit Unpack on `sm_120`** (`Morrowmake/fitq`) | Comparing FITQ's `0.97 ops/wt` unpack vs. EXL3's `5.26 ops/wt` Hadamard unpack at identical 3.0 bpw GDDR7 traffic | Won **`1.24×`** at `M=1` SIMT (`104 vs 129 µs`), shrunk to **`1.043×`** at `M=4..16` and **`1.020–1.022×`** at `M=32..64` on Blackwell FP8 Tensor Cores | Once batching reaches `M >= 4..32`, Blackwell Tensor Cores hide EXL3's extra unpack math almost completely (`1.02×` delta), leaving EXL3's accuracy advantage decisive. |
| **`EXP-026` UBTree Speculative Branching** (`arXiv:2609.39972`) | Replacing an 8-token draft chain with a 12–14 node branching tree on `Inkling-2-Mini` (`T=0.7`) | Accepted tokens grew **`1.161×`** (missed `>=1.25×` gate) while unique loaded MoE experts grew **`+20.8%`** → **net `-1.74%` BW-modeled speedup** | On 128–384 expert MoEs, sibling branches only share `51.3%` of experts — extra tree nodes trigger too many extra weight loads. |
| **`EXP-037` GEAR-RACE-C3-MERGE** | 3 parallel streaming requests (`T=0.6`) with instant socket abort on first passing unit test (Code) or 2-of-3 consensus (Math) | **1.22× faster**, **`-41.7%` fewer tokens**, **1.29× higher solved/sec** vs naive Best-of-3 (`85%` early cancels, `17/20`), **but** fast `C1` greedy solved `17/20` in `43.6s` vs `79.9s` | Huge win over naive Best-of-N — best used **router-gated for hard/uncertain tasks**, not unconditionally over fast single-stream greedy. |
| **Earlier Clean Kills (`EXP-005`, `006`, `008`, `011`, `012`, `013`, `032-DOWN-BAND`, `033`, `034-FRFUSE`)** | Krylov/Anderson extra looping, Cross-Expert SVD basis, 1b/2b sparse KV radar, Pass-1 Spec-Shear, Loop-Delta MoE/KV reuse, `DOWN_BAND`, P2P reg-cache + `vec4` router, fused `free_ride_plan` & `rowdot3` | All failed pre-registered accuracy or E2E A-B-B-A gates and were cleanly reverted (zero dead code left in the patch stack!) | MoE experts are nearly orthogonal (`r=1` `<1%` variance); global attention layers are diffuse; 32k prefill is pinned at `300.00 W`; CUDA Graphs + PDL already hide 1-CTA launches. |

---

## 5. Credits & Attribution

- **`@MiaAI_lab` (`MiaAI-Lab`):** Open Blackwell & DGX Spark Inkling-2 serving recipes, `exl3-fast-quant`, and v1.0–v1.2 patch stacks.
- **`@ashhart` / `@ashxhart` (`ashhart/TensorFold`):** Native Zig + CUDA inference engine and bit-exact verification discipline.
- **`@bebuu_ai`:** Identified the JSON-escape BPE tokenization split bug that inspired `Patch 0094` (`EXP-031`).
- **Thinking Machines Lab:** Open Apache-2.0 `Inkling-2-Mini` and `Inkling-2-Small` weights.
- **Equitz & Cover (1991), `@Memoirs`, `@arnaudmercier`, `@Morrowmake`, Liang et al., Hoonki Lee et al., and all cited researchers** (full table in `CREDITS.md`).
