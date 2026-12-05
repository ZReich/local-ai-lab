# Readable X Posts & Threads (`@Drain29`)

> Plain-English, hardware-first posts ready for review on `github.com/ZReich/local-ai-lab`. Every technical concept is explained in everyday language, every number comes from mirrored A-B-B-A runs, and every external idea is explicitly credited.

---

## Post 1 — Full `1,048,576` (`1M`) Context on **2× NVIDIA DGX Sparks** (`4.0×` Stock!) + `6/6` Needles PASS & `114.8 tok/s` Peak

### Main Post (Thread Opener)
We just ran **594-billion-parameter Inkling-2-Small** at **full `1,048,576` (`1M`) context (`4.0×` stock!)** on **2× NVIDIA DGX Sparks** — passing **ALL `6/6` Needle-in-a-Haystack tests all the way to `981,321` tokens** with `4.98 GiB` of free RAM to spare!

And it didn't just fit — it flew:
- **`104.1 tok/s` avg / `114.8 tok/s` peak** 3-stream code (`+73%` peak vs stock `66.2`!)
- **`111.4–113.2 tok/s`** JSON tool calls (**`+57.2%`**) & **`113.0 tok/s`** Zig code diffs (**`+57.8%`**, lossless!)
- **`2,903 tok/s`** prompt prefill (**`eval 2,929`**, **`+25.7%`** vs stock `2,330`)
- **`Math 90% (9/10)` · `Code 100% (5/5)`** (`Tok/Solve 462.9`)

Built on `@ashhart`'s TensorFold + `@MiaAI_lab`'s open Spark recipe. Here's how we did it in plain English 🧵👇

### Reply 2 (How `Patches 0095-v2`, `0098`, `0099` & `0100` Stacked on Sparks)
Four clean patches unlocked `1M` context AND record speed at the same time (all **0 register spills** across `sm_80..sm_121`):
1. **2.25-Bit Sink-Protected Anchor KV (`Patch 0095-v2`):** Long conversations eat memory storing past tokens ("KV cache"). Keeping the first 64 "compass-needle" sink tokens + 128-token tail in lossless 16-bit BF16, storing one 8-bit page anchor per 64 tokens, and packing rotated leftovers into 2-bit codes cut global KV memory in half — unlocking **`4×` context (`262K → 1M`)** with **0 quality loss**!
2. **Coalesced RoCE Prefill Compression (`Patch 0100`):** Across the 200 GbE link between the two Sparks, prefill communication was the #1 bottleneck (`18.9%`). Compressing interior layers to rotated 4-bit codes (`3.56×` less wire data), global attention to 8-bit FP8, and keeping layers 0 & 47 exact 16-bit jumped prefill **`+25.7%`** (`PF16k 2,903`, `PF32k 2,901–2,924`, `PF64k 2,827–2,873`)!
3. **`sm_121a` 128-Col EXL3 `down_proj` (`Patch 0099`):** Custom 4-warp L2-cached decode kernel tuned for GB10's 20 SMs (`C1 80.0–82.4`, `C3 104.1 / 114.8 pk`, `DEC_GEO 72.2–72.7`, `+45.8%`).
4. **Lossless `JSON-DUAL-SAM16` + `DIFF-MIRROR` (`Patches 0094 + 0098`):** Pure-CPU drafters for JSON strings (fixing `@bebuu_ai`'s escape-split bug) and unified code diffs (`GEO_JSON 111.4–113.2`, `diff_patch 102.9`, `diff_patch_zig 113.0`, **100% lossless**!).

### Reply 3 (Every Single `1M` Needle Receipt on 2× DGX Sparks)
All **6/6** uncached Needle-in-a-Haystack tests passed verbatim on the live `1M` `spark-r11` stack:
- **`78.5k`:** PASS in **`28.39s`** (`2,764 tok/s`)
- **`135k`:** PASS in **`52.65s`** (`2,562 tok/s`)
- **`262k`:** PASS in **`118.70s`** (`2,208 tok/s`)
- **`350k`:** PASS in **`168.40s`** (`2,080 tok/s`)
- **`512K` (`511,135` tok):** PASS in **`280.05s`** (`1,825 tok/s`)
- **`~1M` (`981,321` tok):** PASS in **`763.82s`** (`1,285 tok/s`, min `MemAvailable = 4.98 GiB`!)

All 15 patches (`0086–0100`) & receipts: `github.com/ZReich/local-ai-lab`

---

## Post 2 — **2× RTX PRO 6000 (`300 W` Cap):** `9,811 tok/s` Prefill, `422.5 tok/s` Code, `372.5 tok/s` Zig Diffs & `35.7 tok/s` Decode **AT `~1M` Context!**

### Main Post (Thread Opener)
Our **2× RTX PRO 6000 Blackwell Max-Q workstation** (strictly capped at **300.00 W per GPU**, `2.15 bpw`) just wrapped its end-of-climb sweep on **594B Inkling-2-Small** — and it is hitting numbers that feel unreal on a desktop:
- **Prefill:** **`9,758` (`PF16k`) · `9,760–9,792` (`PF32k`, peak `9,811+`!) · `9,368` (`PF64k`) · `8,505` (`PF128k`)**
- **Decode:** **`422.5 tok/s`** 3-stream code · **`384.9`** `GEO_JSON` (**`525–565 tok/s`** 1× bursts!) · **`372.5 tok/s`** Zig code diffs (**`+63.5%` lossless!**) · **`370.5–375.6`** 8-task `GEO_ALL`
- **True `512K` Needle (`511,611` tok, cold):** PASS in **`96.66s`** (`5,293 tok/s` PF, **`56.1 tok/s` decode AT `512K`!**)
- **True `~1M` Needle (`989,368` tok, cold):** PASS in **`296.00s`** (`3,343 tok/s` PF, **`35.7 tok/s` decode AT `~1M`!**)
- **Quality:** **`Math 90% (9/10)` · `Code 100% (5/5)` · `Hard-20 17/20 (85.0%)`**

Here's what actually moved the needle — and the 5 Wave-7 optimizations we honestly killed when we hit the `300 W` physics ceiling 🧵👇

### Reply 2 (The Plain-English Stack Behind `98/98`)
1. **Direct PCIe Gen5 GPU-to-GPU Highway + Hardware DMA (`Patches 0090 + 0092`, 100% bit-exact):** Replaced NCCL with direct BAR1 memory writes (`114.4 GB/s` = `92.3%` PCIe Gen5 ceiling) and dedicated DMA Copy Engines (cutting prefill GPU-to-GPU time **13.6×: `609 → 44.8 ms`**).
2. **Anchor-Protected Prefill Skip + Dual Free-Ride (`Patches 0096-v2 + 0097`):** Inkling-2-Small has 9 periodic "anchor" layers (Global Attention & Block-AttnRes) and 39 local sliding-window layers. Protecting the 9 anchor layers while pruning/skipping the 39 interior layers pushed prefill to **`9,811+ tok/s`** and `C3` to **`422.5 tok/s`** at `Hard-20 17/20`!
3. **Lossless `JSON-DUAL-SAM16` + `DIFF-MIRROR` (`Patches 0094 + 0098`):** Pure-CPU suffix & dual edit-cursor drafters (0 CUDA changes, 0 extra VRAM) lifted JSON tool calls **`+57.9%`** (`525–565 tok/s` bursts) and unified code diffs **`+49.7%`** (`338–346`, Zig **`372.5` `+63.5%`**) with **100% lossless verification**.
4. **2.25-Bit Sink-Protected Anchor KV (`Patch 0095-v2`):** Freed **`-4.48 GiB` VRAM** at `1M` context (`7.86 GiB` free!) while passing cold `512K` & `~1M` Needles.

### Reply 3 (Why We Stopped — Hitting the True `300.00 W` Wall)
In Wave 7 we wrote 5 deep CUDA optimizations targeting our #1 prefill & decode kernels — including eliminating runtime divisions, modulos, extra `cp.async` loops, and software `tanhf` inside `exl3_mxfp8.cu` (100% bit-exact!).

Result? **Flat on `300.00 W` silicon.** At `300 W`, the GPU is strictly **energy-per-token limited**, so extra ALU headroom just gets absorbed by power throttling. We also verified that `Patch 0099`'s 128-col kernel wins big on 20-SM DGX Spark (`sm_121`) but loses `-3.2%` on 188-SM RTX PRO 6000 (`sm_120`, where 64-col is the exact Pareto optimum).

We reverted every non-win cleanly — zero dead code left in the stack! Full report: `github.com/ZReich/local-ai-lab`

---

## Post 3 — `Patch 0094` + `Patch 0098`: Making Local Coding Agents Write JSON **+57%** Faster & Code Diffs **+63%** Faster — **100% Lossless!**

### Main Post (Thread Opener)
Most local AI speedups force a speed-vs-quality trade-off. These two pure-CPU drafters give **ZERO quality loss** (100% mathematically verified by the 594B model every step) and **ZERO extra CUDA code**:

- **2× RTX PRO 6000 (`300 W`):**
  - JSON tool calls: **`384.9 tok/s` geo (`525–565 tok/s` 1× bursts!)** (`Patch 0094`)
  - Unified code diffs: **`338–346 tok/s (+49.7%)`**, Zig diffs **`372.5 tok/s (+63.5%!)`** (`Patch 0098`)
  - 8-task Agentic `GEO_ALL`: **`370.5–375.6 tok/s`**
- **2× DGX Sparks (`1M` ctx!):**
  - JSON tool calls: **`111.4–113.2 tok/s (+57.2%!)`**
  - Unified code diffs: **`102.9 tok/s (+49.8%)`**, Zig diffs **`113.0 tok/s (+57.8%!)`**
  - 8-task Agentic `GEO_ALL`: **`108.3–110.1 tok/s`**

Here's why coding agents leave half their speed on the table — and how we fixed both blind spots 🧵👇

### Reply 2 (Blind Spot #1: JSON Escapes — Credit `@bebuu_ai`)
When a coding agent edits a file via a JSON tool call, your original code sits in the prompt as raw text, while the model's output wraps it in JSON — turning quotes into `\"` and newlines into `\n`.

That escaping slices words into totally different token IDs. Stock prompt-copy drafters go blind (`32.5%` match rate — actually `-0.4%` slower than OFF!).

**`Patch 0094` (`JSON-DUAL-SAM16`):** Builds a lightweight dual lookup index on the CPU (raw prompt + JSON-escaped twin) and widens the verify window from `8 → 16` tokens (`+2 MiB` VRAM) → match rate jumps **`32.5% → 99.6%`**, 100% bit-exact SHA-256!

### Reply 3 (Blind Spot #2: Unified Diffs & Code Edits)
Even with raw text, diff patches prefix lines with `' '` (context) or `'-'` (deleted) and skip around changed hunks, breaking plain suffix matchers.

**`Patch 0098` (`DIFF-MIRROR`):** Tracks a dual edit cursor directly inside TensorFold's CPU drafter (`0` CUDA changes, `0` VRAM), instantly proposing unchanged context and deleted lines for the 594B model to verify in parallel → **`+49.7%` to `+63.5%`** on BOTH `sm_120` and `sm_121`!

Both patches live now in `github.com/ZReich/local-ai-lab` (built on `@ashhart`'s TensorFold + `@MiaAI_lab`'s Inkling-2-Small stack).

---

## Post 4 — Open Lab Transparency: `ashhart/TensorFold#6089` **`READY to land`**, Self-Closing `#6088`, and Every Honest Kill

### Main Post (Thread Opener)
Half the value of an open hardware lab is killing bad ideas fast — and publishing the receipts right next to the records.

Quick upstream + open-science update from our **2× RTX PRO 6000** + **2× DGX Spark** lab (`github.com/ZReich/local-ai-lab`):
- **✅ Upstream win:** Our **`ashhart/TensorFold#6089`** PR (`tf_ink2_mix_rows` templated row cache, `0 B` spills across `sm_80..sm_121`) was just marked **`READY to land`** by Synthena / `@ashhart`!
- **🛑 Honest self-close:** We closed our own **`TensorFold#6088`** PR immediately after `tools/perf_receipt.py` measured **`-7.22%`** on `Qwen3.6-35B-A3B-NVFP4` (even though it was 100% bit-exact). No regressions merged!
- **🧪 Clean kills published in full:** Wave-7 300 W TDP roof tests (`EXL3-MXFP8-S4`, `GU-C32`, `GU-SK2`, `ROWDOT-VEC`, `MXFP8-KV`), `EXP-223` NOWAIT & `EXP-229` Router-Pow (both failed live 594B Hard-20 `17/20 → 16/20`), `EXP-043` `2.15 → 2.22 bpw` (`-4.5%` speed & `16/20`), and `EXP-034` real 24L `exllamav3` proof.

### Reply 2 (The Lesson That Paid Off Most)
Different Blackwell silicon wants different kernels — never assume a win on one chip transfers blindly:
- **20-SM DGX Spark (`sm_121`):** `128`-col EXL3 `down_proj` (`Patch 0099`) and Coalesced `LAPR-AR` RoCE compression (`Patch 0100`) are massive wins (`114.8` pk `C3`, `2,929` eval `PF16k`, **`1M` context `6/6` Needles**).
- **188-SM RTX PRO 6000 (`sm_120`, `300 W`):** `64`-col stays the exact Pareto optimum (`128`-col regressed `-3.2%`), while direct PCIe Gen5 P2P/DMA (`0090`/`0092`) + Dual-FR (`0097`) hit **`9,811+` `PF32k`**, **`422.5` `C3`**, and **`35.7 tok/s` decode AT `~1M` context**.

Massive credit to `@MiaAI_lab`, `@ashhart`, `@bebuu_ai`, Thinking Machines Lab, and everyone sharing real benchmarks. All **15 clean patches (`0086–0100`)**, dual-cluster report, and 200+ indexed receipts: `github.com/ZReich/local-ai-lab`
