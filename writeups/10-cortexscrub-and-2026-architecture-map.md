# CortexScrub, PivotCheck & The Universal Late-2026 Local AI Architecture Map

## The Short Version (Plain English)

Making local models faster is only half the game — making them **smarter without wasting 5x the tokens** is just as big. In Waves 7–9 we tested four inference-time intelligence ideas (`EXP-064..066` + `EXP-067/068`), caught a subtle sliding-window memory bug before writing production code, built a working Python proof, and mapped how all five major open-weight families are converging in late 2026.

### 1. `CortexScrub` (`EXP-065`): Erasing Dead-End Mistakes Without Losing Good Memory
When a model spends 2,000 tokens chasing a wrong math path or buggy code patch, those wrong steps stay stuck in its KV cache (on `Inkling-2-Small`) or smear its fixed-size recurrent state (on `Qwen4-35B-A3B`).

We built an executable proof in [scripts/exp065_cortexscrub_and_pivotcheck.py](../scripts/exp065_cortexscrub_and_pivotcheck.py) (`--self-test` passes in `0.07 s`):
- **On `Qwen4-35B-A3B` (30 Gated DeltaNet layers):** A 2,000-token poisoned branch crashed early anchor recall from **`0.9995` down to `-0.1020`**. Snapshotting the DeltaNet state (`30 MiB/ckpt`, `240 MiB` for an 8-checkpoint ring buffer) and rewinding + injecting a 20-token `"Keep / Failed because"` summary restored pre-branch recall to **`0.9994`** (`max_abs_diff == 0.0`) in `< 0.04 ms`.
- **Critical SWA-1024 Bug Caught on `Inkling-2-Small`:** `Inkling-2-Small` has **40 sliding-window (`W=1024`) layers** plus 8 global layers. Our proof demonstrated that after a 2,000-token dead end, simply unmapping the 8 global KV layers leaves **`0/500`** valid pre-branch tokens in the 40 sliding-window layers (`100%` overwritten!). **Exact fix:** snapshot the `40 MiB` INT4 SWA-1024 ring buffer to system DDR5 (`0 GiB` VRAM, `0.70 ms` PCIe5 restore) alongside O(1) Global KV block excision — restoring **`500/500`** tokens bit-identically (`max_abs_diff == 0.0`) while freeing `31–62 MiB` of global KV!

### 2. `PivotCheck` (`EXP-066`) & `ByteFork` (`EXP-064`)
- **`PivotCheck` (`EXP-066`):** Since Dec 1 research (`arXiv:2612.02436`) refuted naive `"Wait"` budget forcing, `PivotCheck` finishes one answer, picks the single highest-uncertainty reasoning-step boundary (filtering out trivial formatting tokens like `"Therefore,"`), forks 2 counterfactual continuations from that midpoint (sharing `EXP-065`'s checkpoint), and breaks ties by testing both the candidate answer AND its logical opposite (`S(ans)` vs `not S(ans)`) to defeat confirmation bias. Triggering only on the 45% uncertain traces costs just **`1.30x`** average wall-clock on live `2x RTX PRO 6000` (vs `1.85x` Parallel BoN-3).
- **`ByteFork` (`EXP-064`, Dual-Rig Mode B Only):** Killed co-residency on `2x PRO 6000` (would OOM `182.7 + 18.8 > 192 GiB`), keeping **Mode B** (`Inkling-2-Small` on `2x PRO 6000` + `Qwen4-35B` Q4 on `2x DGX Spark`): breaks genuine 2-bit tie flips ONLY on the `2.5%` uncertain fork tokens via UTF-8 byte-prefix alignment (`+4.1%` overhead on `1x Sampled`, `+7.8%` on `1x Code`, `0 GB` extra PRO 6000 VRAM).

### 3. Fixing `DFlash2` / `DFly2` Speculative Drafting (`EXP-067`) & The 2026 Convergence Map
Across **`Inkling-2`**, **`Qwen4`**, **`DeepSeek-V4.1`**, **`GLM-5.3/5.4`**, and **`MiniMax M3/M4`**, every frontier open-weight family is converging on the same 5 primitives:
1. **Hybrid Constant-State (`GDN`/`KDA`/`SWA`) + Block-Sparse Indexed Global Attention (1M ctx)**
2. **Host/NVMe-Offloaded Conditional Memory (`Engram` / `PLE`)**
3. **Ultra-Fine-Grained MoE (`128–896` experts) + Native Mixed FP4/FP8 Tail Layers**
4. **Multi-Stream / Block-AttnRes Residual Highways** (+ selective core looping on `Inkling-2-Mini` & `GLM-5.4`)
5. **Parallel Block-Diffusion / Target-KV-Sharing Drafters (`DSpark`, `DFlash2`, `DFly2`, `MTP`)**

**Immediate Day-0 Fix (`EXP-067`):** SGLang's `Qwen4-35B-A3B-Dflash2` hits `435.7 tok/s` (PRO 6000) / `104.1 tok/s` (Spark), **but forces the target model off NVFP4 KV back to BF16!** Decoupling target KV (`nvfp4`/`SealKV`, `4.4–8 GiB` @ 1M) from draft KV (`fp8`/`bf16`, `<1 GiB` for 5 tiny layers) + applying `@winjw7`'s `attn_mix.cur` HC-tap fix (`18% -> 55–73%` accept) + piping drafts into `EXP-047` Live-Router Trim unlocks full-speed 1M-context speculative serving cleanly.

---

## Runnable Scripts & Blueprints

- `CortexScrub` & `PivotCheck` prototype (`--self-test` `exit 0`): [scripts/exp065_cortexscrub_and_pivotcheck.py](../scripts/exp065_cortexscrub_and_pivotcheck.py)
- `EXP-058` Dual-Rig Async Prefetcher (`--self-test` `exit 0`): [scripts/exp058_spark_async_prefetch_daemon.py](../scripts/exp058_spark_async_prefetch_daemon.py)
- `EXP-055` Pre-Layer-0 JSON FSM Pruner (`--self-test` `exit 0`): [scripts/exp055_prelayer0_fsm_pruner.py](../scripts/exp055_prelayer0_fsm_pruner.py)
- Master 68-Experiment Ledger & PR Blueprints: [recipes/pr-blueprints-and-master-roadmap.md](../recipes/pr-blueprints-and-master-roadmap.md)
