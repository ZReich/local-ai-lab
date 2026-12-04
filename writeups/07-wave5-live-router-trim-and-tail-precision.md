# Wave-5 Frontier Inventions: Live-Router Speculative Trimming, Surgical Tail Precision & Two Honest Kills

## The Short Version (Plain English)

Once you squeeze out the obvious single-GPU kernel wins on a 594-billion-parameter MoE (`Inkling-2-Small`), you have to look at deeper physics: how speculative draft words wake up too many experts, which 8 layers actually carry the model's precision sensitivity, how a 300 W power cap behaves during mixed workloads, and which ideas look clever on paper but die the second you check the cache math.

In Wave 5, we audited 12 brand-new ideas across `Inkling-2-Small` (48 physical layers, 384 experts, native NVFP4 on layers 0-39 and MXFP8 on layers 40-47), `Inkling-2-Mini` (3-loop MoE), and `Qwen4-35B-A3B`. After running independent red-team verification, dual-hardware physics, and a 2,000-round Monte Carlo simulation, **four ideas stood out cleanly for `Inkling-2-Small`**, and **two popular ideas got killed on the spot**.

### 1. Live-Router Causal MoE Trim (`EXP-047`) — 100% Bit-Exact Lossless Speedup
When speculative decoding checks 7 to 16 guessed words at once on a 384-expert MoE, the shaky tail guesses drag in dozens of extra specialist weights from VRAM and slow down the whole batch.

Instead of guessing offline which experts will fire, we check the model's own tiny live router at layers 6, 12, and 18 and **causally drop low-odds tail drafts** whenever their extra specialist memory cost outweighs their remaining odds of being accepted. Because attention is causal, dropping tail guesses never changes a single earlier word — the output stays **100% bit-exact lossless**.

In our 2,000-round Monte Carlo simulation on `384E` top-8 routing:
- **16-token suffix drafts (`EXP-031`):** Unique experts dropped from `82.9` to `44.8` per layer, boosting **true net speed by `+43.3%` on `2x RTX PRO 6000`** (`319.6 -> 458.0 tok/s`) and **`+53.0%` on `2x DGX Spark`** (`46.4 -> 71.0 tok/s`).
- **7-token `DSpark` drafts:** True net speed jumped **`+17.2%` on `2x PRO 6000`** and **`+23.2%` on `2x Spark`**.
- **Important Trap We Caught:** Trimming too aggressively (`theta = 0.60`) makes the verify kernel look `1.62x` faster while cutting accepted tokens in half, dragging **actual end-to-end speed negative (`-13.1%`)**. You *must* gate by dynamic remaining suffix value, not a fixed cutoff.

### 2. Upgrading Only the 8 Most Sensitive Output Layers (`EXP-044` + `EXP-048`)
`Inkling-2-Small` was trained natively with 4-bit precision on layers 0-39 and **8-bit precision on its final 8 layers (`L40-47`)**. Trying to uniformly bump all 48 layers from `2.15` to `2.45` bits eats `178.4 GiB` and runs out of VRAM at 2 concurrent streams.

Spending freed KV memory **surgically on just `L40-47` (`2.75 to 3.00 bpw`)** keeps `20 to 23 GiB` free for 1M-token contexts while costing only **`+1.2% to +1.7%`** in decode latency. We also tested streaming a full `+2.0 bpw` residual patch for `L40-47` from system DDR5 (`EXP-048`): our real `43.51 GB/s` DDR5 silicon log proved streaming *all* 8 experts stalls badly (`-26%` to `-66%`), so on `2x RTX PRO 6000` only in-VRAM surgical precision (`EXP-044`) or sparse Top-2 streaming (`EXP-048` Mode A2) makes sense — while `2x DGX Spark` (`256 GB` unified memory) fits the full `4.15 bpw` tail natively with zero PCIe traffic.

### 3. Near-Free Concurrent Decode During Long Prompts (`EXP-046`) + Fast 1M Context (`EXP-053`)
- **Piggybacking Decode onto Prefill (`EXP-046`):** Reading a 128-token prompt chunk already wakes up ~275 of 384 experts per layer. Slipping a live single-user decode token into that exact same batch adds only **`+0.84 to +1.05` extra experts per layer** (87% to 90% cheaper than running decode alone), saving `8.79 ms/tok` on `2x Spark` and giving near-free concurrent chat during big codebase reads! Replacing busy-spin P2P waits (`~200 W`) with measured `21.6 W` zero-spin waits also frees thermal headroom under the 300 W cap (`+4.4% to +7.2%` compute clock recovery).
- **RoPE-Safe Sparse Index for 1M Context (`EXP-053`):** Borrowing Qwen4's sparse indexer idea with Quest-style FP8 Min/Max envelopes on `Inkling-2-Small`'s 8 global layers cuts 1M-context global KV traffic by **8.3x to 52x** (saving `9 to 24 ms/tok` on `2x DGX Spark`) for minimal metadata overhead.

### 4. Two Ideas We Killed Honestly on Physics
- **Pinning Hot Experts in Blackwell's 128 MB L2 Cache (`EXP-045`, HARD KILL):** On a 594B model across 2 GPUs, a single expert is `4.28 MB`, so one token streams **`1,643.5 MB` (`12.84x` the entire L2 cache)** and evicts everything before reuse. Even dedicating 100% of L2 caps hit rate at **`4.37%`**. Dead on sight.
- **Using Loop 1 to Speculatively Draft Loop 3 on Sparse MoE (`EXP-043`, HARD KILL):** First, `Inkling-2-Small` is 48 distinct layers (not looped). Second, even on looped `Inkling-2-Mini`, verifying 3 draft words wakes up `20.2` experts per layer (`2.53x` bandwidth), breaking the dense-model speedup claims (`0.98x` slowdown under diagonal WaveFront decoding).

---

## Repro Scripts & Raw Logs

- Dual-hardware unified physics: [scripts/physics/wave5_unified_physics.py](../scripts/physics/wave5_unified_physics.py)
- 2,000-round `EXP-047` Monte Carlo + 4,096-step `EXP-050` GDN simulation: [scripts/physics/wave5_cpu_simulations.py](../scripts/physics/wave5_cpu_simulations.py)
- Verbatim combined output log: [results/wave5_physics_and_sims.txt](../results/wave5_physics_and_sims.txt)
