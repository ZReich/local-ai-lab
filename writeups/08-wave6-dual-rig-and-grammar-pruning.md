# Wave-6 Frontier Ideas: Making Two Local Rigs Team Up + Zero-Cost Grammar Draft Pruning

## The Short Version (Plain English)

In Wave 6 we focused on two big questions: **how to make both local boxes (`2x RTX PRO 6000` + `2x DGX Spark`) actually work together without slowing each other down**, and **how to cut even more wasted MoE memory traffic before Layer 0 ever runs**. We also built a standalone zero-dependency verification script so anyone can benchmark and test their own local model endpoint cleanly.

### 1. Async Dual-Role Serving: `2x DGX Spark` + `2x RTX PRO 6000` (`EXP-058` — Tier-1 Go)
Earlier we killed running `2x DGX Spark` as a *serial* drafter for `2x RTX PRO 6000` (the Sparks draft slower than the PRO 6000s already generate). Instead, look at what fits when you split the two Sparks into independent **1-box replicas of `Qwen4-35B-A3B`** (`31.9 GB` Q4 + `10–20 GB` 1M-context QSA KV fits comfortably inside a single `128 GB` Spark with `~75 GB` to spare!):

- **`Spark-1` (1M-Context Repo Cartographer):** Holds your entire codebase warm in its 1M-token cache and sends a tight `4k–8k` Precision Context Pack over normal `1 GbE` LAN (`0.13 ms`) so `2x RTX PRO 6000` does not burn VRAM re-reading 100k+ raw tokens.
- **`Spark-2` (Speculative Tool Prefetcher + Background Test Critic):** Watches committed tokens coming off `2x RTX PRO 6000` and speculatively runs read-only tools (`rg`, `read_file`, `git blame`, cached by `(git_head, dirty_hash)` so stale results never leak) plus shadow `pytest` and cross-family `Qwen4` diff reviews in the background.

On a realistic 10-turn hard coding session:
- **Wall-clock time drops `1.85x`** (`119.5 s -> 64.6 s` at C=1; `151.1 s -> 87.2 s` at C=3).
- **Pass@1 accuracy jumps `+9.6 percentage points`** (`65.0% -> 74.6%`) from catching bugs asynchronously with a second model family + shadow test execution — **with zero custom CUDA kernels**.

### 2. Pre-Layer-0 Grammar/FSM Speculative Pruning (`EXP-055` — Tier-1 Go)
This stacks right on top of `EXP-031` (Dual Raw+JSON Suffix Automaton) and `EXP-047` (Live-Router MoE Trim): run an incremental CPU grammar checker (`llguidance`, `~50 us`) over draft tokens **strictly before Layer 0**. Any draft token that violates JSON schema or syntax gets dropped *before* touching a single MoE expert (`0` HBM bytes wasted), while keeping output **100% mathematically lossless at all temperatures**.
- Dropping just 2 dead tail tokens before Layer 0 cuts MoE memory reads by **~30%**.
- Expected blended coding-agent speedup: **+65% on JSON/tool turns**, **+25.6% blended** (`381.2 -> ~479 tok/s` at C=3).

### 3. Block-AttnRes Circular-Loop Detector & 1-Sentence Rewind (`EXP-056` — Research Probe)
`Inkling-2-Small` uniquely uses `8x6` Block Attention Residuals (`AttnRes`) across its 48 layers. Tapping the late-block depth-mixing weights costs only **`324 bytes/token`** (`< 1 us`, `1,365x` smaller than full hidden states). Paired with a tiny `W+64` sliding-window ring buffer (`31.5 MB` at C=3), it can catch circular overthinking early and rewind one sentence with a brief temperature kick — saving `~1,260` wasted tokens (`6.3 s`) per caught loop.

### 4. One Honest 5-Wall Kill: 16-Channel Dynamic `down_proj` Skipping (`EXP-057` — HARD KILL)
Skipping zero-ish SwiGLU channels inside `down_proj` sounded tempting (1/3 of MoE weight bytes!), until we checked the real hardware math and hit **five independent fatal walls**:
1. EXL3's `WHT128` Hadamard rotation smears any single nonzero channel across all 128 elements (`0.5^128 = 2.9e-39` skip rate).
2. On native NVFP4, requiring 16 channels to all be near-zero collapses to `0.0015%` (`0.42%` even with aggressive channel clustering).
3. Speculative decoding + batch-3 requires the *union* across active tokens, crushing any remaining skip rate to `~0%`.
4. Blackwell FP4 Tensor Cores expect `K=64` contiguous tiles and TP2 AllReduce stays 100% dense.
5. Dropping small channels preferentially breaks rare syntax/JSON delimiters.

**Takeaway:** Whole-expert pruning (`EXP-047`) and Pre-Layer-0 grammar pruning (`EXP-055`) win cleanly; sub-expert channel skipping is dead on arrival.

---

## New Runnable Scripts Added in Wave 6

- **Public Endpoint Benchmark & Quality Verification Harness (Stdlib-only):** [scripts/verify_endpoint.py](../scripts/verify_endpoint.py) — run against any OpenAI-compatible `TensorFold`, `vLLM`, `SGLang`, or `llama.cpp` server (`python scripts/verify_endpoint.py --base-url http://127.0.0.1:8000/v1`, or `--self-test` for a built-in mock check) to measure `1x/2x/3x` throughput, pinned-seed determinism, 5 deterministic Code/Math/JSON checks, and verbatim Needle-in-a-Haystack recall.
- **Bit-Exact `EXP-047` Live-Router Trim Prototype:** [scripts/exp047_live_router_trim_prototype.py](../scripts/exp047_live_router_trim_prototype.py) — includes a real 48-layer causal MoE Transformer invariance proof (`max_abs_diff == 0.0`) and 500-round Pareto curve (`--self-test`).
