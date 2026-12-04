# Fixing Coding-Agent Speedups Inside JSON Tool Calls (`EXP-031` & `EXP-032`)

## The Plain-English Idea

Two lossless tricks that make local coding agents noticeably faster without changing a single output token:

### 1. Why suffix drafting breaks on coding agents (`EXP-031`: `JSON-DUAL-SAM16`)
When an AI coding agent edits your codebase, half the tokens it writes are copied straight from files already in the prompt. Suffix decoding spots those exact matches on the CPU in microseconds and lets the GPU verify a whole chunk at once.

Two bugs ruin standard suffix decoding on modern MoE coding agents:
1. **The JSON escape bug** (spotted by `@bebuu_ai` on X): Coding agents write file edits inside JSON tool calls, which wrap quotes and newlines as `\"` and `\n`. That changes how the tokenizer splits words, breaking matches against the original raw code.
2. **The MoE burst trap:** Standard suffix drafters fire 32-token bursts. On a 384-expert MoE model, verifying 32 tokens wakes up ~125 unique experts per step, which actually runs **slower** than normal neural drafting.

**Our fix:** Build a tiny CPU suffix automaton (~50 MB RAM, ~26 microseconds per lookup) that indexes **both the raw code and its JSON-escaped version**, and cap bursts at the MoE sweet spot of **16 tokens**.

### 2. Shrinking the drafter's giant vocabulary layer (`EXP-032`: `28K+4K` Dynamic Shortlist)
Frontier models have huge vocabularies (200,000+ tokens), so the final `lm_head` layer alone can weigh 1.8 GB. Running the small draft model over only the top 32,000 static words (`FR-Spec`) saves memory traffic, **but** drops coverage on custom variable names, code tokens, and JSON syntax.

**Our fix:** Keep 28,000 common static tokens and reserve **4,000 dynamic slots** that get filled once at the end of prompt reading (`<0.05 ms`) with every unique token from the current prompt and codebase. The draft head shrinks to **70.3 MB per GPU** (fitting inside Blackwell's 128 MB L2 cache and cutting DRAM traffic by 84%), while the main model still verifies against the full 200,000-word vocabulary for **100% bit-exact output**.

---

## What Happened on the Real 200,058-Word `Inkling-2` Tokenizer

We ran both tests locally using the official Rust BPE tokenizer from `thinkingmachines/Inkling-2-Mini` across 15 multi-domain traces (6,813 completion tokens) and 8 real multi-language JSON file-edit tool calls:

- **`EXP-032` (`28K+4K` Dynamic Shortlist vs static `FR-Spec 32K`):**
  - Cut overall vocabulary misses by **78.0%** (from **37.38%** down to **8.23%**).
  - On JSON tool edits, misses dropped **92.2%** (from **37.89%** down to **2.97%**), lifting 8-token chain survival from **2.2% to 78.6%**.
  - Also cut misses by **70.8%** on Python, **63.4%** on Zig/CUDA, **54.8%** on LaTeX math, and **50.5%** on CJK text.
- **`EXP-031` (`JSON-DUAL-SAM16` vs Vanilla `B=32` Suffix Decoding):**
  - Vanilla `B=32` regressed below normal `DSpark` on `write_file` JSON calls (projected 184.8 tok/s on `server1` and 37.0 tok/s on `2x Spark` vs 234.6 / 49.8 baseline).
  - Our Dual Raw+JSON matcher at `B=16` jumped `write_file` accept from **43.8% to 65.9%** (**2.00x** on regex-heavy escapes) and average accepted tokens per burst from **4.51 to 9.86** (**+81.8% on `server1` / +86.8% on `2x Spark`** over Vanilla `B=32`).
  - On `edit_file` tool calls, accept hit **77.0%** (12.31 tokens/burst), projecting **411.1 tok/s on `server1`** and **84.2 tok/s on `2x Spark`** (**+74.6% / +79.5%** vs Vanilla `B=32`).

---

## Technical Details & Reproduction

<details>
<summary>Click for domain breakdown and reproduction command</summary>

### `EXP-032` Miss Rate by Domain (`thinkingmachines/Inkling-2-Mini` Rust BPE)

| Domain | Tokens | Static `FR-Spec 32K` Miss | Ours (`28K+4K`) Miss | Miss Reduction | 8-Tok Chain Survival |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `json_tool_edit` | 3,869 | 37.89% | **2.97%** | **-92.2%** | 2.2% -> 78.6% |
| `python_ml` | 383 | 42.04% | **12.27%** | **-70.8%** | 1.3% -> 35.1% |
| `zig_cuda` | 1,267 | 40.33% | **14.76%** | **-63.4%** | 1.6% -> 27.9% |
| `math_latex` | 540 | 33.15% | **15.00%** | **-54.8%** | 4.0% -> 27.2% |
| `multilingual_cjk` | 582 | 18.04% | **8.93%** | **-50.5%** | 20.4% -> 47.3% |
| **Overall (15 traces)** | **6,813** | **37.38%** | **8.23%** | **-78.0%** | — |

**Reproduce locally on CPU in 2 seconds:**
```bash
python3 scripts/exp031_032_json_sam16_and_shortlist.py
```
**Raw JSON receipts:** [results/exp031_032_rust_tok_results.json](../results/exp031_032_rust_tok_results.json)

**Prior art credited:** `@bebuu_ai` ([JSON BPE split bug](https://x.com/bebuu_ai/status/2127068659751539088)), `vLLM 0.34` suffix decoding, Snowflake `SuffixDecoding`, `FR-Spec`, and `Draft Calibration` ([arXiv:2611.33111](https://arxiv.org/abs/2611.33111)).

</details>
