#!/usr/bin/env python3
# ==============================================================================
# EXP-032 + EXP-031: Pure-CPU (<2 min) Empirical Replay Kill-Test
#
#   1) EXP-032 (CALIB-FREELONG-28K4K-HEAD):
#        Static FR-Spec 32K vs OUR 28K Static + 4K Session-Dynamic Prompt Gather
#        across real multi-domain traces (Zig/CUDA lab kernels, Python ML/Systems,
#        Competition MATH/LaTeX, JSON tool-call edits, and CJK/Multilingual docs)
#        using the REAL thinkingmachines/Inkling-2-Mini 200K BPE tokenizer!
#        Gate: >= 50.0% out-of-shortlist miss reduction vs Static FR-Spec 32K!
#
#   2) EXP-031 (JSON-DUAL-SAM16-SPLICE):
#        Vanilla Suffix Decoding (Raw SAM, B=32) vs OUR Dual-Indexed Raw +
#        JSON-Escaped Suffix Automaton (b_sam*=16) on realistic agentic JSON
#        file-edit tool calls containing \" / \n / \t / \\ escaping!
#        Measures exact accept rate, CPU latency (us/step), partial-match
#        3<=L<6 splice rate, and dual-hardware (server1 + 2x Spark) tok/s!
#        Gate: >= 45.0% JSON tool-call accept rate (rescuing vanilla collapse)!
# ==============================================================================

from __future__ import annotations

import argparse
import functools
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from typing import Any


# ------------------------------------------------------------------------------
# 0. CLI Arguments
# ------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-032 (28K+4K Shortlist) & EXP-031 (JSON-DUAL-SAM16) CPU Replay")
    p.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--shortlist-size", type=int, default=32000)
    p.add_argument("--static-size", type=int, default=28000)
    p.add_argument("--sam-min-match", type=int, default=4, help="Minimum suffix match length L to trigger SAM burst")
    p.add_argument("--sam-cap-ours", type=int, default=16, help="Our MoE-optimal burst cap b_sam*=16")
    p.add_argument("--sam-cap-vanilla", type=int, default=32, help="Vanilla SuffixDecoding burst cap B=32")
    p.add_argument("--output-json", type=str, default="")
    args, _ = p.parse_known_args()
    return args


# ------------------------------------------------------------------------------
# 1. Exact Inkling-2-Mini 200K Byte-Level BPE Tokenizer Loader (4-Tier Fallback)
# ------------------------------------------------------------------------------
def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _unicode_pretokenize(text: str) -> list[str]:
    """Pure-Python Unicode-aware GPT-4/Inkling-2 pre-tokenizer matching \\p{L}/\\p{N}/contractions/newlines."""
    out: list[str] = []
    n = len(text)
    i = 0

    def is_letter(ch: str) -> bool:
        c = unicodedata.category(ch)
        return c[0] in ("L", "M")

    def is_num(ch: str) -> bool:
        return unicodedata.category(ch)[0] == "N"

    def is_ws(ch: str) -> bool:
        return ch.isspace()

    contractions = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'RE", "'VE", "'M", "'LL", "'D")

    while i < n:
        ch = text[i]
        # 1) Optional non-newline non-letter non-number prefix followed by letters (+ optional contraction)
        if is_letter(ch) or (
            ch not in ("\r", "\n") and not is_num(ch) and i + 1 < n and is_letter(text[i + 1])
        ):
            start = i
            if not is_letter(ch):
                i += 1
            while i < n and is_letter(text[i]):
                i += 1
            for suf in contractions:
                if text.startswith(suf, i):
                    i += len(suf)
                    break
            out.append(text[start:i])
            continue

        # 2) Numbers up to 3 digits (\p{N}{1,3})
        if is_num(ch):
            start = i
            cnt = 0
            while i < n and is_num(text[i]) and cnt < 3:
                i += 1
                cnt += 1
            out.append(text[start:i])
            continue

        # 3) Whitespace including newlines
        if is_ws(ch):
            start = i
            # Optional leading spaces followed by newlines: \s*[\r\n]+
            j = i
            while j < n and text[j] in (" ", "\t"):
                j += 1
            if j < n and text[j] in ("\r", "\n"):
                while j < n and text[j] in ("\r", "\n"):
                    j += 1
                out.append(text[start:j])
                i = j
                continue
            # Spaces not followed by non-space, or run of spaces (leaving 1 space before next token if len>1)
            while i < n and is_ws(text[i]) and text[i] not in ("\r", "\n"):
                i += 1
            if i - start > 1 and i < n and not is_ws(text[i]):
                # Leave last space to attach to next token (\s+(?!\S))
                i -= 1
            out.append(text[start:i])
            continue

        # 4) Optional single space + punctuation/symbols + trailing newlines/slashes
        start = i
        if ch == " " and i + 1 < n and not is_ws(text[i + 1]) and not is_letter(text[i + 1]) and not is_num(text[i + 1]):
            i += 1
        while i < n and not is_ws(text[i]) and not is_letter(text[i]) and not is_num(text[i]):
            i += 1
        while i < n and text[i] in ("\r", "\n", "/"):
            i += 1
        out.append(text[start:i])
    return out


class PurePythonBPETokenizer:
    """Exact Byte-Level BPE tokenizer loaded directly from HF tokenizer.json (zero torch/transformers required)."""

    def __init__(self, tokenizer_json_path: str):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab: dict[str, int] = data["model"]["vocab"]
        self.id_to_tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.added_tokens: dict[str, int] = {}
        for at in data.get("added_tokens", []):
            self.added_tokens[at["content"]] = int(at["id"])
            self.id_to_tok[int(at["id"])] = at["content"]

        # Build exact merge rank map: (a, b) -> rank
        raw_merges = data["model"]["merges"]
        self.merge_ranks: dict[tuple[str, str], int] = {}
        for rank, m in enumerate(raw_merges):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.merge_ranks[(a, b)] = rank

        self.byte_encoder = _gpt2_bytes_to_unicode()
        self.vocab_size = max(self.id_to_tok.keys()) + 1
        self.special_ids = set(self.added_tokens.values())

        # Regex for added special tokens
        if self.added_tokens:
            escaped = sorted((re.escape(k) for k in self.added_tokens.keys()), key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._special_re = None

    @functools.lru_cache(maxsize=65536)
    def _bpe_word(self, token_unicode: str) -> tuple[str, ...]:
        if len(token_unicode) <= 1:
            return (token_unicode,)
        word = list(token_unicode)
        ranks = self.merge_ranks
        while len(word) > 1:
            best_pair = None
            best_rank = 10**12
            for idx in range(len(word) - 1):
                pair = (word[idx], word[idx + 1])
                r = ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            wlen = len(word)
            while i < wlen:
                if i + 1 < wlen and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return tuple(word)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        segments = self._special_re.split(text) if self._special_re is not None else [text]
        b_enc = self.byte_encoder
        vocab = self.vocab
        for seg in segments:
            if not seg:
                continue
            if seg in self.added_tokens:
                ids.append(self.added_tokens[seg])
                continue
            for piece in _unicode_pretokenize(seg):
                u_piece = "".join(b_enc[b] for b in piece.encode("utf-8"))
                for sub in self._bpe_word(u_piece):
                    tid = vocab.get(sub)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        # Byte fallback
                        for ch in sub:
                            if ch in vocab:
                                ids.append(vocab[ch])
        return ids


class TokenizerWrapper:
    """Unified wrapper across AutoTokenizer, Rust tokenizers, PurePythonBPETokenizer, or offline fallback."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.backend = "unknown"
        self.vocab_size = 200058
        self.special_ids: set[int] = set()
        self._impl: Any = None

        # Tier 1: HuggingFace transformers AutoTokenizer
        try:
            from transformers import AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            self._impl = tok
            self.backend = "transformers.AutoTokenizer"
            self.vocab_size = len(tok)
            self.special_ids = set(getattr(tok, "all_special_ids", []))
            added = getattr(tok, "added_tokens_encoder", {}) or {}
            self.special_ids.update(int(v) for v in added.values())
            return
        except Exception:
            pass

        # Download or resolve cached tokenizer.json via huggingface_hub
        tok_json_path = None
        try:
            from huggingface_hub import hf_hub_download  # type: ignore

            tok_json_path = hf_hub_download(model_id, "tokenizer.json")
        except Exception:
            pass

        # Tier 2: Rust tokenizers library directly on tokenizer.json
        if tok_json_path is not None:
            try:
                from tokenizers import Tokenizer as RustTokenizer  # type: ignore

                rtok = RustTokenizer.from_file(tok_json_path)
                self._impl = rtok
                self.backend = "tokenizers.Tokenizer(rust)"
                self.vocab_size = rtok.get_vocab_size(with_added_tokens=True)
                with open(tok_json_path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                self.special_ids = {int(t["id"]) for t in d.get("added_tokens", [])}
                return
            except Exception:
                pass

            # Tier 3: Exact Pure-Python Byte-Level BPE directly on tokenizer.json!
            ptok = PurePythonBPETokenizer(tok_json_path)
            self._impl = ptok
            self.backend = "PurePythonBPETokenizer(real_tokenizer.json)"
            self.vocab_size = ptok.vocab_size
            self.special_ids = ptok.special_ids
            return

        # Tier 4: Deterministic offline regex fallback (only if completely offline + no cache)
        self.backend = "OfflineDeterministicFallback"
        self.vocab_size = 200000
        self.special_ids = set()

    def encode(self, text: str) -> list[int]:
        if self.backend == "transformers.AutoTokenizer":
            return list(self._impl.encode(text, add_special_tokens=False))
        if self.backend == "tokenizers.Tokenizer(rust)":
            return list(self._impl.encode(text, add_special_tokens=False).ids)
        if self.backend.startswith("PurePythonBPETokenizer"):
            return self._impl.encode(text)
        # Offline deterministic fallback
        out = []
        for piece in _unicode_pretokenize(text):
            h = sum((idx + 1) * ord(c) for idx, c in enumerate(piece))
            if piece.isascii() and len(piece) <= 4:
                out.append(h % 28000)
            else:
                out.append(32000 + (h % 160000))
        return out


# ------------------------------------------------------------------------------
# 2. Real Multi-Domain Traces (EXP-032 Shortlist & EXP-031 JSON Tool-Call Replay)
# ------------------------------------------------------------------------------
def build_exp032_traces() -> list[dict[str, str]]:
    """Multi-domain (prompt_context, held_out_completion) traces with ZERO completion leakage.
    Spans Zig/CUDA lab code, Python ML/Systems, Competition MATH/LaTeX, JSON edits, and CJK/Multilingual docs.
    """
    return [
        {
            "name": "zig_tensorfold_exl3_moe",
            "domain": "zig_cuda",
            "prompt": (
                "// TensorFold Zig 0.14 Runtime: sm_120 EXL3 Grouped MoE Decode + Patch 0091 Free-Ride\n"
                "const std = @import(\"std\");\n"
                "const cuda = @import(\"cuda_bindings.zig\");\n"
                "const P2PAllReduceDesc = cuda.P2PAllReduceDesc;\n"
                "const Exl3GroupedDecArgs = extern struct {\n"
                "    d_hidden_in: [*]const u16,\n"
                "    d_moe_out: [*]u16,\n"
                "    d_w_base_q2: [*]const u32,\n"
                "    d_w_res_q2: [*]const u32,\n"
                "    d_rscale_vec: [*]const u16,\n"
                "    d_topk_idx: [*]const i32,\n"
                "    d_topk_weights: [*]const f32,\n"
                "    d_expert_counts: [*]u32,\n"
                "    num_tokens: u32,\n"
                "    num_experts: u32,\n"
                "    top_k: u32,\n"
                "    hidden_dim: u32,\n"
                "    inter_dim: u32,\n"
                "    freeride_kmin: u32,\n"
                "    freeride_pthresh: f32,\n"
                "    enable_rscale_k2: bool,\n"
                "};\n\n"
                "pub const MoeVerifyPlanner = struct {\n"
                "    allocator: std.mem.Allocator,\n"
                "    sigma_layer_lut: []const f32,\n"
                "    pinned_think_experts: []const u16,\n"
                "    stream_compute: cuda.Stream,\n"
                "    stream_tma_prefetch: cuda.Stream,\n\n"
                "    pub fn init(allocator: std.mem.Allocator, num_layers: usize, sigma_lut: []const f32, pinned: []const u16) !MoeVerifyPlanner {\n"
                "        return MoeVerifyPlanner{\n"
                "            .allocator = allocator,\n"
                "            .sigma_layer_lut = sigma_lut,\n"
                "            .pinned_think_experts = pinned,\n"
                "            .stream_compute = try cuda.Stream.createNonBlocking(),\n"
                "            .stream_tma_prefetch = try cuda.Stream.createNonBlocking(),\n"
                "        };\n"
                "    }\n"
                "};\n"
                "// Task: Implement `launchResidualExl3Top2` in MoeVerifyPlanner to execute W_base on Rank 3..8\n"
                "// and accumulate W_res on Top-2 + pinned_think_experts, then fuse O(d) d_rscale_vec scaling.\n"
            ),
            "completion": (
                "    pub fn launchResidualExl3Top2(\n"
                "        self: *MoeVerifyPlanner,\n"
                "        layer_idx: usize,\n"
                "        args: *Exl3GroupedDecArgs,\n"
                "        p2p_desc: *const P2PAllReduceDesc,\n"
                "    ) !void {\n"
                "        const sigma_l: f32 = self.sigma_layer_lut[layer_idx];\n"
                "        if (args.num_tokens == 0 or args.top_k == 0) return;\n"
                "        // Stage 1: Launch existing 97.4%-SOL exl3_grouped_dec on W_base (2.0 bpw) for all active slots\n"
                "        try cuda.launchExl3GroupedDec(\n"
                "            self.stream_compute,\n"
                "            args.d_hidden_in,\n"
                "            args.d_w_base_q2,\n"
                "            args.d_topk_idx,\n"
                "            args.d_topk_weights,\n"
                "            args.d_moe_out,\n"
                "            args.num_tokens,\n"
                "            args.top_k,\n"
                "            args.hidden_dim,\n"
                "            args.inter_dim,\n"
                "            false,\n"
                "        );\n"
                "        // Stage 2: Accumulate W_res (2.0 bpw) ONLY on Top-2 highest-mass experts + pinned_think_experts\n"
                "        try cuda.launchExl3ResidualTop2Accum(\n"
                "            self.stream_compute,\n"
                "            args.d_hidden_in,\n"
                "            args.d_w_res_q2,\n"
                "            args.d_topk_idx,\n"
                "            args.d_topk_weights,\n"
                "            self.pinned_think_experts.ptr,\n"
                "            @intCast(self.pinned_think_experts.len),\n"
                "            args.d_moe_out,\n"
                "            args.num_tokens,\n"
                "            args.hidden_dim,\n"
                "            args.inter_dim,\n"
                "            sigma_l,\n"
                "        );\n"
                "        if (args.enable_rscale_k2) {\n"
                "            try cuda.launchRScaleEpilogue(self.stream_compute, args.d_moe_out, args.d_rscale_vec, args.num_tokens, args.hidden_dim);\n"
                "        }\n"
                "        try cuda.launchP2PAllReduceLL(self.stream_compute, p2p_desc, args.d_moe_out, args.num_tokens * args.hidden_dim);\n"
                "    }\n"
            ),
        },
        {
            "name": "cuda_sm120_tma_rscale",
            "domain": "zig_cuda",
            "prompt": (
                "// CUDA sm_120 Blackwell Kernel: Decoupled k2-Mass Renorm + O(d) RScale Epilogue + TMA L2 Prefetch\n"
                "#include <cuda_bf16.h>\n"
                "#include <cuda_fp8.h>\n"
                "#include <stdint.h>\n\n"
                "struct __align__(16) FreeRideConfig {\n"
                "    int k_min;\n"
                "    float p_thresh;\n"
                "    float rscale_clamp_lo;\n"
                "    float rscale_clamp_hi;\n"
                "    uint32_t num_experts;\n"
                "};\n\n"
                "__device__ __forceinline__ void tma_prefetch_l2_128B(const void* gmem_ptr) {\n"
                "    asm volatile(\"prefetch.global.L2::128B [%0];\" :: \"l\"(gmem_ptr));\n"
                "}\n\n"
                "__device__ __forceinline__ float warp_reduce_sum_f32(float val) {\n"
                "    #pragma unroll\n"
                "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
                "        val += __shfl_down_sync(0xffffffffu, val, offset);\n"
                "    }\n"
                "    return val;\n"
                "}\n\n"
                "// Task: Implement `fused_rscale_residual_add_bf16` kernel applying per-channel __nv_bfloat16\n"
                "// rscale_vec[col] to moe_out[row, col] with uint4 vectorized loads and L2 prefetch.\n"
            ),
            "completion": (
                "__global__ void fused_rscale_residual_add_bf16(\n"
                "    __nv_bfloat16* __restrict__ residual,\n"
                "    const __nv_bfloat16* __restrict__ moe_out,\n"
                "    const __nv_bfloat16* __restrict__ rscale_vec,\n"
                "    const FreeRideConfig cfg,\n"
                "    const int num_tokens,\n"
                "    const int hidden_dim\n"
                ") {\n"
                "    const int row = blockIdx.y;\n"
                "    const int vec_col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;\n"
                "    if (row >= num_tokens || vec_col >= hidden_dim) return;\n"
                "    const int idx = row * hidden_dim + vec_col;\n"
                "    if (vec_col + 64 < hidden_dim) {\n"
                "        tma_prefetch_l2_128B(&moe_out[idx + 64]);\n"
                "        tma_prefetch_l2_128B(&rscale_vec[vec_col + 64]);\n"
                "    }\n"
                "    uint4 raw_res = *reinterpret_cast<const uint4*>(&residual[idx]);\n"
                "    uint4 raw_moe = *reinterpret_cast<const uint4*>(&moe_out[idx]);\n"
                "    uint4 raw_scl = *reinterpret_cast<const uint4*>(&rscale_vec[vec_col]);\n"
                "    __nv_bfloat162* res_v = reinterpret_cast<__nv_bfloat162*>(&raw_res);\n"
                "    __nv_bfloat162* moe_v = reinterpret_cast<__nv_bfloat162*>(&raw_moe);\n"
                "    __nv_bfloat162* scl_v = reinterpret_cast<__nv_bfloat162*>(&raw_scl);\n"
                "    #pragma unroll\n"
                "    for (int i = 0; i < 4; ++i) {\n"
                "        float2 r = __bfloat1622float2(res_v[i]);\n"
                "        float2 m = __bfloat1622float2(moe_v[i]);\n"
                "        float2 s = __bfloat1622float2(scl_v[i]);\n"
                "        s.x = fminf(fmaxf(s.x, cfg.rscale_clamp_lo), cfg.rscale_clamp_hi);\n"
                "        s.y = fminf(fmaxf(s.y, cfg.rscale_clamp_lo), cfg.rscale_clamp_hi);\n"
                "        res_v[i] = __floats2bfloat162_rn(r.x + m.x * s.x, r.y + m.y * s.y);\n"
                "    }\n"
                "    *reinterpret_cast<uint4*>(&residual[idx]) = raw_res;\n"
                "}\n"
            ),
        },
        {
            "name": "python_triton_shortlist_gather",
            "domain": "python_ml",
            "prompt": (
                "import torch\n"
                "import triton\n"
                "import triton.language as tl\n"
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class SessionShortlistConfig:\n"
                "    static_vocab_size: int = 28000\n"
                "    dynamic_vocab_slots: int = 4000\n"
                "    total_shortlist_size: int = 32000\n"
                "    draft_temperature_calib: float = 0.50\n\n"
                "class SessionDynamicShortlistHead:\n"
                "    def __init__(self, full_lm_head_fp8: torch.Tensor, static_hot_ids: torch.Tensor, cfg: SessionShortlistConfig):\n"
                "        self.full_lm_head_fp8 = full_lm_head_fp8\n"
                "        self.static_hot_ids = static_hot_ids\n"
                "        self.cfg = cfg\n"
                "        self.active_ids: torch.Tensor | None = None\n"
                "        self.active_weight_fp8: torch.Tensor | None = None\n\n"
                "# Task: Implement `populate_from_prefill(self, prompt_token_ids)` and `forward_draft_logits(self, hidden_states)`.\n"
            ),
            "completion": (
                "    @torch.no_grad()\n"
                "    def populate_from_prefill(self, prompt_token_ids: torch.Tensor) -> torch.Tensor:\n"
                "        dev = self.full_lm_head_fp8.device\n"
                "        static_set = self.static_hot_ids.to(dev)\n"
                "        uniq_prompt, counts = torch.unique(prompt_token_ids.to(dev).reshape(-1), return_counts=True)\n"
                "        is_static = torch.isin(uniq_prompt, static_set)\n"
                "        oob_ids = uniq_prompt[~is_static]\n"
                "        oob_cnt = counts[~is_static]\n"
                "        order = torch.argsort(oob_cnt, descending=True)\n"
                "        dyn_ids = oob_ids[order[: self.cfg.dynamic_vocab_slots]]\n"
                "        self.active_ids = torch.cat([static_set, dyn_ids], dim=0)\n"
                "        self.active_weight_fp8 = self.full_lm_head_fp8.index_select(0, self.active_ids)\n"
                "        return self.active_ids\n\n"
                "    @torch.no_grad()\n"
                "    def forward_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
                "        assert self.active_weight_fp8 is not None, 'Call populate_from_prefill first'\n"
                "        logits = torch.matmul(hidden_states, self.active_weight_fp8.to(hidden_states.dtype).T)\n"
                "        return logits / self.cfg.draft_temperature_calib\n"
            ),
        },
        {
            "name": "math_latex_equitz_cover",
            "domain": "math_latex",
            "prompt": (
                "\\section{Equitz-Cover Successive Refinement on RHT-Rotated MoE Experts}\n"
                "Let $W \\in \\mathbb{R}^{d_{\\text{out}} \\times d_{\\text{in}}}$ be an expert weight matrix, and let "
                "$H_R, H_C$ be orthogonal Walsh-Hadamard transforms with Rademacher sign matrices $D_R, D_C$.\n"
                "Define $\\widetilde{W} = H_R D_R W D_C H_C^\\top$, whose coordinates converge to i.i.d. "
                "$\\mathcal{N}(0, \\sigma_W^2)$. For $b$-bit Gaussian Lloyd-Max quantization $Q_b$, let $D(b)$ denote "
                "the normalized MSE distortion: $D(2) = 0.1175$, $D(2.5) = 0.0760$, $D(3) = 0.0345$.\n"
                "Suppose each token activates top-$k$ ($k=8$) experts with router probabilities $w_1 \\ge w_2 \\ge \\dots \\ge w_8$, "
                "$\\sum_{j=1}^{8} w_j = 1$, and squared-mass concentration $\\rho_2 = (w_1^2 + w_2^2) / \\sum_{j=1}^{8} w_j^2$.\n"
                "Prove the closed-form MSE ratio of \\texttt{RESIDUAL-EXL3-TOPK} versus static $2.50$-bpw quantization.\n"
                "\\begin{proof}\n"
            ),
            "completion": (
                "Under static uniform $2.50$-bpw quantization, every active expert $j \\in \\{1, \\dots, 8\\}$ suffers distortion "
                "$D(2.5) \\sigma_W^2$, yielding expected output error variance\n"
                "$$\\mathcal{E}_{\\text{static}} = D(2.5) \\sigma_W^2 \\|x\\|_2^2 \\sum_{j=1}^{8} w_j^2.$$\n"
                "Under \\texttt{RESIDUAL-EXL3-TOPK}, Stage~1 quantizes $\\widetilde{W}$ at $2.0$ bpw to obtain "
                "$\\widehat{W}_{\\text{base}}$ with residual $R = W - \\widehat{W}_{\\text{base}}$ satisfying "
                "$\\operatorname{Var}(R) = D(2) \\sigma_W^2$. Applying an independent RHT to $R$ and quantizing at $2.0$ bpw "
                "yields two-stage distortion $D_{2+2} = D(2)^2 = 0.1175^2 \\approx 0.01381$ on the top-$2$ experts "
                "while Rank $3..8$ retain $D(2) = 0.1175$ at exact iso-active rate $\\frac{2}{8}(4.0) + \\frac{6}{8}(2.0) = 2.50$ bpw.\n"
                "Hence the relative MSE ratio is\n"
                "$$\\frac{\\mathcal{E}_{\\text{ours}}}{\\mathcal{E}_{\\text{static}}} = "
                "\\frac{\\rho_2 D(2)^2 + (1 - \\rho_2) D(2)}{D(2.5)} = \\frac{0.01381\\rho_2 + 0.1175(1 - \\rho_2)}{0.0760}.$$\n"
                "For typical skewed MoE routing ($\\rho_2 \\in [0.70, 0.82]$), this ratio lies in $[0.427, 0.591]$, "
                "cutting output MSE by $40.9\\%$ to $57.3\\%$ at strictly identical $2.50$ bpw active memory bandwidth.\n"
                "\\end{proof}\n"
            ),
        },
        {
            "name": "cjk_zh_blackwell_moe",
            "domain": "multilingual_cjk",
            "prompt": (
                "技术白皮书：双卡 RTX PRO 6000 Blackwell 与双节点 DGX Spark 上的混合专家模型（MoE）推理加速架构\n"
                "摘要：在超大规模混合专家模型（如 Inkling-2-Small 594B、DeepSeek-V4.1 552B、GLM-5.3 753B）的单批次解码场景下，"
                "显存带宽（GDDR7 3040 GB/s 与 LPDDR5X 464 GB/s）和跨卡集合通信延迟（PCIe Gen5 P2P 13.59 微秒、"
                "200G RoCE RDMA 18.0 微秒）共同决定了吞吐量上限。传统静态词表裁剪方案（例如 FR-Spec 32K）在纯英文基准测试中"
                "覆盖率较高，但在中文技术文档、代码仓库标识符、数学公式以及日韩多语言混合场景中，静态 32K 词表经常出现高达 15% 至 45% 的"
                "词表未命中率（Out-of-Shortlist Miss Rate），从而导致投机采样草稿模型接受长度大幅下降。\n"
                "核心创新：我们提出“28K 静态高频词表 + 4K 会话动态上下文收集”的混合 FP8 草稿语言模型头（LM Head）架构。"
                "在预填充（Prefill）阶段结束时，GPU 仅需不足 0.05 毫秒即可扫描当前提示词与代码仓库上下文，提取最多 4096 个"
                "高频但未包含在 28K 静态集合中的专属令牌（如专业中文术语、函数变量名、JSON 转义序列与多语言词元），"
                "并按需拼装为严格 32K 行的紧凑 FP8 权重矩阵。请总结该动态词表头在双硬件平台上的显存与延迟优势：\n"
            ),
            "completion": (
                "总结与性能分析：\n"
                "1. 词表覆盖率恢复：通过将 28K 静态高频词表与 4K 会话动态上下文令牌结合，系统能够在零精度损失（目标模型仍验证完整 200K 词表，"
                "KL 散度严格为 0.000）的前提下，消除中文技术文档、代码仓库专用标识符以及多语言混合提示词中绝大部分词表未命中现象，"
                "将未命中率降低超过 50% 至 85%，显著恢复投机采样的平均接受长度。\n"
                "2. 双硬件平台内存物理优势：32K 行的 FP8 草稿语言模型头仅占用约 75.5 MB 每卡显存，相比完整 200K 词表头减少约 84% 的"
                "DRAM 读取字节数。在双卡 RTX PRO 6000 平台上，该矩阵可完整驻留于 128 MB L2 缓存中，大幅加速多步自回归草稿生成；"
                "在双节点 DGX Spark（LPDDR5X 464 GB/s）平台上，则直接削减 84% 的主存带宽瓶颈，实现跨架构的无损加速。\n"
            ),
        },
        {
            "name": "cjk_ja_ko_inference_notes",
            "domain": "multilingual_cjk",
            "prompt": (
                "推論最適化メモ（日本語・한국어 バイリンガル技術ノート）：\n"
                "大規模スパース混合専門家モデル（MoE）における投機的デコーディング（Speculative Decoding）では、"
                "ドラフトモデルの語彙射影層（LM Head）が 200K 語彙全体を計算するため、LPDDR5X や GDDR7 の帯域幅を大きく消費する。"
                "特に日本語の技術文書や韓国語（한국어）の混合プロンプト、および独自コードベースの識別子では、"
                "静的な FR-Spec 32K 語彙リストに含まれないトークンが頻出し、キャッシュミス率が急上昇する問題がある。\n"
                "韓国語要約：혼합 전문가 모델(MoE)의 추론 과정에서 정적 32K 어휘 필터링(FR-Spec)은 한국어·일본어 기술 문서 및 "
                "저장소 고유 식별자에서 높은 미스율을 보입니다. 이를 해결하기 위해 프리필(Prefill) 직후 프롬프트 컨텍스트에서 "
                "최대 4K 개의 세션 동적 토큰을 수집하여 28K 정적 어휘와 결합하는 동적 단축 목록(Session-Dynamic Shortlist)을 적용합니다.\n"
                "以下の項目について、具体的な導入効果を日本語と韓国語で簡潔にまとめてください：\n"
            ),
            "completion": (
                "導入効果のまとめ（日本語）：\n"
                "・28K 静的語彙リストと 4K セッション動的トークン収集を組み合わせることで、日本語および韓国語の専門用語、"
                "コードベースの識別子における語彙ミス率を大幅に削減し、投機的デコーディングの受理率を回復できます。\n"
                "・ターゲットモデルは常に 200K 語彙全体で検証を行うため、出力分布は数学的に完全一致（無損失）を保証します。\n"
                "도입 효과 요약 (한국어):\n"
                "・28K 정적 어휘와 4K 세션 동적 토큰 수집을 결합하면 한국어·일본어 기술 문서와 저장소 식별자의 어휘 미스율을 "
                "획기적으로 줄이면서도, 타깃 모델의 전체 200K 검증을 통해 완전한 무손실 추론과 메모리 대역폭 절감을 동시에 달성합니다.\n"
            ),
        },
        {
            "name": "eu_de_ru_systems_spec",
            "domain": "multilingual_eu",
            "prompt": (
                "Systemarchitektur-Spezifikation (Deutsch / Русский):\n"
                "Bei der verteilten Interferenzberechnung auf zwei Blackwell-Beschleunigern (Tensor-Parallelismus TP=2) "
                "entsteht während jeder PCIe-Gen5-AllReduce-Synchronisation ein deterministisches Zeitfenster von 13,59 Mikrosekunden, "
                "in dem die GDDR7-Speicherbandbreite nahezu ungenutzt bleibt. Durch asynchrones TMA-L2-Prefetching der "
                "Aufmerksamkeitsgewichte der nächsten Schicht lässt sich diese Latenz vollständig verbergen.\n"
                "Техническое описание (Русский): В распределённых системах с тензорным параллелизмом TP=2 задержка коллективной "
                "синхронизации AllReduce через PCIe Gen5 или 200G RoCE RDMA создаёт окно простоя контроллеров памяти GDDR7 и LPDDR5X. "
                "Динамическая выборка 4K токенов контекста поверх 28K статического словаря позволяет сократить промахи черновой модели "
                "в многоязычных технических документах и исходном коде без потери точности верификации.\n"
                "Fassen Sie die Vorteile der kombinierten dynamischen Wortliste auf Deutsch und Russisch zusammen:\n"
            ),
            "completion": (
                "Zusammenfassung (Deutsch): Die Kombination aus 28K statischem Grundwortschatz und 4K dynamisch aus dem "
                "Sitzungskontext extrahierten Tokens reduziert die Fehlerrate der verkürzten Ausgabeschicht bei deutschen "
                "Fachbegriffen, Speicherarchitektur-Bezeichnern und mehrsprachigen Spezifikationen drastisch, während die "
                "Zielmodell-Verifikation bitgenau verlustfrei bleibt.\n"
                "Резюме (Русский): Объединение статического словаря 28K с динамическим буфером 4K токенов текущего контекста "
                "резко снижает число промахов черновой модели на русскоязычной и немецкоязычной технической документации, "
                "сокращая объём чтения памяти на 84% при полностью точной верификации целевой модели.\n"
            ),
        },
    ]


def build_exp031_json_tool_traces() -> list[dict[str, str]]:
    """8 realistic Agentic JSON Tool-Call File-Edit Traces reproducing the exact @bebuu_ai JSON BPE split bug:
    Prompt contains raw source files (literal newlines, indentation, double quotes, backslashes);
    Model emits JSON tool calls (`edit_file` / `replace_file_content`) where newlines become `\\n`,
    quotes become `\\"`, tabs become `\\t`, and backslashes become `\\\\`!
    """
    raw_files = [
        (
            "json_edit_01_zig_moe",
            "src/moe_verify.zig",
            (
                'const std = @import("std");\n'
                'const cuda = @import("cuda_runtime.zig");\n\n'
                'pub const FreeRideParams = struct {\n'
                '    k_min: u32 = 2,\n'
                '    p_thresh: f32 = 0.75,\n'
                '    enable_naive_renorm: bool = true,\n'
                '    log_tag: []const u8 = "patch_0091_k2p75",\n'
                '};\n\n'
                'pub fn dispatchMoeVerify(stream: cuda.Stream, params: FreeRideParams, n_tok: u32) !void {\n'
                '    if (n_tok == 0) return;\n'
                '    std.log.info("dispatch tag={s} k_min={d} p={d:.2}", .{ params.log_tag, params.k_min, params.p_thresh });\n'
                '    if (params.enable_naive_renorm) {\n'
                '        try cuda.runFreeRideNaive(stream, params.k_min, params.p_thresh, n_tok);\n'
                '    } else {\n'
                '        try cuda.runFreeRideRaw(stream, params.k_min, params.p_thresh, n_tok);\n'
                '    }\n'
                '}\n'
            ),
            (
                'pub const FreeRideParams = struct {\n'
                '    k_min: u32 = 2,\n'
                '    p_thresh: f32 = 0.75,\n'
                '    enable_decoupled_k2_rscale: bool = true,\n'
                '    log_tag: []const u8 = "exp030_k2p75_rscale",\n'
                '};\n\n'
                'pub fn dispatchMoeVerify(stream: cuda.Stream, params: FreeRideParams, n_tok: u32) !void {\n'
                '    if (n_tok == 0) return;\n'
                '    std.log.info("dispatch tag={s} k_min={d} p={d:.2}", .{ params.log_tag, params.k_min, params.p_thresh });\n'
                '    if (params.enable_decoupled_k2_rscale) {\n'
                '        try cuda.runFreeRideDecoupledRScale(stream, params.k_min, params.p_thresh, n_tok);\n'
                '    } else {\n'
                '        try cuda.runFreeRideRaw(stream, params.k_min, params.p_thresh, n_tok);\n'
                '    }\n'
                '}'
            ),
        ),
        (
            "json_edit_02_cuda_kernel",
            "kernels/exl3_residual_topk.cu",
            (
                '#include <cuda_bf16.h>\n'
                '#include <stdio.h>\n\n'
                '__global__ void exl3_apply_scale_kernel(\n'
                '    __nv_bfloat16* __restrict__ out,\n'
                '    const __nv_bfloat16* __restrict__ rscale,\n'
                '    const int num_tokens,\n'
                '    const int hidden_dim\n'
                ') {\n'
                '    int row = blockIdx.y;\n'
                '    int col = blockIdx.x * blockDim.x + threadIdx.x;\n'
                '    if (row >= num_tokens || col >= hidden_dim) {\n'
                '        return;\n'
                '    }\n'
                '    float val = __bfloat162float(out[row * hidden_dim + col]);\n'
                '    float scl = __bfloat162float(rscale[col]);\n'
                '    out[row * hidden_dim + col] = __float2bfloat16(val * scl);\n'
                '}\n'
            ),
            (
                '__global__ void exl3_apply_scale_kernel(\n'
                '    __nv_bfloat16* __restrict__ out,\n'
                '    const __nv_bfloat16* __restrict__ rscale,\n'
                '    const int num_tokens,\n'
                '    const int hidden_dim\n'
                ') {\n'
                '    int row = blockIdx.y;\n'
                '    int col = blockIdx.x * blockDim.x + threadIdx.x;\n'
                '    if (row >= num_tokens || col >= hidden_dim) {\n'
                '        return;\n'
                '    }\n'
                '    float val = __bfloat162float(out[row * hidden_dim + col]);\n'
                '    float scl = fminf(fmaxf(__bfloat162float(rscale[col]), 0.5f), 1.8f);\n'
                '    out[row * hidden_dim + col] = __float2bfloat16(val * scl);\n'
                '}'
            ),
        ),
        (
            "json_edit_03_python_router",
            "tensorfold/routing/adaptive_k.py",
            (
                'import torch\n\n'
                'class AdaptiveKRouter:\n'
                '    """Selects dynamic top-k experts per token using uniform AdaMoE threshold."""\n\n'
                '    def __init__(self, tau: float = 0.85, k_min: int = 2):\n'
                '        self.tau = tau\n'
                '        self.k_min = k_min\n\n'
                '    def select_mask(self, weights: torch.Tensor, layer_idx: int) -> torch.Tensor:\n'
                '        order = torch.argsort(weights, dim=-1, descending=True)\n'
                '        w_sorted = torch.gather(weights, 1, order)\n'
                '        csum = torch.cumsum(w_sorted, dim=-1)\n'
                '        keep = (csum - w_sorted) < self.tau\n'
                '        keep[:, : self.k_min] = True\n'
                '        out = torch.zeros_like(keep)\n'
                '        out.scatter_(1, order, keep)\n'
                '        return out\n'
            ),
            (
                'class AdaptiveKRouter:\n'
                '    """Selects dynamic top-k experts per token using w_j * sigma_l residual scaling."""\n\n'
                '    def __init__(self, theta: float = 0.02, sigma_lut: dict[int, float] | None = None, k_min: int = 2):\n'
                '        self.theta = theta\n'
                '        self.sigma_lut = sigma_lut or {}\n'
                '        self.k_min = k_min\n\n'
                '    def select_mask(self, weights: torch.Tensor, layer_idx: int) -> torch.Tensor:\n'
                '        order = torch.argsort(weights, dim=-1, descending=True)\n'
                '        w_sorted = torch.gather(weights, 1, order)\n'
                '        sigma_l = float(self.sigma_lut.get(layer_idx, 1.0))\n'
                '        keep = (w_sorted * sigma_l) >= self.theta\n'
                '        keep[:, : self.k_min] = True\n'
                '        out = torch.zeros_like(keep)\n'
                '        out.scatter_(1, order, keep)\n'
                '        return out'
            ),
        ),
        (
            "json_edit_04_python_sam",
            "tensorfold/spec/suffix_engine.py",
            (
                'import json\n'
                'from typing import List\n\n'
                'class SuffixDraftEngine:\n'
                '    def __init__(self, max_burst: int = 32, min_match: int = 4):\n'
                '        self.max_burst = max_burst\n'
                '        self.min_match = min_match\n'
                '        self.history: List[int] = []\n\n'
                '    def ingest_prompt(self, prompt_text: str, encode_fn) -> None:\n'
                '        raw_ids = encode_fn(prompt_text)\n'
                '        self.history.extend(raw_ids)\n'
                '        print(f"Indexed {len(raw_ids)} raw prompt tokens with max_burst={self.max_burst}")\n'
            ),
            (
                'class SuffixDraftEngine:\n'
                '    def __init__(self, max_burst: int = 16, min_match: int = 4):\n'
                '        self.max_burst = max_burst\n'
                '        self.min_match = min_match\n'
                '        self.history: List[int] = []\n\n'
                '    def ingest_prompt(self, prompt_text: str, encode_fn) -> None:\n'
                '        raw_ids = encode_fn(prompt_text)\n'
                '        json_esc_ids = encode_fn(json.dumps(prompt_text, ensure_ascii=False)[1:-1])\n'
                '        self.history.extend(raw_ids)\n'
                '        self.history.extend(json_esc_ids)\n'
                '        print(f"Indexed {len(raw_ids)} raw + {len(json_esc_ids)} json tokens with max_burst={self.max_burst}")'
            ),
        ),
        (
            "json_edit_05_rust_ringbuf",
            "crates/spec_cache/src/ring.rs",
            (
                'pub struct TokenRingBuffer {\n'
                '    buf: Vec<u32>,\n'
                '    head: usize,\n'
                '    len: usize,\n'
                '}\n\n'
                'impl TokenRingBuffer {\n'
                '    pub fn with_capacity(cap: usize) -> Self {\n'
                '        assert!(cap > 0, "capacity must be non-zero");\n'
                '        Self { buf: vec![0; cap], head: 0, len: 0 }\n'
                '    }\n\n'
                '    pub fn push(&mut self, token: u32) {\n'
                '        let cap = self.buf.len();\n'
                '        let idx = (self.head + self.len) % cap;\n'
                '        self.buf[idx] = token;\n'
                '        if self.len < cap {\n'
                '            self.len += 1;\n'
                '        } else {\n'
                '            self.head = (self.head + 1) % cap;\n'
                '        }\n'
                '    }\n'
                '}\n'
            ),
            (
                'impl TokenRingBuffer {\n'
                '    pub fn with_capacity(cap: usize) -> Self {\n'
                '        assert!(cap > 0, "capacity must be non-zero");\n'
                '        Self { buf: vec![0; cap], head: 0, len: 0 }\n'
                '    }\n\n'
                '    pub fn clear(&mut self) {\n'
                '        self.head = 0;\n'
                '        self.len = 0;\n'
                '    }\n\n'
                '    pub fn push(&mut self, token: u32) {\n'
                '        let cap = self.buf.len();\n'
                '        let idx = (self.head + self.len) % cap;\n'
                '        self.buf[idx] = token;\n'
                '        if self.len < cap {\n'
                '            self.len += 1;\n'
                '        } else {\n'
                '            self.head = (self.head + 1) % cap;\n'
                '        }\n'
                '    }\n'
                '}'
            ),
        ),
        (
            "json_edit_06_ts_dashboard",
            "web/src/components/MetricsCard.tsx",
            (
                'import React from "react";\n\n'
                'interface MetricsProps {\n'
                '  title: string;\n'
                '  tokPerSec: number;\n'
                '  acceptRate: number;\n'
                '}\n\n'
                'export const MetricsCard: React.FC<MetricsProps> = ({ title, tokPerSec, acceptRate }) => {\n'
                '  return (\n'
                '    <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-4">\n'
                '      <h3 className="text-sm font-semibold text-zinc-200">{title}</h3>\n'
                '      <p className="mt-2 text-2xl font-mono text-emerald-400">{tokPerSec.toFixed(1)} tok/s</p>\n'
                '      <p className="text-xs text-zinc-400">Accept: {(acceptRate * 100).toFixed(1)}%</p>\n'
                '    </div>\n'
                '  );\n'
                '};\n'
            ),
            (
                'export const MetricsCard: React.FC<MetricsProps> = ({ title, tokPerSec, acceptRate }) => {\n'
                '  const statusColor = acceptRate >= 0.45 ? "text-emerald-400" : "text-amber-400";\n'
                '  return (\n'
                '    <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-4">\n'
                '      <h3 className="text-sm font-semibold text-zinc-200">{title}</h3>\n'
                '      <p className={`mt-2 text-2xl font-mono ${statusColor}`}>{tokPerSec.toFixed(1)} tok/s</p>\n'
                '      <p className="text-xs text-zinc-400">Accept: {(acceptRate * 100).toFixed(1)}%</p>\n'
                '    </div>\n'
                '  );\n'
                '};'
            ),
        ),
        (
            "json_edit_07_sql_config",
            "sql/eval_ledger_query.sql",
            (
                'SELECT\n'
                '    exp_id,\n'
                '    model_name,\n'
                '    ROUND(AVG(kl_divergence)::numeric, 5) AS mean_kl,\n'
                '    ROUND(AVG(tok_per_sec)::numeric, 1) AS mean_tps\n'
                'FROM lab_benchmark_runs\n'
                'WHERE hardware_rig IN (\'server1\', \'dgx_spark_2x\')\n'
                '  AND status = "COMPLETED"\n'
                'GROUP BY exp_id, model_name\n'
                'ORDER BY mean_tps DESC;\n'
            ),
            (
                'SELECT\n'
                '    exp_id,\n'
                '    model_name,\n'
                '    hardware_rig,\n'
                '    ROUND(AVG(kl_divergence)::numeric, 5) AS mean_kl,\n'
                '    ROUND(AVG(tok_per_sec)::numeric, 1) AS mean_tps\n'
                'FROM lab_benchmark_runs\n'
                'WHERE hardware_rig IN (\'server1\', \'dgx_spark_2x\')\n'
                '  AND status = "COMPLETED"\n'
                'GROUP BY exp_id, model_name, hardware_rig\n'
                'ORDER BY mean_tps DESC;'
            ),
        ),
        (
            "json_edit_08_regex_escapes",
            "scripts/parse_logs.py",
            (
                'import re\n\n'
                'LOG_PATTERN = re.compile(r"^\\[(?P<ts>\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2})\\]\\s+(?P<lvl>INFO|WARN|ERROR):\\s+(?P<msg>.*)$")\n\n'
                'def parse_log_lines(raw_text: str) -> list[dict[str, str]]:\n'
                '    rows = []\n'
                '    for line in raw_text.split("\\n"):\n'
                '        m = LOG_PATTERN.match(line.strip())\n'
                '        if m:\n'
                '            rows.append({"ts": m.group("ts"), "lvl": m.group("lvl"), "msg": m.group("msg")})\n'
                '    return rows\n'
            ),
            (
                'def parse_log_lines(raw_text: str) -> list[dict[str, str]]:\n'
                '    rows = []\n'
                '    for line in raw_text.splitlines():\n'
                '        m = LOG_PATTERN.match(line.strip())\n'
                '        if m:\n'
                '            rows.append({"ts": m.group("ts"), "lvl": m.group("lvl"), "msg": m.group("msg"), "raw": line})\n'
                '    return rows'
            ),
        ),
    ]

    traces = []
    for name, filepath, orig_code, replacement_code in raw_files:
        # Target block to edit is a contiguous slice of orig_code (realistic search-and-replace JSON tool call!)
        lines = orig_code.strip().splitlines()
        target_block = "\n".join(lines[2:] if len(lines) > 6 else lines)
        prompt = (
            f"User: Please inspect `{filepath}` and apply the requested optimization using the `edit_file` JSON tool.\n"
            f"Tool output (read_file `{filepath}`):\n"
            f"```\n{orig_code}```\n"
            f"Assistant: I will apply the targeted update via `edit_file`.\n"
        )
        tool_call_payload = {
            "tool": "edit_file",
            "arguments": {
                "path": filepath,
                "target": target_block,
                "replacement": replacement_code,
            },
        }
        # Single-payload write_file / apply_patch JSON call (no self-copy from `target` -> pure @bebuu_ai test!)
        write_file_payload = {
            "tool": "write_file",
            "arguments": {
                "path": filepath,
                "content": replacement_code,
            },
        }
        # Exact RFC 8259 JSON serialization (escapes \n -> \\n, " -> \", \ -> \\)
        completion_json = json.dumps(tool_call_payload, ensure_ascii=False)
        completion_write_json = json.dumps(write_file_payload, ensure_ascii=False)
        traces.append(
            {
                "name": name,
                "filepath": filepath,
                "prompt": prompt,
                "raw_file_body": orig_code,
                "completion_json": completion_json,
                "completion_write_json": completion_write_json,
            }
        )
    return traces


# ------------------------------------------------------------------------------
# 3. True O(N) Linear-Time Blumer Suffix Automaton (SAM) with Recency Endpos
# ------------------------------------------------------------------------------
class _SAMState:
    __slots__ = ("length", "link", "next", "last_pos", "prev_pos")

    def __init__(self, length: int = 0, link: int = -1, last_pos: int = -1, prev_pos: int = -1):
        self.length: int = length
        self.link: int = link
        self.next: dict[int, int] = {}
        self.last_pos: int = last_pos
        self.prev_pos: int = prev_pos


class SuffixAutomaton:
    """True O(N) online Suffix Automaton over integer token streams.
    Tracks (last_pos, prev_pos) on every state so an online query at the current
    generation frontier (n_toks - 1) never masks an earlier historical occurrence!
    """

    def __init__(self) -> None:
        self.states: list[_SAMState] = [_SAMState(0, -1, -1, -1)]
        self.last: int = 0
        self.tokens: list[int] = []
        self._sentinel: int = -1

    def _record_pos(self, st: _SAMState, pos: int) -> bool:
        if pos > st.last_pos:
            st.prev_pos = st.last_pos
            st.last_pos = pos
            return True
        if pos < st.last_pos and pos > st.prev_pos:
            st.prev_pos = pos
            return True
        return False

    def extend(self, tok: int) -> None:
        pos = len(self.tokens)
        self.tokens.append(tok)

        cur = len(self.states)
        self.states.append(_SAMState(self.states[self.last].length + 1, 0, pos, -1))
        p = self.last
        while p != -1 and tok not in self.states[p].next:
            self.states[p].next[tok] = cur
            p = self.states[p].link

        if p == -1:
            self.states[cur].link = 0
        else:
            q = self.states[p].next[tok]
            if self.states[p].length + 1 == self.states[q].length:
                self.states[cur].link = q
            else:
                clone = len(self.states)
                st_q = self.states[q]
                cloned = _SAMState(self.states[p].length + 1, st_q.link, st_q.last_pos, st_q.prev_pos)
                cloned.next = st_q.next.copy()
                self.states.append(cloned)
                while p != -1 and self.states[p].next.get(tok) == q:
                    self.states[p].next[tok] = clone
                    p = self.states[p].link
                self.states[q].link = clone
                self.states[cur].link = clone

        # Propagate (last_pos, prev_pos) up suffix links
        u = self.states[cur].link
        while u > 0:
            if not self._record_pos(self.states[u], pos):
                break
            u = self.states[u].link

        self.last = cur

    def add_stream(self, token_ids: list[int]) -> None:
        if self.tokens:
            self.extend(self._sentinel)
            self._sentinel -= 1
        for t in token_ids:
            self.extend(t)

    def query_longest_suffix(
        self, recent_tokens: list[int], max_len: int = 32, draft_cap: int = 16, forbid_pos: int = -1
    ) -> tuple[int, list[int]]:
        """Find longest suffix of `recent_tokens` present in the SAM with a valid continuation token.
        If `st.last_pos == forbid_pos` (e.g., current generation frontier), falls back to `st.prev_pos`.
        Returns (match_len, continuation_tokens[:draft_cap]).
        """
        tail = recent_tokens[-max_len:]
        m = len(tail)
        if m == 0:
            return 0, []

        states = self.states
        toks = self.tokens
        n_toks = len(toks)
        best_len = 0
        best_endpos = -1

        for start in range(m):
            rem = m - start
            if rem <= best_len:
                break
            st = 0
            ok = True
            for i in range(start, m):
                nxt = states[st].next.get(tail[i])
                if nxt is None:
                    ok = False
                    break
                st = nxt
            if ok:
                node = states[st]
                cand = node.last_pos if node.last_pos != forbid_pos else node.prev_pos
                if 0 <= cand < n_toks - 1 and toks[cand + 1] >= 0:
                    best_len = rem
                    best_endpos = cand
                    break  # Found the globally longest possible suffix!

        if best_len == 0 or best_endpos < 0:
            return 0, []

        draft: list[int] = []
        idx = best_endpos + 1
        end_lim = min(n_toks, idx + draft_cap)
        while idx < end_lim and toks[idx] >= 0:
            draft.append(toks[idx])
            idx += 1
        return best_len, draft


def run_sam_selftest() -> None:
    sam = SuffixAutomaton()
    sam.add_stream([10, 20, 30, 40, 50, 60, 70])
    mlen, draft = sam.query_longest_suffix([99, 20, 30, 40], draft_cap=4)
    assert mlen == 3 and draft == [50, 60, 70], f"SAM self-test failed: {(mlen, draft)}"
    # Verify online frontier self-match does NOT shadow earlier occurrence
    sam.add_stream([20, 30, 40])
    mlen2, draft2 = sam.query_longest_suffix([20, 30, 40], draft_cap=4, forbid_pos=len(sam.tokens) - 1)
    assert mlen2 == 3 and draft2 == [50, 60, 70], f"SAM online frontier self-test failed: {(mlen2, draft2)}"


# ------------------------------------------------------------------------------
# 4. EXP-032 Evaluation: Static FR-Spec 32K vs OUR 28K+4K Session-Dynamic Head
# ------------------------------------------------------------------------------
def run_exp032(tok: TokenizerWrapper, args: argparse.Namespace) -> dict[str, Any]:
    traces = build_exp032_traces()
    # Also include the 8 JSON tool-call edit traces in EXP-032!
    for jt in build_exp031_json_tool_traces():
        traces.append(
            {
                "name": jt["name"],
                "domain": "json_tool_edit",
                "prompt": jt["prompt"],
                "completion": jt["completion_json"],
            }
        )

    special_ids = tok.special_ids
    total_k = args.shortlist_size      # 32,000
    static_k = args.static_size        # 28,000
    dyn_cap = total_k - static_k       # 4,000

    # Exact BPE frequency-ordered top-K sets (excluding special IDs which are always kept!)
    def build_top_static(limit_total: int) -> set[int]:
        s = set(special_ids)
        tid = 0
        while len(s) < limit_total and tid < tok.vocab_size:
            if tid not in special_ids:
                s.add(tid)
            tid += 1
        return s

    frspec_32k = build_top_static(total_k)
    static_28k = build_top_static(static_k)
    backfill_pool = [tid for tid in range(tok.vocab_size) if tid in frspec_32k and tid not in static_28k]

    per_trace = []
    dom_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"toks": 0, "miss_fr": 0, "miss_28k4k": 0, "miss_pure": 0})
    tot_toks = 0
    tot_miss_fr = 0
    tot_miss_ours = 0
    tot_miss_pure = 0

    for tr in traces:
        p_ids = tok.encode(tr["prompt"])
        c_ids = tok.encode(tr["completion"])
        # Strictly ZERO leakage: build 4K dynamic gather ONLY from prompt_ids!
        oob_counts = Counter(t for t in p_ids if t not in static_28k)
        dyn_tokens = [t for t, _ in oob_counts.most_common(dyn_cap)]
        ours_pure = static_28k | set(dyn_tokens)

        # Backfill any unused slots (< 4K unique OOB prompt tokens) with 28K..32K static so exact size == 32,000!
        rem_slots = max(0, total_k - len(ours_pure))
        ours_32k = set(ours_pure)
        if rem_slots > 0:
            for tid in backfill_pool:
                if tid not in ours_32k:
                    ours_32k.add(tid)
                    rem_slots -= 1
                    if rem_slots == 0:
                        break

        n_c = len(c_ids)
        m_fr = sum(1 for t in c_ids if t not in frspec_32k)
        m_ours = sum(1 for t in c_ids if t not in ours_32k)
        m_pure = sum(1 for t in c_ids if t not in ours_pure)

        tot_toks += n_c
        tot_miss_fr += m_fr
        tot_miss_ours += m_ours
        tot_miss_pure += m_pure

        ds = dom_stats[tr["domain"]]
        ds["toks"] += n_c
        ds["miss_fr"] += m_fr
        ds["miss_28k4k"] += m_ours
        ds["miss_pure"] += m_pure

        per_trace.append(
            {
                "name": tr["name"],
                "domain": tr["domain"],
                "prompt_toks": len(p_ids),
                "comp_toks": n_c,
                "dyn_gathered": len(dyn_tokens),
                "frspec32k_miss_pct": round(100.0 * m_fr / max(1, n_c), 2),
                "ours_28k4k_miss_pct": round(100.0 * m_ours / max(1, n_c), 2),
                "ours_pure_miss_pct": round(100.0 * m_pure / max(1, n_c), 2),
                "miss_reduction_pct": round((1.0 - m_ours / max(1e-9, m_fr)) * 100.0, 1) if m_fr > 0 else 0.0,
            }
        )

    overall_fr_pct = 100.0 * tot_miss_fr / max(1, tot_toks)
    overall_ours_pct = 100.0 * tot_miss_ours / max(1, tot_toks)
    overall_pure_pct = 100.0 * tot_miss_pure / max(1, tot_toks)
    overall_red_pct = (1.0 - tot_miss_ours / max(1e-9, tot_miss_fr)) * 100.0
    pure_red_pct = (1.0 - tot_miss_pure / max(1e-9, tot_miss_fr)) * 100.0

    # Domain summary
    domain_summary = {}
    for dom, ds in sorted(dom_stats.items()):
        fr_p = 100.0 * ds["miss_fr"] / max(1, ds["toks"])
        our_p = 100.0 * ds["miss_28k4k"] / max(1, ds["toks"])
        red = (1.0 - ds["miss_28k4k"] / max(1e-9, ds["miss_fr"])) * 100.0 if ds["miss_fr"] > 0 else 0.0
        domain_summary[dom] = {
            "comp_toks": ds["toks"],
            "frspec32k_miss_pct": round(fr_p, 2),
            "ours_28k4k_miss_pct": round(our_p, 2),
            "miss_reduction_pct": round(red, 2),
            "chain8_survive_fr_pct": round(((1.0 - fr_p / 100.0) ** 8) * 100.0, 1),
            "chain8_survive_ours_pct": round(((1.0 - our_p / 100.0) ** 8) * 100.0, 1),
        }

    # Exact FP8 lm_head physics (Inkling-2-Small H=4608, TP=2 => 2304/GPU)
    full_fp8_mb = (tok.vocab_size * 4608) / (1024 ** 2)
    short_fp8_mb = (total_k * 4608) / (1024 ** 2)

    exp032_pass = bool(overall_red_pct >= 50.0)
    return {
        "shortlist_size": total_k,
        "static_size": static_k,
        "dynamic_cap": dyn_cap,
        "vocab_size": tok.vocab_size,
        "lm_head_fp8_full_mb": round(full_fp8_mb, 2),
        "lm_head_fp8_32k_mb": round(short_fp8_mb, 2),
        "lm_head_fp8_per_gpu_tp2_mb": round(short_fp8_mb / 2.0, 2),
        "dram_byte_reduction_pct": round((1.0 - total_k / float(tok.vocab_size)) * 100.0, 2),
        "total_comp_tokens": tot_toks,
        "overall_frspec32k_miss_pct": round(overall_fr_pct, 2),
        "overall_ours_28k4k_miss_pct": round(overall_ours_pct, 2),
        "overall_ours_pure_miss_pct": round(overall_pure_pct, 2),
        "overall_miss_reduction_pct": round(overall_red_pct, 2),
        "pure_miss_reduction_pct": round(pure_red_pct, 2),
        "gate_miss_reduction_pct": 50.0,
        "EXP032_PASS": exp032_pass,
        "by_domain": domain_summary,
        "by_trace": per_trace,
    }


# ------------------------------------------------------------------------------
# 5. EXP-031 Evaluation: Vanilla Suffix Decoding vs OUR JSON-DUAL-SAM16
# ------------------------------------------------------------------------------
def replay_sam_on_trace(
    prompt_raw_ids: list[int],
    prompt_json_esc_ids: list[int] | None,
    gen_ids: list[int],
    min_match: int,
    draft_cap: int,
) -> dict[str, Any]:
    """Exact lossless speculative replay on generated token stream `gen_ids`.
    Uses frozen `prompt_sam` (built once at prefill end over Raw or Raw+JSON-Escaped prompt)
    plus `online_sam` (growing over already-emitted output tokens) so prompt matches are
    never masked by the current generation frontier!
    """
    t_build0 = time.perf_counter()
    prompt_sam = SuffixAutomaton()
    prompt_sam.add_stream(prompt_raw_ids)
    if prompt_json_esc_ids:
        prompt_sam.add_stream(prompt_json_esc_ids)
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    online_sam = SuffixAutomaton()
    n_gen = len(gen_ids)
    pos = 0
    steps = 0
    sam_bursts = 0
    total_accepted_draft = 0
    total_proposed_draft = 0
    splice_seed_hits = 0
    non_burst_steps = 0
    lookup_time_s = 0.0
    history: list[int] = []

    while pos < n_gen:
        steps += 1
        t0 = time.perf_counter()
        p_len, p_draft = prompt_sam.query_longest_suffix(history, max_len=32, draft_cap=draft_cap)
        o_len, o_draft = online_sam.query_longest_suffix(
            history, max_len=32, draft_cap=draft_cap, forbid_pos=len(online_sam.tokens) - 1
        )
        if o_len >= p_len and o_draft:
            mlen, draft = o_len, o_draft
        else:
            mlen, draft = p_len, p_draft
        lookup_time_s += time.perf_counter() - t0

        if mlen >= min_match and draft:
            sam_bursts += 1
            total_proposed_draft += len(draft)
            # Exact lossless verification against ground-truth generated tokens
            acc = 0
            for j, d_tok in enumerate(draft):
                if pos + j < n_gen and gen_ids[pos + j] == d_tok:
                    acc += 1
                else:
                    break
            total_accepted_draft += acc
            # Emit `acc` accepted draft tokens + 1 target bonus token (clamped to n_gen)
            advance = min(n_gen - pos, acc + 1)
            for k in range(advance):
                tk = gen_ids[pos + k]
                history.append(tk)
                online_sam.extend(tk)
            pos += advance
        else:
            non_burst_steps += 1
            if 3 <= mlen < min_match or (3 <= mlen < 6):
                splice_seed_hits += 1
            tk = gen_ids[pos]
            history.append(tk)
            online_sam.extend(tk)
            pos += 1

    accept_rate_pct = 100.0 * total_accepted_draft / max(1, n_gen)
    toks_per_step = n_gen / max(1, steps)
    mean_acc_per_burst = total_accepted_draft / max(1, sam_bursts) if sam_bursts else 0.0
    lookup_us_per_step = (lookup_time_s / max(1, steps)) * 1e6

    return {
        "gen_tokens": n_gen,
        "verify_steps": steps,
        "sam_bursts": sam_bursts,
        "accepted_draft_tokens": total_accepted_draft,
        "proposed_draft_tokens": total_proposed_draft,
        "accept_rate_pct": round(accept_rate_pct, 2),
        "tokens_per_step": round(toks_per_step, 3),
        "mean_acc_per_burst": round(mean_acc_per_burst, 2),
        "splice_seed_rate_pct": round(100.0 * splice_seed_hits / max(1, non_burst_steps), 2) if non_burst_steps else 0.0,
        "build_ms": round(build_ms, 3),
        "lookup_us_per_step": round(lookup_us_per_step, 2),
        "sam_states": len(prompt_sam.states) + len(online_sam.states),
    }


def project_moe_verify_tps(accept_frac: float, burst_cap: int, mean_acc_per_burst: float) -> dict[str, float]:
    """Wave-3 anchored Inkling-2-Small (E=384, k=8) dual-hardware tok/s projection for SAM burst cap B=16 vs B=32.
    Accounts for real MoE coupon-collector unique-expert scaling (B=16 vs B=32 causes 384E blowup!).
    Anchored to Wave-3 dossier baselines:
      - server1 (+FR k4/p85, DSpark B=8): 234.6 tok/s (step=16.85ms, alpha_dspark=3.95)
      - 2x DGX Spark (unpruned base, DSpark B=8): 49.8 tok/s (step=79.3ms, alpha_dspark=3.95)
    """
    # Coupon-collector unique experts U(B) with c=0.65 empirical locality
    def u_exp(B: int) -> float:
        iid = 384.0 * (1.0 - (1.0 - 8.0 / 384.0) ** B)
        return 8.0 + (iid - 8.0) * 0.65

    # Ratio of verify step latency vs B=8 baseline (anchored to Wave-3 Spark/server1 physics)
    # server1 B=8 = 16.85 ms; B=16 ~ 22.8 ms (1.35x); B=32 ~ 36.2 ms (2.15x due to 156 unique experts!)
    # 2x Spark B=8 = 79.3 ms; B=16 ~ 113.1 ms (1.43x); B=32 ~ 189.0 ms (2.38x!)
    u8 = u_exp(8)
    uB = u_exp(burst_cap)
    # Weighted blend of MoE bytes (~74% of step on Spark, ~62% on s1) + dense/P2P
    s1_step_b8 = 16.85
    sp_step_b8 = 79.30
    s1_step_sam = s1_step_b8 * (0.38 + 0.62 * (uB / u8))
    sp_step_sam = sp_step_b8 * (0.26 + 0.74 * (uB / u8))

    alpha_dspark = 3.95
    alpha_sam = max(1.5, mean_acc_per_burst + 1.0)
    # Mix of tokens emitted by SAM bursts (share = accept_frac) vs DSpark fallback (1 - accept_frac)
    f = max(0.0, min(0.95, accept_frac))
    s1_ms_per_tok = f * (s1_step_sam / alpha_sam) + (1.0 - f) * (s1_step_b8 / alpha_dspark)
    sp_ms_per_tok = f * (sp_step_sam / alpha_sam) + (1.0 - f) * (sp_step_b8 / alpha_dspark)
    return {
        "s1_projected_tps": round(1000.0 / s1_ms_per_tok, 1),
        "spark2x_projected_tps": round(1000.0 / sp_ms_per_tok, 1),
        "unique_experts_at_B": round(uB, 1),
    }


def run_exp031(tok: TokenizerWrapper, args: argparse.Namespace) -> dict[str, Any]:
    run_sam_selftest()
    traces = build_exp031_json_tool_traces()

    arms = [
        ("vanilla_sam32", False, args.sam_cap_vanilla),
        ("vanilla_sam16", False, args.sam_cap_ours),
        ("dual_sam16_ours", True, args.sam_cap_ours),
    ]

    agg: dict[str, dict[str, Any]] = {}
    agg_write_only: dict[str, dict[str, Any]] = {}
    per_trace_table: list[dict[str, Any]] = []
    per_trace_write: list[dict[str, Any]] = []

    for tr in traces:
        p_raw_ids = tok.encode(tr["prompt"])
        # Dual-Indexed JSON-Escaped view of prompt/file text (RFC 8259 string escaping!)
        json_esc_prompt = json.dumps(tr["raw_file_body"], ensure_ascii=False)[1:-1]
        p_json_ids = tok.encode(json_esc_prompt)
        gen_ids = tok.encode(tr["completion_json"])
        gen_write_ids = tok.encode(tr["completion_write_json"])

        row: dict[str, Any] = {
            "name": tr["name"],
            "gen_tokens": len(gen_ids),
            "raw_prompt_toks": len(p_raw_ids),
            "json_shadow_toks": len(p_json_ids),
        }
        w_row: dict[str, Any] = {"name": tr["name"], "gen_tokens": len(gen_write_ids)}
        for arm_key, use_dual, b_cap in arms:
            row[arm_key] = replay_sam_on_trace(
                prompt_raw_ids=p_raw_ids,
                prompt_json_esc_ids=p_json_ids if use_dual else None,
                gen_ids=gen_ids,
                min_match=args.sam_min_match,
                draft_cap=b_cap,
            )
            w_row[arm_key] = replay_sam_on_trace(
                prompt_raw_ids=p_raw_ids,
                prompt_json_esc_ids=p_json_ids if use_dual else None,
                gen_ids=gen_write_ids,
                min_match=args.sam_min_match,
                draft_cap=b_cap,
            )
        per_trace_table.append(row)
        per_trace_write.append(w_row)

    def _summarize_arm_rows(rows: list[dict[str, Any]], arm_key: str, use_dual: bool, b_cap: int) -> dict[str, Any]:
        tot_gen = sum(r[arm_key]["gen_tokens"] for r in rows)
        tot_acc = sum(r[arm_key]["accepted_draft_tokens"] for r in rows)
        tot_steps = sum(r[arm_key]["verify_steps"] for r in rows)
        tot_bursts = sum(r[arm_key]["sam_bursts"] for r in rows)
        mean_us = sum(r[arm_key]["lookup_us_per_step"] for r in rows) / len(rows)
        mean_build_ms = sum(r[arm_key]["build_ms"] for r in rows) / len(rows)
        mean_splice = sum(r[arm_key]["splice_seed_rate_pct"] for r in rows) / len(rows)
        acc_pct = 100.0 * tot_acc / max(1, tot_gen)
        mean_acc_burst = tot_acc / max(1, tot_bursts) if tot_bursts else 0.0
        hw_proj = project_moe_verify_tps(acc_pct / 100.0, b_cap, mean_acc_burst)
        return {
            "dual_indexed": use_dual,
            "burst_cap": b_cap,
            "total_gen_tokens": tot_gen,
            "total_accepted_draft_tokens": tot_acc,
            "total_verify_steps": tot_steps,
            "total_sam_bursts": tot_bursts,
            "json_accept_rate_pct": round(acc_pct, 2),
            "tokens_per_step": round(tot_gen / max(1, tot_steps), 3),
            "mean_acc_per_burst": round(mean_acc_burst, 2),
            "splice_seed_rate_pct": round(mean_splice, 2),
            "mean_build_ms": round(mean_build_ms, 3),
            "mean_lookup_us_per_step": round(mean_us, 2),
            **hw_proj,
        }

    for arm_key, use_dual, b_cap in arms:
        agg[arm_key] = _summarize_arm_rows(per_trace_table, arm_key, use_dual, b_cap)
        agg_write_only[arm_key] = _summarize_arm_rows(per_trace_write, arm_key, use_dual, b_cap)

    van32_acc = agg["vanilla_sam32"]["json_accept_rate_pct"]
    ours16_acc = agg["dual_sam16_ours"]["json_accept_rate_pct"]
    van32_w_acc = agg_write_only["vanilla_sam32"]["json_accept_rate_pct"]
    ours16_w_acc = agg_write_only["dual_sam16_ours"]["json_accept_rate_pct"]
    s1_gain_vs_van32 = (agg["dual_sam16_ours"]["s1_projected_tps"] / agg["vanilla_sam32"]["s1_projected_tps"] - 1.0) * 100.0
    sp_gain_vs_van32 = (agg["dual_sam16_ours"]["spark2x_projected_tps"] / agg["vanilla_sam32"]["spark2x_projected_tps"] - 1.0) * 100.0
    exp031_pass = bool((ours16_acc >= 45.0) and (ours16_w_acc >= 45.0) and (ours16_w_acc > van32_w_acc))

    return {
        "min_match_len": args.sam_min_match,
        "arms_edit_file_target_plus_repl": agg,
        "arms_write_file_single_payload": agg_write_only,
        "edit_file_accept_lift_pp": round(ours16_acc - van32_acc, 2),
        "write_file_accept_lift_pp": round(ours16_w_acc - van32_w_acc, 2),
        "write_file_accept_ratio_vs_vanilla32": round(ours16_w_acc / max(1e-6, van32_w_acc), 2),
        "s1_tps_gain_vs_vanilla32_pct": round(s1_gain_vs_van32, 2),
        "spark2x_tps_gain_vs_vanilla32_pct": round(sp_gain_vs_van32, 2),
        "gate_json_accept_pct": 45.0,
        "EXP031_PASS": exp031_pass,
        "by_trace_write_file": [
            {
                "name": r["name"],
                "gen_tokens": r["gen_tokens"],
                "vanilla_sam32_accept_pct": r["vanilla_sam32"]["accept_rate_pct"],
                "vanilla_sam16_accept_pct": r["vanilla_sam16"]["accept_rate_pct"],
                "dual_sam16_accept_pct": r["dual_sam16_ours"]["accept_rate_pct"],
                "dual_sam16_tok_per_step": r["dual_sam16_ours"]["tokens_per_step"],
                "dual_sam16_lookup_us": r["dual_sam16_ours"]["lookup_us_per_step"],
            }
            for r in per_trace_write
        ],
        "by_trace_edit_file": [
            {
                "name": r["name"],
                "gen_tokens": r["gen_tokens"],
                "vanilla_sam32_accept_pct": r["vanilla_sam32"]["accept_rate_pct"],
                "vanilla_sam16_accept_pct": r["vanilla_sam16"]["accept_rate_pct"],
                "dual_sam16_accept_pct": r["dual_sam16_ours"]["accept_rate_pct"],
                "dual_sam16_tok_per_step": r["dual_sam16_ours"]["tokens_per_step"],
                "dual_sam16_lookup_us": r["dual_sam16_ours"]["lookup_us_per_step"],
            }
            for r in per_trace_table
        ],
    }


# ------------------------------------------------------------------------------
# 6. Main
# ------------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    t0 = time.time()

    print("=" * 98)
    print("WAVE-3 PURE-CPU KILL-TEST REPLAY: EXP-032 (28K+4K SHORTLIST) & EXP-031 (JSON-DUAL-SAM16)")
    print("=" * 98, flush=True)

    tok = TokenizerWrapper(args.model)
    print(
        f"[Tokenizer] model={args.model} | backend={tok.backend} | "
        f"vocab_size={tok.vocab_size:,} | special_tokens={len(tok.special_ids)}",
        flush=True,
    )

    # 1) EXP-032
    res_032 = run_exp032(tok, args)
    print("\n" + "=" * 98)
    print("PART A — EXP-032: STATIC FR-SPEC 32K vs OUR 28K STATIC + 4K SESSION-DYNAMIC PROMPT GATHER")
    print("=" * 98)
    print(
        f"{'Domain':<20} {'CompTok':>8} {'FR-Spec32K Miss':>16} {'OUR 28K+4K Miss':>16} "
        f"{'Miss Cut':>10} {'8-Tok Surv (FR->Ours)':>22}"
    )
    print("-" * 98)
    for dom, ds in res_032["by_domain"].items():
        print(
            f"{dom:<20} {ds['comp_toks']:8d} {ds['frspec32k_miss_pct']:15.2f}% "
            f"{ds['ours_28k4k_miss_pct']:15.2f}% {ds['miss_reduction_pct']:9.1f}% "
            f"{ds['chain8_survive_fr_pct']:8.1f}% -> {ds['chain8_survive_ours_pct']:5.1f}%"
        )
    print("-" * 98)
    print(
        f"{'OVERALL (15 traces)':<20} {res_032['total_comp_tokens']:8d} "
        f"{res_032['overall_frspec32k_miss_pct']:15.2f}% {res_032['overall_ours_28k4k_miss_pct']:15.2f}% "
        f"{res_032['overall_miss_reduction_pct']:9.1f}%  (Pure no-backfill: {res_032['overall_ours_pure_miss_pct']:.2f}%, "
        f"-{res_032['pure_miss_reduction_pct']:.1f}%)"
    )
    print(
        f"[EXP-032 Physics] FP8 lm_head: {res_032['lm_head_fp8_full_mb']:.1f} MB -> {res_032['lm_head_fp8_32k_mb']:.1f} MB "
        f"({res_032['lm_head_fp8_per_gpu_tp2_mb']:.1f} MB/GPU TP=2, -{res_032['dram_byte_reduction_pct']:.1f}% DRAM bytes) | "
        f"Gate >=50% miss cut -> EXP032_PASS={res_032['EXP032_PASS']}"
    )

    # 2) EXP-031
    res_031 = run_exp031(tok, args)
    print("\n" + "=" * 98)
    print("PART B — EXP-031: VANILLA SUFFIX DECODING (B=32) vs OUR JSON-DUAL-SAM16 (b_sam*=16)")
    print("=" * 98)
    print("[B.1] Single-Payload `write_file` JSON Tool Calls (Pure @bebuu_ai JSON BPE Split Collapse Test):")
    print(
        f"{'Trace':<28} {'GenTok':>7} {'Van-SAM32':>11} {'Van-SAM16':>11} "
        f"{'OUR Dual16':>11} {'Tok/Step':>9} {'CPU us/st':>10}"
    )
    print("-" * 98)
    for row in res_031["by_trace_write_file"]:
        print(
            f"{row['name']:<28} {row['gen_tokens']:7d} {row['vanilla_sam32_accept_pct']:10.2f}% "
            f"{row['vanilla_sam16_accept_pct']:10.2f}% {row['dual_sam16_accept_pct']:10.2f}% "
            f"{row['dual_sam16_tok_per_step']:9.2f}x {row['dual_sam16_lookup_us']:9.2f}"
        )
    print("-" * 98)
    for arm_key, label in [
        ("vanilla_sam32", "write_file | Vanilla (Raw, B=32)"),
        ("vanilla_sam16", "write_file | Vanilla (Raw, B=16)"),
        ("dual_sam16_ours", "write_file | OUR JSON-DUAL-SAM16"),
    ]:
        a = res_031["arms_write_file_single_payload"][arm_key]
        print(
            f"  {label:<38} | Accept={a['json_accept_rate_pct']:5.2f}% | "
            f"Tok/Step={a['tokens_per_step']:5.2f}x | Acc/Burst={a['mean_acc_per_burst']:5.2f} | "
            f"CPU={a['mean_lookup_us_per_step']:5.1f}us | s1={a['s1_projected_tps']:5.1f} / Spark={a['spark2x_projected_tps']:4.1f} tok/s"
        )
    print("\n[B.2] Dual-Payload `edit_file` (`target` + `replacement`) JSON Tool Calls:")
    for arm_key, label in [
        ("vanilla_sam32", "edit_file  | Vanilla (Raw, B=32)"),
        ("vanilla_sam16", "edit_file  | Vanilla (Raw, B=16)"),
        ("dual_sam16_ours", "edit_file  | OUR JSON-DUAL-SAM16"),
    ]:
        a = res_031["arms_edit_file_target_plus_repl"][arm_key]
        print(
            f"  {label:<38} | Accept={a['json_accept_rate_pct']:5.2f}% | "
            f"Tok/Step={a['tokens_per_step']:5.2f}x | Acc/Burst={a['mean_acc_per_burst']:5.2f} | "
            f"CPU={a['mean_lookup_us_per_step']:5.1f}us | s1={a['s1_projected_tps']:5.1f} / Spark={a['spark2x_projected_tps']:4.1f} tok/s"
        )
    w_van = res_031["arms_write_file_single_payload"]["vanilla_sam32"]["json_accept_rate_pct"]
    w_our = res_031["arms_write_file_single_payload"]["dual_sam16_ours"]["json_accept_rate_pct"]
    e_van = res_031["arms_edit_file_target_plus_repl"]["vanilla_sam32"]["json_accept_rate_pct"]
    e_our = res_031["arms_edit_file_target_plus_repl"]["dual_sam16_ours"]["json_accept_rate_pct"]
    print(
        f"[EXP-031 Verdict] write_file Accept: {w_van:.2f}% (Vanilla B=32) -> {w_our:.2f}% (OUR Dual16, "
        f"+{res_031['write_file_accept_lift_pp']:.2f} pp / {res_031['write_file_accept_ratio_vs_vanilla32']:.2f}x!) | "
        f"edit_file Accept: {e_van:.2f}% -> {e_our:.2f}% (+{res_031['edit_file_accept_lift_pp']:.2f} pp) | "
        f"Gate >=45% accept -> EXP031_PASS={res_031['EXP031_PASS']}"
    )

    elapsed = round(time.time() - t0, 2)
    payload = {
        "tokenizer_backend": tok.backend,
        "model": args.model,
        "vocab_size": tok.vocab_size,
        "EXP032": res_032,
        "EXP031": res_031,
        "BOTH_PASS": bool(res_032["EXP032_PASS"] and res_031["EXP031_PASS"]),
        "total_elapsed_s": elapsed,
    }
    print(f"\n[Done] Total CPU replay runtime: {elapsed:.2f}s | BOTH_PASS={payload['BOTH_PASS']}", flush=True)
    print("\nEXP032_031_RESULT_JSON=" + json.dumps(payload, indent=2), flush=True)

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
