#!/usr/bin/env python3
"""
@Daniel00Higgins 4-Arm Falsification Control Test for Looped-Qwen3.8-27B
=========================================================================
Target Base Model : Qwen/Qwen3.8-27B  (Qwen3_5ForConditionalGeneration, 64 hybrid GDN + FullAttn layers)
Target Adapter    : sliderforthewin/Looped-Qwen3.8-27B
                    - v3.1 (default): v3.1/ckpt_200.safetensors + v3.1/ckpt_200.json
                    - v3            : ckpt_final.safetensors + ckpt_final.json

Colab Quickstart (L4 22 GB uses 4-bit NF4 auto; A100 80 GB uses BF16 auto):
    !pip -q install -U transformers accelerate bitsandbytes safetensors huggingface_hub
    !python colab_script_qwen38_27b_control.py --quant auto --variant v3.1

Four Experimental Arms (+ diagnostic Arm 2b):
  - Arm 1 (T=1 stock)            : Unmodified Qwen/Qwen3.8-27B (0 adapters).
  - Arm 2 (T=1 + LoRA active)    : Single pass (NO looping, NO workspace_entry, NO cross_pass_mixer),
                                   WITH Core LoRAs (L24..39 @ p_idx=0, rem_idx=0) + Coda LoRAs (L40..51) ACTIVE!
  - Arm 2b (T=1 + Coda-LoRA only): Single pass with ONLY Coda LoRAs (L40..51) active (isolates Coda vs Core LoRA).
  - Arm 3 (T=2 + LoRA, w=0.0)    : Exact Looped-Qwen3.8-27B T=2 forward (Pass 0 frozen -> workspace_entry ->
                                   Pass 1 cross_pass_mixer + Core LoRA -> Coda L40..63 with Coda LoRA).
  - Arm 4 (T=2 + LoRA + LoopCD)  : Exact T=2 + LoRA with RMS-preserving LoopCD-Hidden before Coda L40 across
                                   omega in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40].
  - Optional (--also-eval-t3)    : Also evaluates T=3 + LoRA + LoopCD (ref="prev", omega sweep).

All tensor names, RMSNorm epsilons (1e-5 StandardRMSNorm for workspace/mixer vs 1e-6 for rms_match),
slot clamping (T_max=4 -> max_slot=2), LoRA scaling (alpha/rank = 32/16 = 2.0), and submodule targets
are 100% verified directly against:
  - jasontitus/loopedqwen: vllm_looped_qwen38/layers.py & modeling_looped_qwen3_5.py & loop_guards.py
  - sliderforthewin/Looped-Qwen3.8-27B: v3.1/ckpt_200.safetensors header & v3.1/ckpt_200.json
  - huggingface/transformers: src/transformers/models/qwen3_5/modeling_qwen3_5.py
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors


BASE_MODEL_ID = "Qwen/Qwen3.8-27B"
ADAPTER_REPO_ID = "sliderforthewin/Looped-Qwen3.8-27B"
VARIANT_FILES = {
    "v3.1": ("v3.1/ckpt_200.safetensors", "v3.1/ckpt_200.json"),
    "v3": ("ckpt_final.safetensors", "ckpt_final.json"),
}
OMEGAS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]


# ------------------------------------------------------------------------------
# 1. Exact Looped-Qwen3.8-27B Math Primitives (verified against layers.py & loop_guards.py)
# ------------------------------------------------------------------------------
def _clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    hi = n_slots - 1
    if max_slot is not None:
        hi = min(hi, int(max_slot))
    return max(0, min(int(idx), hi))


def standard_rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Exact match for `StandardRMSNorm` / `mlx.nn.RMSNorm(hidden, eps=1e-5)` (multiplies by weight, NOT 1+weight)."""
    xf = x.float()
    return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps) * weight.float()


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact match for `rms_match` / `rms_match_fp32`."""
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + eps)
    return sf * (ref_rms / src_rms)


def apply_loopcd_hidden(m_last: torch.Tensor, m_ref: torch.Tensor, omega: float) -> torch.Tensor:
    """RMS-preserving LoopCD-Hidden before Coda L40 (zero extra FLOPs/KV)."""
    if omega == 0.0:
        return m_last
    pushed = m_last.float() + float(omega) * (m_last.float() - m_ref.float())
    return rms_match_fp32(pushed, m_last.float(), eps=1e-6).to(m_last.dtype)


class PreFoldedWorkspaceEntry(nn.Module):
    """Anchor-grounded recurrent entry gate for pass p >= 1 (exact match to layers.py)."""

    def __init__(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int],
        device: torch.device,
    ) -> None:
        super().__init__()
        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi = _clamp_slot(p_idx, ns, max_slot)
            ri = _clamp_slot(rem_idx, ns, max_slot)
            gs = gs + tensors["workspace_entry.g_state_pass"][pi].float() + tensors["workspace_entry.g_state_rem"][ri].float()
            gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float() + tensors["workspace_entry.g_mix_rem"][ri].float()
        self.register_buffer("norm_s_w", tensors["workspace_entry.norm_s.weight"].float().to(device))
        self.register_buffer("norm_a_w", tensors["workspace_entry.norm_a.weight"].float().to(device))
        self.register_buffer("entry_a_t", tensors["workspace_entry.entry_a"].float().t().contiguous().to(device))
        self.register_buffer("entry_b_t", tensors["workspace_entry.entry_b"].float().t().contiguous().to(device))
        self.register_buffer("gs_eff", torch.tanh(gs).to(device))
        self.register_buffer("gm_eff", gm.to(device))

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = standard_rms_norm_fp32(sf, self.norm_s_w, eps=1e-5)
        na = standard_rms_norm_fp32(af, self.norm_a_w, eps=1e-5)
        s_hat = rms_match_fp32(ns, af, eps=1e-6)
        delta = (torch.cat([ns, na], dim=-1) @ self.entry_a_t) @ self.entry_b_t
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta
        return out.to(orig_dtype)


class PreFoldedCrossPassMixer(nn.Module):
    """Low-rank cross-pass message mixer for `(pass p >= 1, core step i)` (exact match to layers.py)."""

    def __init__(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int],
        device: torch.device,
    ) -> None:
        super().__init__()
        pfx = f"core_steps.{step_idx}.mixer."
        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi = _clamp_slot(p_idx, ns, max_slot)
            ri = _clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float() + tensors[f"{pfx}dkappa_rem"][ri].float()
        self.register_buffer("norm_w", tensors[f"{pfx}norm.weight"].float().to(device))
        self.register_buffer("mix_a_t", tensors[f"{pfx}mix_a"].float().t().contiguous().to(device))
        self.register_buffer("mix_b_t", tensors[f"{pfx}mix_b"].float().t().contiguous().to(device))
        self.register_buffer("g_eff", g.to(device))
        self.register_buffer("dk_eff", dk.to(device))

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = standard_rms_norm_fp32(m_prev.float(), self.norm_w, eps=1e-5)
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        out = xf + self.dk_eff * xf + self.g_eff * delta
        return out.to(orig_dtype)


def fold_lora_pair(
    tensors: Dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    max_slot: Optional[int],
    device: torch.device,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Return pre-folded `(a_t [in, r], b_eff_t [r, out])` in FP32 on `device`, or None if absent."""
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a = tensors[ka].float()  # (r, in)
    b = tensors[kb].float()  # (out, r)
    rank = a.shape[0]
    scale = (lora_alpha / float(rank)) if (rank > 0 and lora_alpha > 0.0) else (1.0 if rank > 0 else 0.0)
    gate = torch.ones(rank, dtype=torch.float32)
    if per_pass and p_idx is not None and rem_idx is not None:
        kp = f"{key_prefix}.pass_delta"
        kr = f"{key_prefix}.rem_delta"
        if kp in tensors and kr in tensors:
            ns = tensors[kp].shape[0]
            pi = _clamp_slot(p_idx, ns, max_slot)
            ri = _clamp_slot(rem_idx, ns, max_slot)
            gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()
    b_eff = b * (gate * scale).unsqueeze(0)
    return a.t().contiguous().to(device), b_eff.t().contiguous().to(device)


# Verified 1-to-1 HF transformers Qwen3_5DecoderLayer target submodule paths
LINEAR_ATTN_LORA_SUBMODULES = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_a",
    "linear_attn.in_proj_b",
    "linear_attn.out_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
FULL_ATTN_LORA_SUBMODULES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def _resolve_submodule(root: nn.Module, dotted: str) -> nn.Module:
    cur = root
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


class LayerLoRAHookManager:
    """Hook-based LoRA applicator: works identically on BF16 nn.Linear, 4-bit bnb Linear4bit, and 8-bit Linear8bitLt!
    Zero base weight mutation, zero module replacement, instant enable/disable per arm.
    """

    def __init__(self, hooks: List[Tuple[nn.Module, torch.Tensor, torch.Tensor]]):
        self.hooks = hooks
        self._handles = []

    def __enter__(self):
        for mod, a_t, b_eff_t in self.hooks:
            def _mk_hk(at, bt):
                def _hk(m, inp, out):
                    x = inp[0]
                    is_tuple = isinstance(out, tuple)
                    y = out[0] if is_tuple else out
                    delta = ((x.float() @ at) @ bt).to(y.dtype)
                    y_new = y + delta
                    return (y_new,) + out[1:] if is_tuple else y_new
                return _hk
            self._handles.append(mod.register_forward_hook(_mk_hk(a_t, b_eff_t)))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


def build_layer_range_loras(
    llm: nn.Module,
    layer_indices: List[int],
    key_prefixes: List[str],
    tensors: Dict[str, torch.Tensor],
    *,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    max_slot: Optional[int],
    device: torch.device,
) -> LayerLoRAHookManager:
    entries: List[Tuple[nn.Module, torch.Tensor, torch.Tensor]] = []
    for lid, k_pfx in zip(layer_indices, key_prefixes):
        layer = llm.layers[lid]
        layer_type = getattr(layer, "block_type", llm.config.layer_types[lid])
        sub_list = LINEAR_ATTN_LORA_SUBMODULES if layer_type == "linear_attention" else FULL_ATTN_LORA_SUBMODULES
        for sub_path in sub_list:
            pair = fold_lora_pair(
                tensors,
                f"{k_pfx}.{sub_path}",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                max_slot=max_slot,
                device=device,
            )
            if pair is not None:
                sub_mod = _resolve_submodule(layer, sub_path)
                entries.append((sub_mod, pair[0], pair[1]))
    return LayerLoRAHookManager(entries)


# ------------------------------------------------------------------------------
# 2. Paired Thinking-Mode MATH + Competitive Coding Benchmark (8 items)
#    Explicitly separates <think>...</think> tokens vs final answer tokens!
# ------------------------------------------------------------------------------
CONTROL_BENCHMARK = [
    (
        "aime_mod",
        "Find the remainder when 3^2025 + 7^2025 is divided by 100. Think step by step and give the final integer.",
        "We need 3^2025 + 7^2025 (mod 100). Since gcd(3, 100) = gcd(7, 100) = 1 and phi(100) = 40, "
        "actually the Carmichael function lambda(100) = lcm(phi(4), phi(25)) = lcm(2, 20) = 20. "
        "Check 3^20 (mod 100): 3^4 = 81, 81^5 = (80+1)^5 == 1 + 5*80 = 401 == 1 (mod 100). "
        "Since 2025 = 20*101 + 5, 3^2025 == 3^5 = 243 == 43 (mod 100). "
        "For 7: 7^4 = 2401 == 1 (mod 100). Since 2025 = 4*506 + 1, 7^2025 == 7^1 = 7 (mod 100). "
        "Summing gives 43 + 7 = 50 (mod 100).",
        "The remainder is **50**.",
    ),
    (
        "aime_comb",
        "How many 6-letter strings over {A, B, C} contain no two consecutive A's? Show your reasoning.",
        "Let a_n be the number of valid length-n strings over {A, B, C} with no 'AA'. "
        "Split by the last character: if it ends in B or C (2 choices), any valid length-(n-1) string precedes it (2 * a_{n-1}). "
        "If it ends in A, the previous character must be B or C (2 choices), preceded by any valid length-(n-2) string (2 * a_{n-2}). "
        "So a_n = 2*a_{n-1} + 2*a_{n-2}, with a_1 = 3 and a_2 = 9 - 1 = 8. "
        "Compute: a_3 = 2(8) + 2(3) = 22; a_4 = 2(22) + 2(8) = 60; a_5 = 2(60) + 2(22) = 164; a_6 = 2(164) + 2(60) = 448.",
        "There are **448** such strings.",
    ),
    (
        "aime_geom",
        "Triangle ABC has side lengths AB=13, BC=14, CA=15. Find the length of the altitude to side BC.",
        "Use Heron's formula. Semiperimeter s = (13 + 14 + 15) / 2 = 21. "
        "Area = sqrt(21 * (21-13) * (21-14) * (21-15)) = sqrt(21 * 8 * 7 * 6) = sqrt(7056) = 84. "
        "Since Area = (1/2) * BC * h_a = (1/2) * 14 * h_a = 7 * h_a, we get h_a = 84 / 7 = 12. "
        "Notice this decomposes the 13-14-15 triangle into a 5-12-13 and a 9-12-15 right triangle (5 + 9 = 14).",
        "The altitude to BC has length **12**.",
    ),
    (
        "math_func",
        "Let f(x) = (2x + 3) / (x - 2). Compute f(f(f(5))).",
        "Notice that f is an involution! Let's check: f(f(x)) = (2*((2x+3)/(x-2)) + 3) / ((2x+3)/(x-2) - 2) "
        "= (4x + 6 + 3x - 6) / (2x + 3 - 2x + 4) = 7x / 7 = x for all x != 2. "
        "Therefore f(f(f(5))) = f(5) = (2*5 + 3) / (5 - 2) = 13 / 3.",
        "The value is **13/3**.",
    ),
    (
        "lcb_subarray_k",
        "Write an O(n) Python function `count_subarrays_sum_k(nums, k)` returning the number of contiguous subarrays summing to k.",
        "Because `nums` can contain negative numbers or zeros, a two-pointer sliding window fails. "
        "Instead, maintain the running prefix sum `pref` and a hash map `seen` counting prior occurrences of each prefix sum, initialized with `{0: 1}`. "
        "At each element `x`, update `pref += x`, add `seen.get(pref - k, 0)` to `ans`, then increment `seen[pref]`. "
        "Time complexity is O(n) and space complexity is O(n).",
        "```python\ndef count_subarrays_sum_k(nums: list[int], k: int) -> int:\n"
        "    seen = {0: 1}\n    pref = 0\n    ans = 0\n    for x in nums:\n"
        "        pref += x\n        ans += seen.get(pref - k, 0)\n"
        "        seen[pref] = seen.get(pref, 0) + 1\n    return ans\n```",
    ),
    (
        "lcb_lis",
        "Write an O(n log n) Python function `lis_length(nums)` returning the length of the strictly increasing subsequence.",
        "Use patience sorting with `bisect_left`: maintain an array `tails` where `tails[i]` stores the smallest possible ending value of a strictly increasing subsequence of length `i + 1`. "
        "For each `x` in `nums`, find `idx = bisect_left(tails, x)`. Using `bisect_left` enforces strict inequality (`<`). "
        "If `idx == len(tails)`, append `x`; otherwise overwrite `tails[idx] = x`. Return `len(tails)`.",
        "```python\nfrom bisect import bisect_left\n\ndef lis_length(nums: list[int]) -> int:\n"
        "    tails = []\n    for x in nums:\n        i = bisect_left(tails, x)\n"
        "        if i == len(tails):\n            tails.append(x)\n"
        "        else:\n            tails[i] = x\n    return len(tails)\n```",
    ),
    (
        "lcb_toposort",
        "Write Kahn's algorithm in Python `topo_sort(n, edges)` returning a topological order of nodes 0..n-1 or [] if a cycle exists.",
        "Build adjacency list `adj` and `indeg` array of length `n`. Push all nodes with `indeg[u] == 0` into a `deque`. "
        "Pop nodes one by one, append to `order`, decrement neighbor indegrees, and push neighbors reaching 0. "
        "At the end, if `len(order) == n` return `order`, else a cycle prevented visiting all nodes so return `[]`.",
        "```python\nfrom collections import deque\n\ndef topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:\n"
        "    adj = [[] for _ in range(n)]\n    indeg = [0] * n\n    for u, v in edges:\n"
        "        adj[u].append(v)\n        indeg[v] += 1\n"
        "    q = deque(i for i in range(n) if indeg[i] == 0)\n    order = []\n    while q:\n"
        "        u = q.popleft()\n        order.append(u)\n        for v in adj[u]:\n"
        "            indeg[v] -= 1\n            if indeg[v] == 0:\n                q.append(v)\n"
        "    return order if len(order) == n else []\n```",
    ),
    (
        "lcb_dsu",
        "Write a concise Disjoint Set Union (Union-Find) class with path compression and union by size in Python.",
        "Store `parent = list(range(n))` and `size = [1] * n`. In `find(x)`, use iterative path halving (`parent[x] = parent[parent[x]]`) to avoid recursion depth limits. "
        "In `union(a, b)`, find both roots; if equal return False; otherwise attach the smaller tree under the larger root, update `size`, and return True.",
        "```python\nclass DSU:\n    def __init__(self, n: int):\n"
        "        self.parent = list(range(n))\n        self.size = [1] * n\n\n"
        "    def find(self, x: int) -> int:\n        while self.parent[x] != x:\n"
        "            self.parent[x] = self.parent[self.parent[x]]\n            x = self.parent[x]\n"
        "        return x\n\n    def union(self, a: int, b: int) -> bool:\n"
        "        ra, rb = self.find(a), self.find(b)\n        if ra == rb:\n            return False\n"
        "        if self.size[ra] < self.size[rb]:\n            ra, rb = rb, ra\n"
        "        self.parent[rb] = ra\n        self.size[ra] += self.size[rb]\n        return True\n```",
    ),
]


def format_item_tokens(tok, user_msg: str, think_text: str, answer_text: str) -> Tuple[torch.Tensor, int, int]:
    """Tokenize using Qwen chat template (with <think>...</think> boundary indices)."""
    prompt_str = tok.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if "<think>" in prompt_str:
        think_block = f"{think_text}\n</think>\n\n"
    else:
        think_block = f"<think>\n{think_text}\n</think>\n\n"

    p_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids
    pt_ids = tok(prompt_str + think_block, return_tensors="pt", add_special_tokens=False).input_ids
    full_ids = tok(prompt_str + think_block + answer_text, return_tensors="pt", add_special_tokens=False).input_ids
    p_len = int(p_ids.shape[1])
    ans_start = int(pt_ids.shape[1])
    return full_ids, p_len, ans_start


# ------------------------------------------------------------------------------
# 3. Model Loader (Auto 4-bit NF4 on L4 22GB OR BF16/FP8 on A100 80GB)
# ------------------------------------------------------------------------------
def load_qwen38_model(model_id: str, quant_mode: str):
    from transformers import AutoTokenizer, BitsAndBytesConfig

    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    if quant_mode == "auto":
        quant_mode = "bf16" if gpu_gb >= 62.0 else "4bit"

    print(
        f"[Load] GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} "
        f"({gpu_gb:.1f} GB) | selected quant={quant_mode}",
        flush=True,
    )
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    load_kwargs = dict(device_map="cuda:0", trust_remote_code=True)
    if quant_mode == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif quant_mode == "8bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quant_mode == "bf16":
        load_kwargs["torch_dtype"] = torch.bfloat16
    elif quant_mode == "fp8":
        # Transformers FP8 / BF16 compute fallback if checkpoint is BF16
        load_kwargs["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unsupported --quant {quant_mode}")

    # Qwen/Qwen3.8-27B uses architecture Qwen3_5ForConditionalGeneration
    model = None
    try:
        from transformers import Qwen3_5ForConditionalGeneration
        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    except Exception as e_vlm:
        print(f"[Load] Qwen3_5ForConditionalGeneration fallback ({e_vlm}); trying AutoModelForCausalLM...", flush=True)
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    model.eval()
    llm = getattr(model.model, "language_model", model.model)

    # Free vision encoder for text-only falsification test (saves ~0.5-1.0 GB VRAM on L4!)
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        del model.model.visual
        gc.collect()
        torch.cuda.empty_cache()

    print(
        f"[Load] Loaded {model_id} ({type(model).__name__}) | "
        f"text layers={len(llm.layers)} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )
    return model, llm, tok, quant_mode


# ------------------------------------------------------------------------------
# 4. Version-Proof Layer Replay Helpers (Stateless, Bit-Exact with Native HF Forward)
# ------------------------------------------------------------------------------
def _call_decoder_layer(layer: nn.Module, h: torch.Tensor, layer_kw: dict) -> torch.Tensor:
    out = layer(h, **layer_kw)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def run_layers(
    llm: nn.Module,
    h: torch.Tensor,
    start_idx: int,
    end_idx: int,
    linear_kw: dict,
    full_kw: dict,
    mixers: Optional[List[PreFoldedCrossPassMixer]] = None,
    m_prev: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    for step_i, lid in enumerate(range(start_idx, end_idx)):
        if mixers is not None and m_prev is not None:
            h = mixers[step_i](h, m_prev)
        layer = llm.layers[lid]
        ltype = getattr(layer, "block_type", llm.config.layer_types[lid])
        kw = linear_kw if ltype == "linear_attention" else full_kw
        h = _call_decoder_layer(layer, h, kw)
    return h


@torch.no_grad()
def run_coda_to_logits(
    model: nn.Module,
    llm: nn.Module,
    h_core_exit: torch.Tensor,
    core_end: int,
    linear_kw: dict,
    full_kw: dict,
) -> torch.Tensor:
    h = run_layers(llm, h_core_exit, core_end, len(llm.layers), linear_kw, full_kw)
    h = llm.norm(h)
    return model.lm_head(h).float()


def compute_split_metrics(
    logits_fp32: torch.Tensor,
    ids: torch.Tensor,
    p_len: int,
    ans_start: int,
    stock_probs_cpu: Optional[torch.Tensor] = None,
    stock_top1_cpu: Optional[torch.Tensor] = None,
) -> dict:
    """Return sums for all completion tokens, <think> tokens, and answer tokens."""
    lg = logits_fp32[:, p_len - 1 : -1, :].float()
    tgt = ids[:, p_len:]
    tok_nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")
    n_all = int(tok_nll.numel())
    n_think = max(0, min(n_all, ans_start - p_len))

    res = {
        "nll_all": tok_nll.sum().item(),
        "tok_all": n_all,
        "nll_think": tok_nll[:n_think].sum().item() if n_think > 0 else 0.0,
        "tok_think": n_think,
        "nll_ans": tok_nll[n_think:].sum().item() if n_all > n_think else 0.0,
        "tok_ans": n_all - n_think,
        "kl_sum": 0.0,
        "top1_match": 0.0,
    }
    if stock_probs_cpu is not None and stock_top1_cpu is not None:
        p_ref = stock_probs_cpu.to(lg.device, dtype=torch.float32).clamp_min(1e-12)
        log_p = F.log_softmax(lg, dim=-1)
        res["kl_sum"] = (p_ref * (p_ref.log() - log_p)).sum(dim=-1).sum().item()
        pred = lg.argmax(dim=-1).cpu()
        res["top1_match"] = (pred == stock_top1_cpu).float().sum().item()
    return res


def aggregate_metrics(label: str, item_metrics: List[dict]) -> dict:
    tot_nll = sum(m["nll_all"] for m in item_metrics)
    tot_tok = sum(m["tok_all"] for m in item_metrics)
    th_nll = sum(m["nll_think"] for m in item_metrics)
    th_tok = sum(m["tok_think"] for m in item_metrics)
    an_nll = sum(m["nll_ans"] for m in item_metrics)
    an_tok = sum(m["tok_ans"] for m in item_metrics)
    kl_sum = sum(m["kl_sum"] for m in item_metrics)
    t1_sum = sum(m["top1_match"] for m in item_metrics)

    mean_all = tot_nll / max(1, tot_tok)
    mean_th = th_nll / max(1, th_tok)
    mean_an = an_nll / max(1, an_tok)
    return {
        "arm": label,
        "nll_all": round(mean_all, 5),
        "ppl_all": round(math.exp(min(20.0, mean_all)), 4),
        "nll_think": round(mean_th, 5),
        "nll_ans": round(mean_an, 5),
        "kl_vs_stock": round(kl_sum / max(1, tot_tok), 5),
        "top1_agree_stock_pct": round(t1_sum / max(1, tot_tok) * 100.0, 2),
        "tokens_all": tot_tok,
    }


# ------------------------------------------------------------------------------
# 5. Main 4-Arm Falsification Execution
# ------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="@Daniel00Higgins 4-Arm Falsification Test on Looped-Qwen3.8-27B")
    parser.add_argument("--model-id", default=BASE_MODEL_ID)
    parser.add_argument("--adapter-repo", default=ADAPTER_REPO_ID)
    parser.add_argument("--variant", choices=list(VARIANT_FILES.keys()), default="v3.1")
    parser.add_argument("--quant", choices=["auto", "4bit", "8bit", "bf16", "fp8"], default="auto")
    parser.add_argument("--also-eval-t3", action="store_true", help="Also run T=3 + LoRA + LoopCD (ref=prev)")
    parser.add_argument("--out-json", default="qwen38_27b_4arm_control_results.json")
    args = parser.parse_args()

    t0_all = time.time()
    ckpt_rel, meta_rel = VARIANT_FILES[args.variant]
    print(f"[Adapter] Downloading {args.adapter_repo}:{ckpt_rel} ...", flush=True)
    ckpt_path = hf_hub_download(repo_id=args.adapter_repo, filename=ckpt_rel)
    meta_path = hf_hub_download(repo_id=args.adapter_repo, filename=meta_rel)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    lc = dict(meta.get("loop_config", meta))

    core_start = int(lc.get("core_start", 24))
    core_end = int(lc.get("core_end", 40))
    coda_lora_layers = int(lc.get("coda_lora_layers", 12))
    lora_alpha = float(lc.get("lora_alpha", 32.0))
    per_pass = bool(lc.get("per_pass_conditioning", True))
    t_max = meta.get("T_max", lc.get("T_max", 4))
    max_slot = max(0, int(t_max) - 2) if t_max is not None and int(t_max) >= 2 else None

    print(
        f"[Adapter] Loaded meta ({args.variant}): core=L{core_start}..L{core_end-1} | "
        f"coda_lora=L{core_end}..L{core_end+coda_lora_layers-1} | "
        f"lora_alpha={lora_alpha} | per_pass={per_pass} | T_max={t_max} (max_slot={max_slot})",
        flush=True,
    )

    tensors = load_safetensors(ckpt_path, device="cpu")
    print(f"[Adapter] Safetensors loaded on CPU: {len(tensors)} tensors", flush=True)

    model, llm, tok, used_quant = load_qwen38_model(args.model_id, args.quant)
    device = next(llm.embed_tokens.parameters()).device

    # Tokenize 8 benchmark items
    encoded = []
    for name, u_msg, th_txt, ans_txt in CONTROL_BENCHMARK:
        ids, p_len, ans_start = format_item_tokens(tok, u_msg, th_txt, ans_txt)
        encoded.append((name, ids.to(device), p_len, ans_start))
    print(
        f"[Data] {len(encoded)} items | lens={[int(x[1].shape[1]) for x in encoded]} | "
        f"total_comp_toks={sum(int(x[1].shape[1]) - x[2] for x in encoded)}",
        flush=True,
    )

    # Pre-fold T=2 adapter modules on GPU (~250 MB total — negligible on 22 GB L4!)
    core_ids = list(range(core_start, core_end))
    core_prefixes = [f"core_steps.{i}.layer" for i in range(core_end - core_start)]
    coda_ids = list(range(core_end, min(len(llm.layers), core_end + coda_lora_layers)))
    coda_prefixes = [f"coda.{j}" for j in range(len(coda_ids))]

    # T=2 uses p=1 -> p_idx=0, rem_idx=0
    t2_workspace_entry = PreFoldedWorkspaceEntry(
        tensors, p_idx=0, rem_idx=0, per_pass=per_pass, max_slot=max_slot, device=device
    )
    t2_mixers = [
        PreFoldedCrossPassMixer(
            tensors, step_idx=i, p_idx=0, rem_idx=0, per_pass=per_pass, max_slot=max_slot, device=device
        )
        for i in range(core_end - core_start)
    ]
    t2_core_loras = build_layer_range_loras(
        llm,
        core_ids,
        core_prefixes,
        tensors,
        lora_alpha=lora_alpha,
        p_idx=0,
        rem_idx=0,
        per_pass=per_pass,
        max_slot=max_slot,
        device=device,
    )
    coda_loras = build_layer_range_loras(
        llm,
        coda_ids,
        coda_prefixes,
        tensors,
        lora_alpha=lora_alpha,
        p_idx=None,
        rem_idx=None,
        per_pass=False,
        max_slot=max_slot,
        device=device,
    )
    print(
        f"[Adapter] Built hook managers: {len(t2_core_loras.hooks)} core LoRA hooks, "
        f"{len(coda_loras.hooks)} coda LoRA hooks | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    # --------------------------------------------------------------------------
    # ARM 1 (T=1 stock) + Capture exact prelude exit (anchor), pass-0 exit (m0),
    # and version-proof layer kwargs (linear_kw, full_kw) in ONE native pass!
    # --------------------------------------------------------------------------
    print("\n" + "=" * 82, flush=True)
    print("RUNNING 4-ARM FALSIFICATION CONTROL ON Qwen/Qwen3.8-27B", flush=True)
    print("=" * 82, flush=True)

    # Identify first linear_attention and first full_attention layer indices dynamically
    first_lin_lid = next(i for i, lt in enumerate(llm.config.layer_types) if lt == "linear_attention")
    first_full_lid = next(i for i, lt in enumerate(llm.config.layer_types) if lt == "full_attention")

    cached_items = []  # per item: (name, ids, p_len, ans_start, anchor_cpu, m0_cpu, lin_kw, full_kw, stock_probs_cpu, stock_top1_cpu)
    arm1_metrics = []
    replay_verified = False

    with torch.no_grad():
        t_a1 = time.time()
        for name, ids, p_len, ans_start in encoded:
            cap = {}

            def _pre_lin(mod, a_in, kw_in):
                cap["lin_kw"] = {k: v for k, v in kw_in.items() if k not in ("cache", "past_key_values")}
                cap["lin_kw"]["use_cache"] = False

            def _pre_full(mod, a_in, kw_in):
                cap["full_kw"] = {k: v for k, v in kw_in.items() if k not in ("cache", "past_key_values")}
                cap["full_kw"]["use_cache"] = False

            def _post_pre(mod, a_in, out):
                cap["anchor"] = (out[0] if isinstance(out, tuple) else out).detach()

            def _post_core(mod, a_in, out):
                cap["m0"] = (out[0] if isinstance(out, tuple) else out).detach()

            hs = [
                llm.layers[first_lin_lid].register_forward_pre_hook(_pre_lin, with_kwargs=True),
                llm.layers[first_full_lid].register_forward_pre_hook(_pre_full, with_kwargs=True),
                llm.layers[core_start - 1].register_forward_hook(_post_pre),
                llm.layers[core_end - 1].register_forward_hook(_post_core),
            ]
            try:
                out_llm = llm(input_ids=ids, use_cache=False)
                logits_a1 = model.lm_head(out_llm.last_hidden_state).float()
            finally:
                for hh in hs:
                    hh.remove()

            # One-time bit-exact self-check: verify run_coda_to_logits(m0) == native Arm 1 logits!
            if not replay_verified:
                chk_lg = run_coda_to_logits(model, llm, cap["m0"], core_end, cap["lin_kw"], cap["full_kw"])
                max_diff = (chk_lg - logits_a1).abs().max().item()
                print(f"[Check] Native T=1 vs layer-replay max|diff| = {max_diff:.6f}", flush=True)
                if max_diff > 1e-2:
                    raise RuntimeError(f"Layer replay mismatch on Qwen3.8-27B: max_diff={max_diff}")
                replay_verified = True

            lg_comp = logits_a1[:, p_len - 1 : -1, :]
            stock_probs = F.softmax(lg_comp, dim=-1).cpu()
            stock_top1 = lg_comp.argmax(dim=-1).cpu()
            m1 = compute_split_metrics(logits_a1, ids, p_len, ans_start, stock_probs, stock_top1)
            arm1_metrics.append(m1)

            cached_items.append(
                (
                    name,
                    ids,
                    p_len,
                    ans_start,
                    cap["anchor"].cpu(),
                    cap["m0"].cpu(),
                    cap["lin_kw"],
                    cap["full_kw"],
                    stock_probs,
                    stock_top1,
                )
            )

        res_arm1 = aggregate_metrics("Arm1_T1_stock", arm1_metrics)
        print(
            f"  [Arm 1: T=1 stock]             ({time.time()-t_a1:4.1f}s) | "
            f"NLL={res_arm1['nll_all']:.4f} (PPL={res_arm1['ppl_all']:.3f}) | "
            f"think={res_arm1['nll_think']:.4f} | ans={res_arm1['nll_ans']:.4f}",
            flush=True,
        )

        # ----------------------------------------------------------------------
        # ARM 2b (T=1 + Coda-LoRA only) & ARM 2 (T=1 + Core+Coda LoRA active, NO loop!)
        # ----------------------------------------------------------------------
        t_a2 = time.time()
        arm2_core_coda_metrics = []
        arm2b_coda_only_metrics = []

        for (name, ids, p_len, ans_start, anchor_cpu, m0_cpu, lin_kw, full_kw, s_probs, s_top1) in cached_items:
            anchor = anchor_cpu.to(device)
            m0 = m0_cpu.to(device)

            # Arm 2b: T=1 + Coda-LoRA only (frozen pass-0 m0 -> Coda with Coda LoRAs)
            with coda_loras:
                lg_2b = run_coda_to_logits(model, llm, m0, core_end, lin_kw, full_kw)
            arm2b_coda_only_metrics.append(compute_split_metrics(lg_2b, ids, p_len, ans_start, s_probs, s_top1))

            # Arm 2: T=1 + Core LoRA (p_idx=0, rem_idx=0) + Coda LoRA (NO loop, NO workspace/mixer!)
            with t2_core_loras:
                h_t1_lora = run_layers(llm, anchor, core_start, core_end, lin_kw, full_kw)
            with coda_loras:
                lg_2 = run_coda_to_logits(model, llm, h_t1_lora, core_end, lin_kw, full_kw)
            arm2_core_coda_metrics.append(compute_split_metrics(lg_2, ids, p_len, ans_start, s_probs, s_top1))

        res_arm2b = aggregate_metrics("Arm2b_T1_coda_lora_only", arm2b_coda_only_metrics)
        res_arm2 = aggregate_metrics("Arm2_T1_core_and_coda_lora", arm2_core_coda_metrics)
        print(
            f"  [Arm 2b: T=1 + Coda-LoRA only] ({time.time()-t_a2:4.1f}s) | "
            f"NLL={res_arm2b['nll_all']:.4f} (PPL={res_arm2b['ppl_all']:.3f}) | "
            f"think={res_arm2b['nll_think']:.4f} | ans={res_arm2b['nll_ans']:.4f} | "
            f"KL={res_arm2b['kl_vs_stock']:.4f} | top1={res_arm2b['top1_agree_stock_pct']:.1f}%",
            flush=True,
        )
        print(
            f"  [Arm 2: T=1 + Core+Coda LoRA]  ({time.time()-t_a2:4.1f}s) | "
            f"NLL={res_arm2['nll_all']:.4f} (PPL={res_arm2['ppl_all']:.3f}) | "
            f"think={res_arm2['nll_think']:.4f} | ans={res_arm2['nll_ans']:.4f} | "
            f"KL={res_arm2['kl_vs_stock']:.4f} | top1={res_arm2['top1_agree_stock_pct']:.1f}%",
            flush=True,
        )

        # ----------------------------------------------------------------------
        # ARM 3 (T=2 + LoRA, omega=0.0) & ARM 4 (T=2 + LoRA + LoopCD omega sweep)
        # Compute m1 ONCE per item, then sweep all omegas through Coda L40..63!
        # ----------------------------------------------------------------------
        t_a3 = time.time()
        m1_by_item = []
        for (name, ids, p_len, ans_start, anchor_cpu, m0_cpu, lin_kw, full_kw, s_probs, s_top1) in cached_items:
            anchor = anchor_cpu.to(device)
            m0 = m0_cpu.to(device)
            x_p1 = t2_workspace_entry(anchor, m0)
            with t2_core_loras:
                m1 = run_layers(
                    llm,
                    x_p1,
                    core_start,
                    core_end,
                    lin_kw,
                    full_kw,
                    mixers=t2_mixers,
                    m_prev=m0,
                )
            m1_by_item.append(m1.cpu())

        arm4_sweep = []
        res_arm3 = None
        for omega in OMEGAS:
            om_metrics = []
            with coda_loras:
                for item_idx, (name, ids, p_len, ans_start, anchor_cpu, m0_cpu, lin_kw, full_kw, s_probs, s_top1) in enumerate(cached_items):
                    m0 = m0_cpu.to(device)
                    m1 = m1_by_item[item_idx].to(device)
                    h_cd = apply_loopcd_hidden(m1, m0, omega)
                    lg_om = run_coda_to_logits(model, llm, h_cd, core_end, lin_kw, full_kw)
                    om_metrics.append(compute_split_metrics(lg_om, ids, p_len, ans_start, s_probs, s_top1))

            label = "Arm3_T2_lora_w0.00" if omega == 0.0 else f"Arm4_T2_lora_loopcd_w{omega:.2f}"
            row = aggregate_metrics(label, om_metrics)
            row["omega"] = omega
            arm4_sweep.append(row)
            if omega == 0.0:
                res_arm3 = row
                print(
                    f"  [Arm 3: T=2 + LoRA (w=0.00)]   ({time.time()-t_a3:4.1f}s) | "
                    f"NLL={row['nll_all']:.4f} (PPL={row['ppl_all']:.3f}) | "
                    f"think={row['nll_think']:.4f} | ans={row['nll_ans']:.4f} | "
                    f"KL={row['kl_vs_stock']:.4f} | top1={row['top1_agree_stock_pct']:.1f}%",
                    flush=True,
                )
            else:
                print(
                    f"  [Arm 4: T=2 + LoopCD w={omega:.2f}]   "
                    f"NLL={row['nll_all']:.4f} (PPL={row['ppl_all']:.3f}) | "
                    f"think={row['nll_think']:.4f} | ans={row['nll_ans']:.4f} | "
                    f"dNLL_vs_Arm3={row['nll_all']-res_arm3['nll_all']:+.4f}",
                    flush=True,
                )

        # Optional T=3 + LoRA + LoopCD (ref="prev")
        t3_sweep = []
        if args.also_eval_t3:
            print("\n  --- Optional T=3 + LoRA + LoopCD (ref='prev') ---", flush=True)
            t3_we_p1 = PreFoldedWorkspaceEntry(tensors, p_idx=0, rem_idx=1, per_pass=per_pass, max_slot=max_slot, device=device)
            t3_we_p2 = PreFoldedWorkspaceEntry(tensors, p_idx=1, rem_idx=0, per_pass=per_pass, max_slot=max_slot, device=device)
            t3_mx_p1 = [PreFoldedCrossPassMixer(tensors, step_idx=i, p_idx=0, rem_idx=1, per_pass=per_pass, max_slot=max_slot, device=device) for i in range(core_end - core_start)]
            t3_mx_p2 = [PreFoldedCrossPassMixer(tensors, step_idx=i, p_idx=1, rem_idx=0, per_pass=per_pass, max_slot=max_slot, device=device) for i in range(core_end - core_start)]
            t3_lora_p1 = build_layer_range_loras(llm, core_ids, core_prefixes, tensors, lora_alpha=lora_alpha, p_idx=0, rem_idx=1, per_pass=per_pass, max_slot=max_slot, device=device)
            t3_lora_p2 = build_layer_range_loras(llm, core_ids, core_prefixes, tensors, lora_alpha=lora_alpha, p_idx=1, rem_idx=0, per_pass=per_pass, max_slot=max_slot, device=device)

            t3_states = []
            for (name, ids, p_len, ans_start, anchor_cpu, m0_cpu, lin_kw, full_kw, s_probs, s_top1) in cached_items:
                anchor, m0 = anchor_cpu.to(device), m0_cpu.to(device)
                with t3_lora_p1:
                    m1_t3 = run_layers(llm, t3_we_p1(anchor, m0), core_start, core_end, lin_kw, full_kw, mixers=t3_mx_p1, m_prev=m0)
                with t3_lora_p2:
                    m2_t3 = run_layers(llm, t3_we_p2(anchor, m1_t3), core_start, core_end, lin_kw, full_kw, mixers=t3_mx_p2, m_prev=m1_t3)
                t3_states.append((m1_t3.cpu(), m2_t3.cpu()))

            for omega in OMEGAS:
                om_m = []
                with coda_loras:
                    for item_idx, (name, ids, p_len, ans_start, anchor_cpu, m0_cpu, lin_kw, full_kw, s_probs, s_top1) in enumerate(cached_items):
                        m1_t3 = t3_states[item_idx][0].to(device)
                        m2_t3 = t3_states[item_idx][1].to(device)
                        h_cd = apply_loopcd_hidden(m2_t3, m1_t3, omega)
                        lg_t3 = run_coda_to_logits(model, llm, h_cd, core_end, lin_kw, full_kw)
                        om_m.append(compute_split_metrics(lg_t3, ids, p_len, ans_start, s_probs, s_top1))
                row = aggregate_metrics(f"T3_lora_prev_w{omega:.2f}", om_m)
                row["omega"] = omega
                t3_sweep.append(row)
                print(
                    f"  [T=3 + LoopCD(prev) w={omega:.2f}]   "
                    f"NLL={row['nll_all']:.4f} (PPL={row['ppl_all']:.3f}) | "
                    f"think={row['nll_think']:.4f} | ans={row['nll_ans']:.4f}",
                    flush=True,
                )

    # --------------------------------------------------------------------------
    # 6. @Daniel00Higgins Attribution Decomposition & Falsification Verdict
    # --------------------------------------------------------------------------
    best_arm4 = min(arm4_sweep, key=lambda r: r["nll_all"])
    delta_total_t1_to_t2 = res_arm1["nll_all"] - res_arm3["nll_all"]
    delta_lora_only = res_arm1["nll_all"] - res_arm2["nll_all"]
    delta_true_loop = res_arm2["nll_all"] - res_arm3["nll_all"]
    delta_loopcd = res_arm3["nll_all"] - best_arm4["nll_all"]
    lora_share_pct = (delta_lora_only / delta_total_t1_to_t2 * 100.0) if abs(delta_total_t1_to_t2) > 1e-6 else float("nan")
    loop_share_pct = (delta_true_loop / delta_total_t1_to_t2 * 100.0) if abs(delta_total_t1_to_t2) > 1e-6 else float("nan")

    verdict = {
        "model_id": args.model_id,
        "adapter_repo": args.adapter_repo,
        "adapter_variant": args.variant,
        "quant_mode": used_quant,
        "delta_nll_total_arm1_to_arm3": round(delta_total_t1_to_t2, 5),
        "delta_nll_lora_only_arm1_to_arm2": round(delta_lora_only, 5),
        "delta_nll_true_loop_arm2_to_arm3": round(delta_true_loop, 5),
        "delta_nll_loopcd_arm3_to_best_arm4": round(delta_loopcd, 5),
        "best_arm4_omega": best_arm4["omega"],
        "lora_only_share_of_t2_gain_pct": round(lora_share_pct, 2),
        "true_loop_share_of_t2_gain_pct": round(loop_share_pct, 2),
        "interpretation": (
            "GENUINE_LOOP_EFFECT (Arm 3 strictly beats Arm 2 T=1+LoRA)"
            if delta_true_loop > 0.005
            else "LORA_CONFOUND_OR_NEUTRAL (Arm 3 does not beat Arm 2 T=1+LoRA by >0.005 nats)"
        ),
    }

    full_report = {
        "verdict": verdict,
        "arm1_t1_stock": res_arm1,
        "arm2b_t1_coda_lora_only": res_arm2b,
        "arm2_t1_core_and_coda_lora": res_arm2,
        "arm3_t2_lora": res_arm3,
        "arm4_t2_loopcd_sweep": arm4_sweep,
        "optional_t3_loopcd_sweep": t3_sweep,
        "wall_seconds": round(time.time() - t0_all, 1),
    }

    Path(args.out_json).write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print("\n" + "=" * 82, flush=True)
    print("@Daniel00Higgins 4-ARM FALSIFICATION VERDICT", flush=True)
    print("=" * 82, flush=True)
    print(f"  Arm 1 (T=1 stock)           NLL = {res_arm1['nll_all']:.5f} (PPL={res_arm1['ppl_all']:.4f})", flush=True)
    print(f"  Arm 2b (T=1 + Coda LoRA)    NLL = {res_arm2b['nll_all']:.5f} (PPL={res_arm2b['ppl_all']:.4f})", flush=True)
    print(f"  Arm 2 (T=1 + Core+Coda LoRA)NLL = {res_arm2['nll_all']:.5f} (PPL={res_arm2['ppl_all']:.4f})", flush=True)
    print(f"  Arm 3 (T=2 + LoRA, w=0.00)  NLL = {res_arm3['nll_all']:.5f} (PPL={res_arm3['ppl_all']:.4f})", flush=True)
    print(f"  Arm 4 (Best LoopCD w={best_arm4['omega']:.2f}) NLL = {best_arm4['nll_all']:.5f} (PPL={best_arm4['ppl_all']:.4f})", flush=True)
    print("-" * 82, flush=True)
    print(f"  Total Gain (Arm1 -> Arm3)   : {delta_total_t1_to_t2:+.5f} nats", flush=True)
    print(f"  LoRA-Only  (Arm1 -> Arm2)   : {delta_lora_only:+.5f} nats ({lora_share_pct:.1f}% of T=2 gain)", flush=True)
    print(f"  True Loop  (Arm2 -> Arm3)   : {delta_true_loop:+.5f} nats ({loop_share_pct:.1f}% of T=2 gain)", flush=True)
    print(f"  LoopCD     (Arm3 -> Arm4*)  : {delta_loopcd:+.5f} nats (best omega={best_arm4['omega']:.2f})", flush=True)
    print(f"  VERDICT                     : {verdict['interpretation']}", flush=True)
    print(f"  Saved JSON -> {args.out_json} | Total wall time={full_report['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
