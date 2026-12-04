#!/usr/bin/env python3
r"""
EXP-055 Reference Prototype: Pre-Layer-0 Incremental JSON-Tool FSM Speculative Pruner
=====================================================================================
Standalone Python 3.10+ (stdlib-only) runnable prototype for Wave-8 EXP-055.

Core Idea
---------
During speculative decoding of structured coding-agent JSON tool calls (e.g.,
EXP-031 Dual-SAM16 with K=16 drafts, or DSpark-5 with K=5 drafts), a large
sparse MoE like Inkling-2-Small (48 layers, 384 experts, top-8 routing,
4.28 MB/E/GPU) pays full HBM expert-weight read costs for every draft token
that enters Layer 0 — even if draft token `d_j` is already provably illegal
under the JSON grammar or tool-call key schema!

EXP-055 runs a byte-level `IncrementalJsonToolFSM` strictly BEFORE Layer 0:
  1. `IncrementalJsonToolFSM`:
       Strict RFC 8259 byte-level JSON FSM (objects, arrays, strings, escapes,
       `\uXXXX` hex escapes, UTF-8 validation, numbers, booleans, null, plus
       character-by-character top-level key-schema prefix pruning and trailing-
       garbage rejection).
       State is stored in an immutable `FSMState` value object so `snapshot()`
       and `restore(state)` are strictly O(1) with zero deep-copy and zero
       cross-branch state corruption on partial speculative acceptance.

  2. `PreLayer0DraftPruner`:
       Advances the FSM across speculative draft tokens `[d_1 .. d_K]` BEFORE
       Layer 0, truncates immediately at the first illegal byte/token `d_j`,
       preserves O(1) per-token rollback checkpoints for partial acceptance
       `a < K_kept`, and estimates exact Inkling-2-Small MoE HBM bytes saved.

Usage:
  python scripts/exp055_prelayer0_fsm_pruner.py --self-test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import random
from typing import Sequence


# ---------------------------------------------------------------------------
# Inkling-2-Small MoE Roofline Constants & Zipf Occupancy Model
# ---------------------------------------------------------------------------

INKLING2_N_LAYERS: int = 48
INKLING2_N_EXPERTS: int = 384
INKLING2_TOP_K: int = 8
INKLING2_BYTES_PER_EXPERT_PER_GPU: float = 4.28e6  # 4.28 MB / expert / GPU
INKLING2_TP_GPUS: int = 2
INKLING2_ZIPF_S: float = 0.85

# Hardware aggregate HBM bandwidths (GB/s across 2 GPUs) for latency context
PRO6000_2X_HBM_GBS: float = 3040.0
SPARK_2X_HBM_GBS: float = 464.0


def compute_zipf_unique_expert_curve(
    n_experts: int = INKLING2_N_EXPERTS,
    top_k: int = INKLING2_TOP_K,
    max_batch: int = 128,
    zipf_s: float = INKLING2_ZIPF_S,
) -> list[float]:
    """
    Pure-Python analytical expected unique-expert occupancy curve E[U(B)] for
    batch sizes B = 0..max_batch under Zipf(s) top-k sparse MoE routing.

    Calibrates alpha via 64-step bisection so sum_e (1 - exp(-alpha * pi_e)) == top_k,
    giving E[U(0)] = 0.0 and E[U(1)] == top_k exactly.
    """
    raw_weights = [(rank ** (-zipf_s)) for rank in range(1, n_experts + 1)]
    total_w = sum(raw_weights)
    pi = [w / total_w for w in raw_weights]

    lo = 0.0
    hi = float(top_k) * float(n_experts)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        expected_one = sum(1.0 - math.exp(-mid * p) for p in pi)
        if expected_one < top_k:
            lo = mid
        else:
            hi = mid

    alpha = 0.5 * (lo + hi)
    q = [1.0 - math.exp(-alpha * p) for p in pi]

    curve = [0.0] * (max_batch + 1)
    for b in range(1, max_batch + 1):
        curve[b] = sum(1.0 - ((1.0 - qe) ** b) for qe in q)
    return curve


_DEFAULT_OCCUPANCY_CURVE: list[float] = compute_zipf_unique_expert_curve(max_batch=128)


def estimate_moe_hbm_bytes_saved(
    batch_before: int,
    batch_after: int,
    n_layers: int = INKLING2_N_LAYERS,
    bytes_per_expert_per_gpu: float = INKLING2_BYTES_PER_EXPERT_PER_GPU,
    occupancy_curve: Sequence[float] | None = None,
) -> tuple[float, float]:
    """
    Estimate exact MoE HBM weight bytes saved per GPU across all `n_layers`
    when pre-Layer-0 pruning shrinks the verify batch from `batch_before` to
    `batch_after`.

    Returns:
        (saved_bytes_per_gpu, delta_unique_experts_per_layer)
    """
    if batch_after >= batch_before or batch_before <= 0:
        return 0.0, 0.0
    curve = occupancy_curve if occupancy_curve is not None else _DEFAULT_OCCUPANCY_CURVE
    if batch_before >= len(curve):
        curve = compute_zipf_unique_expert_curve(max_batch=batch_before + 16)
    delta_u = max(0.0, curve[batch_before] - curve[batch_after])
    saved_bytes = float(n_layers) * delta_u * bytes_per_expert_per_gpu
    return saved_bytes, delta_u


# ---------------------------------------------------------------------------
# 1. IncrementalJsonToolFSM (Byte-Level RFC 8259 + Schema + O(1) Snapshot)
# ---------------------------------------------------------------------------

# FSM Modes
MODE_EXPECT_ROOT = "EXPECT_ROOT"
MODE_OBJ_KEY_OR_END = "OBJ_KEY_OR_END"
MODE_OBJ_KEY_ONLY = "OBJ_KEY_ONLY"
MODE_OBJ_COLON = "OBJ_COLON"
MODE_OBJ_VALUE = "OBJ_VALUE"
MODE_OBJ_COMMA_OR_END = "OBJ_COMMA_OR_END"
MODE_ARR_VALUE_OR_END = "ARR_VALUE_OR_END"
MODE_ARR_VALUE_ONLY = "ARR_VALUE_ONLY"
MODE_ARR_COMMA_OR_END = "ARR_COMMA_OR_END"
MODE_IN_STRING = "IN_STRING"
MODE_IN_STRING_ESC = "IN_STRING_ESC"
MODE_IN_STRING_UHEX = "IN_STRING_UHEX"
MODE_NUM_SIGN = "NUM_SIGN"
MODE_NUM_ZERO = "NUM_ZERO"
MODE_NUM_INT = "NUM_INT"
MODE_NUM_DOT = "NUM_DOT"
MODE_NUM_FRAC = "NUM_FRAC"
MODE_NUM_EXP_SIGN = "NUM_EXP_SIGN"
MODE_NUM_EXP_FIRST = "NUM_EXP_FIRST"
MODE_NUM_EXP = "NUM_EXP"
MODE_IN_LITERAL = "IN_LITERAL"
MODE_DONE = "DONE"
MODE_REJECTED = "REJECTED"

FRAME_OBJECT = "OBJ"
FRAME_ARRAY = "ARR"

_WS_BYTES: frozenset[int] = frozenset((0x20, 0x09, 0x0A, 0x0D))
_DIGIT_BYTES: frozenset[int] = frozenset(range(0x30, 0x3A))
_NONZERO_DIGIT_BYTES: frozenset[int] = frozenset(range(0x31, 0x3A))
_HEX_BYTES: frozenset[int] = frozenset(
    list(range(0x30, 0x3A)) + list(range(0x41, 0x47)) + list(range(0x61, 0x67))
)
_SIMPLE_ESCAPES: dict[int, str] = {
    0x22: '"',
    0x5C: "\\",
    0x2F: "/",
    0x62: "\b",
    0x66: "\f",
    0x6E: "\n",
    0x72: "\r",
    0x74: "\t",
}


@dataclass(frozen=True)
class FSMState:
    """
    Immutable snapshot of `IncrementalJsonToolFSM`.

    Because every field is immutable (`str`, `int`, `bool`, `bytes`, `tuple`),
    `snapshot()` and `restore(state)` are strictly O(1) pointer swaps with zero
    allocation or cross-branch aliasing!
    """

    mode: str = MODE_EXPECT_ROOT
    stack: tuple[str, ...] = ()
    in_key: bool = False
    key_buf: str = ""
    seen_top_keys: tuple[str, ...] = ()
    uhex_buf: str = ""
    utf8_rem: int = 0
    utf8_buf: bytes = b""
    lit_target: str = ""
    lit_idx: int = 0
    bytes_consumed: int = 0
    error_reason: str = ""


DEFAULT_CODING_TOOL_TOP_KEYS: frozenset[str] = frozenset(
    {
        "tool",
        "arguments",
        "path",
        "pattern",
        "start_line",
        "end_line",
        "max_matches",
        "dry_run",
        "filters",
    }
)


class IncrementalJsonToolFSM:
    r"""
    Strict byte-level incremental JSON-Tool Finite-State Machine with O(1)
    snapshot/restore cursor state.

    Enforces:
      - Strict RFC 8259 JSON grammar (objects, arrays, strings, escapes,
        4-hex-digit `\uXXXX`, valid UTF-8, numbers without leading zeros,
        `true`/`false`/`null`).
      - Optional root-object requirement (`require_root_object=True`).
      - Optional top-level key schema validation with incremental prefix pruning
        on every byte of a top-level key (`allowed_top_level_keys`).
      - Optional duplicate top-level key rejection (`forbid_duplicate_top_keys`).
      - Strict rejection of any non-whitespace trailing garbage after root `}`.
    """

    def __init__(
        self,
        allowed_top_level_keys: frozenset[str] | None = DEFAULT_CODING_TOOL_TOP_KEYS,
        require_root_object: bool = True,
        forbid_duplicate_top_keys: bool = True,
        max_depth: int = 32,
    ) -> None:
        self.allowed_top_level_keys = allowed_top_level_keys
        self.require_root_object = require_root_object
        self.forbid_duplicate_top_keys = forbid_duplicate_top_keys
        self.max_depth = max_depth
        self._state = FSMState()

    @property
    def state(self) -> FSMState:
        return self._state

    @property
    def is_rejected(self) -> bool:
        return self._state.mode == MODE_REJECTED

    @property
    def is_complete(self) -> bool:
        return self._state.mode == MODE_DONE

    @property
    def error_reason(self) -> str:
        return self._state.error_reason

    def reset(self) -> None:
        self._state = FSMState()

    def snapshot(self) -> FSMState:
        """Return an immutable O(1) snapshot of the current FSM cursor state."""
        return self._state

    def restore(self, state: FSMState) -> None:
        """Restore a previously snapshotted FSM cursor state in O(1)."""
        self._state = state

    def feed_bytes(self, data: bytes) -> tuple[bool, int]:
        """
        Advance the FSM over `data`.

        Returns:
            `(True, -1)` if all bytes are legal; otherwise `(False, bad_idx)`
            where `bad_idx` is the 0-based index of the first illegal byte.
        """
        for idx, byte in enumerate(data):
            if not self.step_byte(byte):
                return False, idx
        return True, -1

    def feed_token(self, token: str | bytes) -> tuple[bool, int]:
        """Advance the FSM over a string (UTF-8 encoded) or raw bytes token."""
        raw = token.encode("utf-8") if isinstance(token, str) else token
        return self.feed_bytes(raw)

    def _reject(self, reason: str, consumed_inc: int = 1) -> bool:
        s = self._state
        self._state = FSMState(
            mode=MODE_REJECTED,
            stack=s.stack,
            in_key=s.in_key,
            key_buf=s.key_buf,
            seen_top_keys=s.seen_top_keys,
            bytes_consumed=s.bytes_consumed + consumed_inc,
            error_reason=reason,
        )
        return False

    def _post_value_mode(self, stack: tuple[str, ...]) -> str:
        if not stack:
            return MODE_DONE
        return MODE_OBJ_COMMA_OR_END if stack[-1] == FRAME_OBJECT else MODE_ARR_COMMA_OR_END

    def _is_top_level_key(self, s: FSMState) -> bool:
        return s.in_key and len(s.stack) == 1 and s.stack[0] == FRAME_OBJECT

    def _check_key_prefix(self, new_key_buf: str, seen_top_keys: tuple[str, ...]) -> str | None:
        if self.allowed_top_level_keys is None:
            return None
        for allowed in self.allowed_top_level_keys:
            if self.forbid_duplicate_top_keys and allowed in seen_top_keys:
                continue
            if allowed.startswith(new_key_buf):
                return None
        return f"Top-level key prefix {new_key_buf!r} matches no allowed schema key"

    def _start_value(self, b: int, s: FSMState) -> bool:
        if b == 0x7B:  # '{'
            if len(s.stack) >= self.max_depth:
                return self._reject("Maximum JSON nesting depth exceeded")
            self._state = FSMState(
                mode=MODE_OBJ_KEY_OR_END,
                stack=s.stack + (FRAME_OBJECT,),
                seen_top_keys=s.seen_top_keys,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True
        if b == 0x5B:  # '['
            if len(s.stack) >= self.max_depth:
                return self._reject("Maximum JSON nesting depth exceeded")
            self._state = FSMState(
                mode=MODE_ARR_VALUE_OR_END,
                stack=s.stack + (FRAME_ARRAY,),
                seen_top_keys=s.seen_top_keys,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True
        if b == 0x22:  # '"'
            self._state = FSMState(
                mode=MODE_IN_STRING,
                stack=s.stack,
                in_key=False,
                seen_top_keys=s.seen_top_keys,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True
        if b == 0x2D:  # '-'
            self._state = FSMState(
                mode=MODE_NUM_SIGN,
                stack=s.stack,
                seen_top_keys=s.seen_top_keys,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True
        if b == 0x30:  # '0'
            self._state = FSMState(
                mode=MODE_NUM_ZERO,
                stack=s.stack,
                seen_top_keys=s.seen_top_keys,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True
        if b in _NONZERO_DIGIT_BYTES:
            self._state = FSMState(
                mode=MODE_NUM_INT,
                stack=s.stack,
                seen_top_keys=s.seen_top_keys,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True
        if b == 0x74:  # 't' -> true
            self._state = FSMState(
                mode=MODE_IN_LITERAL,
                stack=s.stack,
                seen_top_keys=s.seen_top_keys,
                lit_target="true",
                lit_idx=1,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True
        if b == 0x66:  # 'f' -> false
            self._state = FSMState(
                mode=MODE_IN_LITERAL,
                stack=s.stack,
                seen_top_keys=s.seen_top_keys,
                lit_target="false",
                lit_idx=1,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True
        if b == 0x6E:  # 'n' -> null
            self._state = FSMState(
                mode=MODE_IN_LITERAL,
                stack=s.stack,
                seen_top_keys=s.seen_top_keys,
                lit_target="null",
                lit_idx=1,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True
        return self._reject(f"Illegal value start byte 0x{b:02x}")

    def _finish_number_and_redispatch(self, b: int) -> bool:
        """Close a completed JSON number and dispatch the terminating delimiter byte."""
        s = self._state
        self._state = FSMState(
            mode=self._post_value_mode(s.stack),
            stack=s.stack,
            seen_top_keys=s.seen_top_keys,
            bytes_consumed=s.bytes_consumed,
        )
        return self.step_byte(b)

    def step_byte(self, b: int) -> bool:
        """Transition the FSM on a single byte `b` (0..255)."""
        s = self._state
        mode = s.mode

        if mode == MODE_REJECTED:
            return False

        # --- Root / Structural Container States ---
        if mode == MODE_EXPECT_ROOT:
            if b in _WS_BYTES:
                self._state = FSMState(
                    mode=MODE_EXPECT_ROOT,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if self.require_root_object and b != 0x7B:
                return self._reject(f"Root JSON tool call must start with '{{', got 0x{b:02x}")
            return self._start_value(b, s)

        if mode in (MODE_OBJ_KEY_OR_END, MODE_OBJ_KEY_ONLY):
            if b in _WS_BYTES:
                self._state = FSMState(
                    mode=mode,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x7D and mode == MODE_OBJ_KEY_OR_END:  # '}'
                new_stack = s.stack[:-1]
                self._state = FSMState(
                    mode=self._post_value_mode(new_stack),
                    stack=new_stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x22:  # '"' starting object key
                self._state = FSMState(
                    mode=MODE_IN_STRING,
                    stack=s.stack,
                    in_key=True,
                    key_buf="",
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(f"Expected object key '\"' (or '}}' if empty), got 0x{b:02x}")

        if mode == MODE_OBJ_COLON:
            if b in _WS_BYTES:
                self._state = FSMState(
                    mode=MODE_OBJ_COLON,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x3A:  # ':'
                self._state = FSMState(
                    mode=MODE_OBJ_VALUE,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(f"Expected ':' after object key, got 0x{b:02x}")

        if mode == MODE_OBJ_VALUE:
            if b in _WS_BYTES:
                self._state = FSMState(
                    mode=MODE_OBJ_VALUE,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._start_value(b, s)

        if mode == MODE_OBJ_COMMA_OR_END:
            if b in _WS_BYTES:
                self._state = FSMState(
                    mode=MODE_OBJ_COMMA_OR_END,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x2C:  # ','
                self._state = FSMState(
                    mode=MODE_OBJ_KEY_ONLY,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x7D:  # '}'
                new_stack = s.stack[:-1]
                self._state = FSMState(
                    mode=self._post_value_mode(new_stack),
                    stack=new_stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(f"Expected ',' or '}}' after object value, got 0x{b:02x}")

        if mode in (MODE_ARR_VALUE_OR_END, MODE_ARR_VALUE_ONLY):
            if b in _WS_BYTES:
                self._state = FSMState(
                    mode=mode,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x5D and mode == MODE_ARR_VALUE_OR_END:  # ']'
                new_stack = s.stack[:-1]
                self._state = FSMState(
                    mode=self._post_value_mode(new_stack),
                    stack=new_stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._start_value(b, s)

        if mode == MODE_ARR_COMMA_OR_END:
            if b in _WS_BYTES:
                self._state = FSMState(
                    mode=MODE_ARR_COMMA_OR_END,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x2C:  # ','
                self._state = FSMState(
                    mode=MODE_ARR_VALUE_ONLY,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x5D:  # ']'
                new_stack = s.stack[:-1]
                self._state = FSMState(
                    mode=self._post_value_mode(new_stack),
                    stack=new_stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(f"Expected ',' or ']' after array value, got 0x{b:02x}")

        # --- String, Escape, \uXXXX, & UTF-8 States ---
        if mode == MODE_IN_STRING:
            if s.utf8_rem > 0:
                if not (0x80 <= b <= 0xBF):
                    return self._reject(f"Invalid UTF-8 continuation byte 0x{b:02x}")
                new_buf = s.utf8_buf + bytes([b])
                new_rem = s.utf8_rem - 1
                new_key_buf = s.key_buf
                if new_rem == 0:
                    try:
                        decoded_char = new_buf.decode("utf-8")
                    except UnicodeDecodeError:
                        return self._reject("Invalid UTF-8 sequence inside string")
                    if self._is_top_level_key(s):
                        new_key_buf = s.key_buf + decoded_char
                        err = self._check_key_prefix(new_key_buf, s.seen_top_keys)
                        if err is not None:
                            return self._reject(err)
                    new_buf = b""
                self._state = FSMState(
                    mode=MODE_IN_STRING,
                    stack=s.stack,
                    in_key=s.in_key,
                    key_buf=new_key_buf,
                    seen_top_keys=s.seen_top_keys,
                    utf8_rem=new_rem,
                    utf8_buf=new_buf,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True

            if b < 0x20:
                return self._reject(f"Unescaped control char 0x{b:02x} in JSON string")
            if b == 0x22:  # closing '"'
                if s.in_key:
                    new_seen = s.seen_top_keys
                    if self._is_top_level_key(s):
                        if (
                            self.allowed_top_level_keys is not None
                            and s.key_buf not in self.allowed_top_level_keys
                        ):
                            return self._reject(
                                f"Disallowed top-level schema key {s.key_buf!r}"
                            )
                        if self.forbid_duplicate_top_keys and s.key_buf in s.seen_top_keys:
                            return self._reject(f"Duplicate top-level key {s.key_buf!r}")
                        new_seen = s.seen_top_keys + (s.key_buf,)
                    self._state = FSMState(
                        mode=MODE_OBJ_COLON,
                        stack=s.stack,
                        seen_top_keys=new_seen,
                        bytes_consumed=s.bytes_consumed + 1,
                    )
                    return True
                self._state = FSMState(
                    mode=self._post_value_mode(s.stack),
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x5C:  # '\'
                self._state = FSMState(
                    mode=MODE_IN_STRING_ESC,
                    stack=s.stack,
                    in_key=s.in_key,
                    key_buf=s.key_buf,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b <= 0x7F:
                new_key_buf = s.key_buf
                if self._is_top_level_key(s):
                    new_key_buf = s.key_buf + chr(b)
                    err = self._check_key_prefix(new_key_buf, s.seen_top_keys)
                    if err is not None:
                        return self._reject(err)
                self._state = FSMState(
                    mode=MODE_IN_STRING,
                    stack=s.stack,
                    in_key=s.in_key,
                    key_buf=new_key_buf,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if 0xC2 <= b <= 0xDF:
                rem = 1
            elif 0xE0 <= b <= 0xEF:
                rem = 2
            elif 0xF0 <= b <= 0xF4:
                rem = 3
            else:
                return self._reject(f"Invalid UTF-8 lead byte 0x{b:02x}")
            self._state = FSMState(
                mode=MODE_IN_STRING,
                stack=s.stack,
                in_key=s.in_key,
                key_buf=s.key_buf,
                seen_top_keys=s.seen_top_keys,
                utf8_rem=rem,
                utf8_buf=bytes([b]),
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True

        if mode == MODE_IN_STRING_ESC:
            if b in _SIMPLE_ESCAPES:
                new_key_buf = s.key_buf
                if self._is_top_level_key(s):
                    new_key_buf = s.key_buf + _SIMPLE_ESCAPES[b]
                    err = self._check_key_prefix(new_key_buf, s.seen_top_keys)
                    if err is not None:
                        return self._reject(err)
                self._state = FSMState(
                    mode=MODE_IN_STRING,
                    stack=s.stack,
                    in_key=s.in_key,
                    key_buf=new_key_buf,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x75:  # 'u' -> \uXXXX
                self._state = FSMState(
                    mode=MODE_IN_STRING_UHEX,
                    stack=s.stack,
                    in_key=s.in_key,
                    key_buf=s.key_buf,
                    seen_top_keys=s.seen_top_keys,
                    uhex_buf="",
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(f"Invalid JSON string escape '\\{chr(b)}'")

        if mode == MODE_IN_STRING_UHEX:
            if b not in _HEX_BYTES:
                return self._reject(f"Invalid hex digit 0x{b:02x} in \\uXXXX escape")
            new_uhex = s.uhex_buf + chr(b)
            if len(new_uhex) < 4:
                self._state = FSMState(
                    mode=MODE_IN_STRING_UHEX,
                    stack=s.stack,
                    in_key=s.in_key,
                    key_buf=s.key_buf,
                    seen_top_keys=s.seen_top_keys,
                    uhex_buf=new_uhex,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            new_key_buf = s.key_buf
            if self._is_top_level_key(s):
                new_key_buf = s.key_buf + chr(int(new_uhex, 16))
                err = self._check_key_prefix(new_key_buf, s.seen_top_keys)
                if err is not None:
                    return self._reject(err)
            self._state = FSMState(
                mode=MODE_IN_STRING,
                stack=s.stack,
                in_key=s.in_key,
                key_buf=new_key_buf,
                seen_top_keys=s.seen_top_keys,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True

        # --- Number States (RFC 8259) ---
        if mode == MODE_NUM_SIGN:
            if b == 0x30:
                self._state = FSMState(
                    mode=MODE_NUM_ZERO,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b in _NONZERO_DIGIT_BYTES:
                self._state = FSMState(
                    mode=MODE_NUM_INT,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(f"Expected digit after '-', got 0x{b:02x}")

        if mode == MODE_NUM_ZERO:
            if b == 0x2E:  # '.'
                self._state = FSMState(
                    mode=MODE_NUM_DOT,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b in (0x65, 0x45):  # 'e' / 'E'
                self._state = FSMState(
                    mode=MODE_NUM_EXP_SIGN,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b in _WS_BYTES or b in (0x2C, 0x7D, 0x5D):
                return self._finish_number_and_redispatch(b)
            return self._reject(f"Illegal byte 0x{b:02x} after leading '0' in number")

        if mode == MODE_NUM_INT:
            if b in _DIGIT_BYTES:
                self._state = FSMState(
                    mode=MODE_NUM_INT,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b == 0x2E:
                self._state = FSMState(
                    mode=MODE_NUM_DOT,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b in (0x65, 0x45):
                self._state = FSMState(
                    mode=MODE_NUM_EXP_SIGN,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b in _WS_BYTES or b in (0x2C, 0x7D, 0x5D):
                return self._finish_number_and_redispatch(b)
            return self._reject(f"Illegal byte 0x{b:02x} in integer number")

        if mode == MODE_NUM_DOT:
            if b in _DIGIT_BYTES:
                self._state = FSMState(
                    mode=MODE_NUM_FRAC,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(f"Expected fractional digit after '.', got 0x{b:02x}")

        if mode == MODE_NUM_FRAC:
            if b in _DIGIT_BYTES:
                self._state = FSMState(
                    mode=MODE_NUM_FRAC,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b in (0x65, 0x45):
                self._state = FSMState(
                    mode=MODE_NUM_EXP_SIGN,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b in _WS_BYTES or b in (0x2C, 0x7D, 0x5D):
                return self._finish_number_and_redispatch(b)
            return self._reject(f"Illegal byte 0x{b:02x} in fractional number")

        if mode == MODE_NUM_EXP_SIGN:
            if b in (0x2B, 0x2D):  # '+' / '-'
                self._state = FSMState(
                    mode=MODE_NUM_EXP_FIRST,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b in _DIGIT_BYTES:
                self._state = FSMState(
                    mode=MODE_NUM_EXP,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(f"Expected exponent sign or digit, got 0x{b:02x}")

        if mode == MODE_NUM_EXP_FIRST:
            if b in _DIGIT_BYTES:
                self._state = FSMState(
                    mode=MODE_NUM_EXP,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(f"Expected digit after exponent sign, got 0x{b:02x}")

        if mode == MODE_NUM_EXP:
            if b in _DIGIT_BYTES:
                self._state = FSMState(
                    mode=MODE_NUM_EXP,
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            if b in _WS_BYTES or b in (0x2C, 0x7D, 0x5D):
                return self._finish_number_and_redispatch(b)
            return self._reject(f"Illegal byte 0x{b:02x} in number exponent")

        # --- Literals (true / false / null) ---
        if mode == MODE_IN_LITERAL:
            expected = ord(s.lit_target[s.lit_idx])
            if b != expected:
                return self._reject(
                    f"Expected '{chr(expected)}' in literal {s.lit_target!r}, got 0x{b:02x}"
                )
            next_idx = s.lit_idx + 1
            if next_idx == len(s.lit_target):
                self._state = FSMState(
                    mode=self._post_value_mode(s.stack),
                    stack=s.stack,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            self._state = FSMState(
                mode=MODE_IN_LITERAL,
                stack=s.stack,
                seen_top_keys=s.seen_top_keys,
                lit_target=s.lit_target,
                lit_idx=next_idx,
                bytes_consumed=s.bytes_consumed + 1,
            )
            return True

        # --- Completed Root Object: Only Trailing Whitespace Allowed ---
        if mode == MODE_DONE:
            if b in _WS_BYTES:
                self._state = FSMState(
                    mode=MODE_DONE,
                    seen_top_keys=s.seen_top_keys,
                    bytes_consumed=s.bytes_consumed + 1,
                )
                return True
            return self._reject(
                f"Trailing non-whitespace garbage byte 0x{b:02x} after root JSON object"
            )

        return self._reject(f"Unknown FSM mode: {mode}")


# ---------------------------------------------------------------------------
# 2. PreLayer0DraftPruner (Speculative Truncation + O(1) Partial Rollback)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PruneTrace:
    """Detailed pre-Layer-0 pruning result with O(1) rollback checkpoints."""

    kept_tokens: list[str]
    killed_count: int
    saved_moe_bytes_est: float
    delta_unique_experts_per_layer: float
    reject_token_index: int | None
    reject_byte_offset: int | None
    reject_reason: str
    post_token_states: tuple[FSMState, ...]  # index a = exact state after a accepted tokens


class PreLayer0DraftPruner:
    """
    EXP-055 Pre-Layer-0 Speculative Draft Pruner.

    Evaluates speculative draft tokens `[d_1 .. d_K]` BEFORE Layer 0, truncates
    at the first illegal byte/token `d_j`, leaves the committed FSM state untouched
    until `commit_accepted(a)` is called, and supports O(1) exact rollback on
    partial acceptance `0 <= a <= K_kept`.
    """

    def __init__(
        self,
        fsm: IncrementalJsonToolFSM | None = None,
        n_layers: int = INKLING2_N_LAYERS,
        bytes_per_expert_per_gpu: float = INKLING2_BYTES_PER_EXPERT_PER_GPU,
    ) -> None:
        self.fsm = fsm if fsm is not None else IncrementalJsonToolFSM()
        self.n_layers = n_layers
        self.bytes_per_expert_per_gpu = bytes_per_expert_per_gpu
        self._last_trace: PruneTrace | None = None

    def prune_with_trace(
        self,
        draft_tokens: Sequence[str],
        background_batch_tokens: int = 0,
    ) -> PruneTrace:
        """
        Prune `draft_tokens` strictly before Layer 0 and return full `PruneTrace`
        including O(1) `post_token_states` checkpoints.

        Args:
            draft_tokens: Candidate speculative tokens `[d_1 .. d_K]`.
            background_batch_tokens: Verify-batch tokens contributed by other
                concurrent requests (e.g., `(C - 1) * (1 + K)` for concurrency `C`).
        """
        base_state = self.fsm.snapshot()
        post_states: list[FSMState] = [base_state]
        kept: list[str] = []
        reject_tok_idx: int | None = None
        reject_byte_off: int | None = None
        reject_reason = ""

        for idx, tok in enumerate(draft_tokens):
            tok_snap = self.fsm.snapshot()
            ok, bad_byte = self.fsm.feed_token(tok)
            if ok:
                kept.append(tok)
                post_states.append(self.fsm.snapshot())
            else:
                reject_tok_idx = idx
                reject_byte_off = bad_byte
                reject_reason = self.fsm.error_reason
                self.fsm.restore(tok_snap)
                break

        # Restore committed base_state so speculative evaluation never mutates cursor!
        self.fsm.restore(base_state)

        k_raw = len(draft_tokens)
        k_kept = len(kept)
        killed = k_raw - k_kept

        # Active verify batch includes 1 verified anchor token + draft tokens + other requests
        batch_before = background_batch_tokens + 1 + k_raw
        batch_after = background_batch_tokens + 1 + k_kept
        saved_bytes, delta_u = estimate_moe_hbm_bytes_saved(
            batch_before=batch_before,
            batch_after=batch_after,
            n_layers=self.n_layers,
            bytes_per_expert_per_gpu=self.bytes_per_expert_per_gpu,
        )

        trace = PruneTrace(
            kept_tokens=kept,
            killed_count=killed,
            saved_moe_bytes_est=saved_bytes,
            delta_unique_experts_per_layer=delta_u,
            reject_token_index=reject_tok_idx,
            reject_byte_offset=reject_byte_off,
            reject_reason=reject_reason,
            post_token_states=tuple(post_states),
        )
        self._last_trace = trace
        return trace

    def prune(
        self,
        draft_tokens: Sequence[str],
        background_batch_tokens: int = 0,
    ) -> tuple[list[str], int, float]:
        """
        Prune `draft_tokens` strictly before Layer 0.

        Returns:
            `(kept_tokens, killed_count, saved_moe_bytes_est)`
        """
        trace = self.prune_with_trace(
            draft_tokens=draft_tokens,
            background_batch_tokens=background_batch_tokens,
        )
        return trace.kept_tokens, trace.killed_count, trace.saved_moe_bytes_est

    def commit_accepted(
        self,
        accepted_count: int,
        trace: PruneTrace | None = None,
        bonus_token: str | bytes | None = None,
    ) -> FSMState:
        """
        O(1) exact rollback/advance after target model accepts `accepted_count`
        draft tokens (`0 <= accepted_count <= len(trace.kept_tokens)`), optionally
        advancing by one sampled bonus token.
        """
        tr = trace if trace is not None else self._last_trace
        if tr is None:
            raise RuntimeError("No PruneTrace available to commit.")
        if not (0 <= accepted_count <= len(tr.kept_tokens)):
            raise ValueError(
                f"accepted_count={accepted_count} out of range [0, {len(tr.kept_tokens)}]"
            )

        self.fsm.restore(tr.post_token_states[accepted_count])
        if bonus_token is not None:
            ok, _ = self.fsm.feed_token(bonus_token)
            if not ok:
                raise ValueError(
                    f"Committed bonus token {bonus_token!r} violated FSM: {self.fsm.error_reason}"
                )
        return self.fsm.snapshot()


# ---------------------------------------------------------------------------
# 3. 500-Case Randomized Self-Test & Inkling-2-Small HBM Savings Benchmark
# ---------------------------------------------------------------------------


def _tokenize_subwords(rng: random.Random, text: str) -> list[str]:
    """Split text into realistic BPE-like subword tokens (1..6 chars)."""
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        step = rng.randint(1, 6)
        tokens.append(text[i : i + step])
        i += step
    return tokens


def _make_valid_tool_call_json(rng: random.Random) -> str:
    """Generate realistic coding-agent JSON tool calls with escapes, numbers, booleans, null."""
    variant = rng.choice(["read_file", "rg_search", "list_dir", "nested_escape"])
    if variant == "read_file":
        path = rng.choice(
            [
                "src/router.py",
                "src/kv_cache.py",
                "scripts/exp047_live_router_trim_prototype.py",
                "tests/test_fsm.py",
            ]
        )
        payload = {
            "tool": "read_file",
            "path": path,
            "start_line": rng.randint(1, 120),
            "end_line": rng.choice([None, rng.randint(121, 400)]),
            "dry_run": rng.choice([True, False]),
        }
        return json.dumps(payload)
    if variant == "rg_search":
        pattern = rng.choice(
            [
                r'def\s+"quoted"\(\)',
                r"line1\nline2\tindent",
                r"path\\to\\file",
                r"top_k\s*=\s*8",
            ]
        )
        payload = {
            "tool": "rg_search",
            "pattern": pattern,
            "path": "src",
            "max_matches": rng.randint(10, 80),
            "filters": ["*.py", "src/*"],
        }
        return json.dumps(payload)
    if variant == "list_dir":
        payload = {
            "tool": "list_dir",
            "arguments": {"path": rng.choice([".", "src", "tests"]), "depth": rng.randint(1, 3)},
        }
        return json.dumps(payload)

    # Rich escapes including \uXXXX, negative/float/exp numbers, empty array, null
    payload = {
        "tool": "rg_search",
        "arguments": {
            "pattern": 'match "alpha" \\ beta\n\tgamma',
            "threshold": rng.choice([-0.5, 0, 1.25e-2, 42]),
            "tags": ["moe", "fsm"],
            "cursor": None,
        },
        "dry_run": False,
    }
    raw = json.dumps(payload)
    # Inject a valid \u003c escape inside string value
    return raw.replace("alpha", "\\u003calpha\\u003e", 1)


def _generate_case(rng: random.Random, case_id: int, draft_k: int) -> dict[str, object]:
    """
    Generate one randomized coding-agent speculative JSON tool-call test case
    with known exact ground-truth first-illegal-token index `expected_kept`.

    Categories:
      - valid_escapes      : 100% legal tokens (expected_kept == len(drafts))
      - unescaped_quote    : broken unescaped quote inside string
      - bad_escape_or_ctrl : illegal escape `\\q` or raw newline control char in string
      - trailing_garbage   : hallucinated tokens after closing root `}`
      - invalid_key        : out-of-schema top-level key (e.g., `"hallucinated_arg"`)
      - malformed_syntax   : bad number `01`, trailing comma `,}`, or bad literal `truX`
    """
    categories = [
        "valid_escapes",
        "unescaped_quote",
        "bad_escape_or_ctrl",
        "trailing_garbage",
        "invalid_key",
        "malformed_syntax",
    ]
    category = categories[case_id % len(categories)]

    if category == "valid_escapes":
        full_json = _make_valid_tool_call_json(rng)
        # Ensure we can cross-validate with stdlib json.loads
        json.loads(full_json)
        all_toks = _tokenize_subwords(rng, full_json)
        split_at = rng.randint(1, max(1, len(all_toks) - 1))
        prefix_toks = all_toks[:split_at]
        rem_toks = all_toks[split_at:]
        # Pad with legal trailing whitespace after '}' if shorter than draft_k
        while len(rem_toks) < draft_k:
            rem_toks.append(rng.choice([" ", "\n", "  "]))
        draft_toks = rem_toks[:draft_k]
        return {
            "category": category,
            "prefix": "".join(prefix_toks),
            "drafts": draft_toks,
            "expected_kept": draft_k,
            "full_valid_json": full_json,
        }

    if category == "unescaped_quote":
        prefix = '{"tool": "rg_search", "pattern": "search_'
        good_count = rng.randint(0, draft_k - 1)
        good_toks = [rng.choice(["ab", "cd", "12", "\\n", '\\"']) for _ in range(good_count)]
        # Unescaped quote immediately followed by 'x' (illegal in OBJ_COMMA_OR_END!)
        bad_tok = 'bad"x'
        tail = [rng.choice(["foo", '", "path": "src"', "}", "123"]) for _ in range(draft_k - good_count - 1)]
        return {
            "category": category,
            "prefix": prefix,
            "drafts": good_toks + [bad_tok] + tail,
            "expected_kept": good_count,
        }

    if category == "bad_escape_or_ctrl":
        prefix = '{"tool": "read_file", "path": "src/'
        good_count = rng.randint(0, draft_k - 1)
        good_toks = [rng.choice(["mod", "_a", "1", "\\\\"]) for _ in range(good_count)]
        bad_tok = rng.choice(["\\q", "\\x41", "\\u12ZZ", "raw\nline", "tab\there"])
        tail = [rng.choice([".py", '"}', " ", "tail"]) for _ in range(draft_k - good_count - 1)]
        return {
            "category": category,
            "prefix": prefix,
            "drafts": good_toks + [bad_tok] + tail,
            "expected_kept": good_count,
        }

    if category == "trailing_garbage":
        valid_obj = _make_valid_tool_call_json(rng)
        # Keep the last few tokens before '}' in drafts so some tokens survive, then garbage!
        cut = max(2, len(valid_obj) - rng.randint(2, 12))
        prefix = valid_obj[:cut]
        closing_toks = _tokenize_subwords(rng, valid_obj[cut:])
        # Make sure closing_toks fits strictly before draft_k so garbage lands inside draft_k
        while len(closing_toks) >= draft_k:
            prefix += closing_toks.pop(0)
        ws_pad = rng.randint(0, max(0, draft_k - len(closing_toks) - 1))
        good_toks = closing_toks + [" "] * ws_pad
        bad_tok = rng.choice(["<|eot|>", "Now", "{", "extra", "```"])
        tail = [rng.choice([" I", " will", " run", " it"]) for _ in range(draft_k - len(good_toks) - 1)]
        return {
            "category": category,
            "prefix": prefix,
            "drafts": good_toks + [bad_tok] + tail,
            "expected_kept": len(good_toks),
        }

    if category == "invalid_key":
        prefix = '{"tool": "read_file", '
        # Optional valid whitespace tokens before the bad top-level key
        good_count = rng.randint(0, min(3, draft_k - 1))
        good_toks = [" "] * good_count
        bad_tok = rng.choice(
            [
                '"bogus_key": 1',
                '"exec_cmd": "ls"',
                '"tool": "dup"',  # duplicate top-level key!
                '"zebra": true',
            ]
        )
        tail = [rng.choice([", ", '"path": "a"', "}"]) for _ in range(draft_k - good_count - 1)]
        return {
            "category": category,
            "prefix": prefix,
            "drafts": good_toks + [bad_tok] + tail,
            "expected_kept": good_count,
        }

    # malformed_syntax
    sub = rng.choice(["leading_zero", "trailing_comma", "bad_literal", "missing_colon"])
    if sub == "leading_zero":
        prefix = '{"tool": "read_file", "start_line": '
        good_count = rng.randint(0, min(2, draft_k - 1))
        good_toks = [" "] * good_count
        bad_tok = "012"
    elif sub == "trailing_comma":
        prefix = '{"tool": "list_dir", "path": "src"'
        good_count = rng.randint(0, min(2, draft_k - 1))
        good_toks = [" "] * good_count
        bad_tok = ",}"
    elif sub == "bad_literal":
        prefix = '{"tool": "read_file", "dry_run": '
        good_count = rng.randint(0, min(2, draft_k - 1))
        good_toks = [" "] * good_count
        bad_tok = rng.choice(["truX", "falsE", "nul1"])
    else:
        prefix = '{"tool": "read_file", "path"'
        good_count = rng.randint(0, min(2, draft_k - 1))
        good_toks = [" "] * good_count
        bad_tok = ' "src/router.py"'

    tail = [rng.choice(["}", ", ", "123", " "]) for _ in range(draft_k - good_count - 1)]
    return {
        "category": category,
        "prefix": prefix,
        "drafts": good_toks + [bad_tok] + tail,
        "expected_kept": good_count,
    }


def run_self_test(n_cases: int = 500, seed: int = 2026) -> int:
    """
    Run the 500-case randomized lossless invariance, O(1) rollback, and
    Inkling-2-Small MoE HBM savings self-test.
    """
    rng = random.Random(seed)
    category_counts: dict[str, int] = {}
    category_killed_sum: dict[str, int] = {}
    rollback_exact_matches = 0
    branch_isolation_ok = 0
    valid_json_cross_checks = 0

    # Collect per-draft-length stats for both DSpark-5 (K=5) and EXP-031 Dual-SAM16 (K=16)
    regime_stats: dict[int, list[tuple[int, int]]] = {5: [], 16: []}

    for case_id in range(n_cases):
        draft_k = 16 if ((case_id // 6) % 2 == 0) else 5
        case = _generate_case(rng, case_id, draft_k=draft_k)
        category = str(case["category"])
        prefix = str(case["prefix"])
        drafts = list(case["drafts"])  # type: ignore[arg-type]
        expected_kept = int(case["expected_kept"])  # type: ignore[arg-type]

        # 1. Advance FSM across committed prefix
        fsm = IncrementalJsonToolFSM()
        ok_prefix, bad_pos = fsm.feed_token(prefix)
        assert ok_prefix, (
            f"Case {case_id} ({category}): valid prefix failed at byte {bad_pos}: {fsm.error_reason}"
        )
        state_before_draft = fsm.snapshot()

        # 2. Prune speculative draft sequence strictly BEFORE Layer 0
        pruner = PreLayer0DraftPruner(fsm=fsm)
        trace = pruner.prune_with_trace(drafts, background_batch_tokens=0)

        # Also verify the 3-tuple `prune()` API matches `prune_with_trace()` identically
        kept_tuple, killed_tuple, saved_tuple = pruner.prune(drafts, background_batch_tokens=0)
        assert kept_tuple == trace.kept_tokens
        assert killed_tuple == trace.killed_count
        assert saved_tuple == trace.saved_moe_bytes_est

        # Assert pre-Layer-0 pruning never mutated committed FSM state
        assert fsm.snapshot() == state_before_draft, (
            f"Case {case_id}: pruning mutated committed FSM cursor!"
        )

        # 3. Assert 100% lossless prefix retention & exact first-illegal truncation
        assert len(trace.kept_tokens) == expected_kept, (
            f"Case {case_id} ({category}): expected_kept={expected_kept}, "
            f"got={len(trace.kept_tokens)} (reason={trace.reject_reason!r}, drafts={drafts!r})"
        )
        assert trace.kept_tokens == drafts[:expected_kept]
        assert trace.killed_count == len(drafts) - expected_kept

        # Cross-check complete valid JSON against stdlib json.loads()
        if "full_valid_json" in case:
            full_fsm = IncrementalJsonToolFSM()
            ok_full, _ = full_fsm.feed_token(str(case["full_valid_json"]))
            assert ok_full and full_fsm.is_complete
            valid_json_cross_checks += 1

        # 4. Sibling-branch isolation check: fork an adversarial sibling branch from
        #    `state_before_draft` and verify original trace rollback is untouched!
        sibling_pruner = PreLayer0DraftPruner(fsm=fsm)
        sib_kept, sib_killed, _ = sibling_pruner.prune(["\x00illegal_sibling", "}"])
        assert sib_kept == [] and sib_killed == 2
        assert fsm.snapshot() == state_before_draft
        branch_isolation_ok += 1

        # 5. Exact O(1) rollback proof on partial acceptance `a < K_kept` (when K_kept > 0)
        k_kept = len(trace.kept_tokens)
        if k_kept > 0:
            accepted_a = rng.randint(0, k_kept - 1)  # strictly partial acceptance!
        else:
            accepted_a = 0

        rolled_state = pruner.commit_accepted(accepted_a, trace=trace)

        # Compare bit-for-bit against a brand-new FSM replayed from byte 0
        fresh_fsm = IncrementalJsonToolFSM()
        replay_str = prefix + "".join(trace.kept_tokens[:accepted_a])
        ok_replay, _ = fresh_fsm.feed_token(replay_str)
        assert ok_replay
        assert rolled_state == fresh_fsm.snapshot(), (
            f"Case {case_id}: O(1) rollback state diverged from fresh byte-0 replay!"
        )
        rollback_exact_matches += 1

        # Record metrics
        category_counts[category] = category_counts.get(category, 0) + 1
        category_killed_sum[category] = category_killed_sum.get(category, 0) + trace.killed_count
        regime_stats[draft_k].append((k_kept, trace.killed_count))

    assert rollback_exact_matches == n_cases
    assert branch_isolation_ok == n_cases

    # --- Compute Exact Inkling-2-Small MoE HBM Savings across C=1 and C=3 ---
    summary_rows: list[dict[str, object]] = []
    for label, draft_k in [("DSpark-5 (K=5)", 5), ("EXP-031 Dual-SAM16 (K=16)", 16)]:
        pairs = regime_stats[draft_k]
        avg_kept = sum(k for k, _ in pairs) / len(pairs)
        avg_killed = sum(d for _, d in pairs) / len(pairs)

        for conc, mode_label in [
            (1, "C=1 (single stream)"),
            (3, "C=3 (1 pruned stream)"),
            (3, "C=3 (all 3 streams)"),
        ]:
            saved_gpu_list: list[float] = []
            base_gpu_list: list[float] = []
            delta_u_list: list[float] = []

            if conc == 1:
                for k_kept, _ in pairs:
                    b_before = 1 + draft_k
                    b_after = 1 + k_kept
                    saved_b, du = estimate_moe_hbm_bytes_saved(b_before, b_after)
                    base_b, _ = estimate_moe_hbm_bytes_saved(b_before, 0)
                    saved_gpu_list.append(saved_b)
                    base_gpu_list.append(base_b)
                    delta_u_list.append(du)
            elif "1 pruned" in mode_label:
                bg = (conc - 1) * (1 + draft_k)
                for k_kept, _ in pairs:
                    b_before = bg + 1 + draft_k
                    b_after = bg + 1 + k_kept
                    saved_b, du = estimate_moe_hbm_bytes_saved(b_before, b_after)
                    base_b, _ = estimate_moe_hbm_bytes_saved(b_before, 0)
                    saved_gpu_list.append(saved_b)
                    base_gpu_list.append(base_b)
                    delta_u_list.append(du)
            else:
                # Group consecutive triples of streams to model 3 concurrent agents
                n_triples = len(pairs) // 3
                for t in range(n_triples):
                    k_sum = pairs[3 * t][0] + pairs[3 * t + 1][0] + pairs[3 * t + 2][0]
                    b_before = 3 * (1 + draft_k)
                    b_after = 3 + k_sum
                    saved_b, du = estimate_moe_hbm_bytes_saved(b_before, b_after)
                    base_b, _ = estimate_moe_hbm_bytes_saved(b_before, 0)
                    saved_gpu_list.append(saved_b)
                    base_gpu_list.append(base_b)
                    delta_u_list.append(du)

            mean_saved_mb_gpu = (sum(saved_gpu_list) / len(saved_gpu_list)) / 1e6
            mean_saved_mb_2gpu = mean_saved_mb_gpu * INKLING2_TP_GPUS
            mean_base_mb_gpu = (sum(base_gpu_list) / len(base_gpu_list)) / 1e6
            pct_saved = (mean_saved_mb_gpu / max(mean_base_mb_gpu, 1e-9)) * 100.0
            mean_du = sum(delta_u_list) / len(delta_u_list)
            pro_ms_saved = mean_saved_mb_2gpu / PRO6000_2X_HBM_GBS  # MB / (GB/s) = ms
            spark_ms_saved = mean_saved_mb_2gpu / SPARK_2X_HBM_GBS

            summary_rows.append(
                {
                    "drafter": label,
                    "concurrency": mode_label,
                    "avg_kept": avg_kept,
                    "avg_killed": avg_killed,
                    "delta_u": mean_du,
                    "saved_mb_gpu": mean_saved_mb_gpu,
                    "saved_mb_2gpu": mean_saved_mb_2gpu,
                    "pct_saved": pct_saved,
                    "pro_ms": pro_ms_saved,
                    "spark_ms": spark_ms_saved,
                }
            )

    # --- Crisp Markdown Report ---
    print("# EXP-055 Pre-Layer-0 Incremental JSON-Tool FSM Speculative Pruner — Self-Test\n")
    print("## Invariance & O(1) Rollback Verification (500 Randomized Coding-Agent Cases)\n")
    print("| Verification Check | Passed | Status |")
    print("| :--- | :---: | :---: |")
    print(f"| Lossless Legal-Prefix Retention & Exact First-Illegal Truncation | `{n_cases}/{n_cases}` (100.0%) | PASS |")
    print(f"| O(1) Partial-Accept Rollback (`a < K_kept`) == Fresh Byte-0 Replay | `{rollback_exact_matches}/{n_cases}` (100.0%) | PASS |")
    print(f"| Sibling Draft-Branch Isolation (Zero Cursor Corruption) | `{branch_isolation_ok}/{n_cases}` (100.0%) | PASS |")
    print(f"| Valid-JSON Cross-Check vs `json.loads()` | `{valid_json_cross_checks}/{valid_json_cross_checks}` (100.0%) | PASS |")
    print()

    print("## Category Breakdown\n")
    print("| Draft Failure / Regime Category | Cases | Mean Killed Tokens |")
    print("| :--- | :---: | :---: |")
    for cat in sorted(category_counts):
        cnt = category_counts[cat]
        avg_k = category_killed_sum[cat] / cnt
        print(f"| `{cat}` | `{cnt}` | `{avg_k:.2f}` |")
    print()

    print(
        f"## Inkling-2-Small MoE HBM Bytes Saved Before Layer 0 "
        f"(`{INKLING2_N_LAYERS}L`, `{INKLING2_N_EXPERTS}E` top-`{INKLING2_TOP_K}`, "
        f"`{INKLING2_BYTES_PER_EXPERT_PER_GPU / 1e6:.2f} MB/E/GPU`, Zipf `s={INKLING2_ZIPF_S}`)\n"
    )
    print(
        "| Drafter | Concurrency | Avg Kept / Killed | ΔU / Layer | "
        "Saved MB / GPU | Saved MB (2-GPU) | MoE HBM Saved | PRO6000 / Spark ms |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in summary_rows:
        print(
            f"| {r['drafter']} | {r['concurrency']} | "
            f"`{r['avg_kept']:.2f}` / `{r['avg_killed']:.2f}` | "
            f"`{r['delta_u']:.2f} E` | "
            f"`{r['saved_mb_gpu']:,.1f} MB` | "
            f"`{r['saved_mb_2gpu']:,.1f} MB` | "
            f"`{r['pct_saved']:.1f}%` | "
            f"`{r['pro_ms']:.2f}` / `{r['spark_ms']:.2f} ms` |"
        )
    print()
    print("ALL TESTS PASSED")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="EXP-055: Pre-Layer-0 Incremental JSON-Tool FSM Speculative Pruner"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run the 500-case randomized invariance, rollback, and MoE HBM savings suite.",
    )
    parser.add_argument(
        "--cases",
        type=int,
        default=500,
        help="Number of randomized test cases for --self-test (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="PRNG seed for --self-test (default: 2026).",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test(n_cases=args.cases, seed=args.seed)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
