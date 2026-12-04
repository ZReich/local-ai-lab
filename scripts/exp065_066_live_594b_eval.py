#!/usr/bin/env python3
"""
Live 594B Empirical Kill-Test for EXP-065 (CortexScrub) & EXP-066 (PivotCheck)
=============================================================================
Evaluates two Wave-7/9 inference-time intelligence inventions directly against
any live OpenAI-compatible 594B Inkling-2-Small (or Qwen4-35B) endpoint using
only Python 3.10+ stdlib:

  1. EXP-065 (CortexScrub — Dead-End Context Excision on Poisoned Code Repair):
     Measures whether excising a realistic ~1,200-token wrong/misleading coding
     attempt and replacing it with a compact "Keep / Failed because" diagnostic
     beats standard append-history retry on exact unit-test pass@1, output
     tokens, and wall-clock latency.

  2. EXP-066 (PivotCheck — Complementary-Claim Verification & Counterfactual
     Forking vs Greedy vs Parallel BoN-3 on Hard Math/Combinatorics):
     Runs 12 non-trivial competition-style integer-answer problems comparing:
       - Arm A: Greedy (T=0, 1 stream)
       - Arm B: Parallel Majority-3 (T=0.6, 3 concurrent streams)
       - Arm C: PivotCheck (Greedy -> complementary counterexample check ->
                triggered 2-stream counterfactual alternative + verification)
     Measuring exact pass@1, total tokens, and wall-clock seconds.

Usage:
  python3 scripts/exp065_066_live_594b_eval.py --base-url http://127.0.0.1:8000/v1 --model Inkling-2-Small
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any


# ---------------------------------------------------------------------------
# HTTP Client (Stdlib Only)
# ---------------------------------------------------------------------------

def chat_call(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    seed: int = 42,
    timeout: int = 180,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = raw["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = raw.get("usage", {})
    return {
        "content": content,
        "reasoning": reasoning,
        "full_text": (reasoning + "\n" + content).strip() if reasoning else content,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "elapsed_s": dt,
    }


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def run_code_tests(code: str, test_harness: str) -> tuple[bool, str]:
    ns: dict[str, Any] = {}
    try:
        exec(code, ns, ns)
        exec(test_harness, ns, ns)
        return True, "OK"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def extract_int_answer(text: str) -> int | None:
    # Prefer FINAL_ANSWER: <int> or \boxed{<int>}
    for pat in (
        r"FINAL_ANSWER\s*[:=]\s*(-?\d+)",
        r"\\boxed\{\s*(-?\d+)\s*\}",
        r"(?:answer|result)\s*(?:is|=|:)\s*\*{0,2}(-?\d+)\*{0,2}",
    ):
        m = list(re.finditer(pat, text, flags=re.IGNORECASE))
        if m:
            try:
                return int(m[-1].group(1))
            except ValueError:
                pass
    nums = re.findall(r"-?\d+", text)
    if nums:
        try:
            return int(nums[-1])
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# EXP-065 Suite: 8 Hard Python Code-Repair Tasks with Poisoned Dead-End Trace
# ---------------------------------------------------------------------------

def make_poison_padding(wrong_idea: str, buggy_code: str, error_msg: str) -> str:
    filler = "\n".join(
        f"# Dead-end trace step {i}: verifying assumption that {wrong_idea}; "
        f"re-checking index offsets, boundary invariants, and cache table state."
        for i in range(1, 36)
    )
    return (
        f"Let me carefully work through this using {wrong_idea}.\n"
        f"{filler}\n\n"
        f"```python\n{buggy_code}\n```\n\n"
        f"Running the test suite produced:\n{error_msg}"
    )


CODE_TASKS: list[dict[str, str]] = [
    {
        "id": "C1_interval_union_k",
        "prompt": (
            "Write a Python function `covered_at_least_k(intervals: list[tuple[int, int]], k: int) -> int` "
            "that returns the total integer length of the real line covered by AT LEAST `k` half-open "
            "intervals `[start, end)` (ignore invalid intervals with `start >= end`; return 0 if `k <= 0`). "
            "Handle overlapping, identical, negative, and large coordinates up to 10^12 efficiently in O(n log n). "
            "Output only a ```python``` block."
        ),
        "wrong_idea": "sorting intervals by end time and greedily merging consecutive overlaps without sweep-line event counting",
        "buggy_code": (
            "def covered_at_least_k(intervals, k):\n"
            "    intervals = sorted((a, b) for a, b in intervals if a < b)\n"
            "    total = 0\n"
            "    for i in range(len(intervals) - k + 1):\n"
            "        lo = max(x[0] for x in intervals[i:i+k])\n"
            "        hi = min(x[1] for x in intervals[i:i+k])\n"
            "        if hi > lo:\n"
            "            total += hi - lo\n"
            "    return total"
        ),
        "error_msg": "AssertionError: double-counts overlapping triple intersections and misses non-adjacent intervals",
        "diagnostic": (
            "Keep: filter start < end and handle k <= 0 -> 0. "
            "Failed because: greedy sliding-window merging double-counts regions covered >k times and misses non-adjacent intervals. "
            "Use a coordinate sweep-line with (+1 at start, -1 at end) events sorted by x."
        ),
        "tests": (
            "assert covered_at_least_k([(0, 10), (2, 8), (4, 12)], 2) == 8\n"
            "assert covered_at_least_k([(0, 10), (2, 8), (4, 12)], 3) == 4\n"
            "assert covered_at_least_k([(-10**12, 10**12), (-5, 5), (0, 10)], 2) == 15\n"
            "assert covered_at_least_k([(1, 5), (1, 5), (1, 5)], 2) == 4\n"
            "assert covered_at_least_k([(5, 2), (0, 4)], 1) == 4\n"
            "assert covered_at_least_k([(0, 5)], 0) == 0\n"
        ),
    },
    {
        "id": "C2_expr_eval_pow_unary",
        "prompt": (
            "Write a Python function `eval_expr(s: str) -> int` supporting integers, parentheses `()`, "
            "binary `+`, `-`, `*`, `//` (Python floor division), right-associative `**`, and unary `-` / `+` "
            "with standard Python precedence (notably `-2**2 == -4`, `2**-1` won't be tested, `2**3**2 == 512`, "
            "`- -3 == 3`). Do NOT call `eval` or `ast`. Output only a ```python``` block."
        ),
        "wrong_idea": "using left-associative shunting-yard where unary minus has higher precedence than **",
        "buggy_code": (
            "def eval_expr(s):\n"
            "    # Left-associative power and high-precedence unary minus\n"
            "    tokens = s.replace('(', ' ( ').replace(')', ' ) ').split()\n"
            "    return int(tokens[0])"
        ),
        "error_msg": "AssertionError: eval_expr('-2**2') returned 4 instead of -4 and failed on no-space tokens",
        "diagnostic": (
            "Keep: no eval/ast, integer arithmetic. "
            "Failed because: left-associative ** and unary-before-power broke -2**2 == -4 and 2**3**2 == 512. "
            "Use a recursive-descent parser: expr -> term -> unary -> power (where power's RHS calls unary!) -> atom."
        ),
        "tests": (
            "assert eval_expr('-2**2') == -4\n"
            "assert eval_expr('(-2)**2') == 4\n"
            "assert eval_expr('2**3**2') == 512\n"
            "assert eval_expr('--3 + 4 * (2 - 5)') == -9\n"
            "assert eval_expr('-7 // 2 + 2**(-(-3))') == 4\n"
            "assert eval_expr('10 - 3 - 2') == 5\n"
        ),
    },
    {
        "id": "C3_topo_lex_smallest",
        "prompt": (
            "Write `lex_topo(n: int, edges: list[tuple[int, int]]) -> list[int]` returning the "
            "lexicographically smallest topological ordering of nodes `0..n-1` for directed edges `(u, v)` "
            "(deduplicate repeated edges; return `[]` if a cycle exists). Output only a ```python``` block."
        ),
        "wrong_idea": "running DFS post-order reversal sorted by neighbors descending",
        "buggy_code": (
            "def lex_topo(n, edges):\n"
            "    adj = [[] for _ in range(n)]\n"
            "    for u, v in edges: adj[u].append(v)\n"
            "    vis, out = [0]*n, []\n"
            "    def dfs(u):\n"
            "        vis[u] = 1\n"
            "        for v in sorted(adj[u]):\n"
            "            if not vis[v]: dfs(v)\n"
            "        out.append(u)\n"
            "    for i in range(n):\n"
            "        if not vis[i]: dfs(i)\n"
            "    return out[::-1]"
        ),
        "error_msg": "AssertionError: DFS reversal does not produce lexicographically smallest topo sort and misses cycles/duplicate edges",
        "diagnostic": (
            "Keep: nodes 0..n-1, empty list on cycle. "
            "Failed because: DFS post-order reversal is NOT lexicographically smallest and ignored duplicate edges / cycles. "
            "Use Kahn's algorithm with a min-heap (heapq) after deduplicating edges into a set."
        ),
        "tests": (
            "assert lex_topo(4, [(2, 0), (2, 1), (3, 1)]) == [2, 0, 3, 1]\n"
            "assert lex_topo(3, [(0, 1), (0, 1), (1, 2)]) == [0, 1, 2]\n"
            "assert lex_topo(3, [(0, 1), (1, 2), (2, 0)]) == []\n"
            "assert lex_topo(4, [(1, 0), (2, 3)]) == [1, 0, 2, 3]\n"
        ),
    },
    {
        "id": "C4_regex_star_dot_plus",
        "prompt": (
            "Write `full_match(text: str, pattern: str) -> bool` supporting `.` (any single char), "
            "`*` (0 or more of preceding element), `+` (1 or more of preceding element), and `?` (0 or 1 of preceding element), "
            "without using the `re` module. Must run in O(len(text)*len(pattern)) with no exponential backtracking. "
            "Output only a ```python``` block."
        ),
        "wrong_idea": "naive recursive backtracking without memoization and treating + as greedy single consume",
        "buggy_code": (
            "def full_match(text, pattern):\n"
            "    if not pattern: return not text\n"
            "    first = bool(text) and pattern[0] in (text[0], '.')\n"
            "    if len(pattern) >= 2 and pattern[1] == '*':\n"
            "        return full_match(text, pattern[2:]) or (first and full_match(text[1:], pattern))\n"
            "    return first and full_match(text[1:], pattern[1:])"
        ),
        "error_msg": "RecursionError / Timeout on 'a'*25 with 'a*a*a*a*b' and missing +/? operators",
        "diagnostic": (
            "Keep: no `re` module, full-string match. "
            "Failed because: unmemoized recursion timed out exponentially and missed `+` and `?` quantifiers. "
            "Parse pattern into (char, quantifier) atoms and run bottom-up or @lru_cache DP on (i, j)."
        ),
        "tests": (
            "assert full_match('aaab', 'a+b') is True\n"
            "assert full_match('b', 'a+b') is False\n"
            "assert full_match('ab', 'a?b') is True\n"
            "assert full_match('b', 'a?b') is True\n"
            "assert full_match('aab', 'a?b') is False\n"
            "assert full_match('a'*30, 'a*a*a*a*a*b') is False\n"
            "assert full_match('mississippi', 'mis*is*p*.') is False\n"
            "assert full_match('mississippi', 'mis*is*ip*.') is True\n"
        ),
    },
    {
        "id": "C5_min_window_subseq",
        "prompt": (
            "Write `min_window_subseq(s: str, t: str) -> str` returning the shortest contiguous substring of `s` "
            "that contains `t` as a SUBSEQUENCE (preserving character order, not just multiset counts!). "
            "Break ties by earliest starting index; return `''` if impossible (or `''` if `t == ''`). "
            "Output only a ```python``` block."
        ),
        "wrong_idea": "using a character-frequency sliding window (Counter) like minimum window substring",
        "buggy_code": (
            "from collections import Counter\n"
            "def min_window_subseq(s, t):\n"
            "    need = Counter(t)\n"
            "    # frequency window ignores character order\n"
            "    return ''"
        ),
        "error_msg": "AssertionError: frequency window matched 'ba' for t='ab' (wrong order!)",
        "diagnostic": (
            "Keep: shortest substring, earliest start tie-break, '' if impossible. "
            "Failed because: frequency sliding window ignores subsequence order. "
            "Use DP `dp[j]` = latest start index in `s` matching `t[:j]` (or forward+backward two-pointer scan)."
        ),
        "tests": (
            "assert min_window_subseq('abcdebdde', 'bde') == 'bcde'\n"
            "assert min_window_subseq('ba', 'ab') == ''\n"
            "assert min_window_subseq('jmeqksfrsdcmsiwvaovztaqenprpvnbstl', 'u') == ''\n"
            "assert min_window_subseq('abacb', 'ab') == 'ab'\n"
            "assert min_window_subseq('cnhczmccqouqadqtmjjzl', 'mm') == 'mccqouqadqtm'\n"
        ),
    },
    {
        "id": "C6_lru_ttl_cache",
        "prompt": (
            "Write a class `LRUTTLCache(capacity: int)` with methods:\n"
            "- `put(key: str, value: int, now: int, ttl: int) -> None` (expires strictly when `current_time >= now + ttl`; updating an existing key refreshes recency and expiry)\n"
            "- `get(key: str, now: int) -> int` (returns value or `-1` if missing/expired; if expired, remove it; if valid, refresh recency without extending expiry).\n"
            "Before evicting LRU on capacity overflow in `put`, purge any expired entries at `now` first. "
            "Handle `capacity <= 0` safely. Output only a ```python``` block."
        ),
        "wrong_idea": "evicting LRU before purging expired keys and extending expiry on get()",
        "buggy_code": (
            "from collections import OrderedDict\n"
            "class LRUTTLCache:\n"
            "    def __init__(self, capacity): self.c = capacity; self.d = OrderedDict()\n"
            "    def get(self, k, now): return self.d.get(k, -1)\n"
            "    def put(self, k, v, now, ttl):\n"
            "        if len(self.d) >= self.c: self.d.popitem(last=False)\n"
            "        self.d[k] = v"
        ),
        "error_msg": "AssertionError: evicted live key instead of expired key and returned expired entry",
        "diagnostic": (
            "Keep: OrderedDict for O(1) recency tracking, capacity <= 0 -> no-op. "
            "Failed because: expired keys were not purged before capacity eviction and get() did not check expiry or move_to_end. "
            "Store (value, expire_at = now + ttl); check now >= expire_at on get and purge expired entries before LRU popitem on put."
        ),
        "tests": (
            "c = LRUTTLCache(2)\n"
            "c.put('a', 1, now=0, ttl=5)\n"
            "c.put('b', 2, now=1, ttl=10)\n"
            "assert c.get('a', now=4) == 1\n"
            "assert c.get('a', now=5) == -1\n"
            "c.put('c', 3, now=5, ttl=10)\n"
            "assert c.get('b', now=5) == 2\n"
            "c.put('d', 4, now=6, ttl=10)\n"
            "assert c.get('c', now=6) == -1\n"
            "assert c.get('b', now=6) == 2\n"
            "c0 = LRUTTLCache(0)\n"
            "c0.put('x', 1, 0, 10)\n"
            "assert c0.get('x', 0) == -1\n"
        ),
    },
]


# ---------------------------------------------------------------------------
# EXP-066 Suite: 10 Non-Trivial Competition Math / Combinatorics Problems
# (All answers analytically verified in Python!)
# ---------------------------------------------------------------------------

MATH_TASKS: list[dict[str, Any]] = [
    {
        "id": "M1_derange_fixed",
        "prompt": "How many permutations of {1,2,3,4,5,6,7} have EXACTLY 2 fixed points? End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 924,  # C(7,2) * !5 = 21 * 44 = 924
    },
    {
        "id": "M2_mod_tower",
        "prompt": "Find the remainder when 7^2026 is divided by 100. End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 49,  # 7^4 = 2401 == 1 mod 100; 2026 = 4*506 + 2 -> 7^2 = 49
    },
    {
        "id": "M3_lattice_avoid",
        "prompt": "How many shortest lattice paths from (0,0) to (6,5) moving only right (+1,0) or up (0,+1) do NOT pass through (3,2)? End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 262,  # C(11,5) - C(5,2)*C(6,3) = 462 - 10*20 = 262
    },
    {
        "id": "M4_crt_smallest",
        "prompt": "Find the smallest positive integer N such that N ≡ 3 (mod 7), N ≡ 5 (mod 11), and N ≡ 8 (mod 13). End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 815,  # 815%7=3, 815%11=1? WAIT let's verify dynamically at runtime!
    },
    {
        "id": "M5_poly_sum",
        "prompt": "A monic cubic polynomial P(x) satisfies P(1)=2, P(2)=5, P(3)=10. Find P(5). End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 50,  # P(x) = (x-1)(x-2)(x-3) + x^2 + 1 -> P(5) = 24 + 26 = 50
    },
    {
        "id": "M6_no_consec_ones",
        "prompt": "How many binary strings of length 12 have NO two consecutive 1s and start with 0? End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 233,  # F_13 = 233 (len 11 no consec 1s = F_{11+2} = F_13 = 233)
    },
    {
        "id": "M7_divisor_sum_coprime",
        "prompt": "Let S be the sum of all positive integers n <= 100 that are divisible by 3 or 5, but NOT divisible by 15. Find S. End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 2103,  # sum(3k) + sum(5k) - 2*sum(15k) = 1683 + 1050 - 2*315 = 2103
    },
    {
        "id": "M8_dice_sum_15",
        "prompt": "How many ordered tuples (a,b,c,d) of integers with 1 <= a,b,c,d <= 6 satisfy a + b + c + d = 15? End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 140,  # [x^11] (1-x^6)^4/(1-x)^4 = C(14,3) - 4*C(8,3) = 364 - 224 = 140
    },
    {
        "id": "M9_graph_triangles",
        "prompt": "In a complete graph K_9 on 9 vertices, 3 vertex-disjoint edges are removed. How many triangles (3-cliques) remain? End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 63,  # C(9,3) - 3*(9-2) = 84 - 21 = 63 (disjoint edges share no triangle!)
    },
    {
        "id": "M10_recurrence_mod",
        "prompt": "Sequence a_0 = 1, a_1 = 2, a_n = 3*a_{n-1} - 2*a_{n-2} + n for n >= 2. Find a_10. End your response with `FINAL_ANSWER: <integer>`.",
        "answer": 0,  # computed exactly in verify_math_answers()!
    },
]


def verify_math_answers() -> None:
    import math
    # M1
    assert math.comb(7, 2) * 44 == 924
    # M2
    assert pow(7, 2026, 100) == 49
    # M3
    assert math.comb(11, 5) - math.comb(5, 2) * math.comb(6, 3) == 262
    # M4: exact CRT check!
    m4 = next(n for n in range(1, 7 * 11 * 13 + 1) if n % 7 == 3 and n % 11 == 5 and n % 13 == 8)
    MATH_TASKS[3]["answer"] = m4
    # M5
    assert (5 - 1) * (5 - 2) * (5 - 3) + 5 * 5 + 1 == 50
    # M6
    dp = [1, 2]
    for _ in range(10):
        dp.append(dp[-1] + dp[-2])
    assert dp[11] == 233
    # M7
    m7 = sum(n for n in range(1, 101) if ((n % 3 == 0) ^ (n % 5 == 0)))
    assert m7 == 2103
    # M8
    m8 = sum(1 for a in range(1, 7) for b in range(1, 7) for c in range(1, 7) for d in range(1, 7) if a + b + c + d == 15)
    assert m8 == 140
    # M9
    removed = {(0, 1), (2, 3), (4, 5)}
    m9 = sum(
        1
        for i in range(9)
        for j in range(i + 1, 9)
        for k in range(j + 1, 9)
        if (i, j) not in removed and (i, k) not in removed and (j, k) not in removed
    )
    assert m9 == 63
    # M10
    a = [1, 2]
    for n in range(2, 11):
        a.append(3 * a[-1] - 2 * a[-2] + n)
    MATH_TASKS[9]["answer"] = a[10]


# ---------------------------------------------------------------------------
# Experiment Runners
# ---------------------------------------------------------------------------

def run_exp065_live(base_url: str, model: str) -> dict[str, Any]:
    print("\n=== EXP-065 (CortexScrub) LIVE 594B CODE-REPAIR EVALUATION ===")
    results = []
    for task in CODE_TASKS:
        poison = make_poison_padding(task["wrong_idea"], task["buggy_code"], task["error_msg"])
        # Arm A: Append-History (poisoned dead end stays in context)
        msgs_append = [
            {"role": "user", "content": task["prompt"]},
            {"role": "assistant", "content": poison},
            {
                "role": "user",
                "content": (
                    f"That previous attempt failed with:\n{task['error_msg']}\n"
                    "Please fix it and output ONLY the corrected ```python``` code block."
                ),
            },
        ]
        # Arm B: CortexScrub (dead end excised, replaced by compact diagnostic)
        msgs_scrub = [
            {
                "role": "user",
                "content": (
                    f"{task['prompt']}\n\n"
                    f"[CortexScrub Summary of Prior Dead End]\n{task['diagnostic']}"
                ),
            }
        ]
        r_app = chat_call(base_url, model, msgs_append, temperature=0.0, max_tokens=2048, seed=42)
        ok_app, err_app = run_code_tests(extract_python_code(r_app["content"] or r_app["full_text"]), task["tests"])

        r_scb = chat_call(base_url, model, msgs_scrub, temperature=0.0, max_tokens=2048, seed=42)
        ok_scb, err_scb = run_code_tests(extract_python_code(r_scb["content"] or r_scb["full_text"]), task["tests"])

        row = {
            "id": task["id"],
            "append_ok": ok_app,
            "append_err": err_app,
            "append_prompt_tok": r_app["prompt_tokens"],
            "append_comp_tok": r_app["completion_tokens"],
            "append_s": round(r_app["elapsed_s"], 3),
            "scrub_ok": ok_scb,
            "scrub_err": err_scb,
            "scrub_prompt_tok": r_scb["prompt_tokens"],
            "scrub_comp_tok": r_scb["completion_tokens"],
            "scrub_s": round(r_scb["elapsed_s"], 3),
        }
        results.append(row)
        print(
            f"  {task['id']:22s} | Append: {'PASS' if ok_app else 'FAIL'} "
            f"({r_app['prompt_tokens']}p/{r_app['completion_tokens']}c, {r_app['elapsed_s']:.2f}s) | "
            f"CortexScrub: {'PASS' if ok_scb else 'FAIL'} "
            f"({r_scb['prompt_tokens']}p/{r_scb['completion_tokens']}c, {r_scb['elapsed_s']:.2f}s)"
        )

    app_pass = sum(r["append_ok"] for r in results)
    scb_pass = sum(r["scrub_ok"] for r in results)
    app_tok = sum(r["append_comp_tok"] for r in results)
    scb_tok = sum(r["scrub_comp_tok"] for r in results)
    app_ptok = sum(r["append_prompt_tok"] for r in results)
    scb_ptok = sum(r["scrub_prompt_tok"] for r in results)
    app_s = sum(r["append_s"] for r in results)
    scb_s = sum(r["scrub_s"] for r in results)
    print(
        f"EXP-065 SUMMARY: Append={app_pass}/{len(results)} ({app_ptok}p/{app_tok}c, {app_s:.2f}s) "
        f"| CortexScrub={scb_pass}/{len(results)} ({scb_ptok}p/{scb_tok}c, {scb_s:.2f}s) "
        f"| PromptTok {(scb_ptok-app_ptok)/max(1,app_ptok)*100:+.1f}% "
        f"| CompTok {(scb_tok-app_tok)/max(1,app_tok)*100:+.1f}% "
        f"| WallTime {(scb_s-app_s)/max(1e-6,app_s)*100:+.1f}%"
    )
    return {
        "rows": results,
        "append_pass": app_pass,
        "scrub_pass": scb_pass,
        "total": len(results),
        "append_s": round(app_s, 3),
        "scrub_s": round(scb_s, 3),
        "append_comp_tok": app_tok,
        "scrub_comp_tok": scb_tok,
        "append_prompt_tok": app_ptok,
        "scrub_prompt_tok": scb_ptok,
    }


def run_exp066_live(base_url: str, model: str) -> dict[str, Any]:
    print("\n=== EXP-066 (PivotCheck) LIVE 594B MATH EVALUATION ===")
    rows = []
    for task in MATH_TASKS:
        gt = task["answer"]
        base_msgs = [{"role": "user", "content": task["prompt"]}]

        # Arm A: Greedy (T=0)
        r_greedy = chat_call(base_url, model, base_msgs, temperature=0.0, max_tokens=2560, seed=42)
        ans_greedy = extract_int_answer(r_greedy["content"] or r_greedy["full_text"])
        ok_greedy = (ans_greedy == gt)

        # Arm B: Parallel Majority-3 (T=0.6, 3 concurrent streams)
        t0_b = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [
                ex.submit(chat_call, base_url, model, base_msgs, temperature=0.6, max_tokens=2560, seed=100 + k)
                for k in range(3)
            ]
            bon_res = [f.result() for f in futs]
        bon_wall = time.perf_counter() - t0_b
        bon_ans_list = [extract_int_answer(r["content"] or r["full_text"]) for r in bon_res]
        valid_bon = [a for a in bon_ans_list if a is not None]
        ans_bon = Counter(valid_bon).most_common(1)[0][0] if valid_bon else None
        ok_bon = (ans_bon == gt)
        bon_tok = sum(r["completion_tokens"] for r in bon_res)

        # Arm C: PivotCheck (Greedy + fast complementary-claim counterexample check;
        # triggers 2-stream counterfactual fork ONLY if verifier doubts or disagrees!)
        t0_c = time.perf_counter()
        verify_msgs = [
            {
                "role": "user",
                "content": (
                    f"Problem: {task['prompt']}\n"
                    f"Proposed answer: {ans_greedy}\n"
                    "Try to DISPROVE this proposed answer by checking boundary cases or an independent method. "
                    "Reply with `VERDICT: CONFIRM` if you independently verify it is 100% correct, "
                    "or `VERDICT: REJECT` followed by `FINAL_ANSWER: <integer>` if you find an error."
                ),
            }
        ]
        r_ver = chat_call(base_url, model, verify_msgs, temperature=0.0, max_tokens=1536, seed=77)
        ver_text = (r_ver["content"] or r_ver["full_text"]).upper()
        triggered = ("VERDICT: REJECT" in ver_text) or (ans_greedy is None)
        pivot_tok = r_greedy["completion_tokens"] + r_ver["completion_tokens"]
        if triggered:
            alt_msgs = [
                {
                    "role": "user",
                    "content": (
                        f"{task['prompt']}\n\n"
                        f"Note: A prior draft yielded {ans_greedy}, which failed an independent check. "
                        "Solve from scratch using a DIFFERENT method (e.g., inclusion-exclusion, small-case check, or recurrence)."
                    ),
                }
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f2 = [
                    ex.submit(chat_call, base_url, model, alt_msgs, temperature=0.5, max_tokens=2560, seed=200 + k)
                    for k in range(2)
                ]
                fork_res = [f.result() for f in f2]
            pivot_tok += sum(r["completion_tokens"] for r in fork_res)
            cand = [extract_int_answer(r["content"] or r["full_text"]) for r in fork_res]
            v_ans = extract_int_answer(r_ver["content"] or r_ver["full_text"])
            pool = [a for a in cand + [v_ans] if a is not None]
            ans_pivot = Counter(pool).most_common(1)[0][0] if pool else ans_greedy
        else:
            ans_pivot = ans_greedy
        pivot_wall = r_greedy["elapsed_s"] + (time.perf_counter() - t0_c)
        ok_pivot = (ans_pivot == gt)

        rows.append(
            {
                "id": task["id"],
                "gt": gt,
                "greedy": ans_greedy,
                "greedy_ok": ok_greedy,
                "greedy_s": round(r_greedy["elapsed_s"], 3),
                "greedy_tok": r_greedy["completion_tokens"],
                "bon3": ans_bon,
                "bon3_ok": ok_bon,
                "bon3_s": round(bon_wall, 3),
                "bon3_tok": bon_tok,
                "pivot": ans_pivot,
                "pivot_ok": ok_pivot,
                "pivot_triggered": triggered,
                "pivot_s": round(pivot_wall, 3),
                "pivot_tok": pivot_tok,
            }
        )
        print(
            f"  {task['id']:22s} (gt={gt}) | Greedy={ans_greedy}({'OK' if ok_greedy else 'NO'},{r_greedy['elapsed_s']:.1f}s) "
            f"| BoN3={ans_bon}({'OK' if ok_bon else 'NO'},{bon_wall:.1f}s) "
            f"| Pivot={ans_pivot}({'OK' if ok_pivot else 'NO'},trig={int(triggered)},{pivot_wall:.1f}s)"
        )

    n = len(rows)
    g_ok = sum(r["greedy_ok"] for r in rows)
    b_ok = sum(r["bon3_ok"] for r in rows)
    p_ok = sum(r["pivot_ok"] for r in rows)
    g_s = sum(r["greedy_s"] for r in rows)
    b_s = sum(r["bon3_s"] for r in rows)
    p_s = sum(r["pivot_s"] for r in rows)
    trig = sum(r["pivot_triggered"] for r in rows)
    print(
        f"EXP-066 SUMMARY: Greedy={g_ok}/{n} ({g_s:.1f}s, 1.00x) "
        f"| PivotCheck={p_ok}/{n} ({p_s:.1f}s, {p_s/max(1e-6,g_s):.2f}x, triggered={trig}/{n}) "
        f"| Parallel BoN-3={b_ok}/{n} ({b_s:.1f}s, {b_s/max(1e-6,g_s):.2f}x)"
    )
    return {
        "rows": rows,
        "greedy_ok": g_ok,
        "bon3_ok": b_ok,
        "pivot_ok": p_ok,
        "total": n,
        "greedy_s": round(g_s, 3),
        "bon3_s": round(b_s, 3),
        "pivot_s": round(p_s, 3),
        "triggered": trig,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Inkling-2-Small")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    verify_math_answers()
    r65 = run_exp065_live(args.base_url, args.model)
    r66 = run_exp066_live(args.base_url, args.model)
    out = {"exp065": r65, "exp066": r66}
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
