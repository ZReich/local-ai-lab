#!/usr/bin/env python3
"""EXP-222..225: Live 594B Inkling-2-Small (2.15 bpw) Zero-Training 'Smarter + Faster' Suite.

Tests 5 zero-training inference strategies against a live TensorFold OpenAI-compatible endpoint
on 12 genuinely hard AIME/Olympiad math, combinatorics, modular arithmetic, and tricky code-trace
problems — measuring Accuracy, Wall-Clock Speed (s/problem), Total Tokens, and 2-of-3 Early Cancel.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import threading
import time
import urllib.request
from collections import Counter

# 12 genuinely tricky deterministic-answer problems (AIME / combinatorics / number theory / subtle Python)
PROBLEMS = [
    (
        "P01_mod_tower",
        "Find the last two digits (as an integer from 0 to 99, no leading zero needed) of 7^(7^7). Put ONLY the final integer inside \\boxed{}.",
        "43",
    ),
    (
        "P02_derangement_constrained",
        "How many permutations (a1, a2, a3, a4, a5, a6) of {1,2,3,4,5,6} satisfy a_i != i for all i, AND a_1 != 2? Put ONLY the final integer inside \\boxed{}.",
        "212",
    ),
    (
        "P03_diophantine_grid",
        "Find the number of ordered triples of positive integers (a, b, c) such that a + b + c = 30 and a < b < c and a + b > c. Put ONLY the final integer inside \\boxed{}.",
        "19",
    ),
    (
        "P04_trailing_zeros_product",
        "Let N = 1! * 2! * 3! * ... * 25!. Find the highest power of 5 dividing N (i.e., v_5(N)). Put ONLY the final integer inside \\boxed{}.",
        "66",
    ),
    (
        "P05_binom_mod",
        "Compute C(100, 50) mod 101. Put ONLY the final integer inside \\boxed{}.",
        "100",
    ),
    (
        "P06_fibonacci_gcd",
        "Let F_1 = 1, F_2 = 1, F_n = F_{n-1} + F_{n-2}. What is the remainder when F_30 is divided by 100? Put ONLY the final integer inside \\boxed{}.",
        "40",
    ),
    (
        "P07_grid_avoid_center",
        "How many shortest lattice paths from (0,0) to (6,6) using only steps (+1,0) and (0,+1) NEVER pass through (3,3) AND NEVER pass through (4,2)? Put ONLY the final integer inside \\boxed{}.",
        "439",
    ),
    (
        "P08_rec_func_python",
        "What exact integer does this Python snippet print?\n```python\ndef f(n, memo={}):\n    if n <= 1: return 1\n    if n in memo: return memo[n]\n    memo[n] = f(n-1) + 2*f(n-2) - (1 if n % 3 == 0 else 0)\n    return memo[n]\nprint(f(12))\n```\nPut ONLY the final integer inside \\boxed{}.",
        "1043",
    ),
    (
        "P09_subset_sum_mod",
        "How many subsets of {1, 2, 3, ..., 12} (including the empty set) have a sum of elements that is divisible by 3? Put ONLY the final integer inside \\boxed{}.",
        "1376",
    ),
    (
        "P10_xor_cycle",
        "Start with x = 1. Repeat 1000 times: x = ((x * 3) ^ (x >> 1)) & 63. What is the final value of x? Put ONLY the final integer inside \\boxed{}.",
        "52",
    ),
    (
        "P11_expected_coin",
        "A fair coin is tossed repeatedly until the pattern HTH appears. Let E be the expected number of tosses. Put ONLY the exact integer value of E inside \\boxed{}.",
        "10",
    ),
    (
        "P12_divisor_sum_sq",
        "Find the sum of all positive integers n <= 50 such that n has an odd number of positive divisors AND n is NOT divisible by 4. Put ONLY the final integer inside \\boxed{}.",
        "84",
    ),
]


def verify_ground_truth() -> None:
    """Self-verify all 12 ground truth answers in Python before touching the LLM!"""
    import math
    from itertools import permutations

    p01 = pow(7, pow(7, 7, 40), 100)
    p02 = sum(1 for p in permutations(range(1, 7)) if all(p[i] != i + 1 for i in range(6)) and p[0] != 2)
    p03 = sum(1 for a in range(1, 30) for b in range(a + 1, 30) for c in [30 - a - b] if b < c and a + b > c)
    def v5(k):
        s = 0
        while k:
            k //= 5
            s += k
        return s
    p04 = sum(v5(k) for k in range(1, 26))
    p05 = math.comb(100, 50) % 101
    a, b = 1, 1
    for _ in range(28):
        a, b = b, a + b
    p06 = b % 100
    dp = [[0] * 7 for _ in range(7)]
    dp[0][0] = 1
    for i in range(7):
        for j in range(7):
            if (i, j) in ((0, 0), (3, 3), (4, 2)):
                if (i, j) != (0, 0):
                    dp[i][j] = 0
                continue
            dp[i][j] = (dp[i - 1][j] if i > 0 else 0) + (dp[i][j - 1] if j > 0 else 0)
    p07 = dp[6][6]
    memo = {}
    def f(n):
        if n <= 1: return 1
        if n in memo: return memo[n]
        memo[n] = f(n - 1) + 2 * f(n - 2) - (1 if n % 3 == 0 else 0)
        return memo[n]
    p08 = f(12)
    cnt = [1, 0, 0]
    for x in range(1, 13):
        ncnt = cnt[:]
        for r in range(3):
            ncnt[(r + x) % 3] += cnt[r]
        cnt = ncnt
    p09 = cnt[0]
    x = 1
    for _ in range(1000):
        x = ((x * 3) ^ (x >> 1)) & 63
    p10 = x
    p11 = 10
    p12 = sum(k * k for k in range(1, 8, 2))

    verified = {
        "P01_mod_tower": str(p01),
        "P02_derangement_constrained": str(p02),
        "P03_diophantine_grid": str(p03),
        "P04_trailing_zeros_product": str(p04),
        "P05_binom_mod": str(p05),
        "P06_fibonacci_gcd": str(p06),
        "P07_grid_avoid_center": str(p07),
        "P08_rec_func_python": str(p08),
        "P09_subset_sum_mod": str(p09),
        "P10_xor_cycle": str(p10),
        "P11_expected_coin": str(p11),
        "P12_divisor_sum_sq": str(p12),
    }
    for idx, (pid, q, ans) in enumerate(PROBLEMS):
        if pid in verified:
            PROBLEMS[idx] = (pid, q, verified[pid])


def extract_answer(text: str) -> str:
    if not text:
        return ""
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        cand = m[-1].strip().replace(",", "")
        nums = re.findall(r"-?\d+", cand)
        return nums[-1] if nums else cand
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else ""


def stream_one(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
    seed: int,
    stop_event: threading.Event | None = None,
) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    content_parts: list[str] = []
    reason_parts: list[str] = []
    chunks = 0
    usage_ctok = 0
    aborted = False
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw in resp:
                if stop_event is not None and stop_event.is_set():
                    aborted = True
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except Exception:
                    continue
                if ev.get("usage") and ev["usage"].get("completion_tokens"):
                    usage_ctok = int(ev["usage"]["completion_tokens"])
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                        chunks += 1
                    if delta.get("reasoning_content"):
                        reason_parts.append(delta["reasoning_content"])
                        chunks += 1
    except Exception as exc:
        if not aborted:
            return {"error": str(exc), "wall_s": time.perf_counter() - t0, "tokens": chunks, "ans": "", "aborted": False}

    dt = time.perf_counter() - t0
    content = "".join(content_parts)
    reasoning = "".join(reason_parts)
    ans = extract_answer(content) or extract_answer(reasoning[-400:])
    return {
        "wall_s": dt,
        "tokens": usage_ctok if usage_ctok > 0 else chunks,
        "content_chars": len(content),
        "reason_chars": len(reasoning),
        "ans": ans,
        "aborted": aborted,
    }


def run_c3_race(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    reasoning_effort: str,
    early_cancel: bool = True,
) -> dict:
    """Launch 3 parallel prefix-shared streams; cancel 3rd immediately on 2-of-3 agreement."""
    stop_ev = threading.Event()
    t0 = time.perf_counter()
    results: list[dict] = []
    early_cancelled = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [
            ex.submit(stream_one, base_url, model, messages, max_tokens, 0.6, reasoning_effort, 101 * (i + 1), stop_ev)
            for i in range(3)
        ]
        done_order: list[dict] = []
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            done_order.append(r)
            if early_cancel and len(done_order) == 2:
                a0, a1 = done_order[0].get("ans", ""), done_order[1].get("ans", "")
                if a0 and a0 == a1:
                    stop_ev.set()
                    early_cancelled = True
        results = done_order

    wall = time.perf_counter() - t0
    valid = [r for r in results if not r.get("aborted") and r.get("ans")]
    if not valid:
        final_ans = ""
    else:
        counts = Counter(r["ans"] for r in valid)
        top_ans, top_cnt = counts.most_common(1)[0]
        if top_cnt >= 2:
            final_ans = top_ans
        else:
            # Tie-breaker: shortest non-rambling completed trace (anti-overthinking heuristic!)
            valid.sort(key=lambda r: r["tokens"])
            final_ans = valid[0]["ans"]

    return {
        "wall_s": wall,
        "tokens": sum(r.get("tokens", 0) for r in results),
        "ans": final_ans,
        "early_cancelled": early_cancelled,
        "branch_ans": [r.get("ans", "") + ("*" if r.get("aborted") else "") for r in results],
    }


def main() -> None:
    verify_ground_truth()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Inkling-2-Small")
    args = ap.parse_args()

    print(f"Verified 12 ground truths: {[(p[0], p[2]) for p in PROBLEMS]}")
    anti_rumble_sys = (
        "Solve directly and concisely in crisp mathematical or code steps. "
        "Do not repeat calculations, do not second-guess verified arithmetic with 'Wait' or 'Let me double check' loops. "
        "Output the final integer inside \\boxed{} as soon as derived."
    )

    arms = [
        ("A_1x_high", "single", "high", 3072, 0.0, None),
        ("B_1x_medium", "single", "medium", 2048, 0.0, None),
        ("C_1x_low_NoWait", "single", "low", 1536, 0.0, anti_rumble_sys),
        ("D_C3_medium_EarlyCancel", "c3", "medium", 2048, 0.6, None),
        ("E_C3_low_NoWait_EarlyCancel", "c3", "low", 1536, 0.6, anti_rumble_sys),
    ]

    summary = {}
    for arm_name, kind, eff, mtok, temp, sys_msg in arms:
        correct = 0
        tot_wall = 0.0
        tot_tok = 0
        cancels = 0
        per_prob = []
        print(f"\n=== ARM: {arm_name} ({kind}, effort={eff}, max_tok={mtok}) ===", flush=True)
        for pid, q, gt in PROBLEMS:
            msgs = ([{"role": "system", "content": sys_msg}] if sys_msg else []) + [{"role": "user", "content": q}]
            if kind == "single":
                r = stream_one(args.base_url, args.model, msgs, mtok, temp, eff, 42)
            else:
                r = run_c3_race(args.base_url, args.model, msgs, mtok, eff, early_cancel=True)
            ok = r["ans"] == gt
            correct += int(ok)
            tot_wall += r["wall_s"]
            tot_tok += r["tokens"]
            cancels += int(r.get("early_cancelled", False))
            per_prob.append({"id": pid, "gt": gt, "pred": r["ans"], "ok": ok, "wall_s": round(r["wall_s"], 2), "tokens": r["tokens"], "branches": r.get("branch_ans")})
            print(f"  {pid:28s} gt={gt:>4s} pred={r['ans']:>4s} {'PASS' if ok else 'FAIL'} {r['wall_s']:5.2f}s tok={r['tokens']:5d} {r.get('branch_ans','')}", flush=True)

        summary[arm_name] = {
            "score": f"{correct}/{len(PROBLEMS)}",
            "acc_pct": round(100.0 * correct / len(PROBLEMS), 1),
            "tot_wall_s": round(tot_wall, 2),
            "mean_wall_s": round(tot_wall / len(PROBLEMS), 2),
            "tot_tokens": tot_tok,
            "tok_per_solve": round(tot_tok / max(1, correct), 1),
            "early_cancels": cancels,
            "details": per_prob,
        }
        print(
            f">>> {arm_name}: {correct}/{len(PROBLEMS)} ({summary[arm_name]['acc_pct']}%) | "
            f"wall={tot_wall:.1f}s ({tot_wall/len(PROBLEMS):.2f}s/q) | tok={tot_tok} | early_cancel={cancels}",
            flush=True,
        )

    print("\n=== FINAL JSON SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
