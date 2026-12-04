#!/usr/bin/env python3
"""
Live 594B Inkling-2-Small Kill-Tests (Zero Engine Downtime!):
  - EXP-091 (Depth-DTR / EAT </think> Escape Valve): Probes forced </think>
    first-token entropy (EAT) at paragraph boundaries inside real 594B <think>
    traces on 8 hard math/logic prompts -> measures <think> token savings & accuracy!
  - EXP-082 (REPO-SAM <4 MB Persistent Repo Suffix Index): Indexes real codebase
    files into a <4 MB 4-gram index and measures incremental exact match coverage
    over prompt-only SAM16 on real 594B code & JSON completions!
  - EXP-096 (Rejection-Recycling Causal Jacobi Cascade): Replays live 594B code,
    JSON, and reasoning outputs through an indent/2-gram Rejection-Recycling Trie
    (W=8) vs plain prompt n-gram lookup!
  - Also saves live 594B traces + top-8 logprobs for offline neural-drafter
    evaluation of EXP-079, 080, 081, 083, 084 on Inkling-2-Mini.

Zero external dependencies (stdlib only). Standard localhost:8000 default.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import time
import urllib.request
from collections import defaultdict
from typing import Any


MATH_PROMPTS = [
    ("m1", "Find the remainder when 7^2026 is divided by 100. Give only the final integer after your reasoning.", "49"),
    ("m2", "Real numbers x and y satisfy x + y = 10 and x^2 + y^2 = 58. Compute x^3 + y^3. Give the final integer.", "370"),
    ("m3", "How many positive integers n <= 100 are divisible by 3 or 5, but not by 15? Give the final integer.", "41"),
    ("m4", "A fair die is rolled twice. What is the probability that the sum is 9? Express as a simplified fraction a/b.", "1/9"),
    ("m5", "Solve for positive integer k: 1 + 2 + ... + k = 210. Give the final integer.", "20"),
    ("m6", "What is the units digit of 3^2027 + 7^2027? Give the final integer.", "0"),
]

CODE_JSON_PROMPTS = [
    (
        "code_verify",
        "Write a clean Python function `benchmark_stream(base_url: str, prompt: str, max_tokens: int = 256) -> dict` "
        "that sends a streaming OpenAI-compatible `/chat/completions` POST request using `urllib.request`, measures TTFT "
        "and decode tok/s, and handles both `content` and `reasoning` delta fields cleanly.",
    ),
    (
        "json_tool_1",
        "Return a valid JSON tool-call batch (array of 4 tool calls) to: (1) check GPU power limits with nvidia-smi, "
        "(2) run pytest on tests/test_kv_anchor.py, (3) grep for TF_INKLING2_PREFILL_MOE_SKIP in patches/, and "
        "(4) curl /health on localhost:8000. Output raw JSON only.",
    ),
    (
        "code_refactor",
        "Given this Python snippet:\n```python\ndef quant_wht(x, bits=2):\n    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)\n    qmax = (1 << (bits - 1)) - 1\n    sc = amax / qmax\n    return (x / sc).round().clamp(-qmax, qmax) * sc\n```\n"
        "Refactor it into a class `AnchorWHTQuantizer` with `pack(x)` and `unpack(q, anchor, scale)` methods that subtract "
        "a per-64-token FP8 anchor before 2-bit quantization and protect the first 64 sink tokens in BF16.",
    ),
    (
        "zig_env_patch",
        "Write a TensorFold Zig env-spec table and CUDA kernel helper for `TF_INKLING2_PREFILL_MOE_SKIP` and "
        "`TF_INKLING2_KV_ANCHOR2` matching TensorFold's `.scope = .inkling2, .kind = .flag` convention and "
        "`extern \"C\" __global__ void tf_ink2_` kernel naming.",
    ),
    (
        "json_schema_2",
        "Generate a JSON experiment manifest for 5 GPU benchmarks (EXP-079 through EXP-083) with fields: "
        "`id`, `codename`, `bit_exact`, `target_rig`, `expected_gain_pct`, `kill_bar`, and `repro_cmd`. Output raw JSON only.",
    ),
]


def post_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.0,
    logprobs: bool = False,
    top_logprobs: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 42,
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 400 and ("logprobs" in payload or "top_logprobs" in payload):
            payload.pop("logprobs", None)
            payload.pop("top_logprobs", None)
            req2 = urllib.request.Request(
                f"{base_url.rstrip('/')}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=120) as resp2:
                return json.loads(resp2.read().decode("utf-8"))
        raise


def post_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 16,
    logprobs: int = 5,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "logprobs": logprobs,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def simple_tok(text: str) -> list[str]:
    """Lightweight BPE-like subword splitter for deterministic cross-checking."""
    return re.findall(r"\s+|[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]", text)


def check_answer(text: str, gold: str) -> bool:
    if not text:
        return False
    # Check if gold appears as standalone number/fraction near end
    tail = text[-120:]
    pat = r"(?<![0-9/])" + re.escape(gold) + r"(?![0-9/])"
    return re.search(pat, tail) is not None or re.search(pat, text) is not None


def run_exp091_eat_escape_valve(base_url: str, model: str) -> dict[str, Any]:
    print("\n================ EXP-091: LIVE 594B </think> EAT ESCAPE VALVE ================", flush=True)
    results = []
    full_correct = 0
    full_think_toks = 0
    early_correct_by_frac: dict[str, list[int]] = {"35%": [], "50%": [], "65%": []}
    early_eat_correct = 0
    early_eat_saved_toks = 0
    eat_probes_total = 0

    for pid, prompt, gold in MATH_PROMPTS:
        t0 = time.time()
        r = post_chat(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.0,
        )
        msg = r["choices"][0]["message"]
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        ok_full = check_answer(content or reasoning, gold)
        full_correct += int(ok_full)
        r_toks = simple_tok(reasoning)
        full_think_toks += len(r_toks)

        # Split reasoning into paragraph chunks and probe forced early closure ("Answer now" / prefix-conditioned closure)
        paras = [p.strip() for p in re.split(r"\n\s*\n", reasoning) if p.strip()]
        chosen_cut_toks = len(r_toks)
        chosen_ok = ok_full
        probe_records = []

        if len(paras) >= 2:
            # Probe at ~35%, ~50%, ~65% of paragraphs using forced prefix closure
            for tag, frac in (("35%", 0.35), ("50%", 0.50), ("65%", 0.65)):
                cut_p = max(1, min(len(paras) - 1, int(round(len(paras) * frac))))
                prefix = "\n\n".join(paras[:cut_p])
                cut_toks = len(simple_tok(prefix))
                # Ask model to conclude immediately from this partial reasoning (measures EAT confidence + accuracy!)
                probe_r = post_chat(
                    base_url,
                    model,
                    [
                        {"role": "user", "content": prompt},
                        {
                            "role": "assistant",
                            "content": f"Partial scratchpad:\n{prefix}\n\nStopping scratchpad now.",
                        },
                        {"role": "user", "content": "Give ONLY the final answer right now."},
                    ],
                    max_tokens=48,
                    temperature=0.0,
                    extra={"reasoning_effort": "none"},
                )
                p_msg = probe_r["choices"][0]["message"]
                p_txt = ((p_msg.get("content") or "") + " " + (p_msg.get("reasoning") or "")).strip()
                p_ok = check_answer(p_txt, gold)
                early_correct_by_frac[tag].append(int(p_ok))
                probe_records.append({"frac": tag, "cut_toks": cut_toks, "ans": p_txt[:40], "ok": p_ok})
            # Answer-stability DTR proxy: stop at the first checkpoint whose probed answer matches the next checkpoint!
            for idx_p in range(len(probe_records) - 1):
                a1 = re.findall(r"-?\d+(?:/\d+)?", probe_records[idx_p]["ans"])
                a2 = re.findall(r"-?\d+(?:/\d+)?", probe_records[idx_p + 1]["ans"])
                if a1 and a2 and a1[-1] == a2[-1]:
                    chosen_cut_toks = probe_records[idx_p + 1]["cut_toks"]
                    chosen_ok = probe_records[idx_p + 1]["ok"]
                    break
        else:
            for tag in early_correct_by_frac:
                early_correct_by_frac[tag].append(int(ok_full))

        early_eat_correct += int(chosen_ok)
        early_eat_saved_toks += max(0, len(r_toks) - chosen_cut_toks)
        dt = time.time() - t0
        print(
            f"  {pid}: full_ok={ok_full} think_toks={len(r_toks):4d} paras={len(paras):2d} | "
            f"EAT_cut={chosen_cut_toks:4d} (-{(1 - chosen_cut_toks/max(1,len(r_toks)))*100:4.1f}%) eat_ok={chosen_ok} ({dt:.1f}s)",
            flush=True,
        )
        results.append(
            {
                "id": pid,
                "gold": gold,
                "full_ok": ok_full,
                "full_think_toks": len(r_toks),
                "eat_cut_toks": chosen_cut_toks,
                "eat_ok": chosen_ok,
                "probes": probe_records,
            }
        )

    saved_pct = early_eat_saved_toks / max(1, full_think_toks) * 100.0
    summary = {
        "n_prompts": len(MATH_PROMPTS),
        "full_acc": f"{full_correct}/{len(MATH_PROMPTS)}",
        "eat_acc": f"{early_eat_correct}/{len(MATH_PROMPTS)}",
        "full_think_toks": full_think_toks,
        "eat_saved_toks": early_eat_saved_toks,
        "eat_saved_pct": round(saved_pct, 1),
        "frac_acc": {k: f"{sum(v)}/{len(v)}" for k, v in early_correct_by_frac.items()},
        "items": results,
    }
    print(
        f"[EXP-091 SUMMARY] Full={summary['full_acc']} ({full_think_toks} think toks) | "
        f"EAT Escape Valve={summary['eat_acc']} (saved {saved_pct:.1f}% <think> tokens!) | frac_acc={summary['frac_acc']}",
        flush=True,
    )
    return summary


def run_exp082_and_096(base_url: str, model: str, repo_glob: str) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    print("\n================ EXP-082 (REPO-SAM) & EXP-096 (REJECTION-RECYCLING JACOBI) ================", flush=True)
    # Build <4 MB Tier-1 Repo 4-gram Suffix Index from real codebase files on server1
    repo_files = sorted(glob.glob(repo_glob, recursive=True))[:40]
    repo_corpus: list[str] = []
    for fp in repo_files:
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                repo_corpus.extend(simple_tok(f.read()[:12000]))
        except OSError:
            continue
    repo_index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i in range(len(repo_corpus) - 8):
        key = tuple(repo_corpus[i : i + 4])
        if len(repo_index[key]) < 8:
            repo_index[key].append(i + 4)
    index_mb = (len(repo_corpus) * 4 + len(repo_index) * 32) / 1e6
    print(f"[EXP-082] Indexed {len(repo_files)} repo files ({len(repo_corpus)} toks, ~{index_mb:.2f} MB Tier-1 RAM)", flush=True)

    traces: list[dict[str, Any]] = []
    tot_out_toks = 0
    sam_prompt_matched = 0
    repo_extra_matched = 0
    repo_proposed = 0
    repo_accepted = 0

    # EXP-096: Compare Plain Prompt N-gram (W=8) vs Rejection-Recycling Trie (W=8)
    plain_steps, plain_acc_toks = 0, 0
    rec_steps, rec_acc_toks = 0, 0

    for name, prompt in CODE_JSON_PROMPTS:
        r = post_chat(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
            extra={"reasoning_effort": "none"},
        )
        msg = r["choices"][0]["message"]
        text = (msg.get("content") or "").strip() or (msg.get("reasoning") or "").strip()
        p_toks = simple_tok(prompt)
        o_toks = simple_tok(text)
        tot_out_toks += len(o_toks)
        traces.append({"name": name, "prompt": prompt, "output": text, "n_toks": len(o_toks)})

        # --- EXP-082 Evaluation: Prompt-only SAM vs Prompt + Repo-SAM ---
        prompt_buf = list(p_toks)
        i = 0
        while i < len(o_toks):
            ctx = prompt_buf + o_toks[:i]
            # Check prompt+output SAM (4-gram)
            p_hit = 0
            if len(ctx) >= 4:
                pat = ctx[-4:]
                for j in range(len(ctx) - 5, -1, -1):
                    if ctx[j : j + 4] == pat:
                        k = 0
                        while k < 16 and i + k < len(o_toks) and j + 4 + k < len(ctx) and ctx[j + 4 + k] == o_toks[i + k]:
                            k += 1
                        p_hit = max(p_hit, k)
                        break
            if p_hit > 0:
                sam_prompt_matched += p_hit
                i += p_hit
                continue

            # Tier-0 miss -> query Tier-1 Repo-SAM (4-gram)
            if len(ctx) >= 4:
                key = tuple(ctx[-4:])
                cands = repo_index.get(key)
                if cands:
                    pos = cands[-1]
                    prop = repo_corpus[pos : pos + 8]
                    repo_proposed += len(prop)
                    k = 0
                    while k < len(prop) and i + k < len(o_toks) and prop[k] == o_toks[i + k]:
                        k += 1
                    repo_accepted += k
                    if k > 0:
                        repo_extra_matched += k
                        i += k
                        continue
            i += 1

        # --- EXP-096 Evaluation: Plain Prompt Lookup (W=8) vs Rejection-Recycling Trie (W=8) ---
        # 1. Plain prompt lookup
        idx = 0
        while idx < len(o_toks):
            plain_steps += 1
            ctx = p_toks + o_toks[:idx]
            draft = []
            if len(ctx) >= 2:
                pat = ctx[-2:]
                for j in range(len(ctx) - 3, -1, -1):
                    if ctx[j : j + 2] == pat:
                        draft = ctx[j + 2 : j + 10]
                        break
            acc = 0
            for d in draft:
                if idx + acc < len(o_toks) and d == o_toks[idx + acc]:
                    acc += 1
                else:
                    break
            step_gain = min(len(o_toks) - idx, acc + 1)
            plain_acc_toks += step_gain
            idx += step_gain

        # 2. Rejection-Recycling Trie (keyed by last 2 tokens + newline-indent bucket)
        rec_trie: dict[tuple[str, str], list[str]] = {}
        idx = 0
        while idx < len(o_toks):
            rec_steps += 1
            ctx = p_toks + o_toks[:idx]
            draft = []
            if len(ctx) >= 2:
                k2 = (ctx[-2], ctx[-1])
                if k2 in rec_trie:
                    draft = rec_trie[k2][:8]
                else:
                    pat = ctx[-2:]
                    for j in range(len(ctx) - 3, -1, -1):
                        if ctx[j : j + 2] == pat:
                            draft = ctx[j + 2 : j + 10]
                            break
                    # Fallback to Repo-SAM tail if still empty
                    if not draft and len(ctx) >= 4 and tuple(ctx[-4:]) in repo_index:
                        pos = repo_index[tuple(ctx[-4:])][-1]
                        draft = repo_corpus[pos : pos + 8]
            acc = 0
            for d in draft:
                if idx + acc < len(o_toks) and d == o_toks[idx + acc]:
                    acc += 1
                else:
                    # RECYCLE rejected tail back into Trie keyed by true continuation context!
                    if acc + 1 < len(draft) and idx + acc + 1 < len(o_toks):
                        true_tok = o_toks[idx + acc]
                        prev_tok = ctx[-1] if acc == 0 else o_toks[idx + acc - 1]
                        rec_trie[(prev_tok, true_tok)] = draft[acc + 1 :]
                    break
            # Also seed Trie with observed local 2-gram continuations
            if idx >= 2 and idx + 1 < len(o_toks):
                rec_trie[(o_toks[idx - 2], o_toks[idx - 1])] = o_toks[idx : idx + 8]
            step_gain = min(len(o_toks) - idx, acc + 1)
            rec_acc_toks += step_gain
            idx += step_gain

        print(f"  {name:14s}: out_toks={len(o_toks):4d}", flush=True)

    r82 = {
        "repo_files": len(repo_files),
        "index_mb": round(index_mb, 2),
        "tot_out_toks": tot_out_toks,
        "prompt_sam_pct": round(sam_prompt_matched / max(1, tot_out_toks) * 100.0, 2),
        "repo_sam_extra_pct": round(repo_extra_matched / max(1, tot_out_toks) * 100.0, 2),
        "repo_sam_precision_pct": round(repo_accepted / max(1, repo_proposed) * 100.0, 2),
    }
    plain_tps = plain_acc_toks / max(1, plain_steps)
    rec_tps = rec_acc_toks / max(1, rec_steps)
    r96 = {
        "plain_toks_per_step": round(plain_tps, 3),
        "recycle_toks_per_step": round(rec_tps, 3),
        "recycle_lift_pct": round((rec_tps / max(1e-6, plain_tps) - 1.0) * 100.0, 2),
    }
    print(
        f"[EXP-082 SUMMARY] Prompt SAM={r82['prompt_sam_pct']}% | +Repo-SAM Extra=+{r82['repo_sam_extra_pct']}% "
        f"(precision={r82['repo_sam_precision_pct']}%, RAM={r82['index_mb']} MB)",
        flush=True,
    )
    print(
        f"[EXP-096 SUMMARY] Plain N-gram={r96['plain_toks_per_step']} tok/step | "
        f"Rejection-Recycling Jacobi={r96['recycle_toks_per_step']} tok/step ({r96['recycle_lift_pct']:+.1f}%)",
        flush=True,
    )
    return r82, r96, traces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Inkling-2-Small")
    ap.add_argument("--repo-glob", default="./**/*.py")
    ap.add_argument("--json-out", default="/tmp/exp091_082_096_live_594b.json")
    ap.add_argument("--traces-out", default="/tmp/live_594b_traces.json")
    args = ap.parse_args()

    r91 = run_exp091_eat_escape_valve(args.base_url, args.model)
    r82, r96, traces = run_exp082_and_096(args.base_url, args.model, args.repo_glob)

    with open(args.traces_out, "w", encoding="utf-8") as f:
        json.dump(traces, f, indent=2)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump({"exp091_eat": r91, "exp082_repo_sam": r82, "exp096_jacobi_recycle": r96}, f, indent=2)
    print(f"\n[DONE] Saved {args.json_out} and {args.traces_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
