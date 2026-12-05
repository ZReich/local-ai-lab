#!/usr/bin/env python3
"""Build docs/data/experiments.json as the single source of truth for ZReich/local-ai-lab."""
from __future__ import annotations

import json
import pathlib
import re
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent


def js_to_json(s: str) -> str:
    s = re.sub(r"(?m)^(\s*)(id|cat|badge|title|metric|plain|eng|links|label|path):", r'\1"\2":', s)
    s = re.sub(r"([{,]\s*)(id|cat|badge|title|metric|plain|eng|links|label|path):", r'\1"\2":', s)
    return s


def clean_md(s: str) -> str:
    s = re.sub(r"\*\*|`|\*", "", s).strip()
    return re.sub(r"\s+", " ", s)


def infer_receipt(e: dict) -> dict:
    links = e.get("links", [])
    res_file = ""
    cmd = ""
    for l in links:
        p = l["path"]
        if p.startswith("results/") and not res_file:
            res_file = p
        if p.startswith("scripts/") and p.endswith(".py") and not cmd:
            cmd = f"python {p}"
    if not res_file and links:
        res_file = links[0]["path"]
    if not cmd:
        cmd = "See linked write-up / patch receipt"
    hw = "2x RTX PRO 6000 (sm_120, 300W)"
    txt = (e.get("eng", "") + " " + e.get("title", "")).lower()
    if "spark" in txt and "6000" in txt:
        hw = "2x RTX PRO 6000 (sm_120) + 2x DGX Spark (sm_121)"
    elif "colab" in txt or "l4" in txt:
        hw = "Colab L4 (4-bit)"
    elif "qwen4" in txt:
        hw = "2x RTX PRO 6000 (sm_120) + Qwen4-35B-A3B-FP8"
    elif "mini" in txt:
        hw = "RTX PRO 6000 (sm_120) + Inkling-2-Mini BF16/2b"
    early_keys = [
        "014", "015", "018", "022", "023", "025", "026", "027", "030", "031",
        "032", "034", "037", "038", "042", "043", "045", "046", "047", "050",
        "053", "054", "055", "057", "058", "059", "060", "061", "062", "063",
        "064", "065", "066", "067",
    ]
    e["hardware"] = hw
    e["date"] = "2026-12-03" if any(k in e["id"] for k in early_keys) else "2026-12-04"
    e["command"] = cmd
    e["result_file"] = res_file
    return e


def main() -> None:
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    m = re.search(r"const EXPERIMENTS = (\[.*?\n\]);", html, re.S)
    assert m, "Could not locate EXPERIMENTS array in docs/index.html"
    existing_featured = json.loads(js_to_json(m.group(1)))
    featured = [infer_receipt(e) for e in existing_featured]

    top_new = [
        {
            "id": "PATCH-0098 (EXP-193)",
            "cat": "win",
            "badge": "LIVE SHIPPED",
            "title": "DIFF-MIRROR: Pure-Zig Edit-Cursor Speculative Drafter (+49.7% diff_patch)",
            "metric": "diff_patch 225.8 -> 338.0 tok/s (+49.7%) · GEO_ALL 368.8 (+9.66%) · Lossless",
            "hardware": "Live 594B Inkling-2-Small on 2x RTX PRO 6000 (sm_120, 300W)",
            "date": "2026-12-04",
            "command": "TF_INKLING2_DIFF_MIRROR=1 (Patch 0098, 4-leg fresh-restart A-B-B-A)",
            "result_file": "patches/0098-inkling2-small-diff-mirror.patch",
            "plain": "When coding agents edit files, they copy most lines verbatim and tweak small sections. Tracking a live edit cursor inside TensorFold's pure-Zig CPU drafter boosted diff_patch from 225.8 to 338.0 tok/s (+49.7%; Zig edits hit 372.5 tok/s = +63.5%) and lifted 8-task GEO_ALL to 368.8 tok/s — zero CUDA changes, zero VRAM, mathematically target-verified lossless.",
            "eng": "Patch 0098 (pure Zig, 0 CUDA changes, 0 B spills, 0 sync, 0 VRAM, target-verified lossless): strict 4-leg fresh-restart A-B-B-A (0 overlap): diff_patch 225.8->338.0 (+49.7%, diff_patch_zig 227.9->372.5 +63.5%, diff_patch_py 223.9->306.8 +37.0%), GEO_RAW 296.4->360.0 (+21.4%), GEO_ALL 336.3->368.8 (+9.66%), AGG 333.1->367.5 (+10.33%). Math 90% (9/10), Code 100% (5/5), PF16k 9,335, eval 3x 339.1.",
            "links": [
                {"label": "Patch 0098", "path": "patches/0098-inkling2-small-diff-mirror.patch"},
                {"label": "Write-up 14", "path": "writeups/14-wave11-75-idea-blitz-and-kill-combos.md"},
                {"label": "CPU Super-Stack JSON", "path": "results/cpu_copy_first_superstack.json"},
            ],
        },
        {
            "id": "PATCH-0097 (EXP-116)",
            "cat": "win",
            "badge": "LIVE SHIPPED",
            "title": "Anchor-Protected Dual-Threshold FREE_RIDE (SWA k1/p65 + Anchor k6/p90)",
            "metric": "GEO_ALL +2.18% · eval 3x 342.0 (+14.7%) · 170k Needle PASS",
            "hardware": "Live 594B Inkling-2-Small on 2x RTX PRO 6000 (sm_120, 300W)",
            "date": "2026-12-04",
            "command": "TF_INKLING2_FREE_RIDE=1 (Patch 0097, 4-leg A-B-B-A)",
            "result_file": "patches/0097-inkling2-small-dual-free-ride.patch",
            "plain": "Not all 48 layers carry equal weight: the 9 Global-Attention and AttnRes anchor layers need high fidelity while the 39 local sliding-window layers tolerate tighter expert pruning. Splitting Free-Ride thresholds by layer role gave +2.18% GEO_ALL and +14.7% eval 3x (342.0 tok/s) with 90% Math, 100% Code, 17/20 Hard-20, and 170k Needle PASS.",
            "eng": "Patch 0097 (pure Zig, SWA 39/48 k1/p65 + Anchor 9/48 k6/p90, renorm=0): 4-leg A-B-B-A (0 overlap): GEO_ALL +2.18%, GEO_RAW +2.55%, diff_patch +3.64% (225.2), eval 3x 342.0 (+14.7%), PF16k 9,224, Math 90%, Code 100%, Hard-20 17/20, 170k Needle PASS.",
            "links": [
                {"label": "Patch 0097", "path": "patches/0097-inkling2-small-dual-free-ride.patch"},
                {"label": "Write-up 13", "path": "writeups/13-50-idea-real-gpu-blitz.md"},
                {"label": "Blitz-50 Log", "path": "results/blitz50_suiteA_and_B.log"},
            ],
        },
        {
            "id": "PATCH-0099 (EXP-045-V2)",
            "cat": "win",
            "badge": "LIVE SPARKS",
            "title": "sm_121a 128-Col L2-Cached EXL3 Decode Down-Proj Kernel (spark-r9)",
            "metric": "Sparks C3 105.2 pk (+58.9%) · GEO_JSON 109.4 · PF16k 2,673 · 512K ctx",
            "hardware": "Live 594B Inkling-2-Small on 2x DGX Spark GB10 (sm_121, 200G RoCE)",
            "date": "2026-12-04",
            "command": "TensorFold spark-r9 build (Patch 0099, 6/6 deterministic legs)",
            "result_file": "patches/0099-inkling2-exl3-dec-down-nk128.patch",
            "plain": "Custom Blackwell sm_121a decode kernel for EXL3 down_proj with 128-column L2 caching and zero shared-memory epilogue overhead. Pushed 2x DGX Sparks (512K context) to 105.2 tok/s peak C3 (+58.9% vs stock), 109.4 tok/s GEO_JSON (+51.9%), 2,673 PF16k, 100% Code, 90% Math, and sub-60s 135k Needle PASS.",
            "eng": "Patch 0099 (0097-v2 on Sparks, 0 B spills sm_80..sm_121a, 100% deterministic 6/6 legs): 2x DGX Spark GB10 live champion spark-r9: DEC_GEO 71.15 avg / 72.7 peak (+45.8% vs stock 49.9), C3 100.6 avg / 105.2 peak, GEO_JSON 109.4 (+51.9%), eval 1x 64.5 (+6.3%), eval 3x 77.5 (+4.9%), PF16k 2,662.2 / 2,673.1 pk, 78.5k & 135k Needle PASS (57.83s), 512K ctx.",
            "links": [
                {"label": "Patch 0099", "path": "patches/0099-inkling2-exl3-dec-down-nk128.patch"},
                {"label": "Dual-Cluster Report", "path": "writeups/dual_cluster_speed_climb_report.md"},
            ],
        },
        {
            "id": "PR-6088",
            "cat": "kill",
            "badge": "SELF-KILLED PR",
            "title": "Self-Closed Upstream TensorFold PR #6088: 2-Stage cp.async Ring on sm_120 NVFP4",
            "metric": "172.47 -> 160.01 tok/s (-7.22%) on Qwen3.6-35B-A3B-NVFP4",
            "hardware": "RTX PRO 6000 (sm_120) + nvidia/Qwen3.6-35B-A3B-NVFP4",
            "date": "2026-12-03",
            "command": "python tools/perf_receipt.py (ashhart/TensorFold#6088)",
            "result_file": "experiments/README.md",
            "plain": "We opened an upstream TensorFold CUDA PR adding a 2-stage cp.async ring to nvfp4_experts on sm_120. When we ran TensorFold's own perf_receipt.py benchmark on real Qwen3.6-35B-A3B-NVFP4 weights, decode dropped -7.22% (172.47 -> 160.01 tok/s). We closed our own PR immediately rather than merge a regression.",
            "eng": "ashhart/TensorFold PR #6088 ('cuda nvfp4_experts: use 2-stage cp.async Ring on sm_120'): passed bit-exactness, but tools/perf_receipt.py measured 172.47 -> 160.01 tok/s (-7.22%) on nvidia/Qwen3.6-35B-A3B-NVFP4. Author-closed with full perf receipt — proves our kill bar even when it costs an upstream merge.",
            "links": [{"label": "Honest Kill Receipt", "path": "experiments/README.md"}],
        },
        {
            "id": "EXP-162/171/194-LIVE",
            "cat": "kill",
            "badge": "LIVE TF KILL",
            "title": "Live 594B TensorFold Silicon Kills: SWA-Shrink W=256, Jaccard Pack & Hive-Trie",
            "metric": "SWA-256 -2.98% DEC · Jaccard already global in TF · Hive-Trie +0.15% flat",
            "hardware": "Live 594B Inkling-2-Small on 2x RTX PRO 6000 (sm_120, 300W)",
            "date": "2026-12-04",
            "command": "Live 4-leg A-B-B-A TensorFold serving gate",
            "result_file": "experiments/TESTING_QUEUE.md",
            "plain": "Three ideas that looked strong in offline Mini tests got caught by our live 594B TensorFold gate: shrinking SWA to W=256 shifted logits just enough to hurt DSpark acceptance (-2.98% decode); TensorFold's experts.zig already globally sorts tokens by expert ID (making Jaccard tile-pack redundant); and Hive-Trie cross-slot sharing was flat (+0.15%) on C2/C3.",
            "eng": "Live sm_120 TensorFold gate: EXP-162 SWA W=256 PF flat (+0.05..1.35%) & decode regressed -2.98% (DEC_GEO 261.4->253.6 via DSpark acceptance shift); EXP-171 N/A (cuda.grouped.Router in experts.zig already sorts globally by expert ID); EXP-194 HIVE-TRIE flat on concurrent C2/C3 (-0.8%/-0.3%, +0.15% DEC_GEO).",
            "links": [
                {"label": "Write-up 14", "path": "writeups/14-wave11-75-idea-blitz-and-kill-combos.md"},
                {"label": "Master Queue", "path": "experiments/TESTING_QUEUE.md"},
            ],
        },
        {
            "id": "EXP-147..221 (W11)",
            "cat": "win",
            "badge": "32/75 GPU WINS",
            "title": "Wave-11 75-Idea Real-GPU Blitz: E8 Lattice, PolarRoPE 2b, JSSA, 300W CMOS & Kill-Combos",
            "metric": "32 Proven Wins · 42 Honest Kills · 1 N/A (75/75 Audited)",
            "hardware": "RTX PRO 6000 (sm_120, 300W) + Inkling-2-Mini BF16 & 2b",
            "date": "2026-12-04",
            "command": "python scripts/exp162_176_zombie_synergy_15_gpu.py",
            "result_file": "results/wave11_batches2_to_5_60.log",
            "plain": "Tested 75 brand-new ideas end-to-end on real Blackwell hardware with zero skipped: E8 2.00b lattice (-65.9% H-MSE), PolarRoPE 2.0b KV (beats WHT2b with 100% Needle), JSSA sparse attention (96.3% recall vs Quest 41.8% at 5% KV), 1.75b Kill+Kill Needle-Triad beating uniform 2.00b, 300W CMOS-ZeroBoost (+172 MHz / +14.4% TFLOPS), and 42 honest kills including the SURE+w^1.3 collision trap.",
            "eng": "75/75 real-GPU audited (32 Wins, 42 Kills, 1 N/A): EXP-179 E8 -65.93% H-MSE (+4.68 dB SQNR), EXP-178 SeedHunt -14.07% @ 0% runtime, EXP-152 JSSA 96.3% vs 41.8% @ 5% KV, EXP-208 PolarRoPE 2b KL 0.00141 (100% Needle), EXP-147 PageGauge INT3 -45.6% KL (0.00085), EXP-165 1.75b Triad beats uni-2.0b, EXP-215 CMOS +135..172 MHz @ 300W, EXP-217 ClockSurge +858 MHz (579.5 TF), EXP-213 StaleAR-SWA 99.65% Top-1 & 100% Needle, EXP-205 B=4 @ 1.05x wall-clock.",
            "links": [
                {"label": "Write-up 14", "path": "writeups/14-wave11-75-idea-blitz-and-kill-combos.md"},
                {"label": "Master Queue (75/75)", "path": "experiments/TESTING_QUEUE.md"},
                {"label": "PR Blueprints", "path": "recipes/wave11_tensorfold_pr_blueprints.md"},
                {"label": "Raw GPU Log", "path": "results/wave11_batches2_to_5_60.log"},
            ],
        },
        {
            "id": "EXP-097..146 (B50)",
            "cat": "win",
            "badge": "17/50 GPU WINS",
            "title": "Wave-10 50-Idea Real-GPU Blitz: LAPR-AR, RoPE-Split KV, Dual FREE_RIDE & 32 Kills",
            "metric": "17 Wins · 32 Kills · 1 Resolved (EXP-116 Shipped as Patch 0097)",
            "hardware": "RTX PRO 6000 (sm_120, 300W) + Live 594B + Inkling-2-Mini",
            "date": "2026-12-04",
            "command": "python scripts/exp097_116_quant_and_moe_20_gpu.py",
            "result_file": "results/blitz50_suiteA_and_B.log",
            "plain": "A 50-idea rapid falsification sweep on real silicon: produced Patch 0097 (EXP-116), LAPR-AR (2.70x Spark RoCE cut at 100% Top-1 & Needle), RoPE frequency-band KV (2.48x lower Needle KL), Ghost-Router prefetch (94.7% Recall@16), and honestly killed 32 quant/MoE/spec traps.",
            "eng": "50/50 real-GPU audited (17 Wins, 32 Kills, 1 Inconclusive EXP-129 resolved in EXP-162): EXP-139 LAPR-AR 2.70x RoCE @ 100% Top-1/Needle, EXP-127 RoPE hi3/lo1.5 2.48x Needle KL, EXP-130 Pre-RoPE 2.11x KL, EXP-107 Ghost-Router 94.7% R@16, EXP-106 w^1.3 -13.6% KL, EXP-111 Firewall -12.2% P99_KL, EXP-116 shipped live as Patch 0097.",
            "links": [
                {"label": "Write-up 13", "path": "writeups/13-50-idea-real-gpu-blitz.md"},
                {"label": "Suite A+B Log", "path": "results/blitz50_suiteA_and_B.log"},
                {"label": "Suite C JSON", "path": "results/blitz50_suiteC.json"},
            ],
        },
    ]

    all_featured = top_new + featured

    # Build COMPLETE catalog across all documented EXP IDs + PR-6088
    catalog: dict[str, dict] = {}

    # 1) Wave-11 (EXP-147..EXP-221) from TESTING_QUEUE.md
    tq = (ROOT / "experiments" / "TESTING_QUEUE.md").read_text(encoding="utf-8")
    for line in tq.splitlines():
        m = re.match(
            r"^\|\s*`(EXP-\d{3})`\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|$",
            line,
        )
        if not m:
            continue
        eid, code, st, meas, xfer, _note = [clean_md(x) for x in m.groups()]
        st_u = st.upper()
        if "PASS" in st_u:
            cat = "win"
        elif "N/A" in st_u:
            cat = "na"
        else:
            cat = "kill"
        if eid == "EXP-193":
            cat, st = "live_win", "LIVE PATCH 0098"
            meas = "SHIPPED LIVE as Patch 0098: diff_patch +49.7% (225.8->338.0), diff_patch_zig +63.5% (372.5), GEO_ALL 368.8 (+9.66%), 0 CUDA/VRAM, target-verified lossless"
        elif eid in ("EXP-162", "EXP-171", "EXP-194"):
            cat, st = "kill", "LIVE TF KILL"
        num = int(eid.split("-")[1])
        if num <= 161:
            art = "results/wave11_batch2_20.json"
        elif num <= 176:
            art = "results/wave11_zombie15.json"
        elif num <= 191:
            art = "results/wave11_batch3_15.json"
        elif num <= 206:
            art = "results/wave11_batch4_15.json"
        else:
            art = "results/wave11_batch5_10.json"
        catalog[eid] = {
            "id": eid,
            "wave": "Wave-11 (Blitz-75)",
            "name": code,
            "cat": cat,
            "status": st,
            "result": meas,
            "transfers_to": xfer,
            "artifact": art,
            "writeup": "writeups/14-wave11-75-idea-blitz-and-kill-combos.md",
        }

    # 2) Blitz-50 (EXP-097..EXP-146) from writeups/13-50-idea-real-gpu-blitz.md
    w13 = (ROOT / "writeups" / "13-50-idea-real-gpu-blitz.md").read_text(encoding="utf-8")
    for line in w13.splitlines():
        if not line.startswith("|") or "EXP-" not in line:
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        exp_m = re.search(r"(EXP-(?:09[789]|1[0-4]\d))", line)
        if not exp_m:
            continue
        eid = exp_m.group(1)
        if eid in catalog:
            continue
        row_clean = [clean_md(c) for c in cols]
        if len(cols) >= 5 and re.search(r"^\d+$", row_clean[0]):
            name_and_desc = row_clean[2]
            name = name_and_desc.split("—")[0].strip() if "—" in name_and_desc else name_and_desc[:50]
            res = row_clean[4] if len(row_clean) > 4 else name_and_desc
            xfer = row_clean[5] if len(row_clean) > 5 else "Universal LLM"
            cat, st = "win", "PROVEN WIN"
        else:
            id_idx = next((i for i, c in enumerate(row_clean) if eid in c), 0)
            name = row_clean[id_idx + 1] if id_idx + 1 < len(row_clean) else eid
            res = " | ".join(row_clean[id_idx + 2 :]) if id_idx + 2 < len(row_clean) else ""
            xfer = "Measured sm_120"
            if "INCONCLUSIVE" in line.upper():
                cat, st = "win", "RESOLVED IN EXP-162"
            elif "WIN" in line.upper() and "KILL" not in line.upper():
                cat, st = "win", "PROVEN WIN"
            else:
                cat, st = "kill", "HONEST KILL"
        if eid == "EXP-116":
            cat, st = "live_win", "LIVE PATCH 0097"
            res = "SHIPPED LIVE as Patch 0097: GEO_ALL +2.18%, GEO_RAW +2.55%, eval 3x 342.0 (+14.7%), 170k Needle PASS"
        elif eid in ("EXP-122", "EXP-141"):
            cat, st = "kill", "LIVE TF KILL"
        catalog[eid] = {
            "id": eid,
            "wave": "Wave-10 (Blitz-50)",
            "name": name[:70],
            "cat": cat,
            "status": st,
            "result": res[:240],
            "transfers_to": xfer[:60],
            "artifact": "results/blitz50_suiteC.json" if int(eid.split("-")[1]) >= 137 else "results/blitz50_suiteA_and_B.log",
            "writeup": "writeups/13-50-idea-real-gpu-blitz.md",
        }

    # 3) Wild-23 (EXP-073..EXP-096) from writeups/12-23-wild-ideas-inkling2-blitz.md
    w12 = (ROOT / "writeups" / "12-23-wild-ideas-inkling2-blitz.md").read_text(encoding="utf-8")
    for line in w12.splitlines():
        if not line.startswith("|") or "EXP-" not in line:
            continue
        cols = [clean_md(c) for c in line.strip("|").split("|")]
        exp_m = re.search(r"(EXP-0(?:7[3-9]|8\d|9[0-6]))", cols[0])
        if not exp_m:
            continue
        eid = exp_m.group(1)
        if eid in catalog:
            continue
        name = cols[1] if len(cols) > 1 else eid
        kill_tokens = [
            "worse", "0.00%", "hurt", "killed", "dropped", "regressed", "failed",
            "6/6->4/6", "+1.9%", "+3.3%", "-12.2%", "-5.2%", "-5.9%", "+88", "+21",
        ]
        is_kill = ("KILL" in line.upper()) or (len(cols) <= 4 and any(k in line.lower() for k in kill_tokens))
        res = cols[3] if len(cols) >= 4 else (cols[2] if len(cols) >= 3 else "")
        xfer = cols[2] if len(cols) >= 5 else "Inkling-2 / MoE"
        cat = "kill" if is_kill else "win"
        st = "HONEST KILL" if is_kill else "PROVEN WIN"
        if eid in ("EXP-077", "EXP-079", "EXP-081", "EXP-083"):
            cat, st = "kill", "LIVE TF KILL"
        catalog[eid] = {
            "id": eid,
            "wave": "Wave-10 (Wild-24)",
            "name": name[:70],
            "cat": cat,
            "status": st,
            "result": res[:240],
            "transfers_to": xfer[:60],
            "artifact": "results/suite1_wild_moe_quant.log" if int(eid.split("-")[1]) in (73, 74, 75, 76, 77, 78, 93, 94, 95) else "results/suite2_spark_spec_longctx.log",
            "writeup": "writeups/12-23-wild-ideas-inkling2-blitz.md",
        }

    # 4) Waves 1-9 documented experiments + PR-6088
    early_entries = [
        ("PR-6088", "Upstream PR", "TensorFold PR #6088 (2-stage cp.async NVFP4)", "kill", "SELF-KILLED PR", "Closed own upstream PR after perf_receipt.py measured 172.47 -> 160.01 tok/s (-7.22%) on Qwen3.6-35B-A3B-NVFP4", "TensorFold sm_120", "experiments/README.md", "experiments/README.md"),
        ("EXP-005", "Wave-1", "Inkling-2-Mini K=4 Loop Divergence Baseline", "kill", "BASELINE", "Unstabilized 4th loop diverged PPL 2.101 -> 3.192; solved later by EXP-022-Arm3", "Looped LLMs", "results/exp022_inkling2_mini.log", "writeups/04-looped-models-and-honest-kills.md"),
        ("EXP-009", "Wave-1", "2.25-Bit Sink-Protected Anchor-WHT Global KV", "live_win", "LIVE PATCH 0095-v2", "SHIPPED LIVE: -4.48 GiB @ 1M ctx on PRO 6000 (PF32k 8,660); doubled 2x Sparks 262K->512K (135k PASS)", "Universal LLM", "patches/0095-inkling2-small-kv-anchor2.patch", "writeups/dual_cluster_speed_climb_report.md"),
        ("EXP-010", "Wave-1", "Dual-Cluster Roofline & P2P / RoCE Budget Audit", "win", "PHYSICS MODEL", "Established 300 W sm_120 vs 273 GB/s sm_121 rooflines driving Patches 0087-0099", "Blackwell Clusters", "scripts/physics/sm120_hardware_physics.py", "writeups/dual_cluster_speed_climb_report.md"),
        ("EXP-014", "Wave-2", "Looped Qwen3.8-27B 4-Arm Falsification Control", "kill", "HONEST HOLD", "90.1% of NLL gain came from T=1 LoRA alone; true looping added 9.9% (+0.0056 nats) at ~2x compute", "Looped LLMs", "scripts/exp014_qwen38_27b_4arm_control.py", "writeups/04-looped-models-and-honest-kills.md"),
        ("EXP-015", "Wave-2", "Pass-1 Early-Exit Gate on Inkling-2-Mini", "kill", "HONEST KILL", "Entropy/margin gate AUROC 0.40-0.53 (coin flip) on real BF16 weights", "Looped LLMs", "results/exp015_017_018_inkling2_mini.log", "writeups/04-looped-models-and-honest-kills.md"),
        ("EXP-017", "Wave-2", "Hidden-State LoopCD Contrastive Decoding", "kill", "HONEST KILL", "-0.0026 nats delta on real Inkling-2-Mini BF16", "Looped LLMs", "results/exp015_017_018_inkling2_mini.log", "writeups/04-looped-models-and-honest-kills.md"),
        ("EXP-018", "Wave-2", "Static Zipf Popularity Expert Bit Tiers", "kill", "HONEST KILL", "-161% worse iso-active MSE (rare high-gate-mass experts collapsed); motivated EXP-034", "Universal MoE", "results/exp015_017_018_inkling2_mini.log", "writeups/04-looped-models-and-honest-kills.md"),
        ("EXP-022-Arm3", "Wave-2", "1 MB Layer-17 K=4 Gated Residual Damper", "win", "PROVEN WIN", "Trained in 58s on 1x PRO 6000; stabilized K=4 PPL 3.192 -> 2.081 (beats stock K=3 2.101)", "Looped LLMs", "results/exp022_inkling2_mini.log", "writeups/04-looped-models-and-honest-kills.md"),
        ("EXP-022-KV", "Wave-2", "BeNice! Q/O LoRA Cross-Loop KV Tying", "kill", "NEAR-MISS KILL", "Cut KL 0.0874->0.0459 (95.04% top-1), missing strict <=0.04 / >=96% gate", "Looped LLMs", "results/exp022_inkling2_mini.log", "writeups/04-looped-models-and-honest-kills.md"),
        ("EXP-023", "Wave-2", "2-Stream Ping-Pong PCIe Gen5 P2P Overlap", "win", "PROVEN WIN", "78%-91% P2P hidden at 300 W cap (+32.6% BF16 / +50.2% FP8), 100% bit-exact", "Multi-GPU TP", "results/server1_sm120_microbench_results.txt", "writeups/05-sm120-pingpong-and-ddr5-engram.md"),
        ("EXP-025", "Wave-2", "FITQ 0.97-Op Unpack vs EXL3 on sm_120", "kill", "HONEST KILL", "Only 1.020x-1.043x on 188-SM RTX PRO 6000 (unpack buried behind GDDR7)", "Blackwell Quant", "results/server1_sm120_microbench_results.txt", "writeups/05-sm120-pingpong-and-ddr5-engram.md"),
        ("EXP-026", "Wave-2", "UBTree Branching Speculative Tree on MoE", "kill", "HONEST KILL", "+16.1% accept offset by +20.8% unique MoE experts = -1.74% net bandwidth", "Universal MoE", "results/exp026_inkling2_mini.log", "writeups/04-looped-models-and-honest-kills.md"),
        ("EXP-027", "Wave-2", "Hugepage DDR5 Engram Streaming Over PCIe5", "win", "PROVEN WIN", "+1.66% decode / +0.04% PF16k stall; 16 physical cores beat 32T SMT by 2.51x (43.5 GB/s)", "Host-Offload LLMs", "results/server1_sm120_microbench_results.txt", "writeups/05-sm120-pingpong-and-ddr5-engram.md"),
        ("EXP-029", "Wave-2", "Live 594B P2P L2 Prefetch", "kill", "LIVE TF KILL", "Won microbench -18.2% but regressed E2E -0.74% GEO (300W TDP + L2 eviction)", "Multi-GPU TP", "writeups/dual_cluster_speed_climb_report.md", "writeups/dual_cluster_speed_climb_report.md"),
        ("EXP-030", "Wave-3", "Unrescaled Free-Ride MoE (RENORM=0, k2/p75)", "live_win", "LIVE PATCH 0091", "SHIPPED LIVE: Rescued 100% Code/90% Math/135k Needle; 414.6 C3 (sm_120) & +45.8% DEC_GEO (Sparks)", "Sigmoid MoE", "patches/0091-inkling2-small-free-ride-moe.patch", "writeups/02-freeride-decoupled-k2.md"),
        ("EXP-031", "Wave-3", "JSON-DUAL-SAM16 Coding-Agent Suffix Drafter", "live_win", "LIVE PATCH 0094", "SHIPPED LIVE: +51% JSON (525-565 tok/s) & +69% refactor (sm_120); 109.4 GEO_JSON (Sparks), bit-exact", "Universal LLM", "patches/0094-inkling2-small-json-dual-sam16.patch", "writeups/03-json-suffix-and-draft-head.md"),
        ("EXP-032", "Wave-3", "28K+4K Session-Dynamic Draft Vocab Shortlist", "win", "PROVEN WIN", "-78.0% overall misses (-92.2% JSON edits), 70.3 MB/GPU FP8, 100% bit-exact", "Universal LLM", "results/exp031_032_rust_tok_results.json", "writeups/03-json-suffix-and-draft-head.md"),
        ("EXP-034", "Wave-3", "Residual-EXL3 Top-2 Gate-Mass Precision", "win", "PROVEN WIN", "-35.6% to -43.3% KL at 2.50 active bpw; best for 2.00b-locked MoE setups", "Universal MoE", "results/exp034_inkling2_mini.log", "writeups/01-residual-exl3-topk.md"),
        ("EXP-037", "Wave-4", "Prefix-Shared B=3 Parallel Reasoning Race", "next", "PHYSICS PASS", "Exploits 381-415 tok/s C3 batching for parallel consensus reasoning at near-1x wall-clock", "Universal LLM", "scripts/physics/wave4_intelligence_physics.py", "writeups/10-cortexscrub-and-2026-architecture-map.md"),
        ("EXP-038", "Wave-4", "SLOT Test-Time Prompt Delta Adaptation", "kill", "HONEST KILL", "-0.0042 nats (4/6 prompts regressed) at 11.12 ms adapt cost on 200K vocab", "Universal LLM", "results/exp063_038_042_inkling2_mini.log", "writeups/09-blackwell-kernels-and-hmend-repair.md"),
        ("EXP-042", "Wave-4", "Input ||x||_2 Middle-Layer Prefill MoE Skip", "live_win", "LIVE PATCH 0096", "SHIPPED LIVE: -67%..-70% KL vs random; live PF32k 9,213-9,724 (+7.68%) & Sparks PF16k +10.65%", "Universal MoE", "patches/0096-inkling2-small-prefill-moe-skip.patch", "writeups/11-qwen4-day0-and-anchor-protected-prefill.md"),
        ("EXP-043", "Wave-5", "2.15->2.22 bpw Top-9 Down-Proj & Loop K=1->3", "kill", "MEASURED / KILL", "2.22 bpw cut layer MSE 4x but dipped Hard-20 17->16 & cost -4.5% dec; kept 2.15 bpw", "Inkling-2", "results/wave5_physics_and_sims.txt", "writeups/07-wave5-live-router-trim-and-tail-precision.md"),
        ("EXP-044", "Wave-5", "Tail-Layer Precision Sensitivity Audit", "win", "PROVEN AUDIT", "Mapped L36-44 down_proj error concentration driving plan-2.15bpw & EXP-063 H-Mend", "Universal MoE", "results/wave5_physics_and_sims.txt", "writeups/07-wave5-live-router-trim-and-tail-precision.md"),
        ("EXP-045", "Wave-5", "128 MB L2 Expert Pinning -> sm_121a NK128 Down Kernel", "live_win", "LIVE PATCH 0099", "Static L2 pinning killed (12.84x L2), evolved into Patch 0099 sm_121a L2-cached nk128 kernel (Sparks C3 105.2 pk)", "Blackwell EXL3", "patches/0099-inkling2-exl3-dec-down-nk128.patch", "writeups/07-wave5-live-router-trim-and-tail-precision.md"),
        ("EXP-046", "Wave-5", "c=128+1 Chunked Prefill + Decode MoE Piggyback", "win", "PROVEN WIN", "+0 extra experts (267/267) and 73.8%-76.9% decode hidden inside prefill on sm_120", "Universal MoE", "results/exp061_059_046_sm120_silicon.log", "writeups/09-blackwell-kernels-and-hmend-repair.md"),
        ("EXP-047", "Wave-5", "Live-Router Causal MoE Trim (theta=0.10)", "win", "PROVEN WIN", "-30.6% real MoE experts (40.0->27.75), 100.00% Top-1, max_abs_diff == 0.0", "Universal MoE", "results/exp047_053_061a_sm120_gpu.log", "writeups/07-wave5-live-router-trim-and-tail-precision.md"),
        ("EXP-048", "Wave-5", "Sparse Attention & Long-Context Physics Map", "win", "PHYSICS MODEL", "Quantified 1M page budget & motivated EXP-053 Quest + EXP-152 JSSA", "Long-Context LLMs", "results/wave5_physics_and_sims.txt", "writeups/07-wave5-live-router-trim-and-tail-precision.md"),
        ("EXP-050", "Wave-6", "Qwen4-35B SealKV-3b Hybrid 1M Slot Design", "next", "DAY-0 BLUEPRINT", "4.39 GiB 1M slot blueprint ready for Qwen4-35B-A3B speed-run", "Qwen4 / Hybrid", "recipes/pr-blueprints-and-master-roadmap.md", "writeups/06-qwen4-35b-and-hybrid-serving.md"),
        ("EXP-053", "Wave-6", "Post-RoPE Quest FP8 Min/Max 1M Index", "win", "PROVEN WIN", "4.0x needle capture (50.0% vs 12.5% mean-pool at 10% page budget)", "Universal RoPE", "results/exp047_053_061a_sm120_gpu.log", "writeups/09-blackwell-kernels-and-hmend-repair.md"),
        ("EXP-054", "Wave-6", "Qwen4-35B-A3B Real-Weights Dense-FP8 (412 Projs)", "win", "PROVEN DAY-0 WIN", "-1.745 GB/tok at KL 0.00526 & 99.30% Top-1 on official Qwen/Qwen4-35B-A3B-FP8", "Qwen4-35B", "results/exp054_072a_061b_qwen4.log", "writeups/11-qwen4-day0-and-anchor-protected-prefill.md"),
        ("EXP-055", "Wave-6", "Pre-Layer-0 Incremental JSON FSM Spec Pruner", "next", "PROTOTYPE PASS", "Self-test PASS (500/500 exact rollback, 0 distribution shift); target +65% JSON / +25.6% blended", "Universal LLM", "scripts/exp055_prelayer0_fsm_pruner.py", "writeups/08-wave6-dual-rig-and-grammar-pruning.md"),
        ("EXP-056", "Wave-6", "Dual-Cluster Dispatch & Network Latency Budget", "win", "PHYSICS MODEL", "Mapped 1 GbE / RoCE latency boundaries for dual-rig offloading", "Dual-Rig Clusters", "writeups/08-wave6-dual-rig-and-grammar-pruning.md", "writeups/08-wave6-dual-rig-and-grammar-pruning.md"),
        ("EXP-057", "Wave-6", "Zero-Retrain 16-Channel Dynamic down_proj Skip", "kill", "HONEST KILL", "Killed by 5 physics walls (WHT128 smearing 2.9e-39, NVFP4, spec union, K=64 MMA, dense AR)", "Universal MoE", "writeups/08-wave6-dual-rig-and-grammar-pruning.md", "writeups/08-wave6-dual-rig-and-grammar-pruning.md"),
        ("EXP-058", "Wave-6", "Async Dual-Role 2x Spark + 2x PRO 6000 Daemon", "next", "PROTOTYPE PASS", "Self-test PASS (0 stale hits, 7/7 path-traversal blocks); target 1.85x agent wall-clock", "Dual-Rig Clusters", "scripts/exp058_spark_async_prefetch_daemon.py", "writeups/08-wave6-dual-rig-and-grammar-pruning.md"),
        ("EXP-059", "Wave-7", "Fused Block-AttnRes + PreNorm (Triton vs Live PDL)", "kill", "LIVE TF KILL", "Won 10.4x eager Triton (61.8->5.9 us) but regressed -1.73% under live CUDA-Graph + PDL", "Inkling-2", "results/exp061_059_046_sm120_silicon.log", "writeups/11-qwen4-day0-and-anchor-protected-prefill.md"),
        ("EXP-060", "Wave-7", "3-Stage cp.async EXL3 MoE Pipeline Audit", "kill", "ALREADY UPSTREAM", "Source audit caught DEC_STAGES=3 & TSTAGES=3 already shipped in TensorFold P0062/64/67/80", "TensorFold", "writeups/11-qwen4-day0-and-anchor-protected-prefill.md", "writeups/11-qwen4-day0-and-anchor-protected-prefill.md"),
        ("EXP-061", "Wave-7", "80 KiB Chunk-WY GDN Prefill & Real 30L INT8 State", "win", "PROVEN DAY-0 WIN", "122,453 tok/s prefill; real 30L Qwen4 L0-FP32+29L INT8 beats BF16 KL (0.00345) & 2.13x Needle", "Qwen4 / GDN", "results/exp054_072a_061b_qwen4.log", "writeups/11-qwen4-day0-and-anchor-protected-prefill.md"),
        ("EXP-062", "Wave-7", "6-Bucket Wide CUDA-Graph Pool Blueprint", "next", "PR BLUEPRINT", "Red-team verified PR-3 blueprint for batched graph capture", "TensorFold", "recipes/pr-blueprints-and-master-roadmap.md", "writeups/09-blackwell-kernels-and-hmend-repair.md"),
        ("EXP-063", "Wave-8", "H-Mend Tail-6/8 FP8 r=16 Cholesky-SVD 2b Repair", "win", "PROVEN WIN", "-21.5% KL vs 2b Base (-14.8% vs unweighted SVD, 2.6x stronger); 0.26 GiB/GPU on 594B", "Universal EXL3", "results/exp063_038_042_inkling2_mini.log", "writeups/09-blackwell-kernels-and-hmend-repair.md"),
        ("EXP-064", "Wave-8", "ByteFork Sparse Cross-Family UTF-8 Logit Fusion", "next", "DUAL-RIG MODE B", "Mode A co-residency KILLED (OOM 1M ctx); Mode B (Spark Qwen4 over 1 GbE) preserves 1M KV", "Dual-Rig Clusters", "writeups/10-cortexscrub-and-2026-architecture-map.md", "writeups/10-cortexscrub-and-2026-architecture-map.md"),
        ("EXP-065", "Wave-9", "CortexScrub DeltaNet + SWA-1024 Rewind & Excision", "win", "PROTOTYPE + 594B", "0.0 exact rewind (0.069s), fixes 40L SWA overwrite; cut live 594B prompt tokens -89.6% (-33.1% wall)", "Hybrid LLMs", "results/exp065_066_live_594b.json", "writeups/10-cortexscrub-and-2026-architecture-map.md"),
        ("EXP-066", "Wave-9", "PivotCheck Mid-Trace Counterfactual Verification", "next", "PROTOTYPE + 594B", "Defeats sycophancy; live 594B greedy hit 10/10 math (proving entropy-gated triggering)", "Reasoning LLMs", "results/exp065_066_live_594b.json", "writeups/10-cortexscrub-and-2026-architecture-map.md"),
        ("EXP-067", "Wave-9", "DFlash2 Target-FP4-KV Decoupling & HC-Safe Taps", "next", "PR-Q3 BLUEPRINT", "Restores 8 GiB 1M NVFP4 KV alongside 435+ tok/s DFlash2 on Qwen4-35B", "Qwen4 / SGLang", "recipes/pr-blueprints-and-master-roadmap.md", "writeups/10-cortexscrub-and-2026-architecture-map.md"),
        ("EXP-069", "Wave-9", "Anchor-Protected Non-Uniform ||x||_2 Prefill Skip", "live_win", "LIVE PATCH 0096-v2", "SHIPPED LIVE: -54.7% KL @ iso-35%; Tier-A 24.8% skip (+41.7% vs uniform), 100% Needle", "Hybrid MoE", "results/exp069_nonuniform_skip.log", "writeups/11-qwen4-day0-and-anchor-protected-prefill.md"),
        ("EXP-072a", "Wave-9", "Qwen4-35B ALL 30 GDN Layers -> Native NVFP4", "win", "PROVEN DAY-0 WIN", "90 GDN projections -> NVFP4 holds 99.06% Top-1 (KL 0.00708), 2x Blackwell GDN Tensor Core peak", "Qwen4 / GDN", "results/exp054_072a_061b_qwen4.log", "writeups/11-qwen4-day0-and-anchor-protected-prefill.md"),
        ("EXP-072b", "Wave-9", "Qwen4 Live CUDA-Graph 80x 4-Stream HC Fusion", "win", "PROVEN DAY-0 WIN", "7.05x-9.03x live CUDA-Graph speedup (1,605->227.8 us B=1, 2,210->244.7 us B=16; -1.97 ms/tok)", "Qwen4 / HC", "results/exp072b_hc_cudagraph.log", "writeups/11-qwen4-day0-and-anchor-protected-prefill.md"),
    ]
    for eid, wave, name, cat, st, res, xfer, art, wu in early_entries:
        catalog[eid] = {
            "id": eid,
            "wave": wave,
            "name": name,
            "cat": cat,
            "status": st,
            "result": res,
            "transfers_to": xfer,
            "artifact": art,
            "writeup": wu,
        }

    def sort_key(k: str) -> tuple[int, str]:
        if k == "PR-6088":
            return (-1, "")
        mm = re.match(r"EXP-(\d+)(.*)", k)
        return (int(mm.group(1)), mm.group(2)) if mm else (9999, k)

    sorted_catalog = [catalog[k] for k in sorted(catalog.keys(), key=sort_key)]
    c_counts = Counter(x["cat"] for x in sorted_catalog)

    data = {
        "schema_version": "lab-experiments-v1",
        "updated_at": "2026-12-04",
        "repos": {
            "lab": "https://github.com/ZReich/local-ai-lab",
            "inkling2_small": "https://github.com/ZReich/Inkling-2-Small-Blackwell-TensorFold",
        },
        "meta": {
            "id_range": "EXP-001..EXP-221 + PR-6088",
            "indexed_catalog_count": len(sorted_catalog),
            "live_shipped_count": c_counts["live_win"],
            "proven_win_count": c_counts["win"],
            "honest_kill_count": c_counts["kill"],
            "ready_next_count": c_counts["next"],
            "na_count": c_counts["na"],
            "featured_count": len(all_featured),
            "pro6000_patch_stack": "0001..0098 (98/98 live)",
            "sparks_patch_stack": "spark-r9 (0001..0085 + 0088, 0091, 0093-0096-v2, 0099)",
        },
        "speed_rows": [
            {"label": "1x JSON Tools (P0094)", "sub": "Bit-exact dual raw+JSON SAM16", "sparks": 109.4, "base": 360.0, "tuned": 545.0, "mult": "4.98x", "gain": "+51.4%"},
            {"label": "3x Code Batch (P0091+95)", "sub": "Sparks broke 105.2 pk C3", "sparks": 105.2, "base": 283.1, "tuned": 414.6, "mult": "3.94x", "gain": "+46.5%"},
            {"label": "diff_patch Zig (P0098)", "sub": "+63.5% via pure-Zig DIFF-MIRROR", "sparks": 97.0, "base": 227.9, "tuned": 372.5, "mult": "3.84x", "gain": "+63.5%"},
            {"label": "Agentic GEO_ALL (P0098)", "sub": "8-task live A-B-B-A (+9.66%)", "sparks": 97.0, "base": 295.0, "tuned": 368.8, "mult": "3.80x", "gain": "+25.0%"},
            {"label": "diff_patch Avg (P0098)", "sub": "+49.7% (+112.2 tok/s) lossless", "sparks": 97.0, "base": 225.8, "tuned": 338.0, "mult": "3.48x", "gain": "+49.7%"},
            {"label": "Decode Geomean (DEC_GEO)", "sub": "Sparks +45.8% (72.7 pk) vs stock", "sparks": 72.7, "base": 204.1, "tuned": 267.1, "mult": "3.67x", "gain": "+30.9%"},
        ],
        "pf_curve": [
            {"ctx": "16k Prompt", "spd": "9,335 tok/s", "notePlain": "Reads 16k in ~1.7 sec (Sparks 2,673 pk)", "noteEng": "9,335 tok/s live on Patch 0098 (Sparks spark-r9 2,662 avg / 2,673 pk)"},
            {"ctx": "32k Prompt", "spd": "9,724 tok/s", "notePlain": "+75.8% vs untuned (Sparks 2,637 avg)", "noteEng": "9,213-9,724 tok/s via P0096-v2 vs 5,530 base; Sparks 2,637.4 avg / 2,663.4 pk"},
            {"ctx": "64k Prompt", "spd": "8,273 tok/s", "notePlain": "Needle PASS (Sparks 2,597 avg / 2,610 pk)", "noteEng": "8,273.4 tok/s sm_120; 2x Sparks 2,596.6 avg / 2,610.2 pk (+10.7% vs Mia)"},
            {"ctx": "135k-170k", "spd": "7,573 tok/s", "notePlain": "170k PRO 6000 & 135k Sparks (<60s) PASS", "noteEng": "sm_120 170k Needle PASS on P0097; Sparks 512K ctx 135k PASS in 57.83s (2,331.4 tok/s)"},
            {"ctx": "205k Prompt", "spd": "6,488 tok/s", "notePlain": "Verbatim Needle PASS inside 1M KV", "noteEng": "205k verbatim needle PASS inside 1M 2.25b Anchor2 KV (-4.48 GiB freed)"},
        ],
        "patches": [
            {"id": "Patch 0086", "target": "sm_120", "badge": "Bring-Up", "file": "patches/0086-inkling2-small-admit-sm120.patch",
             "titlePlain": "Unlock RTX PRO 6000 (sm_120) Support", "bodyPlain": "Enables Inkling-2-Small to boot natively on desktop Blackwell sm_120 GPUs alongside DGX Spark sm_121.",
             "titleEng": "Admit sm_120 in Inkling-2-Small Arch Gate", "bodyEng": "Removes sm_121-only admission gate; all Blackwell kernels dispatch cleanly via >=120 checks."},
            {"id": "Patches 0087-0089", "target": "Both", "badge": "Bit-Exact", "file": "patches/0089-inkling2-small-mix-cl-rows-sm120.patch",
             "titlePlain": "Q4 OOB Fix, Profiler & 188-SM Mix Fix", "bodyPlain": "Fixed a real Q4 out-of-bounds crash on GDDR7, added microsecond profiling, and lifted mix_cl_rows (+11.2% C3).",
             "titleEng": "q4_tcf OOB Fix (0087) + TF_KPROF (0088) + mix_cl_rows=32 (0089)", "bodyEng": "Dedicated FP32-out INT4 kernels (0 B spills); mix_cl_rows 12->32 removes 53.5->17.4 us cliff on >=96-SM GPUs."},
            {"id": "Patches 0090 & 0092", "target": "sm_120", "badge": "114.4 GB/s", "file": "patches/0090-cuda-p2p-ipc-allreduce-bf16.patch",
             "titlePlain": "Direct PCIe5 P2P + Hardware DMA Prefill", "bodyPlain": "Replaced NCCL with direct PCIe Gen5 GPU-to-GPU writes (92.3% of hardware speed) and cut prefill sync time 13.6x.",
             "titleEng": "TF_P2P=1 CUDA IPC (0090) + TF_P2P_DMA=1 Copy Engine (0092)", "bodyEng": "114.4 GB/s bidir (13.6 us/call decode, +4.85% GEO), cuMemcpyDtoDAsync cuts prefill P2P 609->44.8 ms (100% bit-exact)."},
            {"id": "Patch 0091 (EXP-030)", "target": "Both", "badge": "414.6 C3", "file": "patches/0091-inkling2-small-free-ride-moe.patch",
             "titlePlain": "Free-Ride MoE Pruning (Re-Scaling OFF)", "bodyPlain": "Keeps experts already loaded for 2+ tokens in a batch and skips solo tail experts — turning off re-scaling rescued 100% Code & 90% Math.",
             "titleEng": "TF_INKLING2_FREE_RIDE=1 k2/p75 RENORM=0 (0 B Spills)", "bodyEng": "RENORM=0 fixes un-normalized sigmoid router blowup: sm_120 C3 414.6, Sparks DEC_GEO +45.8%."},
            {"id": "Patches 0093 & 0094", "target": "Both", "badge": "+51% JSON", "file": "patches/0094-inkling2-small-json-dual-sam16.patch",
             "titlePlain": "Static MXFP8 Cache & JSON Agent Drafter", "bodyPlain": "Caches static dense weights once at load and fixes escaped-JSON blind spots (+51% JSON on PRO 6000, 109.4 GEO_JSON on Sparks).",
             "titleEng": "MXFP8_CACHE (0093) + JSON-DUAL-SAM16 (0094, 0 CUDA changes)", "bodyEng": "Eliminates 1,156 q8_to_mxfp8 conversions/PF; dual raw+JSON suffix index lifts match 32.5%->99.6% (bit-exact)."},
            {"id": "Patch 0095-v2 (EXP-009)", "target": "Both", "badge": "512K Sparks", "file": "patches/0095-inkling2-small-kv-anchor2.patch",
             "titlePlain": "2.25-Bit Sink-Protected Anchor KV Cache", "bodyPlain": "Keeps first 64 anchor tokens lossless and packs residuals into 2 bits — freeing 4.48 GiB at 1M ctx and doubling Sparks to 512K.",
             "titleEng": "TF_INKLING2_KV_ANCHOR2=1 (Causality-Fixed, 0 B Spills)", "bodyEng": "BF16 Page-0 sinks + 128-tok tail + FP8 page anchor + 2b Lloyd-Max WHT: -4.48 GiB @ 1M; Sparks 262K->512K (135k PASS)."},
            {"id": "Patch 0096-v2 (EXP-069)", "target": "Both", "badge": "9,724 PF32k", "file": "patches/0096-inkling2-small-prefill-moe-skip.patch",
             "titlePlain": "Anchor-Protected Prefill MoE Skip", "bodyPlain": "Skips low-norm tokens during prompt reading while leaving all 9 Global-Attention & AttnRes anchor layers untouched (+7.7% to +10.7% prefill).",
             "titleEng": "Tier-A Non-Uniform ||x||_2 Prefill MoE Skip (0% Global)", "bodyEng": "PF32k 9,213-9,724 (+7.68%) on sm_120; PF16k 2,578-2,673 (+10.65%-14.7%) on 2x Sparks, 17/20 Hard-20 PASS."},
            {"id": "Patch 0097 (EXP-116)", "target": "Both", "badge": "+14.7% eval3x", "file": "patches/0097-inkling2-small-dual-free-ride.patch",
             "titlePlain": "Anchor-Protected Dual-Threshold Free-Ride", "bodyPlain": "Uses tighter expert pruning on the 39 local SWA layers and gentler pruning on the 9 anchor layers — pure Zig, +2.18% GEO_ALL & 170k Needle PASS.",
             "titleEng": "Dual-Threshold FREE_RIDE (SWA k1/p65 + Anchor k6/p90, R0)", "bodyEng": "4-leg A-B-B-A: GEO_ALL +2.18%, GEO_RAW +2.55%, eval 3x 342.0 (+14.7%), Math 90%, Code 100%, 170k Needle PASS."},
            {"id": "Patch 0098 (EXP-193)", "target": "Both", "badge": "+49.7% diff", "file": "patches/0098-inkling2-small-diff-mirror.patch",
             "titlePlain": "DIFF-MIRROR Edit-Cursor Drafter (368.8 GEO_ALL)", "bodyPlain": "Tracks a live edit cursor inside the pure-Zig CPU drafter for file edits — +49.7% diff_patch (338.0 tok/s, Zig 372.5) and 368.8 GEO_ALL, 100% lossless.",
             "titleEng": "Pure-Zig DIFF-MIRROR Speculative Drafter (0 CUDA, 0 VRAM)", "bodyEng": "4-leg fresh-restart A-B-B-A: diff_patch 225.8->338.0 (+49.7%, Zig 372.5 +63.5%), GEO_RAW 360.0 (+21.4%), GEO_ALL 368.8 (+9.66%), target-verified lossless."},
            {"id": "Patch 0099 (EXP-045-V2)", "target": "sm_121", "badge": "105.2 pk C3", "file": "patches/0099-inkling2-exl3-dec-down-nk128.patch",
             "titlePlain": "DGX Spark 128-Col L2-Cached EXL3 Decode Kernel", "bodyPlain": "Custom sm_121a down_proj decode kernel that lifted 2x DGX Sparks (spark-r9) to 105.2 peak C3, 109.4 GEO_JSON, and 2,673 PF16k.",
             "titleEng": "sm_121a L2-Cached 128-Col 4-N-Warp 0-SMEM-Epilogue down_proj", "bodyEng": "0 B spills sm_80..sm_121a, 100% deterministic 6/6 legs; drives spark-r9 (+2.67% DEC_GEO over R5, +6.3% eval 1x, 105.2 peak C3)."},
        ],
        "featured_experiments": all_featured,
        "catalog": sorted_catalog,
    }

    out = ROOT / "docs" / "data" / "experiments.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"WROTE {out} ({out.stat().st_size} bytes)")
    print(f"FEATURED: {len(all_featured)}, CATALOG: {len(sorted_catalog)}, COUNTS: {dict(c_counts)}")


if __name__ == "__main__":
    main()
