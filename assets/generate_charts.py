#!/usr/bin/env python3
"""Generate 4 crisp dark-mode SVG charts for ZReich/local-ai-lab README & X posts."""
from __future__ import annotations
from pathlib import Path
from html import escape

OUT = Path(__file__).resolve().parent

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

BG = "#0b0f17"
CARD = "#111827"
BORDER = "#1f2937"
TEXT = "#f3f4f6"
MUTED = "#9ca3af"
DIM = "#6b7280"
EMERALD = "#34d399"
CYAN = "#38e2c9"
VIOLET = "#a78bfa"
BLUE = "#60a5fa"
AMBER = "#fbbf24"
CORAL = "#f87171"
SLATE = "#334155"


def svg_wrap(w: int, h: int, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b101b"/>
      <stop offset="100%" stop-color="#0d1322"/>
    </linearGradient>
    <linearGradient id="emeraldGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="cyanGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#06b6d4"/>
      <stop offset="100%" stop-color="#38e2c9"/>
    </linearGradient>
    <linearGradient id="violetGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#7c3aed"/>
      <stop offset="100%" stop-color="#a78bfa"/>
    </linearGradient>
    <linearGradient id="coralGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#dc2626"/>
      <stop offset="100%" stop-color="#f87171"/>
    </linearGradient>
    <linearGradient id="amberGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#d97706"/>
      <stop offset="100%" stop-color="#fbbf24"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" rx="16" fill="url(#bgGrad)" stroke="{BORDER}" stroke-width="1.5"/>
{body}
</svg>
"""


def pill(x: int, y: int, w: int, text: str, fg: str, bg: str) -> str:
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="26" rx="13" fill="{bg}" stroke="{fg}" stroke-opacity="0.4"/>\n'
        f'  <text x="{x + w/2:.1f}" y="{y + 17}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{fg}">{escape(text)}</text>\n'
    )


def make_chart_1_speed_climb() -> str:
    """594B Inkling-2-Small Speed Climb: 2x RTX PRO 6000 (sm_120) vs 2x DGX Spark (sm_121)."""
    w, h = 960, 510
    p = []
    # Header
    p.append(f'  <text x="32" y="42" font-family="{FONT}" font-size="22" font-weight="800" fill="{TEXT}">594B Inkling-2-Small Speed Climb: 2x RTX PRO 6000 vs 2x DGX Spark</text>')
    p.append(f'  <text x="32" y="65" font-family="{FONT}" font-size="13" fill="{MUTED}">Live workstation benchmarks (300 W cap/GPU, 1M context, 100% Code / 90% Math oracle parity, Patches 0086-0091)</text>')
    p.append(pill(728, 22, 200, "6.15x FASTER THAN SPARKS", EMERALD, "#064e3b"))

    # Top KPI strip
    kpis = [
        ("3x Batch Code", "381.2 tok/s", "+34.7% vs untuned · 6.15x Sparks", EMERALD),
        ("32k Prompt Prefill", "8,028 tok/s", "+44.8% vs untuned · 4.40s wall", VIOLET),
        ("Decode Geomean", "248.6 tok/s", "+21.8% vs untuned · 4.47x Sparks", CYAN),
        ("Quality & Context", "100% Code · 90% Math", "1M KV · 205k Needle PASS", AMBER),
    ]
    for i, (lbl, val, sub, col) in enumerate(kpis):
        x = 32 + i * 228
        p.append(f'  <rect x="{x}" y="84" width="214" height="76" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
        p.append(f'  <rect x="{x}" y="84" width="214" height="3" rx="1.5" fill="{col}"/>')
        p.append(f'  <text x="{x+14}" y="106" font-family="{FONT}" font-size="11.5" font-weight="600" fill="{MUTED}">{escape(lbl)}</text>')
        p.append(f'  <text x="{x+14}" y="131" font-family="{FONT}" font-size="19" font-weight="800" fill="{col}">{escape(val)}</text>')
        p.append(f'  <text x="{x+14}" y="149" font-family="{FONT}" font-size="10.5" fill="{DIM}">{escape(sub)}</text>')

    # Legend
    p.append(f'  <rect x="32" y="182" width="12" height="12" rx="3" fill="{SLATE}"/>')
    p.append(f'  <text x="50" y="192" font-family="{FONT}" font-size="12" fill="{MUTED}">2x DGX Spark (2.55 bpw)</text>')
    p.append(f'  <rect x="224" y="182" width="12" height="12" rx="3" fill="#3b82f6"/>')
    p.append(f'  <text x="242" y="192" font-family="{FONT}" font-size="12" fill="{MUTED}">2x RTX PRO 6000 Untuned Base</text>')
    p.append(f'  <rect x="448" y="182" width="12" height="12" rx="3" fill="{EMERALD}"/>')
    p.append(f'  <text x="466" y="192" font-family="{FONT}" font-size="12" fill="{TEXT}" font-weight="600">2x RTX PRO 6000 Tuned Live (0086-0091)</text>')

    # Horizontal grouped bar chart
    rows = [
        ("3x Code Batch", 62.0, 283.1, 381.2, "6.15x"),
        ("2x Code Batch", 58.0, 294.2, 347.5, "5.99x"),
        ("Decode Geomean", 55.6, 204.1, 248.6, "4.47x"),
        ("1x Code Stream", 49.8, 206.9, 234.6, "4.71x"),
        ("2x Sampled (T=0.7)", 55.0, 133.1, 208.0, "3.78x"),
        ("1x Sampled (T=0.7)", 42.0, 102.2, 146.8, "3.50x"),
    ]
    max_v = 420.0
    x0 = 180
    bar_w = 640
    for idx, (label, spk, base, curr, mult) in enumerate(rows):
        y = 212 + idx * 45
        p.append(f'  <text x="{x0 - 14}" y="{y + 22}" text-anchor="end" font-family="{FONT}" font-size="13" font-weight="600" fill="{TEXT}">{escape(label)}</text>')
        # background track
        p.append(f'  <rect x="{x0}" y="{y+3}" width="{bar_w}" height="32" rx="6" fill="#0f172a" stroke="#1e293b" stroke-width="0.7"/>')
        w_spk = (spk / max_v) * bar_w
        w_base = (base / max_v) * bar_w
        w_curr = (curr / max_v) * bar_w
        p.append(f'  <rect x="{x0}" y="{y+5}" width="{w_spk:.1f}" height="7" rx="3" fill="#64748b"/>')
        p.append(f'  <rect x="{x0}" y="{y+14}" width="{w_base:.1f}" height="8" rx="3" fill="#3b82f6" fill-opacity="0.85"/>')
        p.append(f'  <rect x="{x0}" y="{y+24}" width="{w_curr:.1f}" height="9" rx="4" fill="url(#emeraldGrad)"/>')
        # value labels
        p.append(f'  <text x="{x0 + w_curr + 10:.1f}" y="{y + 32}" font-family="{MONO}" font-size="12.5" font-weight="700" fill="{EMERALD}">{curr:.1f} tok/s</text>')
        p.append(f'  <text x="{x0 + bar_w + 16}" y="{y + 24}" font-family="{MONO}" font-size="12" font-weight="700" fill="{CYAN}">{mult} Sparks</text>')

    p.append(f'  <text x="32" y="494" font-family="{FONT}" font-size="11" fill="{DIM}">github.com/ZReich/local-ai-lab · Built on TensorFold + MiaAI-Lab · 114.4 GB/s PCIe Gen5 P2P (92% SOL) · Aggressive k2/p75 reached 407.9 tok/s (C3)</text>')
    return svg_wrap(w, h, "\n".join(p))


def make_chart_2_residual_exl3() -> str:
    """EXP-034: Residual-EXL3-TopK vs Any-Rate & Static 2.50b RHT at exact iso-active 2.50 bpw."""
    w, h = 960, 440
    p = []
    p.append(f'  <text x="32" y="42" font-family="{FONT}" font-size="22" font-weight="800" fill="{TEXT}">Original Invention: Residual-EXL3-TopK (EXP-034)</text>')
    p.append(f'  <text x="32" y="65" font-family="{FONT}" font-size="13" fill="{MUTED}">Head-to-head on real Inkling-2-Mini BF16 weights at exact 2.50 active bits/weight · Zero new CUDA kernels</text>')
    p.append(pill(716, 22, 212, "-36% TO -43% LOWER ERROR", EMERALD, "#064e3b"))

    # Left Panel: Mean KL Divergence (lower is better)
    p.append(f'  <rect x="32" y="88" width="438" height="305" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="52" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">Output Error vs Unquantized Model (KL, lower = better)</text>')
    kl_bars = [
        ("Any-Rate Nested 2.50b", 0.009375, CORAL, "baseline"),
        ("Static 2.50b RHT", 0.008256, AMBER, "-11.9%"),
        ("Ours: Pure Top-2 (2.500b)", 0.005319, CYAN, "-43.3% vs Any-Rate"),
        ("Ours: Top-2 + 2% </think>", 0.004992, EMERALD, "-39.5% vs Static!"),
    ]
    for i, (lbl, val, col, tag) in enumerate(kl_bars):
        y = 142 + i * 60
        bw = (val / 0.0105) * 355
        p.append(f'  <text x="52" y="{y}" font-family="{FONT}" font-size="12.5" font-weight="600" fill="{TEXT}">{escape(lbl)}</text>')
        p.append(f'  <text x="448" y="{y}" text-anchor="end" font-family="{MONO}" font-size="12" font-weight="700" fill="{col}">{val:.5f} ({escape(tag)})</text>')
        p.append(f'  <rect x="52" y="{y+8}" width="396" height="22" rx="6" fill="#0f172a"/>')
        p.append(f'  <rect x="52" y="{y+8}" width="{bw:.1f}" height="22" rx="6" fill="{col}" fill-opacity="0.9"/>')

    # Right Panel: Layer MSE + Code KL + PPL callouts
    p.append(f'  <rect x="490" y="88" width="438" height="305" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="510" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">Layer MSE &amp; Coding Accuracy (lower = better)</text>')
    mse_bars = [
        ("Layer MSE · Any-Rate 2.50b", 0.1856, 0.21, CORAL, "0.1856"),
        ("Layer MSE · Static 2.50b RHT", 0.1530, 0.21, AMBER, "0.1530"),
        ("Layer MSE · Ours (Top-2 + 2%)", 0.0892, 0.21, EMERALD, "0.0892 (-41.7%!)"),
        ("Code KL · Static 2.50b RHT", 0.00387, 0.0052, AMBER, "0.00387"),
        ("Code KL · Ours (Pure Top-2)", 0.00176, 0.0052, CYAN, "0.00176 (-54.6%!)"),
    ]
    for i, (lbl, val, mx, col, vtxt) in enumerate(mse_bars):
        y = 140 + i * 47
        bw = (val / mx) * 355
        p.append(f'  <text x="510" y="{y}" font-family="{FONT}" font-size="12" font-weight="600" fill="{TEXT}">{escape(lbl)}</text>')
        p.append(f'  <text x="908" y="{y}" text-anchor="end" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{col}">{escape(vtxt)}</text>')
        p.append(f'  <rect x="510" y="{y+7}" width="398" height="16" rx="5" fill="#0f172a"/>')
        p.append(f'  <rect x="510" y="{y+7}" width="{bw:.1f}" height="16" rx="5" fill="{col}" fill-opacity="0.9"/>')

    p.append(f'  <text x="32" y="420" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Perplexity: BF16 Oracle = 1.453 · Ours = <tspan fill="{EMERALD}" font-weight="700">1.450</tspan> · Thinking-exit Top-1: Baselines 50% -> Ours <tspan fill="{EMERALD}" font-weight="700">75%</tspan> · Reuses TensorFold exl3_grouped_dec</text>')
    return svg_wrap(w, h, "\n".join(p))


def make_chart_3_coding_and_pruning() -> str:
    """Two-Panel: EXP-031 JSON Coding Agents + EXP-030 Decoupled k2 & EXP-023 Ping-Pong P2P."""
    w, h = 960, 440
    p = []
    p.append(f'  <text x="32" y="42" font-family="{FONT}" font-size="22" font-weight="800" fill="{TEXT}">Coding-Agent Speedups, Expert Pruning Fix &amp; 300 W Multi-GPU Overlap</text>')
    p.append(f'  <text x="32" y="65" font-family="{FONT}" font-size="13" fill="{MUTED}">Real 200K Inkling-2 tokenizer replay (EXP-031/032) + live RTX PRO 6000 silicon benchmarks (EXP-023/030)</text>')

    # Left Panel: EXP-031 JSON Coding Agent Speed
    p.append(f'  <rect x="32" y="88" width="444" height="305" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="52" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">Coding-Agent JSON Tool Calls (EXP-031)</text>')
    p.append(f'  <text x="52" y="135" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Projected Inkling-2-Small tok/s on 2x RTX PRO 6000 (100% lossless vs verifier)</text>')
    bars_l = [
        ("Vanilla Suffix (B=32, Raw)", 184.8, CORAL, "SLOWER than DSpark!"),
        ("Stock 5L DSpark Baseline", 234.6, BLUE, "baseline"),
        ("Ours: JSON-Dual SAM16 (write_file)", 335.9, CYAN, "+81.8% vs Vanilla!"),
        ("Ours: JSON-Dual SAM16 (edit_file)", 411.1, EMERALD, "+74.6% · 77% accept!"),
    ]
    for i, (lbl, val, col, tag) in enumerate(bars_l):
        y = 162 + i * 54
        bw = (val / 440.0) * 395
        p.append(f'  <text x="52" y="{y}" font-family="{FONT}" font-size="12" font-weight="600" fill="{TEXT}">{escape(lbl)}</text>')
        p.append(f'  <text x="456" y="{y}" text-anchor="end" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{col}">{val:.1f} tok/s ({escape(tag)})</text>')
        p.append(f'  <rect x="52" y="{y+7}" width="404" height="20" rx="5" fill="#0f172a"/>')
        p.append(f'  <rect x="52" y="{y+7}" width="{bw:.1f}" height="20" rx="5" fill="{col}" fill-opacity="0.9"/>')
    p.append(f'  <text x="52" y="381" font-family="{FONT}" font-size="11.5" fill="{EMERALD}" font-weight="600">+ EXP-032 Dynamic 28K+4K Draft Head: -92.2% JSON vocab misses (-78% overall)</text>')

    # Right Panel: Live Silicon Wins (EXP-023 Ping-Pong + EXP-030 Decoupled k2 + EXP-027 DDR5)
    p.append(f'  <rect x="494" y="88" width="434" height="305" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="514" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">Live Blackwell Silicon Wins (300 W Cap)</text>')
    cards_r = [
        ("EXP-023 · 2-Stream Ping-Pong Prefill", "+50.2% FP8 · +32.6% BF16", "Hid 77.5%-90.8% of PCIe Gen5 P2P wait time · 100% bit-exact BF16", EMERALD),
        ("EXP-030 · Decoupled k2 Expert Pruning", "KL 3.30 -> 0.0095 (-43% experts)", "Fixed sigmoid scale bug (PPL 1.259) + cut B=1 MoE bytes -30.3%", CYAN),
        ("EXP-027 · DDR5 Engram Streaming", "+0.04% PF16k · +1.66% Decode stall", "16 physical cores hit 43.5 GB/s = 2.51x faster than 32T SMT!", VIOLET),
    ]
    for i, (title, metric, desc, col) in enumerate(cards_r):
        y = 132 + i * 84
        p.append(f'  <rect x="514" y="{y}" width="394" height="72" rx="9" fill="#0f172a" stroke="{col}" stroke-opacity="0.35"/>')
        p.append(f'  <rect x="514" y="{y}" width="4" height="72" rx="2" fill="{col}"/>')
        p.append(f'  <text x="528" y="{y+21}" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{TEXT}">{escape(title)}</text>')
        p.append(f'  <text x="528" y="{y+42}" font-family="{MONO}" font-size="13.5" font-weight="800" fill="{col}">{escape(metric)}</text>')
        p.append(f'  <text x="528" y="{y+60}" font-family="{FONT}" font-size="11" fill="{MUTED}">{escape(desc)}</text>')

    p.append(f'  <text x="32" y="420" font-family="{FONT}" font-size="11.5" fill="{DIM}">All runs executed on local workstation hardware (zero downtime on production endpoint) · Full raw logs in results/</text>')
    return svg_wrap(w, h, "\n".join(p))


def make_chart_4_honest_kills() -> str:
    """Receipts Chart: Qwen3.8-27B 4-Arm Control (90.1% LoRA) + 1MB K=4 Fix + Honest Kills."""
    w, h = 960, 440
    p = []
    p.append(f'  <text x="32" y="42" font-family="{FONT}" font-size="22" font-weight="800" fill="{TEXT}">Real Silicon Receipts: What Survived vs. What We Killed Fast</text>')
    p.append(f'  <text x="32" y="65" font-family="{FONT}" font-size="13" fill="{MUTED}">Testing hype before writing weeks of CUDA saves massive time · Colab L4 + RTX PRO 6000 BF16</text>')

    # Left Panel: Qwen3.8-27B 4-Arm Control
    p.append(f'  <rect x="32" y="88" width="444" height="305" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="52" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">Looped-Qwen3.8-27B 4-Arm Control (Colab L4)</text>')
    p.append(f'  <text x="52" y="135" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Where did the +0.0563 nat perplexity gain actually come from?</text>')

    # Stacked horizontal bar showing 90.1% vs 9.9%
    p.append(f'  <rect x="52" y="152" width="404" height="38" rx="8" fill="#0f172a"/>')
    p.append(f'  <rect x="52" y="152" width="364" height="38" rx="8" fill="url(#amberGrad)"/>')
    p.append(f'  <rect x="416" y="152" width="40" height="38" rx="4" fill="{CYAN}"/>')
    p.append(f'  <text x="234" y="176" text-anchor="middle" font-family="{FONT}" font-size="13.5" font-weight="800" fill="#0b0f17">90.1% Single-Pass T=1 LoRA (0% latency)</text>')
    p.append(f'  <text x="436" y="176" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="800" fill="#0b0f17">9.9%</text>')

    arms = [
        ("Arm 1: Stock T=1 (no adapter)", "NLL 0.5700 · PPL 1.768", MUTED),
        ("Arm 2: T=1 + LoRA (zero looping)", "NLL 0.5193 · PPL 1.681 (+0.0507)", AMBER),
        ("Arm 3: T=2 + LoRA (true loop)", "NLL 0.5137 · PPL 1.671 (+0.0056)", CYAN),
        ("Arm 4: T=2 + LoopCD (w=0.30)", "NLL 0.5133 · PPL 1.671 (+0.0005)", DIM),
    ]
    for i, (a, v, col) in enumerate(arms):
        y = 216 + i * 38
        p.append(f'  <rect x="52" y="{y-16}" width="404" height="30" rx="6" fill="#0f172a"/>')
        p.append(f'  <text x="64" y="{y+3}" font-family="{FONT}" font-size="12" font-weight="600" fill="{TEXT}">{escape(a)}</text>')
        p.append(f'  <text x="444" y="{y+3}" text-anchor="end" font-family="{MONO}" font-size="11.5" font-weight="700" fill="{col}">{escape(v)}</text>')
    p.append(f'  <text x="52" y="378" font-family="{FONT}" font-size="11" fill="{MUTED}">Nuance: T=2 looping did rescue final-answer NLL (0.1754 -> 0.1664), so gate it to hard tokens.</text>')

    # Right Panel: 1MB K=4 Win + Clean Kills
    p.append(f'  <rect x="494" y="88" width="434" height="305" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="514" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">1 MB 4-Loop Win &amp; Clean Silicon Kills</text>')
    items = [
        ("WIN", EMERALD, "EXP-022-Arm3 · 1 MB Layer-17 K=4 Damper", "58s train -> K=4 PPL 3.192 -> 2.081 (beats stock K=3 2.101!)"),
        ("KILL", CORAL, "EXP-025 · FITQ 0.97-op Unpack on sm_120", "Only 1.043x at M=4..16 (1.020x at M=64) · 188 SMs hide EXL3"),
        ("KILL", CORAL, "EXP-026 · UBTree Speculative Tree on MoE", "+16.1% tokens vs +20.8% experts = -1.74% net BW slowdown"),
        ("KILL", CORAL, "EXP-015/017/018 · Untrained Gate / Zipf Tiers", "AUROC 0.40-0.53 (coin flip) · Static Zipf -161% iso-active MSE"),
    ]
    for i, (badge, col, title, sub) in enumerate(items):
        y = 134 + i * 64
        p.append(f'  <rect x="514" y="{y}" width="394" height="54" rx="8" fill="#0f172a" stroke="{col}" stroke-opacity="0.35"/>')
        bg = "#064e3b" if badge == "WIN" else "#450a0a"
        p.append(f'  <rect x="524" y="{y+15}" width="46" height="22" rx="6" fill="{bg}" stroke="{col}" stroke-opacity="0.6"/>')
        p.append(f'  <text x="547" y="{y+30}" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="800" fill="{col}">{badge}</text>')
        p.append(f'  <text x="580" y="{y+23}" font-family="{FONT}" font-size="12.5" font-weight="700" fill="{TEXT}">{escape(title)}</text>')
        p.append(f'  <text x="580" y="{y+42}" font-family="{FONT}" font-size="10.8" fill="{MUTED}">{escape(sub)}</text>')

    p.append(f'  <text x="32" y="420" font-family="{FONT}" font-size="11.5" fill="{DIM}">Every kill-test runs in under 10 minutes before committing engineering time · Full scripts &amp; logs in github.com/ZReich/local-ai-lab</text>')
    return svg_wrap(w, h, "\n".join(p))


def make_chart_5_wave5_frontiers() -> str:
    """Wave-5 Frontier Breakthroughs: EXP-047 Live-Router Trim, EXP-050 GDN Error-Feedback, EXP-054 Qwen4 Dense Wall."""
    w, h = 960, 495
    p = []
    p.append(f'  <text x="32" y="42" font-family="{FONT}" font-size="22" font-weight="800" fill="{TEXT}">Wave-5 Frontier Proofs: Live-Router Trim &amp; Qwen4-35B Hybrids</text>')
    p.append(f'  <text x="32" y="65" font-family="{FONT}" font-size="13" fill="{MUTED}">Red-team audited dual-hardware physics + executed NumPy simulations (2,000-round MoE MC &amp; 4,096-step GDN)</text>')
    p.append(pill(724, 22, 204, "100% LOSSLESS + 4.6x KV CUT", CYAN, "#083344"))

    # Left Panel: EXP-047 Live-Router Causal MoE Trim (2,000-round MC)
    p.append(f'  <rect x="32" y="88" width="444" height="365" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="52" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">EXP-047 · Live-Router Causal MoE Trim (Bit-Exact)</text>')
    p.append(f'  <text x="52" y="135" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Inkling-2-Small (384E top-8) · True net tok/s at Pareto theta=0.10</text>')

    trim_rows = [
        ("Suffix N=16 · 2x PRO 6000", 319.6, 458.0, "+43.3%", 500.0, EMERALD),
        ("DSpark N=7 · 2x PRO 6000", 298.9, 350.2, "+17.2%", 500.0, CYAN),
        ("Suffix N=16 · 2x DGX Spark", 46.4, 71.0, "+53.0%", 80.0, EMERALD),
        ("DSpark N=7 · 2x DGX Spark", 47.2, 58.2, "+23.2%", 80.0, CYAN),
    ]
    for i, (lbl, base_v, new_v, gain, max_v, col) in enumerate(trim_rows):
        y = 156 + i * 58
        p.append(f'  <text x="52" y="{y+13}" font-family="{FONT}" font-size="12" font-weight="600" fill="{TEXT}">{escape(lbl)}</text>')
        p.append(f'  <text x="456" y="{y+13}" text-anchor="end" font-family="{MONO}" font-size="12" font-weight="800" fill="{col}">{base_v:.1f} -&gt; {new_v:.1f} ({gain})</text>')
        p.append(f'  <rect x="52" y="{y+20}" width="404" height="22" rx="5" fill="#0f172a"/>')
        wb = (base_v / max_v) * 404
        wn = (new_v / max_v) * 404
        p.append(f'  <rect x="52" y="{y+22}" width="{wb:.1f}" height="7" rx="3" fill="#475569"/>')
        p.append(f'  <rect x="52" y="{y+31}" width="{wn:.1f}" height="9" rx="3" fill="{col}"/>')

    p.append(f'  <rect x="52" y="392" width="404" height="46" rx="8" fill="#1e1b4b" stroke="{VIOLET}" stroke-opacity="0.4"/>')
    p.append(f'  <text x="64" y="411" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{VIOLET}">Pareto Trap Caught:</text>')
    p.append(f'  <text x="64" y="428" font-family="{FONT}" font-size="11" fill="{TEXT}">Static/aggressive trim (theta=0.60) cuts E[tau] to 43% (-13.1% net!)</text>')

    # Right Panel: EXP-050 GDN Error-Feedback + EXP-054 Qwen4 Dense Wall
    p.append(f'  <rect x="494" y="88" width="434" height="365" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="514" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">EXP-050 · Qwen4 GDN Error-Feedback (4,096 Steps)</text>')
    p.append(f'  <text x="514" y="135" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Early-memory associative recall (24 keys / 256-way retrieval)</text>')

    gdn_rows = [
        ("Naive INT6 (no EF)", 38.0, "38% early · 79% all", CORAL),
        ("Naive INT8 (no EF)", 62.0, "62% early · 88% all", AMBER),
        ("EXP-050 EF-INT6", 100.0, "100% · 3.4x < BF16 L2", EMERALD),
        ("EXP-050 EF-INT8", 100.0, "100% · 14.7x < Naive", CYAN),
    ]
    for i, (lbl, pct, note, col) in enumerate(gdn_rows):
        y = 152 + i * 38
        p.append(f'  <text x="514" y="{y+16}" font-family="{FONT}" font-size="11.8" font-weight="600" fill="{TEXT}">{escape(lbl)}</text>')
        p.append(f'  <rect x="642" y="{y+4}" width="150" height="16" rx="4" fill="#0f172a"/>')
        p.append(f'  <rect x="642" y="{y+4}" width="{(pct/100.0)*150:.1f}" height="16" rx="4" fill="{col}"/>')
        p.append(f'  <text x="908" y="{y+16}" text-anchor="end" font-family="{MONO}" font-size="10.8" font-weight="700" fill="{col}">{escape(note)}</text>')

    # Bottom right cards: EXP-054, EXP-044/046, Honest Kills
    mini_cards = [
        ("WIN", EMERALD, "EXP-054 · Qwen4-35B Dense-FP8 + down_proj", "Cuts 5.35 -> 3.24 GB/tok (1.65x) · +55-61% B=1 decode"),
        ("WIN", CYAN, "EXP-044/046/053 · Tail-8 + P+D Piggyback + 1M Idx", "L40-47 @ 3bpw (+1.7% lat) · +0.84E decode · 52x 1M KV cut"),
        ("KILL", CORAL, "EXP-043/045 · Loop Self-Draft & 128 MB L2 Pin", "594B 1 pass = 12.8x L2 (4.4% hit) · MoE union kills WFD"),
    ]
    for i, (badge, col, title, sub) in enumerate(mini_cards):
        y = 310 + i * 44
        bg = "#064e3b" if badge == "WIN" else "#450a0a"
        p.append(f'  <rect x="514" y="{y}" width="394" height="38" rx="7" fill="#0f172a" stroke="{col}" stroke-opacity="0.35"/>')
        p.append(f'  <rect x="522" y="{y+9}" width="40" height="20" rx="5" fill="{bg}" stroke="{col}" stroke-opacity="0.6"/>')
        p.append(f'  <text x="542" y="{y+23}" text-anchor="middle" font-family="{MONO}" font-size="10.5" font-weight="800" fill="{col}">{badge}</text>')
        p.append(f'  <text x="572" y="{y+16}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{TEXT}">{escape(title)}</text>')
        p.append(f'  <text x="572" y="{y+31}" font-family="{FONT}" font-size="10.2" fill="{MUTED}">{escape(sub)}</text>')

    p.append(f'  <text x="32" y="476" font-family="{FONT}" font-size="11.5" fill="{DIM}">Repro: scripts/physics/wave5_unified_physics.py &amp; wave5_cpu_simulations.py · Raw log: results/wave5_physics_and_sims.txt</text>')
    return svg_wrap(w, h, "\n".join(p))


def make_chart_6_overnight_breakthroughs() -> str:
    """Waves 7-9 Breakthroughs: Honest Stacked Kernel Climb + Native INT8 GDN Discovery + H-Mend & CortexScrub."""
    w, h = 960, 505
    p = []
    p.append(f'  <text x="32" y="42" font-family="{FONT}" font-size="22" font-weight="800" fill="{TEXT}">Waves 7-9 Breakthroughs: Kernel Stack, Native INT8 GDN &amp; H-Mend</text>')
    p.append(f'  <text x="32" y="65" font-family="{FONT}" font-size="13" fill="{MUTED}">Red-team re-anchored to live 2x RTX PRO 6000 (300 W) + 4,096-step hardware-legal GDN &amp; WHT128 simulations</text>')
    p.append(pill(716, 22, 212, "68 EXPS AUDITED · 5 PROTOTYPES", EMERALD, "#064e3b"))

    # Left Panel: Honest Re-Anchored Live server1 Stacked Kernel Projections (EXP-059+060+062)
    p.append(f'  <rect x="32" y="88" width="444" height="372" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="52" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">EXP-059 + 060 + 062 · Bit-Exact Kernel Stack</text>')
    p.append(f'  <text x="52" y="135" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Re-anchored to live 594B Inkling-2-Small (before FSM/Router Trim)</text>')

    k_rows = [
        ("1x Sampled (B=1)", 146.8, 182.8, "+24.5%", 470.0, CYAN),
        ("1x Code (DSpark-5)", 234.6, 280.8, "+19.7%", 470.0, EMERALD),
        ("2x Code (DSpark-5)", 347.5, 411.7, "+18.5%", 470.0, EMERALD),
        ("3x Code (DSpark-5)", 381.2, 440.8, "+15.6%", 470.0, VIOLET),
    ]
    for i, (lbl, base_v, new_v, gain, max_v, col) in enumerate(k_rows):
        y = 154 + i * 54
        p.append(f'  <text x="52" y="{y+13}" font-family="{FONT}" font-size="12" font-weight="600" fill="{TEXT}">{escape(lbl)}</text>')
        p.append(f'  <text x="456" y="{y+13}" text-anchor="end" font-family="{MONO}" font-size="11.8" font-weight="800" fill="{col}">{base_v:.1f} -&gt; {new_v:.1f} ({gain})</text>')
        p.append(f'  <rect x="52" y="{y+20}" width="404" height="20" rx="5" fill="#0f172a"/>')
        wb = (base_v / max_v) * 404
        wn = (new_v / max_v) * 404
        p.append(f'  <rect x="52" y="{y+22}" width="{wb:.1f}" height="6" rx="3" fill="#475569"/>')
        p.append(f'  <rect x="52" y="{y+30}" width="{wn:.1f}" height="8" rx="3" fill="{col}"/>')

    # Bottom left: H-Mend Tail-8 + CortexScrub highlights
    p.append(f'  <rect x="52" y="376" width="404" height="70" rx="8" fill="#0f172a" stroke="{CYAN}" stroke-opacity="0.4"/>')
    p.append(f'  <text x="64" y="396" font-family="{FONT}" font-size="12" font-weight="700" fill="{CYAN}">EXP-063 H-Mend Tail-8 (L40-47, 0.26 GiB/GPU)</text>')
    p.append(f'  <text x="64" y="414" font-family="{FONT}" font-size="11" fill="{TEXT}">+50.7% ID / +37.8% OOD MSE under WHT128 (vs 15.5% unweighted SVD)</text>')
    p.append(f'  <text x="64" y="432" font-family="{FONT}" font-size="10.8" fill="{MUTED}">EXP-065 CortexScrub: 40 MiB SWA-1024 DDR5 fix (500/500 exact, 0.00 diff)</text>')

    # Right Panel: Hardware-Legal 4,096-Step GDN State Compression Breakthrough
    p.append(f'  <rect x="494" y="88" width="434" height="372" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="514" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">EXP-061 · Qwen4 GDN 4,096-Step State Sweep</text>')
    p.append(f'  <text x="514" y="135" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Lower Rel L2 = better · 520 KB/L = 1.97x smaller than BF16 (1,024 KB)</text>')

    gdn_pols = [
        ("FP8 E4M3 (520 KB)", 0.4746, "75% early · dead-zone", CORAL),
        ("SR-INT6 (392 KB)", 0.4466, "0% early · SDE kill", CORAL),
        ("1D-EF INT6 (400 KB)", 0.1595, "12% early · CLT kill", AMBER),
        ("BF16 Ref (1,024 KB)", 0.0832, "100% recall · 1.00x", BLUE),
        ("Chunk K=6 INT8 (520 KB)", 0.0402, "100% · 2.07x < BF16!", EMERALD),
        ("4b-EF INT6 (648 KB)", 0.0365, "100% · 2.28x < BF16!", CYAN),
    ]
    for i, (lbl, err, note, col) in enumerate(gdn_pols):
        y = 152 + i * 38
        p.append(f'  <text x="514" y="{y+16}" font-family="{FONT}" font-size="11.2" font-weight="600" fill="{TEXT}">{escape(lbl)}</text>')
        p.append(f'  <rect x="668" y="{y+4}" width="110" height="16" rx="4" fill="#0f172a"/>')
        bw = min(110.0, (err / 0.50) * 110.0)
        p.append(f'  <rect x="668" y="{y+4}" width="{bw:.1f}" height="16" rx="4" fill="{col}"/>')
        p.append(f'  <text x="908" y="{y+16}" text-anchor="end" font-family="{MONO}" font-size="10.4" font-weight="700" fill="{col}">{err:.3f} · {escape(note)}</text>')

    # Bottom right cards: EXP-058, EXP-055, EXP-057 kill
    r_cards = [
        ("WIN", EMERALD, "EXP-058 Dual-Rig", "1.85x agent speed · +9.6 pp pass@1"),
        ("WIN", CYAN, "EXP-055 FSM Pruner", "500/500 exact · +65% JSON / +25.6% mix"),
        ("KILL", CORAL, "EXP-057 down_proj", "5-wall kill · EXL3 WHT128 & p^16 dead"),
    ]
    for i, (badge, col, title, sub) in enumerate(r_cards):
        y = 382 + i * 24
        # compact 3-row strip inside 382..454? Better height: 22px each -> wait 382+72=454 fits inside 88+372=460!
        bg = "#064e3b" if badge == "WIN" else "#450a0a"
        p.append(f'  <rect x="514" y="{y}" width="394" height="21" rx="5" fill="#0f172a" stroke="{col}" stroke-opacity="0.3"/>')
        p.append(f'  <text x="524" y="{y+14}" font-family="{MONO}" font-size="10" font-weight="800" fill="{col}">{badge}</text>')
        p.append(f'  <text x="560" y="{y+14}" font-family="{FONT}" font-size="10.5" font-weight="700" fill="{TEXT}">{escape(title)}:</text>')
        p.append(f'  <text x="902" y="{y+14}" text-anchor="end" font-family="{FONT}" font-size="9.8" fill="{MUTED}">{escape(sub)}</text>')

    p.append(f'  <text x="32" y="486" font-family="{FONT}" font-size="11.5" fill="{DIM}">Repro: scripts/physics/wave7_8_simulations.py + scripts/exp055/058/065_*.py · PR Blueprints: recipes/pr-blueprints-and-master-roadmap.md</text>')
    return svg_wrap(w, h, "\n".join(p))


def main() -> None:
    docs_assets = OUT.parent / "docs" / "assets"
    docs_assets.mkdir(parents=True, exist_ok=True)
    charts = {
        "chart_01_speed_climb.svg": make_chart_1_speed_climb(),
        "chart_02_residual_exl3_topk.svg": make_chart_2_residual_exl3(),
        "chart_03_coding_and_silicon.svg": make_chart_3_coding_and_pruning(),
        "chart_04_honest_kills.svg": make_chart_4_honest_kills(),
        "chart_05_wave5_frontiers.svg": make_chart_5_wave5_frontiers(),
        "chart_06_overnight_breakthroughs.svg": make_chart_6_overnight_breakthroughs(),
    }
    for name, content in charts.items():
        path = OUT / name
        path.write_text(content, encoding="utf-8")
        (docs_assets / name).write_text(content, encoding="utf-8")
        print(f"Wrote {path.name} ({path.stat().st_size:,} B) + docs/assets/")


if __name__ == "__main__":
    main()
