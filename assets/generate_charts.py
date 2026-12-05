#!/usr/bin/env python3
"""Generate 4 crisp dark-mode SVG charts for ZReich/local-ai-lab README & X posts."""
from __future__ import annotations
import json
from pathlib import Path
from html import escape

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DOCS_ASSETS = ROOT / "docs" / "assets"
PAL = json.loads((ROOT / "docs" / "data" / "palette.json").read_text(encoding="utf-8"))

FONT = PAL["font_sans"]
MONO = PAL["font_mono"]

BG = PAL["bg"]
CARD = PAL["bg_card"]
BORDER = PAL["border"]
TEXT = PAL["text"]
MUTED = PAL["text_dim"]
DIM = PAL["text_muted"]
EMERALD = PAL["win"]
CYAN = PAL["neutral_hi"]
VIOLET = PAL["neutral_hi"]
BLUE = PAL["neutral_mid"]
AMBER = PAL["neutral_hi"]
CORAL = PAL["kill"]
SLATE = PAL["neutral_lo"]


def svg_wrap(w: int, h: int, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{BG}"/>
      <stop offset="100%" stop-color="{PAL['bg_elev']}"/>
    </linearGradient>
    <linearGradient id="emeraldGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#1fb683"/>
      <stop offset="100%" stop-color="{EMERALD}"/>
    </linearGradient>
    <linearGradient id="cyanGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#94a3b8"/>
      <stop offset="100%" stop-color="{CYAN}"/>
    </linearGradient>
    <linearGradient id="violetGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#94a3b8"/>
      <stop offset="100%" stop-color="{VIOLET}"/>
    </linearGradient>
    <linearGradient id="coralGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#c0555e"/>
      <stop offset="100%" stop-color="{CORAL}"/>
    </linearGradient>
    <linearGradient id="amberGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#94a3b8"/>
      <stop offset="100%" stop-color="{AMBER}"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="url(#bgGrad)" stroke="{BORDER}" stroke-width="1"/>
{body}
</svg>
"""


def pill(x: int, y: int, w: int, text: str, fg: str, bg: str) -> str:
    return (
        f'  <rect x="{x}" y="{y}" width="{w}" height="24" rx="4" fill="{bg}" stroke="{fg}" stroke-opacity="0.45"/>\n'
        f'  <text x="{x + w/2:.1f}" y="{y + 16}" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="700" fill="{fg}">{escape(text)}</text>\n'
    )


def make_chart_1_speed_climb() -> str:
    """594B Inkling-2-Small Speed Climb: 2x RTX PRO 6000 (0001-0098) vs 2x DGX Spark (spark-r9)."""
    w, h = 960, 510
    p = []
    # Header
    p.append(f'  <text x="32" y="42" font-family="{FONT}" font-size="21" font-weight="800" fill="{TEXT}">594B Inkling-2-Small Speed Climb: Patches 0086-0099 Live</text>')
    p.append(f'  <text x="32" y="65" font-family="{FONT}" font-size="12.5" fill="{MUTED}">Live 2x RTX PRO 6000 (300 W/GPU, 1M KV, 0098 DIFF-MIRROR) vs 2x DGX Spark (spark-r9, 512K KV, 0099 NK128)</text>')
    p.append(pill(694, 22, 234, "368.8 GEO_ALL · 372.5 DIFF_ZIG", EMERALD, PAL["win_bg"]))

    # Top KPI strip
    kpis = [
        ("Agentic GEO_ALL (P0098)", "368.8 tok/s", "+9.66% A-B-B-A · diff_zig 372.5", EMERALD),
        ("1x JSON / 3x Code", "545 / 414.6", "+51% JSON · +46.5% C3 (Bit-Exact)", EMERALD),
        ("Prefill & 1M Context", "9,335 PF16k", "9,724 PF32k · 170k/205k PASS", TEXT),
        ("2x DGX Spark (spark-r9)", "105.2 pk C3", "109.4 JSON · 2,673 PF16k · 512K", TEXT),
    ]
    for i, (lbl, val, sub, col) in enumerate(kpis):
        x = 32 + i * 228
        p.append(f'  <rect x="{x}" y="84" width="214" height="76" rx="8" fill="{CARD}" stroke="{BORDER}"/>')
        p.append(f'  <rect x="{x}" y="84" width="214" height="2" rx="1" fill="{col}"/>')
        p.append(f'  <text x="{x+14}" y="106" font-family="{FONT}" font-size="11" font-weight="600" fill="{MUTED}">{escape(lbl)}</text>')
        p.append(f'  <text x="{x+14}" y="131" font-family="{MONO}" font-size="18" font-weight="800" fill="{col}">{escape(val)}</text>')
        p.append(f'  <text x="{x+14}" y="149" font-family="{FONT}" font-size="10.2" fill="{DIM}">{escape(sub)}</text>')

    # Legend
    p.append(f'  <rect x="32" y="182" width="12" height="12" rx="2" fill="{SLATE}"/>')
    p.append(f'  <text x="50" y="192" font-family="{FONT}" font-size="12" fill="{MUTED}">2x DGX Spark (spark-r9, 512K: 109.4 JSON / 105.2 pk C3)</text>')
    p.append(f'  <rect x="386" y="182" width="12" height="12" rx="2" fill="{BLUE}"/>')
    p.append(f'  <text x="404" y="192" font-family="{FONT}" font-size="12" fill="{MUTED}">2x PRO 6000 Baseline</text>')
    p.append(f'  <rect x="548" y="182" width="12" height="12" rx="2" fill="{EMERALD}"/>')
    p.append(f'  <text x="566" y="192" font-family="{FONT}" font-size="12" fill="{TEXT}" font-weight="600">2x RTX PRO 6000 Live (Patches 0001-0098)</text>')

    # Horizontal grouped bar chart
    rows = [
        ("1x JSON Tools (P0094)", 109.4, 360.0, 545.0, "+51%"),
        ("3x Code Batch (P0091+95)", 105.2, 283.1, 414.6, "+47%"),
        ("diff_patch Zig (P0098)", 97.0, 227.9, 372.5, "+64%"),
        ("Agentic GEO_ALL (P0098)", 97.0, 295.0, 368.8, "+25%"),
        ("diff_patch Avg (P0098)", 97.0, 225.8, 338.0, "+50%"),
        ("Decode Geomean (DEC)", 72.7, 204.1, 267.1, "+31%"),
    ]
    max_v = 590.0
    x0 = 186
    bar_w = 614
    for idx, (label, spk, base, curr, gain) in enumerate(rows):
        y = 212 + idx * 45
        p.append(f'  <text x="{x0 - 14}" y="{y + 22}" text-anchor="end" font-family="{FONT}" font-size="12.2" font-weight="600" fill="{TEXT}">{escape(label)}</text>')
        p.append(f'  <rect x="{x0}" y="{y+3}" width="{bar_w}" height="32" rx="4" fill="{PAL["bg_elev"]}" stroke="{BORDER}" stroke-width="0.7"/>')
        w_spk = (spk / max_v) * bar_w
        w_base = (base / max_v) * bar_w
        w_curr = (curr / max_v) * bar_w
        p.append(f'  <rect x="{x0}" y="{y+5}" width="{w_spk:.1f}" height="7" rx="2" fill="{SLATE}"/>')
        p.append(f'  <rect x="{x0}" y="{y+14}" width="{w_base:.1f}" height="8" rx="2" fill="{BLUE}"/>')
        p.append(f'  <rect x="{x0}" y="{y+24}" width="{w_curr:.1f}" height="9" rx="4" fill="url(#emeraldGrad)"/>')
        p.append(f'  <text x="{x0 + w_curr + 8:.1f}" y="{y + 32}" font-family="{MONO}" font-size="11.8" font-weight="700" fill="{EMERALD}">{curr:.1f}</text>')
        p.append(f'  <text x="{x0 + bar_w + 14}" y="{y + 24}" font-family="{MONO}" font-size="12" font-weight="700" fill="{CYAN}">{gain} vs base</text>')

    p.append(f'  <text x="32" y="494" font-family="{FONT}" font-size="11" fill="{DIM}">github.com/ZReich/local-ai-lab · Patches 0091 (EXP-030) + 0094 (EXP-031, 9/9 SHA256 exact) + 0095-v2 (2.25b KV, PF32k 8,660) live on both rigs</text>')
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
    """Real Blackwell sm_120 Silicon & Inkling-2-Mini GPU Kill-Tests (EXP-061, 059, 046, 063, 042-Norm, 038)."""
    w, h = 960, 505
    p = []
    p.append(f'  <text x="32" y="42" font-family="{FONT}" font-size="22" font-weight="800" fill="{TEXT}">Real Blackwell sm_120 GPU Proofs: GDN INT8, Fused AttnRes &amp; H-Mend</text>')
    p.append(f'  <text x="32" y="65" font-family="{FONT}" font-size="13" fill="{MUTED}">Measured directly on 2x RTX PRO 6000 (300 W) Triton kernels &amp; real Inkling-2-Mini BF16 weights (5 wins, 1 kill)</text>')
    p.append(pill(724, 22, 204, "MEASURED ON REAL sm_120", EMERALD, "#064e3b"))

    # Left Panel: EXP-061 Real Cold-L2 30L Triton GDN Decode on RTX PRO 6000
    p.append(f'  <rect x="32" y="88" width="444" height="372" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="52" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">EXP-061 · 30L Cold-L2 GDN Decode (Real sm_120)</text>')
    p.append(f'  <text x="52" y="135" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Qwen4-35B 30 GDN layers · Native INT8 hits 1,456 GB/s (98.3% peak)</text>')

    gdn_bench = [
        ("B=16 (480 vs 244 MB)", 0.651, 0.366, "1.78x", 2.8, CYAN),
        ("B=32 (960 vs 488 MB)", 1.336, 0.708, "1.89x", 2.8, EMERALD),
        ("B=64 (1,920 vs 975 MB)", 2.713, 1.405, "1.93x", 2.8, EMERALD),
    ]
    for i, (lbl, bf16_ms, int8_ms, spd, max_ms, col) in enumerate(gdn_bench):
        y = 156 + i * 64
        p.append(f'  <text x="52" y="{y+14}" font-family="{FONT}" font-size="12" font-weight="600" fill="{TEXT}">{escape(lbl)}</text>')
        p.append(f'  <text x="456" y="{y+14}" text-anchor="end" font-family="{MONO}" font-size="11.8" font-weight="800" fill="{col}">{bf16_ms:.2f} -&gt; {int8_ms:.2f} ms ({spd})</text>')
        p.append(f'  <rect x="52" y="{y+22}" width="404" height="24" rx="5" fill="#0f172a"/>')
        wb = (bf16_ms / max_ms) * 404
        wi = (int8_ms / max_ms) * 404
        p.append(f'  <rect x="52" y="{y+24}" width="{wb:.1f}" height="8" rx="3" fill="#475569"/>')
        p.append(f'  <rect x="52" y="{y+34}" width="{wi:.1f}" height="9" rx="3" fill="{col}"/>')

    p.append(f'  <rect x="52" y="352" width="404" height="94" rx="8" fill="#0f172a" stroke="{CYAN}" stroke-opacity="0.4"/>')
    p.append(f'  <text x="64" y="373" font-family="{FONT}" font-size="12" font-weight="700" fill="{CYAN}">Hardware Proof: sm_120 max_smem_optin = 101,376 B</text>')
    p.append(f'  <text x="64" y="391" font-family="{FONT}" font-size="11" fill="{TEXT}">Hopper FLA (147 KiB) = OOR CRASH · EXP-061a (80 KiB) = LEGAL</text>')
    p.append(f'  <text x="64" y="410" font-family="{FONT}" font-size="11" fill="{EMERALD}">Chunk K=6 Native INT8: 100% 4k recall · 2.07x lower error than BF16</text>')
    p.append(f'  <text x="64" y="429" font-family="{FONT}" font-size="10.8" fill="{MUTED}">EXP-059 Fused AttnRes+PreNorm: 61.7 -&gt; 5.9 us (10.4x, diff=0.00000)</text>')

    # Right Panel: Real Inkling-2-Mini BF16 & sm_120 GPU Verdicts
    p.append(f'  <rect x="494" y="88" width="434" height="372" rx="12" fill="{CARD}" stroke="{BORDER}"/>')
    p.append(f'  <text x="514" y="116" font-family="{FONT}" font-size="15" font-weight="700" fill="{TEXT}">Real Inkling-2-Mini &amp; sm_120 GPU Verdicts</text>')
    p.append(f'  <text x="514" y="135" font-family="{FONT}" font-size="11.5" fill="{MUTED}">Every test executed on real weights &amp; real Blackwell silicon</text>')

    verdicts = [
        ("PASS", EMERALD, "EXP-042-Norm · ||x||_2 MoE Prefill Skip", "40% skip KL 0.0207 -> 0.0063 (-70%, 99.3% top1, beats oracle!)"),
        ("PASS", EMERALD, "EXP-063 · H-Mend Tail-6 FP8 r=16 (WHT128)", "KL -21.5% vs 2b Base, -14.8% vs Unweighted SVD (2.6x stronger)"),
        ("PASS", CYAN, "EXP-059 · Triton Fused AttnRes + PreNorm", "10.1x-10.4x faster (61.8 -> 5.9 us, 0.00000 diff, 8.4 us P2P)"),
        ("PASS", CYAN, "EXP-046 · c=128+1 MoE Weight Piggyback", "+0 extra experts (267/267) · 73.8%-76.9% decode hidden in PF"),
        ("KILL", CORAL, "EXP-038 · SLOT Test-Time Prompt Delta", "Only -0.0042 nats (4/6 regressed), 11.1 ms vs 0.09 ms claim"),
    ]
    for i, (badge, col, title, sub) in enumerate(verdicts):
        y = 152 + i * 60
        bg = "#064e3b" if badge == "PASS" else "#450a0a"
        p.append(f'  <rect x="514" y="{y}" width="394" height="51" rx="8" fill="#0f172a" stroke="{col}" stroke-opacity="0.35"/>')
        p.append(f'  <rect x="524" y="{y+14}" width="46" height="22" rx="6" fill="{bg}" stroke="{col}" stroke-opacity="0.6"/>')
        p.append(f'  <text x="547" y="{y+29}" text-anchor="middle" font-family="{MONO}" font-size="10.8" font-weight="800" fill="{col}">{badge}</text>')
        p.append(f'  <text x="580" y="{y+22}" font-family="{FONT}" font-size="12" font-weight="700" fill="{TEXT}">{escape(title)}</text>')
        p.append(f'  <text x="580" y="{y+40}" font-family="{FONT}" font-size="10.3" fill="{MUTED}">{escape(sub)}</text>')

    p.append(f'  <text x="32" y="486" font-family="{FONT}" font-size="11.5" fill="{DIM}">Raw logs: results/exp061_059_046_sm120_silicon.log &amp; results/exp063_038_042_inkling2_mini.log · github.com/ZReich/local-ai-lab</text>')
    return svg_wrap(w, h, "\n".join(p))


def main() -> None:
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    charts = {
        "chart_01_speed_climb.svg": make_chart_1_speed_climb(),
        "chart_02_residual_exl3_topk.svg": make_chart_2_residual_exl3(),
        "chart_03_coding_and_silicon.svg": make_chart_3_coding_and_pruning(),
        "chart_04_honest_kills.svg": make_chart_4_honest_kills(),
        "chart_05_wave5_frontiers.svg": make_chart_5_wave5_frontiers(),
        "chart_06_overnight_breakthroughs.svg": make_chart_6_overnight_breakthroughs(),
    }
    for name, content in charts.items():
        path = DOCS_ASSETS / name
        path.write_text(content, encoding="utf-8")
        print(f"Wrote docs/assets/{path.name} ({path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
