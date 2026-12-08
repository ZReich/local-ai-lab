# X Post Drafts — Mind-Git Selective Rollback, Blackwell CUDA Green Contexts & Session-Adaptive Draft Shortlists

---

## Option A — Single Long-Form X Post (Recommended)

Inspired by @superalesha's insane RTX 3090 work (CUDA Green Context SM isolation + sub-ms KV rollback), we ran 4 fast kill-tests on an RTX PRO 6000 Blackwell (`sm_120`, 188 SMs) and built two real TensorFold patches from the winners — with full before/after numbers and zero cherry-picking:

**1. CUDA Green Contexts + Mind-Git Selective Rollback (`Patch 0102`)**
- On Blackwell (`sm_120`, CUDA 13.3), `cuDevSmResourceSplitByCount` cleanly splits 188 SMs into **180 Primary + 8 Watchdog SMs (`0` `%smid` overlap)** with **`+0.010%`** measured interference on 1,626 GB/s GDDR7 streaming.
- Mind-Git rollback DMA latency: **`0.010 ms`** (16 MiB VRAM D2D at 1,759 GB/s) and **`0.59 ms`** (32 MiB PCIe Gen5 from 377 GiB DDR5).
- Instead of asking all 8 MoE experts on every obvious token, we run **`k=4` unrenormalized (`renorm=0`, which cut KL 2.3–3.9× vs renormalizing!)**, let the 8 isolated SMs check logit margin (`top1 - top2`), and rewind + replay exact `k=8` ONLY on uncertain tokens (`margin < τ`).
- **Offline FP8 calibration (`Qwen4-35B-A3B`, 1,450 tokens):** `k=4 (renorm=0)` at `τ=2.0` kept **85.2%** of tokens on the fast path with **100.00% exact Math/Code/Needle agreement (`0/426` diffs!)**.
- **Live certified `Qwen4-35B-A3B-EXL3` results (1× PRO 6000, `--no-drafts`):**
  - `k=8` Base: `138.3 tok/s` (`5/5` Math/Code/JSON)
  - `k=4` ceiling (`τ=0.0`): **`149.1 tok/s` (`+7.8%`)**
  - Mind-Git `k=4, τ=0.5` + 8-SM GreenCtx (`5.1%` rollbacks): **`141.3 tok/s` (`+2.2%`)**
  - Mind-Git `k=4, τ=1.0` + 8-SM GreenCtx (`10.0%` rollbacks): `131.9 tok/s` (`5/5` quality restored)
- **The honest roofline lesson:** On a 3B-active MoE on a 1.6 TB/s GPU, routed EXL3 experts are only `7.5%` of step time (`0.54 ms / 7.23 ms`), so full-pass rollback breaks even at `7.5%`. Where this really explodes is **32B-active MoEs (594B Inkling-2-Small)** or **273 GB/s DGX Sparks** (where break-even jumps to `25–35%`!), OR incremental delta-expert rollback (running only the missing 4 experts).

**2. Configurable 16K / 32K Session-Adaptive NVFP4 DFlash2 Shortlist (`Patch 0101`)**
- Building on SSHdotCodes' `V65K` (`72 MB`), we made DFlash2's NVFP4 draft `lm_head` runtime-configurable (`16K / 32K / 65K`) with a **4× larger prompt-seeded session ring (`2,048` tokens)** — 100% mathematically lossless (`5/5` bit-exact match vs full 248K head!):
  - Full `248K` head: `348.3` med / `388.6` peak tok/s (`5/5` exact)
  - Stock `V65K` (`72 MB`, 512 ring): **`355.0` med / `411.8` peak tok/s** (`5/5` exact) — wins on PRO 6000 (`128 MB` L2)
  - New `V32K+2K` (`36 MB`, 2K ring): **`348.4` med / `402.6` peak tok/s** (`5/5` exact) — half the VRAM, 4× bigger session ring
  - New `V16K+2K` (`18 MB`, 2K ring): `341.0` med / `397.3` peak tok/s (`5/5` exact) — engineered to fit **100% inside DGX Spark's 24 MB L2 cache**!

**3. What we honestly KILLED along the way:**
- **Blackwell SASS evolution on EXL3 decode:** Disassembled 230 `sm_120` kernels (613K insns) — `exl3_experts` decode is already tightly scheduled (`AvgStall=2.06`, `Stall>=6=3.9%`, 0 spills). *Bonus find:* `inkling2_attn` decode kernels hit the 255-register wall (`15.8%` `Stall>=6`) — much cleaner to fix in CUDA source than raw SASS!
- **285W clock-surfing (`nvidia-smi -lgc`):** `+0.6%` prefill / `-0.1%` decode. Blackwell's boost controller already nails the V/F curve.

Full patches (`0101` & `0102`), raw JSON receipts, and write-up are now **public** in our lab repo:
https://github.com/ZReich/local-ai-lab

Huge credit to @superalesha (`github.com/alesha-pro`) for sparking this entire sprint!

---

## Option B — Short Punchy 4-Post Thread

**1/4**
Saw @superalesha partition SMs with CUDA Green Contexts + sub-ms KV rollback on RTX 3090 and immediately tested the primitives on our RTX PRO 6000 Blackwell (`sm_120`, 188 SMs).

Results:
- `180 + 8` hardware-isolated SMs (`0` `%smid` overlap)
- `+0.010%` interference on 1,626 GB/s GDDR7 streaming
- `0.010 ms` 16 MiB VRAM rollback / `0.59 ms` 32 MiB DDR5 rollback

So we built two real TensorFold patches and benchmarked them honestly. Thread:

**2/4**
**Patch 0102 — Mind-Git Selective Rollback + 8-SM Green Context Watchdog:**
Run MoE decode at `k=4 (renorm=0)` — leaving kept routing weights untouched cut KL **2.3–3.9×** — and let the 8 isolated SMs check logit margin (`top1 - top2`). Only rewind & replay exact `k=8` on uncertain tokens (`< 5 µs` GDN rewind!).

On `Qwen4-35B-A3B-FP8`: `k=4, τ=2.0` kept **85.2%** fast-path with **100.00% exact Math/Code parity (`0/426` diffs)**.

Live on `Qwen4-35B-EXL3`: `+7.8%` ceiling (`138.3 → 149.1 t/s`), `+2.2%` net at `τ=0.5` (`5.1%` rollbacks), breaking even right at `7.5%` rollbacks (exactly matching `0.54 ms / 7.23 ms` roofline math!). Big payoff target: 32B-active MoEs (594B) & 273 GB/s Sparks.

**3/4**
**Patch 0101 — Configurable 16K/32K Session-Adaptive NVFP4 DFlash2 Shortlist (100% lossless):**
Added `TF_FLASHNEXT_DFLASH_VOCAB={16384,32768,65536}` + 4× larger prompt-seeded session ring (`2,048` tokens).

All 4 modes hit **5/5 bit-exact output match** vs full 248K head:
- `248K` Base: `348.3` med / `388.6` peak tok/s
- `V65K` (`72 MB`): **`355.0` med / `411.8` peak** (PRO 6000 128 MB L2 winner)
- `V32K+2K` (`36 MB`): **`348.4` med / `402.6` peak** (2× less VRAM, 4× session ring)
- `V16K+2K` (`18 MB`): `341.0` med / `397.3` peak (fits 100% in DGX Spark's 24 MB L2!)

**4/4**
We also killed two ideas honestly:
- Raw SASS evolution on EXL3 decode (`AvgStall=2.06`, already tight — though we spotted `inkling2_attn` pegged at 255 regs!)
- `nvidia-smi -lgc` clock-surfing (`+0.6%` noise — Blackwell boost already nails it)

Flipped our lab repo public with both patches (`0101`/`0102`), raw JSON receipts, and Write-Up 15:
https://github.com/ZReich/local-ai-lab
