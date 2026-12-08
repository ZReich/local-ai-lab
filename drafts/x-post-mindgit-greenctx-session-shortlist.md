# Plain-English X Post Drafts (Attach Both Charts!)

**Attach these two Retina charts from `assets/`:**
1. `assets/mindgit-how-it-works-and-594b-vs-35b.png` (Hero explainer + 35B vs 594B Before/After bars)
2. `assets/mindgit-breakeven-and-draft-shortlist.png` (594B break-even physics curve + 15× smaller lossless draft head)

---

## Option A — Single Crystal-Clear Long-Form X Post (Recommended)

Inspired by @superalesha's awesome RTX 3090 work (carving out isolated GPU cores as a watchdog + instant KV rollback), we built and tested two real ideas on our Blackwell RTX PRO 6000s — on BOTH a **35B model** and a massive **594B model** — with zero cherry-picking.

Here's what actually worked, what surprised us, and what we honestly killed 👇

**1. "Ask Half the Experts, Hit Undo Only on Close Calls" (Mind-Git + 8 Isolated GPU Cores)**
Big Mixture-of-Experts models ask 8 internal "specialists" to vote on every single word — even obvious ones like `"the"` or `"return"`.

So we split each Blackwell GPU (188 cores) into **180 main cores + 8 hardware-isolated watchdog cores**:
• On easy words, only ask **4 of the 8 specialists**
• The 8 isolated watchdog cores check if the winning word beat #2 clearly
• If it's a close call, hit **undo in < 5 microseconds** and re-run all 8 specialists for the exact answer

**The wild hardware win:**
Splitting BOTH GPUs into `180 + 8` isolated cores and checking confidence across 200,000 vocab words on every single token added **0.00 ms of overhead** (`87.6 tok/s` with the watchdog on vs `87.5 tok/s` off on 594B!).

**The honest surprise when we tested it LIVE on 594B `Inkling-2-Small` (2× RTX PRO 6000):**
We expected cutting experts in half on a 594B (32B-active) model to save 25–35%. **Real silicon proved us wrong:**
• **35B Qwen4 (1× PRO 6000):** Exact 8 experts = `138.3 tok/s` → 4 experts ceiling = `149.1` (`+7.8%`) → Mind-Git (`5.1%` undos) = **`141.3 tok/s` (`+2.2%` net win!)**
• **594B Inkling-2-Small (2× PRO 6000, 2.15-bit EXL3):** Exact 8 experts = `82.9 tok/s` → 4 experts + live 8-SM watchdog = **`87.6 tok/s` (`+5.7%`)** → Mind-Git (`7.6%` undos) = `80.8 tok/s` (`-2.5%`, `5/5` quality)

**Why?** At 2.15-bit EXL3 across 3.25 TB/s of dual-Blackwell memory bandwidth, the routed experts are already compressed ~8× — so cutting them in half only saves **0.63 ms** out of a 12.06 ms word! If you re-run the *entire* model on more than **5.4%** of words, you spend more time replaying than you saved.

Every single measured point on 594B matched the exact math (`11.41 + p × 12.06 ms`) to within **0.04 ms** (see Chart 2!).

**The clear next unlock:** Don't re-run all 48 attention layers on an undo — run **only the 4 missing experts** (~18× cheaper undo!), or run this on tighter-bandwidth hardware like DGX Spark where experts dominate step time.

**2. Shrinking the Speculative Draft Head 15× — 100% Lossless**
Speculative decoding uses a tiny drafter to guess words ahead, but scoring all 248,000 vocab words every draft step is expensive.

Building on SSHdotCodes' `V65K` shortlist, we made the drafter's "pocket dictionary" configurable down to **32K (`36 MB`)** and **16K (`18 MB`)** with a **4× larger live session memory (`2,048` words from your current prompt)**. Because the full 248K model still checks every word, output is **5/5 bit-exact lossless**:
• Full 248K head (`275 MB`): `348.3` med / `388.6` peak tok/s
• Stock 65K (`72 MB`): **`355.0` med / `411.8` peak** (best on PRO 6000's 128 MB L2)
• New 32K + 2K session ring (`36 MB`): **`348.4` med / `402.6` peak** (half the VRAM, 4× session memory)
• New 16K + 2K session ring (`18 MB`): `341.0` med / `397.3` peak (**fits 100% inside DGX Spark's 24 MB L2 cache!**)

**3. Two Ideas We Honestly Killed:**
• **Raw GPU assembly (SASS) mutation on EXL3 decode:** We disassembled 230 Blackwell kernels — EXL3 decode is already tightly scheduled. *(Bonus find: Inkling-2-Small's attention kernel is hitting the 255-register wall — better fixed in CUDA source!)*
• **Manual GPU clock locking (`nvidia-smi -lgc`):** `+0.6%` noise. Blackwell's built-in boost already nails it.

All 3 TensorFold patches (`0101`, `0102`, `0103`), raw JSON benchmark receipts, charts, and full write-up are now **public** in our lab repo:
https://github.com/ZReich/local-ai-lab

Huge shoutout to @superalesha (`github.com/alesha-pro`) for inspiring this whole sprint!

---

## Option B — Super Punchy 4-Post Thread (Attach Chart 1 to Post 1, Chart 2 to Post 3)

**1/4** *(Attach Chart 1: `mindgit-how-it-works-and-594b-vs-35b.png`)*
Inspired by @superalesha's RTX 3090 GPU-partitioning + instant KV-rollback work, we built a real **"Ask Half the Experts, Hit Undo on Close Calls"** engine in TensorFold and tested it LIVE on BOTH a **35B model** and a **594B model** on Blackwell RTX PRO 6000s.

Here's the honest breakdown — including the surprising hardware law we uncovered on 594B 🧵👇

**2/4**
How it works in 10 seconds:
• Split each 188-core Blackwell GPU into **180 main cores + 8 hardware-isolated watchdog cores**
• Ask only **4 of 8 MoE experts** first
• The 8 watchdog cores check confidence on every word (did #1 clearly beat #2?)
• Easy word? Keep going. Close call? **Rewind memory in < 5 µs** and re-run all 8 experts.

Live on **594B Inkling-2-Small** (`2× PRO 6000`): running the live `180 + 8` watchdog across 200,000 vocab words added **0.00 ms overhead** (`87.6 tok/s` on vs `87.5 tok/s` off)!

**3/4** *(Attach Chart 2: `mindgit-breakeven-and-draft-shortlist.png`)*
The honest 594B surprise:
We expected 594B (32B active) to save 25–35% from halving experts. Real silicon said **5.5%** (`82.9 → 87.6 tok/s`), because 2.15-bit EXL3 already squashed experts ~8×!

So full-model undo breaks even at **5.4% rollbacks** on 594B (`7.5%` on 35B, where `5.1%` undos gave a **`+2.2%` net win**).
Every single measured point matched `11.41 + p × 12.06 ms` to **0.04 ms**!

Next unlock: replay **only the 4 missing experts** instead of all 48 attention layers (~18× cheaper undo).

**4/4**
We also shipped a **100% lossless 16K/32K session-adaptive draft shortlist** (18 MB `V16K + 2K session ring` fits 100% inside DGX Spark's 24 MB L2 cache, `5/5` bit-exact!), and killed two dead ends (EXL3 SASS mutation & manual clock locking).

All 3 patches (`0101`–`0103`), raw JSON receipts, and full write-up are public now:
https://github.com/ZReich/local-ai-lab

Huge credit to @superalesha (`github.com/alesha-pro`)!
