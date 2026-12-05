# The 23-Idea Wild `Inkling-2-Small` Blitz (`EXP-073..EXP-096`): 13 Proven Real-GPU Wins & 10 Honest Kills

![23-Idea Wild Inkling-2-Small Blitz](../docs/assets/chart_08_wild24_inkling2_blitz.svg)

## The Short Version (Plain English)

We asked a simple question: after shipping 9 TensorFold patches (`0087..0096`) and running 72 experiments, how many **genuinely wild, untried ideas** are still left on the table for **`Inkling-2-Small`** on **`2x RTX PRO 6000` (`300 W`)** and **`2x DGX Sparks` (`273 GB/s` + `200 GbE RoCE v2`)**?

So we designed **24 brand-new ideas (`EXP-073..EXP-096`)** across four totally different angles — speculative decoding, `2.15 bpw` intelligence repair, `2x DGX Spark` networking/memory, and late-2026 arXiv moonshots — and threw **23 of them straight at real weights and real Blackwell silicon** (`2,114` live 594B output tokens + `Inkling-2-Mini` BF16 / `2b WHT128` + live `300 W` NVML telemetry).

**The scoreboard: 13 real wins, 10 brutally honest kills.**

Here are the headline winners you can actually build into `TensorFold` next:
- **Four 100% bit-exact speculative-decoding upgrades** tested on `2,114` real 594B coding/JSON tokens:
  - **`EXP-079 (BUCKSTOP)`**: Smart bucket-aware draft stopping hit **`+26.2%` (`sm_120`) / `+26.4%` (`sm_121`)** while keeping the exact same `5.29` accepted length.
  - **`EXP-081 (SPLICE-GATE)`**: Running a 1-pass drafter audit over `SAM16` copy spans caught **`88.8%` of early SAM16 rejections** with only **`1.4%` false vetoes**.
  - **`EXP-083 (PHOENIX-CACHE)`**: **`86.3%`** of live 594B draft rejections still held `>= 2` valid future tokens after an off-by-one insertion or substitution — salvaging them saves serial drafter steps on Sparks.
  - **`EXP-084 (TRUST-SPRINT)`**: **`37.1%`** of live 594B coding/JSON tokens cleared high-confidence sprints (`14.5` tok mean) with **`0.0%` rollbacks at `N >= 16`** even in pure **100% bit-exact** mode.
- **Two huge `2x DGX Spark` networking & 1M-context breakthroughs:**
  - **`EXP-085 (WHT32 RoCE All-Reduce — No-EF)`**: Exact 2-step Reduce-Scatter + All-Gather using `WHT32` + `Hybrid FP8-Attn / INT4-MoE` cut RoCE prefill wire **`2.51x`** (`-132 ms` per 4,096-tok chunk on Sparks!) while holding **`100.00%` Top-1** and **`100.0%` 2-hop Needle** (`KL = 0.0012`). *(Surprise: cross-layer Error-Feedback actually hurt `4.4x–46x`, so No-EF is simpler, faster, and `46x` cleaner!)*
  - **`EXP-086 (Head-Adaptive Global KV)`**: Global KV heads vary by **`111.1x`** in sensitivity. Shifting bits from diffuse heads to sensitive retrieval heads at **`1.688 bpw` average** (`-25%` smaller than `2.25b` -> unlocks **1M context on `2x DGX Sparks`**!) kept **`100.00%` Top-1** and scored **`1.39x` BETTER 2-hop Needle KL** than uniform `2.0 bpw`!
- **Three zero-retrellis `2.15 bpw` intelligence & routing wins:**
  - **`EXP-076 (SwiGLU-SURE)`**: Four fused instructions (`a *= a^2 / (a^2 + tau^2)`) inside SwiGLU cut `2b WHT128` KL **`-15.9%`** at **0% bandwidth cost** and **0 extra weights**.
  - **`EXP-074 (Spill-Budgeted Super-K)`**: Letting hard tokens expand to `k=12` (norm-preserving taper) while easy SWA tokens drop to `k=4` cut `2b` KL **`-14.2%`** at iso-speed (`k=8.27`), and even at **`k=7.42` (FASTER than flat `k=8`!)** still cut KL **`-5.6%`** and hit the highest Top-1 (`97.44%`).
  - **`EXP-077 (Causal Expert-Gravity)`**: A tiny 100% causal hysteresis nudge (`gamma = 0.15`, unbiased final weights) cut real unique experts **`-23.2%` (`U(4)`)** and **`-26.7%` (`U(8)`)** while actually *improving* PPL slightly (`2.0523 -> 2.0506`)!

---

## Complete 23-Experiment Real-GPU Scoreboard

Repro scripts:
- Live 594B: [`scripts/exp079_096_live_594b_traces_and_eval.py`](../scripts/exp079_096_live_594b_traces_and_eval.py) · Log: [`results/exp091_082_096_live_594b.log`](../results/exp091_082_096_live_594b.log)
- Suite 1 (MoE & 2b Repair): [`scripts/exp073_078_093_095_wild_moe_quant_gpu.py`](../scripts/exp073_078_093_095_wild_moe_quant_gpu.py) · Log: [`results/suite1_wild_moe_quant.log`](../results/suite1_wild_moe_quant.log)
- Suite 2 (Spec, Spark, KV & 300 W): [`scripts/exp079_092_spark_spec_longctx_gpu.py`](../scripts/exp079_092_spark_spec_longctx_gpu.py) · Log: [`results/suite2_spark_spec_longctx.log`](../results/suite2_spark_spec_longctx.log)

### A. The 13 Proven Real-GPU Wins

| ID | Codename | Target Rig(s) | Exact Real-Weights / Real-Silicon Measurement | Bit-Exact? |
|---|---|---|---|---|
| **`EXP-079`** | **BUCKSTOP** | Both (`sm_121` huge) | **`+26.2%` (`sm_120`) / `+26.4%` (`sm_121`)** on 2,114 live 594B tokens (`5.29` accept len) | **100% Bit-Exact** |
| **`EXP-081`** | **SPLICE-GATE** | Both (`Patch 0094` upgrade) | Caught **`88.8%`** of early SAM16 rejects across `819` live events (`1.4%` false veto) | **100% Bit-Exact** |
| **`EXP-083`** | **PHOENIX-CACHE** | Both (`sm_121` huge) | **`86.3%`** of `211` live 594B rejects held `>= 2` valid future tokens via shift-salvage | **100% Bit-Exact** |
| **`EXP-084`** | **TRUST-SPRINT** | Both (`sm_121` huge) | **`37.1%`** sprint share (`14.5` tok mean), **`0.0%` rollback @16+**, `0.00%` soft-accept needed | **100% Bit-Exact** |
| **`EXP-088`** | **GRACE-SHADOW** | `2x DGX Spark` | Real MoE `U(1)=8.0 -> U(4)=20.29` (`2.54x`) -> **`1.42x` lossless Spark decode speedup** | **100% Bit-Exact** |
| **`EXP-085`** | **WHT32 RoCE (No-EF)** | `2x Spark` + `PRO 6000` PF | 2-step RS+AG FP8 (`KL 0.00063`) & Hybrid FP8/INT4 (`KL 0.00123`, **`2.51x` less wire**): **`100%` Top-1 & 2-hop Needle** | Near bit-exact (`100%` Top-1) |
| **`EXP-086`** | **Head-Adaptive Global KV** | `2x Spark` 1M + `PRO 6000` | `111.1x` LOHQ head spread; **`1.688b` Profile A** hits `100%` Top-1 & **`1.39x` better 2-hop Needle** than uniform `2.0b` | Quality-gated |
| **`EXP-087`** | **Echo-Pages** | `1M–4M` Sparse / DDR5 | Adjacent Global page overlap `81.0%` (`L17->L23`), **`81.0%–90.5%`** w/ `4x`-scout -> 6-layer-early DDR5 prefetch | Quality-gated |
| **`EXP-089`** | **Watt-Shaper** | `server1` (`300 W` cap) | Real `sm_120` 300 W: `FP8 _scaled_mm` **`428–439 TFLOPS` (`1.88x` BF16)**, **`+56 MHz` clock**, **`1.61x` TF/W** | Hardware physics |
| **`EXP-076`** | **SwiGLU-SURE** | `2.15 bpw` Intelligence | 4 fused ops (`c=0.05..0.15`) cut `2b WHT128` KL **`-15.9%`** (`0.0456 -> 0.0384`) at `0%` BW cost | Zero-retrellis repair |
| **`EXP-074`** | **Spill-Budgeted Super-K** | Both (`2.15b` & `Spark`) | Iso-speed (`k=8.27`): **`-14.2%` KL**; Faster (`k=7.42`): **`-5.6%` KL & `97.44%` Top-1** (beats flat `k=8`!) | Quality + Speed |
| **`EXP-077`** | **Causal Expert-Gravity** | Both (`Patch 0094` / `B>=4`) | `gamma=0.15`: `U(4)` **`-23.2%`**, `U(8)` **`-26.7%`** w/ **better PPL (`2.0506` vs `2.0523`)** & `KL 0.009` | Spec-consistent |
| **`EXP-092`** | **Coalition Self-Spec** | `2x Spark` + `PRO 6000` | `K=6` `B_swa=16`: unique experts **`-31.6%` (`24.85 -> 17.0`)**, `98.24%` Top-1, **`100%` 2-hop Needle** | Token-1 bit-exact |

### B. The 10 Honest Real-GPU Kills (Skipped Before Writing Bad CUDA!)

| ID | Codename | Exact Real Measurement | Why Killed |
|---|---|---|---|
| **`EXP-095`** | CurveTQ & 3-Stage Butterfly | CurveTQ `+88%..+140%` worse Hessian MSE; Butterfly3 `+20.5%..+45.5%` worse | **`WHT128` crushed both on all 4 projections** — EXL3's Hadamard stays king. |
| **`EXP-078`** | WHT-SimHash Tail Memoizer | `0.00%` hit rate (`D<=8`); `0.64%` hit rate (`D=12`) w/ **`1.101` relative L2 error** | High-dim activations rarely collide; SwiGLU blows up small angular gaps. |
| **`EXP-085-EF`** | Cross-Layer EF on RoCE AR | FP8 EF `4.4x` worse KL (`0.00277`); Hybrid INT4 EF `46x` worse (`0.05652`) | RMSNorm + SwiGLU break additive error cancellation; **No-EF won huge**. |
| **`EXP-073`** | WHT-Suture (`svh` + router) | `+1.6%` (`svh`) / `+1.9%` (`+router`) KL recovery; Jaccard `80.0% -> 80.7%` | Too small (`< 12%` pass bar); `SwiGLU-SURE` (`-15.9%`) beat it `8x`. |
| **`EXP-075`** | AttnRes Depth-Wiener | `+3.3%` KL recovery (learned `mlp_gains` all `1.11–1.25` proving 2b shrinkage) | Too small (`< 8%` pass bar); confirms shrinkage exists, but scalars aren't enough. |
| **`EXP-093`** | Align-Then-Correct `o_proj` | Sym SVD `-2.9%` KL, Asym ATC `-12.2%` KL on held-out eval | Overfit 6 calib prompts; MoE `down_proj` `H-Mend` (`EXP-063`, `-21.5%`) wins. |
| **`EXP-080`** | Residual-Delta Logit Surgery | Rejections rose `211 -> 222` (`-5.2%` worse), `0.61%` regressions | Online 2-gram bias overfits short sessions; `EXP-081` & `083` beat it cleanly. |
| **`EXP-082`** | Blind 4-gram Repo-SAM | Prompt SAM `20.45%`, Repo-SAM added only `+1.19%` at `3.01%` precision | Blind 4-gram across unrelated patches collides too often; needs `>=6`-gram + AST. |
| **`EXP-090`** | SWA-Wormholes | 2-hop Needle NLL worsened `0.32735 -> 0.35915` (`-0.032` nats) | Pretrained SWA layers expect ordered local context; Global layers already retrieved it. |
| **`EXP-091` & `096`** | Early `</think>` & Jacobi Recycle | `EXP-091`: `6/6 -> 4/6` on short derivations; `EXP-096`: `-5.9%` (`1.505 -> 1.416` tok/step) | Premature closure breaks mid-derivation; naive recycle overwrote clean n-gram hits. |

*(Note: `EXP-094` TriLens hit a 1-line dict bug in Suite 1's first run; fixed cleanly in the published script and kept uncounted here until run.)*
