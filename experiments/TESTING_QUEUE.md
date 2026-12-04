# Master Experiment Testing Queue (`EXP-147..EXP-221`)

This is the single, persistent tracking registry for our next **75 brand-new experiments** (Grok / Late-2026 Frontier Web Finds + Zombie-Synergy Kill-Combos + Pure Wild Inventions).

**Lab Rule:** Every single idea below starts as `QUEUED`, moves to `RUNNING` when launched on real silicon / weights, and closes strictly as `PASS (WIN)` or `KILL` with a direct link to its raw GPU log and Python script — **nothing gets skipped, dropped, or forgotten.**

## Queue Summary

| Batch | IDs | Theme | Total | Queued | Running | Pass | Kill |
|---|---|---|---:|---:|---:|---:|---:|
| **Batch 1: Grok & Late-2026 Frontier Scout** | `EXP-147..EXP-161` | Bleeding-edge late-2026 X/Grok, arXiv & kernel breakthroughs | 15 | 15 | 0 | 0 | 0 |
| **Batch 2: Zombie-Synergy & Kill-Combos** | `EXP-162..EXP-176` | Kill+Kill -> Win, Kill+Win -> Super-Win, + clean `EXP-129` re-test | 15 | **0** | 0 | **6** | **9** |
| **Batch 3: Alien Quant & 2-Bit Recovery** | `EXP-177..EXP-191` | Unorthodox 2b EXL3 / NVFP4 / activation-weight co-repair | 15 | 15 | 0 | 0 | 0 |
| **Batch 4: Crazy MoE & Spec-Decode** | `EXP-192..EXP-206` | Exponential-race $T>0$ trees, diff/indent drafters, MoE tie-breaks | 15 | 15 | 0 | 0 | 0 |
| **Batch 5: KV Geometry, 300 W & Spark RoCE** | `EXP-207..EXP-221` | Low-rank KV, polar RoPE, 300 W Blackwell & Spark UMA physics | 15 | 15 | 0 | 0 | 0 |
| **TOTAL** | **`EXP-147..EXP-221`** | **Full Wave-11 / Blitz-75 Master Queue** | **75** | **60** | **0** | **6** | **9** |

---

## Batch 1: Grok & Late-2026 Frontier Web Scout (`EXP-147..EXP-161`)

| ID | Codename | Status | Source / Core Mechanism (Plain English) | Transfers To | Exact PASS Gate |
|---|---|---|---|---|---|
| `EXP-147` | **`PAGEGAUGE-CANCEL`** | `QUEUED` | *PageGauge (NeurIPS 2026)* — Per-head/page KV centroid factoring: $\mu_K$ cancels via softmax invariance, $\mu_V$ factors outside inner loop | Universal LLM | $\ge 30\%$ KL cut vs INT2/3 KV & $\ge 1.10\times$ Triton decode |
| `EXP-148` | **`DELTAS-DRIFT-EVICT`** | `QUEUED` | *DeltaS / GateSight (Oct 2026)* — Use Gated-DeltaNet innovation residual $\|v_t - S_{t-1}k_t\|$ to evict/downgrade redundant softmax KV tokens free | Hybrid/Inkling | 50% eviction: $\ge 95\%$ NIAH recall, $\Delta\text{KL} \le 0.02$ |
| `EXP-149` | **`TURBOQJL-1BIT-RES`** | `QUEUED` | *TurboQuant (ICLR 2026)* — Rotated 2b MSE + 1b Quantized Johnson-Lindenstrauss (QJL) sign residual for exact unbiased dot products (~3.1b) | Universal LLM | $\Delta\text{KL} \le 0.008$ (beats 3b MSE $\ge 25\%$), 100% NIAH |
| `EXP-150` | **`POLAR-KEY-NO-SCALE`** | `QUEUED` | *PolarQuant (AISTATS 2026)* — 3-level recursive polar `(r, theta)` pre-rotated Keys with zero block scales (~2.6 bpw) | Universal LLM | Matches/beats g32 INT3 KL ($\le 0.012$) at $\ge 20\%$ fewer bytes |
| `EXP-151` | **`AATC-WATERFILL-KV`** | `QUEUED` | *AATC (Aug 2026)* — Attention-output Jacobian SVD absorbed offline into $W_V/W_O$ + Shannon reverse water-filling (`{0,2,3,4}` bits/ch!) | Universal LLM | 2.5b beats uni-3b KL by $\ge 25\%$ & prunes $\ge 15\%$ V dims to 0b |
| `EXP-152` | **`JSSA-SPECTRAL-INDEX`** | `QUEUED` | *JSSA (Oct 2026)* — Closed-form rank-16 spectral $(P_Q, P_K)$ token-level sparse attention index (16 B/tok/head, gather-free top-5%) | Universal LLM | $\ge 92\%$ top-10 recall, $\ge 97\%$ NIAH @ 5% KV, $\ge 3\times$ speed |
| `EXP-153` | **`RESCOMP-TRUE-Y`** | `QUEUED` | *ResComp (Apr 2026)* — Anchor EXL3/LDLQ compensation to true FP output $W X_{\text{FP}}$ via $H_{\text{cross}}$ to stop multi-layer drift (`0%` cost!) | Universal LLM/MoE | $\ge 10\%$ held-out KL cut & 0 OOD regression (`0%` runtime) |
| `EXP-154` | **`HARP-BUTTERFLY-EXL3`** | `QUEUED` | *HARP / GHA (May 2026)* — Greedy kurtosis-minimizing $\pm 1$ RHT signs (`0` FLOPs drop-in EXL3!) + optional 2-stage Givens butterfly | Universal LLM/MoE | GHA $\ge 8\%$ MSE cut (`0%` cost) or HARP $\ge 20\%$ (`<2%` lat) |
| `EXP-155` | **`STATE-ERRFB-HYBRID`** | `QUEUED` | *Shin (Nov 2026)* — Asymmetric row-scaled INT6 or INT4-SR + damped Error-Feedback for Gated-DeltaNet recurrent state $S_t$ | Hybrid/Inkling | $\Delta\text{KL} \le 0.005$, $\ge 98\%$ 512-tok greedy match, $\ge 2.5\times$ less B |
| `EXP-156` | **`EVICT-MOE-BUDGET`** | `QUEUED` | *EVICT (Sep 2026)* — Profiled MoE expert-union latency curve $T_{\text{ver}}(k,\hat{u})$ truncating draft length $k^*$ pre-verify (100% lossless) | Universal MoE | $\ge 1.12\times$ tok/s over best static $K$ ($\ge 1.25\times$ prose) |
| `EXP-157` | **`CPA-BLOCK-LOOKBACK`** | `QUEUED` | *CPA (Nov 2026) + DFlash2* — Rank-64 bilinear transition scoring + Viterbi DP over top-4 parallel draft shortlists ($<50\,\mu$s, 100% lossless) | Universal LLM/MoE | $\ge +0.45$ accepted toks/step ($\ge +12\%$) at $<80\,\mu$s |
| `EXP-158` | **`RECYCLE-TRASH-TREE`** | `QUEUED` | *Token Recycling / S2-MoE (Aug 2026)* — 4.8 MB L2-resident GPU adjacency matrix $A[x_t] \leftarrow \text{TopK}(\ell_t, 8)$ drafting lossless 8-node BFS trees on novel text | Universal LLM/MoE | $\tau \ge 1.85$ on novel text & $\ge 1.20\times$ speed (0 draft weights) |
| `EXP-159` | **`PDL-CHAIN-SM120`** | `QUEUED` | *CUTLASS 3.8 / llama.cpp 2026* — Blackwell hardware Programmatic Dependent Launch (`PDL`) inside CUDA Graphs overlapping CTA tails (bit-exact) | Universal LLM/MoE | $\ge 6\%$ 64L graph speedup on `sm_120`, 0.0 ULP bit-exact |
| `EXP-160` | **`SIFAR-DUALBUF-ROCE`** | `QUEUED` | *SiFAR (Jul 2026) / NVLinkOneSided (Nov 2026)* — Barrier-free ping-pong dual buffers + 4-chunk inline-sentinel one-sided RDMA/P2P All-Reduce | Universal TP | $\ge 35\%$ AR+RMSNorm latency cut (`<4 us` P2P / `<10 us` RoCE) |
| `EXP-161` | **`SHARQ-MICRO-FP4-RES`** | `QUEUED` | *SharQ (Jun 2026) + FlashInfer `b12x`* — Online $\le 1\%$ FP16 outlier column split + block-16 FWHT + Blackwell `mxf4nvf4` W4A4 prefill/verify | Universal LLM/MoE | Cuts W4A4 KL $\ge 50\%$ ($\le 0.015$) & $\ge 1.35\times$ faster than FP8 |

---

## Batch 2: Zombie-Synergy & Kill-Combos (`EXP-162..EXP-176`) — **COMPLETE (6 WINS, 9 HONEST KILLS)**
Script: [`scripts/exp162_176_zombie_synergy_15_gpu.py`](../scripts/exp162_176_zombie_synergy_15_gpu.py) · Raw Log: [`results/wave11_zombie15.log`](../results/wave11_zombie15.log) · JSON: [`results/wave11_zombie15.json`](../results/wave11_zombie15.json)

| ID | Codename | Status | Measured Real-GPU Result (Kill+Kill / Kill+Win) | Transfers To | Verdict Note |
|---|---|---|---|---|---|
| `EXP-162` | **`SWA-Shrink-TrueMask`** | **`PASS (WIN)`** | Sanity `W=16` KL=`0.04997` (verified non-noop!). **`W=256, S=64` (4x SWA cut): `KL=0.000627`, `100.00%` Top-1, `100.0%` 2-hop Needle (`0.00899`)**; even `W=128, S=16` (8x cut) = `100%` Top-1 & Needle! | Hybrid SWA LLMs | **Zero-sync TensorFold gold** (cuts 40L SWA KV 4x!) |
| `EXP-163` | **`ZeroBW-2b-Voltron`** | **`KILL`** | `SURE` alone `+7.8%` KL (`0.03127`, P99 `0.349`), but stacking `SURE + w^1.3` **collided** (`-2.1%` KL)! Full stack `-2.0%`. | Universal MoE | **Critical trap caught:** use `SURE` OR `w^1.3`, NEVER stack! |
| `EXP-164` | **`LAPR-Sparse50`** | **`KILL`** | `SWA_raw_p65_INT4` (`3.17x`) dipped Top-1 `98.95%` (`KL=0.00613`) vs `EXP-139` `2.70x` @ `100.00%` Top-1 (`0.00142`) | Universal TP/MoE | `EXP-139 LAPR-AR` stays undefeated Sparks RoCE champ |
| `EXP-165` | **`Needle-Triad-KV`** | **`PASS (WIN)`** | **TRUE KILL+KILL=WIN!** At **`1.75 bpw`** (`EXP-132` Low-LOHQ + `EXP-134 b=+0.06` High-LOHQ + `EXP-127` RoPE): **`KL=0.001789`, `100.00%` Top-1, `100.0%` Needle** — **BEATS uniform `2.00b`** (`0.001819`, `99.65%`, `95.0%` Needle)! | Universal RoPE | **Unlocks 1M Sparks** while beating `2.0b` on EVERY metric |
| `EXP-166` | **`GhostPin-L2`** | **`KILL`** | Real `sm_120` 54 MB dynamic L2 slab: `LRU 0.0483 ms (743.7 GB/s)` vs `GhostPin 0.0486 ms (739.3 GB/s)` = `-0.6%` | Universal MoE | Confirms `EXP-141` L2-Pin is for small static weights, not 4.3 MB experts |
| `EXP-167` | **`Firewalled-KurtTier`** | **`KILL`** | Even off `1.5b` cliff (`2.25/1.75b + FW + SURE`): `KurtRank` `-9.3%` & `TriTilt` `-1.6%` still lost to uniform `2.00b + FW + SURE` | Universal MoE | Uniform `2.00b` stays strictly optimal at iso-bitwidth |
| `EXP-168` | **`CodePulse-Escalate-V2`** | **`PASS (WIN)`** | **KILL RESCUED!** At **`5%` budget**, `p1-p2` Margin cuts **`82.6%` of ALL 2b Top-1 errors** (vs `65.2%` entropy; **`95.7%`** @ `10%`!). *(0-VRAM `Super-K k=16` retry killed at `-13%`.)* | Universal LLM | Ideal trigger for Dual-Rig Spark/PRO6000 or H-Mend escalation |
| `EXP-169` | **`Margin-BuckFork-Delta`** | **`PASS (169A)`** | `169A`: Margin-gated `EXP-080` dropped regressions **`38 -> 0`** & cut rejections **`39 -> 37` (`-5.1%`)**! `169B` FreeSlot-Fork `+2.65%` (near-miss `<3%`, also `TreesNotBuilt` on live TF) | Universal LLM | Rescued `EXP-080` to 0 regressions; `169B` not needed for chain-only TF |
| `EXP-170` | **`Gravity-CoAct-EP`** | **`KILL`** | Cut skew `1.265 -> 1.119` (`-11.5%`, `<15%` bar) & `U4 -26.5%` @ `100%` Needle, but live TF gate proved Gravity conflicts with `FREE_RIDE` | Universal EP MoE | Clean kill on both `<15%` bar & `FREE_RIDE` incompatibility |
| `EXP-171` | **`Gravity-MicroSort`** | **`PASS (WIN)`** | **HUGE BIT-EXACT WIN ON VANILLA ROUTING!** 64-bit Popcount Greedy Jaccard Tile-Pack (`M=8`): **`U_tile 28.54 -> 23.17` (`-18.8%` fewer experts/tile, 100% bit-exact, NO Gravity needed!)** | Universal MoE | **Zero `FREE_RIDE` conflict!** Works on any batched MoE / verify / prefill |
| `EXP-172` | **`Anchor-SuperFreeRide`** | **`KILL`** | `E_avg=6.06` beat `uni_FR` PPL (`1.907 -> 1.882`) at `100%` Needle, but KL stayed `-44.3%` worse than flat `k=8` on `2b` | Hybrid / 2b MoE | Killed vs flat `k=8` KL bar |
| `EXP-173` | **`BandOutlier-RoPE-KV`** | **`KILL`** | `1.72b K`: `KL=0.00418`, `90.0%` Needle — crushed by `EXP-165 Needle-Triad` (`1.75b`, `KL=0.00179`, `100.0%` Needle) | Universal RoPE | Use `EXP-165` instead |
| `EXP-174` | **`FSM-StackStem-SAM`** | **`PASS (WIN)`** | **KILL+KILL=WIN!** **`0` lost raw SAM hits** (`110`), `STACK-CLOSE` prec jumped **`4.0% -> 66.7%`**, `+10.0%` additive bit-exact draft hits (pure CPU `copy_first`!) | Universal LLM | **Zero GPU sync, 100% TensorFold `copy_first` compatible!** |
| `EXP-175` | **`Procrustes-Echo-KV`** | **`KILL`** | Strict held-out `L11->L17 R^2` fell `0.700 -> 0.315`; `1.0b` residual (`KL=0.00716`) lost to raw `1.0b` (`0.00541`) | Universal LLM | Proves `EXP-133` `0.70` was in-sample; saved us from brittle residual KVs |
| `EXP-176` | **`InvDisp-NormSkip`** | **`KILL`** | Pure `EXP-069` (`alpha=0.00`, `KL=0.10319`) beat every `alpha != 0` cleanly (`a=+0.25..+1.0` degraded `0.125..0.156`) | Universal MoE | Confirms `EXP-069` (`0096-v2` live!) as undisputed prefill skip champ |

---

## Batch 3: Alien Quantization, Bit-Packing & 2-Bit Recovery (`EXP-177..EXP-191`)

| ID | Codename | Status | Core Mechanism (Plain English) | Transfers To | Exact PASS Gate |
|---|---|---|---|---|---|
| `EXP-177` | **`MoE-CentroidDelta`** | `QUEUED` | Subtract 1 FP8 Hessian-weighted common-mode centroid per MoE layer; quantize zero-mean expert deltas to 2b WHT128 | Universal MoE | $R^2 \ge 12\%$, $\ge 8\%$ KL cut @ $\le +0.07$ bpw, $\le 2.5\%$ latency |
| `EXP-178` | **`Rademacher-SeedHunt`** | `QUEUED` | Mine best-of-$K$ ($K=128$) PRNG Rademacher sign seeds per 128-row WHT tile offline (1 byte/tile, 0.00% runtime cost) | Universal LLM | $\ge 4\%$ Hessian MSE cut & $\ge 3\%$ KL cut @ `0.00%` runtime |
| `EXP-179` | **`E8-GossetTrellis`** | `QUEUED` | Pack 8 post-WHT weights into 1 `uint16` (exact 2.00 bpw) via 8D $E_8$ Gosset lattice decoded from 4 KB SMEM symmetry LUT | Universal LLM | $\ge +0.35$ dB SQNR, $\ge 10\%$ KL cut, $\ge 80\%$ GDDR7 roofline |
| `EXP-180` | **`CrossLayer-ErrorSink`** | `QUEUED` | Depth-wise $\Sigma\Delta$ quant: absorb layer $\ell$'s error into layer $\ell+1$'s RMSNorm + bias + pre-compensated BF16 inputs | Universal LLM | $\ge 10\%$ in-domain & $\ge 6\%$ OOD KL cut @ $\le 0.2\%$ latency |
| `EXP-181` | **`SphereByte-7L`** | `QUEUED` | Pack 4 weights/byte (exact 2.00 bpw) via 4D $\mathbb{Z}^4$ 7-level sphere codebook decoded from 1 KB warp-register LUT (`__shfl`) | Universal LLM | $\ge 8\%$ KL cut @ exact 2.00 bpw & $\ge 1.0\times$ EXL3 speed |
| `EXP-182` | **`SwiGLU-SkewTrellis`** | `QUEUED` | Projection-typed Skew-Student-$t$ asymmetric 16-entry trellis emission tables (32 B/layer, `0.00%` runtime overhead) | Universal LLM | $\ge 4\%$ KL cut vs fixed-Gaussian 2b trellis @ `0.00%` cost |
| `EXP-183` | **`OutlierCol-Rescue`** | `QUEUED` | Store FP8 residual bank for top-1% peak-kurtosis columns (`0.08 bpw`); fire sparse column GEMV only when $|x_j| > 4\cdot\text{rms}$ | Universal LLM | Beats iso-`2.08b` by $\ge 10\%$ KL & $\le 20\%$ column fire rate |
| `EXP-184` | **`Trellis-BitFlip-KL`** | `QUEUED` | 1-batch teacher-student KL backprop directly flipping Hamming-1 bits in frozen 2b EXL3 bitstream (`0.00 bpw`, `0.00%` cost) | Universal LLM | $\ge 8\%$ in-domain & $\ge 5\%$ OOD KL cut @ `0.00%` cost |
| `EXP-185` | **`Fisher-NVFP4-Stitch`** | `QUEUED` | Bi-sided Fisher ($\Sigma_g^{1/2} E \Sigma_x^{1/2}$) rank-16 stitch stored in Blackwell native `NVFP4` (`0.035 bpw`) on FP4 TCs | Universal LLM | Beats input-only SVD $\ge 15\%$, $\ge 12\%$ total KL cut @ `0.035b` |
| `EXP-186` | **`DualCode-Bifurcate`** | `QUEUED` | 1 bit per 128-wt tile (`0.0078 bpw`) selecting Gaussian vs heavy-tail Laplacian codebook (warp-uniform `SEL`, 0 divergence) | Universal LLM | $\ge 10\%$ tiles pick heavy-tail & $\ge 5\%$ KL cut @ `<=0.5%` lat |
| `EXP-187` | **`Givens-GateUp`** | `QUEUED` | Offline per-row 2D Hessian-orthogonal Givens rotation on `(W_gate, W_up)` before 2b WHT; undo in 4 FMAs before `SiLU(g)*u` | Universal LLM | Mean $|\rho_r|\ge 0.25$, $\ge 8\%$ SwiGLU MSE & $\ge 5\%$ KL cut |
| `EXP-188` | **`SuperBlock-Knapsack`** | `QUEUED` | Constant-stride 512B superblock (16 tiles = exact `2.00b`) running offline DP knapsack across `{1.5, 2.0, 2.5}` bpw tiles | Universal LLM | $\ge 10\%$ KL cut vs uniform `2.016b` & $\ge 85\%$ GDDR7 BW |
| `EXP-189` | **`RoPE-PhaseLock`** | `QUEUED` | $SO(2)$-equivariant Complex WHT64 + 16-point 2D hexagonal $A_2$ lattice on `W_q`/`W_k` (zero cross-frequency phase bleed) | Universal RoPE | $\ge 15\%$ attn-logit KL cut @ 32K ctx & $\ge +3$ pt retrieval |
| `EXP-190` | **`Bifurcate-2b`** | `QUEUED` | Quantum-inspired Discrete Simulated Bifurcation (dSB) Ising solver for global 2b Hessian quant (drops into standard WHT128!) | Universal LLM | $\ge 12\%$ Hessian objective cut & $\ge 6\%$ KL cut vs LDLQ (`0%` cost) |
| `EXP-191` | **`Impedance-WHT-Permute`** | `QUEUED` | Permute input columns by log-impedance $\log(H_{jj}/\|W_{:,j}\|^2)$ before WHT128 to eliminate cross-impedance noise spray | Universal MoE | $\Phi(\pi^*)/\Phi(\pi_{\text{id}}) \le 0.75$ & $\ge 8\%$ KL cut (`<1%` lat) |

---

## Batch 4: Crazy MoE, Spec-Decode & Test-Time Reasoning (`EXP-192..EXP-206`)

| ID | Codename | Status | Core Mechanism (Plain English) | Transfers To | Exact PASS Gate |
|---|---|---|---|---|---|
| `EXP-192` | **`RACE-COUPLE`** | `QUEUED` | Keyed Philox `Exp(1)` race theorem for $q$-free multi-branch tree verification at $T>0$ (100% exact marginal!) | Universal LLM | $\chi^2 p>0.05$ & $\ge +28\%$ accept over 1-path @ $T=0.7$ |
| `EXP-193` | **`DIFF-MIRROR`** | `QUEUED` | 3-cursor prompt line/bigram copy speculator with forward edit-jump re-anchoring (100% bit-exact) | Universal LLM | $\bar{\tau} \ge 6.5$ & $\ge +35\%$ over SAM-16 on edits |
| `EXP-194` | **`HIVE-TRIE`** | `QUEUED` | Lock-free repo-shared Suffix Automaton across concurrent agents ($C=3$) (100% bit-exact) | Universal LLM | $\ge 20\%$ cross-session hits & $\ge +18\%$ net accept |
| `EXP-195` | **`SINK-CLAMP-SPEC`** | `QUEUED` | Draft $K=6$ with Global KV clamped to `64 sinks + 1024 local`, then 1 full-KV verify pass (100% bit-exact) | Hybrid/Inkling + LLM | $\alpha \ge 0.85$ & $\ge 1.35\times$ @ 64K Spark |
| `EXP-196` | **`COALESCENCE-SWAP`** | `QUEUED` | Swap singleton rank-7/8 experts into batch-hot runners-up within $\Delta z \le \varepsilon$ using true router weights | Universal MoE | $\ge 18\%$ fewer unique experts @ $M=16$ & KL $<0.008$ |
| `EXP-197` | **`SHARED-SOLO-GATE`** | `QUEUED` | Predict $\|y_{\text{routed}}\|/\|y_{\text{sh}}\|$ live; skip routed experts (`8 -> 0/2`) when shared expert suffices | Universal MoE | $R^2 \ge 0.65$, $\ge 25\%$ routed cut @ KL $<0.015$ |
| `EXP-198` | **`BIGRAM-TMA-PREFETCH`** | `QUEUED` | Online `(layer, t_{i-1}, t_i) -> top-4` table firing async L2 prefetch during Attention (100% bit-exact) | Universal MoE | $\ge 45\%$ hit L0..15 & $\ge 4\text{--}6\%$ layer speedup |
| `EXP-199` | **`ATTNRES-SPAN-PRUNE`** | `QUEUED` | Project MoE input onto Block-AttnRes orthonormal span $Q_m$; thin experts when novelty $\nu_\ell$ collapses | Hybrid/Inkling | $\rho \ge 0.55$, $\ge 20\%$ expert cut @ KL $<0.015$ |
| `EXP-200` | **`L2-HUB-PIN-SPEC`** | `QUEUED` | Pin top Zipf hub experts in L2; bias draft router toward L2 hubs ($K=5$), verify exact top-8 (100% bit-exact) | Universal MoE | $\alpha \ge 0.78$ @ $\ge 70\%$ L2 hit, $\ge 1.18\text{--}1.30\times$ |
| `EXP-201` | **`TERNARY-SHADOW-DRAFT`** | `QUEUED` | Zero-train 1.58-bit $\{-1,0,+1\}$ routed-expert shadow copy (shared KV!) drafting $K=5$, verify exact (bit-exact) | Universal MoE | $\alpha \ge 0.80$ & $\ge 1.25\text{--}1.35\times$ decode |
| `EXP-202` | **`INDENT-MORPH`** | `QUEUED` | Exact BPE pushdown indentation/delimiter/ordinal 3-branch micro-tree drafter (100% bit-exact) | Universal LLM | $\ge 82\%$ trigger hit & $\ge +12\%$ over SAM-16 |
| `EXP-203` | **`HADAMARD-2BIT-KV-SPEC`** | `QUEUED` | 2-bit FWHT shadow KV drafting $K=8$ tokens + 1 exact BF16/FP8 FlashAttn verify (100% bit-exact) | Universal LLM | $\alpha \ge 0.88$ & $\ge 2.2\times$ attn speedup @ 64K |
| `EXP-204` | **`VERIFY-GUILLOTINE`** | `QUEUED` | Zero-train hot-vocab rejection check at layer $L/3$ slicing doomed verify suffixes via causality (100% bit-exact) | Universal MoE | $\ge 35\%$ doomed suffix cut, $<3\%$ false cut, $\ge +10\%$ |
| `EXP-205` | **`SYNERGY-BEAM`** | `QUEUED` | $B=4$ antithetic `<think>` chains with cross-branch n-gram spec-harvesting & 2-of-4 early consensus kill | Universal LLM/MoE | $\ge +5\%$ acc at $\le 1.05\times$ $B=1$ wall-clock |
| `EXP-206` | **`CONFLICT-BREAKER`** | `QUEUED` | Monitor Layer-$L/2$ vs Layer-$L$ top-64 KL + 8-gram recycling to break circular `<think>` loops cleanly | Universal LLM | AUROC $\ge 0.88$, $\ge 20\%$ fewer think toks, $\ge 0\%$ acc |

---

## Batch 5: KV Geometry, 300 W Blackwell Silicon & Spark RoCE (`EXP-207..EXP-221`)

| ID | Codename | Status | Core Mechanism (Plain English) | Transfers To | Exact PASS Gate |
|---|---|---|---|---|---|
| `EXP-207` | **`SVD-VPage`** | `QUEUED` | Rank-$r$ temporal SVD factorization of RoPE-free 64-tok $V$-pages (`1.2-1.6b` INT4) + rank-space FlashDecode contraction | Universal LLM | $\le 1.6\text{b}$: $\Delta\text{PPL} \le +0.5\%$, NIAH $\le 1\%$ drop, $\ge 1.35\times$ PV |
| `EXP-208` | **`PolarRoPE-KV`** | `QUEUED` | Complex-plane polar $(\log r, \theta)$ encoding (`3b` 8-PSK phase + `1b` mag = `2.0b`) + 4-register cosine LUT FlashDecode | Universal RoPE | At `2.0b` K: $\ge 25\%$ lower KL vs Cartesian INT2 & $\ge 90\%$ speed |
| `EXP-209` | **`AR1-DeltaKV`** | `QUEUED` | Closed-loop Yule-Walker AR(1) temporal delta coding on 64-tok $V$ & 1-step-rotated $K$ decoded via 6-step warp prefix-scan | Universal LLM/RoPE | Median $\rho_h \ge 0.70$, $\ge 25\%$ lower 2b KL, $<8\%$ scan overhead |
| `EXP-210` | **`CCA-EventKV`** | `QUEUED` | Cross-layer Global ridge map $W_{1\to 2}$ folded into $q^{(2)}$; store physical $K^{(2)}$ ONLY on high-residual "event" tokens | Universal LLM | $\ge 60\%$ odd-Global $K$ skipped ($\ge 30\%$ net cut) @ $\Delta\text{PPL}\le 0.5\%$ |
| `EXP-211` | **`NVFP4-AsymAttn`** | `QUEUED` | Asymmetric mixed-precision FlashDecode: Blackwell native `NVFP4` ($4.5\text{b}$) $K$ + `FP8` $V$ (`200 B/tok`) + per-head slope $\beta_h$ | Universal LLM | `NVFP4-K/FP8-V` $\ge 2\times$ cleaner than inverse, $\Delta\text{PPL}\le 0.3\%$, $\ge 1.15\times$ |
| `EXP-212` | **`SWA-HubRelay`** | `QUEUED` | Harvest upstream 5-layer SWA attention in-degree hubness $H_t$ in SMEM during prefill to statically tier Global pages (0 decode reads!) | Hybrid/Inkling | $\rho_S \ge 0.55$, 25% FP8 / 75% 2b retains $\ge 98\%$ RULER (`-55%` KV) |
| `EXP-213` | **`StaleAR-SWA`** | `QUEUED` | Defer interior SWA Attention TP2 All-Reduce 1 sublayer asynchronously (fold into FFN All-Reduce -> 1 collective/layer instead of 2!) | Universal TP | $\Delta\text{PPL}\le 0.8\%$, $\ge 35\%$ collective cut ($\ge 8\%$ RoCE / $\ge 4\%$ P2P) |
| `EXP-214` | **`KV-Interleaved-128B`** | `QUEUED` | Interleave K and V for the same page slot into a single 128B GDDR7 cache-line struct vs split K/V arrays to halve TLB & DRAM row misses | Universal LLM | $\ge +6\%$ cold FlashDecode GDDR7 GB/s on `sm_120`, 100% bit-exact |
| `EXP-215` | **`CMOS-ZeroBoost`** | `QUEUED` | Clamp tiny post-SwiGLU activations to exact IEEE `+0.0` FP8 to cut Tensor-Core CMOS toggle watts & unlock higher 300 W SM clocks! | Universal LLM (300 W) | $\ge +100$ MHz & $\ge +5\%$ TFLOPS @ $p_0=60\%$ under 300 W, $\Delta\text{PPL}\le 0.3\%$ |
| `EXP-216` | **`GDDR7-CoprimeStride`** | `QUEUED` | Pad Po2 KV page slabs by coprime `+256B/+512B` or XOR-swizzle head slots to break 16-channel GDDR7 partition camping | Universal LLM | $\ge +8\%$ cold Paged-KV GDDR7 GB/s & $\ge 50\%$ skew cut (`<3.2%` RAM) |
| `EXP-217` | **`ClockSurge-Pulse`** | `QUEUED` | Measure exact Max-Q 300 W power-excursion window $\tau_{\text{PL}}$ via `clock64()` & phase-stagger 2 GPUs for peak boost bursts | Universal LLM/TP | $\tau_{\text{surge}} \ge 2$ ms with $\ge +150$ MHz / $\ge +7\%$ burst TFLOPS |
| `EXP-218` | **`Cluster-DSMEM-SplitK`** | `QUEUED` | Blackwell Thread-Block-Cluster (`C=4..16`) lock-free `(m, l, o)` FlashDecode reduction directly over on-chip Distributed SMEM | Universal LLM | $\ge 12\%$ faster @ 4k–32k ctx & $\ge 5\%$ @ 64k–256k, bit-accurate |
| `EXP-219` | **`Grace-GhostIndex`** | `QUEUED` | Keep 512 KiB/head INT8 KV centroids in Grace ARM L2/L3 cache; 16 SVE2 threads score 1M pages while Spark GPU runs FFN (0 LPDDR5X hit!) | DGX Spark / Grace UMA | $\ge 90\%$ mass recall, $<400\,\mu$s CPU score, $<3\%$ GPU BW hit |
| `EXP-220` | **`RoCE-InlineBitPlane`** | `QUEUED` | Split TP2 AR into 4.25b MSB `IBV_SEND_INLINE` single-MTU plane (zero NIC DMA!) + optional LSB plane dropped on interior SWA | Universal TP (RoCE) | $\Delta\text{PPL}\le 0.2\%$, $\ge 30\%$ RoCE AR RTT cut ($\ge 15\%$ B=1 Spark) |
| `EXP-221` | **`UMA-rANS-ColdKV`** | `QUEUED` | 16 Grace ARM cores SVE2-decode 8-way interleaved rANS/Rice compressed 4-bit cold KV pages (`~1.8b`) into coherent Spark UMA ring buffer | DGX Spark / Grace UMA | Lossless 4b KV $\le 2.1\text{b}$ & $\ge 25$ GB/s Grace decode (`<5%` GPU stall) |
