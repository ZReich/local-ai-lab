# Credits & Open-Source Attribution

None of this work happens in a vacuum. Local AI moves fast because people share weights, kernels, bug reports, and honest benchmarks in public. Credit goes where credit is due.

## Core Inference Engines & Hardware Baselines
- **TensorFold** (`ashhart/TensorFold`, `@ashxhart`): The native Zig + CUDA inference engine our workstation benchmarks and patches build on.
- **MiaAI-Lab** (`MiaAI-Lab`): Open Blackwell and DGX Spark serving recipes, benchmarks, and quant tooling.
- **Thinking Machines Lab** (`thinkingmachines/Inkling-2-Mini`, `thinkingmachines/Inkling-2-Small`, Apache-2.0): Open weights and architectures tested throughout these experiments.

## Specific Ideas, Repos, Papers & X Builders Referenced or Adapted

| Project / Idea | Author / Handle | Link | License | How We Used or Tested It |
| :--- | :--- | :--- | :--- | :--- |
| **Looped DeepSeek-V4.1 Adapter** | Jason Titus (`@jasontitus`) | [blog.tiltastech.com](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/) | Blog / Open | Inspiration for our universal frozen-base loop adapter design (`EXP-014`). |
| **Kalibrated-Loop (2x DGX Spark)** | `GaelicThunder` | [GaelicThunder/Kalibrated-Loop-DeepSeek-V4.1-2x-DGX-Spark](https://github.com/GaelicThunder/Kalibrated-Loop-DeepSeek-V4.1-2x-DGX-Spark) | Open-source | Native Zig + CUDA looped serving reference for `2x DGX Spark`. |
| **Looped Qwen3.8-27B & 4-Arm Control** | `sliderforthewin`, `@Daniel00Higgins` | [sliderforthewin/Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) | Open weights | Weights and falsification control hypothesis tested in `scripts/exp014_qwen38_27b_4arm_control.py`. |
| **LoopCD & Quant Scaling Law** | Apple (`arXiv:2610.02185`), POSTECH (`arXiv:2609.24196`), `@MichaelHutu`, `@lasse_ai` | [hoeng4/LoopCD](https://github.com/hoeng4/LoopCD) | Academic / Open | Tested quant-dependent `omega` scaling in `EXP-017`. |
| **Any-Rate & Any-Precision LLM** | Hoonki Lee et al.; SNU-ARC | [arXiv:2611.34402](https://arxiv.org/abs/2611.34402), [hoonki2002/Any-Rate](https://github.com/hoonki2002/Any-Rate), [arXiv:2402.10517](https://arxiv.org/abs/2402.10517) | Academic / MIT | Prior-art baseline for our Equitz-Cover `RESIDUAL-EXL3-TOPK` (`EXP-034`). |
| **RTAQ (`</think>` Expert Guard)** | `arXiv:2611.37751` | [arXiv:2611.37751](https://arxiv.org/abs/2611.37751) | Academic | Inspired pinning the top 2% `</think>`-critical experts in `EXP-034`. |
| **Decoupled `k1/k2` Renorm & RScale** | `@Memoirs`, `@arnaudmercier` | [arXiv:2609.04575](https://arxiv.org/abs/2609.04575) (`CC BY 4.0`), [arXiv:2611.36514](https://arxiv.org/abs/2611.36514) | CC BY 4.0 / Academic | Combined with `EXP-010` Free-Ride-MoE and layer residual sensitivity in `EXP-030`. |
| **JSON Tool-Call Suffix Bug & Host-RAM RFC** | `@bebuu_ai`, `vLLM` | [X post](https://x.com/bebuu_ai/status/2127068659751539088), [X post](https://x.com/bebuu_ai/status/2117853427304956283) | Apache-2.0 (`vLLM`) | Identified the JSON BPE escape collapse solved by `EXP-031` and host-RAM Engram offload benchmarked in `EXP-027`. |
| **Draft Calibration, FreeLong & FR-Spec** | `@Propriocetive`, `FR-Spec` | [arXiv:2611.33111](https://arxiv.org/abs/2611.33111), [arXiv:2612.03576](https://arxiv.org/abs/2612.03576) | Academic / CC BY-NC-SA 4.0 | Paired with our `28K+4K` session-dynamic draft shortlist (`EXP-032`). |
| **BeNice! & Inkblot-2-mini `R=4` Fix** | Prairie et al. (`@SonglinYang4`), `@tryingET` | [arXiv:2610.31633](https://arxiv.org/abs/2610.31633), [Ex0bit/Inkblot-2-mini](https://huggingface.co/Ex0bit/Inkblot-2-mini) | Academic / Open | Tested in `scripts/exp022_benice_and_k4_damper.py`. |
| **FITQ & SoScale** | `@Morrowmake`, `arXiv:2611.16426` | [Morrowmake/fitq](https://github.com/Morrowmake/fitq) | Dual: Apache-2.0 (code) + CC-BY-4.0 (spec) | Benchmarked `0.97` vs `5.26` ops/wt unpack directly on `sm_120` in `EXP-025`. |
| **UBTree** | Liang et al. (Inclusion AI), `@rS_alonewolf` | [arXiv:2609.39972](https://arxiv.org/abs/2609.39972) | Academic | Benchmarked against MoE sibling overlap on `Inkling-2-Mini` in `EXP-026`. |
| **NVFP4_NZ5 / csf0_v1 & bf16x** | `@Bizuayeu`, `@blaesus` | [Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4-NZ5](https://huggingface.co/Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4-NZ5) | Open | Capacity-pack format modeling (`EXP-024`). |
| **SLOT, Routes of Reasoning, DeepConf, ThinkMerge** | Hu et al.; Meta FAIR; `arXiv:2611.05919` | [arXiv:2505.12392](https://arxiv.org/abs/2505.12392), [arXiv:2611.05919](https://arxiv.org/abs/2611.05919), [arXiv:2508.15260](https://arxiv.org/abs/2508.15260), [arXiv:2512.02874](https://arxiv.org/abs/2512.02874) | MIT / CC BY 4.0 | Prior art for Wave-4 `EXP-037` and `EXP-038`. |
| **XAttention, FlexPrefill, AttnRes, TreeWY** | MIT HAN Lab, ByteDance-Seed, Moonshot AI, Ghantasala et al. | [arXiv:2503.16428](https://arxiv.org/abs/2503.16428), [arXiv:2502.20766](https://arxiv.org/abs/2502.20766), [arXiv:2603.15031](https://arxiv.org/abs/2603.15031), [arXiv:2608.20961](https://arxiv.org/abs/2608.20961) | MIT / Apache-2.0 | Prior art for Wave-4 `EXP-040`, `EXP-041`, and `EXP-042`. |
| **ByteHinge, ShapleyMCG, DFlash/FLoRA** | `@ToolBraidComp` (`Maharajahu/ByteHinge`), `@BrandonMusicKy`, Z-Lab (`z-lab/dflash`), `vcruz305/FLoRa` | [Maharajahu/ByteHinge](https://github.com/Maharajahu/ByteHinge), [z-lab/dflash](https://github.com/z-lab/dflash), [vcruz305/FLoRa](https://github.com/vcruz305/FLoRa) | Apache-2.0 / Open | Community prior-art radar and baselines. |

If I missed a link, license, or handle anywhere, open an issue and I will fix it right away.
