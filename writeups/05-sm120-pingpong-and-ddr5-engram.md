# Hiding Multi-GPU Wait Time & Streaming 189 GB Lookup Tables From System RAM (`EXP-023` & `EXP-027`)

## 1. Two-Stream Ping-Pong Prefill on 2x RTX PRO 6000 (`EXP-023`)

### The Plain-English Idea
When two GPUs split a giant model across PCIe Gen5, every single layer has to pause while the cards trade intermediate activations (`p2p_allreduce`). On `Inkling-2-Small`, reading a 32,000-token prompt moves **58 GB** across PCIe and leaves all 188 SMs per card sitting idle for about 15% to 19% of total time.

Instead of running one big 1,024-token chunk and waiting for PCIe, we split it into **two 512-token microbatches on separate CUDA streams**: while microbatch A is crossing PCIe, microbatch B is doing math on the Tensor Cores.

### What Happened on Live 300 W Blackwell Silicon
Running natively on `2x RTX PRO 6000 Max-Q` pinned right at the `300.00 W` power limit:
- **BF16 compute + Ping-Pong BF16 P2P:** Hid **90.8%** of serial P2P wait time (`70.4 ms -> 53.1 ms`, **+32.6% net speedup**), 100% bit-exact.
- **FP8 compute (pinned right on 300 W) + Ping-Pong BF16 P2P:** Hid **77.5%** of serial P2P (**95.5%** of isolated P2P, only 0.89 ms exposed!), giving **+50.2% net speedup** (`43.0 ms -> 28.6 ms`), still 100% bit-exact.
- **Nice surprise:** We also tested compressing P2P traffic to block-32 MXFP8 (-48% wire bytes). Standalone MXFP8 P2P was 1.55x faster, **but** once you overlap with 2-stream Ping-Pong on large chunks, plain **bit-exact BF16 Ping-Pong actually beat MXFP8 Ping-Pong** (`28.6 ms` vs `30.1 ms`) because the PCIe transfer is already >95% hidden and quant kernels compete for SM power under the 300 W cap.

---

## 2. Streaming Massive Conditional Memory Tables From DDR5 RAM (`EXP-027`)

### The Plain-English Idea
New frontier models like `DeepSeek-V4.1` (189 GB Engram lookup table) and `Qwen3.8-Flash-Next` (49 GB PLE table) store huge n-gram memory tables that only get injected at Layer 1 or Layer 2. If those tables sit in VRAM, you need 4 GPUs. If they live in host DDR5 RAM and get fetched asynchronously while Layer 0 computes on the GPUs, **a 552B DeepSeek-V4.1 fits on 2 workstation GPUs**.

### What Happened on Live Threadripper PRO 9955WX + PCIe Gen5 Silicon
We allocated a real **16 GiB hugepage DDR5 table** (`65M x 264-byte` rows) and overlapped random CPU gathers + PCIe Gen5 H2D transfers (`56.09 GB/s` measured) against real GPU Layer-0 compute windows:
- **Single-token decode (`B=1`, 75.3 us window):** Gather + H2D took `5.47 us` standalone (`13.8x` faster than Layer 0), leaving only **+1.25 us (+1.66%)** exposed stall.
- **8-token verify (`B=8`, 165.7 us window):** Only **+0.64 us (+0.39%)** exposed stall.
- **16k-token prompt read (`103.8 MB` of random 264-byte gathers vs 14.5 ms Layer 0):** Pipelined gather + H2D took `2.71 ms`, leaving **+0.005 ms (+0.04%)** exposed stall.

### The Hardware Catch Worth Sharing
On our 16-core / 32-thread Threadripper PRO 9955WX:
- **16 threads pinned to physical cores (`OMP_PROC_BIND=spread`):** **43.51 GB/s** pure random 264-byte gather across 16 GiB DDR5.
- **32 threads (SMT / hyperthreading on):** Collapsed to **17.32 GB/s** (**2.51x slower**) due to TLB and L1 cache thrashing.

Always pin host-RAM Engram/PLE gathers to physical cores only.

---

## Raw Verbatim Logs

- Complete `server1` CUDA 13.3 (`-arch=sm_120a`) microbench logs: [results/server1_sm120_microbench_results.txt](../results/server1_sm120_microbench_results.txt)
- Roofline & overlap physics models: [scripts/physics/sm120_hardware_physics.py](../scripts/physics/sm120_hardware_physics.py)
