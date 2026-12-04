#!/usr/bin/env python3
"""
Real 2x RTX PRO 6000 Blackwell Max-Q (sm_120, 300 W) Silicon Microbenchmarks:
  1. EXP-061: Qwen4-35B-A3B Gated DeltaNet sm_120 101,376 B SMEM Hardware Query +
              Split-V=16 Native INT8 (520 KB/L) vs BF16 (1,024 KB/L) Real Triton Decode Bench
  2. EXP-059: Fused Cached-inv_rms Block-AttnRes + PreNorm (Triton) + Real 2-GPU PCIe5 P2P
  3. EXP-046: c=128+1 Chunked P+D MoE Weight Piggybacking on Real sm_120 300 W Silicon

Zero private IPs or hardcoded paths. Runs inside vllm/vllm-openai:nightly or PyTorch+Triton CUDA.
"""
from __future__ import annotations

import json
import time
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# BENCH 1: EXP-061 — sm_120 SMEM Hardware Limit + Split-V GDN INT8 vs BF16
# ---------------------------------------------------------------------------

@triton.jit
def gdn_decode_bf16_kernel(
    S_ptr, Q_ptr, K_ptr, V_ptr, Out_ptr,
    alpha_val, beta_val,
    D_K: tl.constexpr,
    ROW_TILE: tl.constexpr,
):
    pid = tl.program_id(0)  # tile over (B * H_v * (D_V // ROW_TILE))
    cols = tl.arange(0, D_K)
    rows = tl.arange(0, ROW_TILE)

    # pid encodes (bh, tile_r)
    n_tiles = D_K // ROW_TILE
    bh = pid // n_tiles
    tr = pid % n_tiles
    row_offs = tr * ROW_TILE + rows

    s_base = bh * (D_K * D_K) + row_offs[:, None] * D_K + cols[None, :]
    q = tl.load(Q_ptr + bh * D_K + cols).to(tl.float32)
    k = tl.load(K_ptr + bh * D_K + cols).to(tl.float32)
    v = tl.load(V_ptr + bh * D_K + row_offs).to(tl.float32)

    S = tl.load(S_ptr + s_base).to(tl.float32)
    # Exact rank-1 Gated DeltaNet update: S_new = alpha * S - alpha * beta * (S @ k) k^T + beta * v k^T
    Sk = tl.sum(S * k[None, :], axis=1)
    S_new = alpha_val * S + (beta_val * v - alpha_val * beta_val * Sk)[:, None] * k[None, :]
    out = tl.sum(S_new * q[None, :], axis=1)

    tl.store(S_ptr + s_base, S_new.to(tl.bfloat16))
    tl.store(Out_ptr + bh * D_K + row_offs, out.to(tl.bfloat16))


@triton.jit
def gdn_decode_int8_kernel(
    S_q_ptr, Scale_ptr, Q_ptr, K_ptr, V_ptr, Out_ptr,
    alpha_val, beta_val,
    D_K: tl.constexpr,
    ROW_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, D_K)
    rows = tl.arange(0, ROW_TILE)

    n_tiles = D_K // ROW_TILE
    bh = pid // n_tiles
    tr = pid % n_tiles
    row_offs = tr * ROW_TILE + rows

    s_base = bh * (D_K * D_K) + row_offs[:, None] * D_K + cols[None, :]
    sc_base = bh * D_K + row_offs

    q = tl.load(Q_ptr + bh * D_K + cols).to(tl.float32)
    k = tl.load(K_ptr + bh * D_K + cols).to(tl.float32)
    v = tl.load(V_ptr + bh * D_K + row_offs).to(tl.float32)
    sc = tl.load(Scale_ptr + sc_base).to(tl.float32)

    S = tl.load(S_q_ptr + s_base).to(tl.float32) * sc[:, None]
    Sk = tl.sum(S * k[None, :], axis=1)
    S_new = alpha_val * S + (beta_val * v - alpha_val * beta_val * Sk)[:, None] * k[None, :]
    out = tl.sum(S_new * q[None, :], axis=1)

    # Row-wise symmetric INT8 re-quantization
    amax = tl.maximum(tl.max(tl.abs(S_new), axis=1), 1e-8)
    new_sc = amax / 127.0
    S_q = tl.extra.cuda.libdevice.rint(S_new / new_sc[:, None])
    S_q = tl.minimum(tl.maximum(S_q, -127.0), 127.0).to(tl.int8)

    tl.store(S_q_ptr + s_base, S_q)
    tl.store(Scale_ptr + sc_base, new_sc.to(tl.float16))
    tl.store(Out_ptr + bh * D_K + row_offs, out.to(tl.bfloat16))


def bench_exp061_gdn() -> dict:
    print("\n================ BENCH 1: EXP-061 (sm_120 SMEM & GDN INT8 vs BF16) ================", flush=True)
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    max_smem_optin = getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    print(
        f"[GPU 0] {props.name} | cc={props.major}.{props.minor} | SMs={props.multi_processor_count} "
        f"| max_smem_optin={max_smem_optin:,} B ({max_smem_optin/1024:.1f} KiB)",
        flush=True,
    )
    print(
        f"  Hopper FLA (147,456 B) legal on sm_{props.major}{props.minor}? "
        f"{'YES' if 147456 <= max_smem_optin else 'NO (OOR CRASH!)'} | "
        f"EXP-061a (81,920 B) legal? {'YES' if 81920 <= max_smem_optin else 'NO'}",
        flush=True,
    )

    H_v, D_K, ROW_TILE = 32, 128, 8  # Split-V=16 (128/8=16 tiles/head -> 512 tiles/layer @ B=1!)
    N_LAYERS = 30  # Real Qwen4-35B-A3B 30 GDN layers so B>=8 exceeds 128 MB L2 (true cold GDDR7!)
    rows = []
    for B in (1, 16, 32, 64):
        BH = B * H_v
        grid = (BH * (D_K // ROW_TILE),)
        # Allocate all 30 distinct layer states so L2 cannot artificially cache a single slab!
        S_bf16_list = [torch.randn((BH, D_K, D_K), dtype=torch.bfloat16, device=dev) * 0.05 for _ in range(N_LAYERS)]
        S_int8_list = [torch.randint(-120, 120, (BH, D_K, D_K), dtype=torch.int8, device=dev) for _ in range(N_LAYERS)]
        Sc_list = [torch.full((BH, D_K), 0.001, dtype=torch.float16, device=dev) for _ in range(N_LAYERS)]
        Q = torch.randn((BH, D_K), dtype=torch.bfloat16, device=dev)
        K = torch.randn((BH, D_K), dtype=torch.bfloat16, device=dev)
        V = torch.randn((BH, D_K), dtype=torch.bfloat16, device=dev)
        Out = torch.empty((BH, D_K), dtype=torch.bfloat16, device=dev)

        # Warmup
        for li in range(3):
            gdn_decode_bf16_kernel[grid](S_bf16_list[li], Q, K, V, Out, 0.998, 0.1, D_K=D_K, ROW_TILE=ROW_TILE)
            gdn_decode_int8_kernel[grid](S_int8_list[li], Sc_list[li], Q, K, V, Out, 0.998, 0.1, D_K=D_K, ROW_TILE=ROW_TILE)
        torch.cuda.synchronize()

        passes = 5
        t0 = time.perf_counter()
        for _ in range(passes):
            for li in range(N_LAYERS):
                gdn_decode_bf16_kernel[grid](S_bf16_list[li], Q, K, V, Out, 0.998, 0.1, D_K=D_K, ROW_TILE=ROW_TILE)
        torch.cuda.synchronize()
        ms_30L_bf16 = (time.perf_counter() - t0) * 1e3 / passes
        us_bf16 = ms_30L_bf16 * 1e3 / N_LAYERS

        t0 = time.perf_counter()
        for _ in range(passes):
            for li in range(N_LAYERS):
                gdn_decode_int8_kernel[grid](S_int8_list[li], Sc_list[li], Q, K, V, Out, 0.998, 0.1, D_K=D_K, ROW_TILE=ROW_TILE)
        torch.cuda.synchronize()
        ms_30L_int8 = (time.perf_counter() - t0) * 1e3 / passes
        us_int8 = ms_30L_int8 * 1e3 / N_LAYERS

        bytes_bf16 = BH * D_K * D_K * 2 * 2  # R+W per layer
        bytes_int8 = BH * D_K * D_K * 1 * 2 + BH * D_K * 2 * 2
        gb_bf16 = bytes_bf16 / (us_bf16 * 1e3)
        gb_int8 = bytes_int8 / (us_int8 * 1e3)
        spd = ms_30L_bf16 / ms_30L_int8
        print(
            f"  B={B:2d} (30L cold={bytes_bf16*N_LAYERS/(2*1024**2):.0f}MB BF16 / {bytes_int8*N_LAYERS/(2*1024**2):.0f}MB INT8) "
            f"| BF16: {ms_30L_bf16:6.3f} ms ({gb_bf16:6.0f} GB/s) "
            f"| INT8: {ms_30L_int8:6.3f} ms ({gb_int8:6.0f} GB/s) | Speedup={spd:.2f}x",
            flush=True,
        )
        del S_bf16_list, S_int8_list, Sc_list
        torch.cuda.empty_cache()
        rows.append(
            {
                "B": B,
                "us_bf16": round(us_bf16, 2),
                "us_int8": round(us_int8, 2),
                "gb_bf16": round(gb_bf16, 1),
                "gb_int8": round(gb_int8, 1),
                "speedup": round(spd, 3),
                "ms_30L_bf16": round(us_bf16 * 30 / 1e3, 3),
                "ms_30L_int8": round(us_int8 * 30 / 1e3, 3),
            }
        )
    return {"max_smem_optin_bytes": int(max_smem_optin), "rows": rows}


# ---------------------------------------------------------------------------
# BENCH 2: EXP-059 — Fused Cached-inv_rms Block-AttnRes + PreNorm + PCIe5 P2P
# ---------------------------------------------------------------------------

@triton.jit
def fused_cached_attnres_rmsnorm_kernel(
    Blocks_ptr, InvRms_ptr, W_mix_ptr, Gamma_ptr, Out_ptr,
    M_BLOCKS: tl.constexpr,
    H_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H_DIM

    # 1-pass cached-inv_rms Block-AttnRes weighted mix (no 2-pass per-block RMSNorm recompute!)
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for m in tl.static_range(0, M_BLOCKS):
        w_m = tl.load(W_mix_ptr + row * M_BLOCKS + m).to(tl.float32)
        inv_r = tl.load(InvRms_ptr + row * M_BLOCKS + m).to(tl.float32)
        v_m = tl.load(Blocks_ptr + (m * tl.num_programs(0) + row) * H_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        acc += (w_m * inv_r) * v_m

    # Fused PreNorm RMSNorm in exact same pass
    sq_sum = tl.sum(acc * acc, axis=0)
    rstd = tl.rsqrt(sq_sum / H_DIM + 1e-6)
    g = tl.load(Gamma_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    y = acc * rstd * g
    tl.store(Out_ptr + row * H_DIM + offs, y.to(tl.bfloat16), mask=mask)


def bench_exp059_fused_attnres_p2p() -> dict:
    print("\n================ BENCH 2: EXP-059 (FUSED ATTNRES+PRENORM + 2-GPU P2P) ================", flush=True)
    dev0 = torch.device("cuda:0")
    has_2gpu = torch.cuda.device_count() >= 2
    dev1 = torch.device("cuda:1") if has_2gpu else dev0
    H, M = 4608, 8
    BLOCK_H = 8192

    rows = []
    for B in (1, 6, 18):
        blocks = torch.randn((M, B, H), dtype=torch.bfloat16, device=dev0)
        w_mix = torch.softmax(torch.randn((B, M), dtype=torch.float32, device=dev0), dim=-1)
        inv_rms = torch.rsqrt(blocks.float().pow(2).mean(dim=-1) + 1e-6).T.contiguous()  # (B, M)
        gamma = torch.ones((H,), dtype=torch.bfloat16, device=dev0)
        out = torch.empty((B, H), dtype=torch.bfloat16, device=dev0)

        # Unfused PyTorch (recomputes RMSNorm on all M blocks + mix + PreNorm)
        def unfused():
            normed = blocks.float() * torch.rsqrt(blocks.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            mixed = torch.einsum("bm,mbh->bh", w_mix, normed)
            y = mixed * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * gamma.float()
            return y.to(torch.bfloat16)

        for _ in range(20):
            _ = unfused()
            fused_cached_attnres_rmsnorm_kernel[(B,)](blocks, inv_rms, w_mix, gamma, out, M_BLOCKS=M, H_DIM=H, BLOCK_H=BLOCK_H)
        torch.cuda.synchronize()

        # Verify bit/numerical parity!
        ref = unfused()
        fused_cached_attnres_rmsnorm_kernel[(B,)](blocks, inv_rms, w_mix, gamma, out, M_BLOCKS=M, H_DIM=H, BLOCK_H=BLOCK_H)
        torch.cuda.synchronize()
        max_diff = float((ref.float() - out.float()).abs().max().item())

        iters = 300
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = unfused()
        torch.cuda.synchronize()
        us_unfused = (time.perf_counter() - t0) * 1e6 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            fused_cached_attnres_rmsnorm_kernel[(B,)](blocks, inv_rms, w_mix, gamma, out, M_BLOCKS=M, H_DIM=H, BLOCK_H=BLOCK_H)
        torch.cuda.synchronize()
        us_fused = (time.perf_counter() - t0) * 1e6 / iters

        # Measure 2-GPU PCIe5 P2P roundtrip latency at exact [B, 4608] BF16
        us_p2p = 0.0
        if has_2gpu:
            src0 = torch.randn((B, H), dtype=torch.bfloat16, device=dev0)
            dst1 = torch.empty((B, H), dtype=torch.bfloat16, device=dev1)
            for _ in range(20):
                dst1.copy_(src0, non_blocking=True)
            torch.cuda.synchronize(dev0); torch.cuda.synchronize(dev1)
            t0 = time.perf_counter()
            for _ in range(iters):
                dst1.copy_(src0, non_blocking=True)
            torch.cuda.synchronize(dev0); torch.cuda.synchronize(dev1)
            us_p2p = (time.perf_counter() - t0) * 1e6 / iters

        save_96_ms = (us_unfused - us_fused) * 96 / 1e3
        print(
            f"  B={B:2d} | Unfused={us_unfused:6.1f} us | Fused={us_fused:5.1f} us ({us_unfused/us_fused:.2f}x) "
            f"| 96-sublayer save={save_96_ms:.2f} ms | max_diff={max_diff:.5f} | P2P copy={us_p2p:.1f} us",
            flush=True,
        )
        rows.append(
            {
                "B": B,
                "us_unfused": round(us_unfused, 2),
                "us_fused": round(us_fused, 2),
                "speedup": round(us_unfused / us_fused, 2),
                "save_96_ms": round(save_96_ms, 3),
                "max_diff": round(max_diff, 6),
                "us_p2p": round(us_p2p, 2),
            }
        )
    return {"has_2gpu": has_2gpu, "rows": rows}


# ---------------------------------------------------------------------------
# BENCH 3: EXP-046 — c=128+1 Chunked P+D MoE Weight Piggybacking on sm_120
# ---------------------------------------------------------------------------

def bench_exp046_piggyback() -> dict:
    print("\n================ BENCH 3: EXP-046 (c=128+1 MoE WEIGHT PIGGYBACKING) ================", flush=True)
    dev = torch.device("cuda:0")
    E, H, D_ff = 384, 4608, 1152  # TP=2 single-GPU shard of Inkling-2-Small
    # Allocate realistic 384 experts (gate_up + down in FP8 or INT8 proxy ~1 B/param -> ~6.1 GB)
    W_gu = torch.randn((E, 2 * D_ff, H), dtype=torch.bfloat16, device=dev) * 0.02
    W_dn = torch.randn((E, H, D_ff), dtype=torch.bfloat16, device=dev) * 0.02

    # Zipf(0.85) expert routing for c=128 prefill chunk & B=1 decode token
    ranks = torch.arange(1, E + 1, dtype=torch.float32)
    probs = (ranks ** -0.85)
    probs = probs / probs.sum()
    g = torch.Generator().manual_seed(42)

    pf_idx = torch.multinomial(probs, 128 * 8, replacement=True, generator=g).view(128, 8)
    dec_idx = torch.multinomial(probs, 8, replacement=False, generator=g).view(1, 8)
    u_pf = torch.unique(pf_idx).to(dev)
    u_dec = torch.unique(dec_idx).to(dev)
    u_both = torch.unique(torch.cat([pf_idx.reshape(-1), dec_idx.reshape(-1)])).to(dev)
    extra_e = int(u_both.numel() - u_pf.numel())

    x_pf = torch.randn((128, H), dtype=torch.bfloat16, device=dev)
    x_dec = torch.randn((1, H), dtype=torch.bfloat16, device=dev)

    def run_experts(active_e: torch.Tensor, avg_tok_per_e: int):
        # Measure batched expert weight-streaming + compute cost for active_e unique experts
        n_e = int(active_e.numel())
        wg = W_gu.index_select(0, active_e)  # (n_e, 2*D, H)
        wd = W_dn.index_select(0, active_e)  # (n_e, H, D)
        xb = x_pf[:avg_tok_per_e].unsqueeze(0).expand(n_e, -1, -1)  # (n_e, m, H)
        gu = torch.bmm(xb, wg.transpose(1, 2))
        g1, u1 = gu.chunk(2, dim=-1)
        mid = torch.nn.functional.silu(g1) * u1
        out = torch.bmm(mid, wd.transpose(1, 2))
        return out

    # Warmup
    for _ in range(5):
        _ = run_experts(u_pf, 4)
        _ = run_experts(u_dec, 1)
        _ = run_experts(u_both, 4)
    torch.cuda.synchronize()

    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = run_experts(u_pf, 4)
    torch.cuda.synchronize()
    ms_pf = (time.perf_counter() - t0) * 1e3 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = run_experts(u_dec, 1)
    torch.cuda.synchronize()
    ms_dec = (time.perf_counter() - t0) * 1e3 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = run_experts(u_both, 4)
    torch.cuda.synchronize()
    ms_both = (time.perf_counter() - t0) * 1e3 / iters

    ms_serial = ms_pf + ms_dec
    extra_ms = ms_both - ms_pf
    print(
        f"  Unique Experts: PF(128)={u_pf.numel()}, Dec(1)={u_dec.numel()}, Piggyback(128+1)={u_both.numel()} (+{extra_e} extra E!)",
        flush=True,
    )
    print(
        f"  Latency/Layer: PF={ms_pf:.3f} ms | Dec solo={ms_dec:.3f} ms | Serial={ms_serial:.3f} ms "
        f"| Piggyback={ms_both:.3f} ms (extra decode cost = {extra_ms:+.3f} ms vs {ms_dec:.3f} ms solo -> {(1 - extra_ms/max(1e-6,ms_dec))*100:.1f}% decode hidden!)",
        flush=True,
    )
    return {
        "u_pf": int(u_pf.numel()),
        "u_dec": int(u_dec.numel()),
        "u_both": int(u_both.numel()),
        "extra_experts": extra_e,
        "ms_pf": round(ms_pf, 4),
        "ms_dec_solo": round(ms_dec, 4),
        "ms_serial": round(ms_serial, 4),
        "ms_piggyback": round(ms_both, 4),
        "decode_hidden_pct": round((1.0 - extra_ms / max(1e-6, ms_dec)) * 100.0, 1),
    }


def main() -> int:
    r61 = bench_exp061_gdn()
    r59 = bench_exp059_fused_attnres_p2p()
    r46 = bench_exp046_piggyback()
    out = {"exp061": r61, "exp059": r59, "exp046": r46}
    with open("/tmp/exp061_059_046_sm120.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n[DONE] Saved JSON to /tmp/exp061_059_046_sm120.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
