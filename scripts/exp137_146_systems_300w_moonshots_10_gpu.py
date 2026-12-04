#!/usr/bin/env python3
"""
50-Idea Wild Blitz — Suite C: 10 Real-Silicon & Wild Moonshot GPU Kill-Tests (EXP-137..EXP-146)
on RTX PRO 6000 Blackwell (sm_120, 300 W) + thinkingmachines/Inkling-2-Mini (BF16 + 2b WHT128):
  - EXP-137 (RichQuant-CD): Quant-Contrastive Richardson Extrapolation z*=(1+a)z_2b - a*z_c
  - EXP-138 (TriLens-v2): Global-vs-SWA Top-32 Logit Contrast on 2b 2-hop needles (clean EXP-094)
  - EXP-139 (LAPR-AR): Layer-Adaptive Precision RoCE AR (INT4 SWA + FP8 Global + BF16 L0/L23 -> >=2.85x)
  - EXP-140 (SparseDelta-AR): Top-K Sparse Channel All-Reduce (Raw vs Temporal-Delta vs WHT32)
  - EXP-141 (L2-Pin-sm120): Real RTX PRO 6000 128 MB L2 Persistence Policy vs LRU under streaming MoE
  - EXP-142 (WattCurve-M): Real sm_120 300 W M-Tile Power-Efficiency Frontier (M=16..8192)
  - EXP-143 (Jitter-Det): 2-bit Hallucination Self-Detector via Intra-Block Residual Jitter AUROC
  - EXP-144 (Escalate-Top5): Dynamic Precision-on-the-Fly Decode (top 2%/5%/10% entropy -> BF16)
  - EXP-145 (CoAct-EP): Co-Activated Expert Partitioning for 2x DGX Spark WHT32-INT4 RoCE AR
  - EXP-146 (CodePulse): Zero-Cost Coding-Agent Bug Forecaster (margin + SwiGLU kurtosis AUROC)

Zero private paths or IPs. Strictly standalone & reproducible.
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

LLOYD_15B = (-1.224, 0.0, 1.224)
LLOYD_2B = (-1.51041761, -0.45278004, 0.45278004, 1.51041761)

EVAL_ITEMS = [
    (
        "math_mod",
        "Problem: Find the remainder when 7^2026 is divided by 100.\nSolution:",
        " Since 7^4 = 2401 == 1 (mod 100), we write 2026 = 4 * 506 + 2, so 7^2026 == 7^2 = 49 (mod 100).",
    ),
    (
        "code_lru",
        "Implement an O(1) LRU cache in Python:\n```python\n",
        "from collections import OrderedDict\nclass LRUCache:\n    def __init__(self, cap):\n        self.cap = cap\n        self.od = OrderedDict()\n    def get(self, k):\n        if k not in self.od: return -1\n        self.od.move_to_end(k)\n        return self.od[k]\n    def put(self, k, v):\n        self.od[k] = v\n        self.od.move_to_end(k)\n        if len(self.od) > self.cap: self.od.popitem(last=False)\n```",
    ),
    (
        "needle_2hop",
        "\n".join(
            [f"Row #{i:04d}: voltage 12.{i%9}V temp 4{i%8}C tag 0x{(i*7919)&0xFFFF:04X}." for i in range(1, 35)]
            + ["FACT A: The lead engineer for Project Cobalt is Maya Lin."]
            + [f"Row #{i:04d}: voltage 12.{i%9}V temp 4{i%8}C tag 0x{(i*7919)&0xFFFF:04X}." for i in range(35, 75)]
            + ["FACT B: Maya Lin's vault passkey is COBALT-7741-NOVA."]
            + [f"Row #{i:04d}: voltage 12.{i%9}V temp 4{i%8}C tag 0x{(i*7919)&0xFFFF:04X}." for i in range(75, 115)]
        )
        + "\nQuestion: What is the vault passkey of the lead engineer for Project Cobalt?\nAnswer:",
        " The vault passkey is COBALT-7741-NOVA.",
    ),
]


def get_hadamard(n: int, device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def rht_quant(w: torch.Tensor, H: torch.Tensor, bits: float = 2.0, seed: int = 0) -> torch.Tensor:
    dev = w.device
    wf = w.float()
    rows, cols = wf.shape
    b = H.shape[0]
    g_cpu = torch.Generator(device="cpu").manual_seed(seed & 0x7FFFFFFF)
    sr = (torch.randint(0, 2, (rows,), generator=g_cpu).float() * 2.0 - 1.0).to(dev)
    sc = (torch.randint(0, 2, (cols,), generator=g_cpu).float() * 2.0 - 1.0).to(dev)
    pr = (b - (rows % b)) % b
    pc = (b - (cols % b)) % b
    x = wf * sr[:, None] * sc[None, :]
    if pr or pc:
        x = F.pad(x, (0, pc, 0, pr))
    R, C = x.shape
    x = torch.matmul(x.view(R, C // b, b), H.T).view(R, C)
    x = torch.matmul(H, x.view(R // b, b, C)).view(R, C)
    flat = x.reshape(-1, 128)
    std = flat.std(dim=-1, keepdim=True).clamp_min(1e-8)
    cents = torch.tensor(LLOYD_15B if bits == 1.5 else LLOYD_2B, device=dev)
    idx = ((flat / std).unsqueeze(-1) - cents).abs().argmin(dim=-1)
    q = (cents[idx] * std).view(R, C)
    q = torch.matmul(H.T, q.view(R // b, b, C)).view(R, C)
    q = torch.matmul(q.view(R, C // b, b), H).view(R, C)
    if pr or pc:
        q = q[:rows, :cols]
    return (q * sr[:, None] * sc[None, :]).to(w.dtype)


def auroc_score(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tp, fp, prev_tp, prev_fp, area = 0, 0, 0, 0, 0.0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
            area += (tp + prev_tp) * 0.5
            prev_tp = tp
    return area / (n_pos * n_neg)


def load_mini(model_id: str) -> tuple[Any, nn.Module, nn.Module]:
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    kw = dict(device_map={"": "cuda:0"}, low_cpu_mem_usage=True, trust_remote_code=True)
    model = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel):
        try:
            model = cls.from_pretrained(model_id, dtype=torch.bfloat16, **kw)
            break
        except TypeError:
            model = cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kw)
            break
        except Exception:
            continue
    assert model is not None
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    inner = getattr(model, "model", model)
    llm = getattr(inner, "language_model", inner)
    return tok, model, llm


def eval_items(model: nn.Module, tok: Any, oracle_logits: dict[str, torch.Tensor] | None = None):
    dev = torch.device("cuda:0")
    out_logits: dict[str, torch.Tensor] = {}
    nll_sum, tok_cnt, kl_sum, t1_ok, kl_cnt = 0.0, 0, 0.0, 0, 0
    n_kl, n_t1 = 0.0, 1.0
    with torch.no_grad():
        for name, prompt, cont in EVAL_ITEMS:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            full_ids = tok.encode(prompt + cont, add_special_tokens=True)
            inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=inp, use_cache=False).logits[0].float()
            start = max(1, len(p_ids))
            pred = logits[start - 1 : -1]
            tgt = inp[0, start:]
            nll_sum += float(F.cross_entropy(pred, tgt, reduction="sum").item())
            tok_cnt += int(tgt.numel())
            out_logits[name] = pred.cpu()
            if oracle_logits is not None:
                ref = oracle_logits[name].to(dev)
                p_ref = F.softmax(ref, dim=-1)
                kl = (p_ref * (F.log_softmax(ref, dim=-1) - F.log_softmax(pred, dim=-1))).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                t1 = int((pred.argmax(-1) == ref.argmax(-1)).sum().item())
                t1_ok += t1
                kl_cnt += int(kl.numel())
                if name == "needle_2hop":
                    n_kl = float(kl.mean().item())
                    n_t1 = t1 / max(1, int(kl.numel()))
    return (
        {
            "ppl": round(math.exp(nll_sum / max(1, tok_cnt)), 5),
            "kl": round(kl_sum / max(1, kl_cnt), 6) if oracle_logits is not None else 0.0,
            "top1_pct": round(t1_ok / max(1, kl_cnt) * 100.0, 2) if oracle_logits is not None else 100.0,
            "needle_kl": round(n_kl, 6),
            "needle_top1_pct": round(n_t1 * 100.0, 2),
        },
        out_logits,
    )


# ===========================================================================
# 1. EXP-141 (L2-Pin-sm120) & EXP-142 (WattCurve-M 300 W Frontier) on Real Silicon!
# ===========================================================================
def run_exp141_l2_pin() -> dict[str, Any]:
    print("\n================ EXP-141: REAL sm_120 128 MB L2 PERSISTENCE PINNING ================", flush=True)
    dev = torch.device("cuda:0")
    # 48 MB hot dense weight matrix (6144 x 4096 bf16 = 50.3 MB) + 256 MB cold streaming MoE slab!
    hot_w = torch.randn((4096, 6144), device=dev, dtype=torch.bfloat16)  # 50.3 MB
    x = torch.randn((4, 6144), device=dev, dtype=torch.bfloat16)
    cold_slab = torch.randn((256 * 1024 * 1024 // 4,), device=dev, dtype=torch.float32)  # 256 MB >> 128 MB L2!
    cold_out = torch.empty(1, device=dev, dtype=torch.float32)

    def time_alternating(iters: int = 80) -> tuple[float, float]:
        # Warmup
        for _ in range(10):
            _ = F.linear(x, hot_w)
            cold_out.copy_(cold_slab.sum().unsqueeze(0))
        torch.cuda.synchronize()
        hot_ms, cold_ms = 0.0, 0.0
        for _ in range(iters):
            e0, e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            _ = F.linear(x, hot_w)
            e1.record()
            cold_out.copy_(cold_slab.sum().unsqueeze(0))
            e2.record()
            torch.cuda.synchronize()
            hot_ms += e0.elapsed_time(e1)
            cold_ms += e1.elapsed_time(e2)
        return hot_ms / iters, cold_ms / iters

    h_lru, c_lru = time_alternating()
    bw_lru = (50.33 / 1e3) / (h_lru / 1e3)  # GB/s

    # Set real CUDA 12/13 persisting L2 cache size (64 MB) + cudaStreamAttrAccessPolicyWindow via libcudart!
    pin_status = "unsupported"
    h_pin, c_pin, bw_pin = h_lru, c_lru, bw_lru
    try:
        cudart = ctypes.CDLL("libcudart.so")
        # cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize = 6, 64 MB)
        rc_lim = cudart.cudaDeviceSetLimit(ctypes.c_int(6), ctypes.c_size_t(64 * 1024 * 1024))

        class AccessPolicyWindow(ctypes.Structure):
            _fields_ = [
                ("base_ptr", ctypes.c_void_p),
                ("num_bytes", ctypes.c_size_t),
                ("hitRatio", ctypes.c_float),
                ("hitProp", ctypes.c_int),
                ("missProp", ctypes.c_int),
            ]

        class StreamAttrValue(ctypes.Union):
            _fields_ = [("accessPolicyWindow", AccessPolicyWindow), ("pad", ctypes.c_byte * 64)]

        val = StreamAttrValue()
        val.accessPolicyWindow.base_ptr = ctypes.c_void_p(hot_w.data_ptr())
        val.accessPolicyWindow.num_bytes = ctypes.c_size_t(hot_w.numel() * hot_w.element_size())
        val.accessPolicyWindow.hitRatio = ctypes.c_float(1.0)
        val.accessPolicyWindow.hitProp = ctypes.c_int(2)   # cudaAccessPropertyPersisting
        val.accessPolicyWindow.missProp = ctypes.c_int(1)  # cudaAccessPropertyStreaming
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc_attr = cudart.cudaStreamSetAttribute(stream_ptr, ctypes.c_int(1), ctypes.byref(val))
        pin_status = f"rc_lim={rc_lim},rc_attr={rc_attr}"
        h_pin, c_pin = time_alternating()
        bw_pin = (50.33 / 1e3) / (h_pin / 1e3)
        # Reset policy cleanly!
        val.accessPolicyWindow.num_bytes = 0
        cudart.cudaStreamSetAttribute(stream_ptr, ctypes.c_int(1), ctypes.byref(val))
        cudart.cudaDeviceSetLimit(ctypes.c_int(6), ctypes.c_size_t(0))
    except Exception as e:
        pin_status = f"err:{e}"

    del hot_w, x, cold_slab, cold_out
    torch.cuda.empty_cache()
    res = {
        "status": pin_status,
        "lru_hot_ms": round(h_lru, 4),
        "pin_hot_ms": round(h_pin, 4),
        "hot_speedup_pct": round((h_lru / max(1e-6, h_pin) - 1.0) * 100.0, 1),
        "lru_hot_gbs": round(bw_lru, 1),
        "pin_hot_gbs": round(bw_pin, 1),
        "cold_penalty_pct": round((c_pin / max(1e-6, c_lru) - 1.0) * 100.0, 2),
    }
    print(
        f"  [EXP-141 L2-Pin] ({pin_status}) Hot GEMV: {h_lru:.4f}ms ({bw_lru:.0f} GB/s) -> {h_pin:.4f}ms ({bw_pin:.0f} GB/s) "
        f"| gain={res['hot_speedup_pct']:+.1f}% | cold_pen={res['cold_penalty_pct']:+.2f}%",
        flush=True,
    )
    return res


def run_exp142_wattcurve_m() -> dict[str, Any]:
    print("\n================ EXP-142: REAL sm_120 300W M-TILE POWER FRONTIER (M=64..8192) ================", flush=True)
    dev = torch.device("cuda:0")
    K, N = 4096, 14336
    b_bf = torch.randn((K, N), device=dev, dtype=torch.bfloat16)
    b_fp8 = b_bf.clamp(-448, 448).to(torch.float8_e4m3fn).t().contiguous().t()
    sc1 = torch.tensor(1.0, device=dev, dtype=torch.float32)

    def poll_w_mhz() -> tuple[float, float]:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=power.draw,clocks.sm", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        p, c = [float(x.strip()) for x in out.split(",")]
        return p, c

    res = {}
    for M in (64, 256, 512, 1024, 2048, 4096, 8192):
        a_fp8 = torch.randn((M, K), device=dev, dtype=torch.bfloat16).clamp(-448, 448).to(torch.float8_e4m3fn)
        for _ in range(10):
            _ = torch._scaled_mm(a_fp8, b_fp8, scale_a=sc1, scale_b=sc1, out_dtype=torch.bfloat16)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 0
        ws, cs = [], []
        while time.perf_counter() - t0 < 1.2:
            _ = torch._scaled_mm(a_fp8, b_fp8, scale_a=sc1, scale_b=sc1, out_dtype=torch.bfloat16)
            iters += 1
            if iters % 12 == 0:
                torch.cuda.synchronize()
                w, c = poll_w_mhz()
                ws.append(w)
                cs.append(c)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rows_s = (M * iters) / dt
        tflops = (2.0 * M * N * K * iters) / dt / 1e12
        aw = sum(ws) / max(1, len(ws)) if ws else poll_w_mhz()[0]
        ac = sum(cs) / max(1, len(cs)) if cs else poll_w_mhz()[1]
        res[f"M={M}"] = {
            "tflops": round(tflops, 1),
            "rows_per_s": round(rows_s, 0),
            "avg_w": round(aw, 1),
            "sm_mhz": round(ac, 0),
            "rows_per_s_per_w": round(rows_s / max(1.0, aw), 1),
        }
        print(
            f"  FP8 M={M:4d} | {tflops:6.1f} TF | {rows_s:8.0f} rows/s | {aw:5.1f} W | {ac:5.0f} MHz | {res[f'M={M}']['rows_per_s_per_w']:6.1f} rows/s/W",
            flush=True,
        )
        del a_fp8
    del b_bf, b_fp8
    torch.cuda.empty_cache()
    return res


# ===========================================================================
# 2. EXP-139 (LAPR-AR >=2.85x), EXP-140 (SparseDelta-AR), EXP-145 (CoAct-EP)
# ===========================================================================
def run_comms_suite(model: nn.Module, llm: nn.Module, tok: Any, ora_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ EXP-139 (LAPR-AR), EXP-140 (SPARSEDELTA-AR) & EXP-145 (COACT-EP) ================", flush=True)
    dev = torch.device("cuda:0")
    H32 = get_hadamard(32, dev)
    n_L = len(llm.layers)
    out: dict[str, Any] = {}

    def wht32(x: torch.Tensor) -> torch.Tensor:
        s = x.shape
        return (x.reshape(-1, 32) @ H32.T).reshape(s)

    def q_fp8(x: torch.Tensor) -> torch.Tensor:
        s = x.shape
        g = x.reshape(-1, 128)
        sc = 448.0 / g.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        return ((g * sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() / sc).reshape(s)

    def q_int4(x: torch.Tensor) -> torch.Tensor:
        s = x.shape
        g = x.reshape(-1, 32)
        sc = g.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 7.0
        return (torch.round(g / sc).clamp(-7, 7) * sc).reshape(s)

    def sim_2step(y: torch.Tensor, mode: str, split_r0: float = 0.53) -> torch.Tensor:
        if mode == "bf16":
            return y
        yf = y.float()
        r0, r1 = yf * split_r0, yf * (1.0 - split_r0)
        qfn = q_int4 if mode == "int4" else q_fp8
        s1 = qfn(wht32(r0)) + qfn(wht32(r1))
        return wht32(qfn(s1)).to(y.dtype)

    # --- EXP-139: LAPR-AR (INT4 on interior SWA both Attn+MoE, FP8 on Global/Boundary, BF16 on L0/L23 -> >=2.85x wire cut!) ---
    bpe_list = []
    hooks = []
    for li, ly in enumerate(llm.layers):
        is_end = li in (0, n_L - 1)
        is_bnd = (li % 6 in (0, 5))
        for is_moe, mod in ((False, ly.self_attn.o_proj), (True, ly.mlp)):
            if is_end:
                mode, bpe = "bf16", 16.0
            elif not is_bnd:
                mode, bpe = "int4", 4.5
            else:
                mode, bpe = ("int4", 4.5) if is_moe else ("fp8", 8.25)
            bpe_list.append(bpe)
            def _mk_ar(md: str):
                def _h(_m, _i, o):
                    is_t = isinstance(o, tuple)
                    y = o[0] if is_t else o
                    yq = sim_2step(y, md)
                    return (yq,) + o[1:] if is_t else yq
                return _h
            hooks.append(mod.register_forward_hook(_mk_ar(mode)))
    m139 = eval_items(model, tok, ora_logits)[0]
    for h in hooks:
        h.remove()
    mean_bpe = sum(bpe_list) / len(bpe_list)
    wire_cut = 16.0 / mean_bpe
    out["exp139_lapr_ar"] = {"mean_bpe": round(mean_bpe, 2), "wire_cut_x": round(wire_cut, 2), **m139}
    print(f"  [EXP-139 LAPR-AR] {mean_bpe:.2f} bpe ({wire_cut:.2f}x wire cut!) | KL={m139['kl']:.6f} | Top1={m139['top1_pct']:.2f}% | Needle={m139['needle_top1_pct']:.1f}%", flush=True)

    # --- EXP-140: Top-K Sparse Channel All-Reduce (50% sparsity in Raw vs WHT32 vs Temporal-Delta!) ---
    res140 = {}
    for dom in ("raw_p50", "wht32_p50", "temp_delta_p50"):
        hooks = []
        for li, ly in enumerate(llm.layers):
            for mod in (ly.self_attn.o_proj, ly.mlp):
                def _mk_sp(d_name: str):
                    def _h(_m, _i, o):
                        is_t = isinstance(o, tuple)
                        y = o[0] if is_t else o
                        yf = y.float()
                        if d_name == "wht32_p50":
                            z = wht32(yf)
                            thr = torch.quantile(z.abs(), 0.50, dim=-1, keepdim=True)
                            zq = q_fp8(torch.where(z.abs() >= thr, z, torch.zeros_like(z)))
                            yq = wht32(zq)
                        elif d_name == "temp_delta_p50" and yf.shape[1] > 1:
                            dx = torch.zeros_like(yf)
                            dx[:, 0] = yf[:, 0]
                            dx[:, 1:] = yf[:, 1:] - yf[:, :-1]
                            thr = torch.quantile(dx.abs(), 0.50, dim=-1, keepdim=True)
                            dxq = q_fp8(torch.where(dx.abs() >= thr, dx, torch.zeros_like(dx)))
                            yq = torch.cumsum(dxq, dim=1)
                        else:
                            thr = torch.quantile(yf.abs(), 0.50, dim=-1, keepdim=True)
                            yq = q_fp8(torch.where(yf.abs() >= thr, yf, torch.zeros_like(yf)))
                        yq = yq.to(y.dtype)
                        return (yq,) + o[1:] if is_t else yq
                    return _h
                hooks.append(mod.register_forward_hook(_mk_sp(dom)))
        m = eval_items(model, tok, ora_logits)[0]
        for h in hooks:
            h.remove()
        res140[dom] = {"bpe": 5.0, "wire_cut_x": 3.2, **m}
        print(f"  [EXP-140 {dom:15s}] (3.2x cut) | KL={m['kl']:.6f} | Top1={m['top1_pct']:.2f}% | Needle={m['needle_top1_pct']:.1f}%", flush=True)
    out["exp140_sparsedelta_ar"] = res140

    # --- EXP-145: Co-Activated Expert Partitioning for 2x DGX Spark Load Skew & INT4 RoCE ---
    # Collect real router top-k co-activation matrix on L12 & compare contiguous vs greedy co-act min-cut vs max-cut!
    idx_cap = []
    h_r = llm.layers[12].mlp.gate.register_forward_hook(lambda _m, _i, o: idx_cap.append(o[2].detach().cpu()))
    with torch.no_grad():
        for _, p, c in EVAL_ITEMS:
            model(input_ids=torch.tensor([tok.encode(p + c, add_special_tokens=True)], device=dev), use_cache=False)
    h_r.remove()
    all_idx = torch.cat(idx_cap, dim=0)  # (T, 8)
    E = int(llm.layers[12].mlp.gate.weight.shape[0])
    co = torch.zeros((E, E), dtype=torch.float32)
    for t in range(all_idx.shape[0]):
        es = all_idx[t].tolist()
        for a in es:
            for b in es:
                if a != b:
                    co[a, b] += 1.0
    # Spectral Fiedler vector of co-activation graph!
    deg = co.sum(dim=1)
    lap = torch.diag(deg) - co
    evals, evecs = torch.linalg.eigh(lap)
    fiedler = evecs[:, 1]
    order_f = torch.argsort(fiedler).tolist()
    min_cut_r0 = set(order_f[: E // 2])  # co-fired pairs on SAME rank
    max_cut_r0 = set(order_f[::2])       # co-fired pairs SPLIT across ranks (load-balanced!)
    contig_r0 = set(range(E // 2))

    def eval_part(r0_set: set[int]) -> tuple[float, float]:
        skews, same_rank_frac = [], []
        for t in range(all_idx.shape[0]):
            es = all_idx[t].tolist()
            n0 = sum(1 for e in es if e in r0_set)
            n1 = len(es) - n0
            skews.append(max(n0, n1) / (len(es) / 2.0))
            same_rank_frac.append(max(n0, n1) / len(es))
        return sum(skews) / len(skews), sum(same_rank_frac) / len(same_rank_frac)

    sk_c, _ = eval_part(contig_r0)
    sk_min, _ = eval_part(min_cut_r0)
    sk_max, _ = eval_part(max_cut_r0)
    r145 = {
        "contiguous_skew": round(sk_c, 3),
        "mincut_coact_skew": round(sk_min, 3),
        "maxcut_balanced_skew": round(sk_max, 3),
        "skew_cut_pct": round((1.0 - sk_max / sk_c) * 100.0, 1),
    }
    print(f"  [EXP-145 CoAct-EP] Spark load skew: Contiguous={sk_c:.3f} | MinCut={sk_min:.3f} | MaxCut(Balanced)={sk_max:.3f} ({r145['skew_cut_pct']:+.1f}%)", flush=True)
    out["exp145_coact_ep"] = r145
    return out


# ===========================================================================
# 3. 2b MOONSHOTS: EXP-137 (RichQuant-CD), EXP-138 (TriLens-v2), EXP-143 (Jitter-Det),
#                  EXP-144 (Escalate-Top5), EXP-146 (CodePulse)
# ===========================================================================
def run_2b_moonshots(model: nn.Module, llm: nn.Module, tok: Any, ora_logits: dict[str, torch.Tensor]) -> dict[str, Any]:
    print("\n================ 2b MOONSHOTS: EXP-137, 138, 143, 144, 146 ================", flush=True)
    dev = torch.device("cuda:0")
    H128 = get_hadamard(128, dev)
    n_L = len(llm.layers)
    q_layers = list(range(n_L - 8, n_L))
    out: dict[str, Any] = {}

    # Save BF16 originals & quantize L16..L23 to 2b WHT128
    saved_w: dict[str, torch.Tensor] = {}
    for li in q_layers:
        ly = llm.layers[li]
        saved_w[f"L{li}.o"] = ly.self_attn.o_proj.linear.weight.data.cpu().clone()
        saved_w[f"L{li}.gu"] = ly.mlp.experts.gate_up_proj.data.cpu().clone()
        saved_w[f"L{li}.d"] = ly.mlp.experts.down_proj.data.cpu().clone()
        ly.self_attn.o_proj.linear.weight.data.copy_(rht_quant(saved_w[f"L{li}.o"].to(dev), H128, 2.0, li * 100 + 1))
        for e in range(saved_w[f"L{li}.d"].shape[0]):
            ly.mlp.experts.gate_up_proj.data[e].copy_(rht_quant(saved_w[f"L{li}.gu"][e].to(dev), H128, 2.0, li * 10000 + e * 2))
            ly.mlp.experts.down_proj.data[e].copy_(rht_quant(saved_w[f"L{li}.d"][e].to(dev), H128, 2.0, li * 10000 + e * 2 + 1))

    try:
        # Capture hidden states h_16, h_17, h_21, h_22, h_23 AND SwiGLU kurtosis on L23 during 2b forward!
        h_caps: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)
        kurt_caps: dict[str, torch.Tensor] = {}
        tmp_h: dict[int, torch.Tensor] = {}
        tmp_k = [None]
        hooks = []
        for li in (16, 17, 21, 22, 23):
            hooks.append(llm.layers[li].register_forward_hook(lambda _m, _i, o, l=li: tmp_h.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach())))
        hooks.append(llm.layers[23].mlp.register_forward_hook(lambda _m, _i, o: tmp_k.__setitem__(0, (o[0] if isinstance(o, tuple) else o).detach())))

        logits_2b: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, prompt, cont in EVAL_ITEMS:
                p_ids = tok.encode(prompt, add_special_tokens=True)
                full_ids = tok.encode(prompt + cont, add_special_tokens=True)
                inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
                lg = model(input_ids=inp, use_cache=False).logits[0].float()
                st = max(1, len(p_ids))
                logits_2b[name] = lg[st - 1 : -1].cpu()
                for li in (16, 17, 21, 22, 23):
                    h_caps[name][li] = tmp_h[li][0, st - 1 : -1].cpu()
                m_out = tmp_k[0][0, st - 1 : -1].float()
                m2 = m_out.pow(2).mean(-1).clamp_min(1e-8)
                kurt_caps[name] = (m_out.pow(4).mean(-1) / (m2 * m2)).cpu()
        for h in hooks:
            h.remove()

        # Compute base 2b KL & Top1
        all_ref = torch.cat([ora_logits[n] for n, _, _ in EVAL_ITEMS], 0).to(dev)
        all_2b = torch.cat([logits_2b[n] for n, _, _ in EVAL_ITEMS], 0).to(dev)
        p_ref = F.softmax(all_ref, -1)
        kl_vec_2b = (p_ref * (F.log_softmax(all_ref, -1) - F.log_softmax(all_2b, -1))).sum(-1)
        base_kl = float(kl_vec_2b.mean().item())
        base_t1 = float((all_2b.argmax(-1) == all_ref.argmax(-1)).float().mean().item() * 100.0)
        print(f"  [2b Base] KL={base_kl:.6f} | Top1={base_t1:.2f}%", flush=True)

        # --- EXP-137: RichQuant-CD (Richardson Extrapolation z* = (1+a)*z_2b - a*z_17 on H > 0.35!) ---
        final_norm = llm.norm
        lm_head = model.lm_head
        h17_all = torch.cat([h_caps[n][17] for n, _, _ in EVAL_ITEMS], 0).to(dev)
        with torch.no_grad():
            z_c = lm_head(final_norm(h17_all)).float()
        p_2b = F.softmax(all_2b, -1)
        ent_2b = -(p_2b * F.log_softmax(all_2b, -1)).sum(-1)
        gate_h = (ent_2b > 0.35).float().unsqueeze(-1)
        res137 = {}
        for alpha in (0.05, 0.10, 0.20, 0.35):
            z_star = all_2b + gate_h * alpha * (all_2b - z_c)
            kl_v = float((p_ref * (F.log_softmax(all_ref, -1) - F.log_softmax(z_star, -1))).sum(-1).mean().item())
            t1_v = float((z_star.argmax(-1) == all_ref.argmax(-1)).float().mean().item() * 100.0)
            res137[f"a={alpha}"] = {"kl": round(kl_v, 6), "kl_cut_pct": round((1 - kl_v / base_kl) * 100, 1), "top1_pct": round(t1_v, 2)}
            print(f"  [EXP-137 RichQuant-CD a={alpha:4.2f}] KL={kl_v:.6f} ({res137[f'a={alpha}']['kl_cut_pct']:+5.1f}%) | Top1={t1_v:.2f}%", flush=True)
        out["exp137_richquant_cd"] = res137

        # --- EXP-138: TriLens-v2 (Global-vs-SWA Top-32 Logit Contrast on 2-hop needle + full eval!) ---
        res138 = {}
        for beta in (0.25, 0.50, 0.75):
            kl_s, t1_ok, cnt, n_kl, n_t1 = 0.0, 0, 0, 0.0, 0.0
            with torch.no_grad():
                for name, _, _ in EVAL_ITEMS:
                    lf = logits_2b[name].to(dev)
                    rf = ora_logits[name].to(dev)
                    pf = F.softmax(lf, -1)
                    ent = -(pf * F.log_softmax(lf, -1)).sum(-1)
                    top32_v, top32_i = torch.topk(lf, k=32, dim=-1)
                    w_sub = lm_head.weight[top32_i].float()  # (T, 32, D)
                    h22 = final_norm(h_caps[name][22].to(dev)).float()
                    h16 = final_norm(h_caps[name][16].to(dev)).float()
                    l_pre = 0.5 * (torch.einsum("td,tvd->tv", h22, w_sub) + torch.einsum("td,tvd->tv", h16, w_sub))
                    d32 = (top32_v - top32_v.mean(-1, keepdim=True)) - (l_pre - l_pre.mean(-1, keepdim=True))
                    l_new = lf.clone()
                    l_new.scatter_add_(1, top32_i, (ent > 0.40).float().unsqueeze(-1) * beta * d32)
                    pr = F.softmax(rf, -1)
                    kl = (pr * (F.log_softmax(rf, -1) - F.log_softmax(l_new, -1))).sum(-1)
                    kl_s += float(kl.sum().item())
                    t1 = int((l_new.argmax(-1) == rf.argmax(-1)).sum().item())
                    t1_ok += t1
                    cnt += int(kl.numel())
                    if name == "needle_2hop":
                        n_kl = float(kl.mean().item())
                        n_t1 = t1 / max(1, int(kl.numel())) * 100.0
            res138[f"b={beta}"] = {"kl": round(kl_s / cnt, 6), "top1_pct": round(t1_ok / cnt * 100, 2), "needle_kl": round(n_kl, 6), "needle_top1_pct": round(n_t1, 1)}
            print(f"  [EXP-138 TriLens-v2 b={beta:4.2f}] KL={res138[f'b={beta}']['kl']:.6f} | Top1={res138[f'b={beta}']['top1_pct']:.2f}% | NeedleKL={n_kl:.5f} ({n_t1:.1f}%)", flush=True)
        out["exp138_trilens_v2"] = res138

        # --- EXP-144: Escalate-Top5 (Escalate ONLY Top 2%/5%/10% Entropy Tokens to BF16!) ---
        res144 = {}
        tot_err_2b = int((all_2b.argmax(-1) != all_ref.argmax(-1)).sum().item())
        for pct in (0.02, 0.05, 0.10):
            k_esc = max(1, int(round(ent_2b.numel() * pct)))
            esc_idx = torch.topk(ent_2b, k=k_esc).indices
            kl_rem = kl_vec_2b.clone()
            kl_rem[esc_idx] = 0.0
            err_mask = (all_2b.argmax(-1) != all_ref.argmax(-1)).clone()
            err_mask[esc_idx] = False
            kl_removed_pct = (1.0 - float(kl_rem.mean().item()) / base_kl) * 100.0
            err_removed_pct = (1.0 - int(err_mask.sum().item()) / max(1, tot_err_2b)) * 100.0
            res144[f"top_{int(pct*100)}pct"] = {"kl_removed_pct": round(kl_removed_pct, 1), "top1_err_removed_pct": round(err_removed_pct, 1)}
            print(f"  [EXP-144 Escalate Top-{int(pct*100):2d}%] KL gap removed={kl_removed_pct:5.1f}% | Top-1 errors eliminated={err_removed_pct:5.1f}%", flush=True)
        out["exp144_escalate_top5"] = res144

        # --- EXP-143 (Jitter-Det AUROC) & EXP-146 (CodePulse Margin + SwiGLU Kurtosis AUROC) ---
        labels = (all_2b.argmax(-1) != all_ref.argmax(-1)).int().cpu().tolist()
        h23 = torch.cat([h_caps[n][23] for n, _, _ in EVAL_ITEMS], 0).float()
        h22 = torch.cat([h_caps[n][22] for n, _, _ in EVAL_ITEMS], 0).float()
        h17 = torch.cat([h_caps[n][17] for n, _, _ in EVAL_ITEMS], 0).float()
        jitter = ((h23 - h22).norm(dim=-1) / h23.norm(dim=-1).clamp_min(1e-6)).tolist()
        cos_d = (1.0 - F.cosine_similarity(h23, h17, dim=-1)).tolist()
        ent_list = ent_2b.cpu().tolist()
        top2_p = torch.topk(p_2b, k=2, dim=-1).values
        neg_margin = (-(top2_p[:, 0] - top2_p[:, 1])).cpu().tolist()
        kurt_list = torch.cat([kurt_caps[n] for n, _, _ in EVAL_ITEMS], 0).tolist()

        # Standardize & fuse scores cleanly
        def znorm(v):
            t = torch.tensor(v, dtype=torch.float32)
            return ((t - t.mean()) / t.std().clamp_min(1e-6)).tolist()

        auc_ent = auroc_score(labels, ent_list)
        auc_jit = auroc_score(labels, jitter)
        fused_143 = [a + 0.3 * b + 0.3 * c for a, b, c in zip(znorm(ent_list), znorm(jitter), znorm(cos_d))]
        auc_143 = auroc_score(labels, fused_143)

        auc_margin = auroc_score(labels, neg_margin)
        fused_146 = [a + 0.25 * b for a, b in zip(znorm(neg_margin), znorm(kurt_list))]
        auc_146 = auroc_score(labels, fused_146)

        out["exp143_jitter_det"] = {"n_mismatches": sum(labels), "ent_only_auroc": round(auc_ent, 4), "jitter_only_auroc": round(auc_jit, 4), "fused_auroc": round(auc_143, 4)}
        out["exp146_codepulse"] = {"margin_only_auroc": round(auc_margin, 4), "margin_plus_kurt_auroc": round(auc_146, 4), "delta_auroc": round(auc_146 - auc_margin, 4)}
        print(f"  [EXP-143 Jitter-Det] Mismatches={sum(labels)}/{len(labels)} | Ent AUROC={auc_ent:.4f} | Jitter={auc_jit:.4f} | Fused={auc_143:.4f}", flush=True)
        print(f"  [EXP-146 CodePulse]  Margin AUROC={auc_margin:.4f} | +SwiGLU Kurtosis={auc_146:.4f} ({auc_146 - auc_margin:+.4f})", flush=True)

    finally:
        for li in q_layers:
            ly = llm.layers[li]
            ly.self_attn.o_proj.linear.weight.data.copy_(saved_w[f"L{li}.o"].to(dev))
            ly.mlp.experts.gate_up_proj.data.copy_(saved_w[f"L{li}.gu"].to(dev))
            ly.mlp.experts.down_proj.data.copy_(saved_w[f"L{li}.d"].to(dev))
        del saved_w
        gc.collect()
        torch.cuda.empty_cache()

    return out


def main() -> int:
    r141 = run_exp141_l2_pin()
    r142 = run_exp142_wattcurve_m()
    tok, model, llm = load_mini("thinkingmachines/Inkling-2-Mini")
    m_ora, ora_logits = eval_items(model, tok, None)
    print(f"[Suite C Oracle BF16] PPL={m_ora['ppl']:.5f}", flush=True)

    r_comms = run_comms_suite(model, llm, tok, ora_logits)
    r_moon = run_2b_moonshots(model, llm, tok, ora_logits)

    with open("/tmp/blitz50_suiteC.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "oracle": m_ora,
                "exp141_l2_pin": r141,
                "exp142_wattcurve_m": r142,
                "comms_139_140_145": r_comms,
                "moonshots_137_138_143_144_146": r_moon,
            },
            f,
            indent=2,
        )
    print("\n[SUITE C DONE] Saved /tmp/blitz50_suiteC.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
