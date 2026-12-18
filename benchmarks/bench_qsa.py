#!/usr/bin/env python3
# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Benchmark and profile 4-head QSA (H=4, d=128, topk=512) selection in FlashTopK.

usage:
  bench_qsa.py roofline
  bench_qsa.py bench [--dtype bf16|fp8] [--capture PATH.pt] [--shapes 128Kx8K 1Mx8K ...]
                     [--cuda-graph] [--compare-dense] [--warmup 3] [--iters 10] [--out FILE.jsonl]
  bench_qsa.py profile [--dtype bf16|fp8] [--capture PATH.pt] [--shapes 1Mx8K]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import statistics
import sys
from typing import Dict, List, Optional, Tuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import flashtopk  # noqa: E402

HEADS = 4
HEAD_DIM = 128
DEFAULT_TOPK = 512
REL_TIE = 1e-5
GPU_SPECS = {
    "B200": dict(bf16_tflops=2250.0, fp8_tflops=4500.0, hbm_tbs=8.0, sms=148),
    "GB300": dict(bf16_tflops=2500.0, fp8_tflops=5000.0, hbm_tbs=8.0, sms=160),
    "H800": dict(bf16_tflops=989.0, fp8_tflops=1979.0, hbm_tbs=3.35, sms=132),
    "H20": dict(bf16_tflops=148.0, fp8_tflops=296.0, hbm_tbs=4.0, sms=78),
}


def parse_count(text: str) -> int:
    scale = {"K": 1 << 10, "M": 1 << 20}.get(text[-1:].upper(), 1)
    return int(text[:-1] if scale > 1 else text) * scale


def qsa_roofline_ms(rows: int, nk: int, *, bf16: bool, gpu: str = "B200", block_q: int = 64,
                    causal_frac: float = 1.0) -> Dict[str, float]:
    spec = GPU_SPECS[gpu]
    flops = 2.0 * rows * nk * HEADS * HEAD_DIM * causal_frac
    tflops = spec["bf16_tflops"] if bf16 else spec["fp8_tflops"]
    elem_bytes = 2 if bf16 else 1
    compute_ms = flops / (tflops * 1e9)
    cold_ms = (nk * HEAD_DIM + rows * HEADS * HEAD_DIM) * elem_bytes / (spec["hbm_tbs"] * 1e9)
    tile_ms = max(1.0, math.ceil(rows / block_q)) * nk * HEAD_DIM * elem_bytes * causal_frac / (spec["hbm_tbs"] * 1e9)
    return dict(flops_g=flops / 1e9, compute_ms=compute_ms, roofline_ms=max(compute_ms, cold_ms),
                tile_floor_ms=max(compute_ms, tile_ms))


def print_roofline() -> None:
    print("QSA Theoretical Roofline (H=4, d=128, Pool4 compressed blocks, topk=512)")
    print("=" * 92)
    workloads = [
        ("128K x 8K (32K blk)", 8192, 32768, 1.0),
        ("256K x 8K (64K blk)", 8192, 65536, 1.0),
        ("512K x 8K (128K blk)", 8192, 131072, 1.0),
        ("1M x 4K (256K blk)", 4096, 262144, 1.0),
        ("1M x 8K (256K blk)", 8192, 262144, 1.0),
        ("128K Full (32K blk)", 131072, 32768, 0.5),
        ("1M Full (256K blk)", 1048576, 262144, 0.5),
    ]
    for gpu in ("B200", "H800", "H20"):
        s = GPU_SPECS[gpu]
        print(f"\n[{gpu}] BF16={s['bf16_tflops']:.0f} TF, FP8={s['fp8_tflops']:.0f} TF, HBM={s['hbm_tbs']:.2f} TB/s, SMs={s['sms']}")
        print(f"  {'Workload':22s} {'dtype':5s} {'GFLOP':>8s} {'Comp(ms)':>9s} {'Roof(ms)':>9s} {'BQ=32':>9s} {'BQ=64':>9s}")
        for name, rows, nk, cf in workloads:
            for bf16 in (True, False):
                r32 = qsa_roofline_ms(rows, nk, bf16=bf16, gpu=gpu, block_q=32, causal_frac=cf)
                r64 = qsa_roofline_ms(rows, nk, bf16=bf16, gpu=gpu, block_q=64, causal_frac=cf)
                print(f"  {name:22s} {'bf16' if bf16 else 'fp8':5s} {r64['flops_g']:8.1f} "
                      f"{r64['compute_ms']:9.3f} {r64['roofline_ms']:9.3f} "
                      f"{r32['tile_floor_ms']:9.3f} {r64['tile_floor_ms']:9.3f}")


def make_synthetic_qsa(tokens: int, rows: int, dtype: torch.dtype, seed: int = 731,
                       pattern: str = "peaked") -> Dict[str, object]:
    nk = tokens // 4
    if rows > tokens or nk < 1:
        raise ValueError(f"invalid QSA shape: tokens={tokens}, rows={rows}")
    g = torch.Generator(device="cuda").manual_seed(seed)
    q_f = torch.empty((rows, HEADS, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    for a in range(0, rows, 65536):
        n = min(65536, rows - a)
        q_f[a:a + n] = torch.randn((n, HEADS, HEAD_DIM), generator=g, device="cuda", dtype=torch.bfloat16)
    kv_f = torch.randn((nk, HEAD_DIM), generator=g, device="cuda", dtype=torch.bfloat16)
    if pattern == "peaked":
        basis = torch.nn.functional.normalize(torch.randn((8, HEAD_DIM), generator=g, device="cuda"), dim=-1)
        kv_f = torch.nn.functional.rms_norm(torch.randn((nk, 8), generator=g, device="cuda") @ basis + 0.35 * kv_f.float(),
                                            (HEAD_DIM,)).to(torch.bfloat16)
        for a in range(0, rows, 65536):
            n = min(65536, rows - a)
            mix = torch.randn((n, HEADS, 8), generator=g, device="cuda")
            q_f[a:a + n] = torch.nn.functional.rms_norm(
                torch.einsum("qhr,rd->qhd", mix, basis) + 0.35 * q_f[a:a + n].float(), (HEAD_DIM,)
            ).to(torch.bfloat16)
    elif pattern == "periodic":
        kv_f[::128] = (kv_f[::128].float() * 3.0).to(torch.bfloat16)
    positions = torch.arange(tokens - rows, tokens, dtype=torch.int32, device="cuda")
    ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ke = ((positions + 1) // 4).clamp(min=1, max=nk).to(torch.int32)
    return dict(source=f"synthetic:{pattern}", tokens=tokens, rows=rows, nk=nk,
                q=q_f.to(dtype).contiguous(), kv=kv_f.to(dtype).contiguous(), ks=ks, ke=ke, topk=DEFAULT_TOPK)


def load_real_qsa(path: str, tokens: Optional[int], rows: Optional[int], dtype: torch.dtype) -> Dict[str, object]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "flashtopk-prefill-v1" or saved.get("kind") != "qsa":
        raise ValueError(f"{path}: expected flashtopk-prefill-v1 qsa capture")
    p = saved["positions"]
    begin, total_stop = int(p[0]), int(p[-1]) + 1
    stop = total_stop if tokens is None else min(tokens, total_stop)
    r = (stop - begin) if rows is None else min(rows, stop - begin)
    qrows = slice(stop - r - begin, stop - begin)
    nk = stop // 4
    return dict(
        source=os.path.basename(path), tokens=stop, rows=r, nk=nk,
        q=saved["q"][qrows].contiguous().cuda().to(dtype),
        kv=saved["keys"][:nk].contiguous().cuda().to(dtype),
        ks=saved["ks"][qrows].to(torch.int32).contiguous().cuda(),
        ke=saved["ke"][qrows].to(torch.int32).clamp(max=nk).contiguous().cuda(),
        topk=int(saved.get("topk", DEFAULT_TOPK)),
    )


def dense_torch_ref(q: torch.Tensor, kv: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor,
                    topk: int, score_divisor: float) -> torch.Tensor:
    """Framework-independent dense PyTorch scoring + torch.topk baseline."""
    rows, nk = q.shape[0], kv.shape[0]
    chunk = max(1, min(rows, (512 * 1024 * 1024) // (4 * max(1, nk))))
    out = torch.empty((rows, topk), dtype=torch.int32, device=q.device)
    kv_t = kv.to(torch.bfloat16).t()
    cols = torch.arange(nk, device=q.device).unsqueeze(0)
    for a in range(0, rows, chunk):
        b = min(a + chunk, rows)
        r = b - a
        dots = torch.matmul(q[a:b].to(torch.bfloat16).reshape(r * HEADS, HEAD_DIM), kv_t).float().view(r, HEADS, nk)
        scores = torch.relu(dots).sum(dim=1).div_(score_divisor)
        scores.masked_fill_((cols < ks[a:b, None].long()) | (cols >= ke[a:b, None].long()), float("-inf"))
        k_eff = min(topk, nk)
        idx = torch.topk(scores, k_eff, dim=-1).indices.to(torch.int32)
        if k_eff < topk:
            idx = torch.nn.functional.pad(idx, (0, topk - k_eff), value=-1)
        out[a:b] = idx
    return out


def check_exactness_sample(indices: torch.Tensor, q: torch.Tensor, kv: torch.Tensor,
                           ks: torch.Tensor, ke: torch.Tensor, topk: int, sample_rows: int = 96) -> Tuple[int, int]:
    rows, nk = q.shape[0], kv.shape[0]
    pick = torch.linspace(0, rows - 1, min(rows, sample_rows), device=q.device).long().unique()
    qf, kvf = q[pick].float(), kv.float()
    scores = torch.empty((pick.numel(), nk), dtype=torch.float32, device=q.device)
    for c0 in range(0, nk, 16384):
        c1 = min(nk, c0 + 16384)
        scores[:, c0:c1] = torch.relu(torch.einsum("rhd,kd->rhk", qf, kvf[c0:c1])).sum(dim=1)
    cols = torch.arange(nk, device=q.device).unsqueeze(0)
    scores.masked_fill_((cols < ks[pick, None].long()) | (cols >= ke[pick, None].long()), float("-inf"))
    wrong = 0
    for i in range(pick.numel()):
        r = int(pick[i])
        k_eff = min(int(ke[r] - ks[r]), topk)
        got = indices[r].long()
        if k_eff < topk:
            valid = got[got >= 0]
            expected = torch.arange(int(ks[r]), int(ke[r]), device=q.device, dtype=torch.long)
            wrong += int(valid.numel() != k_eff or not torch.equal(valid.sort().values, expected))
            continue
        if bool((got < 0).any()) or bool((got >= nk).any()):
            wrong += 1
            continue
        ref_vals, ref_idx = torch.topk(scores[i], topk)
        if not torch.equal(got.sort().values, ref_idx.sort().values):
            kth = ref_vals[-1]
            wrong += int(scores[i, got].min() < kth - REL_TIE * kth.abs())
    return wrong, int(pick.numel())


def sha256_indices(indices: torch.Tensor) -> str:
    h = hashlib.sha256()
    for a in range(0, indices.shape[0], 65536):
        h.update(indices[a:a + 65536].contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def time_fn(fn, *, warmup: int, iters: int, l2_flush_mb: int) -> Dict[str, float]:
    flush = torch.empty((l2_flush_mb * 1024 * 1024 // 4,), dtype=torch.int32, device="cuda") if l2_flush_mb else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak_mb = round(max(0, torch.cuda.max_memory_allocated() - base) / (1024 * 1024), 2)
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times: List[float] = []
    for _ in range(iters):
        if flush is not None:
            flush.zero_()
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        times.append(ev0.elapsed_time(ev1))
    return dict(median_ms=round(statistics.median(times), 4), min_ms=round(min(times), 4), peak_ws_mb=peak_mb)


def load_op(args, spec: str, dtype: torch.dtype) -> Dict[str, object]:
    tokens_s, rows_s = spec.split("x")
    tokens, rows = parse_count(tokens_s), parse_count(rows_s)
    return load_real_qsa(args.capture, tokens, rows, dtype) if args.capture else make_synthetic_qsa(
        tokens, rows, dtype, seed=args.seed, pattern=args.pattern
    )


def run_bench(args) -> None:
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float8_e4m3fn
    div = math.sqrt(HEAD_DIM) if args.score_divisor == "sqrt" else float(args.score_divisor)
    dev_name = torch.cuda.get_device_name()
    gpu_key = "B200" if torch.cuda.get_device_capability()[0] == 10 else ("H20" if "H20" in dev_name else "H800")
    records = []
    for spec in args.shapes:
        op = load_op(args, spec, dtype)
        q, kv, ks, ke, topk = op["q"], op["kv"], op["ks"], op["ke"], args.topk
        rows, nk = q.shape[0], kv.shape[0]
        cf = float((ke - ks).float().mean().item() / max(nk, 1))
        roof = qsa_roofline_ms(rows, nk, bf16=(dtype == torch.bfloat16), gpu=gpu_key, causal_frac=cf)
        sel = flashtopk.Selector(topk, num_heads=HEADS, dtype=dtype, pruning="off",
                                 chunk_size=args.chunk_size, score_divisor=div).plan(rows, nk, warmup=True)
        out = torch.empty((rows, topk), dtype=torch.int32, device=q.device)
        run = lambda: sel.run(q, kv, None, ks, ke, None, out=out)

        h = [sha256_indices(run().clone()) for _ in range(3)]
        wrong, checked = check_exactness_sample(out, q, kv, ks, ke, topk)
        ftk = time_fn(run, warmup=args.warmup, iters=args.iters, l2_flush_mb=args.l2_flush_mb)
        ftk.update(wrong_rows=wrong, checked_rows=checked, det_3x=(h[0] == h[1] == h[2]),
                   bad_rows=sel.last_info.bad_rows,
                   roofline_eff=round(roof["roofline_ms"] / max(ftk["median_ms"], 1e-6), 3))
        if args.cuda_graph:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                run()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            cg = time_fn(graph.replay, warmup=args.warmup, iters=args.iters, l2_flush_mb=args.l2_flush_mb)
            ftk.update(graph_median_ms=cg["median_ms"], graph_min_ms=cg["min_ms"])
        methods = {"flashtopk": ftk}
        if args.compare_dense:
            methods["dense_torch"] = time_fn(
                lambda: dense_torch_ref(q, kv, ks, ke, topk, div),
                warmup=max(1, args.warmup - 1), iters=max(3, args.iters // 2), l2_flush_mb=args.l2_flush_mb,
            )
        rec = dict(device=dev_name, dtype=args.dtype, source=op["source"], tokens=op["tokens"], rows=rows, nk=nk,
                   topk=topk, roofline_ms=round(roof["roofline_ms"], 4), methods=methods)
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        del sel, op
        gc.collect()
        torch.cuda.empty_cache()
    if args.out:
        with open(args.out, "w") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_profile(args) -> None:
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float8_e4m3fn
    div = math.sqrt(HEAD_DIM) if args.score_divisor == "sqrt" else float(args.score_divisor)
    op = load_op(args, args.shapes[0], dtype)
    q, kv, ks, ke, topk = op["q"], op["kv"], op["ks"], op["ke"], args.topk
    sel = flashtopk.Selector(topk, num_heads=HEADS, dtype=dtype, pruning="off",
                             chunk_size=args.chunk_size, score_divisor=div).plan(q.shape[0], kv.shape[0], warmup=True)
    out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    for _ in range(args.warmup):
        sel.run(q, kv, None, ks, ke, None, out=out)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for _ in range(args.iters):
            sel.run(q, kv, None, ks, ke, None, out=out)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
    print(f"Health: {sel.last_info.health.tolist()}, bad_rows={sel.last_info.bad_rows}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("roofline", "bench", "profile"))
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp8"))
    p.add_argument("--capture", default=None)
    p.add_argument("--pattern", default="peaked", choices=("gaussian", "peaked", "periodic"))
    p.add_argument("--shapes", nargs="+", default=["128Kx8K", "256Kx8K", "512Kx8K", "1Mx4K", "1Mx8K", "128Kx128K"])
    p.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    p.add_argument("--chunk-size", type=int, default=65536)
    p.add_argument("--score-divisor", default="sqrt")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--l2-flush-mb", type=int, default=256)
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--compare-dense", action="store_true")
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    {"roofline": print_roofline, "bench": run_bench, "profile": run_profile}[args.mode](args)


if __name__ == "__main__":
    main()
