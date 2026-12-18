#!/usr/bin/env python3
"""Standalone BF16/FP8 Ascend benchmark, including decode, scoring and selection.

The correctness/performance baseline materializes the dense FP32 score table
with the SAME Triton-Ascend scorer and integer pair selector. It is not an
independent scoring implementation or a vendor-optimized top-k baseline.
--bf16-matmul adds an independent native BF16 matmul comparison; its scores
round differently and its selection is NOT required to match bit-for-bit.

Example: python benchmarks/bench_ascend.py --mode both --out /tmp/ascend.jsonl
No Ascend imports or device initialization happen before CLI argument parsing.
"""

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", metavar="DEVICE",
                   help="NPU logical index or npu:INDEX; default: current NPU (also accepts npu)")
    p.add_argument("--rows", type=int, default=16)
    p.add_argument("--keys", type=int, default=8192)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--key-block", type=int, default=8192)
    p.add_argument("--dtype", choices=("bf16", "fp8"), default="bf16")
    p.add_argument("--mode", choices=("auto", "exact", "candidate", "both"), default="auto",
                   help="both compares explicit exact and candidate modes; default: auto")
    p.add_argument("--prune-cols", type=int, choices=(16, 24), default=16,
                   help="bound width for pruning=always; adaptive chooses on device")
    p.add_argument("--fp8-mode", choices=("native", "decode"), default="native",
                   help="native FP8 on 950DT (default), or decoded-BF16 compatibility arithmetic")
    p.add_argument("--reuse-out", action="store_true",
                   help="allocate outputs before timing and pass out= on every selector call")
    p.add_argument("--pruning", choices=("off", "always", "adaptive", "all"), default="off")
    p.add_argument("--workload", choices=("random", "prunable"), default="random")
    p.add_argument("--window", choices=("full", "causal"), default="full")
    p.add_argument("--out", type=Path, help="append one JSON object per implementation to this JSONL file")
    p.add_argument("--bf16-matmul", action="store_true", help="also time differently rounded native BF16 scoring")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.device is not None and args.device != "npu":
        index = args.device.removeprefix("npu:")
        if not index.isdecimal():
            p.error("--device must be npu, a nonnegative logical index, or npu:INDEX")
        args.device = f"npu:{int(index)}"
    if min(args.rows, args.keys, args.warmup) < 0:
        p.error("rows, keys and warmup must be nonnegative")
    if min(args.iters, args.chunk_size, args.key_block) < 1:
        p.error("iters, chunk-size and key-block must be positive")
    if not 1 <= args.topk <= 4096 or args.keys > 2**31 - 1:
        p.error("topk must be in [1,4096] and keys <= 2**31-1")
    if args.out is not None and not args.out.parent.is_dir():
        p.error("--out parent directory must already exist")
    return args


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def assert_bits(torch, got, ref, label):
    # Verification is outside all timing and memory measurement regions.
    for i, (actual, expected) in enumerate(zip(got, ref)):
        actual, expected = actual.cpu(), expected.cpu()
        if i == 0:
            actual, expected = actual.view(torch.int32), expected.view(torch.int32)
        if not torch.equal(actual, expected):
            raise RuntimeError(f"{label}: {'score bits' if i == 0 else 'indices'} differ from same-scorer baseline")


def measure(torch, fn, args):
    for _ in range(args.warmup):
        fn()
    torch.npu.synchronize()
    event_note = None
    begin = end = None
    try:
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        # Smoke-test event support outside the measured workload.
        begin.record()
        end.record()
        torch.npu.synchronize()
        begin.elapsed_time(end)
    except (AttributeError, RuntimeError, TypeError, NotImplementedError) as exc:
        event_note = f"Ascend events unavailable: {type(exc).__name__}: {exc}"
        begin = end = None
    start_memory = int(torch.npu.memory_allocated())
    torch.npu.reset_peak_memory_stats()
    torch.npu.synchronize()
    start = time.perf_counter()
    if begin is not None:
        begin.record()
    for _ in range(args.iters):
        fn()
    if end is not None:
        end.record()
    torch.npu.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000
    event_ms = None
    if begin is not None:
        try:
            event_ms = float(begin.elapsed_time(end)) / args.iters
        except (RuntimeError, TypeError, NotImplementedError) as exc:
            event_note = f"Ascend event elapsed_time unavailable: {type(exc).__name__}: {exc}"
    peak = int(torch.npu.max_memory_allocated())
    return {
        "total_latency_ms": elapsed_ms / args.iters,
        "wall_total_ms": elapsed_ms,
        "ascend_event_latency_ms": event_ms,
        "event_note": event_note,
        "peak_memory_allocated": peak,
        "start_memory_allocated": start_memory,
        "peak_memory_increment_bytes": max(0, peak - start_memory),
    }


def main():
    args = parse_args()
    try:
        import torch
        import torch_npu
    except ImportError as exc:
        raise SystemExit(f"Ascend benchmark requires torch and torch_npu: {exc}") from exc
    if not torch.npu.is_available():
        raise SystemExit("Ascend is unavailable")
    device = torch.device(args.device or "npu")
    if device.index is None:
        device = torch.device("npu", torch.npu.current_device())
    # Cover direct kernel launches, events and memory statistics as well as allocations.
    with torch.npu.device(device):
        run_benchmark(torch, torch_npu, args, device)


def run_benchmark(torch, torch_npu, args, device):
    import flashtopk
    from flashtopk.backends.ascend_selection import select_into, workspace_shape
    from flashtopk.backends.ascend_kernels import score_block

    os.environ["FLASHTOPK_ASCEND_KEY_BLOCK"] = str(args.key_block)
    os.environ["FLASHTOPK_ASCEND_PRUNE_COLS"] = str(args.prune_cols)
    os.environ["FLASHTOPK_ASCEND_FP8_MODE"] = args.fp8_mode
    g = torch.Generator().manual_seed(args.seed)
    q = torch.randn(args.rows, 32, 128, generator=g).bfloat16().to(device)
    kv = torch.randn(args.keys, 128, generator=g).bfloat16().to(device)
    w = (torch.randn(args.rows, 32, generator=g) * 0.1).to(device)
    if args.workload == "prunable":
        q.fill_(1)
        w.fill_(1)
        kv.fill_(2.**-10)
        strong = min(args.keys, max(32, 4 * args.topk, args.keys // 64))
        kv[:strong].fill_(1)
    dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
    kv_scales = None
    if args.dtype == "fp8":
        q, kv = q.to(dtype), kv.to(dtype)
        kv_scales = (0.5 + torch.rand(args.keys, generator=g)).to(device)
    ks = torch.zeros(args.rows, dtype=torch.int32, device=device)
    ke = torch.full((args.rows,), args.keys, dtype=torch.int32, device=device)
    if args.window == "causal" and args.rows:
        ke = (((torch.arange(args.rows, device=device, dtype=torch.int64) + 1)
               * args.keys // args.rows).to(torch.int32))
    keys = torch.arange(args.keys, dtype=torch.int32, device=device).expand(args.rows, -1)
    operands = (q, kv, w, ks, ke)

    def dense_select(scores):
        shape = workspace_shape(*scores.shape)
        scratch = tuple(torch.empty(shape, device=device, dtype=dt)
                        for dt in (torch.float32, torch.int32, torch.float32, torch.int32))
        values = torch.empty((args.rows, args.topk), device=device, dtype=torch.float32)
        indices = torch.empty_like(values, dtype=torch.int32)
        select_into(scores, None, args.topk, values, indices, *scratch)
        return values, indices

    def dense():
        # The diagnostic baseline allocates dense scores and selector scratch.
        return dense_select(score_block(*operands, kv_scales=kv_scales,
                                        native_fp8=args.fp8_mode == "native"))

    def output_buffers():
        if not args.reuse_out:
            return None
        return (torch.empty((args.rows, args.topk), device=device, dtype=torch.float32),
                torch.empty((args.rows, args.topk), device=device, dtype=torch.int32))

    versions = {
        "python": platform.python_version(), "torch": torch.__version__,
        "torch_npu": getattr(torch_npu, "__version__", package_version("torch-npu")),
        "triton": package_version("triton"), "triton_ascend": package_version("triton-ascend"),
        "flashtopk": flashtopk.__version__,
    }
    config = {
        "rows": args.rows, "keys": args.keys, "topk": args.topk,
        "iters": args.iters, "warmup": args.warmup, "chunk_size": args.chunk_size,
        "key_block": args.key_block, "dtype": str(dtype).removeprefix("torch."), "device": str(device),
        "kv_scales": "uniform [0.5, 1.5) float32" if kv_scales is not None else None,
        "fp8_mode": args.fp8_mode, "reuse_out": args.reuse_out,
        "fp8_decode_included": args.dtype == "fp8" and args.fp8_mode == "decode",
        "selector_fp8_decode_used_bytes": (
            2 * (min(args.rows, args.chunk_size) * 32 * 128 + args.keys * 128)
            if args.dtype == "fp8" and args.fp8_mode == "decode" else 0),
        "requested_prune_cols": args.prune_cols,
        "device_name": torch.npu.get_device_name(device), "seed": args.seed,
        "candidate_cap": int(os.getenv("FLASHTOPK_ASCEND_CANDIDATE_CAP", max(4 * args.topk, 16384))),
        "samples": int(os.getenv("FLASHTOPK_ASCEND_SAMPLES", "2048")),
        "window": args.window, "workload": args.workload, "return_scores": True,
        "adaptive_min_keys": int(os.getenv("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", "131072")),
        "adaptive_threshold": float(os.getenv("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", "0.25")),
        "adaptive_costs": os.getenv("FLASHTOPK_ASCEND_PRUNE_COSTS", "2,3,1"),
        "adaptive_costs_24": os.getenv("FLASHTOPK_ASCEND_PRUNE_COSTS_24", "2,3,1"),
    }
    baseline_note = ("Dense same Triton-Ascend score_block + integer pair selector; materializes R*L FP32; "
                     "not an independent scorer or vendor-optimized baseline. Includes FP8-to-BF16 decode "
                     "when applicable, post-reduction scaling, scoring and selection.")
    memory_note = ("Peak is absolute PyTorch Ascend allocated bytes, including live inputs/planned workspace; "
                   "increment is peak minus starting allocation, not total workspace. External runtime memory excluded.")

    def emit(name, timings, health=None, verification="same_scorer_bitwise", extra=None):
        record = {
            "implementation": name, "mode": name if name in ("auto", "exact", "candidate") else None,
            "config": config, "versions": versions, "health": health,
            "verification": verification, "baseline_note": baseline_note,
            "memory_note": memory_note, **timings,
        }
        if extra:
            record.update(extra)
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        print(line, flush=True)
        if args.out is not None:
            with args.out.open("a", encoding="utf-8") as output:
                output.write(line + "\n")

    with torch.inference_mode():
        # Keep only a CPU oracle during measurement: do not charge its device
        # outputs to every implementation's peak memory.
        expected = tuple(t.cpu() for t in dense())
        modes = ("exact", "candidate") if args.mode == "both" else (args.mode,)
        policies = ("off", "always", "adaptive") if args.pruning == "all" else (args.pruning,)
        configs = [(mode, policy) for mode in modes for policy in policies]
        # Validate EVERY requested mode before emitting any timing results.
        for mode, policy in configs:
            os.environ["FLASHTOPK_ASCEND_MODE"] = mode
            s = flashtopk.Selector(topk=args.topk, dtype=dtype, device=device,
                                   pruning=policy, chunk_size=args.chunk_size, return_scores=True)
            s.plan(args.rows, args.keys, warmup=False)
            out = output_buffers()
            assert_bits(torch, s.run(*operands, kv_scales=kv_scales, out=out), expected, f"{mode}/{policy}")
            s.check_status()
            del s, out
        emit("dense_same_scorer", measure(torch, dense, args), verification="bitwise_oracle")
        for mode, policy in configs:
            os.environ["FLASHTOPK_ASCEND_MODE"] = mode  # Read by the NEW Selector.
            s = flashtopk.Selector(topk=args.topk, dtype=dtype, device=device,
                                   pruning=policy, chunk_size=args.chunk_size, return_scores=True)
            s.plan(args.rows, args.keys, warmup=False)
            out = output_buffers()
            estimated_bytes = flashtopk.workspace_bytes(
                args.rows, args.keys, args.topk, args.chunk_size, True, device=device)
            planned_bytes = s._ascend_backend._execution.workspace.nbytes
            timing = measure(torch, lambda: s.run(*operands, kv_scales=kv_scales, out=out), args)
            s.check_status()
            info = s.last_info
            screened, live = info.pruning_stats.cpu().tolist()
            estimate = info.estimate
            if estimate is not None and not math.isfinite(estimate):
                estimate = None
            effective_off = policy == "off" or (policy == "adaptive" and (
                args.keys < config["adaptive_min_keys"] or min(
                    float(config["adaptive_costs"].split(",")[1]),
                    float(config["adaptive_costs_24"].split(",")[1])) >= 1))
            execution_mode = mode
            if mode == "auto":
                short = args.keys <= min(8192, 16 * args.topk, args.key_block,
                                         2 * config["candidate_cap"])
                execution_mode = "dense" if effective_off and short else "candidate"
            if not args.keys:
                execution_mode = "exact"
            emit(mode, timing, health=info.health.cpu().tolist(), extra={
                "pruning": policy, "pruned": info.pruned, "prune_cols": info.prune_cols,
                "estimate": estimate, "screened_tiles": screened, "live_tiles": live,
                "tile_survival": live / screened if screened else None,
                "window_errors": info.window_errors.cpu().tolist(),
                "status": "ok", "requested_mode": mode,
                "execution_mode": execution_mode,
                "atomic_control_mode": "simt" if s._ascend_backend.simt_atomics else "simd",
                "planned_workspace_bytes": planned_bytes,
                "conservative_workspace_estimate_bytes": estimated_bytes,
                "output_buffer_bytes": args.rows * args.topk * 8 if args.reuse_out else 0,
            })
            del info, s, out
        if args.bf16_matmul:
            def native_scores():
                # Native BF16 matmul rounds each head dot product to BF16,
                # unlike the Triton scorer's FP32 dot-product output.
                native_q, native_kv = q, kv
                if args.dtype == "fp8":
                    native_q, native_kv = q.to(torch.bfloat16), kv.to(torch.bfloat16)
                dots = torch.matmul(native_q, native_kv.t()).float()
                scores = (dots.relu() * w[:, :, None]).sum(dim=1)
                if kv_scales is not None:
                    scores = scores * kv_scales[None, :]
                valid = (keys >= ks[:, None]) & (keys < ke[:, None])
                return scores.masked_fill(~valid, -torch.inf)

            def native():
                return dense_select(native_scores())

            native_result = native()
            agreement = None
            if native_result[1].numel():
                agreement = float((native_result[1].cpu() == expected[1]).float().mean())
            native_score = native_scores()
            shared_score = score_block(*operands, kv_scales=kv_scales,
                                       native_fp8=args.fp8_mode == "native")
            valid = (keys >= ks[:, None]) & (keys < ke[:, None])
            errors = (native_score - shared_score).abs().masked_fill(~valid, 0)
            max_error = float(errors.max()) if errors.numel() else 0.0
            del native_result, native_score, shared_score, errors, valid
            emit("native_bf16_matmul", measure(torch, native, args), verification="different_rounding_not_bitwise",
                 extra={"ordered_index_agreement": agreement, "score_max_abs_error": max_error,
                        "comparison_note": "Independent native BF16 matmul + FP32 ReLU/weighted sum + post-reduction "
                                           "scaling + window mask + integer pair selector; includes FP8 decode when applicable."})


if __name__ == "__main__":
    main()
