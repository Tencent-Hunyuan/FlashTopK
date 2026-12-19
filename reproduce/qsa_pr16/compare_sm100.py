# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Compare SM100 selector outputs and CUDA-event times on two local FlashTopK trees."""

import argparse
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import types
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--base", type=Path, required=True)
parser.add_argument("--new", type=Path, required=True)
parser.add_argument("--cases", type=Path, help="optional list of [dtype, tokens, rows] triples")
parser.add_argument("--pairs", type=int, default=32)
parser.add_argument("--full-pairs", type=int, default=8, help="Pairs for 128K and larger full prefills")
parser.add_argument("--reverse", action="store_true", help="Reverse case and implementation order")
parser.add_argument("--profile", action="store_true")
parser.add_argument("--output", type=Path, default=Path("ab.jsonl"))
args = parser.parse_args()
if not __debug__:
    raise RuntimeError("Run without -O to enable correctness checks")
if not all(n > 0 and n % 2 == 0 for n in (args.pairs, args.full_pairs)):
    parser.error("Both pair counts must be positive and even")
assert torch.cuda.get_device_capability() == (10, 0)
assert args.base.resolve() != args.new.resolve()
sys.path.insert(0, str(args.base.resolve() / "benchmarks"))
import bench_qsa as bench
from flashtopk.topk import Selector as Base

# Avoid registering torch.ops.flashtopk twice.
pkg = types.ModuleType("paired_candidate")
pkg.__path__ = [str(args.new.resolve() / "flashtopk")]
sys.modules[pkg.__name__] = pkg
from paired_candidate.topk import Selector as New
from paired_candidate.kernels import launch as new_launch

assert Path(sys.modules[Base.__module__].__file__).resolve().is_relative_to(args.base.resolve())
assert Path(sys.modules[New.__module__].__file__).resolve().is_relative_to(args.new.resolve())
torch.backends.cuda.matmul.allow_tf32 = False
print(torch.cuda.get_device_properties(0))
flush = torch.empty(256 * 1024**2, dtype=torch.uint8, device="cuda")
# Original PR dimensions with synthetic rather than captured activations.
short = (
    [(32, 4096), (128, 256), (128, 1024)]
    + [(256, r) for r in (16, 64, 256, 1024, 2048, 3276)]
    + [(1024, r) for r in (16, 64, 256)]
)
chunk = [(128, 4096), (128, 8192), (256, 8192), (512, 8192)] + [(1024, r) for r in (1024, 4096, 8192, 16384)]
full = [(k, k * 1024) for k in (128, 192, 256, 512, 768, 1024)]
extra = [(k, 8192) for k in (8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 192)]
shapes = [(k * 1024, r) for k, r in short + chunk + full + extra] + [
    (32772, 1025),
    (65532, 4095),
    (131068, 8191),
    (131076, 8192),
]
cases = [(ty, n, r) for ty in ("fp8", "bf16") for n, r in shapes]
if args.cases:
    cases = json.loads(args.cases.read_text())
if args.reverse:
    cases.reverse()


def disallow_hopper(*args, **kwargs):
    raise AssertionError("SM90 tiled path on SM100")


new_launch.qsa_sm90_scan_select_dense_tiled = disallow_hopper


@torch.no_grad()
def test(ty, n, rows):
    dtype = {"fp8": torch.float8_e4m3fn, "bf16": torch.bfloat16}[ty]
    d = bench.make_synthetic_qsa(n, rows, dtype, seed=731, pattern="peaked")
    q, k, s, e = [d[name] for name in ("q", "kv", "ks", "ke")]
    entry = dict(
        dtype=ty,
        tokens=n,
        rows=rows,
        group="pr" if (n // 1024, rows) in (short + chunk + full) and n % 1024 == 0 else "extra",
    )

    def make(cls):
        sel = cls(
            512, num_heads=4, dtype=dtype, pruning="off", chunk_size=65536, score_divisor=math.sqrt(128)
        ).plan(rows, len(k), warmup=False)
        out = torch.empty((rows, 512), dtype=torch.int32, device="cuda")

        def run():
            return sel.run(q, k, None, s, e, None, out=out)

        return run, out

    ids = (1, 0) if args.reverse else (0, 1)
    funcs = {i: make((Base, New)[i]) for i in ids}
    f = [funcs[j][0] for j in range(2)]
    buffers = [funcs[j][1] for j in range(2)]
    for _ in range(4):
        for j in ids:
            f[j]()
    torch.cuda.synchronize()
    if args.profile:
        torch.cuda.cudart().cudaProfilerStart()
        for j in ids:
            with torch.cuda.nvtx.range(f"{ty}-{n}-{rows}-{j}"):
                f[j]()
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return entry
    ref = buffers[0].clone()
    entry["diff"] = int((ref != buffers[1]).any(dim=1).sum())
    entry["wrong"], entry["sampled"] = bench.check_exactness_sample(buffers[1], q, k, s, e, 512)
    for _ in range(2):
        for j in ids:
            buffers[j].fill_(-2)
            f[j]()
            assert torch.equal(ref, buffers[j]), (entry, j, "eager")
    entry["repeat_equal"] = True
    graph = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    for j in ids:
        with torch.cuda.graph(graph[j]):
            f[j]()
        for _ in range(3):
            buffers[j].fill_(-2)
            graph[j].replay()
            assert torch.equal(ref, buffers[j]), (entry, j, "graph")
    entry["graph_equal"] = True
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for event in ev:
        event.record()
    torch.cuda.synchronize()
    pairs = args.full_pairs if n == rows and n >= 131072 else args.pairs
    for mode, ops in [("eager", f), ("graph", [g.replay for g in graph])]:
        times = [[], []]
        for i in range(pairs + 4):
            for j in ids if i % 2 == 0 else ids[::-1]:
                flush.zero_()
                ev[0].record()
                ops[j]()
                ev[1].record()
                ev[1].synchronize()
                if i >= 4:
                    times[j].append(ev[0].elapsed_time(ev[1]))
        a, b = [statistics.median(t) for t in times]
        entry[mode] = dict(base=a, new=b, ratio=b / a, raw=times)
        for out in buffers:
            assert torch.equal(out, ref)
    assert entry["diff"] == 0 and entry["wrong"] == 0, (ty, n, rows, entry["diff"], entry["wrong"])
    return entry


with args.output.open("x") as out:
    for i, c in enumerate(cases):
        entry = test(*c)
        print(json.dumps(entry), file=out, flush=True)
        if not args.profile:
            print(i, *c, entry["wrong"], *[round(entry[k]["ratio"], 4) for k in ("eager", "graph")], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
