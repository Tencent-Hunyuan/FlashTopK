# SPDX-License-Identifier: Apache-2.0
"""Synthetic four-row VERIFY microbenchmark. Reports device microseconds per batch."""

import argparse
import gc
import json
import math
import statistics
from pathlib import Path

import torch

from check_qsa import make, stable
from qsa_sm120 import run


def capture(fn, bank):
    for _ in range(3):
        fn(bank[0])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(max(1, 32 // len(bank))):
            for a in bank:
                fn(a)
    graph.replay()
    return graph


def sample(b, n, rotate, rounds, stress):
    torch.manual_seed(7400 + b * 10 + n)
    sets = math.ceil((128 << 20) / (256 * n * b)) if rotate else 1
    bank = [make(b, n) for _ in range(sets)]
    if stress:
        for q, kv, _, _, _ in bank:
            q.fill_(1)
            kv.random_(3, 7)

    def score(a):
        return run(*a, score_only=True)

    identity = torch.arange(bank[0][2].numel(), dtype=torch.int32, device="cuda").reshape_as(bank[0][2])

    def gathered(a):
        q, kv, pages, lo, hi = a
        return run(q, torch.index_select(kv, 0, pages.flatten()), identity, lo, hi)

    functions = {
        "score": score,
        "stable": lambda a: stable(score(a)),
        "serial": lambda a: run(*a, parallel=False),
        "gather": gathered,
        "qsa": lambda a: run(*a),
    }
    for a in bank:
        truth = functions["stable"](a)
        assert torch.equal(functions["qsa"](a), truth)
        assert torch.equal(functions["gather"](a), truth)
        assert torch.equal(functions["serial"](a), truth)
        del truth
    graphs = {k: capture(fn, bank) for k, fn in functions.items()}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = {k: [] for k in graphs}
    calls = sets * max(1, 32 // sets)
    times = max(1, math.ceil(128 / calls))
    torch.cuda.synchronize()
    for i in range(rounds):
        order = list(graphs)
        order = order[i % len(order) :] + order[: i % len(order)]
        if (i // len(order)) % 2:
            order.reverse()
        for k in order:
            g = graphs[k]
            g.replay()
            events[0].record()
            for _ in range(times):
                g.replay()
            events[1].record()
            events[1].synchronize()
            us = events[0].elapsed_time(events[1]) * 1000 / (calls * times)
            samples[k].append(round(us, 4))
    return {
        "batch": b,
        "tokens": n * 4,
        "keys": n,
        "banks": sets,
        "iterations": times,
        "calls_per_graph": calls,
        "ordered_mismatch": 0,
        "us": {k: round(statistics.median(v), 4) for k, v in samples.items()},
        "samples": samples,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[2, 4, 8, 16, 32, 64, 128, 256],
        help="input length in units of 1024 tokens",
    )
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--rotate", action="store_true", help="rotate through >=128 MiB of K pages")
    p.add_argument("--stress", action="store_true", help="force coarse histogram overflow on long rows")
    p.add_argument("--output", default="timings.json")
    args = p.parse_args()
    if any(t < 2 or t > 256 for t in args.lengths):
        p.error("pick lengths between 2 and 256 Ki tokens")
    if min(args.batches) < 1 or max(args.batches) > 8 or args.rounds < 1:
        p.error("benchmark needs 1..8 requests, at least one round")
    torch.cuda.set_per_process_memory_fraction(0.05)
    res = {
        "device": torch.cuda.get_device_name(),
        "sm": torch.cuda.get_device_capability(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "rounds": args.rounds,
        "overflow_stress": args.stress,
        "rotated": args.rotate,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for b in args.batches:
            for length in args.lengths:
                gc.collect()
                torch.cuda.empty_cache()
                row = sample(b, length * 256, args.rotate, args.rounds, args.stress)
                res["rows"].append(row)
                print(b, length, row["us"], flush=True)
                Path(args.output).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
