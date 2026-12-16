# SPDX-License-Identifier: Apache-2.0
"""Run on one SM120. No checkpoint or serving framework is required."""

import json
import math

import torch

from qsa_sm120 import run


def make(b, n):
    width = math.ceil(n / 16) * 16
    num = b * (width // 16)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn((b, 4, 4, 128), **opts)
    k = torch.randn((num, 16, 128), **opts)
    p = torch.randperm(num, device="cuda", dtype=torch.int32).view(b, -1)
    ke = torch.tensor([n - int(i < 3) for _ in range(b) for i in range(4)], dtype=torch.int32, device="cuda")
    return q, k, p, torch.zeros_like(ke), ke


def stable(x):
    values, ids = x.sort(dim=1, descending=True, stable=True)
    ids = ids[:, :512].int().masked_fill_(values[:, :512] == -torch.inf, -1)
    return torch.nn.functional.pad(ids, (0, 512 - ids.size(1)), value=-1) if x.size(1) < 512 else ids


def reference(args):
    q, k, p, lo, hi = args
    keys = k[p.clamp_min(0).long()].flatten(1, 2)
    mm = torch.bmm(q.flatten(1, 2), keys.transpose(1, 2), out_dtype=torch.float32)
    heads = mm.relu_().view(len(q) * 4, 4, -1)
    a, b, c, d = heads.unbind(1)
    scores = ((a + b) + (c + d)) * (128**-0.5)
    native_sum = heads.sum(1) * (128**-0.5)
    i = torch.arange(scores.size(1), device=q.device)
    mask = (i < lo[:, None]) | (i >= hi[:, None])
    return scores.masked_fill_(mask, -torch.inf), native_sum.masked_fill_(mask, -torch.inf)


def test_qsa():
    torch.manual_seed(246)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    checked = rows = 0
    max_delta = mismatches = changed_sets = native_pos = native_sets = 0
    for b, n in [(1, 13), (2, 511), (1, 512), (1, 513), (4, 1025), (2, 8158), (4, 32767), (1, 65536)]:
        args = make(b, n)
        q, k, pages, lo, hi = args
        run(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = run(*args)
        for case in (
            "normal",
            "zero",
            "integer",
            "constant",
            "ragged",
            "last",
            "overflow",
            "sparse",
            "mixed",
        ):
            q.normal_()
            k.normal_()
            pages.copy_(torch.randperm(pages.numel(), device="cuda").reshape_as(pages))
            lo.zero_()
            hi.fill_(n)
            if case == "zero":
                q.zero_()
            if case == "constant":
                q.fill_(1)
                k.fill_(1)
            if case in ("integer", "ragged", "last"):
                q.random_(-3, 4)
                k.random_(-3, 4)
            if case == "ragged":
                hi.copy_(torch.tensor([min(n, i) for i in [0, 511, 512, 513] * b], device="cuda"))
                lo[1::4] = min(19, n)
                pages[:, 33:] = -1
            if case == "last":
                lo.fill_(max(0, n - 519))
                lo[::2] = n - 1
            if case == "overflow":
                # Nonuniform keys in a saturated bucket, including many ties across pages.
                q.fill_(1)
                k.random_(3, 7)
            if case == "sparse":
                q.zero_()
                q[:, :, :, 0] = 1
                k.random_(-1, 2)
            if case == "mixed":
                hi.copy_(torch.randint(0, n + 1, hi.shape, device="cuda"))
                lo.copy_(hi // 3)
                hi[0] = n
                lo[0] = 0
                pages[-1, 0] = pages[0, -1]
            expected, native = reference(args)
            scores = run(*args, score_only=True)
            delta = (scores - expected).nan_to_num().abs().max().item()
            max_delta = max(delta, max_delta)
            torch.testing.assert_close(scores, expected, atol=0, rtol=0)
            truth = stable(scores)
            y_direct = run(*args)
            assert torch.equal(truth, run(*args, parallel=False))
            assert torch.equal(truth, y_direct), (b, n, case, "selection")
            for _ in range(3):
                graph.replay()
                assert torch.equal(y, truth), (b, n, case, "graph")
            ref_ids = stable(expected)
            mismatches += (y != ref_ids).sum().item()
            changed_sets += (y.sort().values != ref_ids.sort().values).any(dim=1).sum().item()
            native_ids = stable(native)
            native_pos += (y != native_ids).sum().item()
            native_sets += (y.sort().values != native_ids.sort().values).any(dim=1).sum().item()
            assert torch.equal(y, ref_ids), (b, n, case, "BF16 BMM vs Tensor Core")
            checked += 1
            rows += 4 * b
    for i, v in [(0, q.float()), (1, k[:, :8]), (2, pages.long()), (3, lo[1:]), (4, hi.long())]:
        try:
            run(*(args[:i] + (v,) + args[i + 1 :]))
        except ValueError:
            continue
        raise AssertionError("missing type, shape or layout guard")
    print(
        json.dumps(
            {
                "cases": checked,
                "rows": rows,
                "selected_slots": rows * 512,
                "replays": 3,
                "guards": 5,
                "mismatch_vs_stable_on_kernel_scores": 0,
                "max_abs_delta_vs_bmm": max_delta,
                "positions_different_vs_bmm": mismatches,
                "rows_with_different_sets_vs_bmm": changed_sets,
                "positions_vs_native_sum": native_pos,
                "rows_with_different_sets_vs_native_sum": native_sets,
            }
        )
    )


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.05)
    with torch.cuda.stream(torch.cuda.Stream()):
        test_qsa()
