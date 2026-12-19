"""Hopper regression coverage for PR16 QSA. Reuse upstream correctness oracles."""

import math
from functools import partial

import pytest
import torch
from conftest import DTYPES, assert_same, canonical_topk, gpu_arch, requires_gpu
from test_qsa import make_qsa_call, qsa_dense_scores

import flashtopk
from flashtopk.kernels import launch


@pytest.mark.skipif(gpu_arch() != 9, reason="tests SM90 dispatch")
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows,width,tiled", [
    (1023, 20000, False),
    (1024, 8192, False),
    (1024, 8193, True),
    (1025, 16385, True),
    (4129, 32767, True),
    (2049, 32768, True),
    (1025, 32769, False),
])
def test_tiled_dispatch_and_ragged_rows(dtype, rows, width, tiled, monkeypatch):
    q, k, scales, weights, starts, ends = make_qsa_call(
        rows, width, dtype, seed=width, windows="random",
        weighted=width == 16385, scaled=width == 16385,
    )
    # Stress unequal starts, empty rows, the 512-key boundary and full-width rows.
    starts[1::3] = 0
    ends[1::3] = width
    starts[:6] = 0
    ends[:6] = torch.tensor([0, 1, 511, 512, 513, width], device=q.device)
    calls = []
    original = launch._compile_select

    def observe(*args, **kwargs):
        if kwargs.get("stream_dense"):
            calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(launch, "_compile_select", observe)
    sel = flashtopk.Selector(512, num_heads=4, dtype=dtype, pruning="off",
                            return_scores=True, score_divisor=math.sqrt(128))
    got = sel.run(q, k, weights, starts, ends, scales)
    assert calls == ([launch.DENSE] if tiled else [])
    dense = qsa_dense_scores(q, k, scales, weights, starts, ends, score_divisor=math.sqrt(128))
    assert_same(got, canonical_topk(dense, 512))


@requires_gpu
@pytest.mark.parametrize("width", [8193, 16385, 32768, 65535, 65536])
@pytest.mark.parametrize("topk", [512, 2048])
def test_dense_streaming_edges(width, topk, monkeypatch):
    # Force the streaming specialization for these adversarial inputs, even outside the dispatch range.
    monkeypatch.setattr(launch, "_compile_select", partial(launch._compile_select, stream_dense=True))
    g = torch.Generator(device="cuda").manual_seed(width + topk)
    dense = torch.randn(13, width, generator=g, device="cuda")
    dense[0] = 0.0
    dense[0, ::2] = -0.0
    dense[1] = 1e6 + dense[1] * 0.5
    dense[2] = -1e6 + dense[2] * 0.5
    dense[3] = 10.0 + dense[3] * 0.001
    dense[4, ::4] = float("nan")
    dense[4, ::5] = float("inf")
    dense[4, ::7] = -float("inf")
    dense[5, topk - 1:] = -float("inf")
    dense[6, :topk + 1] = 100.0
    dense[7] = dense[7] * 1e-30
    rows = torch.arange(len(dense), dtype=torch.int32, device="cuda")
    starts = rows % 7
    ends = width - rows % 5
    cols = torch.arange(width, device="cuda")
    masked = dense.clone()
    masked.masked_fill_((cols < starts[:, None]) | (cols >= ends[:, None]) | ~torch.isfinite(dense), -torch.inf)
    scores = torch.empty(len(rows), topk, device="cuda")
    indices = torch.empty_like(scores, dtype=torch.int32)
    launch.select_dense(dense, starts, ends, rows, scores, indices, write_scores=True)
    assert_same((scores, indices), canonical_topk(masked, topk))


@pytest.mark.skipif(gpu_arch() != 9, reason="tests SM90 capture")
@pytest.mark.parametrize("dtype", DTYPES)
def test_midwidth_graph_replay(dtype):
    q, kv, _, _, starts, ends = make_qsa_call(2049, 24576, dtype, seed=28)
    sel = flashtopk.Selector(512, num_heads=4, dtype=dtype, pruning="off",
                            score_divisor=math.sqrt(128))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        initial = sel.run(q, kv, None, starts, ends)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        replay = sel.run(q, kv, None, starts, ends)
    graph.replay()
    assert torch.equal(initial, replay)
    ends[::2] = 0
    graph.replay()
    assert torch.equal(replay, sel.run(q, kv, None, starts, ends))
    assert (replay[::2] == -1).all()
