# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Correctness, exactness, recovery, CUDA Graph, torch.compile, and API tests for 4-head QSA (SM90 & SM100)."""

from __future__ import annotations

import math

import pytest
import torch
from conftest import assert_same, canonical_topk, gpu_arch, requires_gpu

import flashtopk
from flashtopk import topk as topk_mod
from flashtopk.kernels import launch

pytestmark = requires_gpu

QSA_TOPK = 512
QSA_DIV = math.sqrt(128)
REL_TIE = 1e-5

QSA_MODES = [
    pytest.param((torch.bfloat16, False, False), id="bf16-noweight"),
    pytest.param((torch.bfloat16, False, True), id="bf16-weighted"),
    pytest.param((torch.float8_e4m3fn, False, False), id="fp8-unscaled-noweight"),
    pytest.param((torch.float8_e4m3fn, True, False), id="fp8-scaled-noweight"),
    pytest.param((torch.float8_e4m3fn, True, True), id="fp8-scaled-weighted"),
]


def make_qsa_call(rows, seq_len_kv, dtype, *, scaled=False, weighted=False, seed=0, windows="causal"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q_f = torch.randn(rows, 4, 128, generator=g, device="cuda")
    kv_f = torch.randn(seq_len_kv, 128, generator=g, device="cuda")
    weights = (torch.randn(rows, 4, generator=g, device="cuda") * 0.25) if weighted else None
    if windows == "causal":
        ke = torch.arange(seq_len_kv - rows + 1, seq_len_kv + 1, device="cuda").clamp(min=1, max=seq_len_kv).int()
        ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    elif windows == "random":
        a = torch.randint(0, seq_len_kv, (rows,), generator=g, device="cuda")
        b = torch.randint(0, seq_len_kv + 1, (rows,), generator=g, device="cuda")
        ks, ke = torch.minimum(a, b).int(), torch.maximum(a, b).int()
        ke[::7] = ks[::7]
    else:
        ks = torch.randint(0, max(1, seq_len_kv - QSA_TOPK), (rows,), generator=g, device="cuda").int()
        ke = (ks + torch.randint(0, QSA_TOPK, (rows,), generator=g, device="cuda").int()).clamp(max=seq_len_kv)
    if dtype == torch.bfloat16:
        return q_f.bfloat16(), kv_f.bfloat16(), None, weights, ks, ke
    scales = (torch.rand(seq_len_kv, generator=g, device="cuda") * 0.02 + 0.01) if scaled else None
    return q_f.to(torch.float8_e4m3fn), kv_f.to(torch.float8_e4m3fn), scales, weights, ks, ke


def qsa_dense_scores(q, kv, scales, weights, ks, ke, *, score_divisor=1.0, rows_at_once=256):
    n, L = q.shape[0], kv.shape[0]
    out = torch.full((n, L), float("-inf"), device=q.device)
    scratch = torch.empty(n, dtype=torch.int32, device=q.device)
    for a in range(0, n, rows_at_once):
        b = min(n, a + rows_at_once)
        w = None if weights is None else weights[a:b]
        with launch.sm90_q_scope(q[a:b]):
            launch.scan_dense(q[a:b], kv, scales, w, ks[a:b], ke[a:b], out[a:b], scratch[a:b],
                              score_divisor=score_divisor)
    cols = torch.arange(L, device=q.device)
    inside = (cols[None] >= ks[:, None].long()) & (cols[None] < ke[:, None].long())
    return out.masked_fill_(~inside, float("-inf"))


@pytest.mark.parametrize("mode", QSA_MODES)
@pytest.mark.parametrize("rows,seq_len_kv,windows", [
    pytest.param(1, 2000, "causal", id="1x2k-short"),
    pytest.param(17, 5000, "random", id="17x5k-random"),
    pytest.param(63, 12000, "causal", id="63x12k"),
    pytest.param(130, 26624, "causal", id="130x26624-periodic-len"),
    pytest.param(515, 32768, "random", id="515x32k-random"),
    pytest.param(300, 10000, "short", id="300x10k-shortwin"),
])
@pytest.mark.parametrize("score_divisor", [1.0, QSA_DIV])
def test_qsa_bit_exact(mode, rows, seq_len_kv, windows, score_divisor):
    """Layer 1: QSA scan and direct-dense paths match canonical_topk(dense_scores) bit for bit."""
    dtype, scaled, weighted = mode
    q, kv, scales, weights, ks, ke = make_qsa_call(
        rows, seq_len_kv, dtype, scaled=scaled, weighted=weighted, seed=rows + 31, windows=windows
    )
    sel = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=dtype, pruning="adaptive",
                             return_scores=True, score_divisor=score_divisor)
    got = sel.run(q, kv, weights, ks, ke, scales)
    assert sel.last_info.pruned is False
    ref = canonical_topk(qsa_dense_scores(q, kv, scales, weights, ks, ke, score_divisor=score_divisor), QSA_TOPK)
    assert_same(got, ref)


@pytest.mark.parametrize("block_q", [32, 64, 128])
@pytest.mark.parametrize("dtype,scaled", [
    pytest.param(torch.bfloat16, False, id="bf16"),
    pytest.param(torch.float8_e4m3fn, False, id="fp8-unscaled"),
    pytest.param(torch.float8_e4m3fn, True, id="fp8-scaled"),
])
def test_qsa_block_q_variants_exact(monkeypatch, block_q, dtype, scaled):
    """Every supported block_q geometry is 100% bit-exact against canonical_topk."""
    if block_q == 128 and gpu_arch() == 10:
        pytest.skip("SM100 QsaScanSm100 uses block_q in {32, 64}")
    monkeypatch.setenv("FLASHTOPK_QSA_BLOCK_Q", str(block_q))
    rows = 3 * block_q + 19
    seq_len_kv = 16384
    q, kv, scales, weights, ks, ke = make_qsa_call(rows, seq_len_kv, dtype, scaled=scaled, weighted=False, seed=block_q)
    sel = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=dtype, pruning="off",
                             return_scores=True, score_divisor=QSA_DIV)
    got = sel.run(q, kv, weights, ks, ke, scales)
    ref = canonical_topk(qsa_dense_scores(q, kv, scales, weights, ks, ke, score_divisor=QSA_DIV), QSA_TOPK)
    assert_same(got, ref)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qsa_against_fp32_torch(dtype):
    """Layer 2: verify QSA against independent FP32 torch.einsum + torch.topk reference."""
    q, kv, scales, weights, ks, ke = make_qsa_call(135, 16384, dtype, scaled=False, weighted=False, seed=99)
    indices = flashtopk.select(q, kv, None, ks, ke, None, topk=QSA_TOPK, pruning="off", score_divisor=QSA_DIV)
    dots = torch.einsum("rhd,kd->rhk", q.float(), kv.float())
    logits = torch.relu(dots).sum(dim=1) / QSA_DIV
    cols = torch.arange(kv.shape[0], device=q.device)
    inside = (cols[None] >= ks[:, None].long()) & (cols[None] < ke[:, None].long())
    logits.masked_fill_(~inside, float("-inf"))
    kth = torch.topk(logits, QSA_TOPK, dim=1).values[:, -1]
    sel = indices.long()
    picked = logits.gather(1, sel).min(1).values
    ref = torch.topk(logits, QSA_TOPK, dim=1).indices.sort(1).values
    differs = (sel.sort(1).values != ref).any(1)
    # SM90 FP8 WGMMA uses reduced-precision accumulation (~1e-4 relative error vs FP32); SM100 & BF16 are full FP32.
    tol = 5e-4 if (gpu_arch() == 9 and dtype == torch.float8_e4m3fn) else REL_TIE
    near = picked >= kth - tol * kth.abs()
    assert int((differs & ~near).sum()) == 0


def test_qsa_ties_and_periodic_antialiasing():
    """Exact tie-breaking (ascending block ID) and coprime sample counts on periodic KV inputs."""
    assert math.gcd(26624, topk_mod.sample_count(26624, 4)) == 1
    assert math.gcd(32768, topk_mod.sample_count(32768, 4)) == 1
    q, kv, _, _, ks, ke = make_qsa_call(129, 16384, torch.bfloat16, seed=7)
    kv[1::3] = kv[0]
    sel = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=torch.bfloat16, pruning="off",
                             return_scores=True, score_divisor=QSA_DIV)
    got = sel.run(q, kv, None, ks, ke, None)
    ref = canonical_topk(qsa_dense_scores(q, kv, None, None, ks, ke, score_divisor=QSA_DIV), QSA_TOPK)
    assert_same(got, ref)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qsa_per_row_and_whole_call_recovery(dtype, monkeypatch):
    """Forced per-row (<= 64 bad rows) and whole-call (> 64 bad rows) recovery match dense reference bit-for-bit."""
    q, kv, _, _, ks, ke = make_qsa_call(257, 20000, dtype, scaled=False, weighted=False, seed=11)
    ref = canonical_topk(qsa_dense_scores(q, kv, None, None, ks, ke, score_divisor=QSA_DIV), QSA_TOPK)

    # 1. Per-row recovery
    bad_rows = torch.arange(256, 256 - 9 * 17, -17, device="cuda")
    orig_seed_prep = launch.seed_prep

    def closed_some(sample, ks_, ke_, lo, hi, topk, slack, k_min, origin, inv_delta, th_bucket, cand_cnt):
        orig_seed_prep(sample, ks_, ke_, lo, hi, topk, slack, k_min, origin, inv_delta, th_bucket, cand_cnt)
        th_bucket[bad_rows] = 0
        inv_delta[bad_rows] = 255.0 / 1e-6

    monkeypatch.setattr(launch, "seed_prep", closed_some)
    sel = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=dtype, pruning="off",
                             return_scores=True, score_divisor=QSA_DIV)
    got = sel.run(q, kv, None, ks, ke, None)
    assert sel.last_info.bad_rows == 9
    assert_same(got, ref)

    # 2. Whole-call recovery
    monkeypatch.setattr(launch, "seed_prep", orig_seed_prep)
    monkeypatch.setattr(topk_mod, "candidate_cap", lambda topk, num_q, seq_len_kv, num_heads=32: 520)
    sel2 = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=dtype, pruning="off",
                              return_scores=True, score_divisor=QSA_DIV)
    got2 = sel2.run(q, kv, None, ks, ke, None)
    assert sel2.last_info.bad_rows > 64
    assert_same(got2, ref)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qsa_cuda_graph_and_custom_op(dtype):
    """CUDA Graph capture/replay and torch.ops.flashtopk.select match eager output bit-for-bit."""
    q, kv, _, _, ks, ke = make_qsa_call(256, 16384, dtype, scaled=False, weighted=False, seed=42)
    sel = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=dtype, pruning="off",
                             return_scores=True, score_divisor=QSA_DIV).plan(256, 16384, warmup=True)
    eager = sel.run(q, kv, None, ks, ke, None)

    gs = torch.empty_like(eager[0])
    gi = torch.empty_like(eager[1])
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        sel.run(q, kv, None, ks, ke, None, out=(gs, gi))
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sel.run(q, kv, None, ks, ke, None, out=(gs, gi))
    gs.zero_()
    gi.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert_same((gs, gi), eager)

    # Custom op parity
    op_scores, op_indices = torch.ops.flashtopk.select(
        q, kv, None, ks, ke, None, QSA_TOPK, "off", None, True, QSA_DIV
    )
    assert_same((op_scores, op_indices), eager)


def test_qsa_api_contracts_empty_and_workspace():
    """will_prune, workspace_bytes, warmup(0,0), empty KV, and geometric plan growth contracts."""
    assert flashtopk.will_prune(4096, 262144, dtype=torch.bfloat16, num_heads=4) is False
    assert flashtopk.will_prune(4096, 262144, dtype=torch.float8_e4m3fn, num_heads=4) is False
    ws_qsa = flashtopk.workspace_bytes(4096, 32768, topk=512, dtype=torch.bfloat16, pruning="off", num_heads=4)
    ws_dsa = flashtopk.workspace_bytes(4096, 32768, topk=2048, dtype=torch.bfloat16, pruning="off", num_heads=32)
    assert 0 < ws_qsa < ws_dsa

    sel = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=torch.bfloat16, pruning="off", score_divisor=QSA_DIV)
    sel.plan(0, 0, warmup=True)
    assert sel._arena is None

    # Empty KV returns -1 padding safely
    q = torch.randn(8, 4, 128, dtype=torch.bfloat16, device="cuda")
    kv_empty = torch.empty(0, 128, dtype=torch.bfloat16, device="cuda")
    ks = torch.zeros(8, dtype=torch.int32, device="cuda")
    ke = torch.zeros(8, dtype=torch.int32, device="cuda")
    idx = sel.run(q, kv_empty, None, ks, ke, None)
    assert idx.shape == (8, QSA_TOPK) and bool((idx == -1).all())

    # Short-row split-dense direct path (16, 64, 256 rows) & multi-split scan (300 rows) bit-exactness
    for rows, nk in ((16, 32768), (64, 65536), (256, 32768), (300, 32768)):
        q_s, kv_s, _, _, ks_s, ke_s = make_qsa_call(rows, nk, torch.float8_e4m3fn, seed=rows)
        s_s = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=torch.float8_e4m3fn, pruning="off",
                                 return_scores=True, score_divisor=QSA_DIV)
        got_s = s_s.run(q_s, kv_s, None, ks_s, ke_s, None)
        ref_s = canonical_topk(qsa_dense_scores(q_s, kv_s, None, None, ks_s, ke_s, score_divisor=QSA_DIV), QSA_TOPK)
        assert_same(got_s, ref_s)

    # pruning="always" rejected for H=4
    with pytest.raises(ValueError):
        flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=torch.bfloat16, pruning="always")


def test_qsa_streaming_staged_ieee12_and_subrefinement():
    """Streaming Select(STAGED) for fast_max < n <= 32768: 1-pass IEEE-12, 2nd-level 12-bit mantissa
    refinement (>256 in one top-12-bit bin), 24-bit tie fallback, and extended 256x64K split-dense."""
    g = torch.Generator(device="cuda").manual_seed(2026)
    rows, splits, k = 4, 32, QSA_TOPK
    n = splits * k  # 16,384 (> fast_max=4096, <= 32768 -> _stream_ieee12_staged)
    vals = torch.empty((rows, n), dtype=torch.float32, device="cuda")
    idxs = torch.arange(n, dtype=torch.int32, device="cuda").unsqueeze(0).expand(rows, n).contiguous()
    # Row 0: standard Gaussian (1-pass IEEE-12 direct)
    vals[0] = torch.randn(n, generator=g, device="cuda", dtype=torch.float32)
    # Row 1: >256 elements inside a single top-12-bit IEEE octave -> triggers 2nd-level 12-bit refinement
    vals[1] = 64.0 + torch.rand(n, generator=g, device="cuda", dtype=torch.float32) * 0.05
    # Row 2: >256 elements sharing top 24 bits -> triggers exact 4-pass radix fallback
    vals[2] = 100.0 + torch.rand(n, generator=g, device="cuda", dtype=torch.float32) * 1e-6
    # Row 3: exact ties, +/-0.0, -inf, and NaN mixed
    vals[3] = torch.randint(-3, 4, (n,), generator=g, device="cuda", dtype=torch.int32).float()
    vals[3, ::7] = -0.0
    vals[3, ::11] = float("-inf")
    vals[3, ::29] = float("nan")

    row_map = torch.arange(rows, dtype=torch.int32, device="cuda")
    got_s = torch.empty((rows, k), dtype=torch.float32, device="cuda")
    got_i = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    launch.select_staged(vals.view(rows * splits, k), idxs.view(rows * splits, k), row_map, got_s, got_i,
                         write_scores=True)
    ref = canonical_topk(torch.where(torch.isfinite(vals), vals, torch.full_like(vals, float("-inf"))), k)
    assert_same((got_s, got_i), ref)

    # End-to-end extended short-row split-dense: 64 x 131072 (16 splits -> n=8192) & 256 x 65536 (8 splits)
    for r_cnt, nk in ((64, 131072), (256, 65536)):
        q_s, kv_s, _, _, ks_s, ke_s = make_qsa_call(r_cnt, nk, torch.float8_e4m3fn, seed=r_cnt + nk)
        sel = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=torch.float8_e4m3fn, pruning="off",
                                 return_scores=True, score_divisor=QSA_DIV)
        got = sel.run(q_s, kv_s, None, ks_s, ke_s, None)
        assert sel.last_info.bad_rows == 0
        ref_e2e = canonical_topk(qsa_dense_scores(q_s, kv_s, None, None, ks_s, ke_s, score_divisor=QSA_DIV), QSA_TOPK)
        assert_same(got, ref_e2e)


def test_qsa_select_dense_bounds_adversarial():
    """Select(DENSE) 1-FSETP v_cut/v_gt_cut fast filter under extreme offsets, +/-0.0, +/-inf, NaN, and edge pivots."""
    g = torch.Generator(device="cuda").manual_seed(777)
    rows, n, k = 6, 8192, QSA_TOPK
    dense = torch.empty((rows, n), dtype=torch.float32, device="cuda")
    # Row 0: huge positive offset (|worst| >> span, stresses |bias| slack)
    dense[0] = 1.0e6 + torch.rand(n, generator=g, device="cuda", dtype=torch.float32) * 0.5
    # Row 1: huge negative offset
    dense[1] = -1.0e6 + torch.rand(n, generator=g, device="cuda", dtype=torch.float32) * 0.5
    # Row 2: pivot at bin 0 (few above -inf)
    dense[2] = float("-inf")
    dense[2, : k + 37] = torch.randn(k + 37, generator=g, device="cuda", dtype=torch.float32)
    # Row 3: dense spike at top bin 4095
    dense[3] = torch.randn(n, generator=g, device="cuda", dtype=torch.float32) - 10.0
    dense[3, :600] = 50.0
    # Row 4: mixed +/-0.0, +inf, -inf, NaN
    dense[4] = torch.randn(n, generator=g, device="cuda", dtype=torch.float32) * 0.01
    dense[4, :400] = -0.0
    dense[4, 400:800] = 0.0
    dense[4, ::17] = float("nan")
    dense[4, ::53] = float("inf")
    dense[4, ::71] = float("-inf")
    # Row 5: subnormal / tiny span
    dense[5] = torch.rand(n, generator=g, device="cuda", dtype=torch.float32) * 1.0e-30

    ks = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ke = torch.full((rows,), n, dtype=torch.int32, device="cuda")
    row_map = torch.arange(rows, dtype=torch.int32, device="cuda")
    got_s = torch.empty((rows, k), dtype=torch.float32, device="cuda")
    got_i = torch.empty((rows, k), dtype=torch.int32, device="cuda")
    launch.select_dense(dense, ks, ke, row_map, got_s, got_i, splits=1, write_scores=True)
    ref_dense = canonical_topk(torch.where(torch.isfinite(dense), dense, torch.full_like(dense, float("-inf"))), k)
    assert_same((got_s, got_i), ref_dense)


@pytest.mark.skipif(gpu_arch() != 10, reason="SM100 dense grid")
@pytest.mark.parametrize("rows", [1024, 16384])
def test_qsa_sm100_dense_grid(monkeypatch, rows):
    """The 1M x 16K sample uses 4093 keys. A hybrid tail would launch negative query tiles."""
    monkeypatch.delenv("FLASHTOPK_QSA_BLOCK_Q", raising=False)
    monkeypatch.setattr(launch, "sm_count", lambda device: 152)
    width = 4093
    tiles = rows // 64
    splits, _, tail = launch.qsa_scan_schedule(rows, width, 152, next_n=64, dense=False)
    assert (tail > 1) if rows == 16384 else (splits > 1)
    compile_scan = launch._compile_qsa_scan_sm100

    def checked_compile(*spec):
        kernel = compile_scan(*spec)

        def checked_launch(*args):
            assert args[-4:-1] == (splits, tiles, 1)
            return kernel(*args)

        return checked_launch

    monkeypatch.setattr(launch, "_compile_qsa_scan_sm100", checked_compile)
    q = torch.ones((rows, 4, 128), dtype=torch.float8_e4m3fn, device="cuda")
    kv = torch.ones((width, 128), dtype=q.dtype, device=q.device)
    lo = torch.zeros(rows, dtype=torch.int32, device=q.device)
    hi = torch.full_like(lo, width)
    out = torch.full((rows, 4096), -1.0, dtype=torch.float32, device=q.device)
    launch.scan_dense(q, kv, None, None, lo, hi, out, torch.empty_like(lo))
    assert bool((out[:, :width] == 512.0).all())
    assert bool((out[:, width:] == -1.0).all())


@pytest.mark.skipif(gpu_arch() != 10, reason="SM100 whole-call grid")
@pytest.mark.parametrize("keys,chunk", [(32768, 16384), (49152, 10880)])
def test_qsa_sm100_active_recovery(keys, chunk, monkeypatch):
    """Force a full recovery batch and a ragged tail with the 128K and 192K prefill plans."""
    from flashtopk.kernels.selection import H_BAD, H_OVERFLOW, RECOVERY_ROWS

    monkeypatch.delenv("FLASHTOPK_QSA_BLOCK_Q", raising=False)
    rows = chunk + 1025
    dtype = torch.float8_e4m3fn
    sel = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=dtype, pruning="off", return_scores=True)
    sel.plan(65536, keys, warmup=False)
    sel._health[H_OVERFLOW] = 1
    sel._health[H_BAD] = RECOVERY_ROWS + 1
    q = torch.ones((rows, 4, 128), dtype=dtype, device="cuda")
    kv = torch.ones((keys, 128), dtype=dtype, device=q.device)
    starts = torch.arange(rows, device=q.device, dtype=torch.int32)
    ends = starts + QSA_TOPK
    scores = torch.full((rows, QSA_TOPK), -1.0, device=q.device)
    indices = torch.full_like(scores, -1, dtype=torch.int32)
    sel._recovery.run(q, kv, None, None, starts, ends, sel._health, sel._bad_rows, scores, indices)
    # Every valid score is tied. The exact result must contain the entire window in order.
    assert bool((scores == 512.0).all())
    assert torch.equal(indices, starts[:, None] + torch.arange(QSA_TOPK, device=q.device, dtype=torch.int32))


def test_qsa_zero_health_isolation():
    """Direct-dense path reports zero health even after an earlier scan call on the same Selector."""
    sel = flashtopk.Selector(QSA_TOPK, num_heads=4, dtype=torch.bfloat16, pruning="off")
    q1, kv1, _, _, ks1, ke1 = make_qsa_call(300, 32768, torch.bfloat16, seed=1)
    sel.run(q1, kv1, None, ks1, ke1, None)
    q2, kv2, _, _, ks2, ke2 = make_qsa_call(64, 32768, torch.bfloat16, seed=2)
    sel.run(q2, kv2, None, ks2, ke2, None)
    assert sel.last_info.bad_rows == 0
    assert bool((sel.last_info.health == 0).all())
