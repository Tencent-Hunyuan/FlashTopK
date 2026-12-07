"""BF16/FP8 Ascend contracts; safe to collect without torch_npu.

Run extended K coverage with FLASHTOPK_ASCEND_EXTENDED=1. Exact bit comparisons
use the Ascend scorer, not a differently rounded CPU/BF16 matmul reference.
"""

import os

import pytest
import torch

pytest.importorskip("torch_npu", reason="Ascend tests require torch_npu")
if not torch.npu.is_available():
    pytest.skip("Ascend is unavailable", allow_module_level=True)

import flashtopk
from flashtopk.backends import ascend_kernels
from flashtopk.backends.ascend import canonical_select

DEVICE = torch.device("npu", torch.npu.current_device())


@pytest.fixture(autouse=True)
def clean_config(monkeypatch):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "exact")
    # Preserve the decoded-BF16 scoring oracle for the original compatibility
    # suite; native FP8 and execution contracts are tested separately.
    monkeypatch.setenv("FLASHTOPK_ASCEND_FP8_MODE", "decode")
    monkeypatch.setenv("FLASHTOPK_ASCEND_KEY_BLOCK", "128")
    monkeypatch.setenv("FLASHTOPK_ASCEND_SAMPLES", "2048")
    monkeypatch.delenv("FLASHTOPK_ASCEND_CANDIDATE_CAP", raising=False)
    monkeypatch.delenv("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", raising=False)
    monkeypatch.delenv("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", raising=False)
    monkeypatch.delenv("FLASHTOPK_ASCEND_PRUNE_COSTS", raising=False)
    monkeypatch.delenv("FLASHTOPK_ASCEND_PRUNE_COSTS_24", raising=False)
    monkeypatch.delenv("FLASHTOPK_ASCEND_PRUNE_COLS", raising=False)


def make_call(rows=3, length=65, seed=42, varied=True):
    # CPU generation is reproducible without relying on Ascend generator support.
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(rows, 32, 128, generator=g).bfloat16()
    kv = torch.randn(length, 128, generator=g).bfloat16()
    w = torch.randn(rows, 32, generator=g) * 0.1
    ks = torch.zeros(rows, dtype=torch.int32)
    ke = torch.full((rows,), length, dtype=torch.int32)
    if varied and rows >= 3:
        ke[0] = 0
        ks[1] = min(3, length)
        ke[1] = min(8, length)
    return tuple(t.to(DEVICE) for t in (q, kv, w, ks, ke))


def selector(k=7, chunk=2, scores=True, pruning="off"):
    return flashtopk.Selector(topk=k, dtype=torch.bfloat16, device=DEVICE,
                              pruning=pruning, chunk_size=chunk, return_scores=scores)


def dense_reference(args, k):
    scores = ascend_kernels.score_block(*args)
    indices = torch.arange(scores.shape[1], device=DEVICE, dtype=torch.int32)
    return canonical_select(scores, indices.expand(scores.shape[0], -1), k)


def assert_bits(actual, expected):
    a, b = (tuple(t.cpu() for t in pair) for pair in (actual, expected))
    assert torch.equal(a[1], b[1])
    assert torch.equal(a[0].view(torch.int32), b[0].view(torch.int32))


@pytest.mark.parametrize("mode", ["exact", "candidate"])
@pytest.mark.parametrize("rows,length", [(3, 65), (5, 257), (9, 513)])
@pytest.mark.parametrize("k", [1, 7, 64])
def test_small_exact_bits(monkeypatch, mode, rows, length, k):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    args = make_call(rows, length)
    s = selector(k)
    assert s.plan(rows, length, warmup=False) is s
    got = s.run(*args)
    assert got[0].dtype == torch.float32
    assert got[1].dtype == torch.int32
    assert_bits(got, dense_reference(args, k))
    assert s.last_info.health.numel() == 8


@pytest.mark.skipif(os.getenv("FLASHTOPK_ASCEND_EXTENDED") != "1",
                    reason="set FLASHTOPK_ASCEND_EXTENDED=1 for large K")
@pytest.mark.parametrize("k", [777, 2048, 4096])
@pytest.mark.parametrize("mode", ["exact", "candidate"])
def test_extended_k(monkeypatch, k, mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setenv("FLASHTOPK_ASCEND_KEY_BLOCK", "8192")
    args = make_call(3, 4353)
    assert_bits(selector(k).run(*args), dense_reference(args, k))


def test_independent_cpu_fp32_reference():
    args = make_call(5, 257)
    q, kv, w, ks, ke = (t.cpu() for t in args)
    ref = (torch.einsum("rhd,ld->rhl", q.float(), kv.float()).relu()
           * w[:, :, None]).sum(1)
    cols = torch.arange(kv.shape[0])[None, :]
    inside = (cols >= ks[:, None]) & (cols < ke[:, None])
    actual = ascend_kernels.score_block(*args).cpu()
    # BF16 products accumulate in FP32; allow head reduction ordering error.
    torch.testing.assert_close(actual[inside], ref[inside], rtol=2e-3, atol=2e-3)
    assert torch.isneginf(actual[~inside]).all()
    chosen = selector(7).run(*args)[1].cpu()
    for row in range(q.shape[0]):
        valid = torch.nonzero(inside[row]).flatten()
        if valid.numel() < 7:
            continue
        cutoff = ref[row, valid].topk(7).values[-1]
        # Twice the score tolerance separates robust membership from ties.
        margin = 2 * (2e-3 + 2e-3 * ref[row].abs())
        selected = torch.zeros(kv.shape[0], dtype=torch.bool)
        selected[chosen[row][chosen[row] >= 0].long()] = True
        assert selected[inside[row] & (ref[row] > cutoff + margin)].all()
        assert not selected[inside[row] & (ref[row] < cutoff - margin)].any()


def test_score_block_slices_gather_and_random_chunk_bits():
    args = make_call(9, 513)
    full = ascend_kernels.score_block(*args)
    parts = [ascend_kernels.score_block(*args, start=a, end=min(a + 65, 513))
             for a in range(0, 513, 65)]
    joined = torch.cat(parts, dim=1)
    assert torch.equal(joined.cpu().view(torch.int32), full.cpu().view(torch.int32))
    positions = torch.tensor([0, 32, 64, 256, 512], device=DEVICE, dtype=torch.int64)
    gathered = ascend_kernels.score_block(*args, key_indices=positions)
    expected = full[:, positions.long()]
    assert torch.equal(gathered.cpu().view(torch.int32), expected.cpu().view(torch.int32))
    ref = dense_reference(args, 64)
    for chunk in (1, 3, 16):
        assert_bits(selector(64, chunk).run(*args), ref)
    wide_windows = (*args[:3], args[3].long(), args[4].long())
    assert_bits(selector(64).run(*wide_windows), ref)


@pytest.mark.parametrize("mode", ["exact", "candidate"])
def test_ties_and_chunk_invariance(monkeypatch, mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    args = list(make_call(9, 257, varied=False))
    args[1] = args[1][:1].expand(257, -1).contiguous()
    ref = dense_reference(args, 64)
    assert torch.equal(ref[1].cpu(), torch.arange(64, dtype=torch.int32).expand(9, -1))
    for chunk in (1, 3, 16):
        assert_bits(selector(64, chunk).run(*args), ref)


def test_signed_zero_and_finite_only_canonical():
    scores = torch.tensor([[-0.0, 0.0, float("nan"), float("inf"),
                            -float("inf"), 2.0, -1.0]], device=DEVICE)
    keys = torch.arange(7, device=DEVICE, dtype=torch.int32)[None, :]
    values, indices = canonical_select(scores, keys, 7)
    assert indices.cpu().tolist() == [[5, 0, 1, 6, -1, -1, -1]]
    expected = torch.tensor([[2.0, -0.0, 0.0, -1.0, -float("inf"),
                              -float("inf"), -float("inf")]])
    assert torch.equal(values.cpu().view(torch.int32), expected.view(torch.int32))


@pytest.mark.parametrize("k", [1, 7, 64, 300])
def test_canonical_against_independent_pair_order(k):
    g = torch.Generator().manual_seed(73)
    values = torch.randint(-3, 4, (4, 257), generator=g).float()
    keys = torch.stack([torch.randperm(257, generator=g) for _ in range(4)]).int()
    values[:, 0] = float("nan")
    values[:, 1] = float("inf")
    values[:, 2] = -float("inf")
    expected_values = torch.full((4, k), -float("inf"))
    expected_keys = torch.full((4, k), -1, dtype=torch.int32)
    for row in range(4):
        order = sorted((j for j in range(257) if torch.isfinite(values[row, j])),
                       key=lambda j: (-float(values[row, j]), int(keys[row, j])))[:k]
        expected_values[row, :len(order)] = values[row, order]
        expected_keys[row, :len(order)] = keys[row, order]
    got = canonical_select(values.to(DEVICE), keys.to(DEVICE), k)
    assert_bits(got, (expected_values, expected_keys))


def test_nonfinite_end_to_end():
    args = list(make_call(varied=False))
    args[1][0].fill_(float("nan"))
    args[1][1].fill_(float("inf"))
    args[1][2].fill_(-float("inf"))
    got = selector(64).run(*args)
    assert_bits(got, dense_reference(args, 64))
    assert torch.isfinite(got[0][got[1] >= 0]).all()
    # The contract filters nonfinite *scores*. Cube arithmetic/ReLU need not
    # propagate every nonfinite operand to a nonfinite final score.


@pytest.mark.parametrize("rows,length", [(0, 65), (3, 0), (0, 0)])
@pytest.mark.parametrize("mode", ["exact", "candidate"])
def test_empty(monkeypatch, rows, length, mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    args = make_call(rows, length)
    got = selector().run(*args)
    assert got[0].shape == got[1].shape == (rows, 7)
    assert torch.isneginf(got[0]).all()
    assert (got[1] == -1).all()


def test_candidate_overflow_recovery(monkeypatch):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    monkeypatch.setenv("FLASHTOPK_ASCEND_CANDIDATE_CAP", "2")
    monkeypatch.setenv("FLASHTOPK_ASCEND_SAMPLES", "1")
    args = list(make_call(varied=False))
    args[2].zero_()  # All 65 keys pass the gate: guaranteed overflow.
    s = selector()
    assert_bits(s.run(*args), dense_reference(args, 7))
    health = s.last_info.health.cpu()
    assert health[0] == 3 and health[7] == 3


def test_candidate_underfill_recovery(monkeypatch):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    monkeypatch.setenv("FLASHTOPK_ASCEND_SAMPLES", "1")
    original = ascend_kernels.score_block

    def high_sample(*args, **kwargs):
        result = original(*args, **kwargs)
        # Deliberately over-tight gate; never assume a random sample underfills.
        if kwargs.get("key_indices") is not None:
            return torch.full_like(result, 1e30)
        return result

    args = make_call(varied=False)
    expected = dense_reference(args, 7)
    monkeypatch.setattr(ascend_kernels, "score_block", high_sample)
    s = selector()
    assert_bits(s.run(*args), expected)
    health = s.last_info.health.cpu()
    assert health[0] == 0 and health[1] == 3 and health[7] == 3


@pytest.mark.parametrize("scores", [False, True])
def test_out_select_and_custom_op(monkeypatch, scores):
    # Avoid inheriting a cached selector constructed under another mode.
    import flashtopk.topk as topk_module
    monkeypatch.setattr(topk_module, "_SELECTORS", {})
    args = make_call()
    ref = dense_reference(args, 7)
    out = (torch.empty_like(ref[0]), torch.empty_like(ref[1])) if scores else torch.empty_like(ref[1])
    s = selector(scores=scores)
    assert s.run(*args, out=out) is out
    got = flashtopk.select(*args, topk=7, pruning="off", chunk_size=2,
                            return_scores=scores)
    if scores:
        assert_bits(out, ref)
        assert_bits(got, ref)
    else:
        assert torch.equal(out.cpu(), ref[1].cpu())
        assert torch.equal(got.cpu(), ref[1].cpu())
    op = torch.ops.flashtopk.select(*args, None, 7, "off", 2, scores)
    if scores:
        assert_bits(op, ref)
    else:
        assert op[0].shape == (3, 0)
        assert torch.equal(op[1].cpu(), ref[1].cpu())


def test_custom_op_fake():
    from torch._subclasses.fake_tensor import FakeTensorMode
    args = make_call()
    with FakeTensorMode() as mode:
        fake = tuple(mode.from_tensor(t) for t in args)
        values, indices = torch.ops.flashtopk.select(*fake, None, 7, "off", 2, True)
        assert values.shape == indices.shape == (3, 7)
        assert values.dtype == torch.float32 and indices.dtype == torch.int32
        assert values.device.type == indices.device.type == "npu"


@pytest.mark.parametrize("lo,hi", [(-1, 10), (20, 10), (0, 66)])
def test_invalid_windows(lo, hi):
    args = list(make_call())
    args[3].fill_(lo)
    args[4].fill_(hi)
    with pytest.raises(ValueError):
        selector().run_checked(*args)


@pytest.mark.parametrize("operand,dtype", [(0, torch.float32), (1, torch.float32),
                                            (2, torch.bfloat16), (3, torch.float32)])
def test_invalid_operand_dtype(operand, dtype):
    args = list(make_call())
    args[operand] = args[operand].to(dtype)
    with pytest.raises((ValueError, TypeError)):
        selector().run(*args)


def test_invalid_out_and_selector():
    args = make_call()
    with pytest.raises(ValueError):
        selector().run(*args, out=torch.empty(3, 7, device=DEVICE))
    with pytest.raises(ValueError):
        selector(scores=False).run(*args, out=torch.empty(3, 7, device=DEVICE, dtype=torch.int64))
    with pytest.raises(ValueError):
        flashtopk.Selector(topk=7, dtype=torch.float32, device=DEVICE)
    with pytest.raises(ValueError):
        selector(chunk=0)


@pytest.mark.parametrize("default_dtype", [torch.bfloat16, torch.float64])
def test_plan_warmup_with_non_fp32_default(default_dtype):
    args = make_call()
    expected = dense_reference(args, 7)
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        s = selector()
        assert s.plan(args[0].shape[0], args[1].shape[0]) is s
        assert_bits(s.run(*args), expected)
    finally:
        torch.set_default_dtype(original_dtype)


def test_mode_read_at_construction(monkeypatch):
    s = selector()
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    assert s._ascend_backend.mode == "exact"
    assert selector()._ascend_backend.mode == "candidate"


def pruning_friendly_call(length=385, rows=3):
    # Collinear positive heads make omitted-positive folding tight. Sampling
    # all keys gives candidate mode a strong gate without relying on chance.
    q = torch.ones(rows, 32, 128, dtype=torch.bfloat16)
    kv = torch.full((length, 128), 2.0**-10, dtype=torch.bfloat16)
    kv[:32] = 1
    w = torch.ones(rows, 32, dtype=torch.float32)
    ks = torch.zeros(rows, dtype=torch.int32)
    ke = torch.full((rows,), length, dtype=torch.int32)
    return tuple(t.to(DEVICE) for t in (q, kv, w, ks, ke))


def assert_pruning_stats(s, screened, live):
    stats = s.last_info.pruning_stats
    assert stats.dtype == torch.int64
    assert stats.shape == (2,)
    assert stats.device == torch.device(DEVICE)
    assert stats.cpu().tolist() == [screened, live]


@pytest.mark.parametrize("mode,policy,tail", [
    ("exact", "off", 31), ("exact", "always", 32), ("exact", "adaptive", 33),
    ("candidate", "off", 33), ("candidate", "always", 31), ("candidate", "adaptive", 32),
])
def test_pruning_policy_signed_score_bits(monkeypatch, mode, policy, tail):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COSTS", "0,0,1")
    args = list(make_call(5, 128 + tail, seed=93, varied=False))
    # Exercise omitted positives (>14), negative aggregates and zero weights.
    w = args[2].cpu().abs() + 0.01
    w[1, 23:] *= -1
    w[2, 14:] *= -1
    w[3] *= -1
    w[4].zero_()
    args[2] = w.to(DEVICE)
    args[3][1] = 3
    args[4][2] = 8
    args[4][4] = 0
    expected = dense_reference(args, 7)
    s = selector(chunk=5, pruning=policy)
    assert_bits(s.run(*args), expected)
    stats = s.last_info.pruning_stats.cpu()
    assert stats.dtype == torch.int64 and stats.shape == (2,)
    assert 0 <= stats[1] <= stats[0]
    if policy == "off":
        assert_pruning_stats(s, 0, 0)
        assert not s.last_info.pruned
    else:
        # A 128-key exact prefix is unmasked; candidate samples are uncounted.
        tiles = (tail + 31) // 32 if mode == "exact" else (128 + tail + 31) // 32
        assert int(stats[0]) == 5 * tiles
        assert s.last_info.pruned


@pytest.mark.parametrize("tail", [31, 32, 33])
@pytest.mark.parametrize("sample_kind", ["none", "shared", "per_row", "invalid"])
def test_pruning_bound_dominates_scorer(tail, sample_kind):
    from flashtopk.backends.ascend_pruning import build_plan

    args = list(make_call(5, 7 + tail, seed=106, varied=False))
    w = args[2].cpu().abs() + 0.01
    w[1, 23:] *= -1
    w[2, 14:] *= -1
    w[3] *= -1
    w[4].zero_()
    args[2] = w.to(DEVICE)
    args[3][1] = 10
    args[4][2] = 7 + tail - 3
    q, kv, weights, ks, ke = args
    sample = None if sample_kind == "none" else kv[:7].contiguous()
    valid = None
    if sample_kind == "shared":
        valid = torch.tensor([True, False, True, False, True, True, False], device=DEVICE)
    elif sample_kind in ("per_row", "invalid"):
        valid = torch.full((5, 7), sample_kind == "per_row", device=DEVICE, dtype=torch.bool)
        valid[0] = False
    plan = build_plan(q, weights, sample_kv=sample, sample_valid=valid)
    for tensor, shape, dtype in zip(plan, [(5, 16, 128), (5, 16), (5,), (5,)],
                                    [torch.bfloat16, torch.float32, torch.float32, torch.bool]):
        assert tensor.shape == shape and tensor.dtype == dtype
        assert tensor.device == q.device and tensor.is_contiguous()
    assert plan[3].all()
    full = ascend_kernels.score_block(*args, start=7)
    gate = full[:, tail // 2].contiguous()
    bounds, mask = ascend_kernels.bound_block(plan, kv, ks, ke, gate, start=7)
    assert bounds.dtype == torch.float32 and bounds.shape == (5, tail)
    assert mask.dtype == torch.int32 and mask.shape == (5, (tail + 31) // 32)
    finite = torch.isfinite(full)
    assert (bounds[finite] >= full[finite]).all()
    columns = torch.arange(7, 7 + tail, device=DEVICE)[None, :]
    inside = (columns >= ks[:, None]) & (columns < ke[:, None])
    assert torch.isneginf(bounds[~inside]).all()
    keep = inside & (bounds >= gate[:, None])
    expected_mask = torch.stack([keep[:, a:a + 32].any(dim=1)
                                 for a in range(0, tail, 32)], dim=1).int()
    assert torch.equal(mask.cpu(), expected_mask.cpu())
    scored = ascend_kernels.score_block(*args, start=7, tile_mask=mask)
    live = mask.repeat_interleave(32, dim=1)[:, :tail].bool()
    expected = torch.where(live, full, -torch.inf)
    assert torch.equal(scored.cpu().view(torch.int32), expected.cpu().view(torch.int32))


@pytest.mark.parametrize("scale", [2.0**-20, 2.0**20])
def test_pruning_bound_extreme_finite_dominance(scale):
    from flashtopk.backends.ascend_pruning import build_plan

    args = list(make_call(3, 33, seed=112, varied=False))
    q = args[0].float()
    args[0] = (q.sign() * q.abs().clamp(min=0.125) * scale).bfloat16()
    args[1] = (args[1].float() * scale).bfloat16()
    args[2] = args[2].sign() * args[2].abs().clamp(min=0.125) * scale
    plan = build_plan(args[0], args[2])
    assert plan[3].all()
    gate = torch.zeros(3, device=DEVICE, dtype=torch.float32)
    bounds, _ = ascend_kernels.bound_block(plan, args[1], args[3], args[4], gate)
    full = ascend_kernels.score_block(*args)
    assert torch.isfinite(full).all()
    assert not torch.isnan(bounds).any()
    assert (bounds >= full).all()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"),
                                 2.0**-40, 2.0**40])
@pytest.mark.parametrize("operand", [0, 2])
def test_pruning_unsafe_plan_keeps_tiles(bad, operand):
    from flashtopk.backends.ascend_pruning import build_plan

    args = list(pruning_friendly_call(length=33, rows=1))
    args[operand].flatten()[0] = bad
    plan = build_plan(args[0], args[2])
    assert not plan[3].any()
    gate = torch.full((1,), 1e30, device=DEVICE, dtype=torch.float32)
    bounds, mask = ascend_kernels.bound_block(plan, args[1], args[3], args[4], gate)
    assert torch.isposinf(bounds).all()
    assert mask.cpu().tolist() == [[1, 1]]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"),
                                 0.0, 2.0**-80, 2.0**80])
def test_pruning_unsafe_keys_keep_tiles(bad):
    from flashtopk.backends.ascend_pruning import build_plan

    args = list(pruning_friendly_call(length=33, rows=1))
    args[1].fill_(bad)
    plan = build_plan(args[0], args[2])
    assert plan[3].all()
    gate = torch.full((1,), 1e30, device=DEVICE, dtype=torch.float32)
    bounds, mask = ascend_kernels.bound_block(plan, args[1], args[3], args[4], gate)
    assert torch.isposinf(bounds).all()
    assert mask.cpu().tolist() == [[1, 1]]


@pytest.mark.parametrize("gate_value", [float("nan"), float("inf"), -float("inf")])
def test_pruning_nonfinite_gate_keeps_tiles(gate_value):
    from flashtopk.backends.ascend_pruning import build_plan

    q, kv, w, ks, ke = pruning_friendly_call(length=33, rows=1)
    plan = build_plan(q, w)
    gate = torch.full((1,), gate_value, device=DEVICE, dtype=torch.float32)
    _, mask = ascend_kernels.bound_block(plan, kv, ks, ke, gate)
    assert mask.cpu().tolist() == [[1, 1]]


def test_pruning_bound_equality_is_retained():
    from flashtopk.backends.ascend_pruning import build_plan

    q, kv, w, ks, ke = pruning_friendly_call(length=33, rows=1)
    kv.fill_(1)
    plan = build_plan(q, w)
    gate = torch.zeros(1, device=DEVICE, dtype=torch.float32)
    bounds, _ = ascend_kernels.bound_block(plan, kv, ks, ke, gate)
    gate = bounds[:, 0].contiguous()
    equal_bounds, mask = ascend_kernels.bound_block(plan, kv, ks, ke, gate)
    assert (equal_bounds == gate[:, None]).all()
    assert mask.cpu().tolist() == [[1, 1]]
    _, rejected = ascend_kernels.bound_block(plan, kv, ks, ke, gate + 1)
    assert rejected.cpu().tolist() == [[0, 0]]


@pytest.mark.parametrize("tail", [31, 32, 33])
@pytest.mark.parametrize("pattern", ["all_reject", "mixed", "all_survive"])
def test_score_block_conditional_mask_bits(tail, pattern):
    args = list(make_call(3, 5 + tail, seed=118, varied=False))
    args[3][1] = 8
    args[4][1] = 5 + tail - 3
    args[4][2] = 0
    full = ascend_kernels.score_block(*args, start=5)
    tiles = (tail + 31) // 32
    mask = torch.full((3, tiles), int(pattern == "all_survive"), dtype=torch.int32)
    if pattern == "mixed":
        for row in range(3):
            mask[row] = (torch.arange(tiles) + row) % 2
    mask = mask.to(DEVICE)
    got = ascend_kernels.score_block(*args, start=5, tile_mask=mask)
    live = mask.repeat_interleave(32, dim=1)[:, :tail].bool()
    expected = torch.where(live, full, -torch.inf)
    assert torch.equal(got.cpu().view(torch.int32), expected.cpu().view(torch.int32))


@pytest.mark.parametrize("mode", ["exact", "candidate"])
def test_pruning_friendly_skips_tiles(monkeypatch, mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    args = pruning_friendly_call()
    s = selector(pruning="always")
    assert_bits(s.run(*args), dense_reference(args, 7))
    assert s.last_info.pruned
    assert s.last_info.health[7].item() == 0
    # Exact mode scores its first block before screening; candidate sampling
    # is excluded, and only its first physical 32-key tile survives.
    assert_pruning_stats(s, 3 * (9 if mode == "exact" else 13),
                         0 if mode == "exact" else 3)
    assert_bits(s.run(*args), dense_reference(args, 7))
    assert_pruning_stats(s, 3 * (9 if mode == "exact" else 13),
                         0 if mode == "exact" else 3)


@pytest.mark.parametrize("k,prefix,live_tiles", [(7, 128, 0), (129, 256, 5)])
def test_exact_pruning_waits_for_topk_prefix(k, prefix, live_tiles):
    args = pruning_friendly_call()
    s = selector(k, pruning="always")
    assert_bits(s.run(*args), dense_reference(args, k))
    # With k=129 the gate includes tiny keys; their equal scores must survive.
    assert_pruning_stats(s, 3 * ((385 - prefix + 31) // 32), 3 * live_tiles)


@pytest.mark.parametrize("mode", ["exact", "candidate"])
@pytest.mark.parametrize("threshold,enabled", [("1", True), ("0", False)])
def test_adaptive_pruning_forced_decision(monkeypatch, mode, threshold, enabled):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", threshold)
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COSTS", "0,0,1")
    args = pruning_friendly_call() if enabled else make_call(3, 385, seed=124, varied=False)
    s = selector(pruning="adaptive")
    assert_bits(s.run(*args), dense_reference(args, 7))
    assert s.last_info.pruned == enabled
    assert s.last_info.estimate is not None
    if enabled:
        assert_pruning_stats(s, 3 * (9 if mode == "exact" else 13),
                             0 if mode == "exact" else 3)
    else:
        assert s.last_info.estimate > 0
        assert_pruning_stats(s, 0, 0)


@pytest.mark.parametrize("mode", ["exact", "candidate"])
def test_adaptive_pruning_default_minimum(monkeypatch, mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    args = pruning_friendly_call()
    s = selector(pruning="adaptive")
    assert_bits(s.run(*args), dense_reference(args, 7))
    assert not s.last_info.pruned
    assert s.last_info.estimate is None
    assert_pruning_stats(s, 0, 0)


def test_pruning_config_read_at_construction(monkeypatch):
    s = selector(pruning="adaptive")
    assert s._ascend_backend.adaptive_min_keys == 131072
    assert s._ascend_backend.adaptive_threshold == 0.25
    assert s._ascend_backend.prune_costs == (2, 3, 1)
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COSTS", "0,0,1")
    changed = selector(pruning="adaptive")
    assert changed._ascend_backend.adaptive_min_keys == 1
    assert changed._ascend_backend.adaptive_threshold == 1
    assert changed._ascend_backend.prune_costs == (0, 0, 1)
    assert s._ascend_backend.adaptive_min_keys == 131072
    assert s._ascend_backend.adaptive_threshold == 0.25
    assert s._ascend_backend.prune_costs == (2, 3, 1)


def test_pruning_stats_exclude_candidate_recovery(monkeypatch):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    monkeypatch.setenv("FLASHTOPK_ASCEND_CANDIDATE_CAP", "2")
    args = pruning_friendly_call()
    s = selector(pruning="always")
    assert_bits(s.run(*args), dense_reference(args, 7))
    assert s.last_info.health[0].item() == 3
    assert s.last_info.health[7].item() == 3
    assert_pruning_stats(s, 3 * 13, 3)


@pytest.mark.skipif(os.getenv("FLASHTOPK_ASCEND_EXTENDED") != "1",
                    reason="set FLASHTOPK_ASCEND_EXTENDED=1 for large K")
@pytest.mark.parametrize("k", [777, 2048, 4096])
@pytest.mark.parametrize("mode", ["exact", "candidate"])
def test_extended_pruning_bits(monkeypatch, k, mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setenv("FLASHTOPK_ASCEND_KEY_BLOCK", "4096")
    args = list(pruning_friendly_call(length=8193, rows=1))
    args[1][:4096].fill_(1)
    s = selector(k=k, chunk=1, pruning="always")
    assert_bits(s.run(*args), dense_reference(args, k))
    assert s.last_info.pruned
    screened, live = s.last_info.pruning_stats.cpu().tolist()
    assert screened > 0
    if mode == "exact":
        assert screened > live


@pytest.mark.parametrize("costs", ["2,3,1", "100,0,0"])
def test_adaptive_cost_model_rejects_unprofitable_work(monkeypatch, costs):
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COSTS", costs)
    args = pruning_friendly_call()
    s = selector(pruning="adaptive")
    assert_bits(s.run(*args), dense_reference(args, 7))
    assert not s.last_info.pruned
    assert_pruning_stats(s, 0, 0)
    assert (s.last_info.estimate is None) == (costs == "2,3,1")


@pytest.mark.parametrize("costs", ["nan,0,1", "0,inf,1", "-1,0,1", "1,2", "1,2,3,4"])
def test_invalid_ascend_prune_costs(monkeypatch, costs):
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COSTS", costs)
    with pytest.raises(ValueError):
        selector(pruning="adaptive")


def fp8_selector(k=7, chunk=2, scores=True, pruning="off"):
    return flashtopk.Selector(topk=k, dtype=torch.float8_e4m3fn, device=DEVICE,
                             pruning=pruning, chunk_size=chunk, return_scores=scores)


def make_fp8_call(rows=5, length=161, varied=True):
    args = list(make_call(rows, length, seed=151, varied=varied))
    # Quantize on CPU so this fixture does not require an NPU FP8 cast kernel.
    for i in (0, 1):
        args[i] = args[i].cpu().float().to(torch.float8_e4m3fn).to(DEVICE)
    scales = torch.linspace(-1.75, 2.25, length, dtype=torch.float32)
    scales[::11] = 0
    return tuple(args), scales.to(DEVICE)


def decoded_fp8_call(args):
    return tuple(t.cpu().bfloat16().to(DEVICE) if i < 2 else t
                 for i, t in enumerate(args))


def fp8_dense_scores(args, scales):
    # Independent of the new scaled scorer: decode exactly, score BF16, then
    # scale the reduced score (scaling before ReLU is wrong for negative scales).
    full = ascend_kernels.score_block(*decoded_fp8_call(args))
    full = full * scales.reshape(1, -1)
    columns = torch.arange(args[1].shape[0], device=DEVICE)[None, :]
    inside = (columns >= args[3][:, None]) & (columns < args[4][:, None])
    return torch.where(inside, full, -torch.inf)


def fp8_dense_reference(args, scales, k):
    full = fp8_dense_scores(args, scales)
    keys = torch.arange(full.shape[1], device=DEVICE, dtype=torch.int32)
    return canonical_select(full, keys.expand(full.shape[0], -1), k)


@pytest.mark.parametrize("mode,policy,tail", [
    ("exact", "off", 31), ("exact", "always", 32), ("exact", "adaptive", 33),
    ("candidate", "off", 33), ("candidate", "always", 31), ("candidate", "adaptive", 32),
])
def test_fp8_scaled_selection_bits(monkeypatch, mode, policy, tail):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COSTS", "0,0,1")
    args, scales = make_fp8_call(length=128 + tail)
    expected = fp8_dense_reference(args, scales, 7)
    for chunk in (1, 3):
        s = fp8_selector(chunk=chunk, pruning=policy)
        assert s.plan(5, 128 + tail, warmup=False) is s
        # The public contract accepts any scale shape with L elements.
        assert_bits(s.run(*args, kv_scales=scales.reshape(1, -1)), expected)
        assert s.last_info.health.numel() == 8
        if policy == "off":
            assert_pruning_stats(s, 0, 0)


def test_fp8_independent_cpu_fp64_reference():
    args, scales = make_fp8_call(rows=3, length=65, varied=False)
    q, kv, w, ks, ke = (t.cpu() for t in args)
    ref = ((torch.einsum("rhd,ld->rhl", q.double(), kv.double()).relu()
            * w.double()[:, :, None]).sum(1) * scales.cpu().double()[None, :])
    actual = ascend_kernels.score_block(*args, kv_scales=scales).cpu()
    torch.testing.assert_close(actual.double(), ref, rtol=2e-3, atol=2e-3)
    chosen = fp8_selector().run(*args, kv_scales=scales)[1].cpu()
    for row in range(q.shape[0]):
        cutoff = ref[row].topk(7).values[-1]
        margin = 2 * (2e-3 + 2e-3 * ref[row].abs())
        selected = torch.zeros(kv.shape[0], dtype=torch.bool)
        selected[chosen[row][chosen[row] >= 0].long()] = True
        assert selected[ref[row] > cutoff + margin].all()
        assert not selected[ref[row] < cutoff - margin].any()


@pytest.mark.parametrize("tail", [31, 32, 33])
def test_fp8_score_slices_gather_and_mask(tail):
    args, scales = make_fp8_call(length=128 + tail)
    expected = fp8_dense_scores(args, scales)
    for operands in (args, decoded_fp8_call(args)):
        full = ascend_kernels.score_block(*operands, kv_scales=scales)
        assert torch.equal(full.cpu().view(torch.int32), expected.cpu().view(torch.int32))
        pieces = [ascend_kernels.score_block(*operands, start=a,
                                            end=min(a + 33, 128 + tail), kv_scales=scales)
                  for a in range(0, 128 + tail, 33)]
        joined = torch.cat(pieces, dim=1)
        assert torch.equal(joined.cpu().view(torch.int32), expected.cpu().view(torch.int32))
        positions = torch.tensor([128 + tail - 1, 0, 32, 128, 32],
                                 device=DEVICE, dtype=torch.int64)
        gathered = ascend_kernels.score_block(*operands, key_indices=positions,
                                              kv_scales=scales)
        assert torch.equal(gathered.cpu().view(torch.int32),
                           expected[:, positions].cpu().view(torch.int32))
        mask = (torch.arange((tail + 31) // 32)[None, :]
                + torch.arange(5)[:, None]) % 2
        mask = mask.int().to(DEVICE)
        masked = ascend_kernels.score_block(*operands, start=128, tile_mask=mask,
                                            kv_scales=scales)
        live = mask.repeat_interleave(32, dim=1)[:, :tail].bool()
        wanted = torch.where(live, expected[:, 128:], -torch.inf)
        assert torch.equal(masked.cpu().view(torch.int32), wanted.cpu().view(torch.int32))


@pytest.mark.parametrize("mode", ["exact", "candidate"])
@pytest.mark.parametrize("policy", ["off", "always", "adaptive"])
def test_fp8_nonfinite_scales_filter_scores(monkeypatch, mode, policy):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    args, scales = make_fp8_call(rows=3, length=161, varied=False)
    bad = torch.tensor([float("nan"), float("inf"), -float("inf")],
                       device=DEVICE, dtype=torch.float32)
    scales[:3] = bad
    scales[128:131] = bad
    got = fp8_selector(k=161, pruning=policy).run(*args, kv_scales=scales)
    assert_bits(got, fp8_dense_reference(args, scales, 161))
    assert torch.isfinite(got[0][got[1] >= 0]).all()
    for key in (0, 1, 2, 128, 129, 130):
        assert not (got[1] == key).any()


@pytest.mark.parametrize("tail", [31, 32, 33])
def test_fp8_scaled_bounds_dominate_and_mask(tail):
    from flashtopk.backends.ascend_pruning import build_plan

    args, scales = make_fp8_call(length=7 + tail, varied=False)
    decoded = decoded_fp8_call(args)
    plan = build_plan(decoded[0], args[2], sample_kv=decoded[1][:7].contiguous())
    full = ascend_kernels.score_block(*args, start=7, kv_scales=scales)
    gate = full[:, tail // 2].contiguous()
    for kv in (args[1], decoded[1]):
        bounds, mask = ascend_kernels.bound_block(plan, kv, args[3], args[4], gate,
                                                 start=7, kv_scales=scales)
        assert bounds.shape == (5, tail) and bounds.dtype == torch.float32
        assert mask.shape == (5, (tail + 31) // 32) and mask.dtype == torch.int32
        assert not torch.isnan(bounds).any()
        assert (bounds >= full).all()
        keep = bounds >= gate[:, None]
        expected_mask = torch.stack([keep[:, a:a + 32].any(1)
                                     for a in range(0, tail, 32)], dim=1).int()
        assert torch.equal(mask.cpu(), expected_mask.cpu())


@pytest.mark.parametrize("scores", [False, True])
@pytest.mark.parametrize("mode", ["exact", "candidate"])
def test_fp8_out_select_and_custom_op(monkeypatch, scores, mode):
    import flashtopk.topk as topk_module

    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setattr(topk_module, "_SELECTORS", {})
    args, scales = make_fp8_call()
    ref = fp8_dense_reference(args, scales, 7)
    out = tuple(torch.empty_like(t) for t in ref) if scores else torch.empty_like(ref[1])
    s = fp8_selector(scores=scores, pruning="always")
    for _ in range(2):
        assert s.run(*args, kv_scales=scales, out=out) is out
        assert s.last_info.pruned
        if scores:
            assert_bits(out, ref)
        else:
            assert torch.equal(out.cpu(), ref[1].cpu())
    selected = flashtopk.select(*args, kv_scales=scales, topk=7, pruning="always",
                               chunk_size=2, return_scores=scores)
    op = torch.ops.flashtopk.select(*args, scales, 7, "always", 2, scores)
    if scores:
        assert_bits(selected, ref)
        assert_bits(op, ref)
    else:
        assert torch.equal(selected.cpu(), ref[1].cpu())
        assert op[0].shape == (5, 0)
        assert torch.equal(op[1].cpu(), ref[1].cpu())


@pytest.mark.parametrize("bad_scale", ["missing", "bf16", "fp64", "short", "cpu"])
def test_fp8_invalid_scales(bad_scale):
    args, scales = make_fp8_call()
    if bad_scale == "missing":
        scales = None
    elif bad_scale == "bf16":
        scales = scales.bfloat16()
    elif bad_scale == "fp64":
        # Ascend may silently downcast device FP64 requests to FP32.
        scales = scales.cpu().double()
        assert scales.dtype == torch.float64
    elif bad_scale == "short":
        scales = scales[:-1]
    else:
        scales = scales.cpu()
    with pytest.raises((ValueError, TypeError)):
        fp8_selector().run(*args, kv_scales=scales)


@pytest.mark.parametrize("operand,dtype", [(0, torch.bfloat16), (1, torch.bfloat16),
                                            (0, torch.float32), (1, torch.float32),
                                            (2, torch.bfloat16), (3, torch.float32)])
def test_fp8_invalid_operand_dtype(operand, dtype):
    args, scales = make_fp8_call()
    args = list(args)
    args[operand] = args[operand].cpu().to(dtype).to(DEVICE)
    with pytest.raises((ValueError, TypeError)):
        fp8_selector().run(*args, kv_scales=scales)


def test_bf16_selector_rejects_scales_and_fp8_operands():
    args = make_call()
    scales = torch.ones(args[1].shape[0], device=DEVICE, dtype=torch.float32)
    with pytest.raises((ValueError, TypeError)):
        selector().run(*args, kv_scales=scales)
    fp8_args, _ = make_fp8_call()
    with pytest.raises((ValueError, TypeError)):
        selector().run(*fp8_args)


@pytest.mark.parametrize("mode", ["exact", "candidate"])
@pytest.mark.parametrize("policy", ["always", "adaptive"])
def test_fp8_pruning_skips_tiles(monkeypatch, mode, policy):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COSTS", "0,0,1")
    args = list(pruning_friendly_call())
    # 2**-9 is exactly representable in E4M3FN, including its subnormal range.
    kv = args[1].cpu().float()
    kv[32:] = 2.0**-9
    args[0] = args[0].cpu().float().to(torch.float8_e4m3fn).to(DEVICE)
    args[1] = kv.to(torch.float8_e4m3fn).to(DEVICE)
    scales = torch.linspace(0.5, 1.0, 385, dtype=torch.float32).to(DEVICE)
    s = fp8_selector(pruning=policy)
    assert_bits(s.run(*args, kv_scales=scales), fp8_dense_reference(args, scales, 7))
    assert s.last_info.pruned
    screened, live = s.last_info.pruning_stats.cpu().tolist()
    assert screened > live
    assert s.last_info.health[7].item() == 0


@pytest.mark.parametrize("mode", ["exact", "candidate"])
@pytest.mark.parametrize("rows,length", [(0, 65), (3, 0), (0, 0)])
def test_fp8_empty(monkeypatch, mode, rows, length):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    args, scales = make_fp8_call(rows=rows, length=length)
    values, indices = fp8_selector().run(*args, kv_scales=scales)
    assert values.shape == indices.shape == (rows, 7)
    assert torch.isneginf(values).all()
    assert (indices == -1).all()


def test_fp8_custom_op_fake():
    from torch._subclasses.fake_tensor import FakeTensorMode

    args, scales = make_fp8_call()
    with FakeTensorMode() as mode:
        fake = tuple(mode.from_tensor(t) for t in args)
        fake_scales = mode.from_tensor(scales)
        values, indices = torch.ops.flashtopk.select(*fake, fake_scales, 7, "always", 2, True)
        assert values.shape == indices.shape == (5, 7)
        assert values.dtype == torch.float32 and indices.dtype == torch.int32
        assert values.device.type == indices.device.type == "npu"


@pytest.mark.parametrize("chunk", [31, 64])
@pytest.mark.parametrize("policy", ["off", "always"])
def test_fp8_mixed_recovery_rows_and_stats_reset(monkeypatch, chunk, policy):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    monkeypatch.setenv("FLASHTOPK_ASCEND_CANDIDATE_CAP", "8")
    rows, length = 67, 161
    args, scales = make_fp8_call(rows=rows, length=length, varied=False)
    args[2].zero_()
    # Alternating long/short windows force overflow only on even rows, on both
    # sides of row 64 and across chunk boundaries. Seven-key rows need no repair.
    ends = torch.full((rows,), 7, dtype=torch.int32)
    ends[::2] = length
    args[4].copy_(ends.to(DEVICE))
    expected = fp8_dense_reference(args, scales, 7)
    s = fp8_selector(chunk=chunk, pruning=policy)
    first_stats = None
    for _ in range(2):
        assert_bits(s.run(*args, kv_scales=scales), expected)
        health = s.last_info.health.cpu()
        assert health[0] == 34 and health[1] == 0 and health[7] == 34
        stats = s.last_info.pruning_stats.cpu().clone()
        if policy == "off":
            assert_pruning_stats(s, 0, 0)
        else:
            # Recovery rescoring is excluded, and repeated calls reset counters.
            assert stats[0] == rows * ((length + 31) // 32)
            assert 0 < stats[1] <= stats[0]
        if first_stats is not None:
            assert torch.equal(stats, first_stats)
        first_stats = stats

    # Reuse the same selector with no overflowing rows to detect stale health
    # or scratch data carried from recovery in the previous invocation.
    args[4].fill_(7)
    assert_bits(s.run(*args, kv_scales=scales), fp8_dense_reference(args, scales, 7))
    health = s.last_info.health.cpu()
    assert health[0] == 0 and health[1] == 0 and health[7] == 0
    if policy == "off":
        assert_pruning_stats(s, 0, 0)
    else:
        stats = s.last_info.pruning_stats.cpu()
        assert stats[0] == rows * ((length + 31) // 32)
        assert 0 < stats[1] <= stats[0]


@pytest.mark.parametrize("policy", ["off", "always"])
def test_fp8_underfill_more_than_64_rows(monkeypatch, policy):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    monkeypatch.setenv("FLASHTOPK_ASCEND_SAMPLES", "1")
    args, scales = make_fp8_call(rows=67, length=65, varied=False)
    expected = fp8_dense_reference(args, scales, 7)
    original = ascend_kernels.score_block

    def high_sample(*operands, **kwargs):
        result = original(*operands, **kwargs)
        if kwargs.get("key_indices") is not None:
            return torch.full_like(result, 1e30)
        return result

    monkeypatch.setattr(ascend_kernels, "score_block", high_sample)
    s = fp8_selector(chunk=67, pruning=policy)
    assert_bits(s.run(*args, kv_scales=scales), expected)
    health = s.last_info.health.cpu()
    assert health[0] == 0 and health[1] == 67 and health[7] == 67


@pytest.mark.skipif(os.getenv("FLASHTOPK_ASCEND_EXTENDED") != "1",
                    reason="set FLASHTOPK_ASCEND_EXTENDED=1 for large K")
@pytest.mark.parametrize("k", [777, 2048, 4096])
@pytest.mark.parametrize("mode", ["exact", "candidate"])
def test_fp8_extended_k(monkeypatch, k, mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setenv("FLASHTOPK_ASCEND_KEY_BLOCK", "8192")
    args, scales = make_fp8_call(rows=3, length=4353)
    assert_bits(fp8_selector(k).run(*args, kv_scales=scales), fp8_dense_reference(args, scales, k))


def test_fp8_bound_extreme_scales_and_equal_gate():
    from flashtopk.backends.ascend_pruning import build_plan

    args, _ = make_fp8_call(rows=3, length=65, varied=False)
    values = torch.tensor([0., -1., float("nan"), float("inf"), -float("inf"),
                           2.**-126, 2.**-80, 1., 2.**80, 2.**126])
    scales = values.repeat(7)[:65].to(DEVICE)
    decoded = decoded_fp8_call(args)
    plan = build_plan(decoded[0], args[2])
    gate = torch.zeros(3, device=DEVICE)
    full = ascend_kernels.score_block(*args, kv_scales=scales)
    bounds, _ = ascend_kernels.bound_block(plan, decoded[1], args[3], args[4],
                                           gate, kv_scales=scales)
    finite = torch.isfinite(full)
    assert not torch.isnan(bounds).any()
    assert (bounds[finite] >= full[finite]).all()
    unsafe = (~torch.isfinite(scales)) | (scales <= 0)
    assert torch.isposinf(bounds[:, unsafe]).all()
    # Equality must retain the corresponding tile, including scaled bounds.
    gate = bounds[:, 7].contiguous()
    _, mask = ascend_kernels.bound_block(plan, decoded[1], args[3], args[4],
                                         gate, kv_scales=scales)
    assert (mask[:, 0] == 1).all()
