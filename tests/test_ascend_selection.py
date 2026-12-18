"""Independent bit-exact reference tests for the native Ascend pair selector."""

import pytest
import torch

pytest.importorskip("torch_npu", reason="Ascend selection requires torch_npu")
if not torch.npu.is_available():
    pytest.skip("Ascend is unavailable", allow_module_level=True)

from flashtopk.backends.ascend_selection import select_into, workspace_shape

DEVICE = torch.device("npu", torch.npu.current_device())


def allocate(rows, width, k):
    shape = workspace_shape(rows, width)
    return (torch.empty((rows, k), device=DEVICE, dtype=torch.float32),
            torch.empty((rows, k), device=DEVICE, dtype=torch.int32),
            torch.empty(shape, device=DEVICE, dtype=torch.float32),
            torch.empty(shape, device=DEVICE, dtype=torch.int32),
            torch.empty(shape, device=DEVICE, dtype=torch.float32),
            torch.empty(shape, device=DEVICE, dtype=torch.int32))


def reference(scores, keys, k, counts=None, active=None, base=0):
    rows, width = scores.shape
    values = torch.full((rows, k), -float("inf"))
    indices = torch.full((rows, k), -1, dtype=torch.int32)
    for row in range(rows):
        if active is not None and not active[row]:
            continue
        n = width if counts is None else min(width, int(counts[row]))
        candidates = []
        for col in range(n):
            key = base + col if keys is None else int(keys[col] if keys.ndim == 1 else keys[row, col])
            if key >= 0 and torch.isfinite(scores[row, col]):
                candidates.append((float(scores[row, col]), key, col))
        candidates.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
        for dst, (_, key, col) in enumerate(candidates[:k]):
            values[row, dst] = scores[row, col]
            indices[row, dst] = key
    return values, indices


def assert_pair(actual, expected):
    values, indices = (x.cpu() for x in actual)
    assert torch.equal(indices, expected[1])
    assert torch.equal(values.view(torch.int32), expected[0].view(torch.int32))


@pytest.mark.parametrize("width,k", [(0, 7), (1, 1), (65, 100), (128, 7),
                                     (129, 64), (257, 1), (513, 129)])
@pytest.mark.parametrize("kind", ["implicit", "shared", "per_row"])
def test_exact_pairs(width, k, kind):
    gen = torch.Generator().manual_seed(917)
    scores = torch.randint(-9, 10, (3, width), generator=gen).float()
    keys = None
    if kind == "shared":
        keys = torch.randperm(width, generator=gen).int() + 2**25
    elif kind == "per_row":
        keys = torch.stack([torch.randperm(width, generator=gen) for _ in range(3)]).int() + 2**25
    buffers = allocate(3, width, k)
    result = select_into(scores.to(DEVICE), None if keys is None else keys.to(DEVICE),
                         k, *buffers, index_base=2**25)
    assert result[0] is buffers[0] and result[1] is buffers[1]
    assert_pair(result, reference(scores, keys, k, base=2**25))


def test_nonfinite_zero_duplicate_pairs_counts_and_active():
    gen = torch.Generator().manual_seed(8)
    scores = torch.randn((4, 513), generator=gen)
    scores[:, :8] = torch.tensor([-0., 0., float("nan"), float("inf"),
                                  -float("inf"), 0., -0., 9.])
    # Duplicate keys exercise stable merging, including different zero bits.
    keys = torch.randint(0, 50, (4, 513), generator=gen, dtype=torch.int32)
    keys[:, :8] = 7
    keys[:, 17::19] = -1
    counts = torch.tensor([513, 8, 0, 513], dtype=torch.int32)
    active = torch.tensor([True, True, True, False])
    buffers = allocate(4, 513, 600)
    for _ in range(2):
        actual = select_into(scores.to(DEVICE), keys.to(DEVICE), 600, *buffers,
                             counts=counts.to(DEVICE), row_active=active.to(DEVICE))
        assert_pair(actual, reference(scores, keys, 600, counts, active))


def test_adjacent_float_scores_and_integer_extremes():
    # Index float conversion or score perturbation would change this ordering.
    scores = torch.tensor([[1., 1., 1., -0., 0., -1., -1.]])
    scores[0, 1] = torch.nextafter(torch.tensor(1.), torch.tensor(2.))
    keys = torch.tensor([[2147483647, 16777217, 16777216, 100, 2, 4, 3]], dtype=torch.int32)
    actual = select_into(scores.to(DEVICE), keys.to(DEVICE), 9, *allocate(1, 7, 9))
    assert_pair(actual, reference(scores, keys, 9))


def test_subnormals_float_extremes_and_signed_zero_across_tiles():
    bits = torch.tensor([1, 2, 3, 0, -2147483648, -2147483647, -2147483646,
                         0x007fffff, 0x00800000, 0x7f7fffff, -8388609], dtype=torch.int32)
    scores = bits.repeat(80).view(torch.float32)[None, :]
    keys = torch.randperm(scores.shape[1], generator=torch.Generator().manual_seed(42)).int()
    actual = select_into(scores.to(DEVICE), keys.to(DEVICE), 777,
                         *allocate(1, scores.shape[1], 777))
    assert_pair(actual, reference(scores, keys, 777))


def test_all_equal_scores_integer_ties_across_tiles():
    scores = torch.zeros((2, 1025))
    scores[:, ::2] = -0.
    keys = torch.arange(1024, -1, -1, dtype=torch.int32)
    actual = select_into(scores.to(DEVICE), keys.to(DEVICE), 777, *allocate(2, 1025, 777))
    assert_pair(actual, reference(scores, keys, 777))


def test_strided_views_and_no_torch_runtime_operators(monkeypatch):
    scores = torch.arange(514, dtype=torch.float32).reshape(2, 257).to(DEVICE)
    keys = torch.arange(257, dtype=torch.int32).to(DEVICE)
    expected = reference(scores.cpu(), keys.cpu(), 77)
    buffers = list(allocate(2, 257, 77))
    buffers[0] = torch.empty((2, 90), device=DEVICE)[:, :77]
    buffers[1] = torch.empty((2, 90), device=DEVICE, dtype=torch.int32)[:, :77]
    padded = torch.empty((2, 300), device=DEVICE)
    padded[:, :257].copy_(scores)
    scores = padded[:, :257]

    def forbidden(*args, **kwargs):
        raise AssertionError("selector invoked a torch sort, allocation, or host read")

    with monkeypatch.context() as m:
        for name in ("sort", "argsort", "topk", "nonzero", "empty", "zeros", "full"):
            m.setattr(torch, name, forbidden)
        for name in ("sort", "argsort", "topk", "nonzero", "item", "cpu", "tolist"):
            m.setattr(torch.Tensor, name, forbidden)
        actual = select_into(scores, keys, 77, *buffers)
    assert_pair(actual, expected)


def test_output_alias_and_reuse_with_different_counts():
    scores = torch.arange(1026, dtype=torch.float32).reshape(2, 513)
    keys = torch.arange(513, dtype=torch.int32).expand(2, -1).contiguous()
    original = scores.to(DEVICE)
    indices = keys.to(DEVICE)
    buffers = list(allocate(2, 513, 64))
    buffers[0], buffers[1] = original[:, :64], indices[:, :64]
    actual = select_into(original, indices, 64, *buffers)
    assert_pair(actual, reference(scores, keys, 64))
    empty = torch.zeros(2, dtype=torch.int32, device=DEVICE)
    actual = select_into(original, indices, 64, *buffers, counts=empty)
    assert_pair(actual, reference(scores, keys, 64, counts=torch.zeros(2, dtype=torch.int32)))


@pytest.mark.parametrize("width", [65, 257])
@pytest.mark.parametrize("boundary", [2**24, 2**31])
def test_implicit_index_boundary_score_bits(width, boundary):
    base = boundary - (17 if boundary == 2**24 else width)
    scores = torch.zeros((2, width))
    scores[0, ::2] = -0.
    scores[1] = torch.arange(width, dtype=torch.float32) % 3
    k = width + 7
    actual = select_into(scores.to(DEVICE), None, k, *allocate(2, width, k), index_base=base)
    assert_pair(actual, reference(scores, None, k, base=base))


@pytest.mark.parametrize("width,k,implicit", [
    (4353, 777, False), (8192, 2048, False), (8192, 4096, True),
])
def test_large_k_arbitrary_score_bits(width, k, implicit):
    gen = torch.Generator().manual_seed(width + k)
    scores = torch.randn((2, width), generator=gen)
    bits = torch.tensor([0, -2147483648, 1, -2147483647, 0x3f800000,
                         0x3f800001, 0x7f7fffff, -8388609, 0x7f800000,
                         -8388608, 0x7fc00001], dtype=torch.int32)
    # Interleave difficult bit patterns throughout every run of the merge tree.
    slots = scores[:, ::5].numel()
    scores[:, ::5] = bits.repeat((slots + bits.numel() - 1) // bits.numel())[:slots].view(
        torch.float32).reshape_as(scores[:, ::5])
    keys = None if implicit else torch.stack([
        torch.randperm(width, generator=gen) for _ in range(2)]).int() + 2**24 - 17
    if keys is not None:
        keys[:, 19::37] = -1
    base = 2**31 - width if implicit else 0
    actual = select_into(scores.to(DEVICE), None if keys is None else keys.to(DEVICE),
                         k, *allocate(2, width, k), index_base=base)
    assert_pair(actual, reference(scores, keys, k, base=base))


def test_flat_workspace_prefix_reuse_cap_block_merge_cap():
    rows, cap, k = 3, 16384, 7
    gen = torch.Generator().manual_seed(943)
    cap_scores = torch.randint(-5, 6, (rows, cap), generator=gen).float()
    cap_scores[:, ::13] = -0.
    block_scores = torch.randn((rows, 65), generator=gen)
    block_scores[:, ::3] = -0.
    block_scores[:, 1:8] = torch.tensor([6., 5., -0., 7., 5., 6., 8.])
    final_scores = torch.randn((rows, cap), generator=gen)
    block_base, final_base = 2**24 - 17, 2**31 - cap
    block_counts = torch.tensor([65, 7, 0], dtype=torch.int32)
    final_counts = torch.tensor([cap, 0, cap], dtype=torch.int32)
    final_active = torch.tensor([True, True, False])
    first_ref = reference(cap_scores, None, k)
    block_ref = reference(block_scores, None, k, block_counts, base=block_base)
    merge_ref = reference(torch.cat((first_ref[0], block_ref[0]), 1),
                          torch.cat((first_ref[1], block_ref[1]), 1), k)
    final_ref = reference(final_scores, None, k, final_counts, final_active, final_base)
    inputs = [t.to(DEVICE) for t in (cap_scores, block_scores, final_scores)]
    counts = block_counts.to(DEVICE), final_counts.to(DEVICE)
    active = final_active.to(DEVICE)
    out_s, out_i, *scratch = allocate(rows, cap, k)
    # A flat prefix changes row starts at every width, matching execution's arena.
    length = rows * workspace_shape(rows, cap)[1]
    arena = [torch.full((length + 32,), 12345, dtype=t.dtype, device=DEVICE) for t in scratch]
    merged_s = torch.empty((rows, 2 * k), device=DEVICE)
    merged_i = torch.empty((rows, 2 * k), device=DEVICE, dtype=torch.int32)

    def workspace(width):
        shape = workspace_shape(rows, width)
        return [t[:rows * shape[1]].view(shape) for t in arena]

    snapshots = []
    select_into(inputs[0], None, k, out_s, out_i, *workspace(cap))
    snapshots.append((out_s.clone(), out_i.clone()))
    merged_s[:, :k].copy_(out_s)
    merged_i[:, :k].copy_(out_i)
    select_into(inputs[1], None, k, out_s, out_i, *workspace(65),
                counts=counts[0], index_base=block_base)
    snapshots.append((out_s.clone(), out_i.clone()))
    merged_s[:, k:].copy_(out_s)
    merged_i[:, k:].copy_(out_i)
    select_into(merged_s, merged_i, k, out_s, out_i, *workspace(14))
    snapshots.append((out_s.clone(), out_i.clone()))
    select_into(inputs[2], None, k, out_s, out_i, *workspace(cap), counts=counts[1],
                row_active=active, index_base=final_base)
    snapshots.append((out_s, out_i))
    # No host reads separate launches, so correctness also checks stream ordering.
    for actual, expected in zip(snapshots, (first_ref, block_ref, merge_ref, final_ref)):
        assert_pair(actual, expected)
    for storage in arena:
        assert torch.equal(storage[length:].cpu(), torch.full((32,), 12345, dtype=storage.dtype))


def test_reject_implicit_index_overflow():
    width = 65
    scores = torch.empty((1, width), device=DEVICE)
    with pytest.raises(ValueError, match="implicit indices"):
        select_into(scores, None, 7, *allocate(1, width, 7), index_base=2**31 - width + 1)


def test_unaligned_scratch():
    rows, width, k = 3, 257, 77
    scores = torch.randn((rows, width), generator=torch.Generator().manual_seed(731))
    buffers = list(allocate(rows, width, k))
    for j in range(2, 6):
        t = buffers[j]
        buffers[j] = torch.empty(t.numel() + 1, dtype=t.dtype, device=DEVICE)[1:].view(t.shape)
        assert buffers[j].data_ptr() % 32 != 0
    actual = select_into(scores.to(DEVICE), None, k, *buffers)
    assert_pair(actual, reference(scores, None, k))


@pytest.mark.parametrize("capture_mode,implicit,width,k,strided", [
    ("global", True, 513, 7, False),
    ("relaxed", False, 257, 77, True),
])
def test_npugraph_repeated_replay(monkeypatch, capture_mode, implicit, width, k, strided):
    rows = 3
    gen = torch.Generator().manual_seed(width + k)
    scores = torch.randint(-3, 4, (rows, width), generator=gen).float()
    scores[:, ::7] = -0.
    changed = torch.randn((rows, width), generator=gen)
    changed[:, ::19] = float("nan")
    keys = torch.stack([torch.randperm(width, generator=gen) for _ in range(rows)]).int() + 2**24
    counts = torch.tensor([width, width // 2, 0], dtype=torch.int32)
    changed_counts = torch.tensor([width // 2, width, width], dtype=torch.int32)
    active = torch.tensor([True, True, True])
    changed_active = torch.tensor([True, False, True])
    base = 2**31 - width if implicit else 0
    ref_keys = None if implicit else keys
    expected = [reference(scores, ref_keys, k, counts, active, base),
                reference(changed, ref_keys, k, changed_counts, changed_active, base)]
    device_inputs = [t.to(DEVICE) for t in (scores, changed, counts, changed_counts,
                                           active, changed_active, keys)]
    current_s, current_count, current_active = [device_inputs[j].clone() for j in (0, 2, 4)]
    buffers = list(allocate(rows, width, k))
    if strided:
        # Both output bases and row strides are deliberately cache-line unaligned.
        storage_s = torch.full((rows, k + 4), 111., device=DEVICE)
        storage_i = torch.full((rows, k + 6), 333, device=DEVICE, dtype=torch.int32)
        buffers[0] = storage_s[:, 1:k + 1]
        buffers[1] = storage_i[:, 2:k + 2]
    def launch():
        return select_into(current_s, None if implicit else device_inputs[6], k, *buffers,
                           counts=current_count, row_active=current_active, index_base=base)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            launch()
    stream.synchronize()
    def forbidden(*args, **kwargs):
        raise AssertionError("selector graph capture/replay performed a host read or synchronization")

    graph = torch.npu.NPUGraph()
    snapshots = []
    with torch.npu.stream(stream):
        # The low-level API avoids the context manager's setup synchronize call.
        with monkeypatch.context() as m:
            m.setattr(torch.npu, "synchronize", forbidden)
            m.setattr(type(stream), "synchronize", forbidden)
            for name in ("item", "cpu", "tolist"):
                m.setattr(torch.Tensor, name, forbidden)
            graph.capture_begin(capture_error_mode=capture_mode)
            launch()
            graph.capture_end()
            for variant in (0, 1, 0, 1):
                current_s.copy_(device_inputs[variant])
                current_count.copy_(device_inputs[2 + variant])
                current_active.copy_(device_inputs[4 + variant])
                graph.replay()
                snapshots.append((buffers[0].clone(), buffers[1].clone()))
    stream.synchronize()
    for actual, variant in zip(snapshots, (0, 1, 0, 1)):
        assert_pair(actual, expected[variant])
    if strided:
        assert (storage_s[:, :1].cpu() == 111).all()
        assert (storage_s[:, k + 1:].cpu() == 111).all()
        assert (storage_i[:, :2].cpu() == 333).all()
        assert (storage_i[:, k + 2:].cpu() == 333).all()


@pytest.mark.parametrize("k", [0, 4097, -1, True])
def test_reject_invalid_k(k):
    with pytest.raises(ValueError, match="k must"):
        select_into(torch.empty((1, 1), device=DEVICE), None, k, *allocate(1, 1, 1))
