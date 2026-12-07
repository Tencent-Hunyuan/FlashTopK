"""Device-only control contracts on the current NPU."""

import pytest
import torch

pytest.importorskip("torch_npu", reason="Ascend tests require torch_npu")
if not torch.npu.is_available():
    pytest.skip("Ascend is unavailable", allow_module_level=True)

from flashtopk.backends import ascend_control as control

DEVICE = torch.device("npu", torch.npu.current_device())


def device(x, dtype=torch.int32):
    return torch.tensor(x, dtype=dtype, device=DEVICE)


def test_validate_invalid_and_cumulative_status():
    ks = device([0, -1, 8, 2, 0, 9])
    ke = device([10, 3, 7, 11, 0, 10])
    out_ks, out_ke = torch.empty_like(ks), torch.empty_like(ke)
    status = device([4], torch.int64)
    for _ in range(2):
        control.validate_windows(ks, ke, 10, out_ks, out_ke, status)
    assert out_ks.cpu().tolist() == [0, 0, 0, 0, 0, 9]
    assert out_ke.cpu().tolist() == [10, 0, 0, 0, 0, 10]
    assert status.cpu().item() == 10
    # In-place sanitization is also safe.
    control.validate_windows(ks, ke, 10, ks, ke, status)
    assert ks.cpu().tolist() == out_ks.cpu().tolist()


@pytest.mark.parametrize("nbad", [0, 1, 64, 65])
def test_triage_boundaries_reset_and_aggregate(nbad):
    rows, k, cap = 67, 5, 16
    counts = torch.full((rows,), 7, dtype=torch.int32, device=DEVICE)
    indices = torch.arange(k, dtype=torch.int32, device=DEVICE).expand(rows, k).clone()
    ks = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
    ke = torch.full_like(ks, 20)
    # Reverse the construction order to ensure packing is ordered by row.
    bad = list(range(rows - nbad, rows))
    counts[rows - nbad:] = cap + 1
    indices[rows - nbad:, -1] = -1
    row_map = torch.full_like(ks, 999)
    health = torch.zeros(8, dtype=torch.int64, device=DEVICE)
    total = torch.zeros_like(health)
    for _ in range(2):
        control.triage(counts, indices, ks, ke, cap, row_map, health)
        expected_map = list(range(rows)) if nbad > 64 else bad + [-1] * (rows - nbad)
        assert row_map.cpu().tolist() == expected_map
        expected = [nbad, nbad, 0 if nbad == 0 else 1 if nbad <= 64 else 2,
                    cap + 1 if nbad else 7, 0, 0, 0, nbad]
        assert health.cpu().tolist() == expected
        control.aggregate_health(health, total)
    expected_total = [2 * x for x in expected]
    expected_total[3] = expected[3]
    assert total.cpu().tolist() == expected_total
    counts.fill_(0)
    ke.fill_(0)
    control.triage(counts, indices, ks, ke, cap, row_map, health)
    assert row_map.cpu().tolist() == [-1] * rows
    assert health.cpu().tolist() == [0] * 8


def test_triage_underfill_window_and_strides():
    counts = device([10, 0, 0, 0])
    ks, ke = device([0, 0, 5, 0]), device([9, 2, 5, 9])
    storage = device([[0, 99, 1, 99, 2, 99],
                      [0, 99, 1, 99, -1, 99],
                      [-1, 99, -1, 99, -1, 99],
                      [0, 99, -1, 99, -1, 99]])
    indices = storage[:, ::2]
    row_map = torch.empty_like(ks)
    health = torch.zeros(8, dtype=torch.int64, device=DEVICE)
    control.triage(counts, indices, ks, ke, 4, row_map, health)
    assert row_map.cpu().tolist() == [0, 3, -1, -1]
    assert health.cpu().tolist() == [1, 1, 1, 10, 0, 0, 0, 2]


@pytest.mark.parametrize("rows", [0, 1025, 65536])
def test_triage_bounded_large_and_empty(rows):
    counts = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
    indices = torch.zeros((rows, 1), dtype=torch.int32, device=DEVICE)
    ks = torch.zeros_like(counts)
    ke = torch.ones_like(counts)
    row_map = torch.empty_like(counts)
    health = torch.full((8,), 9, dtype=torch.int64, device=DEVICE)
    control.triage(counts, indices, ks, ke, 5, row_map, health)
    assert (row_map.cpu() == -1).all()
    assert health.cpu().tolist() == [0, 0, 0, 0, 9, 9, 9, 0]


def test_scatter_recovery_sliced_rows_and_columns():
    scores = torch.arange(40, dtype=torch.float32, device=DEVICE).reshape(5, 8)[:, ::2]
    indices = scores.to(torch.int32)
    os = torch.full((14, 8), -9.0, device=DEVICE)[::2, ::2]
    oi = torch.full((14, 8), -9, dtype=torch.int32, device=DEVICE)[::2, ::2]
    row_map = device([4, -1, 1, 7, -3])
    control.scatter_recovery(scores, indices, row_map, os, oi)
    expected = torch.full((7, 4), -9.0)
    expected[4] = scores[0].cpu()
    expected[1] = scores[2].cpu()
    assert torch.equal(os.cpu(), expected)
    assert torch.equal(oi.cpu(), expected.to(torch.int32))


@pytest.mark.parametrize("source_rows,target_rows", [(1, 3), (3, 1), (0, 3), (3, 0)])
def test_inverse_recovery_different_row_counts(source_rows, target_rows):
    k = 2
    scores = torch.arange(source_rows * k, dtype=torch.float32, device=DEVICE).reshape(source_rows, k)
    indices = scores.to(torch.int32)
    row_map = torch.full((source_rows,), -1, dtype=torch.int32, device=DEVICE)
    inverse = torch.full((target_rows,), -1, dtype=torch.int32, device=DEVICE)
    # Leave canaries around an unaligned contiguous destination view.
    storage = torch.full((target_rows * k + 2,), -9.0, device=DEVICE)
    index_storage = storage.to(torch.int32)
    out = storage[1:-1].view(target_rows, k)
    out_indices = index_storage[1:-1].view(target_rows, k)
    expected = torch.full((target_rows, k), -9.0)
    if source_rows and target_rows:
        row_map[-1] = target_rows - 1
        inverse[-1] = source_rows - 1
        expected[-1] = scores[-1].cpu()
        if target_rows > 1:
            inverse[0] = source_rows
    elif target_rows:
        inverse[-1] = source_rows  # An out-of-range source slot must be ignored.
    control.scatter_recovery(scores, indices, row_map, out, out_indices, inverse_map=inverse)
    assert torch.equal(out.cpu(), expected)
    assert torch.equal(out_indices.cpu(), expected.to(torch.int32))
    assert storage.cpu()[[0, -1]].tolist() == [-9.0, -9.0]
    assert index_storage.cpu()[[0, -1]].tolist() == [-9, -9]


def test_aggregate_maximum_not_sum():
    total = device([1, 2, 3, 90, 5, 6, 7, 8], torch.int64)
    local = device([1, 1, 1, 12, 1, 1, 1, 1], torch.int64)
    control.aggregate_health(local, total)
    assert total.cpu().tolist() == [2, 3, 4, 90, 6, 7, 8, 9]


def test_sample_gate_radix_rank_and_fallback():
    values = [[-3., 7., 1., 7., -0., -1., 4., 2.],
              [9., 8., 7., 6., 5., 4., 3., 2.],
              [float("nan"), float("-inf"), float("inf"), 0., -1., -2., -3., -4.]]
    scores = device(values, torch.float32)
    ks, ke = device([0, 0, 0]), device([16, 4, 10])
    gate = torch.empty(3, dtype=torch.float32, device=DEVICE)
    control.sample_gate(scores, ks, ke, 4, gate)
    assert gate.cpu().tolist() == [2., float("-inf"), -3.]
    empty = torch.empty((3, 0), dtype=torch.float32, device=DEVICE)
    control.sample_gate(empty, ks, ke, 4, gate)
    assert gate.cpu().tolist() == [float("-inf")] * 3


def test_sample_gate_random_strided_exact_order_statistic():
    g = torch.Generator().manual_seed(44)
    cpu = torch.randn(4, 258, generator=g)[:, ::2]
    storage = cpu.repeat_interleave(2, dim=1).to(DEVICE)
    scores = storage[:, ::2]
    ks, ke = device([0] * 4), device([257] * 4)
    gate = torch.empty(4, dtype=torch.float32, device=DEVICE)
    control.sample_gate(scores, ks, ke, 13, gate)
    # ceil(2 * 13 * 129 / 257) = 14.
    assert torch.equal(gate.cpu(), cpu.sort(descending=True).values[:, 13])


@pytest.mark.parametrize("cost16,cost24,expected", [
    ((0., 0., 1.), (0., 0., 1.), 2),
    ((0., 0., .1), (0., .1, 1.), 1),
    ((2., 0., 1.), (2., 0., 1.), 0),
    ((0., 0., 1.), (0., 2., 1.), 1),
])
def test_adaptive_costs_and_valid_window(cost16, cost24, expected):
    # Only tile 0 of row 0 and tile 1 of row 1 intersect their windows.
    m16 = device([[1, 1, 1], [1, 0, 1]])
    m24 = device([[0, 1, 1], [1, 0, 1]])
    ks, ke = device([0, 32]), device([1, 33])
    flag = torch.empty(1, dtype=torch.int32, device=DEVICE)
    estimate = torch.empty(1, dtype=torch.float32, device=DEVICE)
    control.adaptive_decide(m16, m24, ks, ke, 0, 96, 100,
                            cost16, cost24, .5, flag, estimate)
    assert flag.cpu().item() == expected
    assert estimate.cpu().item() == (0.5 if expected == 1 else 0.0 if expected == 2 else 1.0)
    # No window intersects the probe; reuse output buffers and reset decisions.
    ks.fill_(99)
    ke.fill_(100)
    control.adaptive_decide(m16, m24, ks, ke, 0, 96, 100,
                            (0., 0., 0.), (0., 0., 0.), 1., flag, estimate)
    assert flag.cpu().item() == 0
    assert estimate.cpu().item() == 1.
    # A zero-width window within a tile does not contribute probe work.
    ks.fill_(10)
    ke.fill_(10)
    control.adaptive_decide(m16, m24, ks, ke, 0, 96, 100,
                            (0., 0., 0.), (0., 0., 0.), 1., flag, estimate)
    assert flag.cpu().item() == 0
