"""Logical planner widths, checked independently of the consumer's dot padding."""

import pytest
import torch

from flashtopk.backends.ascend_pruning import build_plan


@pytest.fixture(params=["cpu", "npu"], ids=["cpu", "npu"])
def device(request):
    if request.param == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend is unavailable")
        return torch.device("npu", torch.npu.current_device())
    return "cpu"


def _inputs():
    g = torch.Generator().manual_seed(183)
    q = torch.randn(6, 32, 128, generator=g).bfloat16()
    w = torch.randn(6, 32, generator=g)
    w[0] = w[0].abs() + 0.125
    w[1] = -w[1].abs() - 0.125
    w[3] = 0
    # Collinearity exercises positive folding and cancellation in the negative
    # aggregate; random rows exercise the nonzero separation allowance.
    q[4] = q[4, :1].expand(32, -1)
    w[4] = w[4].abs() + 0.125
    q[5, 1::2] = -q[5, ::2]
    w[5] = -1
    kv = torch.randn(41, 128, generator=g).bfloat16()
    kv[0] = 0
    return q, w, kv


def _scores(q, w, kv):
    return ((q @ kv.t()).clamp(min=0) * w.unsqueeze(-1)).sum(dim=1)


def _bounds(plan, kv, dtype):
    operands, folded, allowance, safe = (t.cpu() for t in plan)
    dots = operands.to(dtype) @ kv.to(dtype).t()
    retained = (dots[:, :-2].clamp(min=0) * folded[:, :-2].to(dtype).unsqueeze(-1)).sum(dim=1)
    aggregate = (dots[:, -2] + dots[:, -1]).clamp(min=0)
    norm = torch.linalg.vector_norm(kv.to(dtype), dim=-1)
    bound = retained - aggregate + allowance.to(dtype).unsqueeze(-1) * norm
    return torch.where(safe[:, None] & torch.isfinite(bound), bound, torch.inf)


@pytest.mark.parametrize("cols", [16, 24])
@pytest.mark.parametrize("scale,sampling", [
    (2.0**-20, "none"), (2.0**20, "none"),
    (1.0, "shared"), (1.0, "per_row"), (1.0, "invalid"), (1.0, "empty"),
])
def test_plan_dominates_independent_scorer(device, cols, scale, sampling):
    q, w, kv = _inputs()
    # Keep nonzero inputs within the planner's deliberately conservative range.
    q = (q.float().sign() * q.float().abs().clamp(min=0.125) * scale).bfloat16()
    w = w.sign() * w.abs().clamp(min=0.125) * scale
    kv = (kv.float() * scale).bfloat16()
    sample = valid = None
    if sampling != "none":
        sample = kv[:7].clone()
        if sampling == "shared":
            valid = torch.tensor([True, False, True, True, False, True, False])
        elif sampling == "per_row":
            valid = torch.ones(6, 7, dtype=torch.bool)
            valid[0] = False
        elif sampling == "invalid":
            sample.fill_(torch.nan)
            valid = torch.ones(7, dtype=torch.bool)
        else:
            sample = sample[:0]
            valid = torch.empty(0, dtype=torch.bool)
    plan = build_plan(q.to(device), w.to(device),
                      None if sample is None else sample.to(device),
                      None if valid is None else valid.to(device), cols=cols)
    for t, shape, dtype in zip(plan, [(6, cols, 128), (6, cols), (6,), (6,)],
                               [torch.bfloat16, torch.float32, torch.float32, torch.bool]):
        assert t.shape == shape and t.dtype == dtype
        assert t.device == torch.device(device) and t.is_contiguous()
    operands, folded, allowance, safe = (t.cpu() for t in plan)
    assert safe.all()
    assert torch.isfinite(operands).all() and torch.isfinite(folded).all()
    assert torch.isfinite(allowance).all() and (allowance >= 0).all()
    assert torch.equal(folded[:, -2:], torch.ones(6, 2))
    # FP64 evaluates the mathematical inequality from returned outputs; FP32
    # also exercises the consumer's ReLU/dot/weighted-sum scorer formulas.
    for dtype in (torch.float64, torch.float32):
        scores = _scores(q.to(dtype), w.to(dtype), kv.to(dtype))
        assert torch.isfinite(scores).all()
        assert (_bounds(plan, kv, dtype) >= scores).all()
    if sampling in ("invalid", "empty"):
        fallback = build_plan(q.to(device), w.to(device), cols=cols)
        for got, expected in zip(plan, fallback):
            assert torch.equal(got.cpu(), expected.cpu())


@pytest.mark.parametrize("cols", [16, 24])
@pytest.mark.parametrize("operand", ["q", "weights"])
def test_unsafe_rows_have_finite_sanitized_operands(device, cols, operand):
    bad = [float("nan"), float("inf"), -float("inf"), 2.0**-40, 2.0**40]
    q = torch.ones(6, 32, 128, dtype=torch.bfloat16)
    w = torch.ones(6, 32)
    for row, value in enumerate(bad):
        if operand == "q":
            q[row, 0, 0] = value
        else:
            w[row, 0] = value
    plan = build_plan(q.to(device), w.to(device), cols=cols)
    operands, folded, allowance, safe = (t.cpu() for t in plan)
    assert safe.tolist() == [False] * 5 + [True]
    assert torch.count_nonzero(operands[:5]) == 0
    assert torch.isfinite(folded).all()
    assert torch.count_nonzero(folded[:5, :-2]) == 0
    assert torch.equal(folded[:, -2:], torch.ones(6, 2))
    assert torch.isposinf(allowance[:5]).all()
    kv = torch.ones(3, 128, dtype=torch.bfloat16)
    assert torch.isposinf(_bounds(plan, kv, torch.float64)[:5]).all()


@pytest.mark.parametrize("cols", [16, 24])
def test_planning_does_not_read_device_values(device, cols, monkeypatch):
    q, w, kv = _inputs()
    q, w, kv = q.to(device), w.to(device), kv.to(device)

    def forbidden(*args, **kwargs):
        raise AssertionError("planner must not read tensor values on the host")

    with monkeypatch.context() as patch:
        for name in ("cpu", "numpy", "item", "tolist", "__bool__"):
            patch.setattr(torch.Tensor, name, forbidden)
        plan = build_plan(q, w, sample_kv=kv[:7], cols=cols)
    assert plan[0].shape == (6, cols, 128)


def test_default_width_cpu():
    q, w, _ = _inputs()
    for got, expected in zip(build_plan(q, w), build_plan(q, w, cols=16)):
        assert torch.equal(got, expected)


@pytest.mark.parametrize("cols", [0, 14, 22, 32, 16.0, True, None])
def test_invalid_width_cpu(cols):
    q, w, _ = _inputs()
    with pytest.raises(ValueError, match="cols must be 16 or 24"):
        build_plan(q, w, cols=cols)
