"""Device-driven execution, output reuse and graph replay contracts."""

import gc
import weakref

import pytest
import torch

pytest.importorskip("torch_npu")
if not torch.npu.is_available():
    pytest.skip("Ascend required", allow_module_level=True)

import flashtopk
from flashtopk.backends.ascend import canonical_select
from flashtopk.backends.ascend_kernels import score_block


def inputs(rows=3, length=161, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(717)
    q = torch.randn(rows, 32, 128, generator=g).to(dtype).to("npu")
    kv = torch.randn(length, 128, generator=g).to(dtype).to("npu")
    weights = torch.randn(rows, 32, generator=g).to("npu") * 0.1
    ks = torch.zeros(rows, device="npu", dtype=torch.int64)
    ke = torch.full((rows,), length, device="npu", dtype=torch.int64)
    scales = torch.linspace(0.5, 1.5, length).to("npu") if dtype == torch.float8_e4m3fn else None
    return q, kv, weights, ks, ke, scales


def reference(args, k, native=False):
    scores = score_block(*args[:3], args[3].int(), args[4].int(), kv_scales=args[5], native_fp8=native)
    keys = torch.arange(args[1].shape[0], device="npu", dtype=torch.int32).expand(args[0].shape[0], -1)
    return canonical_select(scores, keys, k)


def same(actual, expected):
    assert torch.equal(actual[1].cpu(), expected[1].cpu())
    assert torch.equal(actual[0].cpu().view(torch.int32), expected[0].cpu().view(torch.int32))


@pytest.mark.parametrize("mode", ["auto", "exact", "candidate"])
def test_selector_on_noncurrent_device_restores_context(monkeypatch, mode):
    count = torch.npu.device_count()
    if count < 2:
        pytest.skip("Two visible NPUs are required for device-context coverage")
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    target = torch.npu.current_device()
    caller = (target + 1) % count
    args = list(inputs(rows=1, length=33))
    args[0].fill_(1)
    args[1].fill_(1)
    args[2].fill_(1)
    s = flashtopk.Selector(topk=1, dtype=args[0].dtype, device=args[0].device,
                           pruning="off", return_scores=True)
    with torch.npu.device(caller):
        s.plan(1, 33, warmup=True)
        assert torch.npu.current_device() == caller
        for _ in range(2):
            values, keys = s.run_checked(*args)
            assert torch.npu.current_device() == caller
            assert values.device == keys.device == args[0].device
            assert values.cpu().tolist() == [[4096.0]]
            assert keys.cpu().tolist() == [[0]]
    assert torch.npu.current_device() == target


@pytest.mark.parametrize("mode", ["auto", "exact", "candidate"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_mixed_cube_vector_known_score(monkeypatch, mode, dtype):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    args = list(inputs(length=65, dtype=dtype))
    args[0].copy_(torch.ones(3, 32, 128, dtype=torch.bfloat16, device="npu").to(dtype))
    args[1].copy_(torch.ones(65, 128, dtype=torch.bfloat16, device="npu").to(dtype))
    args[2].fill_(1)
    if args[5] is not None:
        args[5].fill_(1)
    s = flashtopk.Selector(topk=1, dtype=dtype, device=args[0].device, pruning="off", return_scores=True)
    values, keys = s.run(*args)
    # Independent hard-coded result catches missing Cube/vector synchronization
    # even if a dense oracle happens to be compiled with the same unsafe option.
    assert (values.cpu() == 32 * 128).all()
    assert (keys.cpu() == 0).all()


@pytest.mark.parametrize("mode,width,dtype", [
    ("auto", 16, torch.bfloat16), ("exact", 24, torch.bfloat16),
    ("candidate", 16, torch.bfloat16), ("auto", 24, torch.float8_e4m3fn),
    ("exact", 16, torch.float8_e4m3fn), ("candidate", 24, torch.float8_e4m3fn),
])
def test_modes_widths_and_reuse(monkeypatch, mode, width, dtype):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setenv("FLASHTOPK_ASCEND_KEY_BLOCK", "128")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COLS", str(width))
    args = inputs(dtype=dtype)
    s = flashtopk.Selector(topk=7, dtype=dtype, device=args[0].device, pruning="always", return_scores=True)
    expected = reference(args, 7, s._ascend_backend.native_fp8)
    s.plan(3, 161, warmup=False)
    ws = s._ascend_backend._execution.workspace
    pointers = {name: t.data_ptr() for name, t in ws.buffers.items()}
    out = tuple(torch.empty_like(t) for t in expected)
    for _ in range(2):
        assert s.run(*args, out=out) is out
        same(out, expected)
        assert pointers == {name: t.data_ptr() for name, t in ws.buffers.items()}
    assert s.last_info.prune_cols == width
    assert int(s.last_info.window_errors[0]) == 0


def test_invalid_windows_are_safe_and_checked(monkeypatch):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    args = list(inputs())
    args[3].copy_(torch.tensor([-1, 9, 0], device="npu"))
    args[4].copy_(torch.tensor([5, 8, 162], device="npu"))
    s = flashtopk.Selector(topk=7, dtype=torch.bfloat16, device=args[0].device, return_scores=True)
    values, keys = s.run(*args)
    assert (keys == -1).all() and torch.isneginf(values).all()
    assert int(s.last_info.window_errors[0]) == 3
    with pytest.raises(ValueError, match="windows"):
        s.check_status()
    with pytest.raises(ValueError, match="windows"):
        s.run_checked(*args)
    args[3].zero_()
    args[4].fill_(161)
    same(s.run_checked(*args), reference(args, 7))


def test_default_short_dense(monkeypatch):
    monkeypatch.delenv("FLASHTOPK_ASCEND_MODE", raising=False)
    args = inputs(length=65)
    s = flashtopk.Selector(topk=7, dtype=torch.bfloat16, device=args[0].device, pruning="off", return_scores=True)
    assert s._ascend_backend.mode == "auto"
    same(s.run(*args), reference(args, 7))
    assert not s.last_info.health.any()


@pytest.mark.parametrize("width", [16, 24])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_planned_bounds_dominate(width, dtype):
    from flashtopk.backends.ascend_runtime import plan_into
    from flashtopk.backends.ascend_kernels import bound_block

    args = inputs(dtype=dtype)
    q = args[0].to(torch.bfloat16)
    kv = args[1].to(torch.bfloat16)
    plan = (torch.empty(3, width, 128, device="npu", dtype=torch.bfloat16),
            torch.empty(3, width, device="npu"), torch.empty(3, device="npu"),
            torch.empty(3, device="npu", dtype=torch.bool))
    plan_into(q, args[2], plan)
    scores = score_block(q, kv, args[2], args[3].int(), args[4].int(), kv_scales=args[5])
    bounds, _ = bound_block(plan, kv, args[3].int(), args[4].int(), scores[:, 0].contiguous(),
                            kv_scales=args[5])
    assert (bounds >= scores).all()
    q[0].fill_(float("nan"))
    plan_into(q, args[2], plan)
    assert not bool(plan[3][0])
    bounds, _ = bound_block(plan, kv, args[3].int(), args[4].int(), scores[:, 0].contiguous(),
                            kv_scales=args[5])
    assert torch.isposinf(bounds[0]).all()


@pytest.mark.parametrize("width", [16, 24])
def test_planned_negative_aggregate(width):
    from flashtopk.backends.ascend_runtime import plan_into
    from flashtopk.backends.ascend_kernels import bound_block

    q = torch.zeros(3, 32, 128, device="npu", dtype=torch.bfloat16)
    weights = torch.zeros(3, 32, device="npu")
    q[:, width - 2:, 0] = 1
    weights[:, width - 2:] = -1
    kv = torch.zeros(33, 128, device="npu", dtype=torch.bfloat16)
    kv[:, 0] = 1
    plan = (torch.empty(3, width, 128, device="npu", dtype=torch.bfloat16),
            torch.empty(3, width, device="npu"), torch.empty(3, device="npu"),
            torch.empty(3, device="npu", dtype=torch.int32))
    plan_into(q, weights, plan)
    ks = torch.zeros(3, device="npu", dtype=torch.int32)
    ke = ks + 33
    scores = score_block(q, kv, weights, ks, ke)
    bounds, _ = bound_block(plan, kv, ks, ke, scores[:, 0].contiguous())
    assert (scores.cpu() == -(34 - width)).all()
    assert (bounds >= scores).all() and (bounds < 0).all()
    reconstructed = plan[0][:, -2:].float().sum(1).cpu()
    assert (reconstructed[:, 0] == 34 - width).all()


def test_native_fp8_cpu_fp64_reference(monkeypatch):
    monkeypatch.setenv("FLASHTOPK_ASCEND_FP8_MODE", "native")
    args = list(inputs(dtype=torch.float8_e4m3fn))
    args[5][::3].neg_()
    q, kv, weights = (t.cpu().double() for t in args[:3])
    scales = args[5].cpu().double()
    dots = torch.einsum("rhd,ld->rhl", q, kv)
    expected = (dots.relu() * weights[:, :, None]).sum(1) * scales[None, :]
    mass = (torch.einsum("rhd,ld->rhl", q.abs(), kv.abs())
            * weights.abs()[:, :, None]).sum(1) * scales.abs()[None, :]
    gamma = (128 * 2.**-24) / (1 - 128 * 2.**-24)
    error = 32 * gamma * mass + 1e-30
    actual = score_block(*args[:3], args[3].int(), args[4].int(), kv_scales=args[5], native_fp8=True)
    assert ((actual.cpu().double() - expected).abs() <= error).all()
    s = flashtopk.Selector(topk=7, dtype=torch.float8_e4m3fn, device=args[0].device, return_scores=True)
    selected = s.run(*args)[1].cpu()
    for row in range(3):
        cutoff = expected[row].topk(7).values[-1]
        chosen = torch.zeros(161, dtype=torch.bool)
        chosen[selected[row].long()] = True
        margin = error[row] + error[row].max()
        assert chosen[expected[row] > cutoff + margin].all()
        assert not chosen[expected[row] < cutoff - margin].any()


@pytest.mark.parametrize("mode", ["auto", "exact", "candidate"])
def test_native_fp8_exceptional_scales(monkeypatch, mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_FP8_MODE", "native")
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", mode)
    monkeypatch.setenv("FLASHTOPK_ASCEND_KEY_BLOCK", "128")
    args = list(inputs(dtype=torch.float8_e4m3fn))
    pattern = torch.tensor([0., -1., 2., float("nan"), float("inf"), -float("inf")])
    args[5].copy_(pattern.repeat(27)[:161].to("npu"))
    s = flashtopk.Selector(topk=161, dtype=torch.float8_e4m3fn, device=args[0].device,
                           pruning="always", return_scores=True)
    same(s.run(*args), reference(args, 161, native=True))


@pytest.mark.parametrize("dtype,chunk,capture_mode", [
    (torch.bfloat16, 2, "global"), (torch.float8_e4m3fn, 32, "global"),
    (torch.float8_e4m3fn, 2, "relaxed"),
])
def test_graph_replay_changes_data_and_recovery(monkeypatch, dtype, chunk, capture_mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    monkeypatch.setenv("FLASHTOPK_ASCEND_CANDIDATE_CAP", "8")
    monkeypatch.setenv("FLASHTOPK_ASCEND_KEY_BLOCK", "128")
    args = list(inputs(rows=3, length=161, dtype=dtype))
    args[4].fill_(7)
    s = flashtopk.Selector(topk=7, dtype=dtype, device=args[0].device, pruning="off", chunk_size=chunk, return_scores=True)
    out = (torch.empty(3, 7, device="npu"), torch.empty(3, 7, device="npu", dtype=torch.int32))
    for _ in range(3):
        s.run(*args, out=out)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode=capture_mode):
        s.run(*args, out=out)
    for length in (7, 161, -1, 0, 161, 7):
        args[4].fill_(length)
        args[2].zero_() if length == 161 else args[2].fill_(0.1)
        graph.replay()
        same(out, reference(args, 7, s._ascend_backend.native_fp8))
        assert int(s.last_info.window_errors[0]) == (3 if length < 0 else 0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_global_graph_switches_small_and_whole_recovery(monkeypatch, dtype):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    monkeypatch.setenv("FLASHTOPK_ASCEND_CANDIDATE_CAP", "8")
    args = list(inputs(rows=67, length=65, dtype=dtype))
    args[2].zero_()
    args[4].fill_(7)
    s = flashtopk.Selector(topk=7, dtype=dtype, device=args[0].device, chunk_size=67,
                           pruning="off", return_scores=True)
    out = (torch.empty(67, 7, device="npu"), torch.empty(67, 7, device="npu", dtype=torch.int32))
    for _ in range(3):
        s.run(*args, out=out)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="global"):
        s.run(*args, out=out)
    for bad in (0, 1, 64, 65, 0):
        args[3].zero_()
        args[4].fill_(7)
        args[3][:bad].fill_(32)
        args[4][:bad].fill_(65)
        graph.replay()
        expected = torch.arange(7, dtype=torch.int32).expand(67, -1).clone()
        expected[:bad] += 32
        assert torch.equal(out[1].cpu(), expected)
        assert (out[0].cpu() == 0).all()
        assert s.last_info.bad_rows == bad
        assert int(s.last_info.health[2]) == (0 if not bad else (1 if bad <= 64 else 2))


def test_steady_run_no_host_reads(monkeypatch):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    args = inputs()
    s = flashtopk.Selector(topk=7, dtype=torch.bfloat16, device=args[0].device, pruning="always", return_scores=True)
    out = (torch.empty(3, 7, device="npu"), torch.empty(3, 7, device="npu", dtype=torch.int32))
    for _ in range(2):
        s.run(*args, out=out)
    torch.npu.synchronize()
    previous = torch.npu.get_sync_debug_mode()
    torch.npu.set_sync_debug_mode("error")
    try:
        s.run(*args, out=out)
    finally:
        torch.npu.set_sync_debug_mode(previous)
    torch.npu.synchronize()
    same(out, reference(args, 7))


def test_indices_only_avoids_full_call_scores(monkeypatch):
    args = inputs(rows=67, length=65)
    s = flashtopk.Selector(topk=7, dtype=torch.bfloat16, device=args[0].device, chunk_size=3,
                           pruning="off", return_scores=False)
    s.plan(67, 65, warmup=False)
    original = torch.empty
    allocations = []

    def empty(*shape, **kwargs):
        size = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        allocations.append((size, kwargs.get("dtype")))
        return original(*shape, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    indices = s.run(*args)
    assert indices.shape == (67, 7)
    assert ((67, 7), torch.float32) not in allocations
    assert s._ascend_backend._execution.workspace["output_scores"].shape == (3, 7)


def test_selector_destruction_releases_planned_storage():
    gc.collect()
    torch.npu.synchronize()
    before = torch.npu.memory_allocated()
    s = flashtopk.Selector(topk=7, dtype=torch.bfloat16, device="npu", pruning="off")
    s.plan(3, 65, warmup=False)
    reference = weakref.ref(s._ascend_backend._execution.workspace)
    assert torch.npu.memory_allocated() > before
    del s
    # Do not collect here: a selector/executor cycle would retain the arena.
    assert reference() is None
    assert torch.npu.memory_allocated() == before


def test_failed_plan_growth_preserves_usable_workspace(monkeypatch):
    import flashtopk.backends.ascend_execution as execution

    s = flashtopk.Selector(topk=7, dtype=torch.bfloat16, device="npu",
                           pruning="off", return_scores=True)
    s.plan(3, 65, warmup=False)
    executor = s._ascend_backend._execution
    old_workspace = executor.workspace

    def allocation_failure(*args, **kwargs):
        raise RuntimeError("simulated workspace allocation failure")

    with monkeypatch.context() as patch:
        patch.setattr(execution, "Workspace", allocation_failure)
        with pytest.raises(RuntimeError, match="simulated workspace"):
            s.plan(4, 129, warmup=False)
    assert (executor.rows, executor.length) == (3, 65)
    assert executor.workspace is old_workspace
    args = inputs(rows=4, length=129)
    same(s.run(*args), reference(args, 7))
    assert (executor.rows, executor.length) == (4, 129)


@pytest.mark.parametrize("capture_mode", ["global", "relaxed"])
def test_graph_switches_scan_16_24(monkeypatch, capture_mode):
    monkeypatch.setenv("FLASHTOPK_ASCEND_MODE", "candidate")
    monkeypatch.setenv("FLASHTOPK_ASCEND_KEY_BLOCK", "128")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", "1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", "0.9")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COSTS", "0,0,1")
    monkeypatch.setenv("FLASHTOPK_ASCEND_PRUNE_COSTS_24", "0,0.05,0.5")
    args = list(inputs(length=385))
    args[2].fill_(1)
    s = flashtopk.Selector(topk=7, dtype=torch.bfloat16, device=args[0].device,
                           pruning="adaptive", return_scores=True)
    out = (torch.empty(3, 7, device="npu"), torch.empty(3, 7, device="npu", dtype=torch.int32))

    def workload(kind):
        if kind == 16:
            args[0].fill_(1)
            args[1].fill_(2.**-10)
            args[1][:32].fill_(1)
        else:
            q = torch.zeros(3, 32, 128, dtype=torch.bfloat16)
            q[:, 14:22, 0] = 1
            kv = torch.zeros(385, 128, dtype=torch.bfloat16)
            kv[:, 0 if kind == 0 else 1] = 1
            kv[:32].zero_()
            kv[:32, 0] = 1
            args[0].copy_(q.to("npu"))
            args[1].copy_(kv.to("npu"))

    workload(16)
    for _ in range(3):
        s.run(*args, out=out)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode=capture_mode):
        s.run(*args, out=out)
    for width in (16, 24, 0, 16):
        workload(width)
        graph.replay()
        same(out, reference(args, 7))
        assert s.last_info.prune_cols == width
