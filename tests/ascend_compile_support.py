"""Isolated device compiler checks, with no accelerator imports in the parent.

Workers inherit the caller's environment and use the current/default NPU.
"""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
MARKER = "ASCEND_COMPILE_RESULT="


def known_npu_compiler_rejection(case, backend):
    """Only documented TorchAir setup/converter failures are unsupported."""
    if backend != "npu" or case.get("phase") not in ("compile", "compiled_warmup_0"):
        return False
    if case.get("exception") == "InvalidBackend":
        return True
    if case.get("exception") in ("ModuleNotFoundError", "PackageNotFoundError"):
        return "protobuf" in case.get("message", "").lower()
    return (case.get("exception") == "BackendCompilerFailed"
            and "Failed to auto-generated converter for flashtopk.select.default to AscendIR"
            in case.get("message", ""))


def compile_suite(torch, backend):
    import flashtopk.ops as ops
    from flashtopk.topk import _SELECTORS
    from torch._dynamo.backends.registry import lookup_backend

    torch._dynamo.config.suppress_errors = False
    os.environ["FLASHTOPK_ASCEND_MODE"] = "exact"
    os.environ["FLASHTOPK_ASCEND_KEY_BLOCK"] = "128"
    options = ({"capture_error_mode": os.environ.get(
        "FLASHTOPK_ASCEND_COMPILE_CAPTURE_MODE", "global")}
        if backend == "npugraph_ex" else {})
    device = torch.device("npu", torch.npu.current_device())
    provenance = None
    python_calls = 0
    original = ops._select

    def counted_select(*args, **kwargs):
        nonlocal python_calls
        python_calls += 1
        return original(*args, **kwargs)

    ops._select = counted_select
    cases = []
    try:
        for dtype_name, fp8_mode in (("bf16", "decode"), ("fp8", "decode"), ("fp8", "native")):
            os.environ["FLASHTOPK_ASCEND_FP8_MODE"] = fp8_mode
            for return_scores in (True, False):
                label = f"{backend}/{dtype_name}/{fp8_mode}/scores={return_scores}"
                phase = "setup"
                print("ASCEND_COMPILE_CASE=" + label, flush=True)
                try:
                    torch._dynamo.reset()
                    # The public cache key omits the environment's FP8 mode.
                    # Do not let the native cases reuse a decoded selector.
                    _SELECTORS.clear()
                    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float8_e4m3fn
                    q = torch.ones(1, 32, 128).to(dtype).to(device)
                    kv_cpu = torch.ones(65, 128)
                    kv_cpu[56:] = 2
                    kv = kv_cpu.to(dtype).to(device)
                    weights = torch.ones(1, 32, device=device)
                    ks = torch.zeros(1, device=device, dtype=torch.int32)
                    ke = ks + 65
                    scales = torch.ones(65, device=device) if dtype_name == "fp8" else None

                    def operation(q, kv, weights, ks, ke, scales):
                        return torch.ops.flashtopk.select.default(
                            q, kv, weights, ks, ke, scales, 7, "off", 1, return_scores)

                    args = (q, kv, weights, ks, ke, scales)

                    def snapshot(result):
                        torch.npu.synchronize()
                        assert len(result) == 2
                        assert result[0].shape == (1, 7 if return_scores else 0)
                        assert result[0].dtype == torch.float32
                        assert result[1].shape == (1, 7) and result[1].dtype == torch.int32
                        assert all(t.device == device for t in result)
                        # Graph output buffers may be overwritten by the next call.
                        return tuple(t.cpu().clone() for t in result)

                    def assert_equal(actual, expected):
                        assert torch.equal(actual[0].view(torch.int32), expected[0].view(torch.int32)), "score bits differ"
                        assert torch.equal(actual[1], expected[1]), "indices differ"

                    def analytic_reference(changed=False):
                        # Exact operands independently check ties, windows, scales
                        # and the tail block, including Cube/vector synchronization.
                        indices = torch.arange(1, 8) if changed else torch.arange(56, 63)
                        value = (32768 if scales is not None else 16384) if changed else 8192
                        scores = torch.full((1, 7 if return_scores else 0), value, dtype=torch.float32)
                        return scores, indices.to(torch.int32).reshape(1, 7)

                    phase = "eager_validation"
                    calls_before_eager = python_calls
                    eager = snapshot(operation(*args))
                    assert python_calls > calls_before_eager, "Python custom-op counter is not connected"
                    if scales is not None:
                        selector = next(iter(_SELECTORS.values()))
                        assert selector._ascend_backend.native_fp8 == (fp8_mode == "native")
                    assert_equal(eager, analytic_reference())
                    phase = "compile"
                    compiler = lookup_backend(backend)
                    provenance = f"{compiler.__module__}.{getattr(compiler, '__name__', type(compiler).__name__)}"
                    compiled = torch.compile(operation, backend=backend, fullgraph=True,
                                             dynamic=False, options=options)
                    for i in range(4):
                        phase = f"compiled_warmup_{i}"
                        assert_equal(snapshot(compiled(*args)), eager)
                    phase = "replay"
                    before = python_calls
                    for _ in range(2):
                        assert_equal(snapshot(compiled(*args)), eager)
                    replay_calls = python_calls - before

                    phase = "changed_eager_validation"
                    # Keep addresses stable while changing all tensor inputs.
                    q.copy_(torch.full((1, 32, 128), 2.0).to(dtype).to(device))
                    kv_cpu.fill_(0.5)
                    kv_cpu[:8] = 4
                    kv.copy_(kv_cpu.to(dtype).to(device))
                    weights.fill_(0.5)
                    ks.fill_(1)
                    ke.fill_(64)
                    if scales is not None:
                        scales.fill_(0.5)
                        scales[:8].fill_(2)
                    changed = snapshot(operation(*args))
                    assert_equal(changed, analytic_reference(changed=True))
                    assert not torch.equal(eager[1], changed[1]), "test inputs must change selection"
                    if return_scores:
                        assert not torch.equal(eager[0], changed[0]), "test inputs must change scores"
                    phase = "changed_replay"
                    before = python_calls
                    for _ in range(2):
                        assert_equal(snapshot(compiled(*args)), changed)
                    changed_calls = python_calls - before
                    fallback = bool(replay_calls or changed_calls or "eager" in provenance.lower())
                    case = {"case": label, "status": "eager_fallback" if fallback else "pass",
                            "replay_python_calls": replay_calls, "changed_python_calls": changed_calls,
                            "initial_and_changed_bitwise_equal": True, "fp8_mode": fp8_mode,
                            "return_scores": return_scores}
                except Exception as exc:
                    case = {"case": label, "status": "error", "phase": phase,
                            "exception": type(exc).__name__, "message": str(exc),
                            "traceback": traceback.format_exc()}
                cases.append(case)
                print("ASCEND_COMPILE_CASE_RESULT=" + json.dumps(case), flush=True)
    finally:
        ops._select = original
    status = "pass" if all(c["status"] == "pass" for c in cases) else "error"
    return {"status": status, "backend": backend, "backend_callable": provenance,
            "compiler_options": options, "fullgraph": True, "device": str(device), "cases": cases}


def worker(name):
    try:
        import torch
        import torch_npu  # noqa: F401 - registers device and compiler backends

        sys.path.insert(0, str(ROOT))
        if not torch.npu.is_available():
            result = {"status": "unavailable", "message": "No available Ascend NPU"}
        else:
            result = compile_suite(torch, "npu" if name == "compile_npu" else "npugraph_ex")
    except Exception as exc:
        result = {"status": "error", "exception": type(exc).__name__,
                  "message": str(exc), "traceback": traceback.format_exc()}
    print(MARKER + json.dumps(result), flush=True)


def run_isolated(name, timeout):
    if name not in ("compile_npu", "compile_npugraph_ex"):
        raise ValueError(f"Unknown compile probe: {name}")
    if timeout <= 0:
        raise ValueError("Compile timeout must be positive")
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), name],
                               cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # Include compiler subprocesses in timeout cleanup.
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        return {"status": "timeout", "timeout_seconds": timeout,
                "returncode": process.returncode, "stdout": stdout, "stderr": stderr}
    lines = [line[len(MARKER):] for line in stdout.splitlines() if line.startswith(MARKER)]
    result = json.loads(lines[-1]) if lines else {"status": "crash"}
    result.update(returncode=process.returncode, stdout=stdout, stderr=stderr)
    return result


if __name__ == "__main__":
    worker(sys.argv[1])
