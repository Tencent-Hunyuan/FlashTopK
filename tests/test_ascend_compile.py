"""Actual NPU compiler integration, isolated from pytest's accelerator context.

Each backend checks BF16, decoded FP8 and native FP8 with scores on/off, then
replays changed q/kv/weights/windows/scales. Matching eager outputs alone is not
success: the Python custom-op implementation must stop running after capture.
Unsupported compilers are explicitly xfailed; set
FLASHTOPK_ASCEND_COMPILE_REQUIRED=1 to require support instead. The timeout is
per backend (FLASHTOPK_ASCEND_COMPILE_TIMEOUT, default 240 seconds).
NPUGraph-EX defaults to GLOBAL capture; tests explicitly cover both GLOBAL and
RELAXED capture through FLASHTOPK_ASCEND_COMPILE_CAPTURE_MODE.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest


SUPPORT = Path(__file__).with_name("ascend_compile_support.py")


@pytest.mark.parametrize("backend,capture_mode", [
    ("npu", None), ("npugraph_ex", "global"), ("npugraph_ex", "relaxed"),
])
def test_fullgraph_custom_op_device_backend(backend, capture_mode, monkeypatch):
    if capture_mode is None:
        monkeypatch.delenv("FLASHTOPK_ASCEND_COMPILE_CAPTURE_MODE", raising=False)
    else:
        monkeypatch.setenv("FLASHTOPK_ASCEND_COMPILE_CAPTURE_MODE", capture_mode)
    if importlib.util.find_spec("torch_npu") is None:
        pytest.skip("Ascend compile tests require torch_npu")
    spec = importlib.util.spec_from_file_location(
        "ascend_compile_support", SUPPORT)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    timeout = float(os.environ.get("FLASHTOPK_ASCEND_COMPILE_TIMEOUT", "240"))
    assert timeout > 0
    name = "compile_npu" if backend == "npu" else "compile_npugraph_ex"
    result = probe.run_isolated(name, timeout)
    summary = {key: result[key] for key in ("status", "backend", "backend_callable", "compiler_options")
               if key in result}
    summary["cases"] = [{key: value for key, value in case.items() if key != "traceback"}
                        for case in result.get("cases", [])]
    print("ASCEND_COMPILE_INTEGRATION=" + json.dumps(summary), flush=True)
    assert result.get("returncode", 0) == 0, json.dumps(result)
    assert result["status"] != "timeout", json.dumps(result)
    if result["status"] == "unavailable":
        pytest.skip(result["message"])
    assert len(result.get("cases", [])) == 6, json.dumps(result)
    if capture_mode is not None:
        assert result["compiler_options"]["capture_error_mode"] == capture_mode, json.dumps(result)
    # Numerical, shape, stale-input, and execution failures are real regressions.
    # Only compiler rejection or demonstrated eager fallback is unsupported.
    unsupported = []
    for case in result["cases"]:
        if case["status"] == "eager_fallback":
            if backend != "npu":
                pytest.fail(json.dumps(case))
            unsupported.append(f"{case['case']}: eager fallback ({case['replay_python_calls']} Python replay calls)")
        elif case["status"] == "error":
            if probe.known_npu_compiler_rejection(case, backend):
                unsupported.append(f"{case['case']}: {case['exception']}: {case['message'][:700]}")
            else:
                pytest.fail(json.dumps(case))
        else:
            assert case["status"] == "pass", json.dumps(case)
            assert case["initial_and_changed_bitwise_equal"]
            assert case["replay_python_calls"] == case["changed_python_calls"] == 0
    if unsupported:
        reason = "\n".join(unsupported)
        if os.environ.get("FLASHTOPK_ASCEND_COMPILE_REQUIRED") == "1":
            pytest.fail(reason)
        pytest.xfail(reason)
    assert result["status"] == "pass", json.dumps(result)
