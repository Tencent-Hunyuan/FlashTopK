# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""GPU-directed recovery dispatch during CUDA Graph capture on SM100."""

import ctypes
import functools
import threading
from pathlib import Path

import torch
from cuda.bindings import driver as cuda

from .kernels.selection import H_BAD, H_OVERFLOW, H_UNDERFILL, RECOVERY_ROWS

_capture_resources = threading.local()


def _checked(call, *args):
    status, *result = call(*args)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{call.__name__}: {status!r}")
    return result


@functools.cache
def _load_function(context):
    # Built with nvcc --cubin -arch=sm_100a from kernels/recovery_mode.cu.
    image = Path(__file__).with_name("kernels") / "recovery_mode.cubin"
    module, = _checked(cuda.cuModuleLoadData, image.read_bytes())
    function, = _checked(cuda.cuModuleGetFunction, module, b"set_recovery_mode")
    return function


def setup(health):
    """Prepare the setter and child stream outside capture."""
    if torch.cuda.get_device_capability(health.device) != (10, 0):
        return None
    if not _supports_conditionals():
        return None
    context, = _checked(cuda.cuCtxGetCurrent)
    resources = _capture_resources.__dict__.setdefault("contexts", {})
    key = int(context)
    if torch.cuda.is_current_stream_capturing():
        return resources.get(key)
    if key not in resources:
        function = _load_function(key)
        child, = _checked(cuda.cuStreamCreate, cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
        child_stream = torch.cuda.ExternalStream(int(child), device=health.device)
        resources[key] = context, function, child, child_stream
    return None


@functools.cache
def _supports_conditionals():
    driver, = _checked(cuda.cuDriverGetVersion)
    return driver >= 13030 and hasattr(cuda, "cuStreamBeginCaptureToGraph")


def capture(resources, health, per_row, whole):
    """Append a two-way recovery switch to the current stream's capture."""
    context, function, child, child_stream = resources
    primary = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    _, _, graph, *_ = _checked(cuda.cuStreamGetCaptureInfo, primary)
    handle, = _checked(cuda.cuGraphConditionalHandleCreate, graph, context, 2, cuda.CU_GRAPH_COND_ASSIGN_DEFAULT)
    arguments = (int(handle), health.data_ptr(), H_OVERFLOW, H_UNDERFILL, H_BAD, RECOVERY_ROWS)
    types = (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int)
    _checked(cuda.cuLaunchKernel, function, 1, 1, 1, 1, 1, 1, 0, primary, (arguments, types), 0)
    _, _, _, dependencies, edge_data, count = _checked(cuda.cuStreamGetCaptureInfo, primary)

    params = cuda.CUgraphNodeParams()
    params.type = cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL
    params.conditional.handle = handle
    params.conditional.ctx = context
    params.conditional.type = cuda.CUgraphConditionalNodeType.CU_GRAPH_COND_TYPE_SWITCH
    params.conditional.size = 2
    node, = _checked(cuda.cuGraphAddNode, graph, dependencies, edge_data, count, params)

    for body, run in zip(params.conditional.phGraph_out, (per_row, whole), strict=True):
        _checked(cuda.cuStreamBeginCaptureToGraph, child, body, None, None, 0,
                 cuda.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED)
        try:
            with torch.cuda.stream(child_stream):
                run()
        finally:
            _checked(cuda.cuStreamEndCapture, child)

    flags = cuda.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES
    _checked(cuda.cuStreamUpdateCaptureDependencies, primary, [node], None, 1, flags)
