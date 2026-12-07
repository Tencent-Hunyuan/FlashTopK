# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Experimental BF16/FP8 Ascend backend.

The default chooses short dense or candidate selection. Window validation,
adaptive decisions and recovery stay on the device; check_status() is explicit.
"""
import os
import math

import torch


def _positive_env(name, default):
    value = int(os.environ.get(name, default))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def supported(q, kv=None):
    return (q.device.type == "npu" and q.dtype in (torch.bfloat16, torch.float8_e4m3fn) and q.ndim == 3
            and tuple(q.shape[1:]) == (32, 128)
            and (kv is None or (kv.device == q.device and kv.dtype == q.dtype
                               and kv.ndim == 2 and kv.shape[1] == 128 and kv.shape[0] <= 2**31 - 1)))


def workspace_bytes(max_rows, max_kv, topk=2048, chunk_size=None, return_scores=False):
    """Planned tensor and selector scratch bytes, excluding caller inputs/outputs."""
    if min(max_rows, max_kv) < 0 or max_kv > 2**31 - 1 or not 1 <= topk <= 4096:
        raise ValueError("invalid plan dimensions or topk")
    rows = min(max_rows, chunk_size if chunk_size is not None else 32)
    cap = _positive_env("FLASHTOPK_ASCEND_CANDIDATE_CAP", max(4 * topk, 16384))
    from .ascend_workspace import layout, tensor_bytes
    block = _positive_env("FLASHTOPK_ASCEND_KEY_BLOCK", 8192)
    samples = _positive_env("FLASHTOPK_ASCEND_SAMPLES", 2048)
    return tensor_bytes(layout(rows, max_kv, topk, cap, block, samples))


def canonical_select(scores, indices, topk):
    """Diagnostic small-index oracle using two stable device float32 sorts.

    Integer argsort falls back to AiCPU on the tested Ascend stack. Key indices
    must be exactly representable in float32 (at most 2**24) for this oracle.
    Production selection uses integer pair comparisons and has no such limit.
    Sorting by index first makes the subsequent stable score sort deterministic.
    """
    valid = torch.isfinite(scores) & (indices >= 0)
    scores = torch.where(valid, scores, -torch.inf)
    indices = torch.where(valid, indices, -1).to(torch.int32)
    order = torch.argsort(torch.where(valid, indices.float(), torch.inf), dim=1, stable=True)
    scores = torch.gather(scores, 1, order)
    indices = torch.gather(indices, 1, order)
    order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :topk]
    values = torch.gather(scores, 1, order)
    keys = torch.gather(indices, 1, order)
    if values.shape[1] < topk:
        pad = topk - values.shape[1]
        values = torch.cat((values, values.new_full((values.shape[0], pad), -torch.inf)), dim=1)
        keys = torch.cat((keys, keys.new_full((keys.shape[0], pad), -1)), dim=1)
    return values, keys


class AscendSelector:
    def __init__(self, topk, num_heads, dtype, device, pruning, chunk_size, return_scores):
        import torch_npu  # noqa: F401 - registers the Ascend device and runtime

        if num_heads != 32 or dtype not in (torch.bfloat16, torch.float8_e4m3fn) or not 1 <= topk <= 4096:
            raise ValueError("Ascend requires BF16/FP8, 32 heads, dim 128 and topk in [1, 4096]")
        self.pruning = pruning if pruning is not None else os.environ.get("FLASHTOPK_PRUNING", "adaptive")
        if self.pruning not in ("off", "always", "adaptive"):
            raise ValueError("pruning must be off, always or adaptive")
        self.adaptive_min_keys = _positive_env("FLASHTOPK_ASCEND_PRUNE_MIN_KEYS", 131072)
        self.adaptive_threshold = float(os.environ.get("FLASHTOPK_ASCEND_PRUNE_THRESHOLD", "0.25"))
        if not 0 <= self.adaptive_threshold <= 1:
            raise ValueError("Ascend prune threshold must be in [0,1]")
        # Separate screening/refinement was slower even at zero survival on
        # 950DT. Avoid planning/probing when the model cannot beat a full scan.
        costs = tuple(float(x) for x in os.environ.get("FLASHTOPK_ASCEND_PRUNE_COSTS", "2,3,1").split(","))
        if len(costs) != 3 or any(not math.isfinite(x) or x < 0 for x in costs):
            raise ValueError("Ascend prune costs must be three finite nonnegative values p,c,b")
        self.prune_costs = costs
        self.prune_costs24 = tuple(float(x) for x in os.environ.get("FLASHTOPK_ASCEND_PRUNE_COSTS_24", "2,3,1").split(","))
        if len(self.prune_costs24) != 3 or any(not math.isfinite(x) or x < 0 for x in self.prune_costs24):
            raise ValueError("Ascend 24-column costs must be three finite nonnegative values")
        self.prune_cols = int(os.environ.get("FLASHTOPK_ASCEND_PRUNE_COLS", "16"))
        if self.prune_cols not in (16, 24):
            raise ValueError("Ascend pruning width must be 16 or 24")
        fp8_mode = os.environ.get("FLASHTOPK_ASCEND_FP8_MODE", "native")
        if fp8_mode not in ("native", "decode"):
            raise ValueError("FLASHTOPK_ASCEND_FP8_MODE must be native or decode")
        self.native_fp8 = fp8_mode == "native"
        self.mode = os.environ.get("FLASHTOPK_ASCEND_MODE", "auto")
        if self.mode not in ("auto", "exact", "candidate"):
            raise ValueError("FLASHTOPK_ASCEND_MODE must be auto, exact or candidate")
        self.chunk_size = 32 if chunk_size is None else chunk_size
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.key_block = _positive_env("FLASHTOPK_ASCEND_KEY_BLOCK", 8192)
        self.cap = _positive_env("FLASHTOPK_ASCEND_CANDIDATE_CAP", max(4 * topk, 16384))
        self.sample_size = _positive_env("FLASHTOPK_ASCEND_SAMPLES", 2048)
        self.topk, self.dtype, self.return_scores = topk, dtype, return_scores
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("npu", torch.npu.current_device())
        chip = torch.npu.get_device_name(self.device)
        self.simt_atomics = chip.startswith(("Ascend950", "Ascend910_95"))
        self.max_rows = self.max_kv = 0
        self.last_info = None
        self._candidate_scores = None
        self._execution = None

    def plan(self, max_rows, max_kv, warmup=True):
        if min(max_rows, max_kv) < 0 or max_kv > 2**31 - 1:
            raise ValueError("Ascend requires nonnegative sizes and max_kv <= 2**31-1")
        from .ascend_execution import Execution
        if self._execution is None:
            self._execution = Execution(self)
        with torch.npu.device(self.device):
            self._execution.plan(max_rows, max_kv)
            self.max_rows, self.max_kv = self._execution.rows, self._execution.length
            if warmup and max_rows and max_kv:
                rows = min(max_rows, self.chunk_size)
                q = torch.zeros((rows, 32, 128), device=self.device, dtype=torch.bfloat16).to(self.dtype)
                kv = torch.zeros((max_kv, 128), device=self.device, dtype=torch.bfloat16).to(self.dtype)
                w = torch.zeros((rows, 32), device=self.device, dtype=torch.float32)
                ks = torch.zeros(rows, device=self.device, dtype=torch.int32)
                ke = torch.full_like(ks, max_kv)
                scales = torch.ones(max_kv, device=self.device, dtype=torch.float32) if self.dtype == torch.float8_e4m3fn else None
                self._execution.run(q, kv, w, ks, ke, scales, None)
        return self

    def _check(self, q, kv, weights, ks, ke, kv_scales, out):
        if not supported(q, kv) or q.device != self.device or q.dtype != self.dtype:
            raise ValueError("Ascend operands must match selector dtype/device: BF16/FP8 q [R,32,128], kv [L,128], L <= 2**31-1")
        fp8 = self.dtype == torch.float8_e4m3fn
        if fp8 and (kv_scales is None or kv_scales.dtype != torch.float32
                    or kv_scales.device != q.device or kv_scales.numel() != kv.shape[0]):
            raise ValueError("FP8 keys need same-device float32 kv_scales with len(kv) elements")
        if not fp8 and kv_scales is not None:
            raise ValueError("BF16 keys take no kv_scales")
        rows = q.shape[0]
        if weights.shape != (rows, 32) or weights.dtype != torch.float32 or weights.device != q.device:
            raise ValueError("weights must be same-device float32 [R,32]")
        for window in (ks, ke):
            if window.shape != (rows,) or window.device != q.device or window.dtype not in (torch.int32, torch.int64):
                raise ValueError("ks/ke must be same-device int32/int64 [R]")
        if out is not None:
            buffers = out if self.return_scores else (out,)
            dtypes = (torch.float32, torch.int32) if self.return_scores else (torch.int32,)
            if not isinstance(buffers, (tuple, list)) or len(buffers) != len(dtypes):
                raise ValueError("out must be indices, or (scores, indices) with return_scores")
            for tensor, dtype in zip(buffers, dtypes):
                if (not isinstance(tensor, torch.Tensor) or tensor.shape != (rows, self.topk)
                        or tensor.dtype != dtype or tensor.device != q.device or not tensor.is_contiguous()):
                    raise ValueError("out has incorrect shape, dtype, device or layout")

    @torch.no_grad()
    def run(self, q, kv, weights, ks, ke, kv_scales=None, out=None):
        self._check(q, kv, weights, ks, ke, kv_scales, out)
        # Triton launches on the current device, independently of tensor storage.
        with torch.npu.device(self.device):
            self.plan(q.shape[0], kv.shape[0], warmup=False)
            return self._execution.run(q, kv, weights, ks, ke, kv_scales, out)

    def check_status(self):
        """Explicitly synchronize and report invalid windows from the last call."""
        if self.last_info is not None and self.last_info.window_errors is not None:
            if int(self.last_info.window_errors[0]):
                raise ValueError("windows must satisfy 0 <= ks <= ke <= len(kv)")
