# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""The selection: every query row's exact top-k keys under the indexer score, in canonical order.

For row r with window [ks[r], ke[r]) of the keys, the score of key t is

    s(r, t) = (kv_scale[t] / score_divisor) * sum_h weights[r, h] * relu(q[r, h] . kv[t])

(kv_scale is 1 for BF16 or unscaled FP8 keys; weights is 1 when omitted for 4-head QSA), and the output is the topk
keys of the window with the largest scores, sorted by score descending, then by key index ascending; -0.0 ties +0.0.
A window shorter than topk is padded with (-inf, -1).

One call runs, all on one stream and without reading anything back:

  1. the shared sample: the scores of a few thousand keys spread over the KV (the dense scan, the scan's bits);
  2. calibration (seed_prep): each row's bucket map and a gate aimed at a little more than topk candidates;
  3. the scan, or key pruning (32-head DSA: an upper bound's mask, then the full score of the keys it keeps): the keys
     whose score passes the gate become the row's candidates. With pruning="adaptive" the GPU chooses from the
     planner's estimate of the share of keys the bound keeps (4-head QSA always scans);
  4. the selection: the exact top-k of each row's candidates, in canonical order, with the call's health;
  5. recovery: rows that overflowed their candidate buffer or came up short are rescored densely and reselected.
"""

from __future__ import annotations

import dataclasses
import math
import os
from typing import Optional, Tuple, Union

import torch

from . import plan as planner
from .kernels import launch
from .kernels.common import HEAD_DIM, NEXT_N, NUM_HEADS, PRUNE_COLS_24, QSA_HEADS
from .kernels.selection import H_CAND_MAX, HEALTH_WORDS, RECOVERY_ROWS
from .recovery import Recovery, recovery_splits, recovery_stage_rows

NUM_BUCKETS = 256
# Prime sample budgets avoid exact integer-stride aliasing on power-of-two / Pool4 chunked KV lengths.
SAMPLE_LEN = 8179
SHARED_MIN_SAMPLES = 2039
KEYS_PER_SAMPLE = 128
# Below this key count, scoring densely into the existing arena avoids running the scan twice (sample + full window).
DENSE_DIRECT_MAX_KEYS = 8192
# A sampled row's gate starts at about GATE_SLACK * topk candidates (recovery covers a miss), and no tighter than
# the K_MIN-th best sample.
GATE_SLACK = 2.0
GATE_SLACK_FP8 = 1.80
K_MIN = 32
# A row read whole aims its gate at its (topk + SEED_MARGIN)-th best key, so a gate bucket of exactly topk keys
# cannot drop the topk-th.
SEED_MARGIN = 1
MAX_TOPK = 4096
PRUNING = ("off", "always", "adaptive")
SUPPORTED_HEADS = (QSA_HEADS, NUM_HEADS)
# Query rows a selector works on at once: a call with more rows runs in slices of this many, which bounds the workspace
# (about 8 * chunk_size * candidate_cap bytes); rows are independent, so the slices select the same bits.
DEFAULT_CHUNK_SIZE = 65536


QSA_SAMPLE_LEN = 4093
QSA_MIN_SAMPLES = 2039
QSA_KEYS_PER_SAMPLE = 64
QSA_GATE_SLACK = 1.95
QSA_K_MIN = 24


def sample_count(seq_len_kv: int, num_heads: int = NUM_HEADS) -> int:
    """Keys in the shared sample: one per KEYS_PER_SAMPLE, within [min_s, max_s] and the KV, chosen coprime to
    seq_len_kv when fewer than all keys are sampled so periodic inputs cannot alias the stride."""
    if num_heads == QSA_HEADS:
        max_s, min_s, kps = QSA_SAMPLE_LEN, QSA_MIN_SAMPLES, QSA_KEYS_PER_SAMPLE
    else:
        max_s, min_s, kps = SAMPLE_LEN, SHARED_MIN_SAMPLES, KEYS_PER_SAMPLE
    target = min(max(seq_len_kv // kps, min_s), max_s, seq_len_kv)
    if target < seq_len_kv:
        while target > 1 and math.gcd(seq_len_kv, target) != 1:
            target -= 1
    return target


def candidate_cap(topk: int, num_q: int, seq_len_kv: int, num_heads: int = NUM_HEADS) -> int:
    """Candidate slots per row, scaled for small topk (<= 1024) with a K_MIN sampling-floor guard and clamped to the
    aligned KV length."""
    cap = max(8 * topk, 4096) if topk <= 1024 else max(4 * topk, 16384)
    if seq_len_kv > 0:
        m = sample_count(seq_len_kv, num_heads)
        if m < seq_len_kv:
            kmin = QSA_K_MIN if num_heads == QSA_HEADS else K_MIN
            kmin_floor = (2 * ((kmin * seq_len_kv + m - 1) // m) + 255) // 256 * 256
            cap = max(cap, kmin_floor)
    if seq_len_kv > 1024 * 1024:
        cap = max(cap, 16384 if topk <= 1024 else 32768)
    if num_q < 128:
        extrapolated = (seq_len_kv * topk + 2 * SAMPLE_LEN - 1) // (2 * SAMPLE_LEN)
        cap = max(cap, (cap + extrapolated + 255) // 256 * 256)
    elif num_q < 1024:
        cap = max(cap, 16384 if topk <= 1024 else 32768)
    if seq_len_kv > 0:
        cap = min(cap, max(256, (seq_len_kv + 255) // 256 * 256))
    return cap


def _call_candidate_cap(topk: int, num_q: int, seq_len_kv: int, num_heads: int) -> int:
    if num_heads == NUM_HEADS:
        return candidate_cap(topk, num_q, seq_len_kv)
    return candidate_cap(topk, num_q, seq_len_kv, num_heads)


def _arena_elements(rows: int, seq_len_kv: int, topk: int, num_heads: int = NUM_HEADS) -> int:
    width = math.ceil(sample_count(seq_len_kv, num_heads) / 4) * 4
    base = max(2 * rows * _call_candidate_cap(topk, rows, seq_len_kv, num_heads), rows * width, RECOVERY_ROWS * seq_len_kv)
    if num_heads == QSA_HEADS and rows <= 256 and seq_len_kv <= 65536:
        base = max(base, rows * seq_len_kv)
    return base


def _device_index(device: Optional[Union[torch.device, str, int]]) -> Optional[int]:
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else None
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"device must be CUDA, got {dev}")
    return dev.index if dev.index is not None else torch.cuda.current_device()


def will_prune(rows: int, keys: int, *, dtype: torch.dtype = torch.float8_e4m3fn,
               device: Optional[Union[torch.device, str, int]] = None, num_heads: int = NUM_HEADS) -> bool:
    """Whether adaptive key pruning can activate for a call of ``rows`` query rows over ``keys`` keys on ``device``."""
    if num_heads not in SUPPORTED_HEADS:
        raise ValueError(f"num_heads must be one of {SUPPORTED_HEADS}, got {num_heads}")
    if dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        raise ValueError(f"dtype must be torch.float8_e4m3fn or torch.bfloat16, got {dtype}")
    if num_heads == QSA_HEADS:
        return False
    if rows < planner.ADAPTIVE_MIN_ROWS or keys < planner.ADAPTIVE_MIN_KEYS:
        return False
    dev_idx = _device_index(device)
    if dev_idx is None:
        return False
    bf16 = dtype == torch.bfloat16
    if planner.adaptive_threshold(dev_idx, bf16, keys) > 0.0:
        return True
    if keys >= planner.THREE_WAY_MIN_KEYS and torch.cuda.get_device_capability(dev_idx)[0] == 10:
        return planner.adaptive_threshold(dev_idx, bf16, keys, PRUNE_COLS_24) > 0.0
    return False


def workspace_bytes(max_rows: int, max_kv: int, topk: int = 2048, chunk_size: Optional[int] = None,
                    return_scores: bool = False, *, dtype: torch.dtype = torch.float8_e4m3fn,
                    pruning: str = "adaptive",
                    device: Optional[Union[torch.device, str, int]] = None,
                    num_heads: int = NUM_HEADS) -> int:
    """Peak device memory (bytes) of a Selector planned for ``(max_rows, max_kv)`` plus per-call transient buffers
    (pruning plan and survivor mask when ``pruning`` can activate, and SM90's transposed Q operand for 32-head DSA).

    On SM100 BF16 adaptive selectors that can activate K=64, the writable split-K covariance scratch
    (``launch.BASIS_SCRATCH_BYTES``) is pre-allocated by ``Selector.plan()`` (owned per-Selector, counted once in
    ``selector_bytes`` and excluded from ``pruning_workspace_bytes`` to avoid double counting)."""
    if max_rows < 0 or max_kv < 0:
        raise ValueError(f"max_rows and max_kv must be non-negative, got {max_rows}, {max_kv}")
    if num_heads not in SUPPORTED_HEADS:
        raise ValueError(f"num_heads must be one of {SUPPORTED_HEADS}, got {num_heads}")
    if dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        raise ValueError(f"dtype must be torch.float8_e4m3fn or torch.bfloat16, got {dtype}")
    if pruning not in PRUNING:
        raise ValueError(f"pruning must be one of {PRUNING}, got {pruning!r}")
    if num_heads == QSA_HEADS and pruning == "always":
        raise ValueError("4-head QSA does not support key pruning (use pruning='off' or 'adaptive')")
    max_rows = min(max_rows, chunk_size or DEFAULT_CHUNK_SIZE)
    if max_rows == 0:
        return 0
    elem_bytes = 2 if dtype == torch.bfloat16 else 1
    rows = [r for r in (max_rows, min(max_rows, 1023), min(max_rows, 127)) if r > 0]
    arena = max(_arena_elements(r, max_kv, topk, num_heads) for r in rows) * 4
    scores = 0 if return_scores else max_rows * topk * 4
    rec_stage = recovery_stage_rows(max_rows, max_kv, num_heads) * topk * 8
    sample_padded = math.ceil(SAMPLE_LEN / 4) * 4
    selector_bytes = (
        arena
        + scores
        + max_rows * ((16 if dtype == torch.bfloat16 and num_heads == NUM_HEADS else 14) * 4)
        + sample_padded * (HEAD_DIM * elem_bytes + 4)
        + RECOVERY_ROWS * (num_heads * HEAD_DIM * elem_bytes + num_heads * 4 + 3 * 4)
        + rec_stage
    )
    dev_idx = _device_index(device)
    arch_major = torch.cuda.get_device_capability(dev_idx)[0] if dev_idx is not None else 10
    prune_bytes = 0
    if num_heads == NUM_HEADS and max_kv > 0 and (
        pruning == "always"
        or (pruning == "adaptive" and will_prune(max_rows, max_kv, dtype=dtype, device=dev_idx, num_heads=num_heads))
    ):
        three_way = pruning == "adaptive" and arch_major == 10 and max_kv >= planner.THREE_WAY_MIN_KEYS
        enable_k64 = (
            three_way
            and dtype == torch.bfloat16
            and max_kv >= planner.K64_MIN_KEYS
            and max_rows * max_kv >= planner.K64_MIN_WORK
            and os.environ.get("FLASHTOPK_K64", "1") != "0"
        )
        # Selector.plan() owns the per-Selector SM100 K=64 covariance scratch; count it in selector_bytes once.
        selector_basis_bytes = launch.BASIS_SCRATCH_BYTES if (arch_major == 10 and enable_k64) else 0
        selector_bytes += selector_basis_bytes
        cand_seg = (
            planner.seg_count_for_kv(max_kv)
            if (
                pruning == "adaptive"
                and arch_major == 10
                and max_rows > 64
                and max_kv >= planner.SEG_MIN_KEYS
                and os.environ.get("FLASHTOPK_SEG_AGG", "1") != "0"
            )
            else 0
        )
        enable_seg = cand_seg > 0 and (
            dev_idx is None
            or planner.seg_costs_calibrated(dev_idx, dtype == torch.bfloat16, 128, cand_seg)
            or (enable_k64 and planner.seg_costs_calibrated(dev_idx, True, planner.HEAD_DIM_K64, cand_seg))
        )
        prune_bytes = planner.pruning_workspace_bytes(
            max_rows, max_kv, dtype, arch_major, three_way=three_way, enable_k64=enable_k64,
            enable_seg=enable_seg, include_basis_scratch=(selector_basis_bytes == 0),
        )
    sm90_q_bytes = (
        math.ceil(max_rows / NEXT_N) * NEXT_N * NUM_HEADS * HEAD_DIM * elem_bytes
        if (arch_major == 9 and num_heads == NUM_HEADS)
        else 0
    )
    return selector_bytes + prune_bytes + sm90_q_bytes


def windows_from_cu_seqlens(cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor) -> Tuple[torch.Tensor,
                                                                                              torch.Tensor]:
    """Causal windows (ks, ke) of packed sequences: query t of sequence i (its queries the last of its keys) sees keys
    cu_k[i] .. cu_k[i] + (len_k - len_q) + t. int32, on the inputs' device."""
    cu_q = cu_seqlens_q.to(torch.int64)
    cu_k = cu_seqlens_k.to(torch.int64)
    len_q = cu_q[1:] - cu_q[:-1]
    len_k = cu_k[1:] - cu_k[:-1]
    seq = torch.repeat_interleave(torch.arange(len_q.numel(), device=cu_q.device), len_q)
    t = torch.arange(int(cu_q[-1]), device=cu_q.device) - cu_q[:-1][seq]
    ks = cu_k[:-1][seq]
    ke = ks + (len_k - len_q)[seq] + t + 1
    return ks.to(torch.int32), ke.to(torch.int32)


def supported(q: torch.Tensor, kv: Optional[torch.Tensor] = None) -> bool:
    """Whether the kernels take these operands: [num_q, 4|32, 128] queries and [seq_len_kv, 128] keys, both FP8 E4M3
    or both BF16, on an SM90 or SM100 GPU."""
    return launch.supported(q, kv)


@dataclasses.dataclass
class Info:
    """The last call's record, on the device until read (reading synchronizes); the next call overwrites it.

    health: int64[8] (0 rows whose candidates overflowed, 1 rows that came up short, 3 the largest candidate count
    past the buffer, 7 bad rows: the rows recovery rescored); pruned; estimate."""

    health: torch.Tensor
    _pruned: object  # a bool, or the device flag adaptive pruning set
    _estimate: Optional[torch.Tensor] = None  # adaptive pruning's group estimate

    @property
    def pruned(self) -> bool:
        """Whether the call pruned keys rather than scanning every key."""
        return bool(self._pruned) if isinstance(self._pruned, (bool, int)) else bool(self._pruned[0])

    @property
    def prune_cols(self) -> int:
        """Pruning width taken by the call: 0 (full scan), 16, or 24."""
        code = int(self._pruned) if isinstance(self._pruned, (bool, int)) else int(self._pruned[0])
        return PRUNE_COLS_24 if code in (2, 4) else (16 if code else 0)

    @property
    def prune_head_dim(self) -> int:
        """Pruning head dimension taken by the call: 0 (full scan), 64 (BF16 SVD-Q), or 128."""
        code = int(self._pruned) if isinstance(self._pruned, (bool, int)) else int(self._pruned[0])
        return 64 if code in (3, 4) else (HEAD_DIM if code else 0)

    @property
    def estimate(self) -> Optional[float]:
        """Adaptive pruning's estimate of the share of keys pruning keeps a row group (None without the estimate)."""
        return None if self._estimate is None else float(self._estimate[0])

    @property
    def bad_rows(self) -> int:
        return int(self.health[7])


def _env_default(name: str, default: str) -> str:
    return os.environ.get("FLASHTOPK_" + name, default)


class Selector:
    """Top-k selection with its workspace.

    plan(max_rows, max_kv) allocates for calls up to that size and compiles every kernel those calls take; run(...)
    then holds no memory past the plan and its outputs (`out` reuses the caller's; a few small per-call buffers go
    through PyTorch's caching allocator) and never synchronizes, so it can be captured in a CUDA graph for one shape.

    Supports 32-head DSA (with optional adaptive key pruning) and 4-head QSA (scan-only, optional weights=None,
    BF16 or unscaled/scaled FP8, optional score_divisor).
    """

    def __init__(self, topk: int = 2048, num_heads: int = NUM_HEADS, dtype: torch.dtype = torch.float8_e4m3fn,
                 device: Optional[torch.device] = None, pruning: Optional[str] = None,
                 chunk_size: Optional[int] = None, return_scores: bool = False,
                 score_divisor: float = 1.0):
        if num_heads not in SUPPORTED_HEADS:
            raise ValueError(f"num_heads must be one of {SUPPORTED_HEADS}, got {num_heads}")
        if not 1 <= topk <= MAX_TOPK:
            raise ValueError(f"topk must be in [1, {MAX_TOPK}], got {topk}")
        if dtype not in (torch.float8_e4m3fn, torch.bfloat16):
            raise ValueError(f"dtype must be torch.float8_e4m3fn or torch.bfloat16, got {dtype}")
        if not math.isfinite(score_divisor) or score_divisor <= 0.0:
            raise ValueError(f"score_divisor must be finite and positive, got {score_divisor}")
        pruning = pruning if pruning is not None else _env_default("PRUNING", "adaptive")
        if pruning not in PRUNING:
            raise ValueError(f"pruning must be one of {PRUNING}, got {pruning!r}")
        if num_heads == QSA_HEADS and pruning == "always":
            raise ValueError("4-head QSA does not support key pruning (use pruning='off' or 'adaptive')")
        chunk_size = DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        self.num_heads = num_heads
        self.score_divisor = float(score_divisor)
        self.chunk_size = chunk_size
        self.return_scores = return_scores
        self.topk = topk
        self.dtype = dtype
        dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self._dev_index = dev.index if dev.type == "cuda" else None
        self._arch = launch.arch_of(self._dev_index) if self._dev_index is not None else 0
        self._is_bf16 = dtype == torch.bfloat16
        self._is_qsa = num_heads == QSA_HEADS
        self.pruning = pruning
        self.max_rows = 0
        self.max_kv = 0
        self.last_info: Optional[Info] = None
        self._arena = None
        self._recovery = None
        self._basis_scratch: Optional[torch.Tensor] = None

    def _needs_basis_scratch(self, max_rows: int, max_kv: int) -> bool:
        """Whether this Selector can activate SM100 BF16 K=64 and should pre-allocate its writable covariance
        scratch (`launch.BASIS_SCRATCH_SHAPE`, 1 MiB) inside ``plan()``."""
        return (
            not self._is_qsa
            and self.pruning == "adaptive"
            and self.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(self.device)[0] == 10
            and max_kv >= planner.K64_MIN_KEYS
            and max_rows * max_kv >= planner.K64_MIN_WORK
            and os.environ.get("FLASHTOPK_K64", "1") != "0"
            and will_prune(max_rows, max_kv, dtype=self.dtype, device=self.device.index)
        )

    def plan(self, max_rows: int, max_kv: int, warmup: bool = True) -> "Selector":
        """Request-independent preparation (capacity/dtype/arch workspace, kernel compilation, read-only constants)
        that can complete at service startup.

        Allocates workspace for calls of up to ``max_rows`` rows (at most ``chunk_size`` at once) and ``max_kv`` keys,
        growing an earlier plan, and with ``warmup=True`` compiles every CuTe kernel variant so ``run()`` never
        compiles one (Triton kernels compile on first use and cache on disk). All request-dependent work (Q/KV/weights/
        window sampling, statistics, route choice, dimensionality reduction, pruning, refine, select, recovery) remains
        inside ``run()``.

        Concurrency & CUDA Graph ownership:
        - Every ``Selector`` owns its own writable buffers (``_arena``, ``_flag``, ``_basis_scratch``, etc.) and
          never shares writable storage with another ``Selector``. Independent ``Selector`` instances can therefore
          capture and replay CUDA Graphs concurrently on separate streams and be destroyed independently.
        - On a single ``Selector``, sequential/interleaved replays of multiple Graphs are safe (every call overwrites
          ``_basis_scratch`` completely before reading it); concurrent execution on the same ``Selector`` is
          unsupported. Once allocated, ``_basis_scratch`` has fixed shape ``launch.BASIS_SCRATCH_SHAPE`` and is
          preserved across capacity growth; a ``Selector`` must outlive any Graph captured against its workspace."""
        if warmup:
            words_per_head = HEAD_DIM * torch.empty((), dtype=self.dtype).element_size() // 4
            launch.warmup(torch.cuda.get_device_capability(self.device)[0], self.dtype == torch.bfloat16, self.topk,
                          words_per_head, heads=self.num_heads, score_divisor=self.score_divisor)
        max_rows = min(max_rows, self.chunk_size)
        if max_rows == 0:
            return self
        if not self._is_qsa and self._is_bf16:
            planner._prewarm_basis_omega(self.device.index)
        grow_rows = self._arena is None or max_rows > self.max_rows
        if self._arena is not None and max_kv > self.max_kv:
            max_kv = max(max_kv, 2 * self.max_kv)
        max_rows, max_kv = max(max_rows, self.max_rows), max(max_kv, self.max_kv)
        dev = self.device
        if self._basis_scratch is None and self._needs_basis_scratch(max_rows, max_kv):
            self._basis_scratch = torch.empty(launch.BASIS_SCRATCH_SHAPE, dtype=torch.float32, device=dev)
        if not grow_rows and max_kv == self.max_kv:
            return self
        rows = [r for r in (max_rows, min(max_rows, 1023), min(max_rows, 127)) if r > 0]
        elements = max(_arena_elements(r, max_kv, self.topk, self.num_heads) for r in rows)
        i32 = dict(dtype=torch.int32, device=dev)
        if self._arena is None or elements > self._arena.numel():
            self._arena = torch.empty(elements, dtype=torch.float32, device=dev)
            grow_recovery = True
        else:
            grow_recovery = self._recovery is None or max_kv > self.max_kv
        if grow_rows:
            self._origin = torch.empty(max_rows, dtype=torch.float32, device=dev)
            self._inv_delta = torch.empty(max_rows, dtype=torch.float32, device=dev)
            self._th_bucket = torch.empty(max_rows, **i32)
            self._cand_cnt = torch.empty(max_rows, **i32)
            self._lo = torch.empty(max_rows, **i32)
            self._hi = torch.empty(max_rows, **i32)
            self._scan_ks = torch.empty(max_rows, **i32)
            self._prune_ks = torch.empty(max_rows, **i32)
            self._prune24_ks = torch.empty(max_rows, **i32)
            if not self._is_qsa and self._is_bf16:
                self._prune16_k64_ks = torch.empty(max_rows, **i32)
                self._prune24_k64_ks = torch.empty(max_rows, **i32)
            self._flag = torch.zeros(1, **i32)
            if not self._is_qsa:
                self._seg_flag = torch.zeros(1, **i32)
            self._estimate = torch.zeros(1, dtype=torch.float32, device=dev)
            self._health = torch.zeros(HEALTH_WORDS, dtype=torch.int64, device=dev)
            self._zero_health = torch.zeros(HEALTH_WORDS, dtype=torch.int64, device=dev)
            self._call_health = torch.zeros(HEALTH_WORDS, dtype=torch.int64, device=dev)
            self._call_pruned = torch.zeros(1, **i32)
            self._bad_rows = torch.zeros(RECOVERY_ROWS, **i32)
            self._row_ids = torch.arange(max_rows, **i32)
            sample_padded = math.ceil(SAMPLE_LEN / 4) * 4
            sample_dtype = torch.bfloat16 if self.dtype == torch.bfloat16 else torch.uint8
            self._sample_kv = torch.empty((sample_padded, HEAD_DIM), dtype=sample_dtype, device=dev)
            self._sample_scales = torch.empty((sample_padded,), dtype=torch.float32, device=dev)
            self._scores = None if self.return_scores else torch.empty(max_rows, self.topk, dtype=torch.float32, device=dev)
            grow_recovery = True
        if grow_recovery:
            self._recovery = Recovery(max_rows, max_kv, self.topk, self.dtype, self._arena, num_heads=self.num_heads)
        self.max_rows, self.max_kv = max_rows, max_kv
        return self

    def _check(self, q, kv, weights, ks, ke, kv_scales):
        if q.dtype != self.dtype or kv.dtype != self.dtype:
            raise ValueError(f"q and kv must be {self.dtype}, got {q.dtype} and {kv.dtype}")
        if q.device != self.device:
            raise ValueError(f"q is on {q.device}, the selector on {self.device}")
        if (q.dim() != 3 or q.shape[1] != self.num_heads or q.shape[2] != HEAD_DIM
                or kv.dim() != 2 or kv.shape[1] != HEAD_DIM or self._arch not in (9, 10)):
            raise ValueError(f"unsupported operands: q {tuple(q.shape)} {q.dtype}, kv {tuple(kv.shape)} {kv.dtype} on "
                             f"SM{self._arch}0 (need [num_q, {self.num_heads}, 128] and [seq_len_kv, 128], SM90 or SM100)")
        num_q = q.shape[0]
        if weights is None:
            if not self._is_qsa:
                raise ValueError(f"weights=None is only supported for 4-head QSA, got num_heads={self.num_heads}")
        elif weights.shape != (num_q, self.num_heads) or weights.dtype != torch.float32:
            raise ValueError(f"weights must be float32 [{num_q}, {self.num_heads}], "
                             f"got {weights.dtype} {tuple(weights.shape)}")
        if ks.shape != (num_q,) or ke.shape != (num_q,):
            raise ValueError(f"ks and ke must be [{num_q}], got {tuple(ks.shape)} and {tuple(ke.shape)}")
        if not self._is_bf16:
            if kv_scales is None:
                if not self._is_qsa:
                    raise ValueError(f"32-head FP8 keys need float32 kv_scales of {kv.shape[0]} elements")
            elif kv_scales.numel() != kv.shape[0] or kv_scales.dtype != torch.float32:
                raise ValueError(f"FP8 kv_scales must be float32 of {kv.shape[0]} elements")
        elif kv_scales is not None:
            raise ValueError("BF16 keys take no kv_scales")

    @torch.no_grad()
    def run(self, q: torch.Tensor, kv: torch.Tensor, weights: Optional[torch.Tensor], ks: torch.Tensor,
            ke: torch.Tensor, kv_scales: Optional[torch.Tensor] = None,
            out: Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, None] = None
            ) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """(scores [num_q, topk] float32, indices [num_q, topk] int32) of q [num_q, num_heads, 128] against kv
        [seq_len_kv, 128] (FP8 with optional kv_scales for 4-head QSA, or BF16), weights [num_q, num_heads] float32
        (or None for unit-weight 4-head QSA) and row windows [ks, ke) with return_scores; else indices alone."""
        self._check(q, kv, weights, ks, ke, kv_scales)
        num_q, seq_len_kv = q.shape[0], kv.shape[0]
        topk = self.topk
        if out is None:
            scores = torch.empty(num_q, topk, dtype=torch.float32, device=q.device) if self.return_scores else None
            indices = torch.empty(num_q, topk, dtype=torch.int32, device=q.device)
        else:
            scores, indices = out if self.return_scores else (None, out)
        result = (scores, indices) if self.return_scores else indices
        if num_q == 0:
            return result
        if seq_len_kv == 0:
            indices.fill_(-1)
            if scores is not None:
                scores.fill_(float("-inf"))
            self.last_info = Info(torch.zeros(HEALTH_WORDS, dtype=torch.int64, device=q.device), False, None)
            return result
        rows = min(num_q, self.chunk_size)
        if rows > self.max_rows or seq_len_kv > self.max_kv:
            self.plan(rows, seq_len_kv, warmup=False)
        if not q.is_contiguous():
            q = q.contiguous()
        if not kv.is_contiguous():
            kv = kv.contiguous()
        if weights is not None and not weights.is_contiguous():
            weights = weights.contiguous()
        if ks.dtype != torch.int32 or not ks.is_contiguous():
            ks = ks.to(torch.int32).contiguous()
        if ke.dtype != torch.int32 or not ke.is_contiguous():
            ke = ke.to(torch.int32).contiguous()
        if kv_scales is not None and (kv_scales.dim() != 1 or not kv_scales.is_contiguous()):
            kv_scales = kv_scales.reshape(-1).contiguous()
        if num_q <= self.chunk_size:
            slice_scores = scores if self.return_scores else self._scores[:num_q]
            self.last_info = Info(*self._run_rows(q, kv, kv_scales, weights, ks, ke, slice_scores, indices))
            return result

        # Slices of chunk_size rows. Each slice's health is folded into the call's on the device (word H_CAND_MAX is
        # a maximum, the rest are counts), and the call pruned if any slice did.
        total, pruned_any = self._call_health, self._call_pruned
        total.zero_()
        pruned_any.zero_()
        estimate = None
        for a in range(0, num_q, self.chunk_size):
            b = min(num_q, a + self.chunk_size)
            slice_scores = scores[a:b] if self.return_scores else self._scores[:b - a]
            slice_weights = None if weights is None else weights[a:b]
            health, pruned, estimate = self._run_rows(q[a:b], kv, kv_scales, slice_weights, ks[a:b], ke[a:b],
                                                      slice_scores, indices[a:b])
            cand_max = torch.maximum(total[H_CAND_MAX:H_CAND_MAX + 1], health[H_CAND_MAX:H_CAND_MAX + 1])
            total.add_(health)
            total[H_CAND_MAX:H_CAND_MAX + 1].copy_(cand_max)
            if pruned is True:
                pruned_any.fill_(1)
            elif pruned is not False:
                torch.maximum(pruned_any, pruned, out=pruned_any)
        self.last_info = Info(total, pruned_any, estimate)
        return result

    def _run_rows(self, q, kv, kv_scales, weights, ks, ke, scores, indices):
        """One pass over at most chunk_size rows, writing their selection into scores and indices: (health, pruned,
        estimate) as Info takes them."""
        if torch.cuda.current_device() == self._dev_index and (self._is_qsa or self._arch != 9):
            return self._run_rows_inner(q, kv, kv_scales, weights, ks, ke, scores, indices)
        with torch.cuda.device(q.device), launch.sm90_q_scope(q):
            return self._run_rows_inner(q, kv, kv_scales, weights, ks, ke, scores, indices)

    def _run_rows_inner(self, q, kv, kv_scales, weights, ks, ke, scores, indices):
        num_q, seq_len_kv = q.shape[0], kv.shape[0]
        topk = self.topk
        bf16 = self._is_bf16
        cap = _call_candidate_cap(topk, num_q, seq_len_kv, self.num_heads)
        num_samples = sample_count(seq_len_kv, self.num_heads)
        width = ((num_samples + 3) // 4) * 4
        arena = self._arena
        health, bad_rows = self._health, self._bad_rows
        cand_cnt = self._cand_cnt[:num_q]
        mode = self.pruning
        if mode == "adaptive" and (self._is_qsa or not planner.adaptive_eligible(q, seq_len_kv)):
            mode = "off"
        # Short-KV direct dense path: avoid scoring a short KV window twice (sample + scan).
        if (mode == "off" and seq_len_kv <= min(DENSE_DIRECT_MAX_KEYS, 16 * topk)
                and seq_len_kv <= 2 * cap and num_q * seq_len_kv <= arena.numel()):
            dense = arena[: num_q * seq_len_kv].view(num_q, seq_len_kv)
            launch.scan_dense(q, kv, kv_scales, weights, ks, ke, dense, cand_cnt,
                              score_divisor=self.score_divisor)
            launch.select_dense(dense, ks, ke, self._row_ids[:num_q], scores, indices,
                                write_scores=self.return_scores)
            return self._zero_health, False, None

        # Short-row QSA direct dense + split select path: reuses existing arena & recovery staging buffers,
        # skipping sampling & recovery completely (<= 64 rows up to 256K blocks, or <= 256 rows up to 64K blocks).
        if mode == "off" and self._is_qsa and num_q * seq_len_kv <= arena.numel():
            dd_ok = (num_q <= RECOVERY_ROWS and seq_len_kv <= 262144) or (num_q <= 256 and seq_len_kv <= 65536)
            splits = min(self._recovery.max_splits, recovery_splits(seq_len_kv, self.num_heads))
            if dd_ok and (splits <= 1 or num_q * splits <= self._recovery.stage_scores.shape[0]):
                dense = arena[: num_q * seq_len_kv].view(num_q, seq_len_kv)
                launch.scan_dense(q, kv, kv_scales, weights, ks, ke, dense, cand_cnt,
                                  score_divisor=self.score_divisor)
                row_ids = self._row_ids[:num_q]
                if splits > 1:
                    stage = num_q * splits
                    st_s = self._recovery.stage_scores[:stage]
                    st_i = self._recovery.stage_indices[:stage]
                    launch.select_dense(dense, ks, ke, row_ids, st_s, st_i, splits, write_scores=True)
                    launch.select_staged(st_s, st_i, row_ids, scores, indices, write_scores=self.return_scores)
                else:
                    launch.select_dense(dense, ks, ke, row_ids, scores, indices, write_scores=self.return_scores)
                return self._zero_health, False, None

        sample = arena[: num_q * width].view(num_q, width)
        cand_val = arena[: num_q * cap].view(num_q, cap)
        cand_idx = arena[num_q * cap: 2 * num_q * cap].view(torch.int32).view(num_q, cap)
        origin, inv_delta = self._origin[:num_q], self._inv_delta[:num_q]
        th_bucket = self._th_bucket[:num_q]
        lo, hi = self._lo[:num_q], self._hi[:num_q]
        seed_topk = min(topk + SEED_MARGIN, cap)
        if self._is_qsa:
            slack, k_min = QSA_GATE_SLACK * topk, min(QSA_K_MIN, seed_topk)
        else:
            slack, k_min = (GATE_SLACK if bf16 else GATE_SLACK_FP8) * topk, min(K_MIN, seed_topk)
        pruned = False
        estimate = None

        launch.sample_scores(q, kv, kv_scales, weights, ks, ke, num_samples, sample, cand_cnt, lo, hi, health,
                             self._sample_kv, self._sample_scales, score_divisor=self.score_divisor)
        launch.seed_prep(sample, ks, ke, lo, hi, seed_topk, slack, k_min, origin, inv_delta,
                         th_bucket, cand_cnt)
        gate = (origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt)
        if mode == "off":
            launch.scan(q, kv, kv_scales, weights, ks, ke, *gate, score_divisor=self.score_divisor)
        elif mode == "always":
            q_prune, w_prune, allowance, knsc, _ = planner.plan_operands(q, weights, kv, kv_scales, ks, ke, origin,
                                                                         inv_delta, th_bucket)
            launch.prune_scan(q, q_prune, kv, kv_scales, knsc, weights, w_prune, allowance, ks, ke, *gate)
            pruned = True
        else:
            # The scan sees empty windows when the call prunes, the pruning kernels when it does not.
            scan_ks, prune_ks = self._scan_ks[:num_q], self._prune_ks[:num_q]
            three_way = planner.three_way_eligible(q, seq_len_kv)
            prune24_ks = self._prune24_ks[:num_q] if three_way else None
            use_k64 = three_way and planner.k64_eligible(q, seq_len_kv)
            p16_k64_ks = self._prune16_k64_ks[:num_q] if use_k64 else None
            p24_k64_ks = self._prune24_k64_ks[:num_q] if use_k64 else None
            plan = planner.adaptive_estimate(
                q, weights, kv, kv_scales, ks, ke, origin, inv_delta, th_bucket,
                self._flag, scan_ks, prune_ks, self._estimate, prune24_ks, use_eff_window=True,
                prune16_k64_ks=p16_k64_ks, prune24_k64_ks=p24_k64_ks, seg_flag=self._seg_flag,
                basis_scratch=(self._basis_scratch if use_k64 else None),
            )
            estimate = self._estimate
            launch.scan(q, kv, kv_scales, weights, scan_ks, ke, *gate)
            q_prune, w_prune, allowance, knsc, _ = planner.adaptive_finish(plan, kv, self._flag, self._seg_flag)
            q_seg, meta_seg, seg_count = plan.seg_operands(16, 128)
            if three_way:
                mask = launch.prune_mask(q_prune, kv, kv_scales, knsc, w_prune, allowance, prune_ks, ke,
                                         origin, inv_delta, th_bucket, flag=self._flag, expected_flag=1,
                                         q_seg=q_seg, meta_seg=meta_seg, seg_flag=self._seg_flag,
                                         seg_count=seg_count)
                q24, w24, _, _, _ = plan.operands(PRUNE_COLS_24)
                launch.prune_mask(q24, kv, kv_scales, knsc, w24, allowance, prune24_ks, ke,
                                  origin, inv_delta, th_bucket, mask=mask, flag=self._flag, expected_flag=2)
                if use_k64:
                    q16k, w16k, _, l_tail, kv_k64, _, tail_norm = plan.operands_k64(16)
                    q_seg_k64, meta_seg_k64, seg_count_k64 = plan.seg_operands(16, 64)
                    launch.prune_mask(q16k, kv_k64, None, knsc, w16k, allowance, p16_k64_ks, ke,
                                      origin, inv_delta, th_bucket, mask=mask, flag=self._flag, expected_flag=3,
                                      tail_norm=tail_norm, l_tail=l_tail,
                                      q_seg=q_seg_k64, meta_seg=meta_seg_k64, seg_flag=self._seg_flag,
                                      seg_count=seg_count_k64)
                    q24k, w24k, _, _, _, _, _ = plan.operands_k64(PRUNE_COLS_24)
                    launch.prune_mask(q24k, kv_k64, None, knsc, w24k, allowance, p24_k64_ks, ke,
                                      origin, inv_delta, th_bucket, mask=mask, flag=self._flag, expected_flag=4,
                                      tail_norm=tail_norm, l_tail=l_tail)
                launch.prune_refine(q, kv, kv_scales, knsc, weights, mask, prune_ks, ke, *gate,
                                    flag=self._flag, expected_flag=1, block_q=16)
                launch.prune_refine(q, kv, kv_scales, knsc, weights, mask, prune24_ks, ke, *gate,
                                    flag=self._flag, expected_flag=2, block_q=8)
                if use_k64:
                    launch.prune_refine(q, kv, kv_scales, knsc, weights, mask, p16_k64_ks, ke, *gate,
                                        flag=self._flag, expected_flag=3, block_q=16)
                    launch.prune_refine(q, kv, kv_scales, knsc, weights, mask, p24_k64_ks, ke, *gate,
                                        flag=self._flag, expected_flag=4, block_q=8)
            else:
                launch.prune_scan(q, q_prune, kv, kv_scales, knsc, weights, w_prune, allowance, prune_ks, ke, *gate,
                                  flag=self._flag, expected_flag=1,
                                  q_seg=q_seg, meta_seg=meta_seg, seg_flag=self._seg_flag,
                                  seg_count=seg_count)
            pruned = self._flag
        launch.select(cand_val, cand_idx, cand_cnt, ks, ke, scores, indices, health, bad_rows,
                      write_scores=self.return_scores, gate=(origin, inv_delta, th_bucket))
        self._recovery.run(q, kv, kv_scales, weights, ks, ke, health, bad_rows, scores, indices,
                           score_divisor=self.score_divisor)
        return health, pruned, estimate


_SELECTORS: dict = {}


def select(q: torch.Tensor, kv: torch.Tensor, weights: Optional[torch.Tensor], ks: torch.Tensor, ke: torch.Tensor,
           kv_scales: Optional[torch.Tensor] = None, topk: int = 2048, pruning: Optional[str] = None,
           out: Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor, None] = None, chunk_size: Optional[int] = None,
           return_scores: bool = False, score_divisor: float = 1.0) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Selector(...).run(...) with a selector kept per (device, dtype, num_heads, topk, pruning, chunk_size,
    return_scores, score_divisor), its workspace grown to the largest call seen."""
    num_heads = q.shape[1] if q.dim() == 3 else NUM_HEADS
    key = (q.device, q.dtype, num_heads, topk, pruning, chunk_size, return_scores, float(score_divisor))
    selector = _SELECTORS.get(key)
    if selector is None:
        selector = _SELECTORS[key] = Selector(topk, num_heads=num_heads, dtype=q.dtype, device=q.device,
                                              pruning=pruning, chunk_size=chunk_size, return_scores=return_scores,
                                              score_divisor=score_divisor)
    return selector.run(q, kv, weights, ks, ke, kv_scales, out)
