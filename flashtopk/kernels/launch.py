# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Host side of the CuTe DSL kernels: their KV-split rules and one compiled kernel per variant, called through TVM FFI
with the torch tensors themselves.

  * scan: every key of a row's window scored, the ones past the row's gate appended to its candidates;
  * scan_dense: every score of a row's window written at its key (the shared sample, recovery);
  * prune_scan: the score upper bound's mask, then the refine of the keys it keeps (the scan's candidates);

on SM100 (scan_sm100.py, qsa_scan_sm100.py, prune_sm100.py, refine_sm100.py) or SM90 (the _sm90 files). Lengths are
symbolic, so a variant compiles once per process.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import math
import os
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32

from .common import (
    BLOCK_KV,
    HEAD_DIM,
    HEAD_DIM_K64,
    NEXT_N,
    NUM_HEADS,
    PRUNE_BLOCK_Q,
    PRUNE_COLS,
    PRUNE_COLS_24,
    QSA_BLOCK_Q,
    QSA_HEADS,
    REFINE_BLOCK_Q,
    SEG_COUNT,
    SEG_COUNT_LONG,
    prune_block_q,
)
from .plan_cute import COV_SPLIT_K, BasisCov64, BasisStiefel64
from .plan_k128_sm100 import PlanK128Sm100
from .plan_k64_sm100 import PlanK64Sm100
from .plan_sm100 import ROWS as PLAN_ACTIVITY_ROWS, PlanHeadActivity
from .prologue import EST_WORDS, PLAN_SAMPLES, Decide, DecideK64, SampleGather, SmemCholSolve64
from .prune_sm100 import PruneSm100
from .prune_sm90 import PruneSm90
from .qsa_scan_sm100 import QsaScanSm100
from .qsa_scan_sm90 import QsaScanSm90
from .refine_sm100 import RefineSm100
from .refine_sm100 import max_blocks as refine_max_blocks
from .refine_sm90 import MAX_BLOCKS as REFINE_SM90_MAX_BLOCKS
from .refine_sm90 import RefineSm90
from .scan_sm100 import ScanSm100
from .scan_sm90 import ScanSm90
from .seed_prep import SeedPrep
from .selection import CANDIDATES, DENSE, HEALTH_WORDS, RECOVERY_ROWS, STAGED, Select
from .triage import Triage


def make_fake_tensor(dtype, shape, divisibility=1, leading_dim=-1):
    """A compile-time tensor with symbolic strides (but a unit stride on `leading_dim`), aligned to `divisibility`
    elements."""
    if leading_dim < 0:
        leading_dim = len(shape) + leading_dim
    stride = tuple(cute.sym_int64(divisibility=divisibility) if i != leading_dim else 1 for i in range(len(shape)))
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=divisibility * dtype.width // 8)


def _stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


@functools.cache
def _compile_plan_activity(bf16: bool, estimate: bool, seg_count: int = 0):
    rows, heads, seg_cols = cute.sym_int(), cute.sym_int(), cute.sym_int()
    elem = _elem(bf16)
    mask_cols = seg_count if seg_count > 0 else seg_cols
    return cute.compile(
        PlanHeadActivity(bf16, estimate, seg_count=seg_count),
        make_fake_tensor(elem, (heads, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (PLAN_SAMPLES, HEAD_DIM), divisibility=16),
        make_fake_tensor(Int32, (PLAN_SAMPLES,)),
        make_fake_tensor(Int32, (rows,)),
        make_fake_tensor(Int32, (rows,)),
        make_fake_tensor(Float32, (rows, NUM_HEADS), divisibility=4),
        make_fake_tensor(Int32, (rows, mask_cols), divisibility=4),
        make_fake_tensor(Int32, (1,)),
        make_fake_tensor(Int32, (1,)),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _stream(),
        options="--enable-tvm-ffi",
    )


def plan_head_activity(q, keys, cols, ks, ke, rates, seg_masks, flag, num_rows, stride, estimate, skip_est, bf16, *,
                       seg_count: int = 0, seg_flag=None, seg_mode: int = 0):
    # Persistent grid capped at sm_count (148 CTAs on B200) so each CTA TMA-loads the 256 sample keys once
    # and loops across 8-row query groups; empirically cuts 32K-row latency -24%..-29% vs non-persistent
    # groups=4096 CTAs when paired with Q_STAGES=2 (B200 Exp 3D: BF16 0.2249->0.1604 ms, FP8 0.2074->0.1569 ms).
    groups = (num_rows + PLAN_ACTIVITY_ROWS - 1) // PLAN_ACTIVITY_ROWS
    num_ctas = min(groups, sm_count(q.device.index))
    sf = _zero_flag(q.device.index) if seg_flag is None else seg_flag
    _compile_plan_activity(bf16, estimate, seg_count)(
        as_operand(q).contiguous().view(-1, HEAD_DIM), as_operand(keys), cols, ks, ke, rates, seg_masks,
        ks[:1] if flag is None else flag, sf, q.shape[0], groups, num_ctas, stride, int(skip_est),
        int(flag is not None), seg_mode,
    )


def scan_kv_splits(num_q: int, seq_len_kv: int, sm_count: int, next_n: int = NEXT_N,
                   block_kv: int = BLOCK_KV) -> int:
    """One split once the query tiles alone fill the GPU, else the fewest splits whose CTAs fill their last wave best
    (within 5%), up to eight waves, never fewer than four KV blocks per split."""
    total_kv_blocks = math.ceil(seq_len_kv / block_kv)
    num_q_blocks = math.ceil(num_q / next_n)
    if num_q_blocks >= sm_count:
        return 1
    max_useful = max(1, (total_kv_blocks + 3) // 4)
    best_splits, best = 1, 0.0
    s = 1
    while s <= max_useful and (s == 1 or num_q_blocks * s <= 8 * sm_count):
        ctas = num_q_blocks * s
        eff = ctas / (math.ceil(ctas / sm_count) * sm_count)
        if eff > best + 0.05:
            best, best_splits = eff, s
        s += 1
    return best_splits


def pick_scan_schedule(num_q: int, seq_len_kv: int, sm_count: int, next_n: int = NEXT_N) -> Tuple[int, int, int]:
    """Return ``(num_splits, full_tiles, tail_chunks)`` for SM100 scans.

    When query tiles exceed one wave and leave a partial tail wave, keep full waves single-split
    (SMEM/register cursor, zero global atomics) and split only the tail tiles across KV in ``tail_chunks``
    pieces so the last wave fills the GPU. Otherwise fall back to uniform ``scan_kv_splits``.
    """
    num_tiles = math.ceil(num_q / next_n)
    if num_tiles < sm_count:
        return scan_kv_splits(num_q, seq_len_kv, sm_count, next_n=next_n), num_tiles, 1
    full_waves = num_tiles // sm_count
    tail = num_tiles % sm_count
    total_kv_blocks = math.ceil(seq_len_kv / BLOCK_KV)
    if tail == 0 or total_kv_blocks < 16:
        return 1, num_tiles, 1
    unit_overhead = 2.0 / total_kv_blocks

    def cost(c: int) -> float:
        if c == 1:
            return float(full_waves + 1)
        tail_waves = math.ceil(tail * c / sm_count)
        return full_waves + tail_waves / c + tail_waves * unit_overhead

    candidates = [1]
    for c in (2, 3, 4, 5, 6, 8):
        if total_kv_blocks // c >= 8:
            candidates.append(c)
    best_c = min(candidates, key=cost)
    if best_c == 1 or cost(best_c) > cost(1) - 0.03:
        return 1, num_tiles, 1
    return 1, full_waves * sm_count, best_c


def prune_kv_splits(num_q: int, seq_len_kv: int, block_q: int, min_splits: int, sm_count: int) -> int:
    """The fewest KV splits whose CTAs fill their last wave best (within 5%), up to eight waves and at least 256 KV
    blocks a split, and at least min_splits; unlike the scan's rule it also splits once the tiles alone fill the GPU."""
    total_kv_blocks = math.ceil(seq_len_kv / BLOCK_KV)
    num_q_blocks = math.ceil(num_q / block_q)
    best_splits, best = 1, 0.0
    s = 1
    while s <= max(1, total_kv_blocks // 256) and (s == 1 or num_q_blocks * s <= 8 * sm_count):
        ctas = num_q_blocks * s
        eff = ctas / (math.ceil(ctas / sm_count) * sm_count)
        if eff > best + 0.05:
            best, best_splits = eff, s
        s += 1
    return max(best_splits, min_splits)


@functools.cache
def sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.cache
def arch_of(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


def arch(t: torch.Tensor) -> int:
    return arch_of(t.device.index)


@functools.cache
def _ones(device_index: int, n: int) -> torch.Tensor:
    return torch.ones(n, dtype=torch.float32, device=torch.device("cuda", device_index))


@functools.cache
def _dummy_qsa_weights(device_index: int) -> torch.Tensor:
    return torch.ones((1, QSA_HEADS), dtype=torch.float32, device=torch.device("cuda", device_index))


def unit_scales(kv: torch.Tensor) -> torch.Tensor:
    """Unit scales (1.0) cached per device and grown in powers of two."""
    n = max(4096, 1 << (kv.shape[0] - 1).bit_length())
    return _ones(kv.device.index, n)


def padded_scales(kv_scales: torch.Tensor) -> torch.Tensor:
    """FP8 kv scales as the kernels' TMA reads them: a multiple of 4 floats (the tail is read, never used)."""
    scales = kv_scales.reshape(-1)
    if scales.numel() % 4:
        scales = torch.nn.functional.pad(scales, (0, 4 - scales.numel() % 4))
    return scales


def as_operand(x: torch.Tensor) -> torch.Tensor:
    """FP8 operands go to the kernels as their bytes."""
    return x if x.dtype == torch.bfloat16 else x.view(torch.uint8)


def _elem(bf16: bool):
    return cutlass.BFloat16 if bf16 else cutlass.Uint8


def pick_qsa_sm100_block_q(num_q: int, bf16: bool, dense: bool) -> int:
    """Return ``block_q`` in {32, 64} for QsaScanSm100."""
    env_bq = os.environ.get("FLASHTOPK_QSA_BLOCK_Q")
    if env_bq:
        return int(env_bq)
    if (dense and num_q <= 64) or (not dense and num_q <= 64):
        return 32
    if not dense and 2048 < num_q <= 4096:
        return 32
    return QSA_BLOCK_Q


def qsa_scan_schedule(num_q: int, seq_len_kv: int, sm_count: int, next_n: int) -> Tuple[int, int, int]:
    """Schedule QSA CTAs to saturate one full GPU wave without tail-wave quantization."""
    num_tiles = math.ceil(num_q / next_n)
    if int(0.68 * sm_count) <= num_tiles <= sm_count:
        return 1, num_tiles, 1
    if num_tiles < sm_count:
        max_useful = max(1, (math.ceil(seq_len_kv / BLOCK_KV) + 3) // 4)
        splits = min(max_useful, max(1, sm_count // num_tiles))
        return splits, num_tiles, 1
    return pick_scan_schedule(num_q, seq_len_kv, sm_count, next_n=next_n)


def pick_qsa_sm90_config(num_q: int, seq_len_kv: int, bf16: bool, dense: bool, device_index: int) -> int:
    """Return ``block_q`` in {32, 64, 128} for QsaScanSm90 (adapts to H20 vs H800/H100)."""
    env_bq = os.environ.get("FLASHTOPK_QSA_BLOCK_Q")
    if env_bq:
        return int(env_bq)
    if dense and num_q <= 64:
        return 32
    if sm_count(device_index) <= 84 and num_q <= 4096:
        return 32
    if num_q >= 16384 and not bf16:
        return 128
    return QSA_BLOCK_Q


# ----------------------------------------------------------------------------------------------------------------
# SM100
# ----------------------------------------------------------------------------------------------------------------


@functools.cache
def _compile_scan_sm100(single_split: bool, bf16: bool, dense: bool):
    num_q, num_q_heads, seq_len_kv, num_scales, cand_cap = (cute.sym_int() for _ in range(5))
    elem = _elem(bf16)
    return cute.compile(
        ScanSm100(single_split=single_split, bf16=bf16, dense=dense),
        make_fake_tensor(elem, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (num_q_heads, HEAD_DIM, 1), divisibility=16, leading_dim=1),
        make_fake_tensor(Float32, (num_q, NUM_HEADS), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def _scan_sm100(q, kv, kv_scales, weights, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt,
                dense: bool, q_operand=None):
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    num_splits, full_tiles, tail_chunks = pick_scan_schedule(num_q, seq_len_kv, sm_count(q.device.index))
    bf16 = q.dtype == torch.bfloat16
    scales = unit_scales(kv) if bf16 else padded_scales(kv_scales)
    single_split = num_splits == 1 and tail_chunks == 1 and not dense
    _compile_scan_sm100(single_split, bf16, dense)(
        as_operand(kv), as_operand(q).view(num_q * NUM_HEADS, HEAD_DIM, 1), weights, scales, ks, ke, origin,
        inv_delta, th_bucket, cand_val, cand_idx, cand_cnt, num_q, seq_len_kv, num_splits, full_tiles, tail_chunks,
    )


@functools.cache
def _compile_qsa_scan_sm100(block_q: int, split_mode: int, bf16: bool, has_scales: bool, dense: bool,
                            has_weights: bool, has_divisor: bool):
    num_q, num_q_heads, w_rows, seq_len_kv, num_scales, cand_cap = (cute.sym_int() for _ in range(6))
    elem = _elem(bf16)
    return cute.compile(
        QsaScanSm100(
            block_q=block_q, split_mode=split_mode, bf16=bf16, has_scales=has_scales, dense=dense,
            has_weights=has_weights, has_divisor=has_divisor,
        ),
        make_fake_tensor(elem, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (num_q_heads, HEAD_DIM, 1), divisibility=16, leading_dim=1),
        make_fake_tensor(Float32, (w_rows, QSA_HEADS), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(1.0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def _qsa_scan_sm100(q, kv, kv_scales, weights, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt,
                    dense: bool, score_divisor: float = 1.0):
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    bf16 = q.dtype == torch.bfloat16
    has_scales = (not bf16) and (kv_scales is not None)
    has_weights = weights is not None
    has_divisor = score_divisor != 1.0
    block_q = pick_qsa_sm100_block_q(num_q, bf16, dense)
    num_splits, full_tiles, tail_chunks = qsa_scan_schedule(num_q, seq_len_kv, sm_count(q.device.index), next_n=block_q)
    split_mode = 1 if dense else (0 if (num_splits == 1 and tail_chunks == 1) else (1 if tail_chunks == 1 else 2))
    scales = padded_scales(kv_scales) if has_scales else _ones(q.device.index, 4)
    w_arg = weights if has_weights else _dummy_qsa_weights(q.device.index)
    _compile_qsa_scan_sm100(block_q, split_mode, bf16, has_scales, dense, has_weights, has_divisor)(
        as_operand(kv), as_operand(q).view(num_q * QSA_HEADS, HEAD_DIM, 1), w_arg, scales, ks, ke, origin,
        inv_delta, th_bucket, cand_val, cand_idx, cand_cnt, num_q, seq_len_kv, num_splits, full_tiles, tail_chunks,
        1.0 / score_divisor,
    )


@functools.cache
def _zero_flag_cached(device_index: int) -> torch.Tensor:
    return torch.zeros(1, dtype=torch.int32, device=torch.device("cuda", device_index))


def _zero_flag(device_index: int) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return torch.zeros(1, dtype=torch.int32, device=torch.device("cuda", device_index))
    return _zero_flag_cached(device_index)


@functools.cache
def _dummy_meta_seg_cached(device_index: int) -> torch.Tensor:
    return torch.zeros((1, 4), dtype=torch.float32, device=torch.device("cuda", device_index))


def _dummy_meta_seg(device_index: int) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return torch.zeros((1, 4), dtype=torch.float32, device=torch.device("cuda", device_index))
    return _dummy_meta_seg_cached(device_index)


@functools.cache
def _compile_prune_sm100(bf16: bool, cols: int, head_dim: int, seg_count: int):
    num_q, pair_heads, seq_len_kv, num_scales, num_words, q_seg_rows, meta_seg_rows = (
        cute.sym_int() for _ in range(7)
    )
    elem = _elem(bf16)
    w_cols = cols if bf16 else cols + 4
    return cute.compile(
        PruneSm100(bf16=bf16, cols=cols, head_dim=head_dim, seg_count=seg_count),
        make_fake_tensor(elem, (seq_len_kv, head_dim), divisibility=16),
        make_fake_tensor(elem, (pair_heads, head_dim, 1), divisibility=16, leading_dim=1),
        make_fake_tensor(Float32, (num_q, w_cols), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_words,)),
        make_fake_tensor(Int32, (1,)),
        make_fake_tensor(elem, (q_seg_rows, head_dim), divisibility=16),
        make_fake_tensor(Float32, (meta_seg_rows, 4), divisibility=4),
        make_fake_tensor(Int32, (1,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_refine_sm100(bf16: bool, block_q: int = REFINE_BLOCK_Q):
    num_q, num_q_heads, seq_len_kv, num_scales, num_words, cand_cap = (cute.sym_int() for _ in range(6))
    elem = _elem(bf16)
    return cute.compile(
        RefineSm100(bf16=bf16, block_q=block_q),
        make_fake_tensor(elem, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (num_q_heads, HEAD_DIM, 1), divisibility=16, leading_dim=1),
        make_fake_tensor(Float32, (num_q, NUM_HEADS), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Int32, (num_words,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (1,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def _pruning_scales(kv, kv_scales, knsc):
    return unit_scales(kv)[: knsc.numel()] if kv_scales is None else padded_scales(kv_scales)


def _prune_cols(w_prune: torch.Tensor, bf16: bool = True) -> int:
    """Logical pruning column width (16 or 24) from w_prune's width and operand dtype."""
    w = w_prune.shape[1]
    if bf16:
        return PRUNE_COLS if w <= PRUNE_COLS else PRUNE_COLS_24
    return PRUNE_COLS if w <= PRUNE_COLS + 4 else PRUNE_COLS_24


def _mask_sm100(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket, mask,
                flag=None, expected_flag: int = 0, tail_norm=None, l_tail=None,
                q_seg=None, meta_seg=None, seg_flag=None, seg_count: int = 0):
    num_q, seq_len_kv = ks.shape[0], kv.shape[0]
    head_dim = kv.shape[1]
    bf16 = kv_scales is None
    cols = _prune_cols(w_prune, bf16=bf16)
    block_q = prune_block_q(cols, bf16=bf16, head_dim=head_dim)
    flag_t = ks[:1] if flag is None else flag
    props = torch.cuda.get_device_properties(kv.device)
    cache_bytes = getattr(props, "L2_cache_size", 0)
    bytes_per_split = cache_bytes * 3 // 4
    key_bytes = kv.numel() * kv.element_size() + 8 * seq_len_kv
    min_splits = max(1, math.ceil(key_bytes / bytes_per_split)) if bytes_per_split else 1
    num_splits = prune_kv_splits(num_q, seq_len_kv, block_q, min_splits, props.multi_processor_count)
    scales_arg = tail_norm.reshape(-1) if (bf16 and tail_norm is not None) else _pruning_scales(kv, kv_scales, knsc)
    l_tail_arg = allowance if l_tail is None else l_tail
    use_seg_args = (
        cols == PRUNE_COLS and seg_count > 0 and q_seg is not None and meta_seg is not None
        and seg_flag is not None
    )
    q_seg_arg = as_operand(q_seg).view(-1, head_dim) if use_seg_args else as_operand(q_prune).view(-1, head_dim)
    meta_seg_arg = meta_seg if use_seg_args else _dummy_meta_seg(kv.device.index)
    seg_flag_arg = seg_flag if use_seg_args else _zero_flag(kv.device.index)
    seg_enable_arg = 1 if use_seg_args else 0
    args = (
        as_operand(kv), as_operand(q_prune).view(-1, head_dim, 1), w_prune, scales_arg,
        knsc.reshape(-1), ks, ke, origin, inv_delta, th_bucket, allowance, l_tail_arg, mask.view(-1), flag_t,
        q_seg_arg, meta_seg_arg, seg_flag_arg,
        num_q, seq_len_kv, mask.shape[1], num_splits, expected_flag, seg_enable_arg,
    )
    _compile_prune_sm100(bf16, cols, head_dim, 0)(*args)
    if use_seg_args:
        _compile_prune_sm100(bf16, cols, head_dim, seg_count)(*args)


def _refine_sm100(q, kv, kv_scales, knsc, weights, mask, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx,
                  cand_cnt, flag=None, expected_flag: int = 0, block_q: int = REFINE_BLOCK_Q):
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    bf16 = kv_scales is None
    mask_blocks = mask.shape[1]
    bq = PRUNE_BLOCK_Q if (bf16 and block_q == PRUNE_BLOCK_Q and seq_len_kv >= 256 * 1024) else REFINE_BLOCK_Q
    min_splits = math.ceil(mask_blocks / refine_max_blocks(bf16, bq))
    flag_t = ks[:1] if flag is None else flag
    _compile_refine_sm100(bf16, bq)(
        as_operand(kv), as_operand(q).view(num_q * NUM_HEADS, HEAD_DIM, 1), weights,
        _pruning_scales(kv, kv_scales, knsc), mask.view(-1), ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx,
        cand_cnt, flag_t, num_q, seq_len_kv, mask_blocks,
        prune_kv_splits(num_q, seq_len_kv, bq, min_splits, sm_count(q.device.index)), expected_flag,
    )


# ----------------------------------------------------------------------------------------------------------------
# SM90
# ----------------------------------------------------------------------------------------------------------------


@functools.cache
def _compile_scan_sm90(bf16: bool, single_split: bool, dense: bool):
    num_q, num_q_heads, seq_len_kv, num_scales, cand_cap = (cute.sym_int() for _ in range(5))
    elem = _elem(bf16)
    return cute.compile(
        ScanSm90(bf16=bf16, single_split=single_split, dense=dense),
        make_fake_tensor(elem, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (num_q_heads, HEAD_DIM, 1), divisibility=16, leading_dim=1),
        make_fake_tensor(Float32, (num_q, NUM_HEADS), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q,)),
        Int32(0),
        Int32(0),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def _scan_sm90(q, kv, kv_scales, weights, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt,
               dense: bool, q_operand=None):
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    num_splits = scan_kv_splits(num_q, seq_len_kv, sm_count(q.device.index))
    bf16 = q.dtype == torch.bfloat16
    scales = unit_scales(kv) if bf16 else padded_scales(kv_scales)
    _compile_scan_sm90(bf16, num_splits == 1 and not dense, dense)(
        as_operand(kv), q_operand_sm90(q) if q_operand is None else q_operand, weights, scales, ks, ke, origin,
        inv_delta, th_bucket, cand_val, cand_idx, cand_cnt, num_q, seq_len_kv, num_splits,
    )


@functools.cache
def _compile_qsa_scan_sm90(block_q: int, single_split: bool, bf16: bool, has_scales: bool, dense: bool,
                           has_weights: bool, has_divisor: bool):
    num_q, num_q_heads, w_rows, seq_len_kv, num_scales, cand_cap = (cute.sym_int() for _ in range(6))
    elem = _elem(bf16)
    return cute.compile(
        QsaScanSm90(
            block_q=block_q, single_split=single_split, bf16=bf16, has_scales=has_scales, dense=dense,
            has_weights=has_weights, has_divisor=has_divisor,
        ),
        make_fake_tensor(elem, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (num_q_heads, HEAD_DIM, 1), divisibility=16, leading_dim=1),
        make_fake_tensor(Float32, (w_rows, QSA_HEADS), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(1.0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def _qsa_scan_sm90(q, kv, kv_scales, weights, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt,
                   dense: bool, score_divisor: float = 1.0):
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    bf16 = q.dtype == torch.bfloat16
    has_scales = (not bf16) and (kv_scales is not None)
    has_weights = weights is not None
    has_divisor = score_divisor != 1.0
    block_q = pick_qsa_sm90_config(num_q, seq_len_kv, bf16, dense, q.device.index)
    num_splits = scan_kv_splits(num_q, seq_len_kv, sm_count(q.device.index), next_n=block_q, block_kv=64)
    single_split = num_splits == 1 and not dense
    scales = padded_scales(kv_scales) if has_scales else _ones(q.device.index, 4)
    w_arg = weights if has_weights else _dummy_qsa_weights(q.device.index)
    _compile_qsa_scan_sm90(block_q, single_split, bf16, has_scales, dense, has_weights, has_divisor)(
        as_operand(kv), as_operand(q).view(num_q * QSA_HEADS, HEAD_DIM, 1), w_arg, scales, ks, ke, origin,
        inv_delta, th_bucket, cand_val, cand_idx, cand_cnt, num_q, seq_len_kv, num_splits, 1.0 / score_divisor,
    )


@functools.cache
def _compile_prune_sm90(bf16: bool):
    num_q, pair_heads, seq_len_kv, num_scales, num_words = (cute.sym_int() for _ in range(5))
    elem = _elem(bf16)
    return cute.compile(
        PruneSm90(bf16=bf16),
        make_fake_tensor(elem, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (pair_heads, HEAD_DIM, 1), divisibility=16, leading_dim=1),
        make_fake_tensor(Float32, (num_q, PRUNE_COLS), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_words,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_refine_sm90(bf16: bool, single_split: bool):
    num_q, num_q_heads, seq_len_kv, num_scales, num_words, cand_cap = (cute.sym_int() for _ in range(6))
    elem = _elem(bf16)
    return cute.compile(
        RefineSm90(bf16=bf16, single_split=single_split),
        make_fake_tensor(elem, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (num_q_heads, HEAD_DIM, 1), divisibility=16, leading_dim=1),
        make_fake_tensor(Float32, (num_q, NUM_HEADS), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Int32, (num_words,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q, cand_cap)),
        make_fake_tensor(Int32, (num_q,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def _mask_sm90(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket, mask,
               flag=None, expected_flag: int = 0):
    num_q, seq_len_kv = ks.shape[0], kv.shape[0]
    _compile_prune_sm90(kv_scales is None)(
        as_operand(kv), as_operand(q_prune).view(-1, HEAD_DIM, 1), w_prune, _pruning_scales(kv, kv_scales, knsc),
        knsc.reshape(-1), ks, ke, origin, inv_delta, th_bucket, allowance, mask.view(-1), num_q, seq_len_kv,
        mask.shape[1], prune_kv_splits(num_q, seq_len_kv, PRUNE_BLOCK_Q, 1, sm_count(kv.device.index)),
    )


def _refine_sm90(q, kv, kv_scales, knsc, weights, mask, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx,
                 cand_cnt, flag=None, expected_flag: int = 0):
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    mask_blocks = mask.shape[1]
    min_splits = math.ceil(mask_blocks / REFINE_SM90_MAX_BLOCKS)
    splits = prune_kv_splits(num_q, seq_len_kv, REFINE_BLOCK_Q, min_splits, sm_count(q.device.index))
    _compile_refine_sm90(kv_scales is None, splits == 1)(
        as_operand(kv), q_operand_sm90(q), weights, _pruning_scales(kv, kv_scales, knsc), mask.view(-1), ks, ke,
        origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt, num_q, seq_len_kv, mask_blocks, splits,
    )


_Q_SCOPE: contextvars.ContextVar = contextvars.ContextVar("flashtopk_sm90_q_scope", default=None)


@contextlib.contextmanager
def sm90_q_scope(q: torch.Tensor):
    """Within one selection call: the SM90 32-head kernels share one Q operand; 4-head QSA reads native Q (no-op)."""
    if q.dim() == 3 and q.shape[1] == QSA_HEADS:
        yield
        return
    token = _Q_SCOPE.set([q, None])
    try:
        yield
    finally:
        _Q_SCOPE.reset(token)


def q_operand_sm90(q: torch.Tensor) -> torch.Tensor:
    scope = _Q_SCOPE.get()
    if scope is None or scope[0] is not q:
        return _q_operand_sm90(q)
    if scope[1] is None:
        scope[1] = _q_operand_sm90(q)
    return scope[1]


def _q_operand_sm90(q: torch.Tensor) -> torch.Tensor:
    num_q = q.shape[0]
    tiles = math.ceil(num_q / NEXT_N)
    qq = as_operand(q)
    if tiles * NEXT_N != num_q:
        qq = torch.nn.functional.pad(qq, (0, 0, 0, 0, 0, tiles * NEXT_N - num_q))
    return _permute_rows(qq, (tiles, 4, 2, 16, 2))


def _permute_rows(x: torch.Tensor, shape) -> torch.Tensor:
    words = x.contiguous().view(torch.int64)
    moved = words.view(*shape, words.shape[-1]).permute(0, 2, 3, 1, 4, 5).reshape(-1, words.shape[-1])
    return moved.view(x.dtype).view(-1, HEAD_DIM, 1)


# ----------------------------------------------------------------------------------------------------------------
# Either architecture
# ----------------------------------------------------------------------------------------------------------------


def scan(q, kv, kv_scales, weights, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt,
         score_divisor: float = 1.0) -> None:
    """Append every key of row r's window [ks[r], ke[r]) whose score passes the row's raw gate to its candidates."""
    if q.shape[1] == QSA_HEADS:
        run = _qsa_scan_sm90 if arch(q) == 9 else _qsa_scan_sm100
        run(q, kv, kv_scales, weights, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt,
            dense=False, score_divisor=score_divisor)
    else:
        run = _scan_sm90 if arch(q) == 9 else _scan_sm100
        run(q, kv, kv_scales, weights, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt, dense=False)


def scan_dense(q, kv, kv_scales, weights, ks, ke, out: torch.Tensor, scratch: torch.Tensor,
               q_operand: Optional[torch.Tensor] = None, score_divisor: float = 1.0) -> None:
    """out[r, key] = row r's score of every key of its window [ks[r], ke[r]), in the scan's bits."""
    gate = scratch.view(torch.float32)
    bucket = scratch.view(torch.int32)
    if q.shape[1] == QSA_HEADS:
        run = _qsa_scan_sm90 if arch(q) == 9 else _qsa_scan_sm100
        run(q, kv, kv_scales, weights, ks, ke, gate, gate, bucket, out, out.view(torch.int32), bucket,
            dense=True, score_divisor=score_divisor)
    else:
        run = _scan_sm90 if arch(q) == 9 else _scan_sm100
        run(q, kv, kv_scales, weights, ks, ke, gate, gate, bucket, out, out.view(torch.int32), bucket, dense=True,
            q_operand=q_operand)


def prune_scan(q, q_prune, kv, kv_scales, knsc, weights, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket,
               cand_val, cand_idx, cand_cnt, flag=None, expected_flag: int = 0,
               q_seg=None, meta_seg=None, seg_flag=None, seg_count: int = 0) -> None:
    """Key pruning in place of the scan, the same candidates: the score upper bound's mask, then the refine, which
    appends the kept keys whose full score passes the row's raw gate (counts must start at zero). q_prune is the
    planner's operand, already in the pruning kernel's layout."""
    mask = prune_mask(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket,
                      flag=flag, expected_flag=expected_flag,
                      q_seg=q_seg, meta_seg=meta_seg, seg_flag=seg_flag, seg_count=seg_count)
    block_q = PRUNE_BLOCK_Q if _prune_cols(w_prune, bf16=kv_scales is None) == PRUNE_COLS else REFINE_BLOCK_Q
    prune_refine(q, kv, kv_scales, knsc, weights, mask, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx,
                 cand_cnt, flag=flag, expected_flag=expected_flag, block_q=block_q)


def mask_shape(num_q: int, seq_len_kv: int) -> Tuple[int, int, int]:
    return 2 * math.ceil(num_q / PRUNE_BLOCK_Q), math.ceil(seq_len_kv / BLOCK_KV), 4


def prune_mask(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket,
               mask: Optional[torch.Tensor] = None, flag=None, expected_flag: int = 0,
               tail_norm=None, l_tail=None,
               q_seg=None, meta_seg=None, seg_flag=None, seg_count: int = 0) -> torch.Tensor:
    """Pruning's first kernel: the mask (mask_shape) of the keys whose score upper bound passes some row's gate in
    each 8-row half."""
    if mask is None:
        mask = torch.empty(mask_shape(ks.shape[0], kv.shape[0]), dtype=torch.int32, device=kv.device)
    if arch(kv) == 9:
        _mask_sm90(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket, mask,
                   flag=flag, expected_flag=expected_flag)
    else:
        _mask_sm100(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket, mask,
                    flag=flag, expected_flag=expected_flag, tail_norm=tail_norm, l_tail=l_tail,
                    q_seg=q_seg, meta_seg=meta_seg, seg_flag=seg_flag, seg_count=seg_count)
    return mask


def prune_refine(q, kv, kv_scales, knsc, weights, mask, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx,
                 cand_cnt, flag=None, expected_flag: int = 0, block_q: int = REFINE_BLOCK_Q) -> None:
    if arch(q) == 9:
        _refine_sm90(q, kv, kv_scales, knsc, weights, mask, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx,
                     cand_cnt, flag=flag, expected_flag=expected_flag)
    else:
        _refine_sm100(q, kv, kv_scales, knsc, weights, mask, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx,
                      cand_cnt, flag=flag, expected_flag=expected_flag, block_q=block_q)


@functools.cache
def _compile_sample_gather(bf16: bool, has_scales: bool):
    num_q, seq_len_kv, num_scales, padded = (cute.sym_int() for _ in range(4))
    elem = _elem(bf16)
    return cute.compile(
        SampleGather(bf16=bf16, has_scales=has_scales),
        make_fake_tensor(elem, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(Float32, (num_scales,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(elem, (padded, HEAD_DIM), divisibility=16),
        make_fake_tensor(Float32, (padded,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(cutlass.Int64, (HEALTH_WORDS,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def sample_scores(q, kv, kv_scales, weights, ks, ke, num_samples: int, out: torch.Tensor, scratch: torch.Tensor,
                  lo: torch.Tensor, hi: torch.Tensor, health: torch.Tensor,
                  kv_buf: Optional[torch.Tensor] = None, scales_buf: Optional[torch.Tensor] = None,
                  score_divisor: float = 1.0) -> None:
    """Shared-sample gather + dense scan into `out[r, lo[r]:hi[r]]`."""
    seq_len_kv = kv.shape[0]
    bf16 = kv.dtype == torch.bfloat16
    has_scales = (not bf16) and (kv_scales is not None)
    padded = math.ceil(num_samples / 4) * 4
    if kv_buf is None:
        kv_buf = torch.empty((padded, HEAD_DIM), dtype=torch.bfloat16 if bf16 else torch.uint8, device=kv.device)
    if scales_buf is None:
        scales_buf = torch.empty((padded,), dtype=torch.float32, device=kv.device)
    scales_sample = scales_buf[:padded] if has_scales else None
    scales_in = kv_scales.reshape(-1) if has_scales else scales_buf[:1]
    _compile_sample_gather(bf16, has_scales)(
        as_operand(kv), scales_in, ks, ke, kv_buf[:padded], scales_buf[:padded], lo, hi, health,
        q.shape[0], seq_len_kv, num_samples, padded,
    )
    scan_dense(q, kv_buf[:num_samples].view(kv.dtype), scales_sample, weights, lo, hi, out, scratch,
               score_divisor=score_divisor)


@functools.cache
def _compile_decide(three_way: bool = False, use_eff_window: bool = False):
    num_q, est_rows = cute.sym_int(), cute.sym_int()
    vec = (num_q,)
    est_shape = (est_rows, EST_WORDS)
    return cute.compile(
        Decide(three_way=three_way, use_eff_window=use_eff_window),
        make_fake_tensor(Int32, est_shape),
        make_fake_tensor(Int32, est_shape),
        make_fake_tensor(Int32, est_shape),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, (1,)),
        make_fake_tensor(Int32, (1,)),
        make_fake_tensor(Float32, (1,)),
        Int32(0),
        Int32(0),
        Int32(0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        _stream(),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _estimate_scratch(device_index: int) -> torch.Tensor:
    return torch.empty(1, dtype=torch.float32, device=torch.device("cuda", device_index))


def decide(est16, est24, est16_seg, ks, ke, scan_ks, prune16_ks, prune24_ks, flag, seg_flag, seq_len_kv: int,
           p16: float, c16: float, b16: float, p24: float = 0.0, c24: float = 0.0, b24: float = 0.0,
           p16_seg: float = 0.0, c16_seg: float = 0.0, b16_seg: float = 0.0, estimate=None, *,
           three_way: bool = False, use_eff_window: bool = False, use_seg_eval: bool = False) -> None:
    """Adaptive pruning's choice on the device from estimate sample masks: flag[0] in {0: scan, 1: 16-col, 2: 24-col}
    and, when seg_flag is not None, seg_flag[0] in {0: global neg agg, 1: segmented PAA neg agg}."""
    if estimate is None:
        estimate = _estimate_scratch(ks.device.index)
    seg_eval_mode = 0 if seg_flag is None else (2 if use_seg_eval else 1)
    sf = _zero_flag(ks.device.index) if seg_flag is None else seg_flag
    _compile_decide(three_way, use_eff_window)(
        est16, est24, est16_seg, ks, ke, scan_ks, prune16_ks, prune24_ks, flag, sf, estimate,
        ks.shape[0], seq_len_kv, seg_eval_mode, p16, c16, b16, p24, c24, b24, p16_seg, c16_seg, b16_seg,
    )


@functools.cache
def _compile_smem_chol_solve64():
    return cute.compile(
        SmemCholSolve64(),
        make_fake_tensor(Float32, (64, 64), divisibility=4),
        make_fake_tensor(Float32, (64, 128), divisibility=4),
        make_fake_tensor(Float32, (64, 128), divisibility=4),
        make_fake_tensor(Int32, (1,)),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def smem_chol_solve64(g: torch.Tensor, y_t: torch.Tensor, q_t: torch.Tensor,
                      flag: Optional[torch.Tensor] = None) -> None:
    flag_t = _unused_health(g.device.index)[1][:1] if flag is None else flag
    _compile_smem_chol_solve64()(g, y_t, q_t, flag_t, int(flag is not None))


BASIS_SCRATCH_SHAPE = (2, COV_SPLIT_K, HEAD_DIM, HEAD_DIM)
BASIS_SCRATCH_BYTES = 2 * COV_SPLIT_K * HEAD_DIM * HEAD_DIM * 4


@functools.cache
def _compile_basis_cov64():
    num_q, seq_len_kv = cute.sym_int(), cute.sym_int()
    return cute.compile(
        BasisCov64(),
        make_fake_tensor(cutlass.BFloat16, (num_q, NUM_HEADS, HEAD_DIM), divisibility=16),
        make_fake_tensor(Float32, (num_q, NUM_HEADS), divisibility=4),
        make_fake_tensor(cutlass.BFloat16, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(Float32, (COV_SPLIT_K, HEAD_DIM, HEAD_DIM), divisibility=4),
        make_fake_tensor(Float32, (COV_SPLIT_K, HEAD_DIM, HEAD_DIM), divisibility=4),
        make_fake_tensor(Int32, (1,)),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _stream(),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_basis_stiefel64():
    return cute.compile(
        BasisStiefel64(),
        make_fake_tensor(Float32, (COV_SPLIT_K, HEAD_DIM, HEAD_DIM), divisibility=4),
        make_fake_tensor(Float32, (COV_SPLIT_K, HEAD_DIM, HEAD_DIM), divisibility=4),
        make_fake_tensor(Float32, (HEAD_DIM_K64, HEAD_DIM), divisibility=4),
        make_fake_tensor(Float32, (HEAD_DIM, HEAD_DIM_K64), divisibility=4),
        make_fake_tensor(cutlass.BFloat16, (HEAD_DIM, HEAD_DIM_K64), divisibility=8),
        make_fake_tensor(cutlass.BFloat16, (HEAD_DIM, HEAD_DIM_K64), divisibility=8),
        make_fake_tensor(Int32, (1,)),
        Int32(0), _stream(),
        options="--enable-tvm-ffi",
    )


def compute_basis_64_sm100(
    q: torch.Tensor, weights: torch.Tensor, kv: torch.Tensor, omega_t: torch.Tensor,
    r_out: torch.Tensor, r_hi: torch.Tensor, r_lo: torch.Tensor,
    flag: Optional[torch.Tensor] = None,
    basis_scratch: Optional[torch.Tensor] = None,
) -> None:
    """Flag-gated 2-kernel CuTe DSL Stiefel top-64 basis builder (BasisCov64 + BasisStiefel64).

    ``basis_scratch``, when supplied, is a caller-/call-owned float32 tensor of shape
    ``BASIS_SCRATCH_SHAPE`` (``(2, COV_SPLIT_K, 128, 128)``); otherwise a fresh per-call buffer is
    allocated on ``q.device`` so independent calls and CUDA Graphs never share writable covariance."""
    if basis_scratch is None:
        basis_scratch = torch.empty(BASIS_SCRATCH_SHAPE, dtype=torch.float32, device=q.device)
    elif (
        tuple(basis_scratch.shape) != BASIS_SCRATCH_SHAPE
        or basis_scratch.dtype != torch.float32
        or basis_scratch.device != q.device
        or not basis_scratch.is_contiguous()
    ):
        raise ValueError(
            f"basis_scratch must be contiguous float32 {BASIS_SCRATCH_SHAPE} on {q.device}, "
            f"got {basis_scratch.dtype} {tuple(basis_scratch.shape)} on {basis_scratch.device}"
        )
    sq_part, sk_part = basis_scratch[0], basis_scratch[1]
    flag_t = _zero_flag(q.device.index) if flag is None else flag
    gated = int(flag is not None)
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    step_q = max(1, num_q // 256)
    step_k = max(1, seq_len_kv // 4096)
    _compile_basis_cov64()(
        q.contiguous(), weights.contiguous(), kv.contiguous(),
        sq_part, sk_part, flag_t, num_q, seq_len_kv, step_q, step_k, gated,
    )
    _compile_basis_stiefel64()(sq_part, sk_part, omega_t, r_out, r_hi, r_lo, flag_t, gated)


@functools.cache
def _compile_plan_k128(bf16: bool, use_seg: bool, need_global_a: bool):
    num_q, qs_rows, ws_flat, seg_flat, qseg_rows, mseg_flat, est_rows = (cute.sym_int() for _ in range(7))
    elem = _elem(bf16)
    return cute.compile(
        PlanK128Sm100(bf16=bf16, need_estimate=False, use_seg=use_seg, need_global_a=need_global_a, warps_per_cta=4),
        make_fake_tensor(elem, (num_q, NUM_HEADS, HEAD_DIM), divisibility=16),
        make_fake_tensor(Float32, (num_q, NUM_HEADS), divisibility=4),
        make_fake_tensor(Float32, (num_q, NUM_HEADS), divisibility=4),
        make_fake_tensor(elem, (qs_rows, HEAD_DIM), divisibility=16),
        make_fake_tensor(Float32, (ws_flat,), divisibility=4),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (seg_flat,)),
        make_fake_tensor(elem, (qseg_rows, HEAD_DIM), divisibility=16),
        make_fake_tensor(Float32, (mseg_flat,), divisibility=4),
        make_fake_tensor(elem, (PLAN_SAMPLES, HEAD_DIM), divisibility=16),
        make_fake_tensor(Int32, (PLAN_SAMPLES,)),
        make_fake_tensor(Float32, (PLAN_SAMPLES,)),
        make_fake_tensor(Float32, (PLAN_SAMPLES,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (est_rows, EST_WORDS)),
        make_fake_tensor(Int32, (est_rows, EST_WORDS)),
        make_fake_tensor(Int32, (1,)),
        make_fake_tensor(Int32, (1,)),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        Float32(0.0), Int32(0), _stream(),
        options="--enable-tvm-ffi",
    )


def plan_k128_finish(
    q, weights, activity, q_view, w_view, allowance,
    seg_masks, q_seg, meta_seg,
    k_samples, cols, s_samples, knsc_samples,
    ks, ke, origin, inv_delta, th_bucket,
    est, est_seg, flag, seg_flag,
    *, num_q: int, padded: int, ncols: int, stride: int, sample_step: int,
    target_flag: int, skip_est: bool, write_plan: bool, seg_gate: int,
    use_activity: bool, use_seg: bool, need_global_a: bool, nseg: int,
    rounding: float, bf16: bool,
) -> None:
    """SM100 K=128 CuTe DSL finish planner (1 warp/row, 4 warps/CTA = 128 threads, zero spills).
    B200 verified resources (dyn SMEM + 1 KiB SM100 HW reserve):
      - BF16 glob/seg: REG=40/56, dyn SMEM=50,688 B (49.50 KiB) -> 4 CTAs/SM (16 warps/SM, SMEM-bound);
        persistent `min(cdiv(padded, 4), 4 * SMs)` = 1 full wave (beats full grid by 0.51-8.23% on 12/12 shapes
        and avoids 5*SM/6*SM tail-wave quantization; 1.41-2.11x faster than Triton finish).
      - FP8 glob/seg: REG=64/62, dyn SMEM=43,008/34,304 B (42.00/33.50 KiB) -> 5/6 CTAs/SM (20/24 warps/SM, SMEM-bound);
        full `cdiv(padded, 4)` saturates both 5 and 6 CTAs/SM without underfilling (4*SM is +4.9-33.3% slower;
        1.96-2.94x faster than Triton finish)."""
    sms = sm_count(q.device.index)
    full_ctas = (padded + 3) // 4
    grid_x = min(full_ctas, 4 * sms) if bf16 else full_ctas
    sf = _zero_flag(q.device.index) if seg_flag is None else seg_flag
    _compile_plan_k128(bf16, use_seg, need_global_a)(
        as_operand(q).contiguous(), weights.contiguous(), activity.contiguous(),
        as_operand(q_view), w_view.reshape(-1), allowance,
        seg_masks.reshape(-1), as_operand(q_seg), meta_seg.reshape(-1),
        as_operand(k_samples), cols, s_samples, knsc_samples,
        ks, ke, origin, inv_delta, th_bucket,
        est, est_seg, flag, sf,
        num_q, padded, ncols, stride, 0, sample_step,
        1, target_flag, int(skip_est), int(write_plan), seg_gate,
        int(use_activity), nseg, rounding, grid_x,
    )


@functools.cache
def _compile_plan_k64(use_seg: bool):
    num_q, qs_rows, ws_flat, seg_flat, qseg_rows, mseg_flat, est_rows = (cute.sym_int() for _ in range(7))
    return cute.compile(
        PlanK64Sm100(need_estimate=False, use_seg=use_seg),
        make_fake_tensor(cutlass.BFloat16, (num_q, NUM_HEADS, HEAD_DIM), divisibility=16),
        make_fake_tensor(Float32, (num_q, NUM_HEADS), divisibility=4),
        make_fake_tensor(cutlass.BFloat16, (HEAD_DIM, HEAD_DIM_K64), divisibility=8),
        make_fake_tensor(cutlass.BFloat16, (HEAD_DIM, HEAD_DIM_K64), divisibility=8),
        make_fake_tensor(cutlass.BFloat16, (PLAN_SAMPLES, HEAD_DIM_K64), divisibility=8),
        make_fake_tensor(Float32, (PLAN_SAMPLES,)),
        make_fake_tensor(Float32, (PLAN_SAMPLES,)),
        make_fake_tensor(Int32, (PLAN_SAMPLES,)),
        make_fake_tensor(Float32, (num_q, NUM_HEADS), divisibility=4),
        make_fake_tensor(Int32, (seg_flat,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(cutlass.BFloat16, (qs_rows, HEAD_DIM_K64), divisibility=8),
        make_fake_tensor(Float32, (ws_flat,), divisibility=4),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(cutlass.BFloat16, (qseg_rows, HEAD_DIM_K64), divisibility=8),
        make_fake_tensor(Float32, (mseg_flat,), divisibility=4),
        make_fake_tensor(Int32, (est_rows, EST_WORDS)),
        make_fake_tensor(Int32, (est_rows, EST_WORDS)),
        make_fake_tensor(Int32, (1,)),
        make_fake_tensor(Int32, (1,)),
        Int32(0), Int32(0), Int32(0), Float32(0.0), Float32(0.0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _stream(),
        options="--enable-tvm-ffi",
    )


def plan_k64_finish(
    q, weights, r_hi, r_lo, ks_a, knsc_samples, ktail_samples, cols, activity, seg_masks,
    ks, ke, origin, inv_delta, th_bucket,
    q_view, w_view, allowance, l_tail, q_seg, meta_seg,
    est, est_seg, flag, seg_flag,
    *, num_q: int, padded: int, rounding: float, inv_alpha: float,
    stride: int, target_flag: int, write_plan: bool, seg_gate: int,
    ncols: int, nseg: int, use_activity: bool, use_seg: bool, need_global_a: bool,
) -> None:
    """SM100 BF16 K=64 CuTe DSL finish planner (4 warps/row x 2 rows/CTA = 256 threads, fused sG3 Pythagorean tail-Gram).
    B200 verified resources: global/seg REG=120/115, dyn SMEM=76,672 B (74.88 KiB, SMEM allows 3 CTAs/SM,
    register-bound at 2 CTAs/SM = 16 warps/SM, zero spills). Persistent `min(cdiv(padded, 2), 4 * SMs)` = 2 full
    resident waves (beats 3*SM by 11.5-23.8% and full grid by 5.9-8.0% via sRhi/sRlo reuse; 1.27-2.04x vs Triton)."""
    sms = sm_count(q.device.index)
    grid_x = min((padded + 1) // 2, 4 * sms)
    sf = _zero_flag(q.device.index) if seg_flag is None else seg_flag
    _compile_plan_k64(use_seg)(
        q.contiguous(), weights.contiguous(), r_hi, r_lo,
        ks_a, knsc_samples, ktail_samples, cols, activity.contiguous(), seg_masks.reshape(-1),
        ks, ke, origin, inv_delta, th_bucket,
        q_view, w_view.reshape(-1), allowance, l_tail, q_seg, meta_seg.reshape(-1),
        est, est_seg, flag, sf,
        num_q, padded, padded, rounding, inv_alpha,
        0, 1, stride, target_flag, 0, int(write_plan), seg_gate,
        ncols, nseg, int(use_activity), int(need_global_a), grid_x,
    )


@functools.cache
def _compile_decide_k64():
    num_q, est_rows = cute.sym_int(), cute.sym_int()
    vec = (num_q,)
    est_shape = (est_rows, EST_WORDS)
    return cute.compile(
        DecideK64(),
        make_fake_tensor(Int32, est_shape),
        make_fake_tensor(Int32, est_shape),
        make_fake_tensor(Int32, est_shape),
        make_fake_tensor(Int32, est_shape),
        make_fake_tensor(Int32, est_shape),
        make_fake_tensor(Int32, est_shape),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, (1,)),
        make_fake_tensor(Int32, (1,)),
        make_fake_tensor(Float32, (1,)),
        Int32(0), Int32(0), Int32(0),
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def decide_k64(est16, est24, est16_seg, est16_k64, est24_k64, est16_k64_seg, ks, ke,
               prune16_ks, prune24_ks, prune16_k64_ks, prune24_k64_ks,
               flag, seg_flag, seq_len_kv: int,
               p16: float, c16: float, b16: float, p24: float, c24: float, b24: float,
               p16_64: float, c16_64: float, b16_64: float, p24_64: float, c24_64: float, b24_64: float,
               p16_seg: float, c16_seg: float, b16_seg: float,
               p16_64_seg: float, c16_64_seg: float, b16_64_seg: float,
               estimate=None, *, use_seg_eval: bool = False, use_seg_eval_k64: Optional[bool] = None) -> None:
    if estimate is None:
        estimate = _estimate_scratch(ks.device.index)
    if seg_flag is None:
        seg_eval_mode = 0
    else:
        eval_k64 = use_seg_eval if use_seg_eval_k64 is None else use_seg_eval_k64
        seg_eval_mode = (2 if use_seg_eval else 0) | (4 if eval_k64 else 0)
        if seg_eval_mode == 0:
            seg_eval_mode = 1
    sf = _zero_flag(ks.device.index) if seg_flag is None else seg_flag
    _compile_decide_k64()(
        est16, est24, est16_seg, est16_k64, est24_k64, est16_k64_seg, ks, ke,
        prune16_ks, prune24_ks, prune16_k64_ks, prune24_k64_ks,
        flag, sf, estimate, ks.shape[0], seq_len_kv, seg_eval_mode,
        p16, c16, b16, p24, c24, b24, p16_64, c16_64, b16_64, p24_64, c24_64, b24_64,
        p16_seg, c16_seg, b16_seg, p16_64_seg, c16_64_seg, b16_64_seg,
    )


@functools.cache
def _compile_seed_prep():
    num_q, width = cute.sym_int(), cute.sym_int()
    vec = (num_q,)
    return cute.compile(
        SeedPrep(),
        make_fake_tensor(Float32, (num_q, width)),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Float32, vec),
        make_fake_tensor(Float32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        Int32(0),
        Int32(0),
        Float32(0.0),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def seed_prep(sample, ks, ke, col_lo, col_hi, topk: int, slack_topk: float, k_min: int, origin, inv_delta, th_bucket,
              cand_cnt) -> None:
    _compile_seed_prep()(sample, ks, ke, col_lo, col_hi, origin, inv_delta, th_bucket, cand_cnt, sample.shape[0],
                         topk, slack_topk, k_min)


@functools.cache
def _compile_select(topk: int, source: int, write_scores: bool = True, has_gate: bool = False):
    rows, cap, slots, out_rows = (cute.sym_int() for _ in range(4))
    vec = (rows,)
    return cute.compile(
        Select(topk, source, write_scores=write_scores, has_gate=has_gate),
        make_fake_tensor(Float32, (rows, cap)),
        make_fake_tensor(Int32, (rows, cap)),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, (slots,)),
        make_fake_tensor(Float32, vec),
        make_fake_tensor(Float32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Float32, (out_rows, topk)),
        make_fake_tensor(Int32, (out_rows, topk)),
        make_fake_tensor(cutlass.Int64, (HEALTH_WORDS,)),
        make_fake_tensor(Int32, (RECOVERY_ROWS,)),
        Int32(0),
        Int32(0),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _unused_health(device_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
    device = torch.device("cuda", device_index)
    return (torch.zeros(HEALTH_WORDS, dtype=torch.int64, device=device),
            torch.zeros(RECOVERY_ROWS, dtype=torch.int32, device=device))


def select(cand_val, cand_idx, cand_cnt, ks, ke, scores, indices, health, bad_rows, stats: bool = False,
           write_scores: bool = True,
           gate: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None) -> None:
    if gate is not None:
        origin, inv_delta, th_bucket = gate
        if (origin.shape[0] != cand_val.shape[0] or inv_delta.shape[0] != cand_val.shape[0]
                or th_bucket.shape[0] != cand_val.shape[0]):
            raise ValueError("gate tensors must match cand_val.shape[0]")
        has_gate = True
    else:
        origin = inv_delta = cand_cnt.view(torch.float32)
        th_bucket = cand_cnt
        has_gate = False
    _compile_select(scores.shape[1], CANDIDATES, write_scores, has_gate)(
        cand_val, cand_idx, cand_cnt, ks, ke, cand_cnt, origin, inv_delta, th_bucket, scores, indices, health,
        bad_rows, cand_val.shape[0], 1, int(stats),
    )


def select_dense(dense, ks, ke, row_map, scores, indices, splits: int = 1, write_scores: bool = True) -> None:
    health, bad_rows = _unused_health(dense.device.index)
    dummy_f = ks.view(torch.float32)
    _compile_select(scores.shape[1], DENSE, write_scores, False)(
        dense, dense.view(torch.int32), ks, ks, ke, row_map, dummy_f, dummy_f, ks, scores, indices, health, bad_rows,
        dense.shape[0] * splits, splits, 0,
    )


def select_staged(stage_scores, stage_indices, row_map, scores, indices, write_scores: bool = True) -> None:
    health, bad_rows = _unused_health(stage_scores.device.index)
    slots = row_map.shape[0]
    dummy_f = row_map.view(torch.float32)
    _compile_select(scores.shape[1], STAGED, write_scores, False)(
        stage_scores.view(slots, -1), stage_indices.view(slots, -1), row_map, row_map, row_map, row_map,
        dummy_f, dummy_f, row_map, scores, indices, health, bad_rows, slots, 1, 0,
    )


@functools.cache
def _compile_triage(words_per_head: int, sm90: bool, heads: int = NUM_HEADS, has_weights: bool = True):
    num_q, w_rows, slots_flat = cute.sym_int(), cute.sym_int(), cute.sym_int()
    vec = (num_q,)
    slots = (RECOVERY_ROWS,)
    return cute.compile(
        Triage(words_per_head, sm90, heads=heads, has_weights=has_weights),
        make_fake_tensor(cutlass.Int64, (HEALTH_WORDS,)),
        make_fake_tensor(Int32, slots),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, (num_q, heads * words_per_head)),
        make_fake_tensor(Float32, (w_rows, heads)),
        make_fake_tensor(Int32, slots),
        make_fake_tensor(Int32, slots),
        make_fake_tensor(Int32, slots),
        make_fake_tensor(Int32, (slots_flat,)),
        make_fake_tensor(Float32, (RECOVERY_ROWS, heads)),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        Int32(0),
        _stream(),
        options="--enable-tvm-ffi",
    )


def triage(health, bad_rows, ks, ke, q, weights, row_map, slot_ks, slot_ke, q_gather, w_gather, whole_map, whole_ks,
           whole_ke) -> None:
    num_q, heads, _ = q.shape
    qc = q if q.is_contiguous() else q.contiguous()
    words = qc.view(num_q, -1).view(torch.int32)
    has_weights = weights is not None
    _compile_triage(words.shape[1] // heads, arch(q) == 9, heads=heads, has_weights=has_weights)(
        health, bad_rows, ks, ke, words, weights if has_weights else w_gather, row_map, slot_ks, slot_ke, q_gather,
        w_gather, whole_map, whole_ks, whole_ke, num_q)


def warmup(arch_major: int, bf16: bool, topk: int, words_per_head: int, heads: int = NUM_HEADS,
           score_divisor: float = 1.0) -> None:
    """Compile every kernel variant a selection on this architecture, head count, and dtype can take."""
    if heads == QSA_HEADS:
        has_div = score_divisor != 1.0
        scale_modes = (False,) if bf16 else (False, True)
        if arch_major == 9:
            for hs in scale_modes:
                for bq in (32, 64):
                    for single_split in (True, False):
                        _compile_qsa_scan_sm90(bq, single_split, bf16, hs, False, False, has_div)
                    _compile_qsa_scan_sm90(bq, False, bf16, hs, True, False, has_div)
                _compile_sample_gather(bf16, hs)
        else:
            for hs in scale_modes:
                for bq in (32, 64):
                    for sm in (0, 1, 2):
                        _compile_qsa_scan_sm100(bq, sm, bf16, hs, False, False, has_div)
                    _compile_qsa_scan_sm100(bq, 1, bf16, hs, True, False, has_div)
                _compile_sample_gather(bf16, hs)
        _compile_seed_prep()
        for write_scores in (False, True):
            _compile_select(topk, CANDIDATES, write_scores, True)
            for source in (DENSE, STAGED):
                _compile_select(topk, source, write_scores, False)
        _compile_triage(words_per_head, arch_major == 9, heads=heads, has_weights=False)
        return

    dev_idx = torch.cuda.current_device()
    if not torch.cuda.is_current_stream_capturing():
        _zero_flag_cached(dev_idx)
        _dummy_meta_seg_cached(dev_idx)
    if arch_major == 9:
        for single_split in (True, False):
            _compile_scan_sm90(bf16, single_split, False)
            _compile_refine_sm90(bf16, single_split)
        _compile_scan_sm90(bf16, False, True)
        _compile_prune_sm90(bf16)
    else:
        for single_split in (True, False):
            _compile_scan_sm100(single_split, bf16, False)
        _compile_scan_sm100(False, bf16, True)
        for seg_count in (0, SEG_COUNT, SEG_COUNT_LONG):
            _compile_plan_activity(bf16, True, seg_count)
            _compile_plan_activity(bf16, False, seg_count)
            _compile_prune_sm100(bf16, PRUNE_COLS, HEAD_DIM, seg_count)
            if bf16:
                _compile_prune_sm100(True, PRUNE_COLS, HEAD_DIM_K64, seg_count)
        _compile_plan_k128(bf16, False, True)
        _compile_plan_k128(bf16, True, False)
        _compile_prune_sm100(bf16, PRUNE_COLS_24, HEAD_DIM, 0)
        if bf16:
            _compile_prune_sm100(True, PRUNE_COLS_24, HEAD_DIM_K64, 0)
            _compile_basis_cov64()
            _compile_basis_stiefel64()
            _compile_plan_k64(False)
            _compile_plan_k64(True)
            _compile_smem_chol_solve64()
            _compile_decide_k64()
        _compile_refine_sm100(bf16, REFINE_BLOCK_Q)
        _compile_refine_sm100(bf16, PRUNE_BLOCK_Q)
    _compile_sample_gather(bf16, not bf16)
    _compile_decide(False, True)
    if arch_major == 10:
        _compile_decide(True, True)
    _compile_seed_prep()
    for write_scores in (False, True):
        _compile_select(topk, CANDIDATES, write_scores, True)
    for source in (DENSE, STAGED):
        _compile_select(topk, source, True, False)
    _compile_triage(words_per_head, arch_major == 9, heads=NUM_HEADS, has_weights=True)


def supported(q: torch.Tensor, kv: Optional[torch.Tensor] = None) -> bool:
    """The kernels' shapes: [num_q, 4|32, 128] queries, 128-wide keys, FP8 or BF16, on SM90 or SM100."""
    if not q.is_cuda or q.dim() != 3 or q.shape[1] not in (QSA_HEADS, NUM_HEADS) or q.shape[2] != HEAD_DIM:
        return False
    if q.dtype not in (torch.float8_e4m3fn, torch.bfloat16) or arch(q) not in (9, 10):
        return False
    return kv is None or (kv.dim() == 2 and kv.shape[1] == HEAD_DIM and kv.dtype == q.dtype)
