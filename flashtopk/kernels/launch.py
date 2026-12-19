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
    NEXT_N,
    NUM_HEADS,
    PRUNE_BLOCK_Q,
    PRUNE_COLS,
    PRUNE_COLS_24,
    QSA_BLOCK_Q,
    QSA_HEADS,
    REFINE_BLOCK_Q,
    prune_block_q,
)
from .plan_sm100 import ROWS as PLAN_ACTIVITY_ROWS, PlanHeadActivity
from .prologue import EST_WORDS, PLAN_SAMPLES, Decide, SampleGather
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
def _compile_plan_activity(bf16: bool, estimate: bool):
    rows, heads = cute.sym_int(), cute.sym_int()
    elem = _elem(bf16)
    return cute.compile(
        PlanHeadActivity(bf16, estimate),
        make_fake_tensor(elem, (heads, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (PLAN_SAMPLES, HEAD_DIM), divisibility=16),
        make_fake_tensor(Int32, (PLAN_SAMPLES,)),
        make_fake_tensor(Int32, (rows,)),
        make_fake_tensor(Int32, (rows,)),
        make_fake_tensor(Float32, (rows, NUM_HEADS), divisibility=4),
        make_fake_tensor(Int32, (1,)),
        Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), _stream(),
        options="--enable-tvm-ffi",
    )


def plan_head_activity(q, keys, cols, ks, ke, rates, flag, num_rows, stride, estimate, skip_est, bf16):
    groups = (num_rows + PLAN_ACTIVITY_ROWS - 1) // PLAN_ACTIVITY_ROWS
    _compile_plan_activity(bf16, estimate)(
        as_operand(q).contiguous().view(-1, HEAD_DIM), as_operand(keys), cols, ks, ke, rates,
        ks[:1] if flag is None else flag, q.shape[0], groups, stride, int(skip_est), int(flag is not None),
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


def qsa_scan_schedule(num_q: int, seq_len_kv: int, sm_count: int, next_n: int,
                      *, dense: bool) -> Tuple[int, int, int]:
    """Return (KV splits, full tiles, tail chunks) for an SM100 QSA scan."""
    num_tiles = math.ceil(num_q / next_n)
    if num_tiles < int(0.68 * sm_count):
        max_useful = max(1, (math.ceil(seq_len_kv / BLOCK_KV) + 3) // 4)
        splits = min(max_useful, max(1, sm_count // num_tiles))
        return splits, num_tiles, 1
    # Only sparse scans remap extra tail blocks. Dense scans (including whole-call
    # recovery) use tile = num_tiles - 1 - blockIdx.x and can split only on grid.y.
    if dense or num_tiles <= sm_count:
        return 1, num_tiles, 1
    return pick_scan_schedule(num_q, seq_len_kv, sm_count, next_n=next_n)


def pick_qsa_sm90_config(num_q: int, seq_len_kv: int, bf16: bool, dense: bool, device_index: int) -> int:
    """Return ``block_q`` in {32, 64, 128} for QsaScanSm90 (adapts to H20 vs H800/H100)."""
    env_bq = os.environ.get("FLASHTOPK_QSA_BLOCK_Q")
    if env_bq:
        return int(env_bq)
    if dense and num_q <= 64:
        return 32
    if sm_count(device_index) <= 84 and num_q <= 4096 and (not dense or num_q <= 256 or seq_len_kv <= 4096):
        return 32
    if not dense and num_q >= 16384 and not bf16:
        return 128
    return QSA_BLOCK_Q


def qsa_sm90_dense_kv_splits(num_q: int, seq_len_kv: int, sm: int, next_n: int = QSA_BLOCK_Q,
                             block_kv: int = 64) -> int:
    """KV splits for SM90 QSA dense scans (zero global atomics): also splits partial tail waves when KV is long
    enough to amortize Q loads (at least 32 KV blocks per split)."""
    total_kv_blocks = math.ceil(seq_len_kv / block_kv)
    num_q_blocks = math.ceil(num_q / next_n)
    if num_q_blocks < sm:
        return scan_kv_splits(num_q, seq_len_kv, sm, next_n=next_n, block_kv=block_kv)
    best_splits = 1
    best = num_q_blocks / (math.ceil(num_q_blocks / sm) * sm)
    for s in (2, 3, 4):
        if total_kv_blocks < 32 * s or num_q_blocks * s > 8 * sm:
            break
        ctas = num_q_blocks * s
        eff = ctas / (math.ceil(ctas / sm) * sm)
        if eff > best + 0.05:
            best, best_splits = eff, s
    return best_splits


def qsa_sm90_dense_chunk_rows(num_q: int, seq_len_kv: int, arena_elements: int, sm: int,
                              block_q: int = QSA_BLOCK_Q) -> int:
    """Bounded, SM-wave-aligned row chunk size for SM90 QSA tiled direct dense scan + select."""
    max_rows = min(num_q, arena_elements // max(seq_len_kv, 1))
    if max_rows >= num_q:
        return num_q
    max_tiles = max_rows // block_q
    if max_tiles <= 0:
        return max_rows
    min_tiles = max(1, (max_tiles + 1) // 2)
    best_tiles = 0
    if max_tiles >= sm:
        cand = (max_tiles // sm) * sm
        if cand >= min_tiles:
            best_tiles = cand
    if best_tiles == 0:
        for d in (2, 3, 4):
            if sm % d == 0:
                cand = sm // d
                if min_tiles <= cand <= max_tiles:
                    best_tiles = cand
                    break
    return (best_tiles if best_tiles > 0 else max_tiles) * block_q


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
    num_splits, full_tiles, tail_chunks = qsa_scan_schedule(
        num_q, seq_len_kv, sm_count(q.device.index), next_n=block_q, dense=dense
    )
    split_mode = 1 if dense else (0 if (num_splits == 1 and tail_chunks == 1) else (1 if tail_chunks == 1 else 2))
    scales = padded_scales(kv_scales) if has_scales else _ones(q.device.index, 4)
    w_arg = weights if has_weights else _dummy_qsa_weights(q.device.index)
    _compile_qsa_scan_sm100(block_q, split_mode, bf16, has_scales, dense, has_weights, has_divisor)(
        as_operand(kv), as_operand(q).view(num_q * QSA_HEADS, HEAD_DIM, 1), w_arg, scales, ks, ke, origin,
        inv_delta, th_bucket, cand_val, cand_idx, cand_cnt, num_q, seq_len_kv, num_splits, full_tiles, tail_chunks,
        1.0 / score_divisor,
    )


@functools.cache
def _compile_prune_sm100(bf16: bool, cols: int = PRUNE_COLS):
    num_q, pair_heads, seq_len_kv, num_scales, num_words = (cute.sym_int() for _ in range(5))
    elem = _elem(bf16)
    w_cols = cols if bf16 else cols + 4
    return cute.compile(
        PruneSm100(bf16=bf16, cols=cols),
        make_fake_tensor(elem, (seq_len_kv, HEAD_DIM), divisibility=16),
        make_fake_tensor(elem, (pair_heads, HEAD_DIM, 1), divisibility=16, leading_dim=1),
        make_fake_tensor(Float32, (num_q, w_cols), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Float32, (num_scales,), divisibility=4),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_q,)),
        make_fake_tensor(Float32, (num_q,)),
        make_fake_tensor(Int32, (num_words,)),
        make_fake_tensor(Int32, (1,)),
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


def _prune_cols(w_prune: torch.Tensor) -> int:
    return PRUNE_COLS if w_prune.shape[1] <= PRUNE_COLS + 4 else PRUNE_COLS_24


def _mask_sm100(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket, mask,
                flag=None, expected_flag: int = 0):
    num_q, seq_len_kv = ks.shape[0], kv.shape[0]
    bf16 = kv_scales is None
    cols = _prune_cols(w_prune)
    block_q = prune_block_q(cols, bf16=bf16)
    flag_t = ks[:1] if flag is None else flag
    props = torch.cuda.get_device_properties(kv.device)
    cache_bytes = getattr(props, "L2_cache_size", 0)
    bytes_per_split = cache_bytes * 3 // 4
    key_bytes = kv.numel() * kv.element_size() + 8 * seq_len_kv
    min_splits = max(1, math.ceil(key_bytes / bytes_per_split)) if bytes_per_split else 1
    num_splits = prune_kv_splits(num_q, seq_len_kv, block_q, min_splits, props.multi_processor_count)
    _compile_prune_sm100(bf16, cols)(
        as_operand(kv), as_operand(q_prune).view(-1, HEAD_DIM, 1), w_prune, _pruning_scales(kv, kv_scales, knsc),
        knsc.reshape(-1), ks, ke, origin, inv_delta, th_bucket, allowance, mask.view(-1), flag_t, num_q, seq_len_kv,
        mask.shape[1], num_splits, expected_flag,
    )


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
    dev_idx = q.device.index
    sm = sm_count(dev_idx)
    block_q = pick_qsa_sm90_config(num_q, seq_len_kv, bf16, dense, dev_idx)
    if dense:
        num_splits = qsa_sm90_dense_kv_splits(num_q, seq_len_kv, sm, next_n=block_q, block_kv=64)
    else:
        num_splits = scan_kv_splits(num_q, seq_len_kv, sm, next_n=block_q, block_kv=64)
    single_split = num_splits == 1 and not dense
    scales = padded_scales(kv_scales) if has_scales else _ones(dev_idx, 4)
    w_arg = weights if has_weights else _dummy_qsa_weights(dev_idx)
    _compile_qsa_scan_sm90(block_q, single_split, bf16, has_scales, dense, has_weights, has_divisor)(
        as_operand(kv), as_operand(q).view(num_q * QSA_HEADS, HEAD_DIM, 1), w_arg, scales, ks, ke, origin,
        inv_delta, th_bucket, cand_val, cand_idx, cand_cnt, num_q, seq_len_kv, num_splits, 1.0 / score_divisor,
    )


def qsa_sm90_scan_select_dense_tiled(
    q, kv, kv_scales, weights, ks, ke, arena, row_ids, scratch, scores, indices,
    *, write_scores: bool = True, score_divisor: float = 1.0,
) -> None:
    """Bounded row-tiled direct WGMMA dense scan + exact dense select for SM90 4-head QSA, reusing `arena`."""
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    dev_idx = q.device.index
    sm = sm_count(dev_idx)
    bf16 = q.dtype == torch.bfloat16
    has_scales = (not bf16) and (kv_scales is not None)
    has_weights = weights is not None
    has_divisor = score_divisor != 1.0
    inv_div = 1.0 / score_divisor
    base_bq = pick_qsa_sm90_config(num_q, seq_len_kv, bf16, True, dev_idx)
    chunk = qsa_sm90_dense_chunk_rows(num_q, seq_len_kv, arena.numel(), sm, block_q=base_bq)
    kv_op = as_operand(kv)
    q_op = as_operand(q)
    scales = padded_scales(kv_scales) if has_scales else _ones(dev_idx, 4)
    w_default = _dummy_qsa_weights(dev_idx)
    arena_i = arena.view(torch.int32)
    scratch_f = scratch.view(torch.float32)
    ks_f = ks.view(torch.float32)
    sel_fn = _compile_select(scores.shape[1], DENSE, write_scores, False, stream_dense=True)
    u_health, u_bad = _unused_health(dev_idx)
    cached_rows = -1
    scan_fn = None
    num_splits = 1
    for off in range(0, num_q, chunk):
        rows = min(chunk, num_q - off)
        end = off + rows
        if rows != cached_rows:
            bq = pick_qsa_sm90_config(rows, seq_len_kv, bf16, True, dev_idx)
            num_splits = qsa_sm90_dense_kv_splits(rows, seq_len_kv, sm, next_n=bq, block_kv=64)
            scan_fn = _compile_qsa_scan_sm90(bq, False, bf16, has_scales, True, has_weights, has_divisor)
            cached_rows = rows
        n_el = rows * seq_len_kv
        dense_f = arena[:n_el].view(rows, seq_len_kv)
        dense_i = arena_i[:n_el].view(rows, seq_len_kv)
        ks_p = ks[off:end]
        ke_p = ke[off:end]
        map_p = row_ids[off:end]
        ks_pf = ks_f[off:end]
        gate_f = scratch_f[:rows]
        gate_i = scratch[:rows]
        w_p = weights[off:end] if has_weights else w_default
        scan_fn(
            kv_op, q_op[off:end].view(rows * QSA_HEADS, HEAD_DIM, 1), w_p, scales, ks_p, ke_p,
            gate_f, gate_f, gate_i, dense_f, dense_i, gate_i, rows, seq_len_kv, num_splits, inv_div,
        )
        sel_fn(
            dense_f, dense_i, ks_p, ks_p, ke_p, map_p, ks_pf, ks_pf, ks_p,
            scores, indices, u_health, u_bad, rows, 1, 0,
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
               cand_val, cand_idx, cand_cnt, flag=None, expected_flag: int = 0) -> None:
    mask = prune_mask(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket,
                      flag=flag, expected_flag=expected_flag)
    block_q = PRUNE_BLOCK_Q if _prune_cols(w_prune) == PRUNE_COLS else REFINE_BLOCK_Q
    prune_refine(q, kv, kv_scales, knsc, weights, mask, ks, ke, origin, inv_delta, th_bucket, cand_val, cand_idx,
                 cand_cnt, flag=flag, expected_flag=expected_flag, block_q=block_q)


def mask_shape(num_q: int, seq_len_kv: int) -> Tuple[int, int, int]:
    return 2 * math.ceil(num_q / PRUNE_BLOCK_Q), math.ceil(seq_len_kv / BLOCK_KV), 4


def prune_mask(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket,
               mask: Optional[torch.Tensor] = None, flag=None, expected_flag: int = 0) -> torch.Tensor:
    if mask is None:
        mask = torch.empty(mask_shape(ks.shape[0], kv.shape[0]), dtype=torch.int32, device=kv.device)
    run = _mask_sm90 if arch(kv) == 9 else _mask_sm100
    run(q_prune, kv, kv_scales, knsc, w_prune, allowance, ks, ke, origin, inv_delta, th_bucket, mask,
        flag=flag, expected_flag=expected_flag)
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
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, vec),
        make_fake_tensor(Int32, (1,)),
        make_fake_tensor(Float32, (1,)),
        Int32(0),
        Int32(0),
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


def decide(est16, est24, ks, ke, scan_ks, prune16_ks, prune24_ks, flag, seq_len_kv: int,
           p16: float, c16: float, b16: float, p24: float = 0.0, c24: float = 0.0, b24: float = 0.0,
           estimate=None, *, three_way: bool = False, use_eff_window: bool = False) -> None:
    if estimate is None:
        estimate = _estimate_scratch(ks.device.index)
    _compile_decide(three_way, use_eff_window)(
        est16, est24, ks, ke, scan_ks, prune16_ks, prune24_ks, flag, estimate,
        ks.shape[0], seq_len_kv, p16, c16, b16, p24, c24, b24,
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
def _compile_select(topk: int, source: int, write_scores: bool = True, has_gate: bool = False,
                    *, stream_dense: bool = False):
    """Specialize streaming dense selection only for the tiled SM90 QSA path."""
    rows, cap, slots, out_rows = (cute.sym_int() for _ in range(4))
    vec = (rows,)
    return cute.compile(
        Select(topk, source, write_scores=write_scores, has_gate=has_gate, stream_dense=stream_dense),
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
            if arch_major == 9 and topk == 512:
                _compile_select(topk, DENSE, write_scores, False, stream_dense=True)
        _compile_triage(words_per_head, arch_major == 9, heads=heads, has_weights=False)
        return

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
        _compile_plan_activity(bf16, True)
        _compile_plan_activity(bf16, False)
        _compile_prune_sm100(bf16, PRUNE_COLS)
        _compile_prune_sm100(bf16, PRUNE_COLS_24)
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
