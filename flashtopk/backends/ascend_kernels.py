"""Standalone Triton-Ascend BF16/decoded FP8 scoring and gate compaction.

No CUDA fallback or device initialization is performed at import time. Callers
must supply contiguous tensors on one Ascend device and serialize compaction launches
that append to the same buffers. Scores use half-open per-row [ks, ke) bounds.
"""

import torch
import triton
import triton.language as tl

__all__ = ["score_block", "compact_block", "bound_block", "key_norms"]


@triton.jit
def _head_sum(weighted, BK: tl.constexpr):
    # Explicit adds fix the head reduction tree across dense, fused emission,
    # sample and recovery compilation schedules.
    a, b = tl.split(weighted.reshape(16, 2, BK).permute(0, 2, 1))
    v = a + b
    a, b = tl.split(v.reshape(8, 2, BK).permute(0, 2, 1))
    v = a + b
    a, b = tl.split(v.reshape(4, 2, BK).permute(0, 2, 1))
    v = a + b
    a, b = tl.split(v.reshape(2, 2, BK).permute(0, 2, 1))
    v = a + b
    a, b = tl.split(v.reshape(1, 2, BK).permute(0, 2, 1))
    return (a + b).reshape(BK)


@triton.jit
def _score_kernel(
    Q, KV, W, KS, KE, INDICES, OUT, MASK, SCALES, ROW_MAP,
    GATE, CAND, CIDX, COUNTS,
    L, S, START, TILES, TASKS, OUT_STRIDE: tl.constexpr, CSTRIDE: tl.constexpr, MSTRIDE: tl.constexpr,
    GATHER: tl.constexpr,
    PRUNE: tl.constexpr,
    SCALED: tl.constexpr,
    MAPPED: tl.constexpr,
    EMIT: tl.constexpr,
    PADDED: tl.constexpr,
    CAP: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    running = tl.full((), 0, tl.int32)
    if EMIT:
        running = tl.load(COUNTS + pid)
    for offset in range(0, tl.cast(TILES, tl.int64)):
        task = pid * TILES + offset
        row = pid
        source = row
        if MAPPED:
            source = tl.load(ROW_MAP + row).to(tl.int64)
        active = source >= 0
        source = tl.maximum(source, 0)
        tile = task % tl.cast(TILES, tl.int64)
        col = tile * BK + tl.arange(0, BK).to(tl.int64)
        if GATHER:
            key = tl.load(INDICES + col, col < S, other=-1).to(tl.int64)
        else:
            key = tl.cast(START, tl.int64) + col
        lo = tl.load(KS + source).to(tl.int64)
        hi = tl.load(KE + source).to(tl.int64)
        valid = active & (col < S) & (key >= 0) & (key < L) & (key >= lo) & (key < hi)
        head = tl.arange(0, 32).to(tl.int64)
        dim = tl.arange(0, 128).to(tl.int64)
        run = active & (tl.sum(valid.to(tl.int32), 0) > 0)
        if PRUNE:
            run = run & (tl.load(MASK + row * MSTRIDE + tile) != 0)
        score = tl.full((BK,), -float("inf"), tl.float32)
        if run:
            q = tl.load(Q + source * (32 * 128) + head[:, None] * 128 + dim[None, :])
            kv = tl.load(KV + key[None, :] * 128 + dim[:, None],
                         valid[None, :], other=0.)
            # Sampling, refinement and recovery retain the same arithmetic.
            acc = tl.dot(q, kv, out_dtype=tl.float32, allow_tf32=False)
            w = tl.load(W + source * 32 + head)
            weighted = tl.maximum(acc, 0.0) * w[:, None]
            score = _head_sum(weighted, BK)
            if SCALED:
                score = score * tl.load(SCALES + key, valid, other=0.)
        if EMIT:
            gate = tl.load(GATE + row)
            keep = valid & (tl.abs(score) < float("inf")) & (score >= gate)
            n = tl.sum(keep.to(tl.int32), 0)
            base = running
            running += n
            slot = base + tl.cumsum(keep.to(tl.int32), 0) - 1
            tl.store(CAND + row * CSTRIDE + slot, score, keep & (slot < CAP))
            tl.store(CIDX + row * CSTRIDE + slot, key.to(tl.int32), keep & (slot < CAP))
        else:
            if PADDED:
                tl.store(OUT + row * tl.cast(OUT_STRIDE, tl.int64) + col,
                         tl.where(valid, score, -float("inf")))
            else:
                tl.store(OUT + row * tl.cast(OUT_STRIDE, tl.int64) + col,
                         tl.where(valid, score, -float("inf")), col < S)
    if EMIT:
        tl.store(COUNTS + pid, running)


def _tensor(tensor, shape, dtype, device, name):
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {shape}")
    if tensor.dtype not in dtype:
        raise TypeError(f"{name} has unsupported dtype {tensor.dtype}")
    if tensor.device != device or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous and on {device}")


def score_block(q, kv, weights, ks, ke, start=0, end=None, key_indices=None, tile_mask=None, kv_scales=None,
                out=None, row_map=None, emit=None, native_fp8=False, padded_store=False):
    """Return FP32 [R, end-start] scores, or [R, S] for key_indices[S].

    q/kv are BF16 or E4M3FN (decoded exactly to BF16), weights FP32 [R,32],
    and ks/ke INT32 [R]. Invalid keys and keys outside [ks,ke) score -inf.
    Gathered indices may be INT32/INT64; start/end are ignored in that mode.
    A fixed BK=32 is intentional: sampling/full/recovery share arithmetic.
    """
    if q.ndim != 3 or kv.ndim != 2:
        raise ValueError("q and kv must have rank 3 and 2 respectively")
    rows, length = q.shape[0], kv.shape[0]
    device = q.device
    if q.dtype == torch.float8_e4m3fn:
        if kv.dtype != q.dtype or kv_scales is None:
            raise ValueError("FP8 q/kv require matching dtype and kv_scales")
        if not native_fp8:
            q, kv = q.to(torch.bfloat16), kv.to(torch.bfloat16)
    if kv_scales is not None:
        _tensor(kv_scales, (length,), (torch.float32,), device, "kv_scales")
    _tensor(q, (rows, 32, 128), (torch.bfloat16, torch.float8_e4m3fn), device, "q")
    _tensor(kv, (length, 128), (q.dtype,), device, "kv")
    _tensor(weights, (rows, 32), (torch.float32,), device, "weights")
    _tensor(ks, (rows,), (torch.int32,), device, "ks")
    _tensor(ke, (rows,), (torch.int32,), device, "ke")
    if key_indices is not None:
        if key_indices.ndim != 1:
            raise ValueError("key_indices must have rank 1")
        size = key_indices.numel()
        _tensor(key_indices, (size,), (torch.int32, torch.int64), device, "key_indices")
        start = 0
    else:
        end = length if end is None else end
        if not isinstance(start, int) or not isinstance(end, int) or end < start:
            raise ValueError("start/end must be integers with end >= start")
        size = end - start
    scores = out if out is not None else torch.empty((rows, size), dtype=torch.float32, device=device)
    if (scores.shape != (rows, size) or scores.dtype != torch.float32 or scores.device != device
            or scores.stride(1) != 1 or (rows > 1 and scores.stride(0) < size)):
        raise ValueError("out must be FP32 [R,S] with contiguous columns on q.device")
    if length == 0:
        scores.fill_(-torch.inf)
        return scores
    if rows == 0 or size == 0:
        return scores
    tiles = triton.cdiv(size, 32)
    if padded_store:
        _padded_output(scores, rows, tiles * 32)
    if tile_mask is not None:
        if (tile_mask.shape != (rows, tiles) or tile_mask.dtype != torch.int32
                or tile_mask.device != device or tile_mask.stride(1) != 1
                or (rows > 1 and tile_mask.stride(0) < tiles)):
            raise ValueError("tile_mask must be row-strided INT32 [R,ceil(S/32)] on q.device")
    gate, candidates, candidate_indices, counts = emit if emit is not None else (None,) * 4
    cap = candidates.shape[1] if emit is not None else 0
    candidate_stride = candidates.stride(0) if emit is not None else 0
    # Mixed Cube/vector kernels require compiler-managed cross-block sync even
    # with private output rows. Disabling it corrupts the FP32 score stream.
    _score_kernel[(rows,)](
        q, kv, weights, ks, ke, key_indices, scores, tile_mask, kv_scales, row_map,
        gate, candidates, candidate_indices, counts,
        length, size, start, tiles, rows * tiles, scores.stride(0), candidate_stride,
        tile_mask.stride(0) if tile_mask is not None else 0,
        GATHER=key_indices is not None, PRUNE=tile_mask is not None, SCALED=kv_scales is not None,
        MAPPED=row_map is not None, EMIT=emit is not None, CAP=cap, PADDED=padded_store,
        BK=32, enable_fp_fusion=False,
    )
    return scores


@triton.jit
def _norm_kernel(KV, OUT, L, TASKS):
    pid = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, 128).to(tl.int64)
    for task in range(pid, tl.cast(TASKS, tl.int64), tl.num_programs(0)):
        key = task * 32 + tl.arange(0, 32).to(tl.int64)
        k = tl.load(KV + key[None, :] * 128 + d[:, None], key[None, :] < L, other=0.).to(tl.float32)
        magnitude = tl.max(tl.abs(k), axis=0)
        finite = tl.sum((tl.abs(k) < float("inf")).to(tl.int32), axis=0) == 128
        safe = finite & (magnitude >= 1.e-15) & (magnitude <= 1.e15)
        norm = tl.sqrt(tl.sum(k * k, axis=0)) * (1. + 2.**-16)
        tl.store(OUT + key, tl.where(safe, norm, float("inf")), key < L)


def key_norms(kv, out=None):
    """Guarded upward key norms, shared across all query rows and slices."""
    length = kv.shape[0]
    out = out if out is not None else torch.empty(length, device=kv.device, dtype=torch.float32)
    tasks = triton.cdiv(length, 32)
    if tasks:
        _norm_kernel[(min(tasks, 4096),)](kv, out, length, tasks, enable_fp_fusion=False,
                                        disable_auto_inject_block_sync=out.data_ptr() % 32 == 0,
                                        enable_auto_bind_sub_block=False)
    return out


@triton.jit
def _screen_values(P, W, E, SAFE, NORMS, row, key, valid, k, COLS: tl.constexpr, PH: tl.constexpr):
    h = tl.arange(0, PH).to(tl.int64)
    d = tl.arange(0, 128).to(tl.int64)
    p = tl.load(P + row * COLS * 128 + h[:, None] * 128 + d[None, :], h[:, None] < COLS, other=0)
    dots = tl.dot(p, k, out_dtype=tl.float32, allow_tf32=False)
    w = tl.load(W + row * COLS + h, h < COLS, other=0)
    retained = tl.sum(tl.where(h[:, None] < COLS - 2, tl.maximum(dots, 0.) * w[:, None], 0.), axis=0)
    aggregate = tl.sum(tl.where((h[:, None] >= COLS - 2) & (h[:, None] < COLS), dots, 0.), axis=0)
    norm = tl.load(NORMS + key, valid, other=float("inf"))
    bound = retained - tl.maximum(aggregate, 0.) + tl.load(E + row) * norm
    safe = (tl.load(SAFE + row) != 0) & (norm < float("inf")) & (tl.abs(bound) < float("inf"))
    return tl.where(safe, bound, float("inf"))


@triton.jit
def _bound_kernel(P, W, E, SAFE, KV, KS, KE, GATE, BOUNDS, MASK, NORMS, SCALES, FLAG, STATS,
                  L, S, START, TILES, TASKS, BK: tl.constexpr, SCALED: tl.constexpr,
                  COLS: tl.constexpr, PH: tl.constexpr, CONDITIONAL: tl.constexpr,
                  EXPECTED: tl.constexpr, RECORD: tl.constexpr, BSTRIDE: tl.constexpr, MSTRIDE: tl.constexpr,
                  PADDED: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    enabled = True
    if CONDITIONAL:
        enabled = tl.load(FLAG) == EXPECTED
    stop = tl.where(enabled, tl.cast(TILES, tl.int64), 0)
    for tile in range(0, stop):
        row = pid
        col = tile * BK + tl.arange(0, BK).to(tl.int64)
        key = tl.cast(START, tl.int64) + col
        lo = tl.load(KS + row).to(tl.int64)
        hi = tl.load(KE + row).to(tl.int64)
        valid = (col < S) & (key >= 0) & (key < L) & (key >= lo) & (key < hi)
        d = tl.arange(0, 128).to(tl.int64)
        k = tl.load(KV + key[None, :] * 128 + d[:, None], valid[None, :], other=0.).to(tl.bfloat16)
        bound = _screen_values(P, W, E, SAFE, NORMS, row, key, valid, k, COLS, PH)
        if SCALED:
            scale = tl.load(SCALES + key, valid, other=0.)
            scaled = bound * scale
            # A positive scale preserves order. Guard its FP32 multiplication
            # on both bound and score; unsafe scales/arithmetic retain the key.
            guard = tl.abs(scaled) * (2.**-22) + 2.**-120
            scaled = scaled + guard
            safe_scale = (scale > 0.) & (scale < float("inf")) & (tl.abs(scaled) < float("inf"))
            bound = tl.where(safe_scale, scaled, float("inf"))
        gate = tl.load(GATE + row)
        keep = valid & ~((bound < gate) & (tl.abs(gate) < float("inf")))
        live = tl.sum(keep.to(tl.int32), axis=0) > 0
        if enabled:
            if PADDED:
                tl.store(BOUNDS + row * BSTRIDE + col, tl.where(valid, bound, -float("inf")))
            else:
                tl.store(BOUNDS + row * BSTRIDE + col,
                         tl.where(valid, bound, -float("inf")), col < S)
            tl.store(MASK + row * MSTRIDE + tile, live)
            if RECORD:
                tl.atomic_add(STATS, 1)
                tl.atomic_add(STATS + 1, live.to(tl.int64))


def bound_block(plan, kv, ks, ke, gate, start=0, end=None, norms=None, kv_scales=None,
                out=None, flag=None, expected=1, stats=None, padded_store=False, simt_stats=False):
    """Return guarded per-key bounds and INT32 [R,ceil(S/32)] live tiles.

    Bounds equal to the gate survive. Invalid arithmetic retains the key.
    The full-score kernel consumes the mask via a scalar conditional Cube dot.
    """
    p, w, allowance, safe = plan
    rows, length = p.shape[0], kv.shape[0]
    if kv_scales is not None:
        _tensor(kv_scales, (length,), (torch.float32,), kv.device, "kv_scales")
    end = length if end is None else end
    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start <= end <= length:
        raise ValueError("bound block must satisfy 0 <= start <= end <= len(kv)")
    size = end - start
    tiles = triton.cdiv(size, 32)
    bounds, mask = out if out is not None else (
        torch.empty((rows, size), device=kv.device, dtype=torch.float32),
        torch.empty((rows, tiles), device=kv.device, dtype=torch.int32))
    if padded_store:
        _padded_output(bounds, rows, tiles * 32)
    if rows and size:
        norms = key_norms(kv) if norms is None else norms
        _bound_kernel[(rows,)](
            p, w, allowance, safe, kv, ks, ke, gate, bounds, mask, norms, kv_scales, flag, stats,
            length, size, start, tiles, rows * tiles, BK=32, SCALED=kv_scales is not None,
            COLS=p.shape[1], PH=triton.next_power_of_2(p.shape[1]), CONDITIONAL=flag is not None,
            EXPECTED=expected, RECORD=False,
            BSTRIDE=bounds.stride(0), MSTRIDE=mask.stride(0),
            PADDED=padded_store,
            enable_fp_fusion=False)
        if stats is not None:
            _mask_stats[(triton.cdiv(rows * tiles, 256),)](
                mask, flag, stats, rows * tiles, tiles, mask.stride(0), flag is not None, expected, 256,
                **({"compile_mode": "simt_only"} if simt_stats else {}))
    return bounds, mask


def _padded_output(tensor, rows, columns):
    if not rows or not columns:
        return
    end = tensor.storage_offset() + max(rows - 1, 0) * tensor.stride(0) + columns
    if (tensor.stride(0) < columns or tensor.untyped_storage().nbytes() < end * tensor.element_size()):
        raise ValueError("padded_store requires private storage through the final 32-key tile")


@triton.jit
def _mask_stats(MASK, FLAG, STATS, N, TILES: tl.constexpr, STRIDE: tl.constexpr,
                CONDITIONAL: tl.constexpr, EXPECTED: tl.constexpr,
                B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    enabled = True
    if CONDITIONAL:
        enabled = tl.load(FLAG) == EXPECTED
    valid = (x < N) & enabled
    live = tl.load(MASK + (x // TILES) * STRIDE + x % TILES, valid, other=0)
    tl.atomic_add(STATS, tl.sum(valid.to(tl.int64), 0))
    tl.atomic_add(STATS + 1, tl.sum((live != 0).to(tl.int64), 0))


@triton.jit
def _compact_kernel(
    SCORES, GATE, CAND_SCORES, CAND_INDICES, COUNTS,
    S, START,
    CAPACITY: tl.constexpr,
    BS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    gate = tl.load(GATE + row)
    old_count = tl.load(COUNTS + row).to(tl.int64)
    # Bound the live prefix/scatter vectors: an 8192-wide scan overflows UB on
    # the tested 950 compiler. A row stays owned by this program across chunks.
    for base in range(0, S, BS):
        col = tl.cast(base, tl.int64) + tl.arange(0, BS).to(tl.int64)
        score = tl.load(SCORES + row * tl.cast(S, tl.int64) + col, col < S,
                        other=-float("inf"))
        keep = (col < S) & (tl.abs(score) < float("inf")) & (score >= gate)
        prefix = tl.cumsum(keep.to(tl.int32), axis=0).to(tl.int64)
        position = old_count + prefix - 1
        write = keep & (position >= 0) & (position < CAPACITY)
        offset = row * CAPACITY + position
        tl.store(CAND_SCORES + offset, score, write)
        tl.store(CAND_INDICES + offset, tl.cast(START, tl.int64) + col, write)
        old_count += tl.sum(keep.to(tl.int32), axis=0).to(tl.int64)
    tl.store(COUNTS + row, old_count)


def compact_block(scores, gate, start, candidate_scores, candidate_indices, counts, capacity):
    """Append finite scores >= gate to fixed-capacity row buffers in place.

    Buffers have shape [R,capacity], with FP32 scores and INT32/INT64 indices;
    counts is INT32/INT64 [R], initialized by the caller to nonnegative values.
    Counts retain the untruncated total (use INT64 if INT32 might overflow).
    Keys are start+j. Rows preserve input order; this is not a top-k sort.
    Only the current [R,S] block is scanned, using one program per row.
    Returns None. Launches on shared buffers must run sequentially, without
    concurrent writers. INT32 candidate indices require keys to fit INT32.
    """
    if scores.ndim != 2:
        raise ValueError("scores must have rank 2")
    if not isinstance(capacity, int) or capacity < 0:
        raise ValueError("capacity must be a nonnegative integer")
    if not isinstance(start, int):
        raise ValueError("start must be an integer")
    rows, size = scores.shape
    device = scores.device
    _tensor(scores, (rows, size), (torch.float32,), device, "scores")
    _tensor(gate, (rows,), (torch.float32,), device, "gate")
    _tensor(candidate_scores, (rows, capacity), (torch.float32,), device, "candidate_scores")
    _tensor(candidate_indices, (rows, capacity), (torch.int32, torch.int64), device, "candidate_indices")
    _tensor(counts, (rows,), (torch.int32, torch.int64), device, "counts")
    if rows == 0 or size == 0:
        return None
    _compact_kernel[(rows,)](
        scores, gate, candidate_scores, candidate_indices, counts,
        size, start, CAPACITY=capacity, BS=min(1024, triton.next_power_of_2(size)),
    )
    return None
