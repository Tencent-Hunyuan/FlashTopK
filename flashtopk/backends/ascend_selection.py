"""Allocation-free, device-only canonical pair selection for Triton Ascend.

Order is finite score descending, integer key ascending; nonfinite scores and
negative keys are invalid and become (-inf, -1). Signed zero compares equal,
but the selected score's original bits are retained. Duplicate pairs are stable.

``workspace_shape(rows, width)`` describes EACH of four externally allocated
scratch tensors: two FP32 score buffers and two INT32 key buffers. Scratch must
not alias inputs/outputs or each other. Outputs may alias inputs: the first
kernel finishes reading inputs before the output-copy kernel is launched.
An arena reserved for a larger width can be reused by reshaping each flat
buffer's first R*P elements to (R,P) for the current width. No clearing is
needed between calls; initialization overwrites the entire current padded shape.
No allocations, torch operators, device scalar reads, or synchronization occur
in select_into. Python loops depend only on tensor metadata.

32-byte-aligned scratch bases (including ordinary NPU allocations and flat
arena prefixes) use kernels with exclusive cache-line ownership, without
cross-block locks. This path supports GLOBAL and RELAXED NPUGraph capture.
Unaligned scratch retains compiler-managed synchronization; capture support
then depends on that compiler's launcher. Output bases/row strides may be
unaligned: the final copy partitions actual physical cache lines instead.

Each 128-element tile is ranked in 16-by-128 comparison blocks, then sorted
runs merge by parallel binary search, retaining at most K entries per run.
There are 2 + log2(P/128) launches for padded width P and 16*R*P scratch
bytes in total. No intermediate comparison tensor grows with input width or K.
"""

import torch
import triton
import triton.language as tl

__all__ = ["workspace_shape", "select_into"]
_TILE = 128


@triton.jit
def _score_key(s):
    # Integer comparisons also order subnormals exactly on flush-to-zero hardware.
    bits = s.to(tl.uint32, bitcast=True)
    bits = tl.where((bits & 0x7fffffff) == 0, 0, bits)
    return tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)


@triton.jit
def _finite(s):
    return (s.to(tl.uint32, bitcast=True) & 0x7fffffff) < 0x7f800000


@triton.jit
def _before(a, ai, b, bi):
    # Invalid entries sort after every valid key, including negative scores.
    ak = _score_key(a)
    bk = _score_key(b)
    return ((ai >= 0) & (bi < 0)) | ((ai >= 0) == (bi >= 0)) & (
        (ak > bk) | ((ak == bk) & (ai < bi)))


@triton.jit
def _local(S, I, A, B, COUNTS, ACTIVE, N: tl.constexpr, P: tl.constexpr,
           SS: tl.constexpr, IS: tl.constexpr, SHARED: tl.constexpr,
           IMPLICIT: tl.constexpr, BASE: tl.constexpr, HAS_COUNTS: tl.constexpr,
           HAS_ACTIVE: tl.constexpr, T: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    enabled = True
    if HAS_ACTIVE:
        enabled = tl.load(ACTIVE + row) != 0
    count = N
    if HAS_COUNTS:
        count = tl.minimum(N, tl.load(COUNTS + row))
    other_pos = tile * T + tl.arange(0, T)
    os = tl.load(S + row * SS + other_pos, (other_pos < N) & enabled, other=0.)
    if IMPLICIT:
        oi = other_pos + BASE
    else:
        oi = tl.load(I + (0 if SHARED else row * IS) + other_pos,
                     (other_pos < N) & enabled, other=-1).to(tl.int32)
    valid = enabled & (other_pos < count) & (oi >= 0) & _finite(os)
    os = tl.where(valid, os, -float("inf"))
    oi = tl.where(valid, oi, -1)
    # 16 x 128 comparisons per subtile keep the live tensor bounded.
    for sub in range(T // 16):
        pos = tile * T + sub * 16 + tl.arange(0, 16)
        s = tl.load(S + row * SS + pos, (pos < N) & enabled, other=0.)
        if IMPLICIT:
            idx = pos + BASE
        else:
            idx = tl.load(I + (0 if SHARED else row * IS) + pos,
                          (pos < N) & enabled, other=-1).to(tl.int32)
        good = enabled & (pos < count) & (idx >= 0) & _finite(s)
        s = tl.where(good, s, -float("inf"))
        idx = tl.where(good, idx, -1)
        earlier = _before(os[None, :], oi[None, :], s[:, None], idx[:, None])
        equal = (_score_key(os[None, :]) == _score_key(s[:, None])) & (oi[None, :] == idx[:, None])
        rank = tl.sum((earlier | (equal & (other_pos[None, :] < pos[:, None]))).to(tl.int32), 1)
        dst = row * P + tile * T + rank
        tl.store(A + dst, s)
        tl.store(B + dst, idx)


@triton.jit
def _merge(A, B, C, D, P: tl.constexpr, RUN: tl.constexpr,
           K: tl.constexpr, STEPS: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    group = x // (2 * RUN) * (2 * RUN)
    rank = x % (2 * RUN)
    size: tl.constexpr = min(RUN, K)
    valid = (x < P) & (rank < min(2 * RUN, K))
    lo = tl.maximum(0, rank - size)
    hi = tl.minimum(rank, size)
    # Merge-path partition: find how many left items precede output rank.
    # Each program gathers its own contiguous output range; no shared scatter.
    for _ in range(STEPS):
        mid = (lo + hi) // 2
        prev_right = rank - mid - 1
        probe = valid & (lo < hi) & (mid < size) & (prev_right >= 0) & (prev_right < size)
        ls = tl.load(A + row * P + group + mid, probe, other=-float("inf"))
        li = tl.load(B + row * P + group + mid, probe, other=-1)
        rs = tl.load(A + row * P + group + RUN + prev_right, probe, other=-float("inf"))
        ri = tl.load(B + row * P + group + RUN + prev_right, probe, other=-1)
        equal = (_score_key(ls) == _score_key(rs)) & (li == ri)
        advance = (mid < size) & (prev_right >= 0) & (_before(ls, li, rs, ri) | equal)
        lo = tl.where(advance & (lo < hi), mid + 1, lo)
        hi = tl.where(~advance & (lo < hi), mid, hi)
    right = rank - lo
    ls = tl.load(A + row * P + group + lo, valid & (lo < size), other=-float("inf"))
    li = tl.load(B + row * P + group + lo, valid & (lo < size), other=-1)
    rs = tl.load(A + row * P + group + RUN + right, valid & (right < size), other=-float("inf"))
    ri = tl.load(B + row * P + group + RUN + right, valid & (right < size), other=-1)
    equal = (_score_key(ls) == _score_key(rs)) & (li == ri)
    left = (lo < size) & ((right >= size) | _before(ls, li, rs, ri) | equal)
    tl.store(C + row * P + x, tl.where(left, ls, rs), valid)
    tl.store(D + row * P + x, tl.where(left, li, ri), valid)


@triton.jit
def _copy(A, B, O, J, P: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          R: tl.constexpr, OS: tl.constexpr, JS: tl.constexpr,
          SHIFT_S: tl.constexpr, SHIFT_I: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    # Partition physical output addresses, including row gaps, on actual 32B
    # boundaries. Odd K and unaligned views cannot share a line across programs.
    ps = x - SHIFT_S
    pi = x - SHIFT_I
    sr, sc = ps // OS, ps % OS
    ir, ic = pi // JS, pi % JS
    sv = (ps >= 0) & (sr < R) & (sc < K)
    iv = (pi >= 0) & (ir < R) & (ic < K)
    s = tl.load(A + sr * P + sc, sv & (sc < N), other=-float("inf"))
    i = tl.load(B + ir * P + ic, iv & (ic < N), other=-1)
    tl.store(O + ps, s, sv)
    tl.store(J + pi, i, iv)


def workspace_shape(rows, width):
    """Shape of each ping-pong buffer, including padding for empty inputs."""
    if rows < 0 or width < 0:
        raise ValueError("rows and width must be nonnegative")
    return (rows, max(_TILE, triton.next_power_of_2(width)))


def _check(t, shape, dtype, device, name):
    if tuple(t.shape) != tuple(shape) or t.dtype not in dtype or t.device != device:
        raise ValueError(f"{name} must have shape {shape}, dtype {dtype}, device {device}")
    if t.ndim and t.stride(-1) != 1:
        raise ValueError(f"{name} must have unit last stride")
    if t.ndim == 2 and t.stride(0) < t.shape[1]:
        raise ValueError(f"{name} rows must not overlap")


def select_into(scores, indices, k, out_scores, out_indices,
                scratch_scores_a, scratch_indices_a, scratch_scores_b,
                scratch_indices_b, *, counts=None, row_active=None, index_base=0):
    """Select into FP32/INT32 [R,K] outputs and return that same output pair.

    scores is FP32 [R,N]. indices is None (key=index_base+column), INT32
    [N] (shared keys), or INT32 [R,N]. All tensors live on the same NPU.
    Row-strided input/output views are accepted, with unit column stride.
    Optional counts INT32 [R] masks columns >= counts[row]. Optional bool or
    INT32 row_active [R] makes inactive rows entirely invalid. K is 1..4096
    and may exceed N; missing output entries are (-inf,-1). Scratch tensors
    must be contiguous with workspace_shape(R,N), and are overwritten.
    """
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 4096:
        raise ValueError("k must be an integer in [1, 4096]")
    if scores.ndim != 2 or scores.device.type != "npu":
        raise ValueError("scores must be a rank-two NPU tensor")
    rows, width = scores.shape
    device = scores.device
    _check(scores, (rows, width), (torch.float32,), device, "scores")
    if not isinstance(index_base, int) or index_base < 0 or index_base + width > 2**31:
        raise ValueError("implicit indices must fit nonnegative INT32")
    if indices is not None:
        shape = (width,) if indices.ndim == 1 else (rows, width)
        _check(indices, shape, (torch.int32,), device, "indices")
    _check(out_scores, (rows, k), (torch.float32,), device, "out_scores")
    _check(out_indices, (rows, k), (torch.int32,), device, "out_indices")
    shape = workspace_shape(rows, width)
    for name, t, dt in (("scratch_scores_a", scratch_scores_a, torch.float32),
                        ("scratch_scores_b", scratch_scores_b, torch.float32),
                        ("scratch_indices_a", scratch_indices_a, torch.int32),
                        ("scratch_indices_b", scratch_indices_b, torch.int32)):
        _check(t, shape, (dt,), device, name)
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if counts is not None:
        _check(counts, (rows,), (torch.int32,), device, "counts")
    if row_active is not None:
        _check(row_active, (rows,), (torch.bool, torch.int32), device, "row_active")
    if rows == 0:
        return out_scores, out_indices
    padded = shape[1]
    a, b = scratch_scores_a, scratch_indices_a
    c, d = scratch_scores_b, scratch_indices_b
    # Local tiles and merge output chunks each own 128 consecutive scratch
    # elements. With aligned bases and P a multiple of 128, programs cannot
    # share a 32B line. Prevent compiler sub-block splitting of those owners.
    private = all(t.data_ptr() % 32 == 0 for t in (a, b, c, d))
    options = dict(disable_auto_inject_block_sync=True,
                   enable_auto_bind_sub_block=False) if private else {}
    _local[(padded // _TILE, rows)](
        scores, indices, a, b, counts, row_active, width, padded,
        scores.stride(0), indices.stride(0) if indices is not None else 0,
        indices is not None and indices.ndim == 1, indices is None, index_base,
        counts is not None, row_active is not None, _TILE, **options)
    run = _TILE
    while run < padded:
        _merge[(triton.cdiv(padded, 128), rows)](
            a, b, c, d, padded, run, k, min(run, k).bit_length(), 128, **options)
        a, c, b, d = c, a, d, b
        run *= 2
    shift_s = (out_scores.data_ptr() % 32) // 4
    shift_i = (out_indices.data_ptr() % 32) // 4
    output_elements = max(rows * out_scores.stride(0) + shift_s,
                          rows * out_indices.stride(0) + shift_i)
    _copy[(triton.cdiv(output_elements, 128),)](
        a, b, out_scores, out_indices, padded, width, k,
        rows, out_scores.stride(0), out_indices.stride(0), shift_s, shift_i, 128,
        disable_auto_inject_block_sync=True, enable_auto_bind_sub_block=False)
    return out_scores, out_indices
