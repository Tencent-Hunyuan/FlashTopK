"""Allocation-free launch helpers for Ascend's planned execution path."""

import triton
import triton.language as tl


@triton.jit
def _positions(P, S: tl.constexpr, L, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B).to(tl.int64)
    tl.store(P + x, (2 * x + 1) * L // (2 * S), x < S)


def positions_into(out, length):
    if out.numel():
        _positions[(triton.cdiv(out.numel(), 256),)](out, out.numel(), length, 256,
                                                  disable_auto_inject_block_sync=out.data_ptr() % 32 == 0)


@triton.jit
def _plan(Q, W, P, F, E, SAFE, COLS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, 32)
    d = tl.arange(0, 128)
    q = tl.load(Q + row * 4096 + h[:, None] * 128 + d[None, :]).to(tl.float32)
    w = tl.load(W + row * 32 + h)
    qa, wa = tl.abs(q), tl.abs(w)
    qok = (qa <= 2.**30) & ((qa == 0) | (qa >= 2.**-30))
    wok = (wa <= 2.**30) & ((wa == 0) | (wa >= 2.**-30))
    safe = (tl.sum(tl.sum(qok.to(tl.int32), 1), 0) == 4096) & (tl.sum(wok.to(tl.int32), 0) == 32)
    x = tl.where(safe, q, 0.)
    weight = tl.where(safe, w, 0.)
    norm = tl.sqrt(tl.sum(x * x, 1))
    omitted = h >= COLS - 2
    residual = tl.sum(tl.where(omitted, tl.maximum(weight, 0.) * norm, 0.), 0)
    mass = tl.sum(tl.abs(weight) * tl.sum(tl.abs(x), 1), 0)
    negative = tl.where(omitted & (weight < 0.), -weight, 0.)
    aggregate = tl.sum(negative[:, None] * x, 0)
    hi = aggregate.to(tl.bfloat16)
    lo = (aggregate - hi.to(tl.float32)).to(tl.bfloat16)
    aggregate_mass = tl.sum(negative * tl.sum(tl.abs(x), 1), 0)
    split_mass = tl.sum(tl.abs(hi.to(tl.float32)) + tl.abs(lo.to(tl.float32)), 0)
    gamma = (128 * 2.**-24) / (1 - 128 * 2.**-24)
    quant_guard = (2.**-14 + 4 * 2.**-24) * aggregate_mass
    allowance = (residual + quant_guard + 64 * gamma * (mass + aggregate_mass + split_mass + residual)
                 + 2.**-80) * (1 + 4 * gamma)
    safe = safe & (allowance < float("inf"))
    # ReLU is subadditive: negative heads can share one aggregate, represented
    # as BF16 hi/lo rows. Omitted positives use a Cauchy-Schwarz allowance.
    operand = tl.where(safe & (h[:, None] < COLS - 2), x, 0.)
    operand = tl.where(safe & (h[:, None] == COLS - 2), hi.to(tl.float32)[None, :], operand)
    operand = tl.where(safe & (h[:, None] == COLS - 1), lo.to(tl.float32)[None, :], operand)
    folded = tl.where(safe & (h < COLS - 2), weight, 0.)
    folded = tl.where((h >= COLS - 2) & (h < COLS), 1., folded)
    tl.store(P + row * COLS * 128 + h[:, None] * 128 + d[None, :], operand.to(tl.bfloat16), h[:, None] < COLS)
    tl.store(F + row * COLS + h, folded, h < COLS)
    tl.store(E + row, tl.where(safe, allowance, float("inf")))
    tl.store(SAFE + row, safe)


def plan_into(q, weights, out):
    p, folded, allowance, safe = out
    if q.shape[0]:
        private_lines = (safe.element_size() == 4 and p.data_ptr() % 32 == 0
                         and folded.data_ptr() % 32 == 0 and folded.stride(0) % 8 == 0)
        _plan[(q.shape[0],)](q, weights, p, folded, allowance, safe, p.shape[1],
                            enable_fp_fusion=False, disable_auto_inject_block_sync=private_lines,
                            enable_auto_bind_sub_block=False)


@triton.jit
def _record_flag(FLAG, CALL):
    tl.store(CALL, tl.maximum(tl.load(CALL), tl.load(FLAG)))


def record_flag(flag, call):
    _record_flag[(1,)](flag, call, disable_auto_inject_block_sync=True)


@triton.jit
def _last_column(V, G, R, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(G + row, tl.load(V + row.to(tl.int64) * K + K - 1,
                             row < R, other=-float("inf")), row < R)


def last_column_into(values, gate):
    if values.shape[0]:
        _last_column[(triton.cdiv(values.shape[0], 256),)](
            values, gate, values.shape[0], values.shape[1], 256,
            disable_auto_inject_block_sync=gate.data_ptr() % 32 == 0)


@triton.jit
def _pack(A, AI, B, BI, V, I, R, K: tl.constexpr, BS: tl.constexpr):
    x = tl.program_id(0) * BS + tl.arange(0, BS).to(tl.int64)
    row = x // (2 * K)
    col = x % (2 * K)
    source = row * K + col % K
    valid = x < R * 2 * K
    av = tl.load(A + source, valid, other=-float("inf"))
    ai = tl.load(AI + source, valid, other=-1)
    bv = tl.load(B + source, valid, other=-float("inf"))
    bi = tl.load(BI + source, valid, other=-1)
    tl.store(V + x, tl.where(col < K, av, bv), valid)
    tl.store(I + x, tl.where(col < K, ai, bi), valid)


def pack_merge_into(a, ai, b, bi, out, out_indices):
    if a.numel():
        _pack[(triton.cdiv(2 * a.numel(), 256),)](a, ai, b, bi, out, out_indices, a.shape[0], a.shape[1], 256,
                                                disable_auto_inject_block_sync=(out.data_ptr() % 32 == 0
                                                                               and out_indices.data_ptr() % 32 == 0))


@triton.jit
def _copy_contiguous_runtime(SRC, DST, N, OFFSET: tl.constexpr, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B).to(tl.int64) - OFFSET
    valid = (x >= 0) & (x < N)
    value = tl.load(SRC + x, valid, other=0.)
    tl.store(DST + x, value, valid)


def copy_into(src, dst):
    """Contiguous copy/cast without torch_npu's view-copy host preprocessing."""
    if src.numel() != dst.numel():
        raise ValueError("runtime copy sizes must match")
    if src.numel():
        if not src.is_contiguous() or not dst.is_contiguous():
            raise ValueError("runtime copy requires contiguous tensors")
        offset = (dst.data_ptr() % 32) // dst.element_size()
        _copy_contiguous_runtime[(triton.cdiv(src.numel() + offset, 256),)](src, dst, src.numel(), offset, 256,
                                                       disable_auto_inject_block_sync=True,
                                                       enable_auto_bind_sub_block=False)


@triton.jit
def _fill(DST, N, VALUE: tl.constexpr, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B).to(tl.int64)
    tl.store(DST + x, VALUE, x < N)


def fill_into(dst, value):
    if dst.numel():
        _fill[(triton.cdiv(dst.numel(), 256),)](dst, dst.numel(), value, 256,
                                              disable_auto_inject_block_sync=dst.data_ptr() % 32 == 0)
