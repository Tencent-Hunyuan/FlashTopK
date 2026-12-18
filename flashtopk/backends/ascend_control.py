"""Allocation-free, device-only Ascend candidate pipeline control.

All outputs are supplied by the caller. Launches on a stream must be serialized.
Window/status/health vectors are contiguous; matrix row and column strides are
honored. No tensor values are read by Python and importing does not initialize NPU.
On 950, use_simt selects native atomics instead of SIMD lowering that injects
cross-block locks with synchronous host initialization.
"""

import triton
import triton.language as tl

__all__ = ["validate_windows", "triage", "scatter_recovery", "aggregate_health",
           "sample_gate", "adaptive_decide"]


@triton.jit
def _windows(KS, KE, OKS, OKE, STATUS, R: tl.constexpr, L: tl.constexpr,
             B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    lo = tl.load(KS + r, r < R, other=0).to(tl.int64)
    hi = tl.load(KE + r, r < R, other=0).to(tl.int64)
    bad = (r < R) & ((lo < 0) | (hi < lo) | (hi > L))
    tl.store(OKS + r, tl.where(bad, 0, lo), r < R)
    tl.store(OKE + r, tl.where(bad, 0, hi), r < R)
    tl.atomic_add(STATUS, tl.sum(bad.to(tl.int64), 0))


def validate_windows(ks, ke, length, out_ks, out_ke, status, use_simt=False):
    """Sanitize invalid half-open windows to (0,0); add bad rows to status[0]."""
    if length < 0:
        raise ValueError("length must be nonnegative")
    if ks.numel():
        _windows[(triton.cdiv(ks.numel(), 256),)](
            ks, ke, out_ks, out_ke, status, ks.numel(), length, 256,
            **({"compile_mode": "simt_only"} if use_simt else {}))


@triton.jit
def _init_map(MAP, R: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(MAP + r, -1, r < R)


@triton.jit
def _triage(C, IDX, KS, KE, MAP, H, INVERSE, R: tl.constexpr, K: tl.constexpr,
            CAP: tl.constexpr, IS0: tl.constexpr, IS1: tl.constexpr,
            B: tl.constexpr, HAS_INVERSE: tl.constexpr):
    lane = tl.arange(0, B)
    col = tl.arange(0, 64)
    nb = tl.full((), 0, tl.int64)
    no = tl.full((), 0, tl.int64)
    nu = tl.full((), 0, tl.int64)
    maximum = tl.full((), 0, tl.int64)
    for start in range(0, R, B):
        r = start + lane
        count = tl.load(C + r, r < R, other=0).to(tl.int64)
        lo = tl.load(KS + r, r < R, other=0).to(tl.int64)
        hi = tl.load(KE + r, r < R, other=0).to(tl.int64)
        valid = tl.full((B,), 0, tl.int32)
        for base in range(0, K, 64):
            j = base + col
            idx = tl.load(IDX + r[:, None].to(tl.int64) * IS0 + j[None, :] * IS1,
                          (r[:, None] < R) & (j[None, :] < K), other=-1)
            valid += tl.sum((idx >= 0).to(tl.int32), 1)
        overflow = (r < R) & (count > CAP)
        under = (r < R) & (valid < tl.minimum(K, tl.maximum(hi - lo, 0)))
        bad = overflow | under
        rank = tl.cumsum(bad.to(tl.int32), 0) - 1
        # Keep only the small recovery prefix until the final count is known.
        tl.store(MAP + nb + rank, r, bad & (nb + rank < 64))
        if HAS_INVERSE:
            tl.store(INVERSE + r, tl.where(bad, nb + rank, -1), r < R)
        nb += tl.sum(bad.to(tl.int64), 0)
        no += tl.sum(overflow.to(tl.int64), 0)
        nu += tl.sum(under.to(tl.int64), 0)
        maximum = tl.maximum(maximum, tl.max(count, 0))
    if nb > 64:
        for start in range(0, R, B):
            r = start + lane
            tl.store(MAP + r, r, r < R)
            if HAS_INVERSE:
                tl.store(INVERSE + r, r, r < R)
    tl.store(H + 0, no)
    tl.store(H + 1, nu)
    tl.store(H + 2, tl.where(nb == 0, 0, tl.where(nb <= 64, 1, 2)))
    tl.store(H + 3, maximum)
    tl.store(H + 7, nb)


def triage(counts, selected_indices, ks, ke, cap, row_map, health, inverse_map=None):
    """Overwrite local health[0,1,2,3,7] and the packed recovery map.

    Mode 0 has no bad rows, mode 1 packs <=64 bad rows in ascending order,
    mode 2 maps every row to itself. Other health slots are preserved.
    """
    rows, k = selected_indices.shape
    if rows:
        _init_map[(triton.cdiv(rows, 256),)](row_map, rows, 256)
    _triage[(1,)](counts, selected_indices, ks, ke, row_map, health, inverse_map,
                  rows, k, cap, *selected_indices.stride(), 64, inverse_map is not None)


@triton.jit
def _scatter(S, I, MAP, OS, OI, R: tl.constexpr, N: tl.constexpr,
             K: tl.constexpr, SS0: tl.constexpr, SS1: tl.constexpr,
             IS0: tl.constexpr, IS1: tl.constexpr, OS0: tl.constexpr,
             OS1: tl.constexpr, OI0: tl.constexpr, OI1: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1) * 256 + tl.arange(0, 256)
    target = tl.load(MAP + row).to(tl.int64)
    valid = (target >= 0) & (target < N) & (j < K)
    s = tl.load(S + row * SS0 + j * SS1, valid, other=0)
    i = tl.load(I + row * IS0 + j * IS1, valid, other=-1)
    tl.store(OS + target * OS0 + j * OS1, s, valid)
    tl.store(OI + target * OI0 + j * OI1, i, valid)


def scatter_recovery(scores, indices, row_map, out_scores, out_indices, inverse_map=None):
    """Copy recovery slot i to output row row_map[i]; ignore invalid targets.

    inverse_map, when supplied, maps each destination row to a source slot.
    Source and destination buffers may have different row counts.
    """
    rows, k = scores.shape
    if inverse_map is not None:
        if not out_scores.is_contiguous() or not out_indices.is_contiguous():
            raise ValueError("inverse-map recovery requires contiguous outputs")
        for source, target in ((scores, out_scores), (indices, out_indices)):
            target_rows = target.shape[0]
            offset = (target.data_ptr() % 32) // target.element_size()
            if target_rows and k:
                _recover_flat[(triton.cdiv(target_rows * k + offset, 256),)](
                    source, inverse_map, target, rows, target_rows, k, *source.stride(), offset, 256,
                    disable_auto_inject_block_sync=True, enable_auto_bind_sub_block=False)
        return
    if rows and k:
        _scatter[(rows, triton.cdiv(k, 256))](
            scores, indices, row_map, out_scores, out_indices, rows,
            out_scores.shape[0], k, *scores.stride(), *indices.stride(),
            *out_scores.stride(), *out_indices.stride())


@triton.jit
def _recover_flat(SOURCE, INVERSE, OUT, SOURCE_ROWS, TARGET_ROWS, K: tl.constexpr,
                  S0: tl.constexpr, S1: tl.constexpr, OFFSET: tl.constexpr, B: tl.constexpr):
    # Blocks own aligned physical output cache lines, including when a query
    # chunk starts at an unaligned row. Only the rows marked by triage change.
    x = tl.program_id(0) * B + tl.arange(0, B).to(tl.int64) - OFFSET
    valid = (x >= 0) & (x < TARGET_ROWS * K)
    row, col = x // K, x % K
    slot = tl.load(INVERSE + row, valid, other=-1)
    valid = valid & (slot >= 0) & (slot < SOURCE_ROWS)
    value = tl.load(SOURCE + slot.to(tl.int64) * S0 + col * S1, valid, other=0.)
    tl.store(OUT + x, value, valid)


@triton.jit
def _aggregate(LOCAL, TOTAL):
    i = tl.arange(0, 8)
    x = tl.load(LOCAL + i)
    tl.atomic_add(TOTAL + i, x, i != 3)
    tl.atomic_max(TOTAL + 3, tl.load(LOCAL + 3))


def aggregate_health(local, health, use_simt=False):
    """Accumulate eight counters, using maximum for slot 3 (candidate peak)."""
    _aggregate[(1,)](local, health, **({"compile_mode": "simt_only"} if use_simt else {}))


@triton.jit
def _gate(S, KS, KE, OUT, N: tl.constexpr, K: tl.constexpr,
          SS0: tl.constexpr, SS1: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, B)
    x = tl.load(S + r.to(tl.int64) * SS0 + j * SS1, j < N, other=-float("inf")).to(tl.float32)
    usable = (j < N) & (x > -float("inf")) & (x < float("inf"))
    n = tl.sum(usable.to(tl.int32), 0)
    width = tl.load(KE + r).to(tl.int64) - tl.load(KS + r).to(tl.int64)
    width_safe = tl.maximum(width, 1)
    rank = tl.minimum(N, tl.maximum(1, (2 * K * n.to(tl.int64) + width_safe - 1) // width_safe))
    enough = n >= rank
    bits = x.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    prefix = tl.full((), 0, tl.uint32)
    active = usable
    for shift in range(31, -1, -1):
        bit = tl.full((), 1, tl.uint32) << shift
        upper = active & ((ordered & bit) != 0)
        count = tl.sum(upper.to(tl.int32), 0)
        take = count >= rank
        active = active & tl.where(take, (ordered & bit) != 0, (ordered & bit) == 0)
        rank = tl.where(take, rank, rank - count)
        prefix = prefix | tl.where(take, bit, 0)
    raw = tl.where((prefix & 0x80000000) != 0, prefix ^ 0x80000000, ~prefix)
    gate = raw.to(tl.float32, bitcast=True)
    tl.store(OUT + r, tl.where((n == 0) | (~enough) | (width <= K), -float("inf"), gate))


def sample_gate(scores, ks, ke, k, out_gate):
    """Write a sampled kth-rank heuristic, using exact float radix selection.

    Rank is ceil(2*k*finite_samples/window_width), clamped to [1,S], matching
    the candidate pipeline's oversampled gate. Insufficient finite samples
    and windows no longer than k disable filtering with -inf.
    """
    rows, samples = scores.shape
    if rows:
        _gate[(rows,)](scores, ks, ke, out_gate, samples, k, *scores.stride(),
                       triton.next_power_of_2(max(samples, 1)))


@triton.jit
def _adaptive(M16, M24, KS, KE, FLAG, EST, R: tl.constexpr, T: tl.constexpr,
              START: tl.constexpr, SIZE: tl.constexpr, L: tl.constexpr,
              A0: tl.constexpr, A1: tl.constexpr, B0: tl.constexpr, B1: tl.constexpr,
              P16: tl.constexpr, C16: tl.constexpr, B16: tl.constexpr,
              P24: tl.constexpr, C24: tl.constexpr, B24: tl.constexpr,
              TH: tl.constexpr):
    lane = tl.arange(0, 256)
    denom = tl.full((), 0, tl.float32)
    s16 = tl.full((), 0, tl.float32)
    s24 = tl.full((), 0, tl.float32)
    work = tl.full((), 0, tl.float32)
    for base in range(0, R, 256):
        r = base + lane
        lo = tl.load(KS + r, r < R, other=0).to(tl.int64)
        hi = tl.load(KE + r, r < R, other=0).to(tl.int64)
        work += tl.sum(tl.maximum(0, tl.minimum(hi, L) - tl.maximum(lo, 0)).to(tl.float32), 0)
    for base in range(0, R * T, 256):
        i = base + lane
        r = i // T
        t = i % T
        lo = tl.load(KS + r, i < R * T, other=0).to(tl.int64)
        hi = tl.load(KE + r, i < R * T, other=0).to(tl.int64)
        start = START + t * 32
        end = tl.minimum(start + 32, tl.minimum(START + SIZE, L))
        valid = ((i < R * T) & (hi > lo) & (start < end)
                 & (start < hi) & (end > lo) & (end > 0))
        a = tl.load(M16 + r.to(tl.int64) * A0 + t * A1, i < R * T, other=0)
        b = tl.load(M24 + r.to(tl.int64) * B0 + t * B1, i < R * T, other=0)
        denom += tl.sum(valid.to(tl.float32), 0)
        s16 += tl.sum((valid & (a != 0)).to(tl.float32), 0)
        s24 += tl.sum((valid & (b != 0)).to(tl.float32), 0)
    rate16 = s16 / tl.maximum(denom, 1)
    rate24 = s24 / tl.maximum(denom, 1)
    cost16 = P16 * (16 * 131072) / tl.maximum(work, 1) + C16 + B16 * rate16
    cost24 = P24 * (16 * 131072) / tl.maximum(work, 1) + C24 + B24 * rate24
    ok16 = (denom > 0) & (rate16 <= TH) & (cost16 <= 1)
    ok24 = (denom > 0) & (rate24 <= TH) & (cost24 <= 1)
    use16 = ok16 & ((~ok24) | (cost16 <= cost24))
    flag = tl.where(use16, 1, tl.where(ok24, 2, 0))
    tl.store(FLAG, flag)
    tl.store(EST, tl.where(use16, rate16, tl.where(ok24, rate24, 1.0)))


def adaptive_decide(mask16, mask24, ks, ke, probe_start, probe_size, length,
                    costs16, costs24, threshold, flag, estimate):
    """Choose 0/off, 1/16 columns, 2/24 columns; estimate is chosen survival.

    Masks have one element per 32-key tile. Costs are host (p,c,b) triples;
    each prediction is p*(16*131072)/window_work + c + b*survival.
    A plan must meet both survival <= threshold and predicted cost <= 1.
    Ties favor 16 columns. Disabled estimates are 1.
    """
    rows, tiles = mask16.shape
    if mask24.shape != mask16.shape or tiles != triton.cdiv(probe_size, 32):
        raise ValueError("masks must match [rows, ceil(probe_size/32)]")
    if not tiles:
        # Avoid division by zero even in an empty compile-time loop body.
        raise ValueError("probe_size must be positive")
    _adaptive[(1,)](mask16, mask24, ks, ke, flag, estimate, rows, tiles,
                       probe_start, probe_size, length, *mask16.stride(),
                       *mask24.stride(), *costs16, *costs24, threshold)
