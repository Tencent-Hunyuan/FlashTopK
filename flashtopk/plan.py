# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Adaptive key pruning's planner: a score upper bound per row, and the estimate that decides whether a call prunes.

A key can pass the gate only if its score does, so a cheap upper bound ``U >= s`` lets the selection skip every key
whose bound already fails the gate without changing a selected bit: the gate test ``fma(-inv, x, c0) < th + 1`` is
non-increasing in ``x``, so a bound that fails it means a score that fails it. The kept keys are scored in full by the
scan's own arithmetic (the refine kernels), so the candidates, and everything after them, are the scan's.

The bound, after DoSA (arXiv 2610.13990, sections 2.2-2.5), for a row with heads ``q_h`` and weights ``w_h`` and a key
``k`` with kv scale ``s_k``::

    U = s_k * (sum_{j in R} wt_j relu(q_j . k) - relu(a . k) + E ||k||)

* ``R`` holds ``r = 14`` retained heads: the strongest positive ones by ``w_h ||q_h||``, or every positive head and
  then the negative ones by ``|w_h| ||q_h|| min(p_h, 1 - p_h)`` when there are at most ``r`` positive heads (``p_h``:
  the head's activation rate on a key sample).
* An omitted positive head is projected onto the retained head it is most aligned with, ``q_h = alpha_h q_j + u_h``,
  ``alpha_h >= 0``. Then ``relu(q_h . k) <= alpha_h relu(q_j . k) + relu(u_h . k)``: ``w_h alpha_h`` folds into
  ``wt_j``, and the residuals are bounded together by ``sqrt(sum_{h,g} max(0, w_h u_h . w_g u_g)) ||k||`` (or ``sum_h
  w_h ||u_h|| ||k||`` when smaller).
* Omitted negative heads only subtract. Those active on at least half of the sample are aggregated, ``a = sum |w_h|
  q_h``; by subadditivity ``relu(a . k)`` is at most what they subtract. The aggregate goes to the kernels as two rows
  of the operand type, a high part and its rounding error; what is left of that error joins ``E``.
* ``E`` also carries the FP32 rounding of ``wt`` and ``a`` and ``SCREEN_ROUNDING`` of both sides' weight mass: the
  kernels' dot products and the scan's are both within ``(gamma_{H+1} + gamma_128 + 2u) s ||k|| M`` of exact.

Adaptive pruning estimates, before the scan, how much of the KV the refine would score: the refine scores a key for
all ``EST_GROUP`` rows of a row group once any of them keeps it, so the estimate is the share of the in-window sampled
keys whose bound passes the seed gate of some row of their group, pooled over the sampled groups (one in
``EST_GROUPS``, at most ``EST_MAX_GROUPS``). Trained rows keep nearly the same keys as their neighbors, untrained
ones do not, so one row's share says little about its group's: a group's union can be 2-3 times its rows' shares.
The call prunes when the estimate is at or below ``adaptive_threshold``, where pruning's predicted cost
(``PRUNE_COSTS``) meets the scan's, otherwise it scans every key. The GPU decides: the estimate never reaches the
host, both paths launch and the one not taken sees empty windows.
"""

from __future__ import annotations

import functools
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from .kernels import launch
from .kernels.common import PRUNE_COLS_24
from .kernels.prologue import EST_GROUP, EST_WORDS

# The pruning kernels' columns per row: the retained heads and the negative aggregate's two rows.
PRUNE_COLUMNS = 16

# Both sides' dot products are within (gamma_{H+1} + gamma_128 + 2u) of exact per unit of absolute weight mass times
# s ||k||; 2^-14 is about five times that at 64 heads.
SCREEN_ROUNDING = 2.0**-14

# FP32 planning (the kernels below) differs from the exact plan by at most ~gamma_33 of the absolute weight mass
# in the folded weights, the residuals and the aggregate; 2^-17 of that mass covers it four times over.
_PLAN_ROUNDING = 2.0**-17
_PLAN_SAMPLES = 256
# One row group (EST_GROUP rows: the refine's, a key is scored for the whole group or not at all) in this many makes
# the estimate, which so plans one row in EST_GROUPS, and at most EST_MAX_GROUPS groups spread over the call (their
# planning is the estimate's cost). An estimate row leaves two 256-bit masks over the sample keys
# (EST_WORDS words): in its window, and past its seed gate.
EST_GROUPS = 16
EST_MAX_GROUPS = 128
assert EST_WORDS == 2 * (_PLAN_SAMPLES // 32)


# estimate and gated are runtime values with no specialization, so the estimate's rows (estimate set), the rest of an
# adaptive plan (gated) and a whole plan run one compiled kernel: on SM90, Triton's code for a constant step and for a
# constant gate planned FP8 aggregate rows and allowances differently (survival estimates up to 5x off, and twice the
# refine work).
@triton.jit
def _operand_row(row, col, LAYOUT: tl.constexpr, NCOL: tl.constexpr, HAS_LIN: tl.constexpr):
    """Where row `row`, column `col` of the pruning operand goes:
    - SM100 (LAYOUT 1): 8-row blocks of (8 * NCOL + 16) when HAS_LIN (16-col N=144, FP8 24-col N=208)
      with cols 0..NCOL-1 in pair order and cols NCOL..NCOL+1 (lin_hi, lin_lo) appended;
      or 8-row blocks of (8 * NCOL) when not HAS_LIN (BF16 24-col N=192).
    - SM90 (LAYOUT 2): 16-row tiles permuted by prune_sm90.n_of."""
    if LAYOUT == 1:
        wg = row // 8
        lr = row % 8
        p = lr // 2
        pr = lr % 2
        main_off = p * (2 * NCOL) + col * 2 + pr
        if HAS_LIN:
            lin_off = 8 * NCOL + p * 4 + (col - NCOL) * 2 + pr
            return wg * (8 * NCOL + 16) + tl.where(col < NCOL, main_off, lin_off)
        return wg * (8 * NCOL) + main_off
    else:
        r = row % 16
        return (row // 16) * 256 + 64 * (r % 4) + 8 * (col // 2) + 2 * (r // 4) + col % 2


@triton.jit
def _estimate_row(row, G: tl.constexpr, stride):
    """Whether `row` is in one of the estimate's row groups (the first of every `stride` groups of G rows)."""
    return (row // G) % stride == 0


@triton.jit(do_not_specialize=["estimate", "gated", "stride", "target_flag", "skip_est", "write_plan"])
def _plan_kernel(
    Q,  # [num_q, H, 128] fp8 or bf16
    W,  # [num_q, H] fp32
    KS,  # [S, 128] fp8 or bf16 sample keys
    KSCALE,  # [S] fp32 their kv scales (ones for bf16)
    KNSC,  # [S] fp32 their scale * ||k|| (_key_norm_kernel)
    COLS,  # [S] int32 their positions
    STARTS,
    ENDS,
    ORIGIN,  # [num_q] the seed gate's bucket map, as the scan reads it
    INV,
    TH,
    QS,  # [padded * q_rows_per_q, 128] fp8 or bf16 out: the pruning kernels' operand (_operand_row)
    WS,  # [num_q, w_cols] fp32 out (R + 2, or R + 6 padded with lin scales when has_lin)
    ALLOW,  # [num_q] fp32 out
    EST,  # [estimate rows, EST_WORDS] int32 out: per estimate row, its in-window and past-the-gate sample masks
    FLAG,  # [1] int32, gated only: must equal target_flag for this plan to run
    num_q,
    padded,  # rows of the operand, num_q rounded up to its row group; the rows past num_q are zeroed
    total_pids,  # logical row count (est_rows for estimate, padded otherwise)
    rounding,
    estimate,  # nonzero: the estimate's rows only (program p is row p % G of estimate group p // G); else every row
    gated,  # nonzero: run only when FLAG == target_flag
    stride,  # the estimate's groups: one in this many (estimate_stride)
    target_flag,  # FLAG value that enables this gated plan (1 for 16-col, 2 for 24-col)
    skip_est,  # nonzero: skip estimate rows already written in the estimate pass
    write_plan,  # nonzero: write QS/WS/ALLOW (0 for estimate-only 24-col pass sharing the operand buffer)
    H: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    ACT_S: tl.constexpr,
    G: tl.constexpr,
    BF16: tl.constexpr,  # bf16 operands: the aggregate as two bf16 rows (scale 1)
    LAYOUT: tl.constexpr,  # the operand's layout (_operand_row)
    HOIST_K: tl.constexpr,  # hoist shared k_samples/cols outside persistent row loop (big win on BF16)
    FINISH: tl.constexpr,  # SM100 FP8 finish pass skips the rows already written by the estimate.
):
    if FINISH:
        if tl.load(FLAG) != 1:
            return
    elif gated != 0:
        if tl.load(FLAG) != target_flag:
            return
    d = tl.arange(0, 128)
    s = tl.arange(0, S)
    act_s = tl.arange(0, ACT_S) * (S // ACT_S) + (S // ACT_S) // 2
    n_progs = tl.num_programs(0).to(tl.int64)
    pid_start = tl.program_id(0).to(tl.int64)
    if HOIST_K:
        k8_h = tl.load(KS + act_s[:, None] * 128 + d[None, :])
        cols_h = tl.load(COLS + act_s)
    for pid in range(pid_start, total_pids.to(tl.int64), n_progs):
        row = pid
        if not FINISH and estimate != 0:
            row = (pid // G) * (G * stride) + pid % G
        est_row = _estimate_row(row, G, stride)
        skip = est_row if FINISH else (gated != 0) & (skip_est != 0) & est_row
        if not skip:
            if not FINISH and (estimate != 0) & (row >= num_q):
                # A group's rows past the call: no samples, so they leave the group's union alone.
                pad_slot = (row // (G * stride)) * G + row % G
                tl.store(EST + pad_slot * (S // 16) + tl.arange(0, S // 16), tl.zeros([S // 16], dtype=tl.int32))
            if row >= num_q:
                if (FINISH or write_plan != 0) and row < padded:
                    c = tl.arange(0, H)
                    has_lin: tl.constexpr = (LAYOUT == 1) and not (BF16 and (R + 2 == 24))
                    wcols = (R + 4) if has_lin else (R + 2)
                    tl.store(QS + _operand_row(row, c, LAYOUT, R + 2, has_lin)[:, None] * 128 + d[None, :],
                             tl.zeros([H, 128], dtype=QS.dtype.element_ty), mask=(c < wcols)[:, None])
            else:
                h = tl.arange(0, H)
                q8 = tl.load(Q + row * H * 128 + h[:, None] * 128 + d[None, :])
                q = q8.to(tl.float32)
                w = tl.load(W + row * H + h)
                qn = tl.sqrt(tl.sum(q * q, axis=1))

                # Activation rate of each head on the in-window samples.
                if HOIST_K:
                    k8 = k8_h
                    cols = cols_h
                else:
                    k8 = tl.load(KS + act_s[:, None] * 128 + d[None, :])
                    cols = tl.load(COLS + act_s)
                ks = tl.load(STARTS + row)
                ke = tl.load(ENDS + row)
                inwin = (cols >= ks) & (cols < ke)
                act = tl.dot(q8, tl.trans(k8)) > 0
                n_in = tl.sum(inwin.to(tl.float32), axis=0)
                p = tl.sum((act & inwin[None, :]).to(tl.float32), axis=1) / tl.maximum(n_in, 1.0)
                p = tl.where(n_in > 0, p, 0.5)

                # Retained heads: every positive head first (by w |q|), then negative ones by |w| |q| min(p, 1 - p);
                # a head's slot is its rank.
                pos = w > 0
                neg = w < 0
                strength = tl.where(pos, w * qn, -w * qn * tl.minimum(p, 1.0 - p))
                tier = tl.where(pos, 2.0, 0.0) + strength / (tl.max(strength, axis=0) + 1e-30)
                tier = tl.where(pos | neg, tier, -1.0)
                hh = h[None, :]
                ahead = (tier[None, :] > tier[:, None]) | ((tier[None, :] == tier[:, None]) & (hh < h[:, None]))
                rank = tl.sum(ahead.to(tl.int32), axis=1)
                kept = rank < R
                omit_pos = pos & ~kept
                omit_neg = neg & ~kept

                wt = tl.where(kept, w, 0.0)
                e = tl.sum(tl.zeros([H], dtype=tl.float32), axis=0)
                omit_pos_count = tl.sum(omit_pos.to(tl.int32), axis=0)
                if omit_pos_count > 0:
                    if FINISH:
                        gram = tl.dot(q8, tl.trans(q8))  # [H, H]
                    else:
                        qb = q8.to(tl.bfloat16)
                        gram = tl.dot(qb, tl.trans(qb))
                    gain = tl.where(
                        kept[None, :],
                        tl.maximum(gram, 0.0) * tl.maximum(gram, 0.0) / tl.maximum(qn * qn, 1e-30)[None, :],
                        -1.0,
                    )
                    anchor = tl.argmax(gain, axis=1)
                    onehot = (hh == anchor[:, None]).to(tl.float32)  # [h, anchor]
                    g_anchor = tl.sum(gram * onehot, axis=1)
                    n_anchor = tl.sum((qn * qn)[None, :] * onehot, axis=1)
                    alpha = tl.where(omit_pos, tl.maximum(g_anchor, 0.0) / tl.maximum(n_anchor, 1e-30), 0.0)
                    wt += tl.sum(onehot * (w * alpha)[:, None], axis=0)
                    # On BF16, qb is already bf16 so in-register Tensor Core gather avoids scattered global loads with no
                    # extra SMEM tile; on FP8, keep the direct load so FP8 occupancy stays maximal when omit_pos == 0.
                    if BF16:
                        q_anchor = tl.dot(onehot.to(tl.bfloat16), qb)
                    else:
                        q_anchor = tl.load(Q + row * H * 128 + anchor[:, None] * 128 + d[None, :]).to(tl.float32)
                    v = tl.where(omit_pos[:, None], w[:, None] * (q - alpha[:, None] * q_anchor), 0.0)
                    vn = tl.sqrt(tl.sum(v * v, axis=1))
                    e_sep = tl.sum(vn, axis=0)
                    # A single residual is already bounded by its own norm.
                    e = e_sep
                    if not FINISH or omit_pos_count > 1:
                        v0 = v.to(tl.bfloat16)
                        gv = tl.dot(v0, tl.trans(v0))
                        if not FINISH:
                            v1 = (v - v0.to(tl.float32)).to(tl.bfloat16)
                            gv01 = tl.dot(v0, tl.trans(v1))
                            gv = gv + (gv01 + tl.trans(gv01))
                        e_joint = tl.sqrt(
                            tl.sum(tl.sum(tl.maximum(gv, 0.0), axis=1), axis=0) + 2.0**-12 * e_sep * e_sep
                        )
                        if FINISH:
                            # ReLU is 1-Lipschitz. Twice BF16 unit roundoff times e_sep
                            # bounds rounding of normal residuals. The absolute term covers subnormals.
                            e_joint += 2.0**-7 * e_sep + 2.0**-120
                        e = tl.minimum(e_sep, e_joint)

                # The negative aggregate as two rows of the operand type: the high part and its rounding error, over
                # power-of-two scales for FP8 (scale 1 for BF16, whose range is FP32's).
                agg = tl.where(omit_neg & (p >= 0.5), -w, 0.0)
                a = tl.sum(agg[:, None] * q, axis=0)
                if BF16:
                    scale_hi = tl.sum(tl.zeros([H], dtype=tl.float32), axis=0) + 1.0
                    scale_lo = scale_hi
                    a8_hi = a.to(tl.bfloat16)
                    hi = a8_hi.to(tl.float32)
                    a8_lo = (a - hi).to(tl.bfloat16)
                    lo = a8_lo.to(tl.float32)
                else:
                    scale_hi = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(a), axis=0), 1e-30) / 448.0)))
                    a8_hi = (a / scale_hi).to(tl.float8e4nv)
                    hi = a8_hi.to(tl.float32) * scale_hi
                    scale_lo = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(a - hi), axis=0), 1e-30) / 448.0)))
                    a8_lo = ((a - hi) / scale_lo).to(tl.float8e4nv)
                    lo = a8_lo.to(tl.float32) * scale_lo
                quant = tl.sqrt(tl.sum((a - hi - lo) * (a - hi - lo), axis=0))
                an = tl.sqrt(tl.sum(hi * hi, axis=0)) + tl.sqrt(tl.sum(lo * lo, axis=0))

                has_lin: tl.constexpr = (LAYOUT == 1) and not (BF16 and (R + 2 == 24))
                if has_lin:
                    q_lin = tl.sum((0.5 * wt)[:, None] * q, axis=0)
                    if BF16:
                        lin_scale_hi = tl.sum(tl.zeros([H], dtype=tl.float32), axis=0) + 1.0
                        lin_scale_lo = lin_scale_hi
                        lin8_hi = q_lin.to(tl.bfloat16)
                        l_hi = lin8_hi.to(tl.float32)
                        lin8_lo = (q_lin - l_hi).to(tl.bfloat16)
                        l_lo = lin8_lo.to(tl.float32)
                    else:
                        lin_scale_hi = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(q_lin), axis=0), 1e-30) / 448.0)))
                        lin8_hi = (q_lin / lin_scale_hi).to(tl.float8e4nv)
                        l_hi = lin8_hi.to(tl.float32) * lin_scale_hi
                        lin_scale_lo = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(q_lin - l_hi), axis=0), 1e-30) / 448.0)))
                        lin8_lo = ((q_lin - l_hi) / lin_scale_lo).to(tl.float8e4nv)
                        l_lo = lin8_lo.to(tl.float32) * lin_scale_lo
                    quant_lin = tl.sqrt(tl.sum((q_lin - l_hi - l_lo) * (q_lin - l_hi - l_lo), axis=0))
                    lin_norm = tl.sqrt(tl.sum(l_hi * l_hi, axis=0)) + tl.sqrt(tl.sum(l_lo * l_lo, axis=0))
                    mass = tl.sum(tl.abs(w) * qn, axis=0) + tl.sum(tl.abs(wt) * qn, axis=0) + an + lin_norm + e
                    allow = (e + quant + quant_lin) * (1.0 + 2.0**-20) + rounding * mass
                else:
                    mass = tl.sum(tl.abs(w) * qn, axis=0) + tl.sum(tl.abs(wt) * qn, axis=0) + an + e
                    allow = (e + quant) * (1.0 + 2.0**-20) + rounding * mass
                allow = tl.where(allow < float("inf"), allow, float("inf"))

                if not FINISH and est_row:
                    if HOIST_K and ACT_S == S:
                        k_est, inwin_est = k8, inwin
                    else:
                        k_est = tl.load(KS + s[:, None] * 128 + d[None, :])
                        cols_est = tl.load(COLS + s)
                        inwin_est = (cols_est >= ks) & (cols_est < ke)
                    dots = tl.dot(q8, tl.trans(k_est))  # [H, S]
                    reduced = tl.sum(wt[:, None] * tl.maximum(dots, 0.0), axis=0) - tl.maximum(
                        tl.sum(agg[:, None] * dots, axis=0), 0.0)
                    bound = tl.load(KSCALE + s) * reduced + allow * tl.load(KNSC + s)
                    inv = tl.load(INV + row)
                    c0 = -tl.load(ORIGIN + row) * inv
                    edge = tl.load(TH + row).to(tl.float32) + 1.0
                    slack = 2.0**-16 * tl.maximum(tl.maximum(tl.abs(c0), tl.abs(edge)), 1.0)
                    gate = tl.where((inv > 0) & (inv <= 3.4e38) & (tl.abs(c0) <= 3.4e38), (c0 - edge - slack) / inv,
                                    -float("inf"))
                    est_slot = (row // (G * stride)) * G + row % G
                    bit = (tl.arange(0, 32).to(tl.int64))[None, :]
                    win_words = tl.sum(tl.reshape(inwin_est.to(tl.int64), [S // 32, 32]) << bit, axis=1)
                    pass_words = tl.sum(tl.reshape((inwin_est & (bound > gate)).to(tl.int64), [S // 32, 32]) << bit, axis=1)
                    w8 = tl.arange(0, S // 32)
                    tl.store(EST + est_slot * (S // 16) + w8, win_words.to(tl.uint32).to(tl.int32, bitcast=True))
                    tl.store(EST + est_slot * (S // 16) + S // 32 + w8, pass_words.to(tl.uint32).to(tl.int32, bitcast=True))

                if FINISH or write_plan != 0:
                    slot = tl.where(kept, rank, R)
                    w_stride = (R + 6) if has_lin else (R + 2)
                    tl.store(QS + _operand_row(row, slot, LAYOUT, R + 2, has_lin)[:, None] * 128 + d[None, :], q8, mask=kept[:, None])
                    tl.store(QS + _operand_row(row, R, LAYOUT, R + 2, has_lin) * 128 + d, a8_hi)
                    tl.store(QS + _operand_row(row, R + 1, LAYOUT, R + 2, has_lin) * 128 + d, a8_lo)
                    tl.store(WS + row * w_stride + slot, wt, mask=kept)
                    tl.store(WS + row * w_stride + R, scale_hi)
                    tl.store(WS + row * w_stride + R + 1, scale_lo)
                    if has_lin:
                        tl.store(QS + _operand_row(row, R + 2, LAYOUT, R + 2, has_lin) * 128 + d, lin8_hi)
                        tl.store(QS + _operand_row(row, R + 3, LAYOUT, R + 2, has_lin) * 128 + d, lin8_lo)
                        tl.store(WS + row * w_stride + R + 2, lin_scale_hi)
                        tl.store(WS + row * w_stride + R + 3, lin_scale_lo)
                    tl.store(ALLOW + row, allow)


@triton.jit
def _key_norm_kernel(KV, SCALES, OUT, n, n_out, FLAG, BLOCK: tl.constexpr, GATED: tl.constexpr,
                     HAS_SCALES: tl.constexpr):
    """scale * ||k|| per key (||k|| without HAS_SCALES: BF16 keys), rounded up, and zeros to n_out, BLOCK keys at a
    time over the grid; GATED: only when FLAG is set."""
    if GATED:
        if tl.load(FLAG) == 0:
            return
    d = tl.arange(0, 128)
    for start in range(tl.program_id(0) * BLOCK, n_out, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        valid = i < n
        k = tl.load(KV + i[:, None].to(tl.int64) * 128 + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        norm = tl.sqrt(tl.sum(k * k, axis=1))
        if HAS_SCALES:
            norm = norm * tl.load(SCALES + i, mask=valid, other=0.0)
        tl.store(OUT + i, tl.where(valid, norm * (1.0 + 2.0**-20), 0.0), mask=i < n_out)


def key_norms(plan, kv: torch.Tensor, flag: Optional[torch.Tensor] = None) -> None:
    """plan.knsc = scale * ||k|| of every key (only when flag is set, given one); a grid of a few programs an SM, so
    a gated launch the call does not need costs little."""
    n_out = plan.knsc.numel()
    grid = min(triton.cdiv(n_out, 64), 8 * launch.sm_count(kv.device.index))
    _key_norm_kernel[(grid,)](kv, plan.scales_or(kv), plan.knsc, kv.shape[0], n_out,
                              plan.knsc if flag is None else flag, BLOCK=64, GATED=flag is not None,
                              HAS_SCALES=plan.kv_scales is not None)


@functools.lru_cache(maxsize=64)
def _plan_sample_cols(nk: int, device_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """The plan's sample keys, int32 and int64: (2j + 1) nk // (2 S) for j < S."""
    cols = (2 * torch.arange(_PLAN_SAMPLES, device=torch.device("cuda", device_index)) + 1) * nk // (2 * _PLAN_SAMPLES)
    return cols.to(torch.int32), cols


class _Plan:
    """Buffers and sample keys of one call's pruning plan (supports optional 3-way 16/24-col adaptive on SM100)."""

    def __init__(self, q, weights, kv, kv_scales, ks, ke, origin, inv_delta, th_bucket, *,
                 cols: int = PRUNE_COLUMNS, three_way: bool = False):
        num_q, _, dim = q.shape
        nk = kv.shape[0]
        dev = q.device
        self.three_way = three_way
        self.ncols = cols
        self.alloc_cols = PRUNE_COLS_24 if three_way else cols
        self.layout = 2 if torch.cuda.get_device_capability(dev)[0] == 9 else 1
        group = 16
        self.bf16 = kv_scales is None
        self.padded = triton.cdiv(num_q, group) * group
        alloc_q_per_row = self._q_rows_per_q(self.alloc_cols)
        alloc_w_cols = self._w_cols(self.alloc_cols)
        self.q_prune = torch.empty(self.padded * alloc_q_per_row, dim, dtype=q.dtype, device=dev)
        self.w_prune = torch.empty(num_q * alloc_w_cols, dtype=torch.float32, device=dev)
        self.allowance = torch.empty(num_q, dtype=torch.float32, device=dev)
        self.est_rows = estimate_rows(num_q)
        self.est = torch.empty(self.est_rows, EST_WORDS, dtype=torch.int32, device=dev)
        self.est24 = torch.empty(self.est_rows, EST_WORDS, dtype=torch.int32, device=dev) if three_way else None
        if th_bucket is None:
            origin = torch.zeros(num_q, dtype=torch.float32, device=dev)
            inv_delta = torch.zeros(num_q, dtype=torch.float32, device=dev)
            th_bucket = torch.zeros(num_q, dtype=torch.int32, device=dev)
        self.cols, picked = _plan_sample_cols(nk, dev.index)
        self.k_samples = kv[picked].contiguous()
        if self.bf16:
            self.s_samples = launch.unit_scales(kv)[:_PLAN_SAMPLES]
        else:
            self.s_samples = kv_scales.reshape(-1)[picked].float().contiguous()
        # Padded to 4 floats, as the TMA of every per-key vector reads.
        self.knsc = torch.empty((nk + 3) // 4 * 4, dtype=torch.float32, device=dev)
        # The samples' scale * ||k||, by the kernel and arithmetic of the full table (knsc[picked]). The samples are
        # gathered once here: a plan kernel reading them from their scattered rows took a fifth longer on SM90.
        self.knsc_samples = torch.empty(_PLAN_SAMPLES, dtype=torch.float32, device=dev)
        _key_norm_kernel[(triton.cdiv(_PLAN_SAMPLES, 64),)](
            self.k_samples, self.s_samples, self.knsc_samples, _PLAN_SAMPLES, _PLAN_SAMPLES, self.knsc_samples,
            BLOCK=64, GATED=False, HAS_SCALES=not self.bf16,
        )
        self.kv_scales = kv_scales
        self.args = (q, weights, ks, ke, origin, inv_delta, th_bucket)

    def _has_lin(self, cols: int) -> bool:
        return self.layout == 1 and not (self.bf16 and cols == PRUNE_COLS_24)

    def _q_rows_per_q(self, cols: int) -> int:
        return (cols + 2) if self._has_lin(cols) else cols

    def _w_cols(self, cols: int) -> int:
        # SM100 linear-term layouts append lin_scale_hi/lo and pad to multiple of 4 (20 for 16-col, 28 for FP8 24-col).
        return (cols + 4) if self._has_lin(cols) else cols

    def rows(self, num_q: int, estimate: bool, flag: Optional[torch.Tensor], *,
             cols: Optional[int] = None, target_flag: int = 1, skip_est: bool = True, write_plan: bool = True) -> None:
        """Plan the estimate groups' rows (estimate), else every row; with ``flag``, run only when
        ``flag == target_flag``."""
        q, weights, ks, ke, origin, inv_delta, th_bucket = self.args
        c = self.ncols if cols is None else cols
        est_buf = self.est24 if (c == PRUNE_COLS_24 and self.est24 is not None) else self.est
        q_view = self.q_prune[: self.padded * self._q_rows_per_q(c)]
        wc = self._w_cols(c)
        w_view = self.w_prune[: num_q * wc].view(num_q, wc)
        total_pids = self.est_rows if estimate else self.padded
        sms = launch.sm_count(q.device.index)
        hoist_k = self.bf16
        if hoist_k and not estimate:
            grid = min(total_pids, 2 * sms)
        elif flag is not None and not estimate:
            grid = min(total_pids, 8 * sms)
        else:
            grid = total_pids
        finish = c == PRUNE_COLUMNS and not self.bf16 and flag is not None and skip_est
        act_samples = 64 if finish else _PLAN_SAMPLES
        specialize_finish = finish and self.layout == 1 and not estimate and write_plan and target_flag == 1
        _plan_kernel[(grid,)](
            q, weights, self.k_samples, self.s_samples, self.knsc_samples, self.cols, ks, ke, origin, inv_delta,
            th_bucket, q_view, w_view, self.allowance, est_buf, ks if flag is None else flag,
            num_q, self.padded, total_pids, SCREEN_ROUNDING + _PLAN_ROUNDING, int(estimate), int(flag is not None),
            estimate_stride(num_q), target_flag, int(skip_est), int(write_plan),
            H=q.shape[1], R=c - 2, S=_PLAN_SAMPLES, ACT_S=act_samples, G=EST_GROUP, BF16=self.bf16,
            LAYOUT=self.layout, HOIST_K=hoist_k, FINISH=specialize_finish, num_warps=4, num_stages=1,
        )

    def scales_or(self, kv: torch.Tensor) -> torch.Tensor:
        """The kv scales for the key-norm kernel; any float tensor for BF16 keys (HAS_SCALES off, never read)."""
        return self.knsc if self.kv_scales is None else self.kv_scales

    def operands(self, cols: Optional[int] = None):
        c = self.ncols if cols is None else cols
        num_q = self.args[0].shape[0]
        wc = self._w_cols(c)
        return (
            self.q_prune[: self.padded * self._q_rows_per_q(c)],
            self.w_prune[: num_q * wc].view(num_q, wc),
            self.allowance,
            self.knsc,
            self.est24 if (c == PRUNE_COLS_24 and self.est24 is not None) else self.est,
        )


def estimate_stride(num_q: int) -> int:
    """The estimate takes the first of every this many row groups: EST_GROUPS, or more past EST_MAX_GROUPS groups."""
    return max(EST_GROUPS, triton.cdiv(triton.cdiv(num_q, EST_GROUP), EST_MAX_GROUPS))


def estimate_rows(num_q: int) -> int:
    """Rows the estimate plans: EST_GROUP for each of its groups (the first of every estimate_stride)."""
    return triton.cdiv(triton.cdiv(num_q, EST_GROUP), estimate_stride(num_q)) * EST_GROUP


def estimate_shares(est: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(union, row)`` from the estimate's masks, both 0-dim FP32 tensors: over the estimate groups' in-window
    samples, the share that passes some row's gate of the group (what the decision uses), and over the estimate
    rows' in-window samples, the share that passes the row's own gate. Without in-window samples, 1."""
    words = est.view(-1, EST_GROUP, EST_WORDS)
    bits = (words.unsqueeze(-1) >> torch.arange(32, device=est.device, dtype=torch.int32)) & 1
    win, passed = bits[:, :, : EST_WORDS // 2], bits[:, :, EST_WORDS // 2:]

    def share(w, p):
        n = w.sum().float()
        return torch.where(n > 0, p.sum().float() / n.clamp(min=1), torch.ones_like(n))

    return share(win.amax(dim=1), passed.amax(dim=1)), share(win, passed)



# Adaptive pruning: from ADAPTIVE_MIN_KEYS keys and ADAPTIVE_MIN_ROWS rows every call plans the estimate's rows,
# and the GPU picks scan / 16-col / 24-col from that call's estimate. Below these thresholds the scan is ahead.
ADAPTIVE_MIN_KEYS = 128 * 1024
ADAPTIVE_MIN_ROWS = 512
THREE_WAY_MIN_KEYS = 256 * 1024

# Pruning's kernels over the scan's, per call: p * 128K / L (key norms and the plan, per row as the scan is per key)
# + c (the mask, a fixed share, and the refine's fixed part) + b * U (the refine of the kept share U of the row
# groups' windows: estimate_shares' union). Keys are (device, dtype) for 16-col and (device, dtype, 24) for SM100
# 24-col; a device not listed takes the entry of its architecture's ARCH_DEVICE.
PRUNE_COSTS = {
    ("B200", "fp8"): (0.1683, 0.5277, 1.7035),
    ("B200", "bf16"): (0.1581, 0.5606, 1.8229),
    ("B200", "fp8", 24): (0.0961, 0.8150, 1.7720),
    ("B200", "bf16", 24): (0.0901, 0.8073, 1.9511),
    ("L20A", "fp8"): (0.13, 0.44, 2.30),
    ("L20A", "fp8", 24): (0.0961, 1.0, 1.7720),
    ("GB300", "fp8"): (0.0162, 0.6059, 2.2516),
    ("GB300", "bf16"): (0.0618, 0.6000, 2.0606),
    ("GB300", "fp8", 24): (0.0387, 0.8690, 1.7092),
    ("GB300", "bf16", 24): (0.0705, 0.8225, 1.6576),
    ("H800", "fp8"): (0.0262, 0.5296, 1.4184),
    ("H800", "bf16"): (0.0095, 0.5334, 1.3627),
    ("H20", "fp8"): (0.0272, 0.5098, 1.0018),
    ("H20", "bf16"): (0.0094, 0.5130, 1.0029),
    ("H100", "fp8"): (0.1293, 0.5078, 1.3995),
    ("H100", "bf16"): (0.1089, 0.5054, 1.3802),
    ("H200", "fp8"): (0.1260, 0.5078, 1.3854),
    ("H200", "bf16"): (0.1000, 0.5062, 1.3826),
}
ARCH_DEVICE = {10: "B200", 9: "H800"}


def adaptive_eligible(q: torch.Tensor, seq_len_kv: int) -> bool:
    """Whether the GPU chooses per call (from ADAPTIVE_MIN_KEYS keys and ADAPTIVE_MIN_ROWS rows); smaller calls scan."""
    return seq_len_kv >= ADAPTIVE_MIN_KEYS and q.shape[0] >= ADAPTIVE_MIN_ROWS


def three_way_eligible(q: torch.Tensor, seq_len_kv: int) -> bool:
    """Whether SM100 adaptive pruning evaluates both 16-col and 24-col bounds."""
    if seq_len_kv < THREE_WAY_MIN_KEYS or launch.arch(q) != 10:
        return False
    p, c, b = prune_costs(q.device.index, q.dtype == torch.bfloat16, PRUNE_COLS_24)
    # The 24-column path must cost strictly less than the scan even with zero survivors.
    return c < 1.0 or p < 0.0 or b < 0.0


@functools.lru_cache(maxsize=None)
def prune_costs(device_index: int, bf16: bool, cols: int = PRUNE_COLUMNS) -> Tuple[float, float, float]:
    """(p, c, b) of PRUNE_COSTS for this GPU; FLASHTOPK_PRUNE_COSTS / FLASHTOPK_PRUNE_COSTS_24="p,c,b" overrides."""
    env = os.environ.get("FLASHTOPK_PRUNE_COSTS_24" if cols == PRUNE_COLS_24 else "FLASHTOPK_PRUNE_COSTS")
    if env:
        p, c, b = (float(x) for x in env.split(","))
        return p, c, b
    words = set(torch.cuda.get_device_name(device_index).split())
    kind = "bf16" if bf16 else "fp8"
    cap = torch.cuda.get_device_capability(device_index)
    arch_dev = "GB300" if cap >= (10, 3) else ARCH_DEVICE.get(cap[0], "H800")
    if cols != PRUNE_COLUMNS:
        for key, costs in PRUNE_COSTS.items():
            if len(key) == 3 and key[0] in words and key[1] == kind and key[2] == cols:
                return costs
        if (arch_dev, kind, cols) in PRUNE_COSTS:
            return PRUNE_COSTS[(arch_dev, kind, cols)]
    for key, costs in PRUNE_COSTS.items():
        if len(key) == 2 and key[0] in words and key[1] == kind:
            return costs
    return PRUNE_COSTS[(arch_dev, kind)]


@functools.lru_cache(maxsize=4096)
def adaptive_threshold(device_index: int, bf16: bool, seq_len_kv: int, cols: int = PRUNE_COLUMNS) -> float:
    """The group estimate at or below which a call prunes: where pruning's predicted cost meets the scan's,
    p * 128K / L + c + b * U = 1."""
    p, c, b = prune_costs(device_index, bf16, cols)
    return min(max((1.0 - p * 131072 / seq_len_kv - c) / b, 0.0), 1.0)


def adaptive_estimate(q, weights, kv, kv_scales, ks, ke, origin, inv_delta, th_bucket, flag, scan_ks, prune_ks,
                      estimate=None, prune24_ks=None, *, use_eff_window: bool = False):
    """The plan of the estimate groups' rows, then the GPU's choice: ``flag`` (int32[1]) = 0 (scan), 1 (16-col
    pruning), or 2 (24-col pruning when ``prune24_ks`` is provided); ``scan_ks`` / ``prune_ks`` / ``prune24_ks``
    receive the row's own start on the chosen path and ``ke`` on the others."""
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    three_way = prune24_ks is not None
    plan = _Plan(q, weights, kv, kv_scales, ks, ke, origin, inv_delta, th_bucket, three_way=three_way)
    plan.rows(num_q, True, None)
    if three_way:
        # Estimate-only pass for R=22: leaves the R=14 estimate rows intact in q_prune[:padded*_q_rows_per_q(16)].
        plan.rows(num_q, True, None, cols=PRUNE_COLS_24, write_plan=False)
    p16, c16, b16 = prune_costs(q.device.index, kv_scales is None)
    p24, c24, b24 = prune_costs(q.device.index, kv_scales is None, PRUNE_COLS_24) if three_way else (0.0, 0.0, 0.0)
    launch.decide(
        plan.est, plan.est24 if three_way else plan.est, ks, ke, scan_ks, prune_ks,
        prune24_ks if three_way else prune_ks, flag, seq_len_kv,
        p16, c16, b16, p24, c24, b24,
        estimate, three_way=three_way, use_eff_window=use_eff_window,
    )
    return plan


def adaptive_finish(plan, kv, flag):
    """The pruning kernels' operands: key norms (when flag != 0) and the remaining rows for the chosen width.
    Enqueued after the scan, whose launch then waits for none of it."""
    key_norms(plan, kv, flag)
    num_q = plan.args[0].shape[0]
    plan.rows(num_q, False, flag, target_flag=1, skip_est=True, write_plan=True)
    if plan.three_way:
        plan.rows(num_q, False, flag, cols=PRUNE_COLS_24, target_flag=2, skip_est=False, write_plan=True)
    return plan.operands()


@torch.no_grad()
def plan_operands(q, weights, kv, kv_scales, ks, ke, origin=None, inv_delta=None, th_bucket=None,
                  cols: int = PRUNE_COLUMNS):
    """``(q_prune, w_prune, allowance, knsc, est)`` for every row: the always-prune plan.

    ``q_prune`` (FP8 or BF16): per row the retained heads' rows of ``q``, then the aggregate's high and low rows
    (plus the linear-term high/low rows on SM100 row-split modes), laid out as the pruning kernel reads them
    (``_operand_row``); ``w_prune`` ``[num_q, w_cols]`` FP32: the folded weights, then the aggregate scales (plus
    linear-term scales padded to a multiple of 4 on SM100 row-split modes). The bound is ``s_k * (sum_j w_j
    relu(q_j . k) - relu(w_R q_R . k + w_{R+1} q_{R+1} . k) + allowance ||k||)``. ``knsc`` ``[seq_len_kv]``:
    ``scale * ||k||`` rounded up; ``est``: the estimate rows' sample masks (``estimate_shares``).
    """
    num_q = q.shape[0]
    plan = _Plan(q, weights, kv, kv_scales, ks, ke, origin, inv_delta, th_bucket, cols=cols)
    key_norms(plan, kv)
    plan.rows(num_q, False, None, cols=cols)
    return plan.operands(cols=cols)
