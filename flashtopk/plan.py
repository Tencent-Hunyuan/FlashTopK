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
from .kernels.common import HEAD_DIM_K64, PRUNE_COLS_24, SEG_MIN_KEYS, seg_count_for_kv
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
_FP8_FINISH_SAMPLES = 64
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
        if (not HAS_LIN) and (NCOL == 16):
            return wg * 128 + col * 8 + lr
        if HAS_LIN and (NCOL == 24):
            return wg * 208 + col * 8 + lr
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


@triton.jit(do_not_specialize=["estimate", "gated", "stride", "target_flag", "skip_est", "write_plan", "seg_gate"])
def _plan_kernel(
    Q,  # [num_q, H, 128] fp8 or bf16
    W,  # [num_q, H] fp32
    KS,  # [S, 128] fp8 or bf16 sample keys (eval keys when USE_ACTIVITY & NEED_ESTIMATE)
    KSCALE,  # [S] fp32 their kv scales (ones for bf16)
    KNSC,  # [S] fp32 their scale * ||k|| (_key_norm_kernel)
    COLS,  # [S] int32 their positions
    ACTIVITY,  # [num_q, H] fp32 head activation rates from PlanHeadActivity (SM100)
    SEG_MASKS,  # [num_q, 16] int32 per-segment mean>0 head bitmasks from PlanHeadActivity
    STARTS,
    ENDS,
    ORIGIN,  # [num_q] the seed gate's bucket map, as the scan reads it
    INV,
    TH,
    QS,  # [padded * q_rows_per_q, 128] fp8 or bf16 out: the pruning kernels' operand (_operand_row)
    WS,  # [num_q, w_cols] fp32 out (R + 2, or R + 6 padded with lin scales when has_lin)
    ALLOW,  # [num_q] fp32 out
    Q_SEG,  # [tiles * 16 * 32, 128] fp8 or bf16 out: per-segment agg_hi/agg_lo rows (16-col SM100)
    META_SEG,  # [tiles * 16 * 16, 4] fp32 out: per-segment (scale_hi, scale_lo, allow, 0)
    EST,  # [estimate rows, EST_WORDS] int32 out: per estimate row, its in-window and past-the-gate sample masks
    EST_SEG,  # [estimate rows, EST_WORDS] int32 out: 16-segment estimate masks
    FLAG,  # [1] int32, gated only: must equal target_flag for this plan to run
    SEG_FLAG,  # [1] int32: seg_gate>0 runs iff SEG_FLAG!=0; seg_gate<0 runs iff SEG_FLAG==0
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
    seg_gate,  # 0: ignore SEG_FLAG; >0: run iff SEG_FLAG != 0; <0: run iff SEG_FLAG == 0
    H: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    SAMPLE_STEP: tl.constexpr,
    G: tl.constexpr,
    BF16: tl.constexpr,  # bf16 operands: the aggregate as two bf16 rows (scale 1)
    LAYOUT: tl.constexpr,  # the operand's layout (_operand_row)
    HOIST_K: tl.constexpr,  # hoist shared k_samples/cols outside persistent row loop (big win on BF16)
    USE_ACTIVITY: tl.constexpr,
    NEED_ESTIMATE: tl.constexpr,
    USE_SEG: tl.constexpr,
    NEED_GLOBAL_A: tl.constexpr = True,
    NSEG: tl.constexpr = 16,
):
    if gated != 0:
        if tl.load(FLAG) != target_flag:
            return
    if seg_gate > 0:
        if tl.load(SEG_FLAG) == 0:
            return
    elif seg_gate < 0:
        if tl.load(SEG_FLAG) != 0:
            return
    seg_write = 1
    if USE_SEG:
        if (gated != 0) & (estimate == 0) & (seg_gate == 0):
            seg_write = (tl.load(SEG_FLAG) != 0).to(tl.int32)
    d = tl.arange(0, 128)
    s = tl.arange(0, S)
    sample = s * SAMPLE_STEP
    n_progs = tl.num_programs(0).to(tl.int64)
    pid_start = tl.program_id(0).to(tl.int64)
    if HOIST_K:
        k8_h = tl.load(KS + sample[:, None] * 128 + d[None, :])
        cols_h = tl.load(COLS + sample)
    for pid in range(pid_start, total_pids.to(tl.int64), n_progs):
        row = pid
        if estimate != 0:
            row = (pid // G) * (G * stride) + pid % G
        est_row = _estimate_row(row, G, stride)
        skip = (gated != 0) & (skip_est != 0) & est_row
        if not skip:
            if (estimate != 0) & (row >= num_q):
                # A group's rows past the call: no samples, so they leave the group's union alone.
                pad_slot = (row // (G * stride)) * G + row % G
                tl.store(EST + pad_slot * (S // 16) + tl.arange(0, S // 16), tl.zeros([S // 16], dtype=tl.int32))
                if USE_SEG:
                    tl.store(EST_SEG + pad_slot * (S // 16) + tl.arange(0, S // 16), tl.zeros([S // 16], dtype=tl.int32))
            if row >= num_q:
                if (write_plan != 0) & (row < padded):
                    c = tl.arange(0, H)
                    has_lin: tl.constexpr = (LAYOUT == 1) and not BF16
                    wcols = (R + 4) if has_lin else (R + 2)
                    tl.store(QS + _operand_row(row, c, LAYOUT, R + 2, has_lin)[:, None] * 128 + d[None, :],
                             tl.zeros([H, 128], dtype=QS.dtype.element_ty), mask=(c < wcols)[:, None])
                    if USE_SEG:
                        if seg_write != 0:
                            g_seg = tl.arange(0, NSEG).to(tl.int64)
                            tile = (row // 16).to(tl.int64)
                            r_in = (row % 16).to(tl.int64)
                            qseg_r0 = (tile * NSEG + g_seg) * 32 + r_in * 2
                            z_seg = tl.zeros([NSEG, 128], dtype=Q_SEG.dtype.element_ty)
                            tl.store(Q_SEG + qseg_r0[:, None] * 128 + d[None, :], z_seg)
                            tl.store(Q_SEG + (qseg_r0 + 1)[:, None] * 128 + d[None, :], z_seg)
                            m_base = ((tile * NSEG + g_seg) * 8 + (r_in >> 1)) * 8 + (r_in & 1)
                            zf = tl.zeros([NSEG], dtype=tl.float32)
                            tl.store(META_SEG + m_base + 0, zf)
                            tl.store(META_SEG + m_base + 2, zf)
                            tl.store(META_SEG + m_base + 4, zf)
                            tl.store(META_SEG + m_base + 6, zf)
            else:
                h = tl.arange(0, H)
                q8 = tl.load(Q + row * H * 128 + h[:, None] * 128 + d[None, :])
                q = q8.to(tl.float32)
                w = tl.load(W + row * H + h)
                qn = tl.sqrt(tl.sum(q * q, axis=1))

                # Activation rate of each head on the in-window samples.
                if USE_ACTIVITY:
                    p = tl.load(ACTIVITY + row * H + h)
                else:
                    if HOIST_K:
                        k8 = k8_h
                        cols = cols_h
                    else:
                        k8 = tl.load(KS + sample[:, None] * 128 + d[None, :])
                        cols = tl.load(COLS + sample)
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
                fold_residual: tl.constexpr = (LAYOUT == 1) and not BF16
                if fold_residual:
                    residual_weights = tl.zeros([H], dtype=tl.float32)
                    residual_mass = tl.full((), 0.0, tl.float32)
                e = tl.sum(tl.zeros([H], dtype=tl.float32), axis=0)
                if tl.sum(omit_pos.to(tl.int32), axis=0) > 0:
                    qb = q8.to(tl.bfloat16)
                    gram = tl.dot(qb, tl.trans(qb))  # [H, H]
                    anchor_dot = tl.abs(gram) if fold_residual else tl.maximum(gram, 0.0)
                    gain = tl.where(
                        kept[None, :],
                        anchor_dot * anchor_dot / tl.maximum(qn * qn, 1e-30)[None, :],
                        -1.0,
                    )
                    anchor = tl.argmax(gain, axis=1)
                    onehot = (hh == anchor[:, None]).to(tl.float32)  # [h, anchor]
                    g_anchor = tl.sum(gram * onehot, axis=1)
                    n_anchor = tl.sum((qn * qn)[None, :] * onehot, axis=1)
                    if not fold_residual:
                        g_anchor = tl.maximum(g_anchor, 0.0)
                    alpha = tl.where(omit_pos, g_anchor / tl.maximum(n_anchor, 1e-30), 0.0)
                    if fold_residual:
                        # Select the retained head that explains the most residual energy.
                        q_anchor = tl.load(Q + row * H * 128 + anchor[:, None] * 128 + d[None, :])
                        anchor_gram = tl.dot(q_anchor.to(tl.bfloat16), tl.trans(qb))
                        anchor_coeff = anchor_gram / tl.maximum(n_anchor[:, None], 1e-30)
                        norm_sq = (qn * qn)[None, :]
                        ortho_sq = norm_sq - anchor_coeff * anchor_gram
                        res_dot = gram - alpha[:, None] * anchor_gram
                        eligible = kept[None, :] & (hh != anchor[:, None]) & (ortho_sq > 0.0625 * norm_sq)
                        gain2 = tl.where(eligible, res_dot * res_dot / tl.maximum(ortho_sq, 1e-30), -1.0)
                        anchor2 = tl.argmax(gain2, axis=1)
                        onehot2 = hh == anchor2[:, None]
                        beta = tl.sum(tl.where(onehot2 & eligible, res_dot / tl.maximum(ortho_sq, 1e-30), 0.0), axis=1)
                        beta = tl.where(omit_pos, beta, 0.0)
                        alpha -= beta * tl.sum(tl.where(onehot2, anchor_coeff, 0.0), axis=1)
                    added = tl.sum(onehot * (w * tl.abs(alpha))[:, None], axis=0)
                    if fold_residual:
                        added += tl.sum(onehot2 * (w * tl.abs(beta))[:, None], axis=0)
                    wt += added
                    # On BF16, qb is already bf16 so in-register Tensor Core gather avoids scattered global loads with no
                    # extra SMEM tile; on FP8, keep the direct load so FP8 occupancy stays maximal when omit_pos == 0.
                    if BF16:
                        q_anchor = tl.dot(onehot.to(tl.bfloat16), qb)
                    elif not fold_residual:
                        q_anchor = tl.load(Q + row * H * 128 + anchor[:, None] * 128 + d[None, :]).to(tl.float32)
                    residual = q - alpha[:, None] * q_anchor.to(tl.float32)
                    if fold_residual:
                        q_anchor2 = tl.load(Q + row * H * 128 + anchor2[:, None] * 128 + d[None, :]).to(tl.float32)
                        residual -= beta[:, None] * q_anchor2
                    v = tl.where(omit_pos[:, None], w[:, None] * residual, 0.0)
                    vn = tl.sqrt(tl.sum(v * v, axis=1))
                    e_sep = tl.sum(vn, axis=0)
                    v0 = v.to(tl.bfloat16)
                    v1 = (v - v0.to(tl.float32)).to(tl.bfloat16)
                    gv01 = tl.dot(v0, tl.trans(v1))
                    gv = tl.dot(v0, tl.trans(v0)) + (gv01 + tl.trans(gv01))
                    gram_slack = 2.0**-12 * e_sep * e_sep
                    if fold_residual:
                        # Project the absolute half onto the retained head and keep the original linear half.
                        residual_weights = 0.5 * (tl.where(omit_pos, w, 0.0) - added)
                        residual_mass = e_sep
                        e_joint = tl.sqrt(tl.sum(tl.sum(tl.abs(gv), axis=1), axis=0) + gram_slack)
                        e = 0.5 * tl.minimum(e_sep, e_joint)
                    else:
                        e_joint = tl.sqrt(tl.sum(tl.sum(tl.maximum(gv, 0.0), axis=1), axis=0) + gram_slack)
                        e = tl.minimum(e_sep, e_joint)

                # The negative aggregate as two rows of the operand type: the high part and its rounding error, over
                # power-of-two scales for FP8 (scale 1 for BF16, whose range is FP32's).
                if NEED_GLOBAL_A:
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
                        exp_hi = tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(a), axis=0), 1e-30) * (1.0 / 448.0)))
                        scale_hi = tl.exp2(exp_hi)
                        a8_hi = (a * tl.exp2(-exp_hi)).to(tl.float8e4nv)
                        hi = a8_hi.to(tl.float32) * scale_hi
                        rem_a = a - hi
                        exp_lo = tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(rem_a), axis=0), 1e-30) * (1.0 / 448.0)))
                        scale_lo = tl.exp2(exp_lo)
                        a8_lo = (rem_a * tl.exp2(-exp_lo)).to(tl.float8e4nv)
                        lo = a8_lo.to(tl.float32) * scale_lo
                    quant = tl.sqrt(tl.sum((a - hi - lo) * (a - hi - lo), axis=0))
                    an = tl.sqrt(tl.sum(hi * hi, axis=0)) + tl.sqrt(tl.sum(lo * lo, axis=0))

                has_lin: tl.constexpr = (LAYOUT == 1) and not BF16
                if has_lin:
                    linear_weights = tl.where(kept | omit_pos, w, 0.0)
                    q_lin = tl.sum((0.5 * linear_weights)[:, None] * q, axis=0)
                    lin_exp_hi = tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(q_lin), axis=0), 1e-30) * (1.0 / 448.0)))
                    lin_scale_hi = tl.exp2(lin_exp_hi)
                    lin8_hi = (q_lin * tl.exp2(-lin_exp_hi)).to(tl.float8e4nv)
                    l_hi = lin8_hi.to(tl.float32) * lin_scale_hi
                    rem_lin = q_lin - l_hi
                    lin_exp_lo = tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(rem_lin), axis=0), 1e-30) * (1.0 / 448.0)))
                    lin_scale_lo = tl.exp2(lin_exp_lo)
                    lin8_lo = (rem_lin * tl.exp2(-lin_exp_lo)).to(tl.float8e4nv)
                    l_lo = lin8_lo.to(tl.float32) * lin_scale_lo
                    quant_lin = tl.sqrt(tl.sum((rem_lin - l_lo) * (rem_lin - l_lo), axis=0))
                    lin_norm = tl.sqrt(tl.sum(l_hi * l_hi, axis=0)) + tl.sqrt(tl.sum(l_lo * l_lo, axis=0))
                    base_mass = (tl.sum(tl.abs(w) * qn, axis=0) + tl.sum(tl.abs(wt) * qn, axis=0)
                                 + lin_norm + e + residual_mass)
                    e_base = e + quant_lin
                else:
                    base_mass = tl.sum(tl.abs(w) * qn, axis=0) + tl.sum(tl.abs(wt) * qn, axis=0) + e
                    e_base = e
                if NEED_GLOBAL_A:
                    allow = (e_base + quant) * (1.0 + 2.0**-20) + rounding * (base_mass + an)
                    allow = tl.where(allow < float("inf"), allow, float("inf"))

                if write_plan != 0:
                    slot = tl.where(kept, rank, R)
                    w_stride = (R + 6) if has_lin else (R + 2)
                    tl.store(QS + _operand_row(row, slot, LAYOUT, R + 2, has_lin)[:, None] * 128 + d[None, :], q8, mask=kept[:, None])
                    tl.store(WS + row * w_stride + slot, wt, mask=kept)
                    if NEED_GLOBAL_A:
                        tl.store(QS + _operand_row(row, R, LAYOUT, R + 2, has_lin) * 128 + d, a8_hi)
                        tl.store(QS + _operand_row(row, R + 1, LAYOUT, R + 2, has_lin) * 128 + d, a8_lo)
                        tl.store(WS + row * w_stride + R, scale_hi)
                        tl.store(WS + row * w_stride + R + 1, scale_lo)
                        tl.store(ALLOW + row, allow)
                    if has_lin:
                        tl.store(QS + _operand_row(row, R + 2, LAYOUT, R + 2, has_lin) * 128 + d, lin8_hi)
                        tl.store(QS + _operand_row(row, R + 3, LAYOUT, R + 2, has_lin) * 128 + d, lin8_lo)
                        tl.store(WS + row * w_stride + R + 2, lin_scale_hi)
                        tl.store(WS + row * w_stride + R + 3, lin_scale_lo)

                if USE_SEG:
                    g_seg = tl.arange(0, NSEG)
                    seg_m = tl.load(SEG_MASKS + row * NSEG + g_seg)
                    seg_bit = ((seg_m[:, None] >> h[None, :]) & 1) != 0
                    m_neg = omit_neg[None, :] & seg_bit
                    m_bf16 = m_neg.to(tl.bfloat16)
                    wq = tl.where(omit_neg[:, None], (-w)[:, None] * q, 0.0)
                    wq0 = wq.to(tl.bfloat16)
                    wq1 = (wq - wq0.to(tl.float32)).to(tl.bfloat16)
                    a_seg = tl.dot(m_bf16, wq0) + tl.dot(m_bf16, wq1)  # [NSEG, 128]
                    # Each element of wq - wq0 - wq1 is bounded by 2^-16 * |wq|; 2^-15 gives 2x safety margin.
                    wq_err_h = tl.where(omit_neg, (2.0**-15) * (-w) * qn, 0.0)
                    sw_err = tl.sum(tl.where(m_neg, wq_err_h[None, :], 0.0), axis=1)
                    if BF16:
                        a_hi_s = a_seg.to(tl.bfloat16)
                        hi_s = a_hi_s.to(tl.float32)
                        an_hi = tl.sqrt(tl.sum(hi_s * hi_s, axis=1))
                        a_seg = a_seg - hi_s
                        a_lo_s = a_seg.to(tl.bfloat16)
                        lo_s = a_lo_s.to(tl.float32)
                    else:
                        exp_hi_s = tl.ceil(
                            tl.log2(tl.maximum(tl.max(tl.abs(a_seg), axis=1), 1e-30) * (1.0 / 448.0))
                        )
                        scale_hi_s = tl.exp2(exp_hi_s)
                        a_hi_s = (a_seg * tl.exp2(-exp_hi_s)[:, None]).to(tl.float8e4nv)
                        hi_s = a_hi_s.to(tl.float32) * scale_hi_s[:, None]
                        an_hi = tl.sqrt(tl.sum(hi_s * hi_s, axis=1))
                        a_seg = a_seg - hi_s
                        exp_lo_s = tl.ceil(
                            tl.log2(tl.maximum(tl.max(tl.abs(a_seg), axis=1), 1e-30) * (1.0 / 448.0))
                        )
                        scale_lo_s = tl.exp2(exp_lo_s)
                        a_lo_s = (a_seg * tl.exp2(-exp_lo_s)[:, None]).to(tl.float8e4nv)
                        lo_s = a_lo_s.to(tl.float32) * scale_lo_s[:, None]
                    quant_s = tl.sqrt(tl.sum((a_seg - lo_s) * (a_seg - lo_s), axis=1)) + sw_err
                    an_s = an_hi + tl.sqrt(tl.sum(lo_s * lo_s, axis=1))
                    allow_s = (e_base + quant_s) * (1.0 + 2.0**-20) + rounding * (base_mass + an_s)
                    allow_s = tl.where(allow_s < float("inf"), allow_s, float("inf"))
                    if (write_plan != 0) & (seg_write != 0):
                        g64 = g_seg.to(tl.int64)
                        tile = (row // 16).to(tl.int64)
                        r_in = (row % 16).to(tl.int64)
                        qseg_r0 = (tile * NSEG + g64) * 32 + r_in * 2
                        tl.store(Q_SEG + qseg_r0[:, None] * 128 + d[None, :], a_hi_s)
                        tl.store(Q_SEG + (qseg_r0 + 1)[:, None] * 128 + d[None, :], a_lo_s)
                        m_base = ((tile * NSEG + g64) * 8 + (r_in >> 1)) * 8 + (r_in & 1)
                        if not BF16:
                            tl.store(META_SEG + m_base + 0, scale_hi_s)
                            tl.store(META_SEG + m_base + 2, scale_lo_s)
                        tl.store(META_SEG + m_base + 4, allow_s)

                if NEED_ESTIMATE and ((SAMPLE_STEP == 1) & est_row):
                    if USE_ACTIVITY:
                        cols = tl.load(COLS + s)
                        ks = tl.load(STARTS + row)
                        ke = tl.load(ENDS + row)
                        inwin = (cols >= ks) & (cols < ke)
                    if not HOIST_K:
                        k8 = tl.load(KS + s[:, None] * 128 + d[None, :])
                    dots = tl.dot(q8, tl.trans(k8))  # [H, S]
                    pos_red = tl.sum(wt[:, None] * tl.maximum(dots, 0.0), axis=0)
                    if fold_residual:
                        pos_red += tl.sum(residual_weights[:, None] * dots, axis=0)
                    reduced = pos_red - tl.maximum(tl.sum(agg[:, None] * dots, axis=0), 0.0)
                    kscale_v = tl.load(KSCALE + s)
                    knsc_v = tl.load(KNSC + s)
                    bound = kscale_v * reduced + allow * knsc_v
                    inv = tl.load(INV + row)
                    c0 = -tl.load(ORIGIN + row) * inv
                    edge = tl.load(TH + row).to(tl.float32) + 1.0
                    slack = 2.0**-16 * tl.maximum(tl.maximum(tl.abs(c0), tl.abs(edge)), 1.0)
                    gate = tl.where((inv > 0) & (inv <= 3.4e38) & (tl.abs(c0) <= 3.4e38), (c0 - edge - slack) / inv,
                                    -float("inf"))
                    est_slot = (row // (G * stride)) * G + row % G
                    bit = (tl.arange(0, 32).to(tl.int64))[None, :]
                    win_words = tl.sum(tl.reshape(inwin.to(tl.int64), [S // 32, 32]) << bit, axis=1)
                    pass_words = tl.sum(tl.reshape((inwin & ~(bound <= gate)).to(tl.int64), [S // 32, 32]) << bit, axis=1)
                    w8 = tl.arange(0, S // 32)
                    tl.store(EST + est_slot * (S // 16) + w8, win_words.to(tl.uint32).to(tl.int32, bitcast=True))
                    tl.store(EST + est_slot * (S // 16) + S // 32 + w8, pass_words.to(tl.uint32).to(tl.int32, bitcast=True))
                    if USE_SEG:
                        # Exact proportional partition: for plan_cols[j] = floor((2j + 1) * L / 512) and L >= 512,
                        # floor(plan_cols[j] * NSEG / L) == j // (S // NSEG) identically, matching PruneSm100's
                        # tile-midpoint boundaries ceil((g + 1) * L / NSEG) for all L >= 128K (0/256 mismatch).
                        PER_SEG: tl.constexpr = S // NSEG
                        wd0 = tl.where(omit_neg[:, None], (-w)[:, None] * dots, 0.0).to(tl.bfloat16)
                        a_dots_mat = tl.dot(m_bf16, wd0)  # [NSEG, S]
                        diag_m = g_seg[:, None, None] == g_seg[None, :, None]
                        neg_seg = tl.reshape(
                            tl.sum(tl.where(diag_m, tl.reshape(a_dots_mat, [NSEG, NSEG, PER_SEG]), 0.0), axis=0),
                            [S],
                        )
                        allow_all = tl.reshape(tl.broadcast_to(allow_s[:, None], [NSEG, PER_SEG]), [S])
                        bound_seg = kscale_v * (pos_red - tl.maximum(neg_seg, 0.0)) + allow_all * knsc_v
                        pass_words_seg = tl.sum(
                            tl.reshape((inwin & ~(bound_seg <= gate)).to(tl.int64), [S // 32, 32]) << bit, axis=1
                        )
                        tl.store(
                            EST_SEG + est_slot * (S // 16) + w8,
                            win_words.to(tl.uint32).to(tl.int32, bitcast=True),
                        )
                        tl.store(
                            EST_SEG + est_slot * (S // 16) + S // 32 + w8,
                            pass_words_seg.to(tl.uint32).to(tl.int32, bitcast=True),
                        )


@triton.jit
def _key_norm_kernel(KV, SCALES, OUT, n, n_out, FLAG, BLOCK: tl.constexpr, GATED: tl.constexpr,
                     HAS_SCALES: tl.constexpr):
    """scale * ||k|| per key (||k|| without HAS_SCALES: BF16 keys), rounded up, and zeros to n_out, BLOCK keys at a
    time over the grid; GATED: only when FLAG in {1, 2} (K=64 computes knsc in _project_kv_k64_kernel)."""
    if GATED:
        f = tl.load(FLAG)
        if (f == 0) | (f >= 3):
            return
    d = tl.arange(0, 128)
    for start in range(tl.program_id(0) * BLOCK, n_out, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        valid = i < n
        k = tl.load(KV + i[:, None].to(tl.int64) * 128 + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        norm = tl.sqrt(tl.sum(k * k, axis=1))
        if HAS_SCALES:
            sc = tl.load(SCALES + i, mask=valid, other=0.0)
            norm = tl.where(sc >= 0.0, norm * sc, float("nan"))
        tl.store(OUT + i, tl.where(valid, norm * (1.0 + 2.0**-20), 0.0), mask=i < n_out)


def key_norms(plan, kv: torch.Tensor, flag: Optional[torch.Tensor] = None) -> None:
    """plan.knsc = scale * ||k|| of every key (only when flag is set, given one); a grid of a few programs an SM, so
    a gated launch the call does not need costs little."""
    n_out = plan.knsc.numel()
    grid = min(triton.cdiv(n_out, 64), 8 * launch.sm_count(kv.device.index))
    _key_norm_kernel[(grid,)](kv, plan.scales_or(kv), plan.knsc, kv.shape[0], n_out,
                              plan.knsc if flag is None else flag, BLOCK=64, GATED=flag is not None,
                              HAS_SCALES=plan.kv_scales is not None)


def _plan_layout_cols(layout: int, bf16: bool, cols: int) -> Tuple[bool, int, int]:
    """Return ``(has_lin, q_rows_per_q, w_cols)`` for layout 1 (SM100) or 2 (SM90)."""
    has_lin = layout == 1 and not bf16
    w_cols = cols + 4 if has_lin else cols
    return has_lin, (cols + 2 if has_lin else cols), w_cols


_ALPHA_CS_K64 = tl.constexpr(24.0)  # 2D Cauchy-Schwarz balance between ||k_T|| and ||k_A - bf16(k_A)||


_BASIS_OMEGA_READY: set = set()


@functools.lru_cache(maxsize=16)
def _basis_init_omega_t_cached(device_index: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(20261215)
    raw = torch.randn((128, 64), generator=gen, dtype=torch.float32)
    q_mat, _ = torch.linalg.qr(raw, mode="reduced")
    return q_mat.T.contiguous().to(torch.device("cuda", device_index))


def _prewarm_basis_omega(device_index: int) -> None:
    if not torch.cuda.is_current_stream_capturing():
        _basis_init_omega_t_cached(device_index)
        _BASIS_OMEGA_READY.add(device_index)


def _basis_init_omega_t(device_index: int) -> torch.Tensor:
    """Deterministic [64, 128] float32 starting subspace (row-major) for Stiefel subspace iteration."""
    if not torch.cuda.is_current_stream_capturing():
        t = _basis_init_omega_t_cached(device_index)
        _BASIS_OMEGA_READY.add(device_index)
        return t
    if device_index in _BASIS_OMEGA_READY:
        return _basis_init_omega_t_cached(device_index)
    gen = torch.Generator(device="cpu").manual_seed(20261215)
    raw = torch.randn((128, 64), generator=gen, dtype=torch.float32)
    q_mat, _ = torch.linalg.qr(raw, mode="reduced")
    return q_mat.T.contiguous().pin_memory().to(torch.device("cuda", device_index), non_blocking=True)


@triton.jit
def _split_basis_kernel(R_T, R_OUT, R_HI, R_LO, FLAG, GATED: tl.constexpr):
    """Transpose R_T [64, 128] -> R_OUT [128, 64] fp32 + (R_HI, R_LO) bf16 pair in one 1-CTA launch."""
    if GATED:
        if tl.load(FLAG) == 0:
            return
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    rt = tl.load(R_T + d64[:, None] * 128 + d128[None, :])
    r = tl.trans(rt)
    tl.store(R_OUT + d128[:, None] * 64 + d64[None, :], r)
    r_hi = r.to(tl.bfloat16)
    r_lo = (r - r_hi.to(tl.float32)).to(tl.bfloat16)
    tl.store(R_HI + d128[:, None] * 64 + d64[None, :], r_hi)
    tl.store(R_LO + d128[:, None] * 64 + d64[None, :], r_lo)


def compute_basis_64(
    q: torch.Tensor, weights: torch.Tensor, kv: torch.Tensor, flag: Optional[torch.Tensor] = None,
    basis_scratch: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Joint Q+K Stiefel top-64 orthonormal subspace minimizing tr(Sq(I-P)) * tr(Sk(I-P))
    via 2 outer x 2 inner subspace iterations (zero host sync, CUDA-graph safe).
    On SM100 (BF16), dispatches to the fully flag-gated 2-kernel CuTe DSL implementation
    (BasisCov64 + BasisStiefel64), writing split-K covariances into the caller-/call-owned
    ``basis_scratch`` buffer (or a fresh per-call allocation if ``None``)."""
    dev = q.device
    if launch.arch(q) == 10 and q.dtype == torch.bfloat16 and kv.dtype == torch.bfloat16:
        r_out = torch.empty((128, 64), dtype=torch.float32, device=dev)
        r_hi = torch.empty((128, 64), dtype=torch.bfloat16, device=dev)
        r_lo = torch.empty((128, 64), dtype=torch.bfloat16, device=dev)
        launch.compute_basis_64_sm100(
            q, weights, kv, _basis_init_omega_t(dev.index), r_out, r_hi, r_lo, flag,
            basis_scratch=basis_scratch,
        )
        return r_out, r_hi, r_lo
    step_q = max(1, q.shape[0] // 256)
    step_k = max(1, kv.shape[0] // 4096)
    x = (q[::step_q].float() * weights[::step_q].abs().unsqueeze(-1)).reshape(-1, 128)
    sq = x.T @ x
    ks_s = kv[::step_k].float()
    sk = ks_s.T @ ks_s
    tr_q = sq.diagonal().sum().clamp(min=1e-30)
    tr_k = sk.diagonal().sum().clamp(min=1e-30)
    # 2x initial weight on Sk accelerates convergence on lower-rank key spectra
    s_q, s_k = tr_q, tr_k * 0.5
    r_t = _basis_init_omega_t(dev.index)
    buf = torch.empty((64, 128), dtype=torch.float32, device=dev)
    buf2 = torch.empty((64, 128), dtype=torch.float32, device=dev)
    for o in range(2):
        m = sq / s_q + sk / s_k
        m = m / m.diagonal().sum().clamp(min=1e-30)
        for p in range(2):
            y_t = (r_t @ m).contiguous()
            launch.smem_chol_solve64((y_t @ y_t.T).contiguous(), y_t, buf, flag)
            r_t = buf
            if o == 1 and p == 1:
                launch.smem_chol_solve64((r_t @ r_t.T).contiguous(), r_t, buf2, flag)
                r_t = buf2
        if o == 0:
            s_q = (tr_q - (r_t * (r_t @ sq)).sum()).clamp(min=1e-6 * tr_q)
            s_k = (tr_k - (r_t * (r_t @ sk)).sum()).clamp(min=1e-6 * tr_k)
    r_out = torch.empty((128, 64), dtype=torch.float32, device=dev)
    r_hi = torch.empty((128, 64), dtype=torch.bfloat16, device=dev)
    r_lo = torch.empty((128, 64), dtype=torch.bfloat16, device=dev)
    _split_basis_kernel[(1,)](r_t, r_out, r_hi, r_lo,
                              r_out if flag is None else flag, GATED=flag is not None, num_warps=4)
    return r_out, r_hi, r_lo


@triton.jit
def _project_kv_k64_kernel(KV, R_HI, R_LO, KV_K64, KNSC, TAIL_NORM, n, n_out, FLAG,
                           BLOCK: tl.constexpr, GATED: tl.constexpr, MIN_FLAG: tl.constexpr):
    """Fused 1-pass projection of BF16 KV [n, 128] -> KV_K64 [n, 64] (BF16) + KNSC [n_out] + TAIL_NORM [n_out].
    Folds exact BF16 key quantization error ||k_A - bf16(k_A)|| into TAIL_NORM via 2D Cauchy-Schwarz (alpha=24)."""
    if GATED:
        if tl.load(FLAG) < MIN_FLAG:
            return
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    r_hi = tl.load(R_HI + d128[:, None] * 64 + d64[None, :])
    r_lo = tl.load(R_LO + d128[:, None] * 64 + d64[None, :])
    alpha2 = _ALPHA_CS_K64 * _ALPHA_CS_K64
    for start in range(tl.program_id(0) * BLOCK, n_out, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        valid = i < n
        k = tl.load(KV + i[:, None].to(tl.int64) * 128 + d128[None, :], mask=valid[:, None], other=0.0)
        kf = k.to(tl.float32)
        k_n2 = tl.sum(kf * kf, axis=1)
        ka = tl.dot(k, r_hi) + tl.dot(k, r_lo)
        ka_b = ka.to(tl.bfloat16)
        ka_diff = ka - ka_b.to(tl.float32)
        ka_n2 = tl.sum(ka * ka, axis=1)
        k_qerr2 = tl.sum(ka_diff * ka_diff, axis=1)
        knsc = tl.sqrt(k_n2) * (1.0 + 2.0**-20)
        k_t2 = tl.maximum(k_n2 - ka_n2, 0.0) + (2.0**-16) * k_n2
        tnorm = tl.sqrt(k_t2 + alpha2 * k_qerr2) * (1.0 + 2.0**-18)
        tl.store(KV_K64 + i[:, None].to(tl.int64) * 64 + d64[None, :], ka_b, mask=valid[:, None])
        tl.store(KNSC + i, tl.where(valid, knsc, 0.0), mask=i < n_out)
        tl.store(TAIL_NORM + i, tl.where(valid, tnorm, 0.0), mask=i < n_out)


@triton.jit(do_not_specialize=["estimate", "gated", "stride", "target_flag", "skip_est", "write_plan", "seg_gate"])
def _plan_k64_kernel(
    Q,  # [num_q, H, 128] bf16
    W,  # [num_q, H] fp32
    R_F32,  # [128, 64] fp32 orthonormal basis
    R_HI,  # [128, 64] bf16 high part
    R_LO,  # [128, 64] bf16 low part
    KS_A,  # [S, 64] bf16 projected sample keys (eval keys)
    KNSC_S,  # [S] fp32 sample full norms
    KTAIL_S,  # [S] fp32 sample combined tail norms
    COLS,  # [S] int32 sample positions
    ACTIVITY,  # [num_q, H] fp32 head activation rates
    SEG_MASKS,  # [num_q, 16] int32 per-segment mean>0 head bitmasks
    STARTS,
    ENDS,
    ORIGIN,
    INV,
    TH,
    QS,  # [padded * (R+2), 64] bf16 projected pruning operand (col-major per 8-row WG)
    WS,  # [num_q, R+2] fp32
    ALLOW,  # [num_q] fp32
    LTAIL,  # [num_q] fp32
    Q_SEG,  # [tiles * 16 * 16, 64] bf16 per-segment a_A_hi (16-col)
    META_SEG,  # [tiles * 16 * 16, 4] fp32 per-segment (1, 1, allow, l_comb)
    EST,  # [est_rows, EST_WORDS] int32
    EST_SEG,  # [est_rows, EST_WORDS] int32
    FLAG,
    SEG_FLAG,
    num_q,
    padded,
    total_pids,
    rounding,
    estimate,
    gated,
    stride,
    target_flag,
    skip_est,
    seg_gate,
    H: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    G: tl.constexpr,
    USE_ACTIVITY: tl.constexpr,
    NEED_ESTIMATE: tl.constexpr,
    USE_SEG: tl.constexpr,
    NEED_GLOBAL_A: tl.constexpr = True,
    NSEG: tl.constexpr = 16,
    WRITE_PLAN: tl.constexpr = True,
):
    """SM100 BF16 K=64 Joint Q+K Stiefel prefix planner: projects retained heads, 1-BF16 agg_hi,
    and 1-BF16 lin_hi onto R_64, with 2D Cauchy-Schwarz tail + K_A quantization Lipschitz and joint Q_qerr."""
    if gated != 0:
        fval = tl.load(FLAG)
        if target_flag == -1:
            if fval == 0:
                return
        else:
            if fval != target_flag:
                return
    if seg_gate > 0:
        if tl.load(SEG_FLAG) == 0:
            return
    elif seg_gate < 0:
        if tl.load(SEG_FLAG) != 0:
            return
    seg_write = 1
    if USE_SEG:
        if (gated != 0) & (estimate == 0) & (seg_gate == 0):
            seg_write = (tl.load(SEG_FLAG) != 0).to(tl.int32)
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    s = tl.arange(0, S)
    inv_alpha = 1.0 / _ALPHA_CS_K64
    n_progs = tl.num_programs(0).to(tl.int64)
    pid_start = tl.program_id(0).to(tl.int64)
    for pid in range(pid_start, total_pids.to(tl.int64), n_progs):
        row = pid
        if estimate != 0:
            row = (pid // G) * G * stride + pid % G
        est_row = _estimate_row(row, G, stride)
        skip = (estimate == 0) & (skip_est != 0) & est_row
        if not skip:
            wg = row // 8
            lr = row % 8
            ncol = R + 2
            if (estimate != 0) & (row >= num_q):
                pad_slot = (row // (G * stride)) * G + row % G
                tl.store(EST + pad_slot * (S // 16) + tl.arange(0, S // 16), tl.zeros([S // 16], dtype=tl.int32))
                if USE_SEG:
                    tl.store(EST_SEG + pad_slot * (S // 16) + tl.arange(0, S // 16), tl.zeros([S // 16], dtype=tl.int32))
            if row >= num_q:
                if WRITE_PLAN and (row < padded):
                    c = tl.arange(0, H)
                    dst_r = wg * (8 * ncol) + c * 8 + lr
                    tl.store(QS + dst_r[:, None] * 64 + d64[None, :],
                             tl.zeros([H, 64], dtype=tl.bfloat16), mask=(c < ncol)[:, None])
                    if USE_SEG:
                        if seg_write != 0:
                            g64 = tl.arange(0, NSEG).to(tl.int64)
                            tile = (row // 16).to(tl.int64)
                            r_in = (row % 16).to(tl.int64)
                            qseg_r = (tile * NSEG + g64) * 16 + r_in
                            tl.store(Q_SEG + qseg_r[:, None] * 64 + d64[None, :], tl.zeros([NSEG, 64], dtype=tl.bfloat16))
                            m_base = ((tile * NSEG + g64) * 8 + (r_in >> 1)) * 8 + (r_in & 1)
                            zf = tl.zeros([NSEG], dtype=tl.float32)
                            tl.store(META_SEG + m_base + 0, zf)
                            tl.store(META_SEG + m_base + 2, zf)
                            tl.store(META_SEG + m_base + 4, zf)
                            tl.store(META_SEG + m_base + 6, zf)
            else:
                h = tl.arange(0, H)
                q8 = tl.load(Q + row * H * 128 + h[:, None] * 128 + d128[None, :])
                q = q8.to(tl.float32)
                w = tl.load(W + row * H + h)
                qn = tl.sqrt(tl.sum(q * q, axis=1))
                if USE_ACTIVITY:
                    p = tl.load(ACTIVITY + row * H + h)
                else:
                    p = tl.full([H], 0.5, tl.float32)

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
                if tl.sum(omit_pos.to(tl.int32), axis=0) > 0:
                    gram = tl.dot(q8, tl.trans(q8))
                    pos_dot = tl.maximum(gram, 0.0)
                    gain = tl.where(kept[None, :], pos_dot * pos_dot / tl.maximum(qn * qn, 1e-30)[None, :], -1.0)
                    anchor = tl.argmax(gain, axis=1)
                    onehot = (hh == anchor[:, None]).to(tl.float32)
                    g_anchor = tl.maximum(tl.sum(gram * onehot, axis=1), 0.0)
                    n_anchor = tl.sum((qn * qn)[None, :] * onehot, axis=1)
                    alpha = tl.where(omit_pos, g_anchor / tl.maximum(n_anchor, 1e-30), 0.0)
                    wt += tl.sum(onehot * (w * alpha)[:, None], axis=0)
                    q_anchor = tl.dot(onehot.to(tl.bfloat16), q8)
                    v = tl.where(omit_pos[:, None], w[:, None] * (q - alpha[:, None] * q_anchor.to(tl.float32)), 0.0)
                    e_sep = tl.sum(tl.sqrt(tl.sum(v * v, axis=1)), axis=0)
                    v0 = v.to(tl.bfloat16)
                    v1 = (v - v0.to(tl.float32)).to(tl.bfloat16)
                    gv01 = tl.dot(v0, tl.trans(v1))
                    gv = tl.dot(v0, tl.trans(v0)) + (gv01 + tl.trans(gv01))
                    e_joint = tl.sqrt(tl.sum(tl.sum(tl.maximum(gv, 0.0), axis=1), axis=0) + 2.0**-12 * e_sep * e_sep)
                    e = tl.minimum(e_sep, e_joint)

                # Project q [H, 128] onto R_64 [128, 64]; load 16 KB R_HI/R_LO on demand from L1 so neither stays live.
                r_hi = tl.load(R_HI + d128[:, None] * 64 + d64[None, :])
                q_A = tl.dot(q8, r_hi)  # [H, 64] fp32
                r_lo = tl.load(R_LO + d128[:, None] * 64 + d64[None, :])
                q_A = q_A + tl.dot(q8, r_lo)
                q_A_b = q_A.to(tl.bfloat16)
                q_qerr = q_A - q_A_b.to(tl.float32)
                q_qerr_b = q_qerr.to(tl.bfloat16)
                # Compute q_proj -> q_T first so r_lo, r_hi2, q, q_qerr_b die before Gram matrices.
                q_proj = tl.dot(q_A_b, tl.trans(r_lo))
                r_hi2 = tl.load(R_HI + d128[:, None] * 64 + d64[None, :])
                q_proj = q_proj + tl.dot(q_A_b, tl.trans(r_hi2)) + tl.dot(q_qerr_b, tl.trans(r_hi2))
                q_T = q - q_proj  # [H, 128]

                # Joint prefix Q_A BF16 quantization residual (compute early so q_qerr dies immediately).
                vq = tl.where(kept[:, None], wt[:, None] * q_qerr, 0.0)
                vq_sep = tl.sum(tl.sqrt(tl.sum(vq * vq, axis=1)), axis=0)
                vq0 = vq.to(tl.bfloat16)
                vq1 = (vq - vq0.to(tl.float32)).to(tl.bfloat16)
                gvq01 = tl.dot(vq0, tl.trans(vq1))
                gvq = tl.dot(vq0, tl.trans(vq0)) + (gvq01 + tl.trans(gvq01))
                vq_joint = tl.sqrt(tl.sum(tl.sum(tl.maximum(gvq, 0.0), axis=1), axis=0) + 2.0**-12 * vq_sep * vq_sep)
                e_qerr = tl.minimum(vq_sep, vq_joint)

                if WRITE_PLAN:
                    slot = tl.where(kept, rank, R)
                    dst_r = wg * (8 * ncol) + slot * 8 + lr
                    tl.store(QS + dst_r[:, None] * 64 + d64[None, :], q_A_b, mask=kept[:, None])
                    tl.store(WS + row * ncol + slot, wt, mask=kept)
                    tl.store(WS + row * ncol + R, 1.0)
                    tl.store(WS + row * ncol + R + 1, 1.0)

                if NEED_GLOBAL_A:
                    agg = tl.where(omit_neg & (p >= 0.5), -w, 0.0)
                    a_A = tl.sum(agg[:, None] * q_A, axis=0)  # [64] -> lets q_A die before G_v when not USE_SEG
                    a_A_hi = a_A.to(tl.bfloat16)
                    a_A_hi_f = a_A_hi.to(tl.float32)
                    e_proj_g = (2.0**-14) * tl.sum(agg * qn, axis=0)
                    e_agg = tl.sqrt(tl.sum((a_A - a_A_hi_f) * (a_A - a_A_hi_f), axis=0)) + e_proj_g
                    aa_n2 = tl.sum(a_A * a_A, axis=0)
                    an = tl.sqrt(tl.sum(a_A_hi_f * a_A_hi_f, axis=0))
                    if WRITE_PLAN:
                        tl.store(QS + (wg * (8 * ncol) + R * 8 + lr) * 64 + d64, a_A_hi)
                    a_T = tl.sum(agg[:, None] * q_T, axis=0)  # [128]

                if USE_SEG:
                    g_seg = tl.arange(0, NSEG)
                    seg_m = tl.load(SEG_MASKS + row * NSEG + g_seg)
                    seg_bit = ((seg_m[:, None] >> h[None, :]) & 1) != 0
                    m_neg = omit_neg[None, :] & seg_bit
                    m_bf16 = m_neg.to(tl.bfloat16)
                    wqn = tl.where(omit_neg, (-w) * qn, 0.0)
                    seg_qn = tl.sum(tl.where(m_neg, wqn[None, :], 0.0), axis=1)
                    e_proj_s = 2.0**-14 * seg_qn

                # Exact joint ReLU Lipschitz L_tail = E_relu([wt * q_T; -a_T]); consume G_v immediately so q_T/v_T/G_v die.
                if USE_SEG:
                    v_T = tl.where(
                        kept[:, None],
                        wt[:, None] * q_T,
                        tl.where(omit_neg[:, None], (-w)[:, None] * q_T, 0.0),
                    )
                    vtn = tl.sqrt(tl.sum(v_T * v_T, axis=1))
                    gt_sep_q = tl.sum(tl.where(kept, vtn, 0.0), axis=0)
                    vt0 = v_T.to(tl.bfloat16)
                    vt1 = (v_T - vt0.to(tl.float32)).to(tl.bfloat16)
                    gv01 = tl.dot(vt0, tl.trans(vt1))
                    G_v = tl.dot(vt0, tl.trans(vt0)) + (gv01 + tl.trans(gv01))  # [H, H]
                    kept2 = kept[:, None] & kept[None, :]
                    ggt_sum = tl.sum(tl.sum(tl.where(kept2, tl.maximum(G_v, 0.0), 0.0), axis=1), axis=0)
                    if NEED_GLOBAL_A:
                        at_n2 = tl.sum(a_T * a_T, axis=0)
                        gt_sep = gt_sep_q + tl.sqrt(at_n2)
                        cross_t = tl.sum(tl.where(kept[:, None], v_T, 0.0) * (-a_T)[None, :], axis=1)
                        lt_joint = tl.sqrt(
                            ggt_sum
                            + 2.0 * tl.sum(tl.maximum(cross_t, 0.0), axis=0)
                            + at_n2
                            + 2.0**-12 * gt_sep * gt_sep
                        )
                        l_tail = tl.minimum(gt_sep, lt_joint)
                    gv0 = G_v.to(tl.bfloat16)
                    gv1 = (G_v - gv0.to(tl.float32)).to(tl.bfloat16)
                    tmp_t = tl.dot(m_bf16, gv0) + tl.dot(m_bf16, gv1)  # [NSEG, H]
                    at_n2_s = tl.maximum(tl.sum(tl.where(m_neg, tmp_t, 0.0), axis=1), 0.0)
                    cross_t_s = tl.sum(tl.where(kept[None, :], tl.maximum(-tmp_t, 0.0), 0.0), axis=1)
                    seg_vtn = tl.sum(tl.where(m_neg, vtn[None, :], 0.0), axis=1)
                    gt_sep_s = gt_sep_q + tl.sqrt(at_n2_s)
                    l_tail_s = tl.minimum(
                        gt_sep_s + e_proj_s,
                        tl.sqrt(
                            ggt_sum
                            + 2.0 * cross_t_s
                            + at_n2_s
                            + 2.0**-12 * (gt_sep_s * gt_sep_s + seg_vtn * seg_vtn)
                            + 2.0**-14 * seg_qn * (gt_sep_s + seg_qn)
                        ),
                    )
                else:
                    gt = tl.where(kept[:, None], wt[:, None] * q_T, 0.0)  # [H, 128]
                    gt_sep_q = tl.sum(tl.sqrt(tl.sum(gt * gt, axis=1)), axis=0)
                    if NEED_GLOBAL_A:
                        at_n2 = tl.sum(a_T * a_T, axis=0)
                        gt_sep = gt_sep_q + tl.sqrt(at_n2)
                        cross_t_sum = tl.sum(tl.maximum(tl.sum(gt * (-a_T)[None, :], axis=1), 0.0), axis=0)
                    gt0 = gt.to(tl.bfloat16)
                    gt1 = (gt - gt0.to(tl.float32)).to(tl.bfloat16)
                    ggt01 = tl.dot(gt0, tl.trans(gt1))
                    ggt = tl.dot(gt0, tl.trans(gt0)) + (ggt01 + tl.trans(ggt01))
                    ggt_sum = tl.sum(tl.sum(tl.maximum(ggt, 0.0), axis=1), axis=0)
                    if NEED_GLOBAL_A:
                        lt_joint = tl.sqrt(
                            ggt_sum
                            + 2.0 * cross_t_sum
                            + at_n2
                            + 2.0**-12 * gt_sep * gt_sep
                        )
                        l_tail = tl.minimum(gt_sep, lt_joint)

                # Linear half of retained heads: rematerialize q_A_f from q_A_b so q_A_f doesn't span q_T.
                ga = tl.where(kept[:, None], wt[:, None] * q_A_b.to(tl.float32), 0.0)  # [H, 64]
                q_lin = 0.5 * tl.sum(ga, axis=0)  # [64]
                q_lin_hi = q_lin.to(tl.bfloat16)
                q_lin_hi_f = q_lin_hi.to(tl.float32)
                e_lin = tl.sqrt(tl.sum((q_lin - q_lin_hi_f) * (q_lin - q_lin_hi_f), axis=0))
                lin_norm_q = tl.sqrt(tl.sum(q_lin_hi_f * q_lin_hi_f, axis=0))
                if WRITE_PLAN:
                    tl.store(QS + (wg * (8 * ncol) + (R + 1) * 8 + lr) * 64 + d64, q_lin_hi)

                if NEED_GLOBAL_A:
                    cross_a_sum = tl.sum(tl.maximum(tl.sum(ga * (-a_A)[None, :], axis=1), 0.0), axis=0)

                # Rigorous prefix L_A = E_relu([wt * q_A_f; -a_A]) for K_A BF16 quantization error
                if USE_SEG:
                    wq_A = tl.where(omit_neg[:, None], (-w)[:, None] * q_A, 0.0)
                    v_A = tl.where(kept[:, None], ga, wq_A)
                    van = tl.sqrt(tl.sum(v_A * v_A, axis=1))
                    ga_sep_q = tl.sum(tl.where(kept, van, 0.0), axis=0)
                    va0 = v_A.to(tl.bfloat16)
                    va1 = (v_A - va0.to(tl.float32)).to(tl.bfloat16)
                    gva01 = tl.dot(va0, tl.trans(va1))
                    G_va = tl.dot(va0, tl.trans(va0)) + (gva01 + tl.trans(gva01))  # [H, H]
                    gga_sum = tl.sum(tl.sum(tl.where(kept2, tl.maximum(G_va, 0.0), 0.0), axis=1), axis=0)
                    gva0 = G_va.to(tl.bfloat16)
                    gva1 = (G_va - gva0.to(tl.float32)).to(tl.bfloat16)
                    tmp_a = tl.dot(m_bf16, gva0) + tl.dot(m_bf16, gva1)  # [NSEG, H]
                    cross_a_s = tl.sum(tl.where(kept[None, :], tl.maximum(-tmp_a, 0.0), 0.0), axis=1)
                    seg_van = tl.sum(tl.where(m_neg, van[None, :], 0.0), axis=1)
                else:
                    ga_sep_q = tl.sum(tl.sqrt(tl.sum(ga * ga, axis=1)), axis=0)
                    ga0 = ga.to(tl.bfloat16)
                    ga1 = (ga - ga0.to(tl.float32)).to(tl.bfloat16)
                    gga01 = tl.dot(ga0, tl.trans(ga1))
                    gga = tl.dot(ga0, tl.trans(ga0)) + (gga01 + tl.trans(gga01))
                    gga_sum = tl.sum(tl.sum(tl.maximum(gga, 0.0), axis=1), axis=0)

                mass_base = tl.sum(tl.abs(w) * qn, axis=0) + tl.sum(tl.abs(wt) * qn, axis=0) + lin_norm_q + e
                if NEED_GLOBAL_A:
                    ga_sep = ga_sep_q + tl.sqrt(aa_n2)
                    la_joint = tl.sqrt(
                        gga_sum
                        + 2.0 * cross_a_sum
                        + aa_n2
                        + 2.0**-12 * ga_sep * ga_sep
                    )
                    l_A = tl.minimum(ga_sep, la_joint)
                    l_comb = tl.sqrt(l_tail * l_tail + (l_A * inv_alpha) * (l_A * inv_alpha)) * (1.0 + 2.0**-16)
                    mass = mass_base + an + l_comb
                    allow = (e + e_qerr + e_agg + e_lin) * (1.0 + 2.0**-18) + rounding * mass
                    allow = tl.where(allow < float("inf"), allow, float("inf"))
                    l_comb = tl.where(l_comb < float("inf"), l_comb, float("inf"))
                    if WRITE_PLAN:
                        tl.store(ALLOW + row, allow)
                        tl.store(LTAIL + row, l_comb)

                if USE_SEG:
                    wqa0 = wq_A.to(tl.bfloat16)
                    wqa1 = (wq_A - wqa0.to(tl.float32)).to(tl.bfloat16)
                    a_A_s = tl.dot(m_bf16, wqa0) + tl.dot(m_bf16, wqa1)  # [NSEG, 64]
                    a_A_hi_s = a_A_s.to(tl.bfloat16)
                    a_A_hi_f_s = a_A_hi_s.to(tl.float32)
                    e_agg_s = tl.sqrt(tl.sum((a_A_s - a_A_hi_f_s) * (a_A_s - a_A_hi_f_s), axis=1)) + e_proj_s
                    aa_n2_s = tl.sum(a_A_s * a_A_s, axis=1)
                    ga_sep_s = ga_sep_q + tl.sqrt(aa_n2_s)
                    l_A_s = tl.minimum(
                        ga_sep_s + e_proj_s,
                        tl.sqrt(
                            gga_sum
                            + 2.0 * cross_a_s
                            + aa_n2_s
                            + 2.0**-12 * (ga_sep_s * ga_sep_s + seg_van * seg_van)
                            + 2.0**-14 * seg_qn * (ga_sep_s + seg_qn)
                        ),
                    )
                    l_comb_s = tl.sqrt(
                        l_tail_s * l_tail_s + (l_A_s * inv_alpha) * (l_A_s * inv_alpha)
                    ) * (1.0 + 2.0**-16)
                    an_s = tl.sqrt(tl.sum(a_A_hi_f_s * a_A_hi_f_s, axis=1))
                    allow_s = (e + e_qerr + e_agg_s + e_lin) * (1.0 + 2.0**-18) + rounding * (
                        mass_base + an_s + l_comb_s
                    )
                    allow_s = tl.where(allow_s < float("inf"), allow_s, float("inf"))
                    l_comb_s = tl.where(l_comb_s < float("inf"), l_comb_s, float("inf"))
                    if WRITE_PLAN and (seg_write != 0):
                        g64 = g_seg.to(tl.int64)
                        tile = (row // 16).to(tl.int64)
                        r_in = (row % 16).to(tl.int64)
                        qseg_r = (tile * NSEG + g64) * 16 + r_in
                        tl.store(Q_SEG + qseg_r[:, None] * 64 + d64[None, :], a_A_hi_s)
                        m_base = ((tile * NSEG + g64) * 8 + (r_in >> 1)) * 8 + (r_in & 1)
                        tl.store(META_SEG + m_base + 4, allow_s)
                        tl.store(META_SEG + m_base + 6, l_comb_s)

                if NEED_ESTIMATE and est_row:
                    cols = tl.load(COLS + s)
                    ks = tl.load(STARTS + row)
                    ke = tl.load(ENDS + row)
                    inwin = (cols >= ks) & (cols < ke)
                    ks_a = tl.load(KS_A + s[:, None] * 64 + d64[None, :])  # [S, 64] bf16
                    dots = tl.dot(q_A_b, tl.trans(ks_a))  # [H, S]
                    ks_a_t = tl.trans(ks_a).to(tl.float32)
                    a_dots = tl.sum(a_A_hi_f[:, None] * ks_a_t, axis=0)
                    lin_dots = tl.sum(q_lin_hi_f[:, None] * ks_a_t, axis=0)
                    base_red = 0.5 * tl.sum(tl.where(kept[:, None], wt[:, None] * tl.abs(dots), 0.0), axis=0) + lin_dots
                    reduced = base_red - tl.maximum(a_dots, 0.0)
                    knsc_v = tl.load(KNSC_S + s)
                    ktail_v = tl.load(KTAIL_S + s)
                    bound = reduced + allow * knsc_v + l_comb * ktail_v
                    inv = tl.load(INV + row)
                    c0 = -tl.load(ORIGIN + row) * inv
                    edge = tl.load(TH + row).to(tl.float32) + 1.0
                    slack = 2.0**-16 * tl.maximum(tl.maximum(tl.abs(c0), tl.abs(edge)), 1.0)
                    gate = tl.where((inv > 0) & (inv <= 3.4e38) & (tl.abs(c0) <= 3.4e38), (c0 - edge - slack) / inv,
                                    -float("inf"))
                    est_slot = (row // (G * stride)) * G + row % G
                    bit = (tl.arange(0, 32).to(tl.int64))[None, :]
                    win_words = tl.sum(tl.reshape(inwin.to(tl.int64), [S // 32, 32]) << bit, axis=1)
                    pass_words = tl.sum(tl.reshape((inwin & (bound > gate)).to(tl.int64), [S // 32, 32]) << bit, axis=1)
                    w8 = tl.arange(0, S // 32)
                    tl.store(EST + est_slot * (S // 16) + w8, win_words.to(tl.uint32).to(tl.int32, bitcast=True))
                    tl.store(EST + est_slot * (S // 16) + S // 32 + w8, pass_words.to(tl.uint32).to(tl.int32, bitcast=True))
                    if USE_SEG:
                        # Same exact proportional segment identity floor(plan_cols[j] * NSEG / L) == j // PER_SEG.
                        PER_SEG: tl.constexpr = S // NSEG
                        a_dots_mat = tl.dot(a_A_hi_s, tl.trans(ks_a))  # [NSEG, S]
                        diag_m = g_seg[:, None, None] == g_seg[None, :, None]
                        neg_seg = tl.reshape(
                            tl.sum(tl.where(diag_m, tl.reshape(a_dots_mat, [NSEG, NSEG, PER_SEG]), 0.0), axis=0),
                            [S],
                        )
                        allow_all = tl.reshape(tl.broadcast_to(allow_s[:, None], [NSEG, PER_SEG]), [S])
                        lcomb_all = tl.reshape(tl.broadcast_to(l_comb_s[:, None], [NSEG, PER_SEG]), [S])
                        bound_seg = (base_red - tl.maximum(neg_seg, 0.0)) + allow_all * knsc_v + lcomb_all * ktail_v
                        pass_words_seg = tl.sum(
                            tl.reshape((inwin & (bound_seg > gate)).to(tl.int64), [S // 32, 32]) << bit, axis=1
                        )
                        tl.store(
                            EST_SEG + est_slot * (S // 16) + w8,
                            win_words.to(tl.uint32).to(tl.int32, bitcast=True),
                        )
                        tl.store(
                            EST_SEG + est_slot * (S // 16) + S // 32 + w8,
                            pass_words_seg.to(tl.uint32).to(tl.int32, bitcast=True),
                        )


@triton.jit(do_not_specialize=["nk"])
def _gather_plan_samples(KV, SCALES, OUT_COLS, KEYS, KEY_SCALES, NORMS, OUT_ACT_COLS, ACT_KEYS,
                         nk, row_stride, dim_stride,
                         NUM_SAMPLES: tl.constexpr, HAS_SCALES: tl.constexpr, GATHER_ACT: tl.constexpr,
                         BLOCK: tl.constexpr):
    """Gather the S=256 plan sample keys (and disjoint quarter-step activity samples when GATHER_ACT)
    while computing and writing their int32 column indices inline from runtime ``nk``:
      - plan col: ``floor((2*j + 1) * nk / (2 * S))`` in int64 (overflow-free for large/non-aligned ``nk``)
      - activity col: ``min(col + max(1, nk // (4 * S)), max(nk - 1, 0))`` in int64 (quarter_pos shift:
        stays inside the same KV segment while avoiding in-sample selection optimism).
    Eliminates separate GPU index-generation kernels and CUDA Graph replay nodes."""
    s = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, 128)
    s_i64 = s.to(tl.int64)
    nk_i64 = tl.zeros([], dtype=tl.int64) + nk
    col = ((2 * s_i64 + 1) * nk_i64) // (2 * NUM_SAMPLES)
    tl.store(OUT_COLS + s, col.to(tl.int32))
    key = tl.load(KV + col[:, None] * row_stride + d[None, :] * dim_stride)
    tl.store(KEYS + s[:, None] * 128 + d[None, :], key)
    key_f32 = key.to(tl.float32)
    norm = tl.sqrt(tl.sum(key_f32 * key_f32, axis=1))
    if HAS_SCALES:
        scale = tl.load(SCALES + col).to(tl.float32)
        norm = tl.where(scale >= 0.0, norm * scale, float("nan"))
    else:
        scale = tl.full([BLOCK], 1.0, tl.float32)
    tl.store(KEY_SCALES + s, scale)
    tl.store(NORMS + s, norm * (1.0 + 2.0**-20))
    if GATHER_ACT:
        raw_shift = nk_i64 // (4 * NUM_SAMPLES)
        shift = tl.where(raw_shift > 1, raw_shift, 1)
        last_col = tl.where(nk_i64 > 0, nk_i64 - 1, 0)
        col2 = tl.minimum(col + shift, last_col)
        tl.store(OUT_ACT_COLS + s, col2.to(tl.int32))
        key2 = tl.load(KV + col2[:, None] * row_stride + d[None, :] * dim_stride)
        tl.store(ACT_KEYS + s[:, None] * 128 + d[None, :], key2)


class _Plan:
    """Buffers and sample keys of one call's pruning plan (supports 3-way 16/24-col & 5-way BF16 K=64 on SM100)."""

    def __init__(self, q, weights, kv, kv_scales, ks, ke, origin, inv_delta, th_bucket, *,
                 cols: int = PRUNE_COLUMNS, three_way: bool = False, enable_k64: bool = False,
                 enable_seg: bool = True, basis_scratch: Optional[torch.Tensor] = None):
        num_q, _, dim = q.shape
        nk = kv.shape[0]
        dev = q.device
        self.nk = nk
        self.three_way = three_way
        self.enable_k64 = enable_k64
        self.ncols = cols
        self.alloc_cols = PRUNE_COLS_24 if three_way else cols
        self.layout = 2 if torch.cuda.get_device_capability(dev)[0] == 9 else 1
        self.bf16 = kv_scales is None
        self.activity = torch.empty_like(weights) if (self.layout == 1 and num_q > 64) else None
        cand_seg = (
            seg_count_for_kv(nk)
            if (
                enable_seg
                and self.activity is not None
                and nk >= SEG_MIN_KEYS
                and os.environ.get("FLASHTOPK_SEG_AGG", "1") != "0"
            )
            else 0
        )
        self.use_seg = cand_seg > 0 and (
            seg_costs_calibrated(dev.index, self.bf16, 128, cand_seg)
            or (enable_k64 and seg_costs_calibrated(dev.index, True, HEAD_DIM_K64, cand_seg))
        )
        self.seg_count = cand_seg if self.use_seg else 0
        self.seg_masks = (
            torch.empty((num_q, self.seg_count), dtype=torch.int32, device=dev) if self.use_seg else None
        )
        self.activity_estimated = False
        self.activity_complete = False
        group = 16
        self.padded = triton.cdiv(num_q, group) * group
        self.num_tiles_16 = self.padded // group
        alloc_q_per_row = self._q_rows_per_q(self.alloc_cols)
        alloc_w_cols = self._w_cols(self.alloc_cols)
        self.q_prune = torch.empty(self.padded * alloc_q_per_row, dim, dtype=q.dtype, device=dev)
        self.w_prune = torch.empty(num_q * alloc_w_cols, dtype=torch.float32, device=dev)
        self.allowance = torch.empty(num_q, dtype=torch.float32, device=dev)
        self.q_seg = (
            torch.empty((self.num_tiles_16 * self.seg_count * 32, dim), dtype=q.dtype, device=dev)
            if self.use_seg
            else None
        )
        self.meta_seg = (
            torch.empty((self.num_tiles_16 * self.seg_count * 16, 4), dtype=torch.float32, device=dev)
            if self.use_seg
            else None
        )
        self.est_rows = estimate_rows(num_q)
        self.est = torch.empty(self.est_rows, EST_WORDS, dtype=torch.int32, device=dev)
        self.est16_seg = (
            torch.empty(self.est_rows, EST_WORDS, dtype=torch.int32, device=dev) if self.use_seg else None
        )
        self.est24 = torch.empty(self.est_rows, EST_WORDS, dtype=torch.int32, device=dev) if three_way else None
        self.est16_k64 = torch.empty(self.est_rows, EST_WORDS, dtype=torch.int32, device=dev) if enable_k64 else None
        self.est16_k64_seg = (
            torch.empty(self.est_rows, EST_WORDS, dtype=torch.int32, device=dev)
            if (enable_k64 and self.use_seg)
            else None
        )
        self.est24_k64 = torch.empty(self.est_rows, EST_WORDS, dtype=torch.int32, device=dev) if enable_k64 else None
        self.l_tail = torch.empty(num_q, dtype=torch.float32, device=dev) if enable_k64 else None
        self.tail_norm = torch.empty((nk + 3) // 4 * 4, dtype=torch.float32, device=dev) if enable_k64 else None
        self.kv_k64 = torch.empty((nk, HEAD_DIM_K64), dtype=kv.dtype, device=dev) if enable_k64 else None
        self.ks_a = torch.empty((_PLAN_SAMPLES, HEAD_DIM_K64), dtype=kv.dtype, device=dev) if enable_k64 else None
        self.ktail_samples = torch.empty(_PLAN_SAMPLES, dtype=torch.float32, device=dev) if enable_k64 else None
        # Per-Selector (or per-call fallback) SM100 split-K covariance scratch for BasisCov64 -> BasisStiefel64.
        # When Selector.plan() pre-allocates and passes its own basis_scratch, _Plan reuses it with zero per-call
        # allocation; direct calls with basis_scratch=None allocate an isolated per-call / Graph-pool buffer.
        if enable_k64 and self.layout == 1 and self.bf16:
            if basis_scratch is not None:
                if (
                    basis_scratch.shape != launch.BASIS_SCRATCH_SHAPE
                    or basis_scratch.dtype != torch.float32
                    or basis_scratch.device != dev
                    or not basis_scratch.is_contiguous()
                ):
                    raise ValueError(
                        f"basis_scratch must be contiguous float32 {launch.BASIS_SCRATCH_SHAPE} on {dev}, "
                        f"got {tuple(basis_scratch.shape)} {basis_scratch.dtype} on {basis_scratch.device}"
                    )
                self.basis_scratch = basis_scratch
            else:
                self.basis_scratch = torch.empty(launch.BASIS_SCRATCH_SHAPE, dtype=torch.float32, device=dev)
        else:
            self.basis_scratch = None
        self.r_basis = None
        if th_bucket is None:
            origin = torch.zeros(num_q, dtype=torch.float32, device=dev)
            inv_delta = torch.zeros(num_q, dtype=torch.float32, device=dev)
            th_bucket = torch.zeros(num_q, dtype=torch.int32, device=dev)
        self.cols = torch.empty(_PLAN_SAMPLES, dtype=torch.int32, device=dev)
        self.k_samples = torch.empty((_PLAN_SAMPLES, dim), dtype=kv.dtype, device=dev)
        self.s_samples = torch.empty(_PLAN_SAMPLES, dtype=torch.float32, device=dev)
        # Padded to 4 floats, as the TMA of every per-key vector reads.
        self.knsc = torch.empty((nk + 3) // 4 * 4, dtype=torch.float32, device=dev)
        self.knsc_samples = torch.empty(_PLAN_SAMPLES, dtype=torch.float32, device=dev)
        if self.use_seg:
            self.act_cols = torch.empty(_PLAN_SAMPLES, dtype=torch.int32, device=dev)
            self.k_act_samples = torch.empty((_PLAN_SAMPLES, dim), dtype=kv.dtype, device=dev)
        else:
            self.act_cols = self.cols
            self.k_act_samples = self.k_samples
        _gather_plan_samples[(_PLAN_SAMPLES // 4,)](
            kv, self.s_samples if self.bf16 else kv_scales.reshape(-1), self.cols,
            self.k_samples, self.s_samples, self.knsc_samples, self.act_cols, self.k_act_samples,
            nk, *kv.stride(),
            NUM_SAMPLES=_PLAN_SAMPLES, HAS_SCALES=not self.bf16, GATHER_ACT=self.use_seg, BLOCK=4, num_warps=4,
        )
        self.kv_scales = kv_scales
        self.args = (q, weights, ks, ke, origin, inv_delta, th_bucket)

    def _has_lin(self, cols: int) -> bool:
        return _plan_layout_cols(self.layout, self.bf16, cols)[0]

    def _q_rows_per_q(self, cols: int) -> int:
        return _plan_layout_cols(self.layout, self.bf16, cols)[1]

    def _w_cols(self, cols: int) -> int:
        # SM100 linear-term layouts append lin_scale_hi/lo and pad to multiple of 4 (20 for 16-col, 28 for FP8 24-col).
        return _plan_layout_cols(self.layout, self.bf16, cols)[2]

    def rows(self, num_q: int, estimate: bool, flag: Optional[torch.Tensor], *,
             cols: Optional[int] = None, target_flag: int = 1, skip_est: bool = True, write_plan: bool = True,
             seg_flag: Optional[torch.Tensor] = None) -> None:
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
        use_activity = self.activity is not None
        use_seg_here = self.use_seg and (c == PRUNE_COLUMNS)
        nseg = self.seg_count if use_seg_here else 16
        need_estimate = not use_activity or estimate or flag is None
        stride = estimate_stride(num_q)
        is_finish = (flag is not None) and (not estimate)
        if use_activity and not self.activity_complete and (not estimate or not self.activity_estimated):
            seg_masks_arg = self.seg_masks if self.seg_masks is not None else self.activity.view(torch.int32)
            if estimate:
                launch.plan_head_activity(
                    q, self.k_act_samples, self.act_cols, ks, ke, self.activity, seg_masks_arg, flag,
                    self.est_rows, stride, True, False, self.bf16,
                    seg_count=self.seg_count if self.use_seg else 0,
                )
                self.activity_estimated = True
            elif is_finish and self.use_seg and seg_flag is not None:
                if self.bf16:
                    launch.plan_head_activity(
                        q, self.k_act_samples, self.act_cols, ks, ke, self.activity, seg_masks_arg, flag,
                        num_q, stride, False, self.activity_estimated, True,
                        seg_count=0, seg_flag=seg_flag, seg_mode=-1,
                    )
                launch.plan_head_activity(
                    q, self.k_act_samples, self.act_cols, ks, ke, self.activity, seg_masks_arg, flag,
                    num_q, stride, False, self.activity_estimated, self.bf16,
                    seg_count=self.seg_count, seg_flag=seg_flag, seg_mode=1,
                )
                self.activity_complete = True
            elif not (not self.bf16 and is_finish):
                launch.plan_head_activity(
                    q, self.k_act_samples, self.act_cols, ks, ke, self.activity, seg_masks_arg, flag,
                    num_q, stride, False, self.activity_estimated, self.bf16,
                    seg_count=0,
                )
                self.activity_complete = True
        hoist_k = self.bf16 and not use_activity
        if hoist_k and not estimate:
            grid = min(total_pids, 2 * sms)
        elif is_finish:
            grid = min(total_pids, 8 * sms)
        else:
            grid = total_pids
        # On SM100, adaptive finish dispatches to CuTe DSL PlanK128Sm100 (1 warp/row, 4 warps/CTA, zero spills),
        # so Triton _plan_kernel runs only for the small estimate pass (<=1024 rows) and SM90 fallback.
        # B200 (NVIDIA L20A, SM 10.0, 148 SMs) estimate-pass tuning (16-rep mirrored ABBA, L15/L46, 512K/1M,
        # 16/24-col, S=0/16/32, bit-exact across all configs; n_regs=255 caps occupancy at 4/2/1 CTAs/SM for 2/4/8w):
        # - FP8 estimate: num_warps=2 (no maxnreg cap) wins 6/6 cases because FP8 lacks BF16 hi/lo splitting
        #   (144-188 spills at 2w vs 320-368 on BF16) and doubles occupancy to 4 CTAs/SM (2 waves vs 4 waves):
        #   512K S16 Q=32K 0.12424 vs 0.16069 (4w) / 0.21456 (8w) ms (-22.7%); 512K S0 16-col 0.08640 vs 0.10941 (4w);
        #   512K S16 Q=8K 0.08491 vs 0.09875 (4w); 1M S32 L15/L46 0.13658/0.13619 vs 0.13931/0.13787 (4w);
        #   1M S0 24-col 0.07237 vs 0.07414 (4w). Lower maxnreg (128/192) spikes spills to 252-386 (+10-30% slower).
        # - BF16 estimate: num_warps=4 (no maxnreg cap) wins 6/6 cases by cutting spills 5x (320-368 -> 54-70):
        #   512K S16 Q=32K 0.10414 vs 0.11192 (2w) / 0.13398 (8w) ms; 1M S32 L15/L46 0.09651/0.09709 vs 0.12275/0.12190 (2w);
        #   512K S16 Q=8K 0.06835 vs 0.07565 (2w); 512K S0 16-col 0.07883 vs 0.07962 (2w); 1M S0 24-col 0.06203 vs 0.07133 (2w).
        # Explicit maxnreg=255 adds +12-42 spills vs unconstrained default None (0.001-0.006 ms slower).
        # Non-SM100 and non-estimate Triton fallback keep num_warps=4.
        seg_warps = 4
        est_warps = (2 if not self.bf16 else 4) if (self.layout == 1 and estimate) else 4
        use_cute_finish = self.layout == 1 and is_finish and use_activity
        if is_finish and use_seg_here and seg_flag is not None:
            fuse_0 = use_activity and not self.bf16
            if use_cute_finish:
                launch.plan_k128_finish(
                    q, weights, self.activity, q_view, w_view, self.allowance,
                    ks, q_view, w_view,
                    self.k_samples, self.cols, self.s_samples, self.knsc_samples,
                    ks, ke, origin, inv_delta, th_bucket,
                    est_buf, est_buf, flag, seg_flag,
                    num_q=num_q, padded=self.padded, ncols=c, stride=stride,
                    sample_step=_PLAN_SAMPLES // _FP8_FINISH_SAMPLES if fuse_0 else 1,
                    target_flag=target_flag, skip_est=skip_est, write_plan=write_plan, seg_gate=-1,
                    use_activity=not fuse_0, use_seg=False, need_global_a=True, nseg=0,
                    rounding=SCREEN_ROUNDING + _PLAN_ROUNDING, bf16=self.bf16,
                )
                launch.plan_k128_finish(
                    q, weights, self.activity, q_view, w_view, self.allowance,
                    self.seg_masks, self.q_seg, self.meta_seg,
                    self.k_samples, self.cols, self.s_samples, self.knsc_samples,
                    ks, ke, origin, inv_delta, th_bucket,
                    est_buf, self.est16_seg, flag, seg_flag,
                    num_q=num_q, padded=self.padded, ncols=c, stride=stride,
                    sample_step=1,
                    target_flag=target_flag, skip_est=skip_est, write_plan=write_plan, seg_gate=1,
                    use_activity=True, use_seg=True, need_global_a=False, nseg=nseg,
                    rounding=SCREEN_ROUNDING + _PLAN_ROUNDING, bf16=self.bf16,
                )
            else:
                # Global finish path (seg_flag == 0): exact baseline kernel (incl. FP8 fuse_finish with 64 samples).
                s_0 = _FP8_FINISH_SAMPLES if fuse_0 else _PLAN_SAMPLES
                _plan_kernel[(grid,)](
                    q, weights, self.k_samples, self.s_samples, self.knsc_samples, self.cols,
                    self.activity if (use_activity and not fuse_0) else weights,
                    ks,
                    ks, ke, origin, inv_delta, th_bucket, q_view, w_view, self.allowance,
                    q_view, w_view, est_buf, est_buf,
                    flag, seg_flag,
                    num_q, self.padded, total_pids, SCREEN_ROUNDING + _PLAN_ROUNDING, 0, 1,
                    stride, target_flag, int(skip_est), int(write_plan), -1,
                    H=q.shape[1], R=c - 2, S=s_0, SAMPLE_STEP=_PLAN_SAMPLES // s_0, G=EST_GROUP, BF16=self.bf16,
                    LAYOUT=self.layout, HOIST_K=hoist_k, USE_ACTIVITY=use_activity and not fuse_0,
                    NEED_ESTIMATE=False, USE_SEG=False,
                    num_warps=4, num_stages=1,
                )
                # Segmented finish path (seg_flag != 0): fast BF16-split Tensor Core segmented planner.
                _plan_kernel[(grid,)](
                    q, weights, self.k_samples, self.s_samples, self.knsc_samples, self.cols,
                    self.activity if use_activity else weights,
                    self.seg_masks,
                    ks, ke, origin, inv_delta, th_bucket, q_view, w_view, self.allowance,
                    self.q_seg, self.meta_seg, est_buf, self.est16_seg,
                    flag, seg_flag,
                    num_q, self.padded, total_pids, SCREEN_ROUNDING + _PLAN_ROUNDING, 0, 1,
                    stride, target_flag, int(skip_est), int(write_plan), 1,
                    H=q.shape[1], R=c - 2, S=_PLAN_SAMPLES, SAMPLE_STEP=1, G=EST_GROUP, BF16=self.bf16,
                    LAYOUT=self.layout, HOIST_K=hoist_k, USE_ACTIVITY=use_activity,
                    NEED_ESTIMATE=False, USE_SEG=True, NEED_GLOBAL_A=False, NSEG=nseg,
                    num_warps=seg_warps, num_stages=1,
                )
        elif use_cute_finish and not use_seg_here:
            fuse_finish = not self.bf16
            launch.plan_k128_finish(
                q, weights, self.activity, q_view, w_view, self.allowance,
                ks, q_view, w_view,
                self.k_samples, self.cols, self.s_samples, self.knsc_samples,
                ks, ke, origin, inv_delta, th_bucket,
                est_buf, est_buf, flag, seg_flag,
                num_q=num_q, padded=self.padded, ncols=c, stride=stride,
                sample_step=_PLAN_SAMPLES // _FP8_FINISH_SAMPLES if fuse_finish else 1,
                target_flag=target_flag, skip_est=skip_est, write_plan=write_plan, seg_gate=0,
                use_activity=not fuse_finish, use_seg=False, need_global_a=True, nseg=0,
                rounding=SCREEN_ROUNDING + _PLAN_ROUNDING, bf16=self.bf16,
            )
        else:
            fuse_finish = use_activity and not self.bf16 and is_finish
            samples = _FP8_FINISH_SAMPLES if fuse_finish else _PLAN_SAMPLES
            _plan_kernel[(grid,)](
                q, weights, self.k_samples, self.s_samples, self.knsc_samples, self.cols,
                self.activity if (use_activity and not fuse_finish) else weights,
                self.seg_masks if use_seg_here else ks,
                ks, ke, origin, inv_delta, th_bucket, q_view, w_view, self.allowance,
                self.q_seg if use_seg_here else q_view,
                self.meta_seg if use_seg_here else w_view,
                est_buf,
                self.est16_seg if use_seg_here else est_buf,
                ks if flag is None else flag,
                ks if seg_flag is None else seg_flag,
                num_q, self.padded, total_pids, SCREEN_ROUNDING + _PLAN_ROUNDING, int(estimate), int(flag is not None),
                stride, target_flag, int(skip_est), int(write_plan), 0,
                H=q.shape[1], R=c - 2, S=samples, SAMPLE_STEP=_PLAN_SAMPLES // samples, G=EST_GROUP, BF16=self.bf16,
                LAYOUT=self.layout, HOIST_K=hoist_k, USE_ACTIVITY=use_activity and not fuse_finish,
                NEED_ESTIMATE=need_estimate, USE_SEG=use_seg_here, NSEG=nseg,
                num_warps=est_warps if estimate else (seg_warps if use_seg_here else 4), num_stages=1,
            )

    def prepare_k64_samples(self, kv: torch.Tensor, flag: Optional[torch.Tensor]) -> None:
        q, weights = self.args[0], self.args[1]
        self.r_basis = compute_basis_64(q, weights, kv, flag=flag, basis_scratch=self.basis_scratch)
        _, r_hi, r_lo = self.r_basis
        # Project the 256 sample keys onto R_64 (gated on flag != 0)
        _project_kv_k64_kernel[(4,)](
            self.k_samples, r_hi, r_lo, self.ks_a, self.knsc_samples, self.ktail_samples,
            _PLAN_SAMPLES, _PLAN_SAMPLES, self.k_samples if flag is None else flag,
            BLOCK=64, GATED=flag is not None, MIN_FLAG=1, num_warps=4,
        )

    def project_kv_k64(self, kv: torch.Tensor, flag: Optional[torch.Tensor]) -> None:
        _, r_hi, r_lo = self.r_basis
        n_out = self.knsc.numel()
        grid = min(triton.cdiv(n_out, 64), 8 * launch.sm_count(kv.device.index))
        _project_kv_k64_kernel[(grid,)](
            kv, r_hi, r_lo, self.kv_k64, self.knsc, self.tail_norm,
            kv.shape[0], n_out, self.knsc if flag is None else flag,
            BLOCK=64, GATED=flag is not None, MIN_FLAG=3, num_warps=4,
        )

    def rows_k64(self, num_q: int, estimate: bool, flag: Optional[torch.Tensor], *,
                 cols: int = PRUNE_COLUMNS, target_flag: int = 3, write_plan: bool = True,
                 seg_flag: Optional[torch.Tensor] = None) -> None:
        q, weights, ks, ke, origin, inv_delta, th_bucket = self.args
        r_f32, r_hi, r_lo = self.r_basis
        est_buf = self.est24_k64 if cols == PRUNE_COLS_24 else self.est16_k64
        q_view = self.q_prune.view(-1)[: self.padded * cols * HEAD_DIM_K64].view(-1, HEAD_DIM_K64)
        w_view = self.w_prune[: num_q * cols].view(num_q, cols)
        total_pids = self.est_rows if estimate else self.padded
        sms = launch.sm_count(q.device.index)
        use_activity = self.activity is not None
        use_seg_here = self.use_seg and (cols == PRUNE_COLUMNS)
        nseg = self.seg_count if use_seg_here else 16
        q_seg_k64 = (
            self.q_seg.view(-1)[: self.num_tiles_16 * self.seg_count * 16 * HEAD_DIM_K64].view(-1, HEAD_DIM_K64)
            if use_seg_here
            else q_view
        )
        stride = estimate_stride(num_q)
        is_finish = (flag is not None) and (not estimate)
        grid = min(total_pids, 8 * sms) if is_finish else total_pids
        # On SM100, K=64 adaptive finish dispatches to CuTe DSL PlanK64Sm100 (4 warps/row x 2 rows/CTA,
        # fused sG3 Pythagorean tail-Gram, zero spills), so Triton _plan_k64_kernel runs only for the Level-2
        # estimate pass (<=1024 rows) and non-SM100 fallback.
        # B200 (NVIDIA L20A, SM 10.0, 148 SMs) estimate-pass tuning (16-rep mirrored ABBA, L15/L46, 512K/1M,
        # Q=8K/32K, 16/24-col, S=0/16/32, bit-exact across all configs; n_regs=255 -> 4/2/1 CTAs/SM for 2/4/8w):
        # - Global estimate (USE_SEG=False): num_warps=2 (unconstrained maxnreg=None) wins 4/4 cases (4 CTAs/SM,
        #   506 spills, 25,600 B SMEM): 512K 16-col 0.15350 vs 0.16944 (4w) / 0.26259 (8w) ms (-9.4% / -41.5%);
        #   512K/1M L15/L46 24-col 0.13699-0.13832 vs 0.15574-0.15610 (4w) / 0.23296-0.23352 (8w) ms (-11-12%).
        # - Segmented estimate (USE_SEG=True): num_warps=4 (unconstrained maxnreg=None) wins 4/4 cases (2 CTAs/SM,
        #   170-202 spills vs 524-534 at 2w, 28,672 B SMEM): 512K S16 Q=32K 0.15306 vs 0.20235 (2w) / 0.19387 (8w) ms;
        #   1M S32 L15 0.15126 vs 0.19120 (2w) / 0.17110 (8w) ms; 512K S16 Q=8K 0.10118 vs 0.11939 (2w) / 0.12427 (8w);
        #   1M S32 L46 0.14922 vs 0.21733 (2w) / 0.17010 (8w) ms (-12% to -31%).
        # Omitting explicit maxnreg=255 reduces segmented spills (222->170 S16, 220->202 S32) and trims 0-4 us;
        # capping maxnreg=128/192 inflates spills to 356-780 and degrades every config by +15-68%.
        k64_warps_seg = 4
        k64_warps_glob = 2
        use_cute_k64_finish = self.layout == 1 and is_finish and use_activity
        inv_alpha = 1.0 / 24.0
        if is_finish and use_seg_here and seg_flag is not None:
            if use_cute_k64_finish:
                launch.plan_k64_finish(
                    q, weights, r_hi, r_lo, self.ks_a, self.knsc_samples, self.ktail_samples, self.cols,
                    self.activity, ks,
                    ks, ke, origin, inv_delta, th_bucket,
                    q_view, w_view, self.allowance, self.l_tail,
                    q_view, w_view, est_buf, est_buf,
                    flag, seg_flag,
                    num_q=num_q, padded=self.padded, rounding=SCREEN_ROUNDING + _PLAN_ROUNDING,
                    inv_alpha=inv_alpha, stride=stride, target_flag=target_flag,
                    write_plan=write_plan, seg_gate=-1, ncols=cols, nseg=0,
                    use_activity=True, use_seg=False, need_global_a=True,
                )
                launch.plan_k64_finish(
                    q, weights, r_hi, r_lo, self.ks_a, self.knsc_samples, self.ktail_samples, self.cols,
                    self.activity, self.seg_masks,
                    ks, ke, origin, inv_delta, th_bucket,
                    q_view, w_view, self.allowance, self.l_tail,
                    q_seg_k64, self.meta_seg, est_buf, self.est16_k64_seg,
                    flag, seg_flag,
                    num_q=num_q, padded=self.padded, rounding=SCREEN_ROUNDING + _PLAN_ROUNDING,
                    inv_alpha=inv_alpha, stride=stride, target_flag=target_flag,
                    write_plan=write_plan, seg_gate=1, ncols=cols, nseg=nseg,
                    use_activity=True, use_seg=True, need_global_a=False,
                )
            else:
                _plan_k64_kernel[(grid,)](
                    q, weights, r_f32, r_hi, r_lo, self.ks_a, self.knsc_samples, self.ktail_samples, self.cols,
                    self.activity if use_activity else weights,
                    ks,
                    ks, ke, origin, inv_delta, th_bucket,
                    q_view, w_view, self.allowance, self.l_tail,
                    q_view, w_view, est_buf, est_buf,
                    flag, seg_flag,
                    num_q, self.padded, total_pids, SCREEN_ROUNDING + _PLAN_ROUNDING,
                    0, 1, stride, target_flag, 0, -1,
                    H=q.shape[1], R=cols - 2, S=_PLAN_SAMPLES, G=EST_GROUP,
                    USE_ACTIVITY=use_activity, NEED_ESTIMATE=False, USE_SEG=False, WRITE_PLAN=write_plan,
                    num_warps=k64_warps_glob, num_stages=1,
                )
                _plan_k64_kernel[(grid,)](
                    q, weights, r_f32, r_hi, r_lo, self.ks_a, self.knsc_samples, self.ktail_samples, self.cols,
                    self.activity if use_activity else weights,
                    self.seg_masks,
                    ks, ke, origin, inv_delta, th_bucket,
                    q_view, w_view, self.allowance, self.l_tail,
                    q_seg_k64, self.meta_seg, est_buf, self.est16_k64_seg,
                    flag, seg_flag,
                    num_q, self.padded, total_pids, SCREEN_ROUNDING + _PLAN_ROUNDING,
                    0, 1, stride, target_flag, 0, 1,
                    H=q.shape[1], R=cols - 2, S=_PLAN_SAMPLES, G=EST_GROUP,
                    USE_ACTIVITY=use_activity, NEED_ESTIMATE=False, USE_SEG=True, NEED_GLOBAL_A=False,
                    NSEG=nseg, WRITE_PLAN=write_plan,
                    num_warps=k64_warps_seg, num_stages=1,
                )
        elif use_cute_k64_finish and not use_seg_here:
            launch.plan_k64_finish(
                q, weights, r_hi, r_lo, self.ks_a, self.knsc_samples, self.ktail_samples, self.cols,
                self.activity, ks,
                ks, ke, origin, inv_delta, th_bucket,
                q_view, w_view, self.allowance, self.l_tail,
                q_view, w_view, est_buf, est_buf,
                flag, seg_flag,
                num_q=num_q, padded=self.padded, rounding=SCREEN_ROUNDING + _PLAN_ROUNDING,
                inv_alpha=inv_alpha, stride=stride, target_flag=target_flag,
                write_plan=write_plan, seg_gate=0, ncols=cols, nseg=0,
                use_activity=True, use_seg=False, need_global_a=True,
            )
        else:
            _plan_k64_kernel[(grid,)](
                q, weights, r_f32, r_hi, r_lo, self.ks_a, self.knsc_samples, self.ktail_samples, self.cols,
                self.activity if use_activity else weights,
                self.seg_masks if use_seg_here else ks,
                ks, ke, origin, inv_delta, th_bucket,
                q_view, w_view, self.allowance, self.l_tail,
                q_seg_k64,
                self.meta_seg if use_seg_here else w_view,
                est_buf,
                self.est16_k64_seg if use_seg_here else est_buf,
                ks if flag is None else flag,
                ks if seg_flag is None else seg_flag,
                num_q, self.padded, total_pids, SCREEN_ROUNDING + _PLAN_ROUNDING,
                int(estimate), int(flag is not None), stride, target_flag, 0, 0,
                H=q.shape[1], R=cols - 2, S=_PLAN_SAMPLES, G=EST_GROUP,
                USE_ACTIVITY=use_activity, NEED_ESTIMATE=estimate, USE_SEG=use_seg_here,
                NSEG=nseg, WRITE_PLAN=write_plan,
                num_warps=k64_warps_seg if use_seg_here else k64_warps_glob, num_stages=1,
            )

    def scales_or(self, kv: torch.Tensor) -> torch.Tensor:
        """The kv scales for the key-norm kernel; any float tensor for BF16 keys (HAS_SCALES off, never read)."""
        return self.knsc if self.kv_scales is None else self.kv_scales

    def seg_operands(self, cols: int = PRUNE_COLUMNS, head_dim: int = 128):
        """Return ``(q_seg, meta_seg, seg_count)`` for 16-col SM100 segmented pruning."""
        if not self.use_seg or cols != PRUNE_COLUMNS:
            return None, None, 0
        if head_dim == HEAD_DIM_K64:
            q_seg = self.q_seg.view(-1)[: self.num_tiles_16 * self.seg_count * 16 * HEAD_DIM_K64].view(-1, HEAD_DIM_K64)
        else:
            q_seg = self.q_seg
        return q_seg, self.meta_seg, self.seg_count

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

    def operands_k64(self, cols: int = PRUNE_COLUMNS):
        num_q = self.args[0].shape[0]
        return (
            self.q_prune.view(-1)[: self.padded * cols * HEAD_DIM_K64].view(-1, HEAD_DIM_K64),
            self.w_prune[: num_q * cols].view(num_q, cols),
            self.allowance,
            self.l_tail,
            self.kv_k64,
            self.knsc,
            self.tail_norm,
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
K64_MIN_KEYS = 512 * 1024
K64_MIN_WORK = 4096 * 1024 * 1024  # num_q * seq_len_kv >= 4G (1M x 4K+, 768K x 6K+, 512K x 8K+)

# Pruning's kernels over the scan's, per call: p * 128K / L (key norms and the plan, per row as the scan is per key)
# + c (the mask, a fixed share, and the refine's fixed part) + b * U (the refine of the kept share U of the row
# groups' windows: estimate_shares' union). Keys are (device, dtype) for 16-col, (device, dtype, 24) for SM100
# 24-col, and (device, "bf16", cols, 64) for SM100 BF16 K=64 SVD-Q.
PRUNE_COSTS = {
    # B200 global paths: pure OLS incremental updates on top of frozen baseline f2e005c2 for the SM100 CuTe
    # planners (PlanK128Sm100, PlanK64Sm100, BasisCov64/Stiefel64), persistent PlanHeadActivity, and FP8 24-col
    # 232/40 PruneSm100, sharing unchanged refine slope b (prune_refine is unchanged from f2e005c2 -> zero refine
    # double-counting). Sunk pre-decision stages (sample_scores+seed_prep, _gather_plan_samples ~0.022-0.025 ms,
    # Level-1 estimate ~0.155-0.239 ms; and for flag!=0 K=64 paths BasisCov64+BasisStiefel64+sample projection
    # 0.429-0.431 ms + Level-2 estimate 0.338-0.403 ms, vs 0.055+0.108 ms gated skip on flag==0) are shared across
    # routes at each decision boundary and excluded from y_glob/y_seg.
    # Calibrated on B200 (NVIDIA L20A, PCI 0x290110DE/0x199910DE, SM 10.0, 148 SMs; Megatron GLM-5.1 calibration
    # layers [0,8,15,23,31,38,46,54,62,69] x 128K-1M x multi-window [causal, half, sliding_256k/128k, packed_2/4],
    # 6-rep symmetric ABBA median staged timings [ms] resetting activity_complete=False per rep against literal
    # f2e005c2, zero overlap with holdout; x_rt = 131072 / L_eff_rt matching Decide/DecideK64 8-row sampled union
    # window; y_glob = ((T_fin_cand+T_msk_cand) - (T_fin_base+T_msk_base)) / T_scan = dp * x_rt + dc; deployed =
    # round(p_base + dp, 4), round(c_base + dc, 4) with no hand multipliers/floors):
    ("B200", "fp8"): (0.1088, 0.5119, 1.7035),           # N=140, dp=-0.05954±0.00281, dc=-0.01584±0.00234, RMSE=0.01776, R2=0.7643
    ("B200", "bf16"): (0.1168, 0.5622, 1.8229),          # N=140, dp=-0.04129±0.00123, dc=+0.00165±0.00103, RMSE=0.00779, R2=0.8902
    ("B200", "fp8", 24): (0.1216, 0.6485, 1.7720),       # N=110, dp=-0.03341±0.00203, dc=-0.01646±0.00099, RMSE=0.00487, R2=0.7154
    ("B200", "bf16", 24): (0.0514, 0.8097, 1.9511),      # N=110, dp=-0.03866±0.00186, dc=+0.00240±0.00091, RMSE=0.00447, R2=0.7995
    ("B200", "bf16", 16, 64): (0.1516, 0.4380, 1.8229),  # N=130, dp=-0.09842±0.00291, dc=+0.00302±0.00160, RMSE=0.00874, R2=0.8995
    ("B200", "bf16", 24, 64): (0.1700, 0.5314, 1.9511),  # N=130, dp=-0.08003±0.00196, dc=-0.00358±0.00107, RMSE=0.00588, R2=0.9290
    # B200 16-col segmented PAA paths: (dev, dtype, cols=16, head_dim, seg_count) -> (p_glob+dp, c_glob+dc, b).
    # Same calibration run & runtime feature x_rt; y_seg = median_r((T_fin_seg[r]+T_msk_seg[r]) -
    # (T_fin_glob[r]+T_msk_glob[r])) / median(T_scan) = dp * x_rt + dc (paired within-rep difference before median
    # cancels B200 dynamic boost-tier transitions that bias marginal component-median differences), sharing refine
    # slope b (no refine double-counting). Deployed values are exact 4-decimal OLS estimates
    # round(p_glob_raw+dp, 4), round(c_glob_raw+dc, 4) (avoiding double rounding from f2e005c2).
    # Uncalibrated devices (unknown SM100, GB300, SM90, etc.) return None in _lookup_table_seg and fall back
    # explicitly to global pruning unless an explicit FLASHTOPK_PRUNE_COSTS_16_*_SEG* override is set.
    ("B200", "fp8", 16, 128, 16): (0.1255, 0.5129, 1.7035),   # N=70, dp=+0.01672±0.00114, dc=+0.00106±0.00127, RMSE=0.00585, R2=0.7589
    ("B200", "fp8", 16, 128, 32): (0.1289, 0.5113, 1.7035),   # N=70, dp=+0.02018±0.00243, dc=-0.00054±0.00092, RMSE=0.00304, R2=0.5026
    ("B200", "bf16", 16, 128, 16): (0.1300, 0.5669, 1.8229),  # N=70, dp=+0.01323±0.00088, dc=+0.00469±0.00098, RMSE=0.00448, R2=0.7704
    ("B200", "bf16", 16, 128, 32): (0.1277, 0.5660, 1.8229),  # N=70, dp=+0.01086±0.00279, dc=+0.00379±0.00105, RMSE=0.00348, R2=0.1822
    ("B200", "bf16", 16, 64, 16): (0.1606, 0.4456, 1.8229),   # N=60, dp=+0.00900±0.00151, dc=+0.00755±0.00106, RMSE=0.00324, R2=0.3800
    ("B200", "bf16", 16, 64, 32): (0.1690, 0.4450, 1.8229),   # N=70, dp=+0.01746±0.00245, dc=+0.00696±0.00092, RMSE=0.00306, R2=0.4267
    ("GB300", "fp8"): (0.0162, 0.6059, 2.2516),
    ("GB300", "bf16"): (0.0618, 0.6000, 2.0606),
    ("GB300", "fp8", 24): (0.0387, 0.6900, 1.7092),
    ("GB300", "bf16", 24): (0.0705, 0.8225, 1.6576),
    ("GB300", "bf16", 16, 64): (0.1200, 0.4100, 2.0606),
    ("GB300", "bf16", 24, 64): (0.1200, 0.4800, 1.6576),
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
    return seq_len_kv >= THREE_WAY_MIN_KEYS and launch.arch(q) == 10


def k64_eligible(q: torch.Tensor, seq_len_kv: int) -> bool:
    """Whether SM100 BF16 adaptive pruning also evaluates K=64 Joint Q+K Stiefel prefix bounds."""
    if os.environ.get("FLASHTOPK_K64", "1") == "0":
        return False
    return (
        q.dtype == torch.bfloat16
        and launch.arch(q) == 10
        and seq_len_kv >= K64_MIN_KEYS
        and q.shape[0] * seq_len_kv >= K64_MIN_WORK
    )


def _seg_cost_env(head_dim: int, seg_count: int) -> Optional[str]:
    prefix = "FLASHTOPK_PRUNE_COSTS_16_K64_SEG" if head_dim == HEAD_DIM_K64 else "FLASHTOPK_PRUNE_COSTS_16_SEG"
    return os.environ.get(f"{prefix}{seg_count}") or os.environ.get(prefix)


def _resolve_device_key(device_index: int) -> Tuple[str, set]:
    words = set(torch.cuda.get_device_name(device_index).split())
    cap = torch.cuda.get_device_capability(device_index)
    arch_dev = "GB300" if cap >= (10, 3) else ARCH_DEVICE.get(cap[0], "H800")
    return arch_dev, words


def _lookup_table_global(device_index: int, bf16: bool, cols: int, head_dim: int) -> Tuple[float, float, float]:
    arch_dev, words = _resolve_device_key(device_index)
    kind = "bf16" if bf16 else "fp8"
    if head_dim == HEAD_DIM_K64:
        for key, costs in PRUNE_COSTS.items():
            if len(key) == 4 and key[0] in words and key[1] == kind and key[2] == cols and key[3] == 64:
                return costs
        if (arch_dev, kind, cols, 64) in PRUNE_COSTS:
            return PRUNE_COSTS[(arch_dev, kind, cols, 64)]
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


# Verified device-name aliases for calibrated segmented-pruning hardware.
# Each entry maps (name_token, compute_capability) -> canonical PRUNE_COSTS device key.
# "L20A" on SM 10.0 is the OEM/cloud SKU name of the calibrated B200 SXM GPU:
#   - PCI ID 0x290110DE / sub-device 0x199910DE, SM 10.0, 148 SMs, L2 126.5 MiB
#   - NVML (nvidia-smi memory.total / nvmlDeviceGetMemoryInfo_v2.total):
#       192,265,846,784 B = 183,359 MiB physical HBM3e FB total (incl. reserved 762,707,968 B = 727.375 MiB,
#       shown rounded as 728 MiB by nvidia-smi memory.reserved)
#   - CUDA Runtime (torch.cuda.get_device_properties(0).total_memory / mem_get_info(0)[1]):
#       191,503,138,816 B = 182,631.625 MiB usable global memory (= NVML total - NVML reserved exactly)
# Unknown SM100 GPUs (e.g. GB200, B100, RTX PRO 6000, uncalibrated SM100 SKUs) are NOT aliased
# here, so _lookup_table_seg returns None and they fall back explicitly to global pruning.
_SEG_DEVICE_CAPS = {
    "B200": (10, 0),
}
_SEG_DEVICE_ALIASES = {
    ("L20A", (10, 0)): "B200",
}


def _resolve_seg_device(device_index: int) -> Optional[str]:
    """Canonical PRUNE_COSTS device key for segmented pruning, or None if uncalibrated."""
    words = set(torch.cuda.get_device_name(device_index).split())
    cap = torch.cuda.get_device_capability(device_index)
    calibrated = {key[0] for key in PRUNE_COSTS if len(key) == 5}
    for dev_key in calibrated:
        req_cap = _SEG_DEVICE_CAPS.get(dev_key)
        if dev_key in words and (req_cap is None or cap == req_cap):
            return dev_key
    for (alias_tok, req_cap), dev_key in _SEG_DEVICE_ALIASES.items():
        if alias_tok in words and cap == req_cap and dev_key in calibrated:
            return dev_key
    return None


def _lookup_table_seg(device_index: int, bf16: bool, cols: int, head_dim: int,
                      seg_count: int) -> Optional[Tuple[float, float, float]]:
    if seg_count <= 0 or cols != PRUNE_COLUMNS or (head_dim == HEAD_DIM_K64 and not bf16):
        return None
    seg_dev = _resolve_seg_device(device_index)
    if seg_dev is None:
        return None
    kind = "bf16" if bf16 else "fp8"
    return PRUNE_COSTS.get((seg_dev, kind, cols, head_dim, seg_count))


def seg_costs_calibrated(device_index: int, bf16: bool, head_dim: int = 128, seg_count: int = 16) -> bool:
    """Whether segmented 16-col pruning has a calibrated PRUNE_COSTS entry (or env override) on this GPU.
    Unknown or uncalibrated GPUs (e.g. unknown SM100, GB300, SM90) return False and fall back explicitly
    to the global pruning path unless an explicit segmented env override is set."""
    if seg_count <= 0 or (head_dim == HEAD_DIM_K64 and not bf16):
        return False
    if _seg_cost_env(head_dim, seg_count):
        return True
    return _lookup_table_seg(device_index, bf16, PRUNE_COLUMNS, head_dim, seg_count) is not None


@functools.lru_cache(maxsize=None)
def prune_costs(device_index: int, bf16: bool, cols: int = PRUNE_COLUMNS, head_dim: int = 128,
                seg_count: int = 0) -> Tuple[float, float, float]:
    """(p, c, b) of PRUNE_COSTS for this GPU; pass seg_count in {16, 32} for segmented 16-col paths."""
    if seg_count > 0:
        if cols == PRUNE_COLUMNS and not (head_dim == HEAD_DIM_K64 and not bf16):
            seg_env = _seg_cost_env(head_dim, seg_count)
            if seg_env:
                p, c, b = (float(x) for x in seg_env.split(","))
                return p, c, b
            seg_tab = _lookup_table_seg(device_index, bf16, cols, head_dim, seg_count)
            if seg_tab is not None:
                base_env = os.environ.get(
                    "FLASHTOPK_PRUNE_COSTS_16_K64" if head_dim == HEAD_DIM_K64 else "FLASHTOPK_PRUNE_COSTS"
                )
                if base_env:
                    p0, c0, b0 = (float(x) for x in base_env.split(","))
                    p_tab, c_tab, _ = _lookup_table_global(device_index, bf16, cols, head_dim)
                    return p0 + (seg_tab[0] - p_tab), c0 + (seg_tab[1] - c_tab), b0
                return seg_tab
        # Uncalibrated device or uncalibrated path: fall back explicitly to global cost.
        return prune_costs(device_index, bf16, cols, head_dim, 0)
    if head_dim == HEAD_DIM_K64:
        env = os.environ.get("FLASHTOPK_PRUNE_COSTS_24_K64" if cols == PRUNE_COLS_24 else "FLASHTOPK_PRUNE_COSTS_16_K64")
    else:
        env = os.environ.get("FLASHTOPK_PRUNE_COSTS_24" if cols == PRUNE_COLS_24 else "FLASHTOPK_PRUNE_COSTS")
    if env:
        p, c, b = (float(x) for x in env.split(","))
        return p, c, b
    return _lookup_table_global(device_index, bf16, cols, head_dim)


@functools.lru_cache(maxsize=4096)
def adaptive_threshold(device_index: int, bf16: bool, seq_len_kv: int, cols: int = PRUNE_COLUMNS) -> float:
    """The group estimate at or below which a call prunes: where pruning's predicted cost meets the scan's,
    p * 128K / L + c + b * U = 1."""
    p, c, b = prune_costs(device_index, bf16, cols)
    return min(max((1.0 - p * 131072 / seq_len_kv - c) / b, 0.0), 1.0)


def pruning_workspace_bytes(num_q: int, seq_len_kv: int, dtype: torch.dtype, arch_major: int, *,
                            three_way: bool = False, enable_k64: bool = False,
                            enable_seg: bool = False, include_basis_scratch: bool = True) -> int:
    """Peak transient bytes of one call's pruning plan (_Plan) and survivor bitmask (prune_mask).

    Set ``include_basis_scratch=False`` when the caller (e.g. ``Selector.plan()``) already owns and counts
    ``launch.BASIS_SCRATCH_BYTES`` in its own workspace."""
    if num_q <= 0 or seq_len_kv <= 0:
        return 0
    bf16 = dtype == torch.bfloat16
    elem_bytes = 2 if bf16 else 1
    alloc_cols = PRUNE_COLS_24 if three_way else PRUNE_COLUMNS
    _, alloc_q_per_row, alloc_w_cols = _plan_layout_cols(2 if arch_major == 9 else 1, bf16, alloc_cols)
    padded = ((num_q + 15) // 16) * 16
    num_tiles_16 = padded // 16
    est_rows = estimate_rows(num_q)
    knsc_elems = ((seq_len_kv + 3) // 4) * 4
    has_act = arch_major == 10 and num_q > 64
    has_seg = (
        enable_seg
        and has_act
        and seq_len_kv >= SEG_MIN_KEYS
        and os.environ.get("FLASHTOPK_SEG_AGG", "1") != "0"
    )
    seg_count = seg_count_for_kv(seq_len_kv) if has_seg else 0
    plan_bytes = (
        padded * alloc_q_per_row * 128 * elem_bytes
        + num_q * alloc_w_cols * 4
        + num_q * 4
        + (num_q * 32 * 4 if has_act else 0)
        + (2 if three_way else 1) * est_rows * EST_WORDS * 4
        + _PLAN_SAMPLES * (128 * elem_bytes + 8 + 4)
        + knsc_elems * 4
    )
    if has_seg:
        plan_bytes += (
            num_q * seg_count * 4
            + num_tiles_16 * seg_count * 32 * 128 * elem_bytes
            + num_tiles_16 * seg_count * 16 * 4 * 4
            + est_rows * EST_WORDS * 4
            + _PLAN_SAMPLES * (128 * elem_bytes + 4)
        )
    if enable_k64:
        if arch_major == 10:
            basis_tmp_bytes = launch.BASIS_SCRATCH_BYTES if include_basis_scratch else 0
        else:
            basis_tmp_bytes = 128 * 128 * 8 + 64 * 64 * 8
        plan_bytes += (
            seq_len_kv * HEAD_DIM_K64 * 2
            + knsc_elems * 4
            + num_q * 4
            + (3 if has_seg else 2) * est_rows * EST_WORDS * 4
            + _PLAN_SAMPLES * (HEAD_DIM_K64 * 2 + 4)
            + 128 * HEAD_DIM_K64 * 8
            + basis_tmp_bytes
        )
    m0, m1, m2 = launch.mask_shape(num_q, seq_len_kv)
    return plan_bytes + m0 * m1 * m2 * 4


def adaptive_estimate(q, weights, kv, kv_scales, ks, ke, origin, inv_delta, th_bucket, flag, scan_ks, prune_ks,
                      estimate=None, prune24_ks=None, *, use_eff_window: bool = False,
                      prune16_k64_ks=None, prune24_k64_ks=None, seg_flag=None, basis_scratch=None):
    """The plan of the estimate groups' rows, then the GPU's choice: ``flag`` (int32[1]) in
    {0: scan, 1: 16-col K=128, 2: 24-col K=128, 3: 16-col K=64, 4: 24-col K=64}, and ``seg_flag`` (int32[1]) in {0, 1}."""
    num_q, seq_len_kv = q.shape[0], kv.shape[0]
    three_way = prune24_ks is not None
    enable_k64 = prune16_k64_ks is not None and prune24_k64_ks is not None
    plan = _Plan(q, weights, kv, kv_scales, ks, ke, origin, inv_delta, th_bucket,
                 three_way=three_way, enable_k64=enable_k64, enable_seg=(seg_flag is not None),
                 basis_scratch=basis_scratch)
    plan.rows(num_q, True, None)
    if three_way:
        plan.rows(num_q, True, None, cols=PRUNE_COLS_24, write_plan=False)
    p16, c16, b16 = prune_costs(q.device.index, kv_scales is None)
    p24, c24, b24 = prune_costs(q.device.index, kv_scales is None, PRUNE_COLS_24) if three_way else (0.0, 0.0, 0.0)
    use_seg_128 = (
        plan.use_seg
        and (seg_flag is not None)
        and seg_costs_calibrated(q.device.index, kv_scales is None, 128, plan.seg_count)
    )
    p16s, c16s, b16s = (
        prune_costs(q.device.index, kv_scales is None, PRUNE_COLUMNS, 128, plan.seg_count)
        if use_seg_128
        else (p16, c16, b16)
    )
    launch.decide(
        plan.est, plan.est24 if three_way else plan.est,
        plan.est16_seg if use_seg_128 else plan.est, ks, ke, scan_ks, prune_ks,
        prune24_ks if three_way else prune_ks, flag, seg_flag, seq_len_kv,
        p16, c16, b16, p24, c24, b24, p16s, c16s, b16s,
        estimate, three_way=three_way, use_eff_window=use_eff_window, use_seg_eval=use_seg_128,
    )
    if enable_k64:
        # Gated on flag[0] != 0: zero work on Random/Init where Scan already beat K=128!
        plan.prepare_k64_samples(kv, flag)
        plan.rows_k64(num_q, True, flag, cols=PRUNE_COLUMNS, target_flag=-1, write_plan=False)
        plan.rows_k64(num_q, True, flag, cols=PRUNE_COLS_24, target_flag=-1, write_plan=False)
        p16k, c16k, b16k = prune_costs(q.device.index, True, PRUNE_COLUMNS, HEAD_DIM_K64)
        p24k, c24k, b24k = prune_costs(q.device.index, True, PRUNE_COLS_24, HEAD_DIM_K64)
        use_seg_k64 = (
            plan.use_seg
            and (seg_flag is not None)
            and seg_costs_calibrated(q.device.index, True, HEAD_DIM_K64, plan.seg_count)
        )
        p16ks, c16ks, b16ks = (
            prune_costs(q.device.index, True, PRUNE_COLUMNS, HEAD_DIM_K64, plan.seg_count)
            if use_seg_k64
            else (p16k, c16k, b16k)
        )
        launch.decide_k64(
            plan.est, plan.est24, plan.est16_seg if use_seg_128 else plan.est,
            plan.est16_k64, plan.est24_k64, plan.est16_k64_seg if use_seg_k64 else plan.est16_k64,
            ks, ke, prune_ks, prune24_ks, prune16_k64_ks, prune24_k64_ks, flag, seg_flag, seq_len_kv,
            p16, c16, b16, p24, c24, b24, p16k, c16k, b16k, p24k, c24k, b24k,
            p16s, c16s, b16s, p16ks, c16ks, b16ks, estimate,
            use_seg_eval=use_seg_128, use_seg_eval_k64=use_seg_k64,
        )
    return plan


def adaptive_finish(plan, kv, flag, seg_flag=None):
    """The pruning kernels' operands: key norms (when flag in {1, 2}), K=64 KV projection (when flag in {3, 4}),
    and the remaining rows for the chosen width."""
    key_norms(plan, kv, flag)
    num_q = plan.args[0].shape[0]
    plan.rows(num_q, False, flag, target_flag=1, skip_est=True, write_plan=True, seg_flag=seg_flag)
    if plan.three_way:
        plan.rows(num_q, False, flag, cols=PRUNE_COLS_24, target_flag=2, skip_est=False, write_plan=True)
    if plan.enable_k64:
        plan.project_kv_k64(kv, flag)
        plan.rows_k64(num_q, False, flag, cols=PRUNE_COLUMNS, target_flag=3, write_plan=True, seg_flag=seg_flag)
        plan.rows_k64(num_q, False, flag, cols=PRUNE_COLS_24, target_flag=4, write_plan=True)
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
    plan = _Plan(q, weights, kv, kv_scales, ks, ke, origin, inv_delta, th_bucket, cols=cols, enable_seg=False)
    key_norms(plan, kv)
    plan.rows(num_q, False, None, cols=cols)
    return plan.operands(cols=cols)
