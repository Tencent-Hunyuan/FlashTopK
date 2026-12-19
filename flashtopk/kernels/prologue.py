# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Small per-row prologue kernels in CuTe DSL.

  * SampleGather: gathers the shared sample keys kv[p_j] and FP8 scales (4-float tail padded), computes each row's
    sample window [lo, hi), and zeros the call's health in one launch;
  * Decide: adaptive pruning's device-side choice (2-way scan vs 16-col, or 3-way scan vs 16-col vs 24-col) using
    the estimate groups' effective union window length, writing the row's window to the chosen path and empty windows
    to the others.
"""

from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32

from .common import HEAD_DIM, fmax, load_global_v4_b32, select_i32, store_global_v4_b32
from .selection import HEALTH_WORDS
from .simt import THREADS, WARPS


@cute.jit
def samples_below(x, seq_len_kv, samples) -> Int32:
    """Shared-sample keys p_j = floor((2j + 1) L / (2M)) below x: p_j < x iff (2j + 1) L <= 2Mx - 1."""
    n = Int32(0)
    if x > 0:
        odd_max = (cutlass.Int64(2) * cutlass.Int64(samples) * cutlass.Int64(x) - 1) // cutlass.Int64(seq_len_kv)
        n = Int32(min((odd_max + 1) // 2, cutlass.Int64(samples)))
    return n


class SampleGather:
    """Fused shared-sample prep: gathers kv[p_j] and optional FP8 scales[p_j] (4-float zero padded), computes
    [lo, hi), and zeros health in one 128-bit coalesced launch."""

    def __init__(self, *, bf16: bool = False, has_scales: Optional[bool] = None):
        self.bf16 = bf16
        self.has_scales = (not bf16) if has_scales is None else (has_scales and not bf16)
        self.row_bytes = HEAD_DIM * (2 if bf16 else 1)
        self.chunks_per_row = self.row_bytes // 16

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,
        kv_scales: cute.Tensor,
        ks: cute.Tensor,
        ke: cute.Tensor,
        kv_out: cute.Tensor,
        scales_out: cute.Tensor,
        lo: cute.Tensor,
        hi: cute.Tensor,
        health: cute.Tensor,
        num_q: Int32,
        seq_len_kv: Int32,
        samples: Int32,
        padded_samples: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = max((num_q + THREADS - 1) // THREADS, (padded_samples + 15) // 16)
        self.kernel(
            kv, kv_scales, ks, ke, kv_out, scales_out, lo, hi, health,
            num_q, seq_len_kv, samples, padded_samples,
        ).launch(grid=(grid_x, 1, 1), block=[THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self, mKV, mScales, mKs, mKe, mKVOut, mScalesOut, mLo, mHi, mHealth,
        num_q: Int32, seq_len_kv: Int32, samples: Int32, padded_samples: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        if (bid == 0) & (tid < HEALTH_WORDS):
            mHealth[tid] = cutlass.Int64(0)
        r = bid * THREADS + tid
        if r < num_q:
            mLo[r] = samples_below(mKs[r], seq_len_kv, samples)
            mHi[r] = samples_below(mKe[r], seq_len_kv, samples)
        j = bid * 16 + (tid // 16)
        lane_s = tid % 16
        if j < samples:
            pos = ((cutlass.Int64(2) * cutlass.Int64(j) + 1) * cutlass.Int64(seq_len_kv)) // (
                cutlass.Int64(2) * cutlass.Int64(samples)
            )
            if lane_s < self.chunks_per_row:
                elem_bytes = 2 if self.bf16 else 1
                src_addr = mKV.iterator.toint() + pos * cutlass.Int64(mKV.layout.stride[0]) * cutlass.Int64(
                    elem_bytes
                ) + cutlass.Int64(lane_s * 16)
                dst_addr = mKVOut.iterator.toint() + cutlass.Int64(j) * cutlass.Int64(self.row_bytes) + cutlass.Int64(
                    lane_s * 16
                )
                v0, v1, v2, v3 = load_global_v4_b32(src_addr)
                store_global_v4_b32(dst_addr, v0, v1, v2, v3)
            if cutlass.const_expr(self.has_scales):
                if lane_s == 0:
                    mScalesOut[j] = mScales[Int32(pos)]
        elif j < padded_samples:
            if cutlass.const_expr(self.has_scales):
                if lane_s == 0:
                    mScalesOut[j] = Float32(0.0)


EST_GROUP = 8  # the refine's row group (refine_sm90 / refine_sm100 BLOCK_Q)
PLAN_SAMPLES = 256
EST_WORDS = 16  # an estimate row's in-window mask over the 256 sample keys (8 words), then its past-the-gate mask


class Decide:
    """Device-side adaptive pruning choice: 2-way (0: scan, 1: 16-col) or 3-way (0: scan, 1: 16-col, 2: 24-col),
    plus global vs segmented PAA negative-head aggregation gating via seg_flag.

    seg_eval_mode: 0 = seg_flag omitted (no segmented eval, do not write mSegFlag);
                   1 = seg_flag provided with segmented pruning disabled (write mSegFlag[0] = 0);
                   2 = evaluate segmented pruning and write mSegFlag[0] = seg_choice."""

    def __init__(self, *, three_way: bool = False, use_eff_window: bool = False):
        self.three_way = three_way
        self.use_eff_window = use_eff_window

    @cute.jit
    def __call__(
        self,
        est16: cute.Tensor,
        est24: cute.Tensor,
        est16_seg: cute.Tensor,
        ks: cute.Tensor,
        ke: cute.Tensor,
        scan_ks: cute.Tensor,
        prune16_ks: cute.Tensor,
        prune24_ks: cute.Tensor,
        flag: cute.Tensor,
        seg_flag: cute.Tensor,
        estimate: cute.Tensor,
        num_q: Int32,
        seq_len_kv: Int32,
        seg_eval_mode: Int32,
        p16: Float32,
        c16: Float32,
        b16: Float32,
        p24: Float32,
        c24: Float32,
        b24: Float32,
        p16_seg: Float32,
        c16_seg: Float32,
        b16_seg: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            est16, est24, est16_seg, ks, ke, scan_ks, prune16_ks, prune24_ks, flag, seg_flag, estimate,
            num_q, seq_len_kv, seg_eval_mode, p16, c16, b16, p24, c24, b24, p16_seg, c16_seg, b16_seg,
        ).launch(grid=((num_q + THREADS - 1) // THREADS, 1, 1), block=[THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self, mEst16, mEst24, mEst16Seg, mKs, mKe, mScanKs, mPrune16Ks, mPrune24Ks, mFlag, mSegFlag, mEstimate,
        num_q: Int32, seq_len_kv: Int32, seg_eval_mode: Int32,
        p16: Float32, c16: Float32, b16: Float32,
        p24: Float32, c24: Float32, b24: Float32,
        p16_seg: Float32, c16_seg: Float32, b16_seg: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        eval_seg = (seg_eval_mode & Int32(2)) != Int32(0)
        smem = utils.SmemAllocator()
        sWin = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
        sPass16 = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
        sPass16Seg = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
        sPass24 = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
        groups = mEst16.layout.shape[0] // EST_GROUP
        half = EST_WORDS // 2
        n_win = Float32(0.0)
        n_pass16 = Float32(0.0)
        n_pass16_seg = Float32(0.0)
        n_pass24 = Float32(0.0)
        for g in cutlass.range(tid, groups, THREADS, unroll=1):
            for w in cutlass.range_constexpr(half):
                win = Int32(0)
                kept16 = Int32(0)
                kept16_seg = Int32(0)
                kept24 = Int32(0)
                for r in cutlass.range_constexpr(EST_GROUP):
                    win = win | mEst16[(g * EST_GROUP + r, w)]
                    kept16 = kept16 | mEst16[(g * EST_GROUP + r, half + w)]
                    if eval_seg:
                        kept16_seg = kept16_seg | mEst16Seg[(g * EST_GROUP + r, half + w)]
                    if cutlass.const_expr(self.three_way):
                        kept24 = kept24 | mEst24[(g * EST_GROUP + r, half + w)]
                n_win = n_win + Float32(cute.arch.popc(win))
                n_pass16 = n_pass16 + Float32(cute.arch.popc(kept16))
                if eval_seg:
                    n_pass16_seg = n_pass16_seg + Float32(cute.arch.popc(kept16_seg))
                if cutlass.const_expr(self.three_way):
                    n_pass24 = n_pass24 + Float32(cute.arch.popc(kept24))
        n_win = cute.arch.warp_reduction_sum(n_win)
        n_pass16 = cute.arch.warp_reduction_sum(n_pass16)
        if eval_seg:
            n_pass16_seg = cute.arch.warp_reduction_sum(n_pass16_seg)
        if cutlass.const_expr(self.three_way):
            n_pass24 = cute.arch.warp_reduction_sum(n_pass24)
        if tid % 32 == 0:
            sWin[tid // 32] = n_win
            sPass16[tid // 32] = n_pass16
            sPass16Seg[tid // 32] = n_pass16_seg
            if cutlass.const_expr(self.three_way):
                sPass24[tid // 32] = n_pass24
        cute.arch.sync_threads()
        n_win = Float32(0.0)
        n_pass16 = Float32(0.0)
        n_pass16_seg = Float32(0.0)
        n_pass24 = Float32(0.0)
        for w in cutlass.range_constexpr(WARPS):
            n_win = n_win + sWin[w]
            n_pass16 = n_pass16 + sPass16[w]
            n_pass16_seg = n_pass16_seg + sPass16Seg[w]
            if cutlass.const_expr(self.three_way):
                n_pass24 = n_pass24 + sPass24[w]

        plan_l = Float32(seq_len_kv)
        if cutlass.const_expr(self.use_eff_window):
            if groups > 0:
                plan_l = fmax(Float32(seq_len_kv) * (n_win / Float32(groups * 256)), Float32(1.0))
        plan_scale = Float32(131072.0) / plan_l

        share16 = Float32(1.0)
        if n_win > Float32(0.0):
            share16 = n_pass16 / n_win
        cost16 = p16 * plan_scale + c16 + b16 * share16
        eff_cost16 = cost16
        eff_share16 = share16
        want_seg16 = Int32(0)
        if eval_seg & (n_win > Float32(0.0)):
            share16_seg = n_pass16_seg / n_win
            cost16_seg = p16_seg * plan_scale + c16_seg + b16_seg * share16_seg
            if cost16_seg < cost16:
                eff_cost16 = cost16_seg
                eff_share16 = share16_seg
                want_seg16 = Int32(1)

        choice = Int32(0)
        seg_choice = Int32(0)
        best_cost = Float32(1.0)
        best_share = eff_share16
        if (n_win > Float32(0.0)) & (eff_cost16 <= best_cost):
            choice = Int32(1)
            seg_choice = want_seg16
            best_cost = eff_cost16
            best_share = eff_share16
        if cutlass.const_expr(self.three_way):
            share24 = Float32(1.0)
            if n_win > Float32(0.0):
                share24 = n_pass24 / n_win
            cost24 = p24 * plan_scale + c24 + b24 * share24
            if (n_win > Float32(0.0)) & (cost24 < best_cost):
                choice = Int32(2)
                seg_choice = Int32(0)
                best_cost = cost24
                best_share = share24

        if (bid == 0) & (tid == 0):
            mFlag[0] = choice
            if seg_eval_mode != Int32(0):
                mSegFlag[0] = seg_choice
            mEstimate[0] = best_share
        r = bid * THREADS + tid
        if r < num_q:
            s = mKs[r]
            e = mKe[r]
            mScanKs[r] = select_i32(choice == Int32(0), s, e)
            mPrune16Ks[r] = select_i32(choice == Int32(1), s, e)
            if cutlass.const_expr(self.three_way):
                mPrune24Ks[r] = select_i32(choice == Int32(2), s, e)


class SmemCholSolve64:
    """Fused 1-CTA (256 threads) bank-conflict-free SMEM Cholesky(G [64, 64]) + forward solve L * Q_t = Y_t [64, 128].
    128 threads solve all 128 columns of Y_t in parallel with broadcast LDS on sL (0 bank conflicts, ~66 us on B200).
    When gated (mFlag[0] == 0), exits immediately with zero work. Rank-safe & CUDA-graph safe."""

    @cute.jit
    def __call__(
        self, g: cute.Tensor, y_t: cute.Tensor, q_t: cute.Tensor,
        flag: cute.Tensor, gated: Int32, stream: cuda.CUstream,
    ):
        self.kernel(g, y_t, q_t, flag, gated).launch(grid=(1, 1, 1), block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, mG: cute.Tensor, mYT: cute.Tensor, mQT: cute.Tensor, mFlag: cute.Tensor, gated: Int32):
        active = (gated == Int32(0)) | (mFlag[0] != Int32(0))
        if active:
            tidx, _, _ = cute.arch.thread_idx()
            smem = utils.SmemAllocator()
            sL = smem.allocate_tensor(Float32, cute.make_layout((64, 64), stride=(65, 1)), byte_alignment=128)
            sQ = smem.allocate_tensor(Float32, cute.make_layout((64, 128), stride=(128, 1)), byte_alignment=128)
            sDiag = smem.allocate_tensor(Float32, cute.make_layout((64,), stride=(1,)), byte_alignment=128)
            for idx in cutlass.range_constexpr(16):
                pos = tidx + idx * 256
                r = pos // 64
                c = pos % 64
                val = mG[(r, c)]
                sL[(r, c)] = val
                if r == c:
                    sDiag[r] = val
            for idx in cutlass.range_constexpr(32):
                pos = tidx + idx * 256
                r = pos // 128
                c = pos % 128
                sQ[(r, c)] = mYT[(r, c)]
            cute.arch.barrier()
            dmax = sDiag[tidx] if tidx < 64 else Float32(0.0)
            dmax = cute.arch.warp_reduction_max(dmax)
            cute.arch.barrier()
            if tidx == 0:
                sDiag[0] = dmax
            if tidx == 32:
                sDiag[1] = dmax
            cute.arch.barrier()
            eps = max(max(sDiag[0], sDiag[1]) * Float32(1e-7), Float32(1e-30))
            if tidx < 64:
                sL[(tidx, tidx)] = sL[(tidx, tidx)] + eps
            cute.arch.barrier()

            for k in cutlass.range(64, unroll=1):
                piv = sL[(k, k)]
                ok = piv > Float32(1e-24)
                inv_d = cute.math.rsqrt(max(piv, Float32(1e-30))) if ok else Float32(0.0)
                cute.arch.barrier()
                if (tidx >= k) & (tidx < 64):
                    sL[(tidx, k)] = sL[(tidx, k)] * inv_d
                cute.arch.barrier()
                r_base = tidx // 4
                c_off = tidx % 4
                if r_base > k:
                    lik = sL[(r_base, k)]
                    for step in cutlass.range(16, unroll=4):
                        c = step * 4 + c_off
                        if (c > k) & (c <= r_base):
                            sL[(r_base, c)] = sL[(r_base, c)] - lik * sL[(c, k)]
                cute.arch.barrier()

            if tidx < 128:
                c = tidx
                for i in cutlass.range(64, unroll=1):
                    rhs = sQ[(i, c)]
                    s = Float32(0.0)
                    for k in cutlass.range(i, unroll=4):
                        s = s + sL[(i, k)] * sQ[(k, c)]
                    d = sL[(i, i)]
                    qval = (rhs - s) / d if d > Float32(1e-12) else Float32(0.0)
                    sQ[(i, c)] = qval
                    mQT[(i, c)] = qval


class DecideK64:
    """Device-side upgrade from K=128 (flag 1 or 2) to BF16 K=64 SVD-Q (flag 3: 16-col, 4: 24-col) when K=64
    lowers the predicted total cost, jointly choosing global vs segmented PAA negative-head aggregation via seg_flag.
    Exits immediately when flag == 0 (full scan)."""

    @cute.jit
    def __call__(
        self,
        est16: cute.Tensor,
        est24: cute.Tensor,
        est16_seg: cute.Tensor,
        est16_k64: cute.Tensor,
        est24_k64: cute.Tensor,
        est16_k64_seg: cute.Tensor,
        ks: cute.Tensor,
        ke: cute.Tensor,
        prune16_ks: cute.Tensor,
        prune24_ks: cute.Tensor,
        prune16_k64_ks: cute.Tensor,
        prune24_k64_ks: cute.Tensor,
        flag: cute.Tensor,
        seg_flag: cute.Tensor,
        estimate: cute.Tensor,
        num_q: Int32,
        seq_len_kv: Int32,
        seg_eval_mode: Int32,
        p16: Float32, c16: Float32, b16: Float32,
        p24: Float32, c24: Float32, b24: Float32,
        p16_64: Float32, c16_64: Float32, b16_64: Float32,
        p24_64: Float32, c24_64: Float32, b24_64: Float32,
        p16_seg: Float32, c16_seg: Float32, b16_seg: Float32,
        p16_64_seg: Float32, c16_64_seg: Float32, b16_64_seg: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            est16, est24, est16_seg, est16_k64, est24_k64, est16_k64_seg, ks, ke,
            prune16_ks, prune24_ks, prune16_k64_ks, prune24_k64_ks, flag, seg_flag, estimate,
            num_q, seq_len_kv, seg_eval_mode,
            p16, c16, b16, p24, c24, b24,
            p16_64, c16_64, b16_64, p24_64, c24_64, b24_64,
            p16_seg, c16_seg, b16_seg, p16_64_seg, c16_64_seg, b16_64_seg,
        ).launch(grid=((num_q + THREADS - 1) // THREADS, 1, 1), block=[THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self, mEst16, mEst24, mEst16Seg, mEst16K64, mEst24K64, mEst16K64Seg, mKs, mKe,
        mP16Ks, mP24Ks, mP16K64Ks, mP24K64Ks, mFlag, mSegFlag, mEstimate,
        num_q: Int32, seq_len_kv: Int32, seg_eval_mode: Int32,
        p16: Float32, c16: Float32, b16: Float32,
        p24: Float32, c24: Float32, b24: Float32,
        p16_64: Float32, c16_64: Float32, b16_64: Float32,
        p24_64: Float32, c24_64: Float32, b24_64: Float32,
        p16_seg: Float32, c16_seg: Float32, b16_seg: Float32,
        p16_64_seg: Float32, c16_64_seg: Float32, b16_64_seg: Float32,
    ):
        cur_flag = mFlag[0]
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        r = bid * THREADS + tid
        if cur_flag == Int32(0):
            if (bid == 0) & (tid == 0) & (seg_eval_mode != Int32(0)):
                mSegFlag[0] = Int32(0)
            if r < num_q:
                e = mKe[r]
                mP16K64Ks[r] = e
                mP24K64Ks[r] = e
        else:
            eval_seg_128 = (seg_eval_mode & Int32(2)) != Int32(0)
            eval_seg_64 = (seg_eval_mode & Int32(4)) != Int32(0)
            smem = utils.SmemAllocator()
            sWin = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
            sP16 = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
            sP16Seg = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
            sP24 = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
            sP16K = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
            sP16KSeg = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
            sP24K = smem.allocate_tensor(Float32, cute.make_layout((WARPS,)), 16)
            groups = mEst16.layout.shape[0] // EST_GROUP
            half = EST_WORDS // 2
            n_win = Float32(0.0)
            n16 = Float32(0.0)
            n16s = Float32(0.0)
            n24 = Float32(0.0)
            n16k = Float32(0.0)
            n16ks = Float32(0.0)
            n24k = Float32(0.0)
            for g in cutlass.range(tid, groups, THREADS, unroll=1):
                for w in cutlass.range_constexpr(half):
                    win = Int32(0)
                    k16 = Int32(0)
                    k16s = Int32(0)
                    k24 = Int32(0)
                    k16k = Int32(0)
                    k16ks = Int32(0)
                    k24k = Int32(0)
                    for rr in cutlass.range_constexpr(EST_GROUP):
                        row_e = g * EST_GROUP + rr
                        win = win | mEst16[(row_e, w)]
                        k16 = k16 | mEst16[(row_e, half + w)]
                        k24 = k24 | mEst24[(row_e, half + w)]
                        k16k = k16k | mEst16K64[(row_e, half + w)]
                        k24k = k24k | mEst24K64[(row_e, half + w)]
                        if eval_seg_128:
                            k16s = k16s | mEst16Seg[(row_e, half + w)]
                        if eval_seg_64:
                            k16ks = k16ks | mEst16K64Seg[(row_e, half + w)]
                    n_win = n_win + Float32(cute.arch.popc(win))
                    n16 = n16 + Float32(cute.arch.popc(k16))
                    n24 = n24 + Float32(cute.arch.popc(k24))
                    n16k = n16k + Float32(cute.arch.popc(k16k))
                    n24k = n24k + Float32(cute.arch.popc(k24k))
                    if eval_seg_128:
                        n16s = n16s + Float32(cute.arch.popc(k16s))
                    if eval_seg_64:
                        n16ks = n16ks + Float32(cute.arch.popc(k16ks))
            n_win = cute.arch.warp_reduction_sum(n_win)
            n16 = cute.arch.warp_reduction_sum(n16)
            n24 = cute.arch.warp_reduction_sum(n24)
            n16k = cute.arch.warp_reduction_sum(n16k)
            n24k = cute.arch.warp_reduction_sum(n24k)
            if eval_seg_128:
                n16s = cute.arch.warp_reduction_sum(n16s)
            if eval_seg_64:
                n16ks = cute.arch.warp_reduction_sum(n16ks)
            if tid % 32 == 0:
                wi = tid // 32
                sWin[wi] = n_win
                sP16[wi] = n16
                sP16Seg[wi] = n16s
                sP24[wi] = n24
                sP16K[wi] = n16k
                sP16KSeg[wi] = n16ks
                sP24K[wi] = n24k
            cute.arch.sync_threads()
            n_win = Float32(0.0); n16 = Float32(0.0); n16s = Float32(0.0); n24 = Float32(0.0)
            n16k = Float32(0.0); n16ks = Float32(0.0); n24k = Float32(0.0)
            for w in cutlass.range_constexpr(WARPS):
                n_win = n_win + sWin[w]
                n16 = n16 + sP16[w]
                n16s = n16s + sP16Seg[w]
                n24 = n24 + sP24[w]
                n16k = n16k + sP16K[w]
                n16ks = n16ks + sP16KSeg[w]
                n24k = n24k + sP24K[w]
            plan_l = Float32(seq_len_kv)
            if groups > 0:
                plan_l = fmax(Float32(seq_len_kv) * (n_win / Float32(groups * 256)), Float32(1.0))
            plan_scale = Float32(131072.0) / plan_l
            inv_w = Float32(1.0) / fmax(n_win, Float32(1.0))
            sh16 = n16 * inv_w if n_win > Float32(0.0) else Float32(1.0)
            sh24 = n24 * inv_w if n_win > Float32(0.0) else Float32(1.0)
            sh16k = n16k * inv_w if n_win > Float32(0.0) else Float32(1.0)
            sh24k = n24k * inv_w if n_win > Float32(0.0) else Float32(1.0)
            cost16 = p16 * plan_scale + c16 + b16 * sh16
            cost24 = p24 * plan_scale + c24 + b24 * sh24
            cost16k = p16_64 * plan_scale + c16_64 + b16_64 * sh16k
            cost24k = p24_64 * plan_scale + c24_64 + b24_64 * sh24k

            choice = Int32(1)
            seg_choice = Int32(0)
            best_cost = cost16
            best_share = sh16
            if eval_seg_128 & (n_win > Float32(0.0)):
                sh16s = n16s * inv_w
                cost16s = p16_seg * plan_scale + c16_seg + b16_seg * sh16s
                if cost16s < best_cost:
                    choice = Int32(1)
                    seg_choice = Int32(1)
                    best_cost = cost16s
                    best_share = sh16s
            if cost24 < best_cost:
                choice = Int32(2)
                seg_choice = Int32(0)
                best_cost = cost24
                best_share = sh24
            if (n_win > Float32(0.0)) & (cost16k < best_cost):
                choice = Int32(3)
                seg_choice = Int32(0)
                best_cost = cost16k
                best_share = sh16k
            if eval_seg_64 & (n_win > Float32(0.0)):
                sh16ks = n16ks * inv_w
                cost16ks = p16_64_seg * plan_scale + c16_64_seg + b16_64_seg * sh16ks
                if cost16ks < best_cost:
                    choice = Int32(3)
                    seg_choice = Int32(1)
                    best_cost = cost16ks
                    best_share = sh16ks
            if (n_win > Float32(0.0)) & (cost24k < best_cost):
                choice = Int32(4)
                seg_choice = Int32(0)
                best_cost = cost24k
                best_share = sh24k

            if (bid == 0) & (tid == 0):
                mFlag[0] = choice
                if seg_eval_mode != Int32(0):
                    mSegFlag[0] = seg_choice
                mEstimate[0] = best_share
            if r < num_q:
                s = mKs[r]
                e = mKe[r]
                mP16Ks[r] = select_i32(choice == Int32(1), s, e)
                mP24Ks[r] = select_i32(choice == Int32(2), s, e)
                mP16K64Ks[r] = select_i32(choice == Int32(3), s, e)
                mP24K64Ks[r] = select_i32(choice == Int32(4), s, e)
