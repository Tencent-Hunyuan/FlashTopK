# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""CuTe DSL SM100 BF16 K=64 Joint Q+K Stiefel prefix planner (4 warps/row x 2 rows/CTA, zero spills).

Architecture & B200 verified resources (SM 10.0, 148 SMs, 228 KiB = 233,472 B SMEM/SM, 65,536 regs/SM;
cuobjdump --dump-resource-usage + --dump-sass + cuOccupancyMaxActiveBlocksPerMultiprocessor;
0/1,048,576 bound violations):
  - Structural: 2 independent row-groups/CTA x 4 warps/row = 8 warps/CTA (256 threads/CTA); hardware named
    barrier `bar.sync (rg+1), 128` syncs each 4-warp row-group independently; 4 warps partition the 32x32
    head-Gram and 32x64 prefix-projection tiles 1-to-1 with zero redundant MMA.
  - XOR-swizzled (`c ^ r`) SMEM for `sG`, `sG2`, and `sG3` eliminates bank conflicts and fuses the Pythagorean
    tail-Gram (`<q_T, q_T> = <q, q> - <q_A, q_A>`) with in-place `sQ -> (sQa_hi | sQa_lo)` projection,
    removing the duplicate `G_hilo` GEMM and 3 barriers while achieving cuobjdump STACK:0 LOCAL:0 LDL:0 STL:0.
  - Per-variant deployed resources (`need_estimate=False`, `block=256`, cuobjdump HW-reserved SHARED:1024 B +
    `SmemAllocator` dynamic SMEM = 76,672 B [74.88 KiB]; SMEM alone allows 3 CTAs/SM, registers cap at 2 CTAs/SM):
      * Global (`use_seg=False`): REG=120, dyn SMEM=76,672 B -> 2 CTAs/SM (16 warps/SM, register-bound).
      * Seg    (`use_seg=True`):  REG=115, dyn SMEM=76,672 B -> 2 CTAs/SM (16 warps/SM, register-bound).
  - Empirical persistent grid `min(cdiv(padded, 2), 4 * sm_count)` (592 CTAs = 2 full resident waves at 2 CTAs/SM;
    B200 kernel-only 20-sample mirrored ABBA on calibration call15/call46 across 32K x 1M, 32K x 512K, 8K x 512K):
      * Beats 3*SM (1.5-wave quantization) by 11.45–23.77% on all 12/12 cases (confirming 2 CTAs/SM residency)
        and beats full grid (`cdiv(padded, 2)`) by 5.88–8.00% on all 12/12 cases by amortizing the 33.3 KiB
        `sRhi`/`sRlo` load+transpose across ~27–55 rows/CTA instead of reloading every 2 rows (32K x 1M call15
        fin_16_s0/s32/24_s0: 1.1750/1.5512/1.2196 ms vs 3*SM 1.5002/1.7714/1.3773 ms and full 1.2709/1.6578/1.3015 ms).
      * Matches 2*SM (1 wave) within -0.22% to +0.52% (0.001–0.008 ms, <0.01% E2E) while edging 2*SM on 8K x 512K
        (-0.20%/-0.22%) via smoother 2-wave load balancing and 1.27–2.04x speedup vs Triton finish.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from .common import abs_f32, ctz_u32, div_rn, fmax, fmin, mul_rn, sub_rn
from .plan_cute import mma_m16n8k16_bf16, pack_bf16x2_f32
from .plan_k128_sm100 import _bf16x2_u32_to_f32x2, _warp_max_f32 as _warp_reduce_max_f32


@dsl_user_op
def bar_sync_128(bar_id, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(bar_id).ir_value(loc=loc, ip=ip)],
        "bar.sync $0, 128;",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class PlanK64Sm100:
    """CuTe DSL SM100 BF16 K=64 Stiefel prefix planner v2 (4 warps/row x 2 rows/CTA, 0 spills)."""

    ROWS_PER_CTA = 2
    WARPS_PER_ROW = 4
    THREADS = ROWS_PER_CTA * WARPS_PER_ROW * 32

    def __init__(self, need_estimate: bool, use_seg: bool):
        self.need_estimate = need_estimate
        self.use_seg = use_seg

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,           # [num_q, 32, 128] bf16
        w: cute.Tensor,           # [num_q, 32] fp32
        r_hi: cute.Tensor,        # [128, 64] bf16
        r_lo: cute.Tensor,        # [128, 64] bf16
        ks_a: cute.Tensor,        # [256, 64] bf16
        knsc_s: cute.Tensor,      # [256] fp32
        ktail_s: cute.Tensor,     # [256] fp32
        cols: cute.Tensor,        # [256] int32
        activity: cute.Tensor,    # [num_q, 32] fp32
        seg_masks: cute.Tensor,   # 1D [num_q * nseg] int32
        starts: cute.Tensor,      # [num_q] int32
        ends: cute.Tensor,        # [num_q] int32
        origin: cute.Tensor,      # [num_q] fp32
        inv: cute.Tensor,         # [num_q] fp32
        th: cute.Tensor,          # [num_q] int32
        qs: cute.Tensor,          # [padded * ncols, 64] bf16
        ws: cute.Tensor,          # 1D [num_q * ncols] fp32
        allow_out: cute.Tensor,   # [num_q] fp32
        ltail_out: cute.Tensor,   # [num_q] fp32
        q_seg: cute.Tensor,       # [tiles * nseg * 16, 64] bf16
        meta_seg: cute.Tensor,    # 1D [tiles * nseg * 64] fp32
        est: cute.Tensor,         # [est_rows, 16] int32
        est_seg: cute.Tensor,     # [est_rows, 16] int32
        flag: cute.Tensor,        # [1] int32
        seg_flag: cute.Tensor,    # [1] int32
        num_q: Int32,
        padded: Int32,
        total_pids: Int32,
        rounding: Float32,
        inv_alpha: Float32,
        estimate: Int32,
        gated: Int32,
        stride: Int32,
        target_flag: Int32,
        skip_est: Int32,
        write_plan: Int32,
        seg_gate: Int32,
        ncols: Int32,
        nseg: Int32,
        use_activity: Int32,
        need_global_a: Int32,
        grid_x: Int32,
        stream,
    ):
        q_vec = cute.recast_tensor(q, Uint64)
        rhi_vec = cute.recast_tensor(r_hi, Uint32)
        rlo_vec = cute.recast_tensor(r_lo, Uint32)
        ksa_vec = cute.recast_tensor(ks_a, Uint32)
        qs_vec = cute.recast_tensor(qs, Uint32)
        qseg_vec = cute.recast_tensor(q_seg, Uint32)
        self.kernel(
            q_vec, w, rhi_vec, rlo_vec, ksa_vec, knsc_s, ktail_s, cols, activity, seg_masks,
            starts, ends, origin, inv, th, qs_vec, ws, allow_out, ltail_out, qseg_vec, meta_seg,
            est, est_seg, flag, seg_flag,
            num_q, padded, total_pids, rounding, inv_alpha,
            estimate, gated, stride, target_flag, skip_est, write_plan, seg_gate,
            ncols, nseg, use_activity, need_global_a,
        ).launch(grid=(grid_x, 1, 1), block=[self.THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mQv: cute.Tensor,
        mW: cute.Tensor,
        mRhi: cute.Tensor,
        mRlo: cute.Tensor,
        mKSa: cute.Tensor,
        mKNscS: cute.Tensor,
        mKTailS: cute.Tensor,
        mCols: cute.Tensor,
        mAct: cute.Tensor,
        mSegMasks: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        mOrigin: cute.Tensor,
        mInv: cute.Tensor,
        mTh: cute.Tensor,
        mQSv: cute.Tensor,
        mWS: cute.Tensor,
        mAllow: cute.Tensor,
        mLTail: cute.Tensor,
        mQSegv: cute.Tensor,
        mMetaSeg: cute.Tensor,
        mEst: cute.Tensor,
        mEstSeg: cute.Tensor,
        mFlag: cute.Tensor,
        mSegFlag: cute.Tensor,
        num_q: Int32,
        padded: Int32,
        total_pids: Int32,
        rounding: Float32,
        inv_alpha: Float32,
        estimate: Int32,
        gated: Int32,
        stride: Int32,
        target_flag: Int32,
        skip_est: Int32,
        write_plan: Int32,
        seg_gate: Int32,
        ncols: Int32,
        nseg: Int32,
        use_activity: Int32,
        need_global_a: Int32,
    ):
        run = True
        if gated != Int32(0):
            fval = mFlag[0]
            if target_flag == Int32(-1):
                if fval == Int32(0):
                    run = False
            else:
                if fval != target_flag:
                    run = False
        if run & (seg_gate > Int32(0)):
            if mSegFlag[0] == Int32(0):
                run = False
        if run & (seg_gate < Int32(0)):
            if mSegFlag[0] != Int32(0):
                run = False

        if run:
            tidx, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            warp_id = tidx >> Int32(5)
            lane = tidx & Int32(31)
            rg = warp_id >> Int32(2)
            w_sub = warp_id & Int32(3)
            bar_id = rg + Int32(1)

            seg_write = Int32(1)
            if cutlass.const_expr(self.use_seg):
                if (gated != Int32(0)) & (estimate == Int32(0)) & (seg_gate == Int32(0)):
                    seg_write = Int32(1) if mSegFlag[0] != Int32(0) else Int32(0)

            smem = utils.SmemAllocator()
            sRhi = smem.allocate_tensor(Uint32, cute.make_layout((64, 64), stride=(65, 1)), byte_alignment=128)
            sRlo = smem.allocate_tensor(Uint32, cute.make_layout((64, 64), stride=(65, 1)), byte_alignment=128)

            RG = self.ROWS_PER_CTA
            sQ = smem.allocate_tensor(Uint32, cute.make_layout((RG, 32, 64), stride=(2080, 65, 1)), byte_alignment=128)
            # Swizzled (c ^ r) 32x32 FP32 Gram tiles (8192 B each, zero bank conflict on row & col reads):
            # sG3 holds G_hilo so G_T (sG) and exact G_va (sG2) are formed in 1 fused pass
            # (dyn SMEM 76,672 B = 74.88 KiB -> SMEM allows 3 CTAs/SM, register-bound at REG=120/115 -> 2 CTAs/SM).
            sG = smem.allocate_tensor(Float32, cute.make_layout((RG, 32, 32), stride=(1024, 32, 1)), byte_alignment=128)
            sG2 = smem.allocate_tensor(Float32, cute.make_layout((RG, 32, 32), stride=(1024, 32, 1)), byte_alignment=128)
            sG3 = smem.allocate_tensor(Float32, cute.make_layout((RG, 32, 32), stride=(1024, 32, 1)), byte_alignment=128)
            # sMeta[rg, 0..207]: 0..31 w_h, 32..63 qn_h, 64..95 n2_h, 96..127 wt_h, 128..159 c_h,
            #   160: e_lin, 161: lin_norm_q, 162: allow_g, 163: l_comb_g, 164: e_qerr, 165: l_tail,
            #   166: e_val, 167: kept_wqn, 168: gt_sep_q, 169: ggt_sum, 170: ga_sep_q, 171: gga_sum,
            #   172: mass_base, 173: e_const, 176..207: sLtailSeg[0..31]
            sMeta = smem.allocate_tensor(Float32, cute.make_layout((RG, 208), stride=(208, 1)), byte_alignment=128)
            # sInt[rg, 0..63]: 0..31 rank, 32..63 seg_masks
            sInt = smem.allocate_tensor(Int32, cute.make_layout((RG, 64), stride=(64, 1)), byte_alignment=128)

            if cutlass.const_expr(self.need_estimate and self.use_seg):
                sAllowSeg = smem.allocate_tensor(Float32, cute.make_layout((RG, 32), stride=(32, 1)), byte_alignment=128)
                sLcombSeg = smem.allocate_tensor(Float32, cute.make_layout((RG, 32), stride=(32, 1)), byte_alignment=128)
            else:
                sAllowSeg = None; sLcombSeg = None

            if cutlass.const_expr(self.need_estimate):
                sKSa = smem.allocate_tensor(Uint32, cute.make_layout((256, 32), stride=(33, 1)), byte_alignment=128)
                sCols = smem.allocate_tensor(Int32, cute.make_layout((256,), stride=(1,)), byte_alignment=128)
                sKNsc = smem.allocate_tensor(Float32, cute.make_layout((256,), stride=(1,)), byte_alignment=128)
                sKTail = smem.allocate_tensor(Float32, cute.make_layout((256,), stride=(1,)), byte_alignment=128)
                sNegSeg = smem.allocate_tensor(Float32, cute.make_layout((RG, 256), stride=(256, 1)), byte_alignment=128)
                sAhi = smem.allocate_tensor(Uint32, cute.make_layout((RG, 32), stride=(32, 1)), byte_alignment=128)
                sLhi = smem.allocate_tensor(Uint32, cute.make_layout((RG, 32), stride=(32, 1)), byte_alignment=128)
                sEstG = smem.allocate_tensor(Float32, cute.make_layout((RG, 4, 32, 32), stride=(4224, 1056, 33, 1)), byte_alignment=128)
            else:
                sKSa = None; sCols = None; sKNsc = None; sKTail = None
                sNegSeg = None; sAhi = None; sLhi = None; sEstG = None

            # Coalesced CTA-wide load + transpose of R_HI & R_LO (8 iterations per thread for 256 threads!)
            for it in cutlass.range_constexpr(8):
                idx = Int32(it * 256) + tidx
                kp = idx >> Int32(5)
                c2 = idx & Int32(31)
                k0 = kp * Int32(2)
                ue_h = mRhi[(k0, c2)]
                uo_h = mRhi[(k0 + Int32(1), c2)]
                sRhi[(c2 * Int32(2), kp)] = (ue_h & Uint32(0xFFFF)) | ((uo_h & Uint32(0xFFFF)) << Uint32(16))
                sRhi[(c2 * Int32(2) + Int32(1), kp)] = (ue_h >> Uint32(16)) | (uo_h & Uint32(0xFFFF0000))
                ue_l = mRlo[(k0, c2)]
                uo_l = mRlo[(k0 + Int32(1), c2)]
                sRlo[(c2 * Int32(2), kp)] = (ue_l & Uint32(0xFFFF)) | ((uo_l & Uint32(0xFFFF)) << Uint32(16))
                sRlo[(c2 * Int32(2) + Int32(1), kp)] = (ue_l >> Uint32(16)) | (uo_l & Uint32(0xFFFF0000))

            if cutlass.const_expr(self.need_estimate):
                sCols[tidx] = mCols[tidx]
                sKNsc[tidx] = mKNscS[tidx]
                sKTail[tidx] = mKTailS[tidx]
                for step in cutlass.range_constexpr(32):
                    sk = step * Int32(8) + warp_id
                    sKSa[(sk, lane)] = mKSa[(sk, lane)]

            cute.arch.barrier()

            R = ncols - Int32(2)
            gid = lane >> Int32(2)
            tid = lane & Int32(3)
            l2 = lane * Int32(2)
            l2p1 = l2 + Int32(1)
            inv_alpha2 = inv_alpha * inv_alpha
            m_tile_w = w_sub >> Int32(1)
            n_pair_w = w_sub & Int32(1)

            pid = bid * Int32(self.ROWS_PER_CTA) + rg
            pid_step = gdim * Int32(self.ROWS_PER_CTA)

            while pid < total_pids:
                row = ((pid >> Int32(3)) * (Int32(8) * stride) + (pid & Int32(7))) if estimate != Int32(0) else pid
                est_row = ((row >> Int32(3)) % stride) == Int32(0)
                skip = (estimate == Int32(0)) & (skip_est != Int32(0)) & est_row

                if not skip:
                    if (estimate != Int32(0)) & (row >= num_q):
                        if w_sub == Int32(0):
                            pad_slot = (row // (Int32(8) * stride)) * Int32(8) + (row & Int32(7))
                            if lane < Int32(16):
                                mEst[(pad_slot, lane)] = Int32(0)
                                if cutlass.const_expr(self.use_seg):
                                    mEstSeg[(pad_slot, lane)] = Int32(0)

                    if row >= num_q:
                        if (write_plan != Int32(0)) & (row < padded):
                            wg = row >> Int32(3)
                            lr = row & Int32(7)
                            col_i = w_sub
                            while col_i < ncols:
                                mQSv[(wg * (Int32(8) * ncols) + col_i * Int32(8) + lr, lane)] = Uint32(0)
                                col_i = col_i + Int32(4)
                            if cutlass.const_expr(self.use_seg):
                                if seg_write != Int32(0):
                                    tile = row >> Int32(4)
                                    r_in = row & Int32(15)
                                    g = w_sub
                                    while g < nseg:
                                        mQSegv[((tile * nseg + g) * Int32(16) + r_in, lane)] = Uint32(0)
                                        if lane == Int32(0):
                                            m_base = ((tile * nseg + g) * Int32(8) + (r_in >> Int32(1))) * Int32(8) + (r_in & Int32(1))
                                            mMetaSeg[m_base + Int32(0)] = Float32(0.0)
                                            mMetaSeg[m_base + Int32(2)] = Float32(0.0)
                                            mMetaSeg[m_base + Int32(4)] = Float32(0.0)
                                            mMetaSeg[m_base + Int32(6)] = Float32(0.0)
                                        g = g + Int32(4)
                    else:
                        wg = row >> Int32(3)
                        lr = row & Int32(7)

                        # ==========================================================
                        # 1) 4-warp parallel load Q[row, 0..31, 0..127] (2 batches x 4 heads/warp!) + qn
                        # ==========================================================
                        h_base = w_sub * Int32(8)
                        for hb in cutlass.range_constexpr(2):
                            h0 = h_base + Int32(hb * 4)
                            q64_0 = mQv[(row, h0, lane)]
                            q64_1 = mQv[(row, h0 + Int32(1), lane)]
                            q64_2 = mQv[(row, h0 + Int32(2), lane)]
                            q64_3 = mQv[(row, h0 + Int32(3), lane)]
                            u00 = Uint32(q64_0); u01 = Uint32(q64_0 >> Uint64(32))
                            u10 = Uint32(q64_1); u11 = Uint32(q64_1 >> Uint64(32))
                            u20 = Uint32(q64_2); u21 = Uint32(q64_2 >> Uint64(32))
                            u30 = Uint32(q64_3); u31 = Uint32(q64_3 >> Uint64(32))
                            sQ[(rg, h0, l2)] = u00; sQ[(rg, h0, l2p1)] = u01
                            sQ[(rg, h0 + Int32(1), l2)] = u10; sQ[(rg, h0 + Int32(1), l2p1)] = u11
                            sQ[(rg, h0 + Int32(2), l2)] = u20; sQ[(rg, h0 + Int32(2), l2p1)] = u21
                            sQ[(rg, h0 + Int32(3), l2)] = u30; sQ[(rg, h0 + Int32(3), l2p1)] = u31
                            f0, f1 = _bf16x2_u32_to_f32x2(u00); f2, f3 = _bf16x2_u32_to_f32x2(u01)
                            n2_0 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                            f0, f1 = _bf16x2_u32_to_f32x2(u10); f2, f3 = _bf16x2_u32_to_f32x2(u11)
                            n2_1 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                            f0, f1 = _bf16x2_u32_to_f32x2(u20); f2, f3 = _bf16x2_u32_to_f32x2(u21)
                            n2_2 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                            f0, f1 = _bf16x2_u32_to_f32x2(u30); f2, f3 = _bf16x2_u32_to_f32x2(u31)
                            n2_3 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                            if lane == Int32(0):
                                sMeta[(rg, Int32(64) + h0)] = n2_0
                                sMeta[(rg, Int32(32) + h0)] = cute.math.sqrt(n2_0)
                                sMeta[(rg, Int32(64) + h0 + Int32(1))] = n2_1
                                sMeta[(rg, Int32(32) + h0 + Int32(1))] = cute.math.sqrt(n2_1)
                                sMeta[(rg, Int32(64) + h0 + Int32(2))] = n2_2
                                sMeta[(rg, Int32(32) + h0 + Int32(2))] = cute.math.sqrt(n2_2)
                                sMeta[(rg, Int32(64) + h0 + Int32(3))] = n2_3
                                sMeta[(rg, Int32(32) + h0 + Int32(3))] = cute.math.sqrt(n2_3)
                        if w_sub == Int32(0):
                            sMeta[(rg, lane)] = mW[(row, lane)]
                            if cutlass.const_expr(self.use_seg):
                                if lane < nseg:
                                    sInt[(rg, Int32(32) + lane)] = mSegMasks[row * nseg + lane]
                        bar_sync_128(bar_id)

                        w_h = sMeta[(rg, lane)]
                        qn_h = sMeta[(rg, Int32(32) + lane)]
                        p_h = mAct[(row, lane)] if use_activity != Int32(0) else Float32(0.5)

                        # ==========================================================
                        # 2) Head ranking & bitmasks (pure warp register shuffles)
                        # ==========================================================
                        pos = w_h > Float32(0.0)
                        neg = w_h < Float32(0.0)
                        strength = (w_h * qn_h) if pos else ((-w_h) * qn_h * fmin(p_h, Float32(1.0) - p_h))
                        max_str = _warp_reduce_max_f32(strength)
                        tier = ((Float32(2.0) if pos else Float32(0.0)) + strength / (max_str + Float32(1e-30))) if (pos | neg) else Float32(-1.0)

                        rank = Int32(0)
                        for j in cutlass.range_constexpr(32):
                            tj = cute.arch.shuffle_sync(tier, Int32(j))
                            if (tj > tier) | ((tj == tier) & (Int32(j) < lane)):
                                rank = rank + Int32(1)

                        kept = rank < R
                        omit_pos = pos & (not kept)
                        omit_neg = neg & (not kept)
                        kept_mask = Uint32(cute.arch.vote_ballot_sync(kept))
                        omit_pos_mask = Uint32(cute.arch.vote_ballot_sync(omit_pos))
                        omit_neg_mask = Uint32(cute.arch.vote_ballot_sync(omit_neg))
                        agg_mask = Uint32(cute.arch.vote_ballot_sync(omit_neg & (p_h >= Float32(0.5))))

                        wt_h = w_h if kept else Float32(0.0)
                        e_val = Float32(0.0)
                        if w_sub == Int32(0):
                            sInt[(rg, lane)] = rank
                            if cutlass.const_expr(self.use_seg):
                                if lane < nseg:
                                    sInt[(rg, Int32(32) + lane)] = Int32(Uint32(sInt[(rg, Int32(32) + lane)]) & omit_neg_mask)

                        # ==========================================================
                        # 3) 4-warp parallel sG = sQ @ sQ^T (1 tile/warp!) + omit_pos bilinear Gram
                        # ==========================================================
                        self._warp_mma_tile_k128(sQ, sG, rg, m_tile_w, n_pair_w, gid, tid)
                        bar_sync_128(bar_id)

                        if omit_pos_mask != Uint32(0):
                            best_gain = Float32(-1.0)
                            anchor = Int32(0)
                            m_k = kept_mask
                            while m_k != Uint32(0):
                                j = ctz_u32(m_k); m_k = m_k & (m_k - Uint32(1))
                                ad = fmax(sG[(rg, lane, j ^ lane)], Float32(0.0))
                                n2_j = sMeta[(rg, Int32(64) + j)]
                                gain = ad * ad / fmax(n2_j, Float32(1e-30))
                                if gain > best_gain:
                                    best_gain = gain
                                    anchor = j
                            g_anc = fmax(sG[(rg, lane, anchor ^ lane)], Float32(0.0))
                            n_anc = sMeta[(rg, Int32(64) + anchor)]
                            alpha = (g_anc / fmax(n_anc, Float32(1e-30))) if omit_pos else Float32(0.0)

                            added_h = Float32(0.0)
                            vn_h = Float32(0.0)
                            row_gv = Float32(0.0)
                            wqn_op = (w_h * qn_h) if omit_pos else Float32(0.0)
                            if omit_pos:
                                u_h = sG[(rg, lane, Int32(0))] - alpha * sG[(rg, anchor, lane ^ anchor)]
                                u_a = sG[(rg, lane, anchor ^ lane)] - alpha * sG[(rg, anchor, Int32(0))]
                                vn_h = w_h * cute.math.sqrt(fmax(u_h - alpha * u_a, Float32(0.0)) + Float32(2.0**-20) * sMeta[(rg, Int32(64) + lane)])

                            m_op = omit_pos_mask
                            while m_op != Uint32(0):
                                h2 = ctz_u32(m_op); m_op = m_op & (m_op - Uint32(1))
                                w2 = cute.arch.shuffle_sync(w_h, h2)
                                a2 = cute.arch.shuffle_sync(alpha, h2)
                                anc2 = cute.arch.shuffle_sync(anchor, h2)
                                if lane == anc2:
                                    added_h = added_h + w2 * a2
                                if omit_pos:
                                    u_h2 = sG[(rg, lane, h2 ^ lane)] - alpha * sG[(rg, anchor, h2 ^ anchor)]
                                    u_a2 = sG[(rg, lane, anc2 ^ lane)] - alpha * sG[(rg, anchor, anc2 ^ anchor)]
                                    row_gv = row_gv + fmax((w_h * w2) * (u_h2 - a2 * u_a2), Float32(0.0))

                            wt_h = wt_h + added_h
                            e_sep = cute.arch.warp_reduction_sum(vn_h)
                            gv_sum = cute.arch.warp_reduction_sum(row_gv)
                            op_q_sum = cute.arch.warp_reduction_sum(wqn_op)
                            e_joint = cute.math.sqrt(
                                fmax(gv_sum, Float32(0.0))
                                + Float32(2.0**-12) * e_sep * e_sep
                                + Float32(2.0**-18) * op_q_sum * op_q_sum
                            )
                            e_val = fmin(e_sep, e_joint)

                        c_h = wt_h if kept else ((-w_h) if omit_neg else Float32(0.0))
                        if w_sub == Int32(0):
                            sMeta[(rg, Int32(96) + lane)] = wt_h
                            sMeta[(rg, Int32(128) + lane)] = c_h
                            if lane == Int32(0):
                                sMeta[(rg, Int32(166))] = e_val

                        # ==========================================================
                        # 4) 4-warp parallel projection q_A = sQ @ (sRhi+sRlo)^T IN-PLACE into sQ!
                        #    Each warp owns (m_tile_w, n_pair_w) = 4 n-tiles -> 16 plain scalar regs (STACK:0!)
                        # ==========================================================
                        self._project_q_inplace_4w(sQ, sRhi, sRlo, rg, m_tile_w, n_pair_w, bar_id, gid, tid)
                        bar_sync_128(bar_id)

                        # 4-warp parallel kept GMEM stores!
                        if write_plan != Int32(0):
                            if w_sub == Int32(0):
                                if kept:
                                    mWS[row * ncols + rank] = wt_h
                                if lane == Int32(0):
                                    mWS[row * ncols + R] = Float32(1.0)
                                    mWS[row * ncols + R + Int32(1)] = Float32(1.0)
                            m_kw = kept_mask
                            while m_kw != Uint32(0):
                                kh = ctz_u32(m_kw); m_kw = m_kw & (m_kw - Uint32(1))
                                kr = sInt[(rg, kh)]
                                if (kr & Int32(3)) == w_sub:
                                    mQSv[(wg * (Int32(8) * ncols) + kr * Int32(8) + lr, lane)] = sQ[(rg, kh, lane)]

                        # ==========================================================
                        # 5) 4-warp parallel FUSED Pythagorean G_T (sG) + exact G_va (sG2) via sG3=G_hilo!
                        # ==========================================================
                        self._warp_mma_tile_k64(sQ, Int32(0), Int32(0), sG2, rg, m_tile_w, n_pair_w, gid, tid)
                        self._warp_mma_tile_k64(sQ, Int32(0), Int32(32), sG3, rg, m_tile_w, n_pair_w, gid, tid)
                        bar_sync_128(bar_id)
                        for hi in cutlass.range_constexpr(8):
                            h = h_base + Int32(hi)
                            ch_v = sMeta[(rg, Int32(128) + h)]
                            cc = ch_v * c_h
                            h_not_kept = ((kept_mask >> Uint32(h)) & Uint32(1)) == Uint32(0)
                            swz_hl = lane ^ h
                            g_hi = sG2[(rg, h, swz_hl)]
                            ghl_ij = sG3[(rg, h, swz_hl)]
                            ghl_ji = sG3[(rg, lane, swz_hl)]
                            sG[(rg, h, swz_hl)] = cc * (sG[(rg, h, swz_hl)] - (g_hi + ghl_ij + ghl_ji))
                            g_va = g_hi
                            if not kept:
                                g_va = g_va + ghl_ij
                            if h_not_kept:
                                g_va = g_va + ghl_ji
                            sG2[(rg, h, swz_hl)] = cc * g_va
                        bar_sync_128(bar_id)

                        # ==========================================================
                        # 6) Tail Lipschitz L_tail (global + 4-warp parallel segmented XOR-delta!)
                        # ==========================================================
                        cqn_h = abs_f32(c_h) * qn_h
                        kept_wqn = cute.arch.warp_reduction_sum(cqn_h if kept else Float32(0.0))
                        vtn_h = cute.math.sqrt(fmax(sG[(rg, lane, Int32(0))], Float32(0.0)) + Float32(2.0**-15) * cqn_h * cqn_h)
                        gt_sep_q = cute.arch.warp_reduction_sum(vtn_h if kept else Float32(0.0))

                        row_ggt = Float32(0.0)
                        if kept:
                            m_k = kept_mask
                            while m_k != Uint32(0):
                                j = ctz_u32(m_k); m_k = m_k & (m_k - Uint32(1))
                                row_ggt = row_ggt + fmax(sG[(rg, lane, j ^ lane)], Float32(0.0))
                        ggt_sum = cute.arch.warp_reduction_sum(row_ggt)

                        l_tail = Float32(0.0)
                        if (need_global_a != Int32(0)) & (w_sub == Int32(0)):
                            tmp_t = Float32(0.0)
                            m_ag = agg_mask
                            while m_ag != Uint32(0):
                                i = ctz_u32(m_ag); m_ag = m_ag & (m_ag - Uint32(1))
                                tmp_t = tmp_t + sG[(rg, i, lane ^ i)]
                            in_agg = (agg_mask & (Uint32(1) << Uint32(lane))) != Uint32(0)
                            agg_qn = cute.arch.warp_reduction_sum(cqn_h if in_agg else Float32(0.0))
                            at_n2 = fmax(cute.arch.warp_reduction_sum(tmp_t if in_agg else Float32(0.0)), Float32(0.0))
                            cross_t = cute.arch.warp_reduction_sum(fmax(-tmp_t, Float32(0.0)) if kept else Float32(0.0))
                            gt_sep = gt_sep_q + cute.math.sqrt(at_n2 + Float32(2.0**-15) * agg_qn * agg_qn)
                            tot_qn = kept_wqn + agg_qn
                            lt_joint = cute.math.sqrt(
                                ggt_sum + Float32(2.0) * cross_t + at_n2
                                + Float32(2.0**-12) * gt_sep * gt_sep
                                + Float32(2.0**-14) * tot_qn * tot_qn
                            )
                            l_tail = fmin(gt_sep, lt_joint)
                            if lane == Int32(0):
                                sMeta[(rg, Int32(165))] = l_tail

                        if cutlass.const_expr(self.use_seg):
                            if nseg > Int32(0):
                                seg_chunk = nseg >> Int32(2)
                                g_start = w_sub * seg_chunk
                                prev_m = Uint32(0)
                                has_prev = False
                                tmp_t = Float32(0.0)
                                cur_lt = Float32(0.0)
                                for gs in cutlass.range(seg_chunk, unroll=1):
                                    g = g_start + gs
                                    m_neg_g = Uint32(sInt[(rg, Int32(32) + g)])
                                    if (not has_prev) | (m_neg_g != prev_m):
                                        diff = m_neg_g ^ prev_m
                                        while diff != Uint32(0):
                                            i = ctz_u32(diff); diff = diff & (diff - Uint32(1))
                                            sg_val = sG[(rg, i, lane ^ i)]
                                            if ((m_neg_g >> Uint32(i)) & Uint32(1)) != Uint32(0):
                                                tmp_t = tmp_t + sg_val
                                            else:
                                                tmp_t = tmp_t - sg_val
                                        prev_m = m_neg_g
                                        has_prev = True

                                        in_mg = (m_neg_g & (Uint32(1) << Uint32(lane))) != Uint32(0)
                                        seg_qn = cute.arch.warp_reduction_sum(cqn_h if in_mg else Float32(0.0))
                                        seg_vtn = cute.arch.warp_reduction_sum(vtn_h if in_mg else Float32(0.0))
                                        at_n2_s = fmax(cute.arch.warp_reduction_sum(tmp_t if in_mg else Float32(0.0)), Float32(0.0))
                                        cross_t_s = cute.arch.warp_reduction_sum(fmax(-tmp_t, Float32(0.0)) if kept else Float32(0.0))
                                        gt_sep_s = gt_sep_q + cute.math.sqrt(at_n2_s + Float32(2.0**-15) * seg_qn * seg_qn)
                                        e_proj_s = Float32(2.0**-14) * seg_qn
                                        tot_qn_s = kept_wqn + seg_qn
                                        cur_lt = fmin(
                                            gt_sep_s + e_proj_s,
                                            cute.math.sqrt(
                                                ggt_sum + Float32(2.0) * cross_t_s + at_n2_s
                                                + Float32(2.0**-12) * (gt_sep_s * gt_sep_s + seg_vtn * seg_vtn)
                                                + Float32(2.0**-14) * tot_qn_s * tot_qn_s
                                            ),
                                        )
                                    if lane == Int32(0):
                                        sMeta[(rg, Int32(176) + g)] = cur_lt
                        bar_sync_128(bar_id)

                        # ==========================================================
                        # 7) 4-warp parallel G_lo -> e_qerr (w0), q_lin (w1), G_va stats (w2), mass (w3)!
                        #    All 4 warps work in parallel — zero idle warps, zero 2nd G_hilo GEMM!
                        # ==========================================================
                        self._warp_mma_tile_k64(sQ, Int32(32), Int32(32), sG, rg, m_tile_w, n_pair_w, gid, tid)
                        bar_sync_128(bar_id)

                        if w_sub == Int32(0):
                            vqn_h = (abs_f32(wt_h) * cute.math.sqrt(fmax(sG[(rg, lane, Int32(0))], Float32(0.0)))) if kept else Float32(0.0)
                            vq_sep = cute.arch.warp_reduction_sum(vqn_h)
                            row_gvq = Float32(0.0)
                            if kept:
                                m_k = kept_mask
                                while m_k != Uint32(0):
                                    j = ctz_u32(m_k); m_k = m_k & (m_k - Uint32(1))
                                    row_gvq = row_gvq + fmax((wt_h * sMeta[(rg, Int32(96) + j)]) * sG[(rg, lane, j ^ lane)], Float32(0.0))
                            gvq_sum = cute.arch.warp_reduction_sum(row_gvq)
                            e_qerr = fmin(vq_sep, cute.math.sqrt(fmax(gvq_sum, Float32(0.0)) + Float32(2.0**-12) * vq_sep * vq_sep))
                            if lane == Int32(0):
                                sMeta[(rg, Int32(164))] = e_qerr

                        if w_sub == Int32(1):
                            ql0 = Float32(0.0); ql1 = Float32(0.0)
                            m_k = kept_mask
                            while m_k != Uint32(0):
                                kh = ctz_u32(m_k); m_k = m_k & (m_k - Uint32(1))
                                hw = Float32(0.5) * sMeta[(rg, Int32(96) + kh)]
                                f0, f1 = _bf16x2_u32_to_f32x2(sQ[(rg, kh, lane)])
                                ql0 = ql0 + hw * f0; ql1 = ql1 + hw * f1
                            ql_u = Uint32(pack_bf16x2_f32(ql0, ql1))
                            qlh0, qlh1 = _bf16x2_u32_to_f32x2(ql_u)
                            el0 = ql0 - qlh0; el1 = ql1 - qlh1
                            e_lin = cute.math.sqrt(cute.arch.warp_reduction_sum(el0 * el0 + el1 * el1))
                            lin_norm_q = cute.math.sqrt(cute.arch.warp_reduction_sum(qlh0 * qlh0 + qlh1 * qlh1))
                            if cutlass.const_expr(self.need_estimate):
                                sLhi[(rg, lane)] = ql_u
                            if write_plan != Int32(0):
                                mQSv[(wg * (Int32(8) * ncols) + (R + Int32(1)) * Int32(8) + lr, lane)] = ql_u
                            if lane == Int32(0):
                                sMeta[(rg, Int32(160))] = e_lin
                                sMeta[(rg, Int32(161))] = lin_norm_q

                        if w_sub == Int32(2):
                            van_w2 = cute.math.sqrt(fmax(sG2[(rg, lane, Int32(0))], Float32(0.0)))
                            ga_sep_w2 = cute.arch.warp_reduction_sum(van_w2 if kept else Float32(0.0))
                            row_gga = Float32(0.0)
                            if kept:
                                m_k = kept_mask
                                while m_k != Uint32(0):
                                    j = ctz_u32(m_k); m_k = m_k & (m_k - Uint32(1))
                                    row_gga = row_gga + fmax(sG2[(rg, lane, j ^ lane)], Float32(0.0))
                            gga_w2 = cute.arch.warp_reduction_sum(row_gga)
                            if lane == Int32(0):
                                sMeta[(rg, Int32(170))] = ga_sep_w2
                                sMeta[(rg, Int32(171))] = gga_w2

                        if w_sub == Int32(3):
                            sum_wqn = cute.arch.warp_reduction_sum(abs_f32(w_h) * qn_h)
                            sum_wtqn = cute.arch.warp_reduction_sum(abs_f32(wt_h) * qn_h)
                            if lane == Int32(0):
                                sMeta[(rg, Int32(172))] = sum_wqn + sum_wtqn

                        bar_sync_128(bar_id)

                        # ==========================================================
                        # 9) Global aggregate (Warp 0)
                        # ==========================================================
                        if (need_global_a != Int32(0)) & (w_sub == Int32(0)):
                            ga_sep_q = sMeta[(rg, Int32(170))]
                            gga_sum = sMeta[(rg, Int32(171))]
                            e_v0 = sMeta[(rg, Int32(166))]
                            mass_base = sMeta[(rg, Int32(172))] + sMeta[(rg, Int32(161))] + e_v0
                            e_const = e_v0 + sMeta[(rg, Int32(164))] + sMeta[(rg, Int32(160))]
                            a0 = Float32(0.0); a1 = Float32(0.0)
                            tmp_a = Float32(0.0)
                            m_ag = agg_mask
                            while m_ag != Uint32(0):
                                ah = ctz_u32(m_ag); m_ag = m_ag & (m_ag - Uint32(1))
                                nw = -sMeta[(rg, ah)]
                                fh0, fh1 = _bf16x2_u32_to_f32x2(sQ[(rg, ah, lane)])
                                fl0, fl1 = _bf16x2_u32_to_f32x2(sQ[(rg, ah, Int32(32) + lane)])
                                a0 = a0 + nw * (fh0 + fl0); a1 = a1 + nw * (fh1 + fl1)
                                tmp_a = tmp_a + sG2[(rg, ah, lane ^ ah)]
                            a_u = Uint32(pack_bf16x2_f32(a0, a1))
                            ah0, ah1 = _bf16x2_u32_to_f32x2(a_u)
                            if cutlass.const_expr(self.need_estimate):
                                sAhi[(rg, lane)] = a_u
                            if write_plan != Int32(0):
                                mQSv[(wg * (Int32(8) * ncols) + R * Int32(8) + lr, lane)] = a_u
                            in_agg = (agg_mask & (Uint32(1) << Uint32(lane))) != Uint32(0)
                            agg_qn = cute.arch.warp_reduction_sum(((-w_h) * qn_h) if in_agg else Float32(0.0))
                            e_proj_g = Float32(2.0**-14) * agg_qn
                            ea0 = a0 - ah0; ea1 = a1 - ah1
                            e_agg = cute.math.sqrt(cute.arch.warp_reduction_sum(ea0 * ea0 + ea1 * ea1)) + e_proj_g
                            aa_n2 = cute.arch.warp_reduction_sum(a0 * a0 + a1 * a1)
                            an = cute.math.sqrt(cute.arch.warp_reduction_sum(ah0 * ah0 + ah1 * ah1))
                            cross_a = cute.arch.warp_reduction_sum(fmax(-tmp_a, Float32(0.0)) if kept else Float32(0.0))
                            ga_sep = ga_sep_q + cute.math.sqrt(aa_n2)
                            la_joint = cute.math.sqrt(gga_sum + Float32(2.0) * cross_a + aa_n2 + Float32(2.0**-12) * ga_sep * ga_sep)
                            l_A = fmin(ga_sep, la_joint)
                            l_tail_g0 = sMeta[(rg, Int32(165))]
                            l_comb_g = cute.math.sqrt(l_tail_g0 * l_tail_g0 + l_A * l_A * inv_alpha2) * Float32(1.0 + 2.0**-16)
                            allow_g = (e_const + e_agg) * Float32(1.0 + 2.0**-18) + rounding * (mass_base + an + l_comb_g)
                            if not (allow_g < Float32(float("inf"))):
                                allow_g = Float32(float("inf"))
                            if not (l_comb_g < Float32(float("inf"))):
                                l_comb_g = Float32(float("inf"))
                            if lane == Int32(0):
                                sMeta[(rg, Int32(162))] = allow_g
                                sMeta[(rg, Int32(163))] = l_comb_g
                                if write_plan != Int32(0):
                                    mAllow[row] = allow_g
                                    mLTail[row] = l_comb_g

                        # ==========================================================
                        # 10) 4-warp parallel segmented a_A_s, l_A_s, l_comb_s, allow_s (XOR-delta!)
                        # ==========================================================
                        if cutlass.const_expr(self.use_seg):
                            if nseg > Int32(0):
                                do_seg_store = (write_plan != Int32(0)) & (seg_write != Int32(0))
                                tile = row >> Int32(4)
                                r_in = row & Int32(15)
                                seg_chunk = nseg >> Int32(2)
                                g_start = w_sub * seg_chunk
                                van_h = cute.math.sqrt(fmax(sG2[(rg, lane, Int32(0))], Float32(0.0)))
                                ga_sep_q = sMeta[(rg, Int32(170))]
                                gga_sum = sMeta[(rg, Int32(171))]
                                e_vs = sMeta[(rg, Int32(166))]
                                mass_base = sMeta[(rg, Int32(172))] + sMeta[(rg, Int32(161))] + e_vs
                                e_const = e_vs + sMeta[(rg, Int32(164))] + sMeta[(rg, Int32(160))]
                                prev_m = Uint32(0)
                                has_prev = False
                                a0 = Float32(0.0); a1 = Float32(0.0); tmp_a = Float32(0.0)
                                c_au = Uint32(0); cur_allow = Float32(0.0); cur_lcomb = Float32(0.0)
                                ah0 = Float32(0.0); ah1 = Float32(0.0)
                                per_seg = Int32(256) // nseg

                                for gs in cutlass.range(seg_chunk, unroll=1):
                                    g = g_start + gs
                                    m_neg_g = Uint32(sInt[(rg, Int32(32) + g)])
                                    if (not has_prev) | (m_neg_g != prev_m):
                                        diff = m_neg_g ^ prev_m
                                        while diff != Uint32(0):
                                            ah = ctz_u32(diff); diff = diff & (diff - Uint32(1))
                                            fh0, fh1 = _bf16x2_u32_to_f32x2(sQ[(rg, ah, lane)])
                                            fl0, fl1 = _bf16x2_u32_to_f32x2(sQ[(rg, ah, Int32(32) + lane)])
                                            nw = -sMeta[(rg, ah)]
                                            if ((m_neg_g >> Uint32(ah)) & Uint32(1)) != Uint32(0):
                                                a0 = a0 + nw * (fh0 + fl0); a1 = a1 + nw * (fh1 + fl1)
                                                tmp_a = tmp_a + sG2[(rg, ah, lane ^ ah)]
                                            else:
                                                a0 = a0 - nw * (fh0 + fl0); a1 = a1 - nw * (fh1 + fl1)
                                                tmp_a = tmp_a - sG2[(rg, ah, lane ^ ah)]
                                        prev_m = m_neg_g
                                        has_prev = True

                                        l_tail_g = sMeta[(rg, Int32(176) + g)]
                                        if m_neg_g == Uint32(0):
                                            c_au = Uint32(0); ah0 = Float32(0.0); ah1 = Float32(0.0)
                                            l_A_s = fmin(ga_sep_q, cute.math.sqrt(gga_sum + Float32(2.0**-12) * ga_sep_q * ga_sep_q))
                                            cur_lcomb = cute.math.sqrt(l_tail_g * l_tail_g + l_A_s * l_A_s * inv_alpha2) * Float32(1.0 + 2.0**-16)
                                            cur_allow = e_const * Float32(1.0 + 2.0**-18) + rounding * (mass_base + cur_lcomb)
                                        else:
                                            c_au = Uint32(pack_bf16x2_f32(a0, a1))
                                            ah0, ah1 = _bf16x2_u32_to_f32x2(c_au)
                                            in_mg = (m_neg_g & (Uint32(1) << Uint32(lane))) != Uint32(0)
                                            seg_qn = cute.arch.warp_reduction_sum(((-w_h) * qn_h) if in_mg else Float32(0.0))
                                            seg_van = cute.arch.warp_reduction_sum(van_h if in_mg else Float32(0.0))
                                            e_proj_s = Float32(2.0**-14) * seg_qn
                                            ea0 = a0 - ah0; ea1 = a1 - ah1
                                            e_agg_s = cute.math.sqrt(cute.arch.warp_reduction_sum(ea0 * ea0 + ea1 * ea1)) + e_proj_s
                                            aa_n2_s = cute.arch.warp_reduction_sum(a0 * a0 + a1 * a1)
                                            an_s = cute.math.sqrt(cute.arch.warp_reduction_sum(ah0 * ah0 + ah1 * ah1))
                                            cross_a_s = cute.arch.warp_reduction_sum(fmax(-tmp_a, Float32(0.0)) if kept else Float32(0.0))
                                            ga_sep_s = ga_sep_q + cute.math.sqrt(aa_n2_s)
                                            l_A_s = fmin(
                                                ga_sep_s + e_proj_s,
                                                cute.math.sqrt(
                                                    gga_sum + Float32(2.0) * cross_a_s + aa_n2_s
                                                    + Float32(2.0**-12) * (ga_sep_s * ga_sep_s + seg_van * seg_van)
                                                    + Float32(2.0**-14) * seg_qn * (ga_sep_s + seg_qn)
                                                ),
                                            )
                                            cur_lcomb = cute.math.sqrt(l_tail_g * l_tail_g + l_A_s * l_A_s * inv_alpha2) * Float32(1.0 + 2.0**-16)
                                            cur_allow = (e_const + e_agg_s) * Float32(1.0 + 2.0**-18) + rounding * (mass_base + an_s + cur_lcomb)
                                        if not (cur_allow < Float32(float("inf"))):
                                            cur_allow = Float32(float("inf"))
                                        if not (cur_lcomb < Float32(float("inf"))):
                                            cur_lcomb = Float32(float("inf"))

                                    if cutlass.const_expr(self.need_estimate):
                                        if lane == Int32(0):
                                            sAllowSeg[(rg, g)] = cur_allow
                                            sLcombSeg[(rg, g)] = cur_lcomb
                                        if est_row:
                                            s_base = g * per_seg
                                            for j in cutlass.range(per_seg, unroll=1):
                                                kf0, kf1 = _bf16x2_u32_to_f32x2(sKSa[(s_base + j, lane)])
                                                dp = cute.arch.warp_reduction_sum(ah0 * kf0 + ah1 * kf1)
                                                if lane == Int32(0):
                                                    sNegSeg[(rg, s_base + j)] = dp

                                    if do_seg_store:
                                        mQSegv[((tile * nseg + g) * Int32(16) + r_in, lane)] = c_au
                                        if lane == Int32(0):
                                            m_base = ((tile * nseg + g) * Int32(8) + (r_in >> Int32(1))) * Int32(8) + (r_in & Int32(1))
                                            mMetaSeg[m_base + Int32(4)] = cur_allow
                                            mMetaSeg[m_base + Int32(6)] = cur_lcomb

                        # ==========================================================
                        # 11) 4-warp parallel survival estimate (2 chunks/warp, lane-per-key dots!)
                        # ==========================================================
                        if cutlass.const_expr(self.need_estimate):
                            bar_sync_128(bar_id)
                            if est_row:
                                allow_g = sMeta[(rg, Int32(162))]
                                l_comb_g = sMeta[(rg, Int32(163))]
                                ks_r = mStarts[row]
                                ke_r = mEnds[row]
                                inv_v = mInv[row]
                                c0_v = mul_rn(-mOrigin[row], inv_v)
                                edge_v = Float32(mTh[row]) + Float32(1.0)
                                slack_v = mul_rn(Float32(2.0**-16), fmax(fmax(abs_f32(c0_v), abs_f32(edge_v)), Float32(1.0)))
                                valid_g = (inv_v > Float32(0.0)) & (inv_v <= Float32(3.4e38)) & (abs_f32(c0_v) <= Float32(3.4e38))
                                gate_v = div_rn(sub_rn(sub_rn(c0_v, edge_v), slack_v), inv_v) if valid_g else Float32(float("-inf"))
                                est_slot = (row // (Int32(8) * stride)) * Int32(8) + (row & Int32(7))
                                per_seg = (Int32(256) // nseg) if nseg > Int32(0) else Int32(256)

                                for ci in cutlass.range_constexpr(2):
                                    ch = w_sub * Int32(2) + Int32(ci)
                                    s_off = ch * Int32(32)
                                    self._warp_mma_32x32_k64_est(sQ, sKSa, sEstG, rg, w_sub, s_off, gid, tid)
                                    cute.arch.sync_warp()

                                    s_cur = s_off + lane
                                    col_s = sCols[s_cur]
                                    inw = (col_s >= ks_r) & (col_s < ke_r)
                                    kn = sKNsc[s_cur]
                                    kt = sKTail[s_cur]

                                    # Lane-per-key parallel dot product for a_dots and lin_dots (0 warp shuffles!)
                                    da = Float32(0.0)
                                    dl = Float32(0.0)
                                    for kp in cutlass.range(32, unroll=4):
                                        kf0, kf1 = _bf16x2_u32_to_f32x2(sKSa[(s_cur, kp)])
                                        a0_k, a1_k = _bf16x2_u32_to_f32x2(sAhi[(rg, kp)])
                                        l0_k, l1_k = _bf16x2_u32_to_f32x2(sLhi[(rg, kp)])
                                        da = da + a0_k * kf0 + a1_k * kf1
                                        dl = dl + l0_k * kf0 + l1_k * kf1

                                    abs_red = Float32(0.0)
                                    m_k = kept_mask
                                    while m_k != Uint32(0):
                                        h = ctz_u32(m_k); m_k = m_k & (m_k - Uint32(1))
                                        abs_red = abs_red + sMeta[(rg, Int32(96) + h)] * abs_f32(sEstG[(rg, w_sub, h, lane)])
                                    base_red = Float32(0.5) * abs_red + dl
                                    bound = (base_red - fmax(da, Float32(0.0))) + allow_g * kn + l_comb_g * kt
                                    pass_g = inw & (not (bound <= gate_v))
                                    win_w = Int32(cute.arch.vote_ballot_sync(inw))
                                    pass_w = Int32(cute.arch.vote_ballot_sync(pass_g))
                                    if lane == Int32(0):
                                        mEst[(est_slot, ch)] = win_w
                                        mEst[(est_slot, Int32(8) + ch)] = pass_w

                                    if cutlass.const_expr(self.use_seg):
                                        if nseg > Int32(0):
                                            g_cur = s_cur // per_seg
                                            bound_s = (
                                                (base_red - fmax(sNegSeg[(rg, s_cur)], Float32(0.0)))
                                                + sAllowSeg[(rg, g_cur)] * kn
                                                + sLcombSeg[(rg, g_cur)] * kt
                                            )
                                            pass_seg = inw & (not (bound_s <= gate_v))
                                            pass_sw = Int32(cute.arch.vote_ballot_sync(pass_seg))
                                            if lane == Int32(0):
                                                mEstSeg[(est_slot, ch)] = win_w
                                                mEstSeg[(est_slot, Int32(8) + ch)] = pass_sw

                        bar_sync_128(bar_id)

                pid = pid + pid_step

    @cute.jit
    def _warp_mma_tile_k128(
        self, sQ: cute.Tensor, sOut: cute.Tensor, rg: Int32, m_tile: Int32, n_pair: Int32, gid: Int32, tid: Int32
    ):
        m0 = m_tile * Int32(16) + gid
        m1 = m0 + Int32(8)
        n_base = n_pair * Int32(16)
        d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
        d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
        for ks in cutlass.range(8, unroll=2):
            k0 = ks * Int32(8) + tid; k4 = k0 + Int32(4)
            a0 = Int32(sQ[(rg, m0, k0)]); a1 = Int32(sQ[(rg, m1, k0)])
            a2 = Int32(sQ[(rg, m0, k4)]); a3 = Int32(sQ[(rg, m1, k4)])
            b0 = Int32(sQ[(rg, n_base + gid, k0)]); b1 = Int32(sQ[(rg, n_base + gid, k4)])
            d00, d01, d02, d03 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
            b0 = Int32(sQ[(rg, n_base + Int32(8) + gid, k0)]); b1 = Int32(sQ[(rg, n_base + Int32(8) + gid, k4)])
            d10, d11, d12, d13 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
        c0 = n_base + tid * Int32(2)
        sOut[(rg, m0, c0 ^ m0)] = d00; sOut[(rg, m0, (c0 + Int32(1)) ^ m0)] = d01
        sOut[(rg, m1, c0 ^ m1)] = d02; sOut[(rg, m1, (c0 + Int32(1)) ^ m1)] = d03
        c1 = c0 + Int32(8)
        sOut[(rg, m0, c1 ^ m0)] = d10; sOut[(rg, m0, (c1 + Int32(1)) ^ m0)] = d11
        sOut[(rg, m1, c1 ^ m1)] = d12; sOut[(rg, m1, (c1 + Int32(1)) ^ m1)] = d13

    @cute.jit
    def _project_q_inplace_4w(
        self, sQ: cute.Tensor, sRhi: cute.Tensor, sRlo: cute.Tensor,
        rg: Int32, m_tile: Int32, n_half: Int32, bar_id: Int32, gid: Int32, tid: Int32,
    ):
        """4-warp parallel in-place q_A projection: loads sQ ONCE across all 4 N-tiles (4x less SMEM traffic!)."""
        m0 = m_tile * Int32(16) + gid
        m1 = m0 + Int32(8)
        n0 = n_half * Int32(32) + gid
        n1 = n0 + Int32(8)
        n2 = n0 + Int32(16)
        n3 = n0 + Int32(24)
        d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
        d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
        d20 = Float32(0.0); d21 = Float32(0.0); d22 = Float32(0.0); d23 = Float32(0.0)
        d30 = Float32(0.0); d31 = Float32(0.0); d32 = Float32(0.0); d33 = Float32(0.0)
        for ks in cutlass.range(8, unroll=1):
            k0 = ks * Int32(8) + tid; k4 = k0 + Int32(4)
            a0 = Int32(sQ[(rg, m0, k0)]); a1 = Int32(sQ[(rg, m1, k0)])
            a2 = Int32(sQ[(rg, m0, k4)]); a3 = Int32(sQ[(rg, m1, k4)])
            bh0 = Int32(sRhi[(n0, k0)]); bh1 = Int32(sRhi[(n0, k4)])
            d00, d01, d02, d03 = mma_m16n8k16_bf16(a0, a1, a2, a3, bh0, bh1, d00, d01, d02, d03)
            bh0 = Int32(sRhi[(n1, k0)]); bh1 = Int32(sRhi[(n1, k4)])
            d10, d11, d12, d13 = mma_m16n8k16_bf16(a0, a1, a2, a3, bh0, bh1, d10, d11, d12, d13)
            bh0 = Int32(sRhi[(n2, k0)]); bh1 = Int32(sRhi[(n2, k4)])
            d20, d21, d22, d23 = mma_m16n8k16_bf16(a0, a1, a2, a3, bh0, bh1, d20, d21, d22, d23)
            bh0 = Int32(sRhi[(n3, k0)]); bh1 = Int32(sRhi[(n3, k4)])
            d30, d31, d32, d33 = mma_m16n8k16_bf16(a0, a1, a2, a3, bh0, bh1, d30, d31, d32, d33)
            bl0 = Int32(sRlo[(n0, k0)]); bl1 = Int32(sRlo[(n0, k4)])
            d00, d01, d02, d03 = mma_m16n8k16_bf16(a0, a1, a2, a3, bl0, bl1, d00, d01, d02, d03)
            bl0 = Int32(sRlo[(n1, k0)]); bl1 = Int32(sRlo[(n1, k4)])
            d10, d11, d12, d13 = mma_m16n8k16_bf16(a0, a1, a2, a3, bl0, bl1, d10, d11, d12, d13)
            bl0 = Int32(sRlo[(n2, k0)]); bl1 = Int32(sRlo[(n2, k4)])
            d20, d21, d22, d23 = mma_m16n8k16_bf16(a0, a1, a2, a3, bl0, bl1, d20, d21, d22, d23)
            bl0 = Int32(sRlo[(n3, k0)]); bl1 = Int32(sRlo[(n3, k4)])
            d30, d31, d32, d33 = mma_m16n8k16_bf16(a0, a1, a2, a3, bl0, bl1, d30, d31, d32, d33)

        ht0 = Uint32(pack_bf16x2_f32(d00, d01)); hb0 = Uint32(pack_bf16x2_f32(d02, d03))
        t0, t1 = _bf16x2_u32_to_f32x2(ht0); b0, b1 = _bf16x2_u32_to_f32x2(hb0)
        lt0 = Uint32(pack_bf16x2_f32(d00 - t0, d01 - t1)); lb0 = Uint32(pack_bf16x2_f32(d02 - b0, d03 - b1))
        ht1 = Uint32(pack_bf16x2_f32(d10, d11)); hb1 = Uint32(pack_bf16x2_f32(d12, d13))
        t0, t1 = _bf16x2_u32_to_f32x2(ht1); b0, b1 = _bf16x2_u32_to_f32x2(hb1)
        lt1 = Uint32(pack_bf16x2_f32(d10 - t0, d11 - t1)); lb1 = Uint32(pack_bf16x2_f32(d12 - b0, d13 - b1))
        ht2 = Uint32(pack_bf16x2_f32(d20, d21)); hb2 = Uint32(pack_bf16x2_f32(d22, d23))
        t0, t1 = _bf16x2_u32_to_f32x2(ht2); b0, b1 = _bf16x2_u32_to_f32x2(hb2)
        lt2 = Uint32(pack_bf16x2_f32(d20 - t0, d21 - t1)); lb2 = Uint32(pack_bf16x2_f32(d22 - b0, d23 - b1))
        ht3 = Uint32(pack_bf16x2_f32(d30, d31)); hb3 = Uint32(pack_bf16x2_f32(d32, d33))
        t0, t1 = _bf16x2_u32_to_f32x2(ht3); b0, b1 = _bf16x2_u32_to_f32x2(hb3)
        lt3 = Uint32(pack_bf16x2_f32(d30 - t0, d31 - t1)); lb3 = Uint32(pack_bf16x2_f32(d32 - b0, d33 - b1))

        bar_sync_128(bar_id)
        cp = n_half * Int32(16) + tid
        sQ[(rg, m0, cp)] = ht0; sQ[(rg, m1, cp)] = hb0
        sQ[(rg, m0, Int32(32) + cp)] = lt0; sQ[(rg, m1, Int32(32) + cp)] = lb0
        sQ[(rg, m0, cp + Int32(4))] = ht1; sQ[(rg, m1, cp + Int32(4))] = hb1
        sQ[(rg, m0, Int32(36) + cp)] = lt1; sQ[(rg, m1, Int32(36) + cp)] = lb1
        sQ[(rg, m0, cp + Int32(8))] = ht2; sQ[(rg, m1, cp + Int32(8))] = hb2
        sQ[(rg, m0, Int32(40) + cp)] = lt2; sQ[(rg, m1, Int32(40) + cp)] = lb2
        sQ[(rg, m0, cp + Int32(12))] = ht3; sQ[(rg, m1, cp + Int32(12))] = hb3
        sQ[(rg, m0, Int32(44) + cp)] = lt3; sQ[(rg, m1, Int32(44) + cp)] = lb3

    @cute.jit
    def _warp_mma_tile_k64(
        self, sQ: cute.Tensor, off_a: Int32, off_b: Int32, sOut: cute.Tensor,
        rg: Int32, m_tile: Int32, n_pair: Int32, gid: Int32, tid: Int32,
    ):
        m0 = m_tile * Int32(16) + gid
        m1 = m0 + Int32(8)
        n_base = n_pair * Int32(16)
        d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
        d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
        for ks in cutlass.range_constexpr(4):
            k0 = Int32(ks * 8) + tid; k4 = k0 + Int32(4)
            a0 = Int32(sQ[(rg, m0, off_a + k0)]); a1 = Int32(sQ[(rg, m1, off_a + k0)])
            a2 = Int32(sQ[(rg, m0, off_a + k4)]); a3 = Int32(sQ[(rg, m1, off_a + k4)])
            b0 = Int32(sQ[(rg, n_base + gid, off_b + k0)]); b1 = Int32(sQ[(rg, n_base + gid, off_b + k4)])
            d00, d01, d02, d03 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
            b0 = Int32(sQ[(rg, n_base + Int32(8) + gid, off_b + k0)]); b1 = Int32(sQ[(rg, n_base + Int32(8) + gid, off_b + k4)])
            d10, d11, d12, d13 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
        c0 = n_base + tid * Int32(2)
        sOut[(rg, m0, c0 ^ m0)] = d00; sOut[(rg, m0, (c0 + Int32(1)) ^ m0)] = d01
        sOut[(rg, m1, c0 ^ m1)] = d02; sOut[(rg, m1, (c0 + Int32(1)) ^ m1)] = d03
        c1 = c0 + Int32(8)
        sOut[(rg, m0, c1 ^ m0)] = d10; sOut[(rg, m0, (c1 + Int32(1)) ^ m0)] = d11
        sOut[(rg, m1, c1 ^ m1)] = d12; sOut[(rg, m1, (c1 + Int32(1)) ^ m1)] = d13

    @cute.jit
    def _warp_mma_32x32_k64_est(
        self, sQ: cute.Tensor, sKSa: cute.Tensor, sOut: cute.Tensor,
        rg: Int32, w_sub: Int32, s_off: Int32, gid: Int32, tid: Int32,
    ):
        c0_base = tid * Int32(2)
        for m_tile in cutlass.range_constexpr(2):
            m0 = Int32(m_tile * 16) + gid
            m1 = m0 + Int32(8)
            for n_pair in cutlass.range_constexpr(2):
                n_base = Int32(n_pair * 16)
                d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
                d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
                for ks in cutlass.range_constexpr(4):
                    k0 = Int32(ks * 8) + tid; k4 = k0 + Int32(4)
                    a0 = Int32(sQ[(rg, m0, k0)]); a1 = Int32(sQ[(rg, m1, k0)])
                    a2 = Int32(sQ[(rg, m0, k4)]); a3 = Int32(sQ[(rg, m1, k4)])
                    b0 = Int32(sKSa[(s_off + n_base + gid, k0)]); b1 = Int32(sKSa[(s_off + n_base + gid, k4)])
                    d00, d01, d02, d03 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
                    b0 = Int32(sKSa[(s_off + n_base + Int32(8) + gid, k0)]); b1 = Int32(sKSa[(s_off + n_base + Int32(8) + gid, k4)])
                    d10, d11, d12, d13 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
                c0 = n_base + c0_base
                sOut[(rg, w_sub, m0, c0)] = d00; sOut[(rg, w_sub, m0, c0 + Int32(1))] = d01
                sOut[(rg, w_sub, m1, c0)] = d02; sOut[(rg, w_sub, m1, c0 + Int32(1))] = d03
                c1 = c0 + Int32(8)
                sOut[(rg, w_sub, m0, c1)] = d10; sOut[(rg, w_sub, m0, c1 + Int32(1))] = d11
                sOut[(rg, w_sub, m1, c1)] = d12; sOut[(rg, w_sub, m1, c1 + Int32(1))] = d13
