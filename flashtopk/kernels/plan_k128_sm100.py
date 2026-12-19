# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""CuTe DSL SM100 K=128 pruning planner (1 warp/row, 0 row barriers, bit-exact PruneSm100 layout).

Architecture & B200 verified resources (SM 10.0, 148 SMs, 228 KiB = 233,472 B SMEM/SM, 65,536 regs/SM;
cuobjdump --dump-resource-usage + --dump-sass + cuOccupancyMaxActiveBlocksPerMultiprocessor; all finish
variants STACK:0 LOCAL:0 LDL:0 STL:0, cuobjdump hardware-reserved static SHARED:1024 B + SmemAllocator dynamic SMEM):
  - Structural: 1 warp (32 lanes = NUM_HEADS) owns 1 complete query row end-to-end with ZERO CTA barriers
    inside the row loop; head state (`w_h, qn_h, n2_h, wt_h, seg_m_lane`) lives in 1 reg/lane across 32 heads.
  - Per-variant deployed resources at `warps_per_cta = 4` (`block = 128`, `need_estimate = False`):
      * BF16 global (`use_seg=False, need_global_a=True`):  REG=40, dyn SMEM=50,688 B (49.50 KiB) -> 4 CTAs/SM (16 warps/SM, SMEM-bound; reg_only=12).
      * BF16 seg    (`use_seg=True,  need_global_a=False`): REG=56, dyn SMEM=50,688 B (49.50 KiB) -> 4 CTAs/SM (16 warps/SM, SMEM-bound; reg_only=9).
      * FP8 global  (`use_seg=False, need_global_a=True`):  REG=64, dyn SMEM=43,008 B (42.00 KiB, incl. 8,704 B shared sKS/sCols) -> 5 CTAs/SM (20 warps/SM, SMEM-bound; reg_only=8).
      * FP8 seg     (`use_seg=True,  need_global_a=False`): REG=62, dyn SMEM=34,304 B (33.50 KiB) -> 6 CTAs/SM (24 warps/SM, SMEM-bound; reg_only=8).
  - Empirical `warps_per_cta = 4` (B200 same-implementation 20-sample mirrored ABBA vs W=2/8 on calibration call15,
    bit-exact across all variants):
      * On FP8 global, W=4 is the ONLY block width achieving 5 CTAs/SM = 20 warps/SM (W=2 uses 25,856 B -> 8 CTAs/SM
        = 16 warps/SM with 2x sKS reloads; W=8 uses 77,312 B + 1 KiB HW reserve -> 2 CTAs/SM = 16 warps/SM), winning
        all 4/4 shapes by 11.5–17.2% (32K x 1M fin_16_s0/fin_24_s0: 0.3450/0.3325 ms vs W=2 0.3900/0.3838, W=8 0.4168/0.3838 ms).
      * On BF16 (16 warps/SM for W=2/4/8) and FP8 seg (24 warps/SM for W=2/4/8), W=4 stays within <=0.008 ms of
        per-case best while avoiding W=2's 2x CTA count and W=8's higher register pressure (48/62/64 regs).
  - Empirical grid schedule (B200 W=4 kernel-only 20-sample mirrored ABBA on calibration call15/call46 across 32K x 1M,
    32K x 512K, 8K x 512K, 2K x 256K):
      * BF16 uses persistent `min(cdiv(padded, 4), 4 * sm_count)` (592 CTAs = exactly 1 full resident wave at 4 CTAs/SM):
        avoids 5*SM/6*SM tail-wave quantization (+16–43% slower) and beats `full` on 12/12 large shapes by 0.51–8.23%
        (32K x 1M call15 fin_16_s0/s32/24_s0: 0.1750/0.4004/0.1564 ms vs full 0.1772/0.4062/0.1642 ms;
        32K x 512K: 0.2978/0.3856/0.1599 ms vs full 0.3245/0.4065/0.1669 ms).
      * FP8 uses full `cdiv(padded, 4)` because its two variants have different SMEM-bound occupancy (5 vs 6 CTAs/SM):
        capping at 4*SM leaves 20–33% of SMs idle (+4.9–16.2% slower on FP8 global, +24.3–33.3% slower on FP8 seg),
        while 5*SM underfills FP8 seg and 6*SM triggers 1.2-wave quantization on FP8 global (+31–39%). Full grid
        saturates both variants automatically and beats 6*SM on FP8 seg (32K x 1M call15/46: 0.4710/0.4454 vs 0.4833/0.4669 ms)
        by smoothing per-row segment-mask cache variance.
  - Constexpr specialization on `(bf16, need_estimate, use_seg, need_global_a, warps_per_cta)`:
      * `use_seg=False` eliminates all segment registers/code on global 16-col and 24-col paths.
      * `need_global_a=False` (segmented finish, `seg_flag != 0`) skips unused global aggregate quantization/stores
        and omits unused `sKS` SMEM allocation.
  - Segment mask caching (`if cur_m != prev_m:` XOR-delta): adjacent segments with identical omitted-negative head
    masks reuse quantized `(hi, lo, scale_hi, scale_lo, allow)` with zero recomputation.
  - Flat 1D indexing for variable-width tensors (`mWS`, `mSegMasks`, `mMetaSeg`) so `ncols in {16, 24}` and
    `nseg in {16, 32}` share compiled binaries cleanly.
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


@dsl_user_op
def i32_bits_to_fp32(value, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.bitcast(Float32.mlir_type, Int32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    res = llvm.inline_asm(
        st,
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def e4m3x4_to_f32x4(u32_in, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    res = llvm.inline_asm(
        st,
        [Int32(u32_in).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b16 e01, e23, h0, h1, h2, h3;\n"
        "  .reg .b32 p01, p23;\n"
        "  mov.b32 {e01, e23}, $4;\n"
        "  cvt.rn.f16x2.e4m3x2 p01, e01;\n"
        "  cvt.rn.f16x2.e4m3x2 p23, e23;\n"
        "  mov.b32 {h0, h1}, p01;\n"
        "  mov.b32 {h2, h3}, p23;\n"
        "  cvt.f32.f16 $0, h0;\n"
        "  cvt.f32.f16 $1, h1;\n"
        "  cvt.f32.f16 $2, h2;\n"
        "  cvt.f32.f16 $3, h3;\n"
        "}",
        "=f,=f,=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def f32x4_to_e4m3x4_and_f32x4(f0, f1, f2, f3, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([Int32.mlir_type] + [Float32.mlir_type] * 4)
    res = llvm.inline_asm(
        st,
        [Float32(x).ir_value(loc=loc, ip=ip) for x in (f0, f1, f2, f3)],
        "{\n"
        "  .reg .b16 e01, e23, h0, h1, h2, h3;\n"
        "  .reg .b32 p01, p23;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 e01, $6, $5;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 e23, $8, $7;\n"
        "  mov.b32 $0, {e01, e23};\n"
        "  cvt.rn.f16x2.e4m3x2 p01, e01;\n"
        "  cvt.rn.f16x2.e4m3x2 p23, e23;\n"
        "  mov.b32 {h0, h1}, p01;\n"
        "  mov.b32 {h2, h3}, p23;\n"
        "  cvt.f32.f16 $1, h0;\n"
        "  cvt.f32.f16 $2, h1;\n"
        "  cvt.f32.f16 $3, h2;\n"
        "  cvt.f32.f16 $4, h3;\n"
        "}",
        "=r,=f,=f,=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(Int32.mlir_type, res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, res, [3], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(Float32.mlir_type, res, [4], loc=loc, ip=ip)),
    )


@dsl_user_op
def _shfl_bfly_i32(val, mask, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        Int32.mlir_type,
        [Int32(val).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
        "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@cute.jit
def _bf16x2_u32_to_f32x2(u: Uint32):
    lo_f = i32_bits_to_fp32(Int32((u & Uint32(0xFFFF)) << Uint32(16)))
    hi_f = i32_bits_to_fp32(Int32(u & Uint32(0xFFFF0000)))
    return lo_f, hi_f


@cute.jit
def _warp_max_f32(v: Float32) -> Float32:
    v = fmax(v, cute.arch.shuffle_sync_bfly(v, offset=16))
    v = fmax(v, cute.arch.shuffle_sync_bfly(v, offset=8))
    v = fmax(v, cute.arch.shuffle_sync_bfly(v, offset=4))
    v = fmax(v, cute.arch.shuffle_sync_bfly(v, offset=2))
    v = fmax(v, cute.arch.shuffle_sync_bfly(v, offset=1))
    return v


@cute.jit
def _warp_rank_desc_32(score: Float32, lane: Int32) -> Int32:
    rank = Int32(0)
    for j in cutlass.range_constexpr(32):
        sj = cute.arch.shuffle_sync(score, Int32(j))
        if (sj > score) | ((sj == score) & (Int32(j) < lane)):
            rank = rank + Int32(1)
    return rank


@cute.jit
def _operand_row_sm100(row: Int32, col: Int32, ncols: Int32, bf16: cutlass.Constexpr[bool]) -> Int32:
    """Bit-exact match to flashtopk/plan.py:_operand_row(..., LAYOUT=1, NCOL=ncols, HAS_LIN=not bf16)."""
    wg = row >> Int32(3)
    lr = row & Int32(7)
    p = lr >> Int32(1)
    pr = lr & Int32(1)
    if cutlass.const_expr(bf16):
        out = wg * (Int32(8) * ncols) + p * (Int32(2) * ncols) + col * Int32(2) + pr
        if ncols == Int32(16):
            out = wg * Int32(128) + col * Int32(8) + lr
        return out
    main_off = p * (Int32(2) * ncols) + col * Int32(2) + pr
    lin_off = Int32(8) * ncols + p * Int32(4) + (col - ncols) * Int32(2) + pr
    out = wg * (Int32(8) * ncols + Int32(16)) + (main_off if col < ncols else lin_off)
    if ncols == Int32(24):
        out = wg * Int32(208) + col * Int32(8) + lr
    return out


@cute.jit
def _fp8_pow2_scale(amax: Float32):
    """Power-of-two FP8 E4M3 quantization scale matching Triton `exp2(ceil(log2(max(amax, 1e-30) / 448)))`."""
    exp_v = cute.math.ceil(cute.math.log2(fmax(amax, Float32(1e-30)) * Float32(1.0 / 448.0)))
    return cute.math.exp2(exp_v), cute.math.exp2(-exp_v)


class PlanK128Sm100:
    """SM100 K=128 CuTe DSL planner v5 (1 warp/row, 0 row barriers, bit-exact PruneSm100 layout)."""

    def __init__(
        self,
        *,
        bf16: bool,
        need_estimate: bool,
        use_seg: bool = True,
        need_global_a: bool = True,
        warps_per_cta: int = 8,
    ):
        self.bf16 = bool(bf16)
        self.need_estimate = bool(need_estimate)
        self.use_seg = bool(use_seg)
        self.need_global_a = bool(need_global_a)
        self.warps_per_cta = int(warps_per_cta)
        self.threads = self.warps_per_cta * 32

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,         # [num_q, 32, 128] bf16 or fp8
        mW: cute.Tensor,         # [num_q, 32] fp32
        mAct: cute.Tensor,       # [num_q, 32] fp32
        mQS: cute.Tensor,        # [qs_rows, 128] bf16 or fp8
        mWS: cute.Tensor,        # 1D flattened [num_q * w_cols] fp32
        mAllow: cute.Tensor,     # [num_q] fp32
        mSegMasks: cute.Tensor,  # 1D flattened [num_q * max(nseg, 1)] int32
        mQSeg: cute.Tensor,      # [qseg_rows, 128] bf16 or fp8
        mMetaSeg: cute.Tensor,   # 1D flattened [padded_tiles * nseg * 64] fp32
        mKS: cute.Tensor,        # [256, 128] bf16 or fp8
        mCols: cute.Tensor,      # [256] int32
        mKScale: cute.Tensor,    # [256] fp32
        mKNsc: cute.Tensor,      # [256] fp32
        mStarts: cute.Tensor,    # [num_q] int32
        mEnds: cute.Tensor,      # [num_q] int32
        mOrigin: cute.Tensor,    # [num_q] fp32
        mInv: cute.Tensor,       # [num_q] fp32
        mTh: cute.Tensor,        # [num_q] int32
        mEst: cute.Tensor,       # [est_rows, 16] int32
        mEstSeg: cute.Tensor,    # [est_rows, 16] int32
        mFlag: cute.Tensor,      # [1] int32
        mSegFlag: cute.Tensor,   # [1] int32
        num_q: Int32,
        padded: Int32,
        ncols: Int32,
        stride: Int32,
        estimate: Int32,
        sample_step: Int32,
        gated: Int32,
        target_flag: Int32,
        skip_est: Int32,
        write_plan_in: Int32,
        seg_gate: Int32,
        use_activity: Int32,
        nseg: Int32,
        rounding: Float32,
        grid_x: Int32,
        stream,
    ):
        vec_t = Uint64 if cutlass.const_expr(self.bf16) else Uint32
        mQv = cute.recast_tensor(mQ, vec_t)
        mQSv = cute.recast_tensor(mQS, vec_t)
        mQSegv = cute.recast_tensor(mQSeg, vec_t)
        mKSv = cute.recast_tensor(mKS, vec_t)
        self.kernel(
            mQv, mW, mAct, mQSv, mWS, mAllow,
            mSegMasks, mQSegv, mMetaSeg,
            mKSv, mCols, mKScale, mKNsc,
            mStarts, mEnds, mOrigin, mInv, mTh,
            mEst, mEstSeg, mFlag, mSegFlag,
            num_q, padded, ncols, stride, estimate, sample_step,
            gated, target_flag, skip_est, write_plan_in, seg_gate,
            use_activity, nseg, rounding,
        ).launch(
            grid=[grid_x, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQv: cute.Tensor,
        mW: cute.Tensor,
        mAct: cute.Tensor,
        mQSv: cute.Tensor,
        mWS: cute.Tensor,
        mAllow: cute.Tensor,
        mSegMasks: cute.Tensor,
        mQSegv: cute.Tensor,
        mMetaSeg: cute.Tensor,
        mKSv: cute.Tensor,
        mCols: cute.Tensor,
        mKScale: cute.Tensor,
        mKNsc: cute.Tensor,
        mStarts: cute.Tensor,
        mEnds: cute.Tensor,
        mOrigin: cute.Tensor,
        mInv: cute.Tensor,
        mTh: cute.Tensor,
        mEst: cute.Tensor,
        mEstSeg: cute.Tensor,
        mFlag: cute.Tensor,
        mSegFlag: cute.Tensor,
        num_q: Int32,
        padded: Int32,
        ncols: Int32,
        stride: Int32,
        estimate: Int32,
        sample_step: Int32,
        gated: Int32,
        target_flag: Int32,
        skip_est: Int32,
        write_plan_in: Int32,
        seg_gate: Int32,
        use_activity: Int32,
        nseg: Int32,
        rounding: Float32,
    ):
        run = True
        if gated != Int32(0):
            if mFlag[Int32(0)] != target_flag:
                run = False
        if seg_gate > Int32(0):
            if mSegFlag[Int32(0)] == Int32(0):
                run = False
        elif seg_gate < Int32(0):
            if mSegFlag[Int32(0)] != Int32(0):
                run = False

        if run:
            tidx, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()
            gdim, _, _ = cute.arch.grid_dim()
            warp_id = tidx >> Int32(5)
            lane = tidx & Int32(31)
            W = self.warps_per_cta

            seg_write = Int32(0)
            if cutlass.const_expr(self.use_seg):
                if nseg > Int32(0):
                    if gated != Int32(0):
                        seg_write = Int32(1) if (mSegFlag[Int32(0)] != Int32(0)) else Int32(0)
                    else:
                        seg_write = Int32(1)

            est_groups = (((num_q + Int32(7)) >> Int32(3)) + stride - Int32(1)) // stride
            total_pids = (est_groups * Int32(8)) if estimate != Int32(0) else padded

            smem = utils.SmemAllocator()
            if cutlass.const_expr(self.bf16):
                sQ = smem.allocate_tensor(Uint32, cute.make_layout((W, 32, 64), stride=(2080, 65, 1)), byte_alignment=128)
            else:
                sQ = smem.allocate_tensor(Uint32, cute.make_layout((W, 32, 32), stride=(1056, 33, 1)), byte_alignment=128)
            sGram = smem.allocate_tensor(Float32, cute.make_layout((W, 32, 32), stride=(1056, 33, 1)), byte_alignment=128)
            sActCnt = smem.allocate_tensor(Int32, cute.make_layout((W, 32), stride=(32, 1)), byte_alignment=128)

            if cutlass.const_expr(self.need_estimate):
                if cutlass.const_expr(self.bf16):
                    sKS = smem.allocate_tensor(Uint32, cute.make_layout((256, 64), stride=(65, 1)), byte_alignment=128)
                else:
                    sKS = smem.allocate_tensor(Uint32, cute.make_layout((256, 32), stride=(33, 1)), byte_alignment=128)
                sCols = smem.allocate_tensor(Int32, cute.make_layout((256,), stride=(1,)), byte_alignment=128)
                sKSc = smem.allocate_tensor(Float32, cute.make_layout((256,), stride=(1,)), byte_alignment=128)
                sKNs = smem.allocate_tensor(Float32, cute.make_layout((256,), stride=(1,)), byte_alignment=128)
                if cutlass.const_expr(self.use_seg):
                    sAllowSeg = smem.allocate_tensor(Float32, cute.make_layout((W, 32), stride=(32, 1)), byte_alignment=128)
                else:
                    sAllowSeg = None

                for idx in cutlass.range(tidx, 256, self.threads, unroll=1):
                    sCols[idx] = mCols[idx]
                    sKSc[idx] = mKScale[idx]
                    sKNs[idx] = mKNsc[idx]
                for step in cutlass.range_constexpr(256 // W):
                    sk = step * Int32(W) + warp_id
                    if cutlass.const_expr(self.bf16):
                        qv = mKSv[(sk, lane)]
                        sKS[(sk, lane * Int32(2))] = Uint32(qv)
                        sKS[(sk, lane * Int32(2) + Int32(1))] = Uint32(qv >> Uint64(32))
                    else:
                        sKS[(sk, lane)] = mKSv[(sk, lane)]
                cute.arch.barrier()
            else:
                sAllowSeg = None
                if cutlass.const_expr((not self.bf16) and (not self.use_seg)):
                    sKS = smem.allocate_tensor(Uint32, cute.make_layout((64, 32), stride=(33, 1)), byte_alignment=128)
                    sCols = smem.allocate_tensor(Int32, cute.make_layout((64,), stride=(1,)), byte_alignment=128)
                    if (use_activity == Int32(0)) & (sample_step == Int32(4)):
                        if tidx < Int32(64):
                            sCols[tidx] = mCols[tidx * Int32(4)]
                        for step in cutlass.range_constexpr(64 // W):
                            sk = step * Int32(W) + warp_id
                            sKS[(sk, lane)] = mKSv[(sk * Int32(4), lane)]
                        cute.arch.barrier()
                else:
                    sKS = None
                    sCols = None
                sKSc = None
                sKNs = None

            R = ncols - Int32(2)
            q_rows_per_q = (ncols + Int32(2)) if cutlass.const_expr(not self.bf16) else ncols
            w_stride = (ncols + Int32(4)) if cutlass.const_expr(not self.bf16) else ncols
            gid = lane >> Int32(2)
            tid = lane & Int32(3)
            l2 = lane * Int32(2)
            l2p1 = l2 + Int32(1)

            pid = bid * Int32(W) + warp_id
            pid_step = gdim * Int32(W)

            while pid < total_pids:
                row = ((pid >> Int32(3)) * (Int32(8) * stride) + (pid & Int32(7))) if estimate != Int32(0) else pid
                est_row = ((row >> Int32(3)) % stride) == Int32(0)
                skip = (gated != Int32(0)) & (skip_est != Int32(0)) & est_row

                if not skip:
                    if (estimate != Int32(0)) & (row >= num_q):
                        pad_slot = (row // (Int32(8) * stride)) * Int32(8) + (row & Int32(7))
                        if lane < Int32(16):
                            mEst[(pad_slot, lane)] = Int32(0)
                            if cutlass.const_expr(self.use_seg):
                                mEstSeg[(pad_slot, lane)] = Int32(0)

                    if row >= num_q:
                        if (write_plan_in != Int32(0)) & (row < padded):
                            col_i = Int32(0)
                            while col_i < q_rows_per_q:
                                dst_r = _operand_row_sm100(row, col_i, ncols, self.bf16)
                                if cutlass.const_expr(self.bf16):
                                    mQSv[(dst_r, lane)] = Uint64(0)
                                else:
                                    mQSv[(dst_r, lane)] = Uint32(0)
                                col_i = col_i + Int32(1)
                            if cutlass.const_expr(self.use_seg):
                                if seg_write != Int32(0):
                                    tile = row >> Int32(4)
                                    r_in = row & Int32(15)
                                    for g in cutlass.range(nseg, unroll=1):
                                        qr0 = (tile * nseg + g) * Int32(32) + r_in * Int32(2)
                                        if cutlass.const_expr(self.bf16):
                                            mQSegv[(qr0, lane)] = Uint64(0)
                                            mQSegv[(qr0 + Int32(1), lane)] = Uint64(0)
                                        else:
                                            mQSegv[(qr0, lane)] = Uint32(0)
                                            mQSegv[(qr0 + Int32(1), lane)] = Uint32(0)
                                        if lane == Int32(0):
                                            m_base = ((tile * nseg + g) * Int32(8) + (r_in >> Int32(1))) * Int32(8) + (r_in & Int32(1))
                                            mMetaSeg[m_base + Int32(0)] = Float32(0.0)
                                            mMetaSeg[m_base + Int32(2)] = Float32(0.0)
                                            mMetaSeg[m_base + Int32(4)] = Float32(0.0)
                                            mMetaSeg[m_base + Int32(6)] = Float32(0.0)
                    else:
                        # ==========================================================
                        # 1) Load Q[row, 0..31, 0..127] + register-resident head state
                        # ==========================================================
                        w_h = mW[(row, lane)]
                        seg_m_lane = Int32(0)
                        if cutlass.const_expr(self.use_seg):
                            if (nseg > Int32(0)) & (lane < nseg):
                                seg_m_lane = mSegMasks[row * nseg + lane]

                        n2_h = Float32(0.0)
                        for hb in cutlass.range(8, unroll=1):
                            h0 = hb * Int32(4)
                            if cutlass.const_expr(self.bf16):
                                q64_0 = mQv[(row, h0, lane)]
                                q64_1 = mQv[(row, h0 + Int32(1), lane)]
                                q64_2 = mQv[(row, h0 + Int32(2), lane)]
                                q64_3 = mQv[(row, h0 + Int32(3), lane)]
                                u00 = Uint32(q64_0); u01 = Uint32(q64_0 >> Uint64(32))
                                u10 = Uint32(q64_1); u11 = Uint32(q64_1 >> Uint64(32))
                                u20 = Uint32(q64_2); u21 = Uint32(q64_2 >> Uint64(32))
                                u30 = Uint32(q64_3); u31 = Uint32(q64_3 >> Uint64(32))
                                sQ[(warp_id, h0, l2)] = u00; sQ[(warp_id, h0, l2p1)] = u01
                                sQ[(warp_id, h0 + Int32(1), l2)] = u10; sQ[(warp_id, h0 + Int32(1), l2p1)] = u11
                                sQ[(warp_id, h0 + Int32(2), l2)] = u20; sQ[(warp_id, h0 + Int32(2), l2p1)] = u21
                                sQ[(warp_id, h0 + Int32(3), l2)] = u30; sQ[(warp_id, h0 + Int32(3), l2p1)] = u31
                                f0, f1 = _bf16x2_u32_to_f32x2(u00); f2, f3 = _bf16x2_u32_to_f32x2(u01)
                                n2_0 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                                f0, f1 = _bf16x2_u32_to_f32x2(u10); f2, f3 = _bf16x2_u32_to_f32x2(u11)
                                n2_1 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                                f0, f1 = _bf16x2_u32_to_f32x2(u20); f2, f3 = _bf16x2_u32_to_f32x2(u21)
                                n2_2 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                                f0, f1 = _bf16x2_u32_to_f32x2(u30); f2, f3 = _bf16x2_u32_to_f32x2(u31)
                                n2_3 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                            else:
                                u0 = mQv[(row, h0, lane)]
                                u1 = mQv[(row, h0 + Int32(1), lane)]
                                u2 = mQv[(row, h0 + Int32(2), lane)]
                                u3 = mQv[(row, h0 + Int32(3), lane)]
                                sQ[(warp_id, h0, lane)] = u0
                                sQ[(warp_id, h0 + Int32(1), lane)] = u1
                                sQ[(warp_id, h0 + Int32(2), lane)] = u2
                                sQ[(warp_id, h0 + Int32(3), lane)] = u3
                                f0, f1, f2, f3 = e4m3x4_to_f32x4(Int32(u0))
                                n2_0 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                                f0, f1, f2, f3 = e4m3x4_to_f32x4(Int32(u1))
                                n2_1 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                                f0, f1, f2, f3 = e4m3x4_to_f32x4(Int32(u2))
                                n2_2 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                                f0, f1, f2, f3 = e4m3x4_to_f32x4(Int32(u3))
                                n2_3 = cute.arch.warp_reduction_sum(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3)
                            if lane == h0:
                                n2_h = n2_0
                            elif lane == h0 + Int32(1):
                                n2_h = n2_1
                            elif lane == h0 + Int32(2):
                                n2_h = n2_2
                            elif lane == h0 + Int32(3):
                                n2_h = n2_3
                        qn_h = cute.math.sqrt(n2_h)

                        # ==========================================================
                        # 2) Head activation rate p_h
                        # ==========================================================
                        p_h = Float32(0.5)
                        if use_activity != Int32(0):
                            p_h = mAct[(row, lane)]
                        else:
                            ks_r = mStarts[row]
                            ke_r = mEnds[row]
                            in_cnt = Int32(0)
                            sActCnt[(warp_id, lane)] = Int32(0)
                            if cutlass.const_expr(self.need_estimate):
                                for ch in cutlass.range(8, unroll=1):
                                    s_off = ch * Int32(32)
                                    col_s = sCols[s_off + lane]
                                    inw_mask = Uint32(cute.arch.vote_ballot_sync((col_s >= ks_r) & (col_s < ke_r)))
                                    in_cnt = in_cnt + Int32(cute.arch.popc(inw_mask))
                                    if inw_mask != Uint32(0):
                                        self._warp_act_mma_chunk(sQ, sKS, sActCnt, warp_id, s_off, inw_mask, gid, tid)
                            else:
                                if cutlass.const_expr((not self.bf16) and (not self.use_seg)):
                                    if sample_step == Int32(4):
                                        for ch in cutlass.range(2, unroll=1):
                                            s_off = ch * Int32(32)
                                            col_s = sCols[s_off + lane]
                                            inw_mask = Uint32(cute.arch.vote_ballot_sync((col_s >= ks_r) & (col_s < ke_r)))
                                            in_cnt = in_cnt + Int32(cute.arch.popc(inw_mask))
                                            if inw_mask != Uint32(0):
                                                self._warp_act_mma_chunk(sQ, sKS, sActCnt, warp_id, s_off, inw_mask, gid, tid)
                            cute.arch.sync_warp()
                            if in_cnt > Int32(0):
                                p_h = Float32(sActCnt[(warp_id, lane)]) / Float32(in_cnt)

                        # ==========================================================
                        # 3) Head selection & masks (exact Triton plan.py:240-250 parity!)
                        # ==========================================================
                        pos_h = w_h > Float32(0.0)
                        neg_h = w_h < Float32(0.0)
                        strength_h = (w_h * qn_h) if pos_h else ((-w_h) * qn_h * fmin(p_h, Float32(1.0) - p_h))
                        max_str = _warp_max_f32(strength_h)
                        tier_h = (Float32(2.0) if pos_h else Float32(0.0)) + strength_h / (max_str + Float32(1e-30))
                        score_h = tier_h if (pos_h | neg_h) else Float32(-1.0)

                        rank_h = _warp_rank_desc_32(score_h, lane)
                        kept = rank_h < R
                        omit_pos = pos_h & (not kept)
                        omit_neg = neg_h & (not kept)
                        neg_inc = omit_neg & (p_h >= Float32(0.5))

                        kept_mask = Uint32(cute.arch.vote_ballot_sync(kept))
                        omit_pos_mask = Uint32(cute.arch.vote_ballot_sync(omit_pos))
                        omit_neg_mask = Uint32(cute.arch.vote_ballot_sync(omit_neg))
                        neg_mask = Uint32(cute.arch.vote_ballot_sync(neg_inc))

                        wt_h = w_h if kept else Float32(0.0)
                        e_val = Float32(0.0)
                        res_mass = Float32(0.0)
                        res_w_h = Float32(0.0)  # FP8 only: 0.5 * (w_op - added), used ONLY in estimate

                        # ==========================================================
                        # 4) Omitted positive residual Gram (only when omit_pos != 0)
                        # ==========================================================
                        if omit_pos_mask != Uint32(0):
                            self._warp_self_gram(sQ, sGram, warp_id, gid, tid)

                            best_gain = Float32(-1.0)
                            anchor = Int32(0)
                            m_k = kept_mask
                            while m_k != Uint32(0):
                                j = ctz_u32(m_k); m_k = m_k & (m_k - Uint32(1))
                                g_hj = sGram[(warp_id, lane, j)]
                                ad = abs_f32(g_hj) if cutlass.const_expr(not self.bf16) else fmax(g_hj, Float32(0.0))
                                n2_j = cute.arch.shuffle_sync(n2_h, j)
                                gain = ad * ad / fmax(n2_j, Float32(1e-30))
                                if gain > best_gain:
                                    best_gain = gain
                                    anchor = j

                            g_anc = sGram[(warp_id, lane, anchor)]
                            if cutlass.const_expr(self.bf16):
                                g_anc = fmax(g_anc, Float32(0.0))
                            n_anc = cute.arch.shuffle_sync(n2_h, anchor)
                            alpha = (g_anc / fmax(n_anc, Float32(1e-30))) if omit_pos else Float32(0.0)

                            anchor2 = Int32(0)
                            beta = Float32(0.0)
                            if cutlass.const_expr(not self.bf16):
                                best_g2 = Float32(-1.0)
                                best_beta = Float32(0.0)
                                best_ac = Float32(0.0)
                                found2 = False
                                m_k2 = kept_mask
                                while m_k2 != Uint32(0):
                                    j = ctz_u32(m_k2); m_k2 = m_k2 & (m_k2 - Uint32(1))
                                    if j != anchor:
                                        ag = sGram[(warp_id, anchor, j)]
                                        ac = ag / fmax(n_anc, Float32(1e-30))
                                        n2_j = cute.arch.shuffle_sync(n2_h, j)
                                        ortho_sq = n2_j - ac * ag
                                        if ortho_sq > Float32(0.0625) * n2_j:
                                            res_dot = sGram[(warp_id, lane, j)] - alpha * ag
                                            g2 = res_dot * res_dot / fmax(ortho_sq, Float32(1e-30))
                                            if g2 > best_g2:
                                                best_g2 = g2
                                                anchor2 = j
                                                best_beta = res_dot / fmax(ortho_sq, Float32(1e-30))
                                                best_ac = ac
                                                found2 = True
                                if omit_pos & found2:
                                    beta = best_beta
                                    alpha = alpha - beta * best_ac

                            added_h = Float32(0.0)
                            vn_h = Float32(0.0)
                            row_gv = Float32(0.0)
                            wqn_op = (w_h * qn_h) if omit_pos else Float32(0.0)
                            if omit_pos:
                                u_h = sGram[(warp_id, lane, lane)] - alpha * sGram[(warp_id, anchor, lane)]
                                u_a = sGram[(warp_id, lane, anchor)] - alpha * sGram[(warp_id, anchor, anchor)]
                                if cutlass.const_expr(not self.bf16):
                                    u_h = u_h - beta * sGram[(warp_id, anchor2, lane)]
                                    u_a = u_a - beta * sGram[(warp_id, anchor2, anchor)]
                                    u_b = (
                                        sGram[(warp_id, lane, anchor2)]
                                        - alpha * sGram[(warp_id, anchor, anchor2)]
                                        - beta * sGram[(warp_id, anchor2, anchor2)]
                                    )
                                    diag_q = u_h - alpha * u_a - beta * u_b
                                else:
                                    diag_q = u_h - alpha * u_a
                                vn_h = w_h * cute.math.sqrt(fmax(diag_q, Float32(0.0)) + Float32(2.0**-20) * n2_h)

                            m_op = omit_pos_mask
                            while m_op != Uint32(0):
                                h2 = ctz_u32(m_op); m_op = m_op & (m_op - Uint32(1))
                                w2 = cute.arch.shuffle_sync(w_h, h2)
                                a2 = cute.arch.shuffle_sync(alpha, h2)
                                anc2_1 = cute.arch.shuffle_sync(anchor, h2)
                                if lane == anc2_1:
                                    added_h = added_h + w2 * abs_f32(a2)
                                if cutlass.const_expr(not self.bf16):
                                    b2 = cute.arch.shuffle_sync(beta, h2)
                                    anc2_2 = cute.arch.shuffle_sync(anchor2, h2)
                                    if lane == anc2_2:
                                        added_h = added_h + w2 * abs_f32(b2)
                                if omit_pos:
                                    u_h2 = sGram[(warp_id, lane, h2)] - alpha * sGram[(warp_id, anchor, h2)]
                                    u_a2 = sGram[(warp_id, lane, anc2_1)] - alpha * sGram[(warp_id, anchor, anc2_1)]
                                    if cutlass.const_expr(not self.bf16):
                                        u_h2 = u_h2 - beta * sGram[(warp_id, anchor2, h2)]
                                        u_a2 = u_a2 - beta * sGram[(warp_id, anchor2, anc2_1)]
                                        u_b2 = (
                                            sGram[(warp_id, lane, anc2_2)]
                                            - alpha * sGram[(warp_id, anchor, anc2_2)]
                                            - beta * sGram[(warp_id, anchor2, anc2_2)]
                                        )
                                        g12 = (w_h * w2) * (u_h2 - a2 * u_a2 - b2 * u_b2)
                                        row_gv = row_gv + abs_f32(g12)
                                    else:
                                        g12 = (w_h * w2) * (u_h2 - a2 * u_a2)
                                        row_gv = row_gv + fmax(g12, Float32(0.0))

                            wt_h = wt_h + added_h
                            if cutlass.const_expr(not self.bf16):
                                res_w_h = Float32(0.5) * ((w_h if omit_pos else Float32(0.0)) - added_h)
                            e_sep = cute.arch.warp_reduction_sum(vn_h)
                            gv_sum = cute.arch.warp_reduction_sum(row_gv)
                            op_q_sum = cute.arch.warp_reduction_sum(wqn_op)
                            gram_slack = Float32(2.0**-12) * e_sep * e_sep + Float32(2.0**-18) * op_q_sum * op_q_sum
                            e_joint = cute.math.sqrt(fmax(gv_sum, Float32(0.0)) + gram_slack)
                            if cutlass.const_expr(not self.bf16):
                                res_mass = e_sep
                                e_val = Float32(0.5) * fmin(e_sep, e_joint)
                            else:
                                e_val = fmin(e_sep, e_joint)

                        # ==========================================================
                        # 5) Kept operands (stored at slot = rank_h, exact Triton layout)
                        # ==========================================================
                        if write_plan_in != Int32(0):
                            m_w = kept_mask
                            ws_row = row * w_stride
                            if cutlass.const_expr(self.bf16):
                                while m_w != Uint32(0):
                                    kh = ctz_u32(m_w); m_w = m_w & (m_w - Uint32(1))
                                    sl = cute.arch.shuffle_sync(rank_h, kh)
                                    dst_r = _operand_row_sm100(row, sl, ncols, True)
                                    u0 = sQ[(warp_id, kh, l2)]
                                    u1 = sQ[(warp_id, kh, l2p1)]
                                    mQSv[(dst_r, lane)] = Uint64(u0) | (Uint64(u1) << Uint64(32))
                                    wt_k = cute.arch.shuffle_sync(wt_h, kh)
                                    if lane == Int32(0):
                                        mWS[ws_row + sl] = wt_k
                            else:
                                while m_w != Uint32(0):
                                    kh = ctz_u32(m_w); m_w = m_w & (m_w - Uint32(1))
                                    sl = cute.arch.shuffle_sync(rank_h, kh)
                                    dst_r = _operand_row_sm100(row, sl, ncols, False)
                                    mQSv[(dst_r, lane)] = sQ[(warp_id, kh, lane)]
                                    wt_k = cute.arch.shuffle_sync(wt_h, kh)
                                    if lane == Int32(0):
                                        mWS[ws_row + sl] = wt_k

                        # ==========================================================
                        # 6) FP8 linear term q_lin = 0.5 * sum_{kept | omit_pos} w_h * q_h
                        #    Split into lin8_hi (col R+2) & lin8_lo (col R+3), pow2 scales!
                        #    (BF16 K=128 has NO linear term!)
                        # ==========================================================
                        quant_lin = Float32(0.0)
                        lin_norm = Float32(0.0)
                        if cutlass.const_expr(not self.bf16):
                            ql0 = Float32(0.0); ql1 = Float32(0.0); ql2 = Float32(0.0); ql3 = Float32(0.0)
                            m_lin = kept_mask | omit_pos_mask
                            while m_lin != Uint32(0):
                                kh = ctz_u32(m_lin); m_lin = m_lin & (m_lin - Uint32(1))
                                hw = Float32(0.5) * cute.arch.shuffle_sync(w_h, kh)
                                f0, f1, f2, f3 = e4m3x4_to_f32x4(Int32(sQ[(warp_id, kh, lane)]))
                                ql0 = ql0 + hw * f0; ql1 = ql1 + hw * f1
                                ql2 = ql2 + hw * f2; ql3 = ql3 + hw * f3
                            lmax = _warp_max_f32(fmax(fmax(abs_f32(ql0), abs_f32(ql1)), fmax(abs_f32(ql2), abs_f32(ql3))))
                            lsc_hi, linv_hi = _fp8_pow2_scale(lmax)
                            lh_u, lh0, lh1, lh2, lh3 = f32x4_to_e4m3x4_and_f32x4(
                                ql0 * linv_hi, ql1 * linv_hi, ql2 * linv_hi, ql3 * linv_hi
                            )
                            r0 = ql0 - lh0 * lsc_hi; r1 = ql1 - lh1 * lsc_hi
                            r2 = ql2 - lh2 * lsc_hi; r3 = ql3 - lh3 * lsc_hi
                            rmax = _warp_max_f32(fmax(fmax(abs_f32(r0), abs_f32(r1)), fmax(abs_f32(r2), abs_f32(r3))))
                            lsc_lo, linv_lo = _fp8_pow2_scale(rmax)
                            ll_u, ll0, ll1, ll2, ll3 = f32x4_to_e4m3x4_and_f32x4(
                                r0 * linv_lo, r1 * linv_lo, r2 * linv_lo, r3 * linv_lo
                            )
                            er0 = r0 - ll0 * lsc_lo; er1 = r1 - ll1 * lsc_lo
                            er2 = r2 - ll2 * lsc_lo; er3 = r3 - ll3 * lsc_lo
                            quant_lin = cute.math.sqrt(cute.arch.warp_reduction_sum(
                                er0 * er0 + er1 * er1 + er2 * er2 + er3 * er3
                            ))
                            lin_norm = (
                                cute.math.sqrt(cute.arch.warp_reduction_sum(lh0 * lh0 + lh1 * lh1 + lh2 * lh2 + lh3 * lh3)) * lsc_hi
                                + cute.math.sqrt(cute.arch.warp_reduction_sum(ll0 * ll0 + ll1 * ll1 + ll2 * ll2 + ll3 * ll3)) * lsc_lo
                            )
                            if write_plan_in != Int32(0):
                                mQSv[(_operand_row_sm100(row, R + Int32(2), ncols, False), lane)] = Uint32(lh_u)
                                mQSv[(_operand_row_sm100(row, R + Int32(3), ncols, False), lane)] = Uint32(ll_u)
                                if lane == Int32(0):
                                    mWS[row * w_stride + (R + Int32(2))] = lsc_hi
                                    mWS[row * w_stride + (R + Int32(3))] = lsc_lo

                        sum_wqn = cute.arch.warp_reduction_sum(abs_f32(w_h) * qn_h)
                        sum_wtqn = cute.arch.warp_reduction_sum(abs_f32(wt_h) * qn_h)
                        if cutlass.const_expr(not self.bf16):
                            base_mass = sum_wqn + sum_wtqn + lin_norm + e_val + res_mass
                            e_base = e_val + quant_lin
                        else:
                            base_mass = sum_wqn + sum_wtqn + e_val
                            e_base = e_val

                        # ==========================================================
                        # 7) Global negative aggregate (skipped when need_global_a=False!)
                        # ==========================================================
                        allow_g = Float32(0.0)
                        a0 = Float32(0.0); a1 = Float32(0.0); a2 = Float32(0.0); a3 = Float32(0.0)
                        agg_hi_u0 = Uint32(0); agg_hi_u1 = Uint32(0)
                        agg_lo_u0 = Uint32(0); agg_lo_u1 = Uint32(0)
                        agg_sc_hi = Float32(1.0) if cutlass.const_expr(self.bf16) else Float32(0.0)
                        agg_sc_lo = Float32(1.0) if cutlass.const_expr(self.bf16) else Float32(0.0)

                        if cutlass.const_expr(self.need_global_a):
                            m_n = neg_mask
                            while m_n != Uint32(0):
                                nh = ctz_u32(m_n); m_n = m_n & (m_n - Uint32(1))
                                aw = -cute.arch.shuffle_sync(w_h, nh)
                                if cutlass.const_expr(self.bf16):
                                    f0, f1 = _bf16x2_u32_to_f32x2(sQ[(warp_id, nh, l2)])
                                    f2, f3 = _bf16x2_u32_to_f32x2(sQ[(warp_id, nh, l2p1)])
                                else:
                                    f0, f1, f2, f3 = e4m3x4_to_f32x4(Int32(sQ[(warp_id, nh, lane)]))
                                a0 = a0 + aw * f0; a1 = a1 + aw * f1
                                a2 = a2 + aw * f2; a3 = a3 + aw * f3

                            if cutlass.const_expr(self.bf16):
                                agg_hi_u0 = Uint32(pack_bf16x2_f32(a0, a1))
                                agg_hi_u1 = Uint32(pack_bf16x2_f32(a2, a3))
                                ah0, ah1 = _bf16x2_u32_to_f32x2(agg_hi_u0)
                                ah2, ah3 = _bf16x2_u32_to_f32x2(agg_hi_u1)
                                r0 = a0 - ah0; r1 = a1 - ah1; r2 = a2 - ah2; r3 = a3 - ah3
                                agg_lo_u0 = Uint32(pack_bf16x2_f32(r0, r1))
                                agg_lo_u1 = Uint32(pack_bf16x2_f32(r2, r3))
                                al0, al1 = _bf16x2_u32_to_f32x2(agg_lo_u0)
                                al2, al3 = _bf16x2_u32_to_f32x2(agg_lo_u1)
                                er0 = r0 - al0; er1 = r1 - al1; er2 = r2 - al2; er3 = r3 - al3
                                quant_g = cute.math.sqrt(cute.arch.warp_reduction_sum(
                                    er0 * er0 + er1 * er1 + er2 * er2 + er3 * er3
                                ))
                                an_g = (
                                    cute.math.sqrt(cute.arch.warp_reduction_sum(ah0 * ah0 + ah1 * ah1 + ah2 * ah2 + ah3 * ah3))
                                    + cute.math.sqrt(cute.arch.warp_reduction_sum(al0 * al0 + al1 * al1 + al2 * al2 + al3 * al3))
                                )
                                if write_plan_in != Int32(0):
                                    mQSv[(_operand_row_sm100(row, R, ncols, True), lane)] = (
                                        Uint64(agg_hi_u0) | (Uint64(agg_hi_u1) << Uint64(32))
                                    )
                                    mQSv[(_operand_row_sm100(row, R + Int32(1), ncols, True), lane)] = (
                                        Uint64(agg_lo_u0) | (Uint64(agg_lo_u1) << Uint64(32))
                                    )
                                    if lane == Int32(0):
                                        mWS[row * w_stride + R] = Float32(1.0)
                                        mWS[row * w_stride + (R + Int32(1))] = Float32(1.0)
                            else:
                                amax = _warp_max_f32(fmax(fmax(abs_f32(a0), abs_f32(a1)), fmax(abs_f32(a2), abs_f32(a3))))
                                agg_sc_hi, ainv_hi = _fp8_pow2_scale(amax)
                                ah_u, ah0, ah1, ah2, ah3 = f32x4_to_e4m3x4_and_f32x4(
                                    a0 * ainv_hi, a1 * ainv_hi, a2 * ainv_hi, a3 * ainv_hi
                                )
                                agg_hi_u0 = Uint32(ah_u)
                                r0 = a0 - ah0 * agg_sc_hi; r1 = a1 - ah1 * agg_sc_hi
                                r2 = a2 - ah2 * agg_sc_hi; r3 = a3 - ah3 * agg_sc_hi
                                rmax = _warp_max_f32(fmax(fmax(abs_f32(r0), abs_f32(r1)), fmax(abs_f32(r2), abs_f32(r3))))
                                agg_sc_lo, ainv_lo = _fp8_pow2_scale(rmax)
                                al_u, al0, al1, al2, al3 = f32x4_to_e4m3x4_and_f32x4(
                                    r0 * ainv_lo, r1 * ainv_lo, r2 * ainv_lo, r3 * ainv_lo
                                )
                                agg_lo_u0 = Uint32(al_u)
                                er0 = r0 - al0 * agg_sc_lo; er1 = r1 - al1 * agg_sc_lo
                                er2 = r2 - al2 * agg_sc_lo; er3 = r3 - al3 * agg_sc_lo
                                quant_g = cute.math.sqrt(cute.arch.warp_reduction_sum(
                                    er0 * er0 + er1 * er1 + er2 * er2 + er3 * er3
                                ))
                                an_g = (
                                    cute.math.sqrt(cute.arch.warp_reduction_sum(ah0 * ah0 + ah1 * ah1 + ah2 * ah2 + ah3 * ah3)) * agg_sc_hi
                                    + cute.math.sqrt(cute.arch.warp_reduction_sum(al0 * al0 + al1 * al1 + al2 * al2 + al3 * al3)) * agg_sc_lo
                                )
                                if write_plan_in != Int32(0):
                                    mQSv[(_operand_row_sm100(row, R, ncols, False), lane)] = agg_hi_u0
                                    mQSv[(_operand_row_sm100(row, R + Int32(1), ncols, False), lane)] = agg_lo_u0
                                    if lane == Int32(0):
                                        mWS[row * w_stride + R] = agg_sc_hi
                                        mWS[row * w_stride + (R + Int32(1))] = agg_sc_lo

                            allow_g = (e_base + quant_g) * Float32(1.0 + 2.0**-20) + rounding * (base_mass + an_g)
                            if not (allow_g < Float32(float("inf"))):
                                allow_g = Float32(float("inf"))
                            if (write_plan_in != Int32(0)) & (lane == Int32(0)):
                                mAllow[row] = allow_g

                        # ==========================================================
                        # 8) Segment negative aggregates (constexpr use_seg ONLY!)
                        #    Bit-exact prev_m cache -> ZERO compute on matching masks!
                        # ==========================================================
                        if cutlass.const_expr(self.use_seg):
                            if nseg > Int32(0):
                                do_seg_store = (write_plan_in != Int32(0)) & (seg_write != Int32(0))
                                do_seg_est = (estimate != Int32(0)) & est_row
                                if do_seg_store | do_seg_est:
                                    tile = row >> Int32(4)
                                    r_in = row & Int32(15)

                                    if cutlass.const_expr(self.need_global_a):
                                        prev_m = neg_mask
                                        c0 = a0; c1 = a1; c2 = a2; c3 = a3
                                        cur_hu0 = agg_hi_u0; cur_hu1 = agg_hi_u1
                                        cur_lu0 = agg_lo_u0; cur_lu1 = agg_lo_u1
                                        cur_sc_hi = agg_sc_hi; cur_sc_lo = agg_sc_lo
                                        cur_allow = allow_g
                                    else:
                                        prev_m = Uint32(0)
                                        c0 = Float32(0.0); c1 = Float32(0.0); c2 = Float32(0.0); c3 = Float32(0.0)
                                        cur_hu0 = Uint32(0); cur_hu1 = Uint32(0)
                                        cur_lu0 = Uint32(0); cur_lu1 = Uint32(0)
                                        cur_sc_hi = Float32(1.0) if cutlass.const_expr(self.bf16) else Float32(2.0**-108)
                                        cur_sc_lo = Float32(1.0) if cutlass.const_expr(self.bf16) else Float32(2.0**-108)
                                        cur_allow = e_base * Float32(1.0 + 2.0**-20) + rounding * base_mass
                                        if not (cur_allow < Float32(float("inf"))):
                                            cur_allow = Float32(float("inf"))

                                    for g in cutlass.range(nseg, unroll=1):
                                        cur_m = Uint32(cute.arch.shuffle_sync(seg_m_lane, g)) & omit_neg_mask
                                        if cur_m != prev_m:
                                            diff = cur_m ^ prev_m
                                            while diff != Uint32(0):
                                                nh = ctz_u32(diff); diff = diff & (diff - Uint32(1))
                                                aw = -cute.arch.shuffle_sync(w_h, nh)
                                                if ((cur_m >> Uint32(nh)) & Uint32(1)) == Uint32(0):
                                                    aw = -aw
                                                if cutlass.const_expr(self.bf16):
                                                    f0, f1 = _bf16x2_u32_to_f32x2(sQ[(warp_id, nh, l2)])
                                                    f2, f3 = _bf16x2_u32_to_f32x2(sQ[(warp_id, nh, l2p1)])
                                                else:
                                                    f0, f1, f2, f3 = e4m3x4_to_f32x4(Int32(sQ[(warp_id, nh, lane)]))
                                                c0 = c0 + aw * f0; c1 = c1 + aw * f1
                                                c2 = c2 + aw * f2; c3 = c3 + aw * f3
                                            prev_m = cur_m

                                            if cur_m == Uint32(0):
                                                cur_hu0 = Uint32(0); cur_hu1 = Uint32(0)
                                                cur_lu0 = Uint32(0); cur_lu1 = Uint32(0)
                                                cur_sc_hi = Float32(1.0) if cutlass.const_expr(self.bf16) else Float32(2.0**-108)
                                                cur_sc_lo = Float32(1.0) if cutlass.const_expr(self.bf16) else Float32(2.0**-108)
                                                cur_allow = e_base * Float32(1.0 + 2.0**-20) + rounding * base_mass
                                            else:
                                                if cutlass.const_expr(self.bf16):
                                                    cur_hu0 = Uint32(pack_bf16x2_f32(c0, c1))
                                                    cur_hu1 = Uint32(pack_bf16x2_f32(c2, c3))
                                                    sh0, sh1 = _bf16x2_u32_to_f32x2(cur_hu0)
                                                    sh2, sh3 = _bf16x2_u32_to_f32x2(cur_hu1)
                                                    sr0 = c0 - sh0; sr1 = c1 - sh1; sr2 = c2 - sh2; sr3 = c3 - sh3
                                                    cur_lu0 = Uint32(pack_bf16x2_f32(sr0, sr1))
                                                    cur_lu1 = Uint32(pack_bf16x2_f32(sr2, sr3))
                                                    sl0, sl1 = _bf16x2_u32_to_f32x2(cur_lu0)
                                                    sl2, sl3 = _bf16x2_u32_to_f32x2(cur_lu1)
                                                    se0 = sr0 - sl0; se1 = sr1 - sl1; se2 = sr2 - sl2; se3 = sr3 - sl3
                                                    quant_s = cute.math.sqrt(cute.arch.warp_reduction_sum(
                                                        se0 * se0 + se1 * se1 + se2 * se2 + se3 * se3
                                                    ))
                                                    an_s = (
                                                        cute.math.sqrt(cute.arch.warp_reduction_sum(sh0 * sh0 + sh1 * sh1 + sh2 * sh2 + sh3 * sh3))
                                                        + cute.math.sqrt(cute.arch.warp_reduction_sum(sl0 * sl0 + sl1 * sl1 + sl2 * sl2 + sl3 * sl3))
                                                    )
                                                    cur_sc_hi = Float32(1.0); cur_sc_lo = Float32(1.0)
                                                else:
                                                    smx = _warp_max_f32(fmax(fmax(abs_f32(c0), abs_f32(c1)), fmax(abs_f32(c2), abs_f32(c3))))
                                                    cur_sc_hi, sinv_hi = _fp8_pow2_scale(smx)
                                                    shu, sh0, sh1, sh2, sh3 = f32x4_to_e4m3x4_and_f32x4(
                                                        c0 * sinv_hi, c1 * sinv_hi, c2 * sinv_hi, c3 * sinv_hi
                                                    )
                                                    cur_hu0 = Uint32(shu)
                                                    sr0 = c0 - sh0 * cur_sc_hi; sr1 = c1 - sh1 * cur_sc_hi
                                                    sr2 = c2 - sh2 * cur_sc_hi; sr3 = c3 - sh3 * cur_sc_hi
                                                    srmx = _warp_max_f32(fmax(fmax(abs_f32(sr0), abs_f32(sr1)), fmax(abs_f32(sr2), abs_f32(sr3))))
                                                    cur_sc_lo, sinv_lo = _fp8_pow2_scale(srmx)
                                                    slu, sl0, sl1, sl2, sl3 = f32x4_to_e4m3x4_and_f32x4(
                                                        sr0 * sinv_lo, sr1 * sinv_lo, sr2 * sinv_lo, sr3 * sinv_lo
                                                    )
                                                    cur_lu0 = Uint32(slu)
                                                    se0 = sr0 - sl0 * cur_sc_lo; se1 = sr1 - sl1 * cur_sc_lo
                                                    se2 = sr2 - sl2 * cur_sc_lo; se3 = sr3 - sl3 * cur_sc_lo
                                                    quant_s = cute.math.sqrt(cute.arch.warp_reduction_sum(
                                                        se0 * se0 + se1 * se1 + se2 * se2 + se3 * se3
                                                    ))
                                                    an_s = (
                                                        cute.math.sqrt(cute.arch.warp_reduction_sum(sh0 * sh0 + sh1 * sh1 + sh2 * sh2 + sh3 * sh3)) * cur_sc_hi
                                                        + cute.math.sqrt(cute.arch.warp_reduction_sum(sl0 * sl0 + sl1 * sl1 + sl2 * sl2 + sl3 * sl3)) * cur_sc_lo
                                                    )
                                                cur_allow = (e_base + quant_s) * Float32(1.0 + 2.0**-20) + rounding * (base_mass + an_s)
                                            if not (cur_allow < Float32(float("inf"))):
                                                cur_allow = Float32(float("inf"))

                                        if cutlass.const_expr(self.need_estimate):
                                            if lane == Int32(0):
                                                sAllowSeg[(warp_id, g)] = cur_allow

                                        if do_seg_store:
                                            qr0 = (tile * nseg + g) * Int32(32) + r_in * Int32(2)
                                            if cutlass.const_expr(self.bf16):
                                                mQSegv[(qr0, lane)] = Uint64(cur_hu0) | (Uint64(cur_hu1) << Uint64(32))
                                                mQSegv[(qr0 + Int32(1), lane)] = Uint64(cur_lu0) | (Uint64(cur_lu1) << Uint64(32))
                                            else:
                                                mQSegv[(qr0, lane)] = cur_hu0
                                                mQSegv[(qr0 + Int32(1), lane)] = cur_lu0
                                            if lane == Int32(0):
                                                m_base = ((tile * nseg + g) * Int32(8) + (r_in >> Int32(1))) * Int32(8) + (r_in & Int32(1))
                                                if cutlass.const_expr(not self.bf16):
                                                    mMetaSeg[m_base + Int32(0)] = cur_sc_hi
                                                    mMetaSeg[m_base + Int32(2)] = cur_sc_lo
                                                mMetaSeg[m_base + Int32(4)] = cur_allow

                        # ==========================================================
                        # 9) 256-key survival estimate directly from sGram = Q @ K_s^T!
                        #    Zero extra SMEM, zero extra dot loops, exact Triton parity!
                        # ==========================================================
                        if cutlass.const_expr(self.need_estimate):
                            if (sample_step == Int32(1)) & est_row:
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
                                pos_res_mask = kept_mask | omit_pos_mask

                                for ch in cutlass.range(8, unroll=1):
                                    s_off = ch * Int32(32)
                                    self._warp_est_mma_chunk(sQ, sKS, sGram, warp_id, s_off, gid, tid)

                                    s_cur = s_off + lane
                                    col_s = sCols[s_cur]
                                    inw = (col_s >= ks_r) & (col_s < ke_r)
                                    ksc = sKSc[s_cur]
                                    kn = sKNs[s_cur]

                                    pos_red = Float32(0.0)
                                    m_k = kept_mask
                                    while m_k != Uint32(0):
                                        h = ctz_u32(m_k); m_k = m_k & (m_k - Uint32(1))
                                        wt_k = cute.arch.shuffle_sync(wt_h, h)
                                        pos_red = pos_red + wt_k * fmax(sGram[(warp_id, h, lane)], Float32(0.0))
                                    if cutlass.const_expr(not self.bf16):
                                        if omit_pos_mask != Uint32(0):
                                            m_r = pos_res_mask
                                            while m_r != Uint32(0):
                                                h = ctz_u32(m_r); m_r = m_r & (m_r - Uint32(1))
                                                rw_k = cute.arch.shuffle_sync(res_w_h, h)
                                                pos_red = pos_red + rw_k * sGram[(warp_id, h, lane)]

                                    neg_red = Float32(0.0)
                                    m_n = neg_mask
                                    while m_n != Uint32(0):
                                        h = ctz_u32(m_n); m_n = m_n & (m_n - Uint32(1))
                                        aw = -cute.arch.shuffle_sync(w_h, h)
                                        neg_red = neg_red + aw * sGram[(warp_id, h, lane)]

                                    reduced = pos_red - fmax(neg_red, Float32(0.0))
                                    bound = ksc * reduced + allow_g * kn
                                    pass_g = inw & (not (bound <= gate_v))
                                    win_w = Int32(cute.arch.vote_ballot_sync(inw))
                                    pass_w = Int32(cute.arch.vote_ballot_sync(pass_g))
                                    if lane == Int32(0):
                                        mEst[(est_slot, ch)] = win_w
                                        mEst[(est_slot, Int32(8) + ch)] = pass_w

                                    if cutlass.const_expr(self.use_seg):
                                        if nseg > Int32(0):
                                            g_cur = s_cur // per_seg
                                            sm_g = Uint32(cute.arch.shuffle_sync(seg_m_lane, g_cur)) & omit_neg_mask
                                            neg_s = Float32(0.0)
                                            m_on = omit_neg_mask
                                            while m_on != Uint32(0):
                                                h = ctz_u32(m_on); m_on = m_on & (m_on - Uint32(1))
                                                aw = -cute.arch.shuffle_sync(w_h, h)
                                                if ((sm_g >> Uint32(h)) & Uint32(1)) != Uint32(0):
                                                    neg_s = neg_s + aw * sGram[(warp_id, h, lane)]
                                            bound_s = ksc * (pos_red - fmax(neg_s, Float32(0.0))) + sAllowSeg[(warp_id, g_cur)] * kn
                                            pass_seg = inw & (not (bound_s <= gate_v))
                                            pass_sw = Int32(cute.arch.vote_ballot_sync(pass_seg))
                                            if lane == Int32(0):
                                                mEstSeg[(est_slot, ch)] = win_w
                                                mEstSeg[(est_slot, Int32(8) + ch)] = pass_sw

                pid = pid + pid_step

    @cute.jit
    def _warp_self_gram(self, sQ: cute.Tensor, sGram: cute.Tensor, warp_id: Int32, gid: Int32, tid: Int32):
        for m_tile in cutlass.range(2, unroll=1):
            m0 = m_tile * Int32(16) + gid
            m1 = m0 + Int32(8)
            for n_pair in cutlass.range(2, unroll=1):
                n_base = n_pair * Int32(16)
                d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
                d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
                if cutlass.const_expr(self.bf16):
                    for ks in cutlass.range(8, unroll=2):
                        k0 = ks * Int32(8) + tid; k4 = k0 + Int32(4)
                        a0 = Int32(sQ[(warp_id, m0, k0)]); a1 = Int32(sQ[(warp_id, m1, k0)])
                        a2 = Int32(sQ[(warp_id, m0, k4)]); a3 = Int32(sQ[(warp_id, m1, k4)])
                        b0 = Int32(sQ[(warp_id, n_base + gid, k0)]); b1 = Int32(sQ[(warp_id, n_base + gid, k4)])
                        d00, d01, d02, d03 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
                        b0 = Int32(sQ[(warp_id, n_base + Int32(8) + gid, k0)]); b1 = Int32(sQ[(warp_id, n_base + Int32(8) + gid, k4)])
                        d10, d11, d12, d13 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
                else:
                    for ks in cutlass.range(4, unroll=1):
                        k0 = ks * Int32(8) + tid; k4 = k0 + Int32(4)
                        a0 = Int32(sQ[(warp_id, m0, k0)]); a1 = Int32(sQ[(warp_id, m1, k0)])
                        a2 = Int32(sQ[(warp_id, m0, k4)]); a3 = Int32(sQ[(warp_id, m1, k4)])
                        b0 = Int32(sQ[(warp_id, n_base + gid, k0)]); b1 = Int32(sQ[(warp_id, n_base + gid, k4)])
                        d00, d01, d02, d03 = mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
                        b0 = Int32(sQ[(warp_id, n_base + Int32(8) + gid, k0)]); b1 = Int32(sQ[(warp_id, n_base + Int32(8) + gid, k4)])
                        d10, d11, d12, d13 = mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
                c0 = n_base + tid * Int32(2)
                sGram[(warp_id, m0, c0)] = d00; sGram[(warp_id, m0, c0 + Int32(1))] = d01
                sGram[(warp_id, m1, c0)] = d02; sGram[(warp_id, m1, c0 + Int32(1))] = d03
                sGram[(warp_id, m0, c0 + Int32(8))] = d10; sGram[(warp_id, m0, c0 + Int32(9))] = d11
                sGram[(warp_id, m1, c0 + Int32(8))] = d12; sGram[(warp_id, m1, c0 + Int32(9))] = d13

    @cute.jit
    def _warp_est_mma_chunk(
        self, sQ: cute.Tensor, sKS: cute.Tensor, sGram: cute.Tensor, warp_id: Int32, s_off: Int32, gid: Int32, tid: Int32
    ):
        for m_tile in cutlass.range(2, unroll=1):
            m0 = m_tile * Int32(16) + gid
            m1 = m0 + Int32(8)
            for n_pair in cutlass.range(2, unroll=1):
                n_base = n_pair * Int32(16)
                d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
                d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
                if cutlass.const_expr(self.bf16):
                    for ks in cutlass.range(8, unroll=2):
                        k0 = ks * Int32(8) + tid; k4 = k0 + Int32(4)
                        a0 = Int32(sQ[(warp_id, m0, k0)]); a1 = Int32(sQ[(warp_id, m1, k0)])
                        a2 = Int32(sQ[(warp_id, m0, k4)]); a3 = Int32(sQ[(warp_id, m1, k4)])
                        b0 = Int32(sKS[(s_off + n_base + gid, k0)]); b1 = Int32(sKS[(s_off + n_base + gid, k4)])
                        d00, d01, d02, d03 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
                        b0 = Int32(sKS[(s_off + n_base + Int32(8) + gid, k0)]); b1 = Int32(sKS[(s_off + n_base + Int32(8) + gid, k4)])
                        d10, d11, d12, d13 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
                else:
                    for ks in cutlass.range(4, unroll=1):
                        k0 = ks * Int32(8) + tid; k4 = k0 + Int32(4)
                        a0 = Int32(sQ[(warp_id, m0, k0)]); a1 = Int32(sQ[(warp_id, m1, k0)])
                        a2 = Int32(sQ[(warp_id, m0, k4)]); a3 = Int32(sQ[(warp_id, m1, k4)])
                        b0 = Int32(sKS[(s_off + n_base + gid, k0)]); b1 = Int32(sKS[(s_off + n_base + gid, k4)])
                        d00, d01, d02, d03 = mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
                        b0 = Int32(sKS[(s_off + n_base + Int32(8) + gid, k0)]); b1 = Int32(sKS[(s_off + n_base + Int32(8) + gid, k4)])
                        d10, d11, d12, d13 = mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
                c0 = n_base + tid * Int32(2)
                sGram[(warp_id, m0, c0)] = d00; sGram[(warp_id, m0, c0 + Int32(1))] = d01
                sGram[(warp_id, m1, c0)] = d02; sGram[(warp_id, m1, c0 + Int32(1))] = d03
                sGram[(warp_id, m0, c0 + Int32(8))] = d10; sGram[(warp_id, m0, c0 + Int32(9))] = d11
                sGram[(warp_id, m1, c0 + Int32(8))] = d12; sGram[(warp_id, m1, c0 + Int32(9))] = d13

    @cute.jit
    def _warp_act_mma_chunk(
        self, sQ: cute.Tensor, sKS: cute.Tensor, sActCnt: cute.Tensor,
        warp_id: Int32, s_off: Int32, inw_mask: Uint32, gid: Int32, tid: Int32,
    ):
        for m_tile in cutlass.range(2, unroll=1):
            m0 = m_tile * Int32(16) + gid
            m1 = m0 + Int32(8)
            cnt0 = Int32(0)
            cnt1 = Int32(0)
            for n_pair in cutlass.range(2, unroll=1):
                n_base = n_pair * Int32(16)
                d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
                d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
                if cutlass.const_expr(self.bf16):
                    for ks in cutlass.range(8, unroll=2):
                        k0 = ks * Int32(8) + tid; k4 = k0 + Int32(4)
                        a0 = Int32(sQ[(warp_id, m0, k0)]); a1 = Int32(sQ[(warp_id, m1, k0)])
                        a2 = Int32(sQ[(warp_id, m0, k4)]); a3 = Int32(sQ[(warp_id, m1, k4)])
                        b0 = Int32(sKS[(s_off + n_base + gid, k0)]); b1 = Int32(sKS[(s_off + n_base + gid, k4)])
                        d00, d01, d02, d03 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
                        b0 = Int32(sKS[(s_off + n_base + Int32(8) + gid, k0)]); b1 = Int32(sKS[(s_off + n_base + Int32(8) + gid, k4)])
                        d10, d11, d12, d13 = mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
                else:
                    for ks in cutlass.range(4, unroll=1):
                        k0 = ks * Int32(8) + tid; k4 = k0 + Int32(4)
                        a0 = Int32(sQ[(warp_id, m0, k0)]); a1 = Int32(sQ[(warp_id, m1, k0)])
                        a2 = Int32(sQ[(warp_id, m0, k4)]); a3 = Int32(sQ[(warp_id, m1, k4)])
                        b0 = Int32(sKS[(s_off + n_base + gid, k0)]); b1 = Int32(sKS[(s_off + n_base + gid, k4)])
                        d00, d01, d02, d03 = mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
                        b0 = Int32(sKS[(s_off + n_base + Int32(8) + gid, k0)]); b1 = Int32(sKS[(s_off + n_base + Int32(8) + gid, k4)])
                        d10, d11, d12, d13 = mma_m16n8k32_e4m3(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)

                b0_bit = n_base + tid * Int32(2)
                b1_bit = b0_bit + Int32(1)
                b2_bit = b0_bit + Int32(8)
                b3_bit = b0_bit + Int32(9)
                iv0 = ((inw_mask >> Uint32(b0_bit)) & Uint32(1)) != Uint32(0)
                iv1 = ((inw_mask >> Uint32(b1_bit)) & Uint32(1)) != Uint32(0)
                iv2 = ((inw_mask >> Uint32(b2_bit)) & Uint32(1)) != Uint32(0)
                iv3 = ((inw_mask >> Uint32(b3_bit)) & Uint32(1)) != Uint32(0)
                if iv0 & (d00 > Float32(0.0)):
                    cnt0 = cnt0 + Int32(1)
                if iv1 & (d01 > Float32(0.0)):
                    cnt0 = cnt0 + Int32(1)
                if iv2 & (d10 > Float32(0.0)):
                    cnt0 = cnt0 + Int32(1)
                if iv3 & (d11 > Float32(0.0)):
                    cnt0 = cnt0 + Int32(1)
                if iv0 & (d02 > Float32(0.0)):
                    cnt1 = cnt1 + Int32(1)
                if iv1 & (d03 > Float32(0.0)):
                    cnt1 = cnt1 + Int32(1)
                if iv2 & (d12 > Float32(0.0)):
                    cnt1 = cnt1 + Int32(1)
                if iv3 & (d13 > Float32(0.0)):
                    cnt1 = cnt1 + Int32(1)

            cnt0 = cnt0 + _shfl_bfly_i32(cnt0, Int32(1))
            cnt0 = cnt0 + _shfl_bfly_i32(cnt0, Int32(2))
            cnt1 = cnt1 + _shfl_bfly_i32(cnt1, Int32(1))
            cnt1 = cnt1 + _shfl_bfly_i32(cnt1, Int32(2))
            if tid == Int32(0):
                sActCnt[(warp_id, m0)] = sActCnt[(warp_id, m0)] + cnt0
                sActCnt[(warp_id, m1)] = sActCnt[(warp_id, m1)] + cnt1
