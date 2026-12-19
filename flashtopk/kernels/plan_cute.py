# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""CuTe DSL kernels for SM100/B200 planning & basis computation (`BasisCov64` + `BasisStiefel64`).

All kernels in this module are flag-gated on device memory (`mFlag[0] != 0`) so CUDA Graphs and
full-scan (`flag==0`) paths skip work in ~0.015 ms without host sync.

Structural & B200 verified configuration (SM 10.0, 148 SMs; cuobjdump + cuOccupancyMaxActiveBlocksPerMultiprocessor
+ 30-sample symmetric mirrored ABBA on calibration layer call15 across 32K x 1M, 32K x 512K, 8K x 512K):
  - Launch geometry: `BasisCov64` tiles the 128x128 symmetric covariances `Sq` and `Sk` into 36 upper-triangular
    16x16 tiles x 2 matrices = 72 tiles, replicated across `COV_SPLIT_K` K-slices for `grid = (72 * COV_SPLIT_K, 1, 1)`
    with `block = [64, 1, 1]` (2 warps/CTA). At deployed `COV_SPLIT_K = 8`, `BasisCov64` launches 576 CTAs (3.89x SMs)
    into a per-call / per-Graph `2 x [8, 128, 128]` FP32 buffer (1,048,576 B = 1,024 KiB; no process-global writable
    cache), followed by `BasisStiefel64` in 1 CTA (`block = [256, 1, 1]`) reducing the 8 partials and running 2 outer
    x 2 inner TF32/FP32 Stiefel QR + Cholesky + BF16 hi/lo split.
  - Deployed `COV_SPLIT_K = 8` CUBIN resources (cuobjdump HW-reserved SHARED:1024 B + SmemAllocator dynamic SMEM):
      * `BasisCov64`     (block=64 ): REG=54, dyn SMEM=8,704 B (8.50 KiB), STACK:0 LOCAL:0 LDL:0 STL:0 -> 18 CTAs/SM (36 warps/SM, reg-bound).
      * `BasisStiefel64` (block=256): REG=94, dyn SMEM=214,816 B (209.78 KiB), STACK:0 LOCAL:0 LDL:0 STL:0 -> 1 CTA/SM (8 warps/SM, SMEM-bound).
  - B200 staged ablation of `COV_SPLIT_K in {1, 2, 4, 8, 16, 32}` (32K x 1M call15; 32K x 512K & 8K x 512K within +/-0.002 ms):
      * SK= 1 (  72 CTAs,  128 KiB): Cov 0.9328 + Stf 0.2080 = 1.1409 ms (+201.2% vs SK=8; half of 148 SMs idle)
      * SK= 2 ( 144 CTAs,  256 KiB): Cov 0.4743 + Stf 0.2079 = 0.6820 ms ( +80.1% vs SK=8; 0.97 CTA/SM)
      * SK= 4 ( 288 CTAs,  512 KiB): Cov 0.2447 + Stf 0.2180 = 0.4625 ms ( +22.1% vs SK=8; 1.95 CTAs/SM)
      * SK= 8 ( 576 CTAs, 1024 KiB): Cov 0.1424 + Stf 0.2365 = 0.3788 ms (prod back-to-back 0.3738 ms, skip 0.0151 ms; vs PyTorch 0.5829 ms)
      * SK=16 (1152 CTAs, 2048 KiB): Cov 0.0800 + Stf 0.2734 = 0.3536 ms (  -6.6% / -0.025 ms vs SK=8, at 2x scratch = +1 MiB/call)
      * SK=32 (2304 CTAs, 4096 KiB): Cov 0.0481 + Stf 0.3615 = 0.4094 ms (  +8.1% slower; 1-CTA reduction outweighs Cov gain)
    `COV_SPLIT_K = 8` sits at the latency-vs-workspace knee: SK=1->8 saves 0.762 ms for +896 KiB, whereas SK=8->16
    saves only 0.025 ms (<0.05% of a 50–100 ms K=64 call) while doubling per-call/per-Graph scratch to 2 MiB, and
    SK=32 regresses. Accuracy at SK=8: ||R^T R - I||_max <= 1.01e-6, ||R - (R_hi+R_lo)||_max <= 3.76e-6.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from .common import abs_f32, fmax


COV_SPLIT_K = 8  # K-split count for BasisCov64 partial covariance buffers (2 x [8, 128, 128] FP32 = 1 MiB per call)


@dsl_user_op
def cvt_tf32(x, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "cvt.rna.tf32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_bf16x2_f32(a, b, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    res = llvm.inline_asm(
        st,
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    st = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    res = llvm.inline_asm(
        st,
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(Float32.mlir_type, res, [i], loc=loc, ip=ip)) for i in range(4))


class BasisCov64:
    """Flag-gated covariance builder for K=64 Stiefel basis computation.

    Computes 8-way split-K partial sums for:
      Sq = X^T X  where X = (Q[::step_q] * |W[::step_q]|).reshape(-1, 128)
      Sk = K^T K  where K = KV[::step_k]

    Grid: 576 CTAs (36 upper-triangular 16x16 tiles x 2 matrices x 8 split-K),
    64 threads (2 warps) per CTA, 2x2 bank-conflict-free register tile, exact FP32,
    8,704 B (8.50 KiB) dyn SMEM, REG=54, 18 CTAs/SM, 0 spills, zero atomics, zero zero-init.
    """

    @cute.jit
    def __call__(
        self,
        q: cute.Tensor,         # [num_q, 32, 128] bf16
        weights: cute.Tensor,   # [num_q, 32] f32
        kv: cute.Tensor,        # [seq_len_kv, 128] bf16
        sq_part: cute.Tensor,   # [8, 128, 128] f32
        sk_part: cute.Tensor,   # [8, 128, 128] f32
        flag: cute.Tensor,      # [1] i32
        num_q: Int32,
        seq_len_kv: Int32,
        step_q: Int32,
        step_k: Int32,
        gated: Int32,
        stream,
    ):
        self.kernel(
            q, weights, kv, sq_part, sk_part, flag,
            num_q, seq_len_kv, step_q, step_k, gated,
        ).launch(grid=(36 * 2 * COV_SPLIT_K, 1, 1), block=[64, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mW: cute.Tensor,
        mKV: cute.Tensor,
        mSqPart: cute.Tensor,
        mSkPart: cute.Tensor,
        mFlag: cute.Tensor,
        num_q: Int32,
        seq_len_kv: Int32,
        step_q: Int32,
        step_k: Int32,
        gated: Int32,
    ):
        active = (gated == Int32(0)) | (mFlag[0] != Int32(0))
        if active:
            tidx, _, _ = cute.arch.thread_idx()
            bid, _, _ = cute.arch.block_idx()

            sk_id = bid // Int32(72)
            rem72 = bid - sk_id * Int32(72)
            is_k = rem72 >= Int32(36)
            tile_id = rem72 - Int32(36) if is_k else rem72

            bi = Int32(0)
            rem = tile_id
            done = Int32(0)
            for row_i in cutlass.range_constexpr(8):
                cnt = Int32(8 - row_i)
                if (done == Int32(0)) & (rem >= cnt):
                    rem = rem - cnt
                    bi = Int32(row_i + 1)
                else:
                    done = Int32(1)
            bj = bi + rem
            same_tile = bi == bj

            smem = utils.SmemAllocator()
            sA = smem.allocate_tensor(Float32, cute.make_layout((64, 16), stride=(17, 1)), byte_alignment=128)
            sB = smem.allocate_tensor(Float32, cute.make_layout((64, 16), stride=(17, 1)), byte_alignment=128)

            load_r = tidx >> Int32(4)   # 0..3
            load_c = tidx & Int32(15)   # 0..15
            col_i = bi * Int32(16) + load_c
            col_j = bj * Int32(16) + load_c

            ti0 = tidx >> Int32(3)      # 0..7
            tj0 = tidx & Int32(7)       # 0..7
            ti1 = ti0 + Int32(8)
            tj1 = tj0 + Int32(8)

            acc00 = Float32(0.0); acc01 = Float32(0.0)
            acc10 = Float32(0.0); acc11 = Float32(0.0)

            if not is_k:
                n_rows = (num_q + step_q - Int32(1)) // step_q
                n_batches = (n_rows + Int32(1)) // Int32(2)
                b_per = (n_batches + Int32(COV_SPLIT_K - 1)) // Int32(COV_SPLIT_K)
                b_start = sk_id * b_per
                b_end = b_start + b_per
                if b_end > n_batches:
                    b_end = n_batches

                for b in cutlass.range(b_start, b_end, unroll=1):
                    r0 = b * Int32(2)
                    for u in cutlass.range_constexpr(16):
                        k_local = u * Int32(4) + load_r
                        r_samp = r0 + (k_local >> Int32(5))
                        h = k_local & Int32(31)
                        va = Float32(0.0)
                        vb = Float32(0.0)
                        if r_samp < n_rows:
                            row = r_samp * step_q
                            w_abs = abs_f32(mW[(row, h)])
                            va = Float32(mQ[(row, h, col_i)]) * w_abs
                            vb = va if same_tile else (Float32(mQ[(row, h, col_j)]) * w_abs)
                        sA[(k_local, load_c)] = va
                        sB[(k_local, load_c)] = vb
                    cute.arch.barrier()
                    for k in cutlass.range(64, unroll=8):
                        a0 = sA[(k, ti0)]; a1 = sA[(k, ti1)]
                        b0 = sB[(k, tj0)]; b1 = sB[(k, tj1)]
                        acc00 = acc00 + a0 * b0; acc01 = acc01 + a0 * b1
                        acc10 = acc10 + a1 * b0; acc11 = acc11 + a1 * b1
                    cute.arch.barrier()

                oi0 = bi * Int32(16) + ti0; oi1 = bi * Int32(16) + ti1
                oj0 = bj * Int32(16) + tj0; oj1 = bj * Int32(16) + tj1
                mSqPart[(sk_id, oi0, oj0)] = acc00; mSqPart[(sk_id, oi0, oj1)] = acc01
                mSqPart[(sk_id, oi1, oj0)] = acc10; mSqPart[(sk_id, oi1, oj1)] = acc11
                if not same_tile:
                    mSqPart[(sk_id, oj0, oi0)] = acc00; mSqPart[(sk_id, oj1, oi0)] = acc01
                    mSqPart[(sk_id, oj0, oi1)] = acc10; mSqPart[(sk_id, oj1, oi1)] = acc11
            else:
                n_keys = (seq_len_kv + step_k - Int32(1)) // step_k
                n_batches = (n_keys + Int32(63)) // Int32(64)
                b_per = (n_batches + Int32(COV_SPLIT_K - 1)) // Int32(COV_SPLIT_K)
                b_start = sk_id * b_per
                b_end = b_start + b_per
                if b_end > n_batches:
                    b_end = n_batches

                for b in cutlass.range(b_start, b_end, unroll=1):
                    k0 = b * Int32(64)
                    for u in cutlass.range_constexpr(16):
                        k_local = u * Int32(4) + load_r
                        k_samp = k0 + k_local
                        va = Float32(0.0)
                        vb = Float32(0.0)
                        if k_samp < n_keys:
                            key_idx = k_samp * step_k
                            va = Float32(mKV[(key_idx, col_i)])
                            vb = va if same_tile else Float32(mKV[(key_idx, col_j)])
                        sA[(k_local, load_c)] = va
                        sB[(k_local, load_c)] = vb
                    cute.arch.barrier()
                    for k in cutlass.range(64, unroll=8):
                        a0 = sA[(k, ti0)]; a1 = sA[(k, ti1)]
                        b0 = sB[(k, tj0)]; b1 = sB[(k, tj1)]
                        acc00 = acc00 + a0 * b0; acc01 = acc01 + a0 * b1
                        acc10 = acc10 + a1 * b0; acc11 = acc11 + a1 * b1
                    cute.arch.barrier()

                oi0 = bi * Int32(16) + ti0; oi1 = bi * Int32(16) + ti1
                oj0 = bj * Int32(16) + tj0; oj1 = bj * Int32(16) + tj1
                mSkPart[(sk_id, oi0, oj0)] = acc00; mSkPart[(sk_id, oi0, oj1)] = acc01
                mSkPart[(sk_id, oi1, oj0)] = acc10; mSkPart[(sk_id, oi1, oj1)] = acc11
                if not same_tile:
                    mSkPart[(sk_id, oj0, oi0)] = acc00; mSkPart[(sk_id, oj1, oi0)] = acc01
                    mSkPart[(sk_id, oj0, oi1)] = acc10; mSkPart[(sk_id, oj1, oi1)] = acc11


class BasisStiefel64:
    """Fused 1-CTA (256 threads = 8 warps) flag-gated Joint Q+K Stiefel top-64 subspace iteration.

    Matches plan.py compute_basis_64 algorithm exactly:
      - Outer 0: s_q = tr_q, s_k = 0.5 * tr_k, M = (Sq/s_q + Sk/s_k) / tr(...)
      - 2 inner Stiefel iterations with TF32 Tensor Core MMA + panel-8 parallel Cholesky + 8-row blocked solve
      - Single trace update after outer 0: s_q = max(tr_q - tr(R Sq R^T), 1e-6*tr_q), etc.
      - Outer 1: 2 inner Stiefel iterations + final exact FP32 Gram & Cholesky re-orthonormalization
      - Transpose + BF16 hi/lo split directly to GMEM.
    """

    @cute.jit
    def __call__(
        self,
        sq_part: cute.Tensor, # [8, 128, 128] f32
        sk_part: cute.Tensor, # [8, 128, 128] f32
        omega_t: cute.Tensor, # [64, 128] f32
        r_out: cute.Tensor,   # [128, 64] f32
        r_hi: cute.Tensor,    # [128, 64] bf16
        r_lo: cute.Tensor,    # [128, 64] bf16
        flag: cute.Tensor,    # [1] i32
        gated: Int32,
        stream,
    ):
        self.kernel(
            sq_part, sk_part, omega_t, r_out, r_hi, r_lo, flag, gated,
        ).launch(grid=(1, 1, 1), block=[256, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mSqPart: cute.Tensor,
        mSkPart: cute.Tensor,
        mOmegaT: cute.Tensor,
        mROut: cute.Tensor,
        mRHi: cute.Tensor,
        mRLo: cute.Tensor,
        mFlag: cute.Tensor,
        gated: Int32,
    ):
        active = (gated == Int32(0)) | (mFlag[0] != Int32(0))
        if active:
            tidx, _, _ = cute.arch.thread_idx()
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)

            smem = utils.SmemAllocator()
            sSq = smem.allocate_tensor(Float32, cute.make_layout((128, 128), stride=(129, 1)), byte_alignment=128)
            sSk = smem.allocate_tensor(Float32, cute.make_layout((128, 128), stride=(129, 1)), byte_alignment=128)
            sR  = smem.allocate_tensor(Float32, cute.make_layout((64, 128), stride=(129, 1)), byte_alignment=128)
            sY  = smem.allocate_tensor(Float32, cute.make_layout((64, 128), stride=(129, 1)), byte_alignment=128)
            sL  = smem.allocate_tensor(Float32, cute.make_layout((64, 64), stride=(65, 1)), byte_alignment=128)
            sRed = smem.allocate_tensor(Float32, cute.make_layout((8,), stride=(1,)), byte_alignment=128)

            # 1) Reduce 8 split-K partials of Sq and Sk into SMEM, and load OmegaT -> sR.
            for step in cutlass.range_constexpr(64):
                idx = step * Int32(256) + tidx
                r = idx >> Int32(7)
                c = idx & Int32(127)
                vq = Float32(0.0)
                vk = Float32(0.0)
                for sp in cutlass.range_constexpr(COV_SPLIT_K):
                    vq = vq + mSqPart[(Int32(sp), r, c)]
                    vk = vk + mSkPart[(Int32(sp), r, c)]
                sSq[(r, c)] = vq
                sSk[(r, c)] = vk
            for step in cutlass.range_constexpr(32):
                idx = step * Int32(256) + tidx
                r = idx >> Int32(7)
                c = idx & Int32(127)
                sR[(r, c)] = mOmegaT[(r, c)]
            cute.arch.barrier()

            # 2) Compute tr_sq = max(tr(Sq), 1e-30), tr_sk = max(tr(Sk), 1e-30).
            tr_q_acc = Float32(0.0)
            tr_k_acc = Float32(0.0)
            if tidx < Int32(128):
                tr_q_acc = sSq[(tidx, tidx)]
                tr_k_acc = sSk[(tidx, tidx)]
            tr_q_w = cute.arch.warp_reduction_sum(tr_q_acc)
            tr_k_w = cute.arch.warp_reduction_sum(tr_k_acc)
            if lane_id == Int32(0):
                if warp_id < Int32(4):
                    sRed[warp_id] = tr_q_w
                    sRed[warp_id + Int32(4)] = tr_k_w
            cute.arch.barrier()
            tr_sq = fmax(sRed[Int32(0)] + sRed[Int32(1)] + sRed[Int32(2)] + sRed[Int32(3)], Float32(1e-30))
            tr_sk = fmax(sRed[Int32(4)] + sRed[Int32(5)] + sRed[Int32(6)] + sRed[Int32(7)], Float32(1e-30))
            cute.arch.barrier()

            # 3) Outer 0: s_q = tr_sq, s_k = 0.5 * tr_sk; M = (Sq/s_q + Sk/s_k) / tr(M)
            # Notice tr(Sq/s_q + Sk/s_k) = tr_sq/s_q + tr_sk/s_k!
            s_q = tr_sq
            s_k = tr_sk * Float32(0.5)
            tr_m = fmax(tr_sq / s_q + tr_sk / s_k, Float32(1e-30))
            wq = Float32(1.0) / (s_q * tr_m)
            wk = Float32(1.0) / (s_k * tr_m)

            for _inner in cutlass.range(2, unroll=1):
                self._mma_r_m_64x128(sR, sSq, sSk, sY, wq, wk, warp_id, lane_id)
                cute.arch.barrier()
                self._gram_mma_64x64(sY, sL, warp_id, lane_id)
                cute.arch.barrier()
                self._chol_and_solve(sY, sL, sR, tidx, warp_id, lane_id)
                cute.arch.barrier()

            # 4) Single trace update between outer 0 and outer 1.
            self._mma_r_s_64x128(sR, sSq, sY, warp_id, lane_id)
            cute.arch.barrier()
            q_part = Float32(0.0)
            for step in cutlass.range_constexpr(32):
                idx = step * Int32(256) + tidx
                r = idx >> Int32(7); c = idx & Int32(127)
                q_part = q_part + sY[(r, c)] * sR[(r, c)]
            qw = cute.arch.warp_reduction_sum(q_part)
            if lane_id == Int32(0):
                sRed[warp_id] = qw
            cute.arch.barrier()
            tr_q_kept = (
                sRed[Int32(0)] + sRed[Int32(1)] + sRed[Int32(2)] + sRed[Int32(3)]
                + sRed[Int32(4)] + sRed[Int32(5)] + sRed[Int32(6)] + sRed[Int32(7)]
            )
            cute.arch.barrier()

            self._mma_r_s_64x128(sR, sSk, sY, warp_id, lane_id)
            cute.arch.barrier()
            k_part = Float32(0.0)
            for step in cutlass.range_constexpr(32):
                idx = step * Int32(256) + tidx
                r = idx >> Int32(7); c = idx & Int32(127)
                k_part = k_part + sY[(r, c)] * sR[(r, c)]
            kw = cute.arch.warp_reduction_sum(k_part)
            if lane_id == Int32(0):
                sRed[warp_id] = kw
            cute.arch.barrier()
            tr_k_kept = (
                sRed[Int32(0)] + sRed[Int32(1)] + sRed[Int32(2)] + sRed[Int32(3)]
                + sRed[Int32(4)] + sRed[Int32(5)] + sRed[Int32(6)] + sRed[Int32(7)]
            )
            cute.arch.barrier()

            s_q = fmax(tr_sq - tr_q_kept, Float32(1e-6) * tr_sq)
            s_k = fmax(tr_sk - tr_k_kept, Float32(1e-6) * tr_sk)
            tr_m = fmax(tr_sq / s_q + tr_sk / s_k, Float32(1e-30))
            wq = Float32(1.0) / (s_q * tr_m)
            wk = Float32(1.0) / (s_k * tr_m)

            # 5) Outer 1: 2 inner Stiefel iterations + final exact FP32 re-orthonormalization.
            for _inner in cutlass.range(2, unroll=1):
                self._mma_r_m_64x128(sR, sSq, sSk, sY, wq, wk, warp_id, lane_id)
                cute.arch.barrier()
                self._gram_mma_64x64(sY, sL, warp_id, lane_id)
                cute.arch.barrier()
                self._chol_and_solve(sY, sL, sR, tidx, warp_id, lane_id)
                cute.arch.barrier()

            self._gram_fp32_64x64(sR, sL, tidx)
            cute.arch.barrier()
            self._chol_and_solve(sR, sL, sY, tidx, warp_id, lane_id)
            cute.arch.barrier()

            # 6) Transpose sY [64, 128] -> R [128, 64] and split BF16 hi/lo directly to GMEM.
            for step in cutlass.range_constexpr(32):
                idx = step * Int32(256) + tidx
                d = idx >> Int32(6)
                j = idx & Int32(63)
                val = sY[(j, d)]
                hi_bf16 = cutlass.BFloat16(val)
                lo_bf16 = cutlass.BFloat16(val - Float32(hi_bf16))
                mROut[(d, j)] = val
                mRHi[(d, j)] = hi_bf16
                mRLo[(d, j)] = lo_bf16

    @cute.jit
    def _mma_r_s_64x128(
        self, sR: cute.Tensor, sS: cute.Tensor, sY: cute.Tensor, warp_id: Int32, lane_id: Int32,
    ):
        wr = (warp_id >> Int32(1)) * Int32(16)
        wc = (warp_id & Int32(1)) * Int32(64)
        gid = lane_id >> Int32(2)
        tid = lane_id & Int32(3)

        for half in cutlass.range_constexpr(2):
            c_base = wc + Int32(half * 32)
            d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
            d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
            d20 = Float32(0.0); d21 = Float32(0.0); d22 = Float32(0.0); d23 = Float32(0.0)
            d30 = Float32(0.0); d31 = Float32(0.0); d32 = Float32(0.0); d33 = Float32(0.0)
            for ks in cutlass.range(16, unroll=4):
                k0 = ks * Int32(8) + tid
                k4 = k0 + Int32(4)
                a0 = cvt_tf32(sR[(wr + gid, k0)])
                a1 = cvt_tf32(sR[(wr + gid + Int32(8), k0)])
                a2 = cvt_tf32(sR[(wr + gid, k4)])
                a3 = cvt_tf32(sR[(wr + gid + Int32(8), k4)])
                col0 = c_base + gid
                b0 = cvt_tf32(sS[(col0, k0)]); b1 = cvt_tf32(sS[(col0, k4)])
                d00, d01, d02, d03 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
                col1 = col0 + Int32(8)
                b0 = cvt_tf32(sS[(col1, k0)]); b1 = cvt_tf32(sS[(col1, k4)])
                d10, d11, d12, d13 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
                col2 = col0 + Int32(16)
                b0 = cvt_tf32(sS[(col2, k0)]); b1 = cvt_tf32(sS[(col2, k4)])
                d20, d21, d22, d23 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d20, d21, d22, d23)
                col3 = col0 + Int32(24)
                b0 = cvt_tf32(sS[(col3, k0)]); b1 = cvt_tf32(sS[(col3, k4)])
                d30, d31, d32, d33 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d30, d31, d32, d33)

            r0 = wr + gid; r1 = r0 + Int32(8)
            o0 = c_base + tid * Int32(2)
            sY[(r0, o0)] = d00; sY[(r0, o0 + Int32(1))] = d01
            sY[(r1, o0)] = d02; sY[(r1, o0 + Int32(1))] = d03
            o1 = o0 + Int32(8)
            sY[(r0, o1)] = d10; sY[(r0, o1 + Int32(1))] = d11
            sY[(r1, o1)] = d12; sY[(r1, o1 + Int32(1))] = d13
            o2 = o0 + Int32(16)
            sY[(r0, o2)] = d20; sY[(r0, o2 + Int32(1))] = d21
            sY[(r1, o2)] = d22; sY[(r1, o2 + Int32(1))] = d23
            o3 = o0 + Int32(24)
            sY[(r0, o3)] = d30; sY[(r0, o3 + Int32(1))] = d31
            sY[(r1, o3)] = d32; sY[(r1, o3 + Int32(1))] = d33

    @cute.jit
    def _mma_r_m_64x128(
        self, sR: cute.Tensor, sSq: cute.Tensor, sSk: cute.Tensor, sY: cute.Tensor,
        wq: Float32, wk: Float32, warp_id: Int32, lane_id: Int32,
    ):
        wr = (warp_id >> Int32(1)) * Int32(16)
        wc = (warp_id & Int32(1)) * Int32(64)
        gid = lane_id >> Int32(2)
        tid = lane_id & Int32(3)

        for half in cutlass.range_constexpr(2):
            c_base = wc + Int32(half * 32)
            d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
            d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
            d20 = Float32(0.0); d21 = Float32(0.0); d22 = Float32(0.0); d23 = Float32(0.0)
            d30 = Float32(0.0); d31 = Float32(0.0); d32 = Float32(0.0); d33 = Float32(0.0)
            for ks in cutlass.range(16, unroll=4):
                k0 = ks * Int32(8) + tid
                k4 = k0 + Int32(4)
                a0 = cvt_tf32(sR[(wr + gid, k0)])
                a1 = cvt_tf32(sR[(wr + gid + Int32(8), k0)])
                a2 = cvt_tf32(sR[(wr + gid, k4)])
                a3 = cvt_tf32(sR[(wr + gid + Int32(8), k4)])

                col0 = c_base + gid
                b0 = cvt_tf32(wq * sSq[(col0, k0)] + wk * sSk[(col0, k0)])
                b1 = cvt_tf32(wq * sSq[(col0, k4)] + wk * sSk[(col0, k4)])
                d00, d01, d02, d03 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)

                col1 = col0 + Int32(8)
                b0 = cvt_tf32(wq * sSq[(col1, k0)] + wk * sSk[(col1, k0)])
                b1 = cvt_tf32(wq * sSq[(col1, k4)] + wk * sSk[(col1, k4)])
                d10, d11, d12, d13 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)

                col2 = col0 + Int32(16)
                b0 = cvt_tf32(wq * sSq[(col2, k0)] + wk * sSk[(col2, k0)])
                b1 = cvt_tf32(wq * sSq[(col2, k4)] + wk * sSk[(col2, k4)])
                d20, d21, d22, d23 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d20, d21, d22, d23)

                col3 = col0 + Int32(24)
                b0 = cvt_tf32(wq * sSq[(col3, k0)] + wk * sSk[(col3, k0)])
                b1 = cvt_tf32(wq * sSq[(col3, k4)] + wk * sSk[(col3, k4)])
                d30, d31, d32, d33 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d30, d31, d32, d33)

            r0 = wr + gid; r1 = r0 + Int32(8)
            o0 = c_base + tid * Int32(2)
            sY[(r0, o0)] = d00; sY[(r0, o0 + Int32(1))] = d01
            sY[(r1, o0)] = d02; sY[(r1, o0 + Int32(1))] = d03
            o1 = o0 + Int32(8)
            sY[(r0, o1)] = d10; sY[(r0, o1 + Int32(1))] = d11
            sY[(r1, o1)] = d12; sY[(r1, o1 + Int32(1))] = d13
            o2 = o0 + Int32(16)
            sY[(r0, o2)] = d20; sY[(r0, o2 + Int32(1))] = d21
            sY[(r1, o2)] = d22; sY[(r1, o2 + Int32(1))] = d23
            o3 = o0 + Int32(24)
            sY[(r0, o3)] = d30; sY[(r0, o3 + Int32(1))] = d31
            sY[(r1, o3)] = d32; sY[(r1, o3 + Int32(1))] = d33

    @cute.jit
    def _gram_mma_64x64(self, sY: cute.Tensor, sL: cute.Tensor, warp_id: Int32, lane_id: Int32):
        wr = (warp_id >> Int32(1)) * Int32(16)
        wc = (warp_id & Int32(1)) * Int32(32)
        gid = lane_id >> Int32(2)
        tid = lane_id & Int32(3)

        d00 = Float32(0.0); d01 = Float32(0.0); d02 = Float32(0.0); d03 = Float32(0.0)
        d10 = Float32(0.0); d11 = Float32(0.0); d12 = Float32(0.0); d13 = Float32(0.0)
        d20 = Float32(0.0); d21 = Float32(0.0); d22 = Float32(0.0); d23 = Float32(0.0)
        d30 = Float32(0.0); d31 = Float32(0.0); d32 = Float32(0.0); d33 = Float32(0.0)
        for ks in cutlass.range(16, unroll=4):
            k0 = ks * Int32(8) + tid
            k4 = k0 + Int32(4)
            a0 = cvt_tf32(sY[(wr + gid, k0)])
            a1 = cvt_tf32(sY[(wr + gid + Int32(8), k0)])
            a2 = cvt_tf32(sY[(wr + gid, k4)])
            a3 = cvt_tf32(sY[(wr + gid + Int32(8), k4)])
            col0 = wc + gid
            b0 = cvt_tf32(sY[(col0, k0)]); b1 = cvt_tf32(sY[(col0, k4)])
            d00, d01, d02, d03 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d00, d01, d02, d03)
            col1 = col0 + Int32(8)
            b0 = cvt_tf32(sY[(col1, k0)]); b1 = cvt_tf32(sY[(col1, k4)])
            d10, d11, d12, d13 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d10, d11, d12, d13)
            col2 = col0 + Int32(16)
            b0 = cvt_tf32(sY[(col2, k0)]); b1 = cvt_tf32(sY[(col2, k4)])
            d20, d21, d22, d23 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d20, d21, d22, d23)
            col3 = col0 + Int32(24)
            b0 = cvt_tf32(sY[(col3, k0)]); b1 = cvt_tf32(sY[(col3, k4)])
            d30, d31, d32, d33 = mma_m16n8k8_tf32(a0, a1, a2, a3, b0, b1, d30, d31, d32, d33)

        r0 = wr + gid; r1 = r0 + Int32(8)
        o0 = wc + tid * Int32(2)
        sL[(r0, o0)] = d00; sL[(r0, o0 + Int32(1))] = d01
        sL[(r1, o0)] = d02; sL[(r1, o0 + Int32(1))] = d03
        o1 = o0 + Int32(8)
        sL[(r0, o1)] = d10; sL[(r0, o1 + Int32(1))] = d11
        sL[(r1, o1)] = d12; sL[(r1, o1 + Int32(1))] = d13
        o2 = o0 + Int32(16)
        sL[(r0, o2)] = d20; sL[(r0, o2 + Int32(1))] = d21
        sL[(r1, o2)] = d22; sL[(r1, o2 + Int32(1))] = d23
        o3 = o0 + Int32(24)
        sL[(r0, o3)] = d30; sL[(r0, o3 + Int32(1))] = d31
        sL[(r1, o3)] = d32; sL[(r1, o3 + Int32(1))] = d33

    @cute.jit
    def _gram_fp32_64x64(self, sY: cute.Tensor, sL: cute.Tensor, tidx: Int32):
        tr = tidx >> Int32(4)
        tc = tidx & Int32(15)
        r0 = tr; r1 = tr + Int32(16); r2 = tr + Int32(32); r3 = tr + Int32(48)
        c0 = tc; c1 = tc + Int32(16); c2 = tc + Int32(32); c3 = tc + Int32(48)
        g00 = Float32(0.0); g01 = Float32(0.0); g02 = Float32(0.0); g03 = Float32(0.0)
        g10 = Float32(0.0); g11 = Float32(0.0); g12 = Float32(0.0); g13 = Float32(0.0)
        g20 = Float32(0.0); g21 = Float32(0.0); g22 = Float32(0.0); g23 = Float32(0.0)
        g30 = Float32(0.0); g31 = Float32(0.0); g32 = Float32(0.0); g33 = Float32(0.0)
        for k in cutlass.range(128, unroll=8):
            a0 = sY[(r0, k)]; a1 = sY[(r1, k)]; a2 = sY[(r2, k)]; a3 = sY[(r3, k)]
            b0 = sY[(c0, k)]; b1 = sY[(c1, k)]; b2 = sY[(c2, k)]; b3 = sY[(c3, k)]
            g00 = g00 + a0 * b0; g01 = g01 + a0 * b1; g02 = g02 + a0 * b2; g03 = g03 + a0 * b3
            g10 = g10 + a1 * b0; g11 = g11 + a1 * b1; g12 = g12 + a1 * b2; g13 = g13 + a1 * b3
            g20 = g20 + a2 * b0; g21 = g21 + a2 * b1; g22 = g22 + a2 * b2; g23 = g23 + a2 * b3
            g30 = g30 + a3 * b0; g31 = g31 + a3 * b1; g32 = g32 + a3 * b2; g33 = g33 + a3 * b3
        sL[(r0, c0)] = g00; sL[(r0, c1)] = g01; sL[(r0, c2)] = g02; sL[(r0, c3)] = g03
        sL[(r1, c0)] = g10; sL[(r1, c1)] = g11; sL[(r1, c2)] = g12; sL[(r1, c3)] = g13
        sL[(r2, c0)] = g20; sL[(r2, c1)] = g21; sL[(r2, c2)] = g22; sL[(r2, c3)] = g23
        sL[(r3, c0)] = g30; sL[(r3, c1)] = g31; sL[(r3, c2)] = g32; sL[(r3, c3)] = g33

    @cute.jit
    def _chol_and_solve(
        self,
        sY: cute.Tensor,
        sL: cute.Tensor,
        sDst: cute.Tensor,
        tidx: Int32,
        warp_id: Int32,
        lane_id: Int32,
    ):
        """Panel-8 blocked parallel Cholesky on sL[64, 64] (all 256 threads, only 14 CTA barriers)
        + 8-row register-blocked forward solve L @ sDst = sY."""
        # Adaptive jitter matching SmemCholSolve64 (1e-12 floor on diagonal; tiny 1e-7*mean_diag).
        if warp_id == Int32(0):
            r_lo = lane_id
            r_hi = lane_id + Int32(32)
            diag_sum = cute.arch.warp_reduction_sum(sL[(r_lo, r_lo)] + sL[(r_hi, r_hi)])
            eps = fmax(diag_sum * Float32(1e-7 / 64.0), Float32(1e-12))
            sL[(r_lo, r_lo)] = sL[(r_lo, r_lo)] + eps
            sL[(r_hi, r_hi)] = sL[(r_hi, r_hi)] + eps
        cute.arch.barrier()

        # Panel-8 right-looking Cholesky: 8 panels of width 8.
        for p in cutlass.range(8, unroll=1):
            p0 = p * Int32(8)
            # (A) Warp 0 factors the 8x8 diagonal block [p0..p0+7, p0..p0+7] in 8 steps, 0 CTA barriers.
            if warp_id == Int32(0):
                row_loc = lane_id  # only lanes 0..7 are rows of this 8x8 block
                for k_off in cutlass.range_constexpr(8):
                    kk = p0 + Int32(k_off)
                    d_val = Float32(0.0)
                    if row_loc == Int32(k_off):
                        d_val = cute.math.rsqrt(fmax(sL[(kk, kk)], Float32(1e-30)))
                        sL[(kk, kk)] = d_val
                    inv_d = cute.arch.shuffle_sync(d_val, Int32(k_off))
                    v = Float32(0.0)
                    if (row_loc > Int32(k_off)) & (row_loc < Int32(8)):
                        v = sL[(p0 + row_loc, kk)] * inv_d
                        sL[(p0 + row_loc, kk)] = v
                    for j_off in cutlass.range_constexpr(k_off + 1, 8):
                        ljk = cute.arch.shuffle_sync(v, Int32(j_off))
                        if (row_loc >= Int32(j_off)) & (row_loc < Int32(8)):
                            sL[(p0 + row_loc, p0 + Int32(j_off))] = (
                                sL[(p0 + row_loc, p0 + Int32(j_off))] - v * ljk
                            )
            cute.arch.barrier()

            if p < Int32(7):
                rem = Int32(64) - (p + Int32(1)) * Int32(8)
                base = (p + Int32(1)) * Int32(8)
                # (B) Parallel panel TRSM: threads 0..rem-1 each solve one row r of width 8 in registers!
                if tidx < rem:
                    r = base + tidx
                    l0 = sL[(r, p0 + Int32(0))] * sL[(p0 + Int32(0), p0 + Int32(0))]
                    l1 = (sL[(r, p0 + Int32(1))] - l0 * sL[(p0 + Int32(1), p0 + Int32(0))]) * sL[(p0 + Int32(1), p0 + Int32(1))]
                    l2 = (
                        sL[(r, p0 + Int32(2))]
                        - l0 * sL[(p0 + Int32(2), p0 + Int32(0))]
                        - l1 * sL[(p0 + Int32(2), p0 + Int32(1))]
                    ) * sL[(p0 + Int32(2), p0 + Int32(2))]
                    l3 = (
                        sL[(r, p0 + Int32(3))]
                        - l0 * sL[(p0 + Int32(3), p0 + Int32(0))]
                        - l1 * sL[(p0 + Int32(3), p0 + Int32(1))]
                        - l2 * sL[(p0 + Int32(3), p0 + Int32(2))]
                    ) * sL[(p0 + Int32(3), p0 + Int32(3))]
                    l4 = (
                        sL[(r, p0 + Int32(4))]
                        - l0 * sL[(p0 + Int32(4), p0 + Int32(0))]
                        - l1 * sL[(p0 + Int32(4), p0 + Int32(1))]
                        - l2 * sL[(p0 + Int32(4), p0 + Int32(2))]
                        - l3 * sL[(p0 + Int32(4), p0 + Int32(3))]
                    ) * sL[(p0 + Int32(4), p0 + Int32(4))]
                    l5 = (
                        sL[(r, p0 + Int32(5))]
                        - l0 * sL[(p0 + Int32(5), p0 + Int32(0))]
                        - l1 * sL[(p0 + Int32(5), p0 + Int32(1))]
                        - l2 * sL[(p0 + Int32(5), p0 + Int32(2))]
                        - l3 * sL[(p0 + Int32(5), p0 + Int32(3))]
                        - l4 * sL[(p0 + Int32(5), p0 + Int32(4))]
                    ) * sL[(p0 + Int32(5), p0 + Int32(5))]
                    l6 = (
                        sL[(r, p0 + Int32(6))]
                        - l0 * sL[(p0 + Int32(6), p0 + Int32(0))]
                        - l1 * sL[(p0 + Int32(6), p0 + Int32(1))]
                        - l2 * sL[(p0 + Int32(6), p0 + Int32(2))]
                        - l3 * sL[(p0 + Int32(6), p0 + Int32(3))]
                        - l4 * sL[(p0 + Int32(6), p0 + Int32(4))]
                        - l5 * sL[(p0 + Int32(6), p0 + Int32(5))]
                    ) * sL[(p0 + Int32(6), p0 + Int32(6))]
                    l7 = (
                        sL[(r, p0 + Int32(7))]
                        - l0 * sL[(p0 + Int32(7), p0 + Int32(0))]
                        - l1 * sL[(p0 + Int32(7), p0 + Int32(1))]
                        - l2 * sL[(p0 + Int32(7), p0 + Int32(2))]
                        - l3 * sL[(p0 + Int32(7), p0 + Int32(3))]
                        - l4 * sL[(p0 + Int32(7), p0 + Int32(4))]
                        - l5 * sL[(p0 + Int32(7), p0 + Int32(5))]
                        - l6 * sL[(p0 + Int32(7), p0 + Int32(6))]
                    ) * sL[(p0 + Int32(7), p0 + Int32(7))]
                    sL[(r, p0 + Int32(0))] = l0
                    sL[(r, p0 + Int32(1))] = l1
                    sL[(r, p0 + Int32(2))] = l2
                    sL[(r, p0 + Int32(3))] = l3
                    sL[(r, p0 + Int32(4))] = l4
                    sL[(r, p0 + Int32(5))] = l5
                    sL[(r, p0 + Int32(6))] = l6
                    sL[(r, p0 + Int32(7))] = l7
                cute.arch.barrier()

                # (C) Parallel rank-8 SYRK update on trailing lower triangle [base..63, base..63]
                # across all 256 threads!
                total_sq = rem * rem
                for idx in cutlass.range(tidx, total_sq, 256, unroll=1):
                    ri = idx // rem
                    cj = idx - ri * rem
                    if ri >= cj:
                        i = base + ri
                        j = base + cj
                        dot = (
                            sL[(i, p0 + Int32(0))] * sL[(j, p0 + Int32(0))]
                            + sL[(i, p0 + Int32(1))] * sL[(j, p0 + Int32(1))]
                            + sL[(i, p0 + Int32(2))] * sL[(j, p0 + Int32(2))]
                            + sL[(i, p0 + Int32(3))] * sL[(j, p0 + Int32(3))]
                            + sL[(i, p0 + Int32(4))] * sL[(j, p0 + Int32(4))]
                            + sL[(i, p0 + Int32(5))] * sL[(j, p0 + Int32(5))]
                            + sL[(i, p0 + Int32(6))] * sL[(j, p0 + Int32(6))]
                            + sL[(i, p0 + Int32(7))] * sL[(j, p0 + Int32(7))]
                        )
                        sL[(i, j)] = sL[(i, j)] - dot
                cute.arch.barrier()

        # 8-row register-blocked forward solve L @ sDst = sY across 128 threads (4 warps).
        if tidx < Int32(128):
            c = tidx
            for b in cutlass.range(8, unroll=2):
                rb = b * Int32(8)
                x0 = sY[(rb + Int32(0), c)]
                x1 = sY[(rb + Int32(1), c)]
                x2 = sY[(rb + Int32(2), c)]
                x3 = sY[(rb + Int32(3), c)]
                x4 = sY[(rb + Int32(4), c)]
                x5 = sY[(rb + Int32(5), c)]
                x6 = sY[(rb + Int32(6), c)]
                x7 = sY[(rb + Int32(7), c)]

                if b > Int32(0):
                    for k in cutlass.range(rb, unroll=4):
                        xk = sDst[(k, c)]
                        x0 = x0 - sL[(rb + Int32(0), k)] * xk
                        x1 = x1 - sL[(rb + Int32(1), k)] * xk
                        x2 = x2 - sL[(rb + Int32(2), k)] * xk
                        x3 = x3 - sL[(rb + Int32(3), k)] * xk
                        x4 = x4 - sL[(rb + Int32(4), k)] * xk
                        x5 = x5 - sL[(rb + Int32(5), k)] * xk
                        x6 = x6 - sL[(rb + Int32(6), k)] * xk
                        x7 = x7 - sL[(rb + Int32(7), k)] * xk

                x0 = x0 * sL[(rb + Int32(0), rb + Int32(0))]
                x1 = (x1 - sL[(rb + Int32(1), rb + Int32(0))] * x0) * sL[(rb + Int32(1), rb + Int32(1))]
                x2 = (
                    x2
                    - sL[(rb + Int32(2), rb + Int32(0))] * x0
                    - sL[(rb + Int32(2), rb + Int32(1))] * x1
                ) * sL[(rb + Int32(2), rb + Int32(2))]
                x3 = (
                    x3
                    - sL[(rb + Int32(3), rb + Int32(0))] * x0
                    - sL[(rb + Int32(3), rb + Int32(1))] * x1
                    - sL[(rb + Int32(3), rb + Int32(2))] * x2
                ) * sL[(rb + Int32(3), rb + Int32(3))]
                x4 = (
                    x4
                    - sL[(rb + Int32(4), rb + Int32(0))] * x0
                    - sL[(rb + Int32(4), rb + Int32(1))] * x1
                    - sL[(rb + Int32(4), rb + Int32(2))] * x2
                    - sL[(rb + Int32(4), rb + Int32(3))] * x3
                ) * sL[(rb + Int32(4), rb + Int32(4))]
                x5 = (
                    x5
                    - sL[(rb + Int32(5), rb + Int32(0))] * x0
                    - sL[(rb + Int32(5), rb + Int32(1))] * x1
                    - sL[(rb + Int32(5), rb + Int32(2))] * x2
                    - sL[(rb + Int32(5), rb + Int32(3))] * x3
                    - sL[(rb + Int32(5), rb + Int32(4))] * x4
                ) * sL[(rb + Int32(5), rb + Int32(5))]
                x6 = (
                    x6
                    - sL[(rb + Int32(6), rb + Int32(0))] * x0
                    - sL[(rb + Int32(6), rb + Int32(1))] * x1
                    - sL[(rb + Int32(6), rb + Int32(2))] * x2
                    - sL[(rb + Int32(6), rb + Int32(3))] * x3
                    - sL[(rb + Int32(6), rb + Int32(4))] * x4
                    - sL[(rb + Int32(6), rb + Int32(5))] * x5
                ) * sL[(rb + Int32(6), rb + Int32(6))]
                x7 = (
                    x7
                    - sL[(rb + Int32(7), rb + Int32(0))] * x0
                    - sL[(rb + Int32(7), rb + Int32(1))] * x1
                    - sL[(rb + Int32(7), rb + Int32(2))] * x2
                    - sL[(rb + Int32(7), rb + Int32(3))] * x3
                    - sL[(rb + Int32(7), rb + Int32(4))] * x4
                    - sL[(rb + Int32(7), rb + Int32(5))] * x5
                    - sL[(rb + Int32(7), rb + Int32(6))] * x6
                ) * sL[(rb + Int32(7), rb + Int32(7))]

                sDst[(rb + Int32(0), c)] = x0
                sDst[(rb + Int32(1), c)] = x1
                sDst[(rb + Int32(2), c)] = x2
                sDst[(rb + Int32(3), c)] = x3
                sDst[(rb + Int32(4), c)] = x4
                sDst[(rb + Int32(5), c)] = x5
                sDst[(rb + Int32(6), c)] = x6
                sDst[(rb + Int32(7), c)] = x7
