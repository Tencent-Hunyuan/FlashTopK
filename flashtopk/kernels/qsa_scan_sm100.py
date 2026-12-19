# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""SM100 CuTe DSL scan for 4-head QSA block indexers: BF16 or FP8 (unscaled or scaled), head_dim=128.

Microarchitectural highlights:
  * 16 query rows per math warpgroup (2 math WGs for block_q=32, 4 math WGs for block_q=64) + 1 specialized
    TMA/UMMA warpgroup; top-level warp dispatch lets ptxas enforce setmaxregister with 0 local/stack spills.
  * Pipe-balanced 4-head ReLU+sum: FMA-pipe 2*ReLU via packed add_packed_f32x2((x0, x1), (|x0|, |x1|)) +
    register-aligned add_packed_f32x2((a0, a1), (a2, a3)) + add_rn (balanced ALU/FMA pipes, zero repack MOVs).
  * 1-VOTE subtile fast-skip with warp-uniform hoisted pre-scaled gates (0 SMEM loads & 0 FMUL on ~99.5% rejected
    keys) plus exact post-scale gate filter in the hit path so Select stays on its 1-pass fast path.
  * PipelineTmaUmma when has_scales=False (BF16 & unscaled FP8); single-split SMEM cursor sCnt (0 global atomics)
    plus tail-wave KV splitting.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from .common import (
    HEAD_DIM,
    QSA_HEADS,
    abs_f32,
    add_rn,
    atomic_add_global_i32,
    div_rn,
    fmax,
    fp32_to_i32_bits,
    lanemask_lt,
    loose_raw_gate,
    mul_rn,
    select_f32,
    select_i32,
    store_global_b32,
    sub_rn,
)
from .scan_sm100 import _RND_RN, make_warp_uniform_i64, named_barrier_sync_unaligned, store_global_b32_if
from .scan_sm90 import atomic_add_shared_i32

BLOCK_KV = 128
NUM_HEADS = QSA_HEADS  # 4
WG_ROWS = 16
WG_N = WG_ROWS * NUM_HEADS  # 64
EPI_COLS = 16
ROWS_PER_SUBTILE = EPI_COLS // NUM_HEADS  # 4
NUM_EPI_SUBTILES = WG_N // EPI_COLS  # 4
NUM_UMMA_STAGES = 2


class QsaScanSm100:
    """SM100 4-head QSA scan for block_q in {32, 64}, BF16 or FP8 (unscaled or scaled).

    split_mode: 0 = single_split (SMEM sCnt cursor), 1 = pure multi-split (global atomicAdd, no sCnt),
                2 = hybrid tail-wave (full waves use SMEM sCnt, partial tail uses global atomicAdd).
    """

    def __init__(
        self,
        *,
        block_q: int = 64,
        split_mode: int = 0,
        bf16: bool = True,
        has_scales: bool = False,
        dense: bool = False,
        has_weights: bool = False,
        has_divisor: bool = False,
    ):
        if block_q not in (32, 64):
            raise ValueError(f"QsaScanSm100 block_q must be 32 or 64, got {block_q}")
        self.block_q = block_q
        self.num_math_wg = block_q // WG_ROWS  # 2 or 4
        self.split_mode = 1 if dense else split_mode
        self.single_split = (self.split_mode == 0) and not dense
        self.pure_multi = (self.split_mode == 1) and not dense
        self.hybrid_tail = (self.split_mode == 2) and not dense
        self.has_scnt = (not dense) and (not self.pure_multi)
        self.bf16 = bf16
        self.has_scales = has_scales and not bf16
        self.dense = dense
        self.has_weights = has_weights
        self.has_divisor = has_divisor
        self.mma_n = block_q * NUM_HEADS  # 128 or 256
        self.num_kv_stages = 4 if bf16 else 6
        self.num_math_warps = self.num_math_wg * 4
        self.num_math_threads = self.num_math_warps * 32
        self.threads_per_cta = self.num_math_threads + 128
        self.tma_warp_idx = self.num_math_warps
        self.umma_warp_idx = self.num_math_warps + 1
        self.tmem_barrier_threads = self.num_math_threads + 32
        # 512 * 112 + 128 * 24 = 60,416 <= 65,536 regs (112 is SM100's setmaxregister ceiling for 640 threads).
        self.math_wg_registers = 112 if self.num_math_wg == 4 else 224
        self.specialized_wg_registers = 24 if self.num_math_wg == 4 else 32
        self.acc_dtype = Float32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler_mn = (BLOCK_KV, self.mma_n)
        self.prescale_gate = (not dense) and (not has_weights) and (not self.has_scales)

    def _setup_mma(self, a_dtype, b_dtype, a_major, b_major):
        self.a_dtype, self.b_dtype = a_dtype, b_dtype
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            a_dtype, b_dtype, a_major, b_major, self.acc_dtype, self.cta_group, self.mma_tiler_mn
        )
        mma_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (BLOCK_KV, self.mma_n, mma_k * (HEAD_DIM // mma_k))
        self.cta_tile_shape_mnk = (BLOCK_KV // cute.size(tiled_mma.thr_id.shape), self.mma_n, self.mma_tiler[2])
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, a_dtype, self.num_kv_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, b_dtype, 1)
        tCtAcc_fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C(self.mma_tiler[:2]))
        self.num_tmem_alloc_cols_total = utils.get_num_tmem_alloc_cols(tCtAcc_fake) * NUM_UMMA_STAGES
        return tiled_mma

    @cute.jit
    def __call__(
        self, kv: cute.Tensor, q: cute.Tensor, weights: cute.Tensor, kv_scales: cute.Tensor,
        row_start: cute.Tensor, row_end: cute.Tensor, origin: cute.Tensor, inv_delta: cute.Tensor,
        th_bucket: cute.Tensor, cand_val: cute.Tensor, cand_idx: cute.Tensor, cand_cnt: cute.Tensor,
        num_q: Int32, seq_len_kv: Int32, num_splits: Int32, full_tiles: Int32, tail_chunks: Int32,
        inv_divisor: Float32, stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.bf16):
            kv_typed, b = kv, q
        else:
            kv_typed = cute.recast_tensor(kv, cutlass.Float8E4M3FN)
            b = cute.recast_tensor(q, cutlass.Float8E4M3FN)
        a = cute.make_tensor(
            kv_typed.iterator, cute.make_layout((seq_len_kv, HEAD_DIM, 1), stride=(kv_typed.layout.stride[0], 1, 0))
        )
        tiled_mma = self._setup_mma(
            a.element_type, b.element_type,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.ROW_MAJOR.mma_major_mode(),
        )
        a_smem_single = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_smem_single = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id),
            a, a_smem_single, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id),
            b, b_smem_single, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        tma_atom_s, tma_tensor_s = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), kv_scales, cute.make_layout((BLOCK_KV,)), (BLOCK_KV,)
        )
        self.num_q_tma_bytes = cute.size_in_bytes(b.element_type, b_smem_single) * cute.size(tiled_mma.thr_id.shape)
        kv_bytes = BLOCK_KV * HEAD_DIM * (a.element_type.width // 8)
        self.num_kv_tma_bytes = (kv_bytes + BLOCK_KV * 4) if self.has_scales else kv_bytes

        @cute.struct
        class SharedStorage:
            kv_mbar: cute.struct.MemRange[cutlass.Int64, self.num_kv_stages * 2]
            q_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            umma_mbar: cute.struct.MemRange[cutlass.Int64, NUM_UMMA_STAGES * 2]
            tmem_holding_buf: Int32

        num_tiles = (num_q + self.block_q - 1) // self.block_q
        full_tiles = min(full_tiles, num_tiles)
        grid_x = full_tiles + (num_tiles - full_tiles) * tail_chunks
        self.kernel(
            tiled_mma, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_s, tma_tensor_s,
            weights, row_start, row_end, origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt,
            num_q, seq_len_kv, num_splits, full_tiles, tail_chunks, inv_divisor,
            self.cluster_layout_vmnk, self.a_smem_layout_staged, self.b_smem_layout_staged, SharedStorage,
        ).launch(
            grid=(grid_x, num_splits, 1), block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1), min_blocks_per_mp=1, stream=stream,
        )

    @cute.kernel
    def kernel(
        self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor, tma_atom_s: cute.CopyAtom, mS_tma: cute.Tensor,
        mW: cute.Tensor, mRowStart: cute.Tensor, mRowEnd: cute.Tensor, mOrigin: cute.Tensor,
        mInvDelta: cute.Tensor, mThBucket: cute.Tensor, mCandVal: cute.Tensor, mCandIdx: cute.Tensor,
        mCandCnt: cute.Tensor, num_q: Int32, seq_len_kv: Int32, num_splits: Int32, full_tiles: Int32,
        tail_chunks: Int32, inv_divisor: Float32, cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout, b_smem_layout_staged: cute.ComposedLayout,
        SharedStorage: cutlass.Constexpr,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        block_q = self.block_q

        num_tiles = (num_q + block_q - 1) // block_q
        split, tile_splits = Int32(0), Int32(1)
        if cutlass.const_expr(self.single_split):
            tile = num_tiles - 1 - bidx
        elif cutlass.const_expr(self.pure_multi or self.dense):
            tile = num_tiles - 1 - bidx
            split = bidy
            tile_splits = num_splits
        else:
            tail_tiles = max(num_tiles - full_tiles, Int32(1))
            is_tail = bidx >= full_tiles
            rem = bidx - full_tiles
            tile = select_i32(is_tail, tail_tiles - 1 - (rem % tail_tiles), num_tiles - 1 - bidx)
            split = select_i32(is_tail, rem // tail_tiles, bidy)
            tile_splits = select_i32(is_tail, tail_chunks, num_splits)
        query_start = tile * block_q

        lane = cute.arch.lane_idx()
        rows_per_lane = block_q // 32
        u_lo, u_hi = seq_len_kv, Int32(0)
        for k in cutlass.range_constexpr(rows_per_lane):
            r = query_start + k * 32 + lane
            if r < num_q:
                rs = min(max(mRowStart[r], Int32(0)), seq_len_kv)
                re = min(max(mRowEnd[r], Int32(0)), seq_len_kv)
                if re > rs:
                    u_lo, u_hi = min(u_lo, rs), max(u_hi, re)
        union_lo = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(u_lo, "min"))
        union_hi = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(u_hi, "max"))

        split_lo, split_hi = Int32(0), seq_len_kv
        if cutlass.const_expr(not self.single_split):
            if (tile_splits > 1) & (union_hi > union_lo):
                u_lo_b = union_lo // BLOCK_KV
                u_hi_b = (union_hi + BLOCK_KV - 1) // BLOCK_KV
                blks_per_split = (u_hi_b - u_lo_b + tile_splits - 1) // tile_splits
                split_lo = (u_lo_b + split * blks_per_split) * BLOCK_KV
                split_hi = min((u_lo_b + (split + 1) * blks_per_split) * BLOCK_KV, seq_len_kv)

        r_lo, r_hi, c_lo, c_hi = seq_len_kv, Int32(0), Int32(0), seq_len_kv
        for k in cutlass.range_constexpr(rows_per_lane):
            r = query_start + k * 32 + lane
            rs, re = seq_len_kv, Int32(0)
            if r < num_q:
                rs = max(min(mRowStart[r], seq_len_kv), split_lo)
                re = min(min(mRowEnd[r], seq_len_kv), split_hi)
            nonempty = re > rs
            st = select_i32(nonempty, rs, seq_len_kv)
            en = select_i32(nonempty, re, Int32(0))
            r_lo, r_hi = min(r_lo, st), max(r_hi, en)
            c_lo, c_hi = max(c_lo, st), min(c_hi, en)
        range_lo = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(r_lo, "min"))
        range_hi = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(r_hi, "max"))
        cover_lo = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(c_lo, "max"))
        cover_hi = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(c_hi, "min"))
        has_work = range_hi > range_lo
        kv_start = range_lo // 4 * 4
        num_kv = select_i32(has_work, (range_hi - kv_start + BLOCK_KV - 1) // BLOCK_KV, Int32(0))

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        prod_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        q_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.q_mbar.data_ptr(), num_stages=1, producer_group=prod_group,
            consumer_group=prod_group, tx_count=self.num_q_tma_bytes,
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        )
        if cutlass.const_expr(not self.has_scales):
            kv_pipeline = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.kv_mbar.data_ptr(), num_stages=self.num_kv_stages,
                producer_group=prod_group, consumer_group=prod_group, tx_count=self.num_kv_tma_bytes,
                cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
            )
        else:
            kv_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.kv_mbar.data_ptr(), num_stages=self.num_kv_stages,
                producer_group=prod_group,
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_math_warps),
                tx_count=self.num_kv_tma_bytes, cta_layout_vmnk=cluster_layout_vmnk, tidx=tidx, defer_sync=True,
            )
        umma_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.umma_mbar.data_ptr(), num_stages=NUM_UMMA_STAGES, producer_group=prod_group,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_math_threads),
            cta_layout_vmnk=cluster_layout_vmnk, defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=self.tmem_barrier_threads),
            allocator_warp_id=0, is_two_cta=False,
        )

        sKV = smem.allocate_tensor(
            self.a_dtype, a_smem_layout_staged.outer, byte_alignment=128, swizzle=a_smem_layout_staged.inner
        )
        sQ = smem.allocate_tensor(
            self.b_dtype, b_smem_layout_staged.outer, byte_alignment=128, swizzle=b_smem_layout_staged.inner
        )
        sScales = None
        if cutlass.const_expr(self.has_scales):
            sScales = smem.allocate_tensor(
                Float32, cute.make_layout((BLOCK_KV, self.num_kv_stages), stride=(1, BLOCK_KV)), byte_alignment=128
            )
        sW = None
        if cutlass.const_expr(self.has_weights):
            sW = smem.allocate_tensor(
                Float32, cute.make_layout((block_q, NUM_HEADS), stride=(NUM_HEADS, 1)), byte_alignment=16
            )
        sGate = None
        if cutlass.const_expr(not self.dense):
            sGate = smem.allocate_tensor(Float32, cute.make_layout((block_q,)), byte_alignment=16)
        sWin = smem.allocate_tensor(Int32, cute.make_layout((block_q, 2), stride=(2, 1)), byte_alignment=16)
        sCnt = None
        if cutlass.const_expr(self.has_scnt):
            sCnt = smem.allocate_tensor(Int32, cute.make_layout((block_q,)), byte_alignment=16)

        thr_mma = tiled_mma.get_slice(0)
        gA = cute.local_tile(
            cute.domain_offset((kv_start, 0, 0), mA_mkl), cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sKV, 0, 3),
            cute.group_modes(thr_mma.partition_A(gA), 0, 3),
        )
        if cutlass.const_expr(self.has_scales):
            gS = cute.local_tile(cute.domain_offset((kv_start,), mS_tma), (BLOCK_KV,), (None,))
            tSsS, tSgS = cpasync.tma_partition(
                tma_atom_s, 0, cute.make_layout(1), cute.group_modes(sScales, 0, 1), gS
            )
        gB = cute.local_tile(
            cute.domain_offset((query_start * NUM_HEADS, 0, 0), mB_nkl),
            cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3),
            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
        )

        tCrA = tiled_mma.make_fragment_A(sKV)
        tCrB = tiled_mma.make_fragment_B(sQ)
        tCtAcc_fake_staged = tiled_mma.make_fragment_C(
            cute.append(tiled_mma.partition_shape_C(self.mma_tiler[:2]), NUM_UMMA_STAGES)
        )
        epi_sub_mn = (BLOCK_KV, EPI_COLS)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk, utils.LayoutEnum.ROW_MAJOR, self.acc_dtype, self.acc_dtype, epi_sub_mn, False
        )

        if has_work:
            pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
            pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if warp_idx == self.tma_warp_idx:
            cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
            if has_work:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                if cutlass.const_expr(self.has_scales):
                    cpasync.prefetch_descriptor(tma_atom_s)
                q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                kv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_kv_stages)
                q_pipeline.producer_acquire(q_prod)
                cute.copy(
                    tma_atom_b, tBgB[(None, 0, 0, 0)], tBsB[(None, 0)],
                    tma_bar_ptr=q_pipeline.producer_get_barrier(q_prod),
                )
                q_prod.advance()
                for blk in cutlass.range(num_kv, unroll=1):
                    kv_pipeline.producer_acquire(kv_prod)
                    bar, stage = kv_pipeline.producer_get_barrier(kv_prod), kv_prod.index
                    cute.copy(tma_atom_a, tAgA[(None, blk, 0, 0)], tAsA[(None, stage)], tma_bar_ptr=bar)
                    if cutlass.const_expr(self.has_scales):
                        cute.copy(tma_atom_s, tSgS[(None, blk)], tSsS[(None, stage)], tma_bar_ptr=bar)
                    kv_prod.advance()

        elif warp_idx == self.umma_warp_idx:
            cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
            if has_work:
                named_barrier_sync_unaligned(self.tmem_barrier_threads)
                tCtAcc_base = cute.make_tensor(tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake_staged.layout)
                q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_kv_stages)
                umma_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, NUM_UMMA_STAGES)
                num_k_blocks = cute.size(tCrA.shape[2])
                q_pipeline.consumer_wait(q_cons)
                for _blk in cutlass.range(num_kv, unroll=1):
                    kv_pipeline.consumer_wait(kv_cons, kv_pipeline.consumer_try_wait(kv_cons))
                    umma_pipeline.producer_acquire(umma_prod, umma_pipeline.producer_try_acquire(umma_prod))
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    tCtAcc = tCtAcc_base[(None, None, None, umma_prod.index)]
                    for k_block in cutlass.range_constexpr(num_k_blocks):
                        cute.gemm(
                            tiled_mma, tCtAcc, tCrA[None, None, k_block, kv_cons.index],
                            tCrB[None, None, k_block, 0], tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    umma_pipeline.producer_commit(umma_prod)
                    umma_prod.advance()
                    if cutlass.const_expr(not self.has_scales):
                        kv_pipeline.consumer_release(kv_cons)
                    kv_cons.advance()
                q_pipeline.consumer_release(q_cons)
                q_cons.advance()

        elif warp_idx < self.num_math_warps:
            self._run_math_warp(
                has_work, num_kv, kv_start, cover_lo, cover_hi, split_lo, split_hi, query_start,
                num_q, seq_len_kv, tile_splits, inv_divisor, copy_atom_t2r, epi_sub_mn,
                kv_pipeline, umma_pipeline, sScales, sW, sGate, sWin, sCnt,
                mW, mRowStart, mRowEnd, mOrigin, mInvDelta, mThBucket, mCandVal, mCandIdx, mCandCnt,
                tCtAcc_fake_staged, tidx, tmem, warp_idx // 4,
            )
        else:
            cute.arch.setmaxregister_decrease(self.specialized_wg_registers)

    @cute.jit
    def _run_math_warp(
        self, has_work, num_kv, kv_start, cover_lo, cover_hi, split_lo, split_hi, query_start,
        num_q, seq_len_kv, tile_splits, inv_divisor, copy_atom_t2r, epi_sub_mn,
        kv_pipeline, umma_pipeline, sScales, sW, sGate, sWin, sCnt,
        mW, mRowStart, mRowEnd, mOrigin, mInvDelta, mThBucket, mCandVal, mCandIdx, mCandCnt,
        tCtAcc_fake_staged, tidx, tmem, warpgroup_idx,
    ):
        cute.arch.setmaxregister_increase(self.math_wg_registers)
        use_cursor = cutlass.Boolean(tile_splits == Int32(1))

        if not has_work:
            if cutlass.const_expr(self.has_scnt):
                if use_cursor & (tidx < self.block_q):
                    row_q = query_start + tidx
                    if row_q < num_q:
                        store_global_b32(
                            mCandCnt.iterator.toint() + cutlass.Int64(row_q) * cutlass.Int64(4), Int32(0)
                        )
        else:
            tmem.allocate(self.num_tmem_alloc_cols_total)
            named_barrier_sync_unaligned(self.tmem_barrier_threads)
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr + warpgroup_idx * WG_N, tCtAcc_fake_staged.layout)

            lane = cute.arch.lane_idx()
            cC = cute.make_identity_tensor(epi_sub_mn)
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_sub_mn)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx % 128)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            tTR_cC = thr_copy_t2r.partition_D(cC)
            tTR_rAcc = cute.make_rmem_tensor_like(tTR_cC, self.acc_dtype)
            m_coord = tTR_cC[0][0]

            kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_kv_stages)
            umma_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, NUM_UMMA_STAGES)
            half_const = mul_rn(Float32(0.5), inv_divisor) if self.has_divisor else Float32(0.5)

            if tidx < self.block_q:
                row_q = query_start + tidx
                row = min(row_q, num_q - 1)
                if cutlass.const_expr(not self.dense):
                    sGate[tidx] = loose_raw_gate(mInvDelta[row], mOrigin[row], mThBucket[row])
                if cutlass.const_expr(self.has_scnt):
                    sCnt[tidx] = Int32(0)
                s, e = seq_len_kv, Int32(0)
                if row_q < num_q:
                    s = max(min(mRowStart[row_q], seq_len_kv), split_lo)
                    e = min(min(mRowEnd[row_q], seq_len_kv), split_hi)
                sWin[(tidx, 0)], sWin[(tidx, 1)] = s, e
            if cutlass.const_expr(self.has_weights):
                for idx_w in cutlass.range(tidx, self.block_q * NUM_HEADS, self.num_math_threads, unroll=1):
                    r_w, h_w = idx_w // NUM_HEADS, idx_w % NUM_HEADS
                    sW[(r_w, h_w)] = mW[(min(query_start + r_w, num_q - 1), h_w)] * Float32(0.5)
            pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_math_threads).arrive_and_wait()

            wg_r0 = warpgroup_idx * WG_ROWS
            r_gates = []
            if cutlass.const_expr(not self.dense):
                for i in cutlass.range_constexpr(WG_ROWS):
                    g = sGate[wg_r0 + i]
                    if cutlass.const_expr(self.prescale_gate):
                        g_div = div_rn(g, half_const)
                        g_slack = mul_rn(Float32(2.0**-21), fmax(abs_f32(g_div), Float32(1.0)))
                        g = select_f32(g > Float32(-3.4e38), sub_rn(g_div, g_slack), Float32(float("-inf")))
                    r_gates.append(cute.arch.make_warp_uniform(g))

            cand_cap = mCandVal.layout.shape[1]
            val_row_bytes = make_warp_uniform_i64(mCandVal.layout.stride[0] * cutlass.Int64(4))
            idx_row_bytes = make_warp_uniform_i64(mCandIdx.layout.stride[0] * cutlass.Int64(4))
            wg_val_base = make_warp_uniform_i64(
                mCandVal.iterator.toint() + cutlass.Int64(query_start + wg_r0) * val_row_bytes
            )
            wg_idx_base = make_warp_uniform_i64(
                mCandIdx.iterator.toint() + cutlass.Int64(query_start + wg_r0) * idx_row_bytes
            )
            scnt_addr = Int32(0)
            if cutlass.const_expr(self.has_scnt):
                scnt_addr = sCnt.iterator.toint()

            for blk in cutlass.range(num_kv, unroll=1):
                blk_lo = kv_start + blk * BLOCK_KV
                kv_idx = blk_lo + m_coord
                interior = cute.arch.make_warp_uniform(
                    Int32((blk_lo >= cover_lo) & (blk_lo + BLOCK_KV <= cover_hi))
                ) != Int32(0)

                umma_pipeline.consumer_wait(umma_cons)
                cute.arch.sync_warp()
                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, umma_cons.index)]
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc)
                scale_val = Float32(1.0)
                if cutlass.const_expr(self.has_scales):
                    scale_val = sScales[(m_coord, kv_cons.index)]
                    kv_pipeline.consumer_release(kv_cons)
                    kv_cons.advance()
                half_scale = mul_rn(Float32(0.5), scale_val) if self.has_scales else half_const
                scale_mul = mul_rn(scale_val, inv_divisor) if (self.has_scales and self.has_divisor) else (
                    scale_val if self.has_scales else inv_divisor
                )

                cute.arch.fence_view_async_tmem_load()
                for e in cutlass.range_constexpr(NUM_EPI_SUBTILES):
                    if e > 0:
                        cute.arch.fence_view_async_tmem_load()
                    if e == NUM_EPI_SUBTILES - 1:
                        umma_pipeline.consumer_release(umma_cons)
                        umma_cons.advance()
                    acc_vec = tTR_rAcc.load()
                    if e + 1 < NUM_EPI_SUBTILES:
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, e + 1)], tTR_rAcc)
                    sub_r0 = wg_r0 + e * ROWS_PER_SUBTILE
                    raw = []
                    for r in cutlass.range_constexpr(ROWS_PER_SUBTILE):
                        n0 = r * NUM_HEADS
                        a0, a1 = cute.arch.add_packed_f32x2(
                            (acc_vec[n0], acc_vec[n0 + 1]), (abs_f32(acc_vec[n0]), abs_f32(acc_vec[n0 + 1]))
                        )
                        a2, a3 = cute.arch.add_packed_f32x2(
                            (acc_vec[n0 + 2], acc_vec[n0 + 3]), (abs_f32(acc_vec[n0 + 2]), abs_f32(acc_vec[n0 + 3]))
                        )
                        if cutlass.const_expr(self.has_weights):
                            rl = sub_r0 + r
                            p0 = cute.arch.mul_packed_f32x2((a0, a1), (sW[(rl, 0)], sW[(rl, 1)]), rnd=_RND_RN)
                            s02, s13 = cute.arch.fma_packed_f32x2(
                                (a2, a3), (sW[(rl, 2)], sW[(rl, 3)]), p0, rnd=_RND_RN
                            )
                            val = add_rn(s02, s13)
                            if cutlass.const_expr(self.has_scales or self.has_divisor):
                                val = mul_rn(val, scale_mul)
                            raw.append(val)
                        elif cutlass.const_expr(self.prescale_gate):
                            s02, s13 = cute.arch.add_packed_f32x2((a0, a1), (a2, a3), rnd=_RND_RN)
                            raw.append(add_rn(s02, s13))
                        else:
                            s02, s13 = cute.arch.add_packed_f32x2((a0, a1), (a2, a3), rnd=_RND_RN)
                            val = mul_rn(add_rn(s02, s13), half_scale)
                            if cutlass.const_expr(self.has_scales and self.has_divisor):
                                val = mul_rn(val, inv_divisor)
                            raw.append(val)

                    if cutlass.const_expr(self.dense):
                        kv_bytes = cutlass.Int64(kv_idx) * cutlass.Int64(4)
                        if interior:
                            for r in cutlass.range_constexpr(ROWS_PER_SUBTILE):
                                val_row = wg_val_base + cutlass.Int64(e * ROWS_PER_SUBTILE + r) * val_row_bytes
                                store_global_b32(val_row + kv_bytes, fp32_to_i32_bits(raw[r]))
                        else:
                            for r in cutlass.range_constexpr(ROWS_PER_SUBTILE):
                                row_g = query_start + sub_r0 + r
                                inside = (row_g < num_q) & (kv_idx >= sWin[(sub_r0 + r, 0)]) & (kv_idx < sWin[(sub_r0 + r, 1)])
                                val_row = wg_val_base + cutlass.Int64(e * ROWS_PER_SUBTILE + r) * val_row_bytes
                                store_global_b32_if(inside, val_row + kv_bytes, fp32_to_i32_bits(raw[r]))
                    else:
                        takes = [cutlass.Boolean(False) for _ in range(ROWS_PER_SUBTILE)]
                        any_p = cutlass.Boolean(False)
                        if cutlass.const_expr(self.prescale_gate):
                            if interior:
                                for r in cutlass.range_constexpr(ROWS_PER_SUBTILE):
                                    any_p = any_p | (raw[r] > r_gates[e * ROWS_PER_SUBTILE + r])
                            else:
                                for r in cutlass.range_constexpr(ROWS_PER_SUBTILE):
                                    p = (
                                        (raw[r] > r_gates[e * ROWS_PER_SUBTILE + r])
                                        & (kv_idx >= sWin[(sub_r0 + r, 0)])
                                        & (kv_idx < sWin[(sub_r0 + r, 1)])
                                    )
                                    takes[r], any_p = p, any_p | p
                        else:
                            if interior:
                                for r in cutlass.range_constexpr(ROWS_PER_SUBTILE):
                                    p = raw[r] > r_gates[e * ROWS_PER_SUBTILE + r]
                                    takes[r], any_p = p, any_p | p
                            else:
                                for r in cutlass.range_constexpr(ROWS_PER_SUBTILE):
                                    p = (
                                        (raw[r] > r_gates[e * ROWS_PER_SUBTILE + r])
                                        & (kv_idx >= sWin[(sub_r0 + r, 0)])
                                        & (kv_idx < sWin[(sub_r0 + r, 1)])
                                    )
                                    takes[r], any_p = p, any_p | p
                        if cutlass.Uint32(cute.arch.vote_ballot_sync(any_p)) != cutlass.Uint32(0):
                            masks = [cutlass.Uint32(0) for _ in range(ROWS_PER_SUBTILE)]
                            exact_takes = [cutlass.Boolean(False) for _ in range(ROWS_PER_SUBTILE)]
                            if cutlass.const_expr(self.prescale_gate):
                                sc0, sc1 = cute.arch.mul_packed_f32x2(
                                    (raw[0], raw[1]), (half_const, half_const), rnd=_RND_RN
                                )
                                sc2, sc3 = cute.arch.mul_packed_f32x2(
                                    (raw[2], raw[3]), (half_const, half_const), rnd=_RND_RN
                                )
                                sc_outs = [sc0, sc1, sc2, sc3]
                            else:
                                sc_outs = raw
                            lane_mask_val = cutlass.Uint32(0)
                            for r in cutlass.range_constexpr(ROWS_PER_SUBTILE):
                                exact_take = cutlass.Boolean(False)
                                if cutlass.const_expr(self.prescale_gate):
                                    if interior:
                                        exact_take = sc_outs[r] > sGate[sub_r0 + r]
                                    else:
                                        exact_take = takes[r] & (sc_outs[r] > sGate[sub_r0 + r])
                                else:
                                    exact_take = takes[r]
                                exact_takes[r] = exact_take
                                m = cutlass.Uint32(cute.arch.vote_ballot_sync(exact_take))
                                masks[r] = m
                                lane_mask_val = cutlass.Uint32(select_i32(lane == r, Int32(m), Int32(lane_mask_val)))
                            lane_base = Int32(0)
                            if lane_mask_val != cutlass.Uint32(0):
                                pop = Int32(cute.arch.popc(lane_mask_val))
                                if cutlass.const_expr(self.single_split):
                                    lane_base = atomic_add_shared_i32(scnt_addr + Int32((sub_r0 + lane) * 4), pop)
                                elif cutlass.const_expr(self.pure_multi):
                                    lane_base = atomic_add_global_i32(
                                        mCandCnt.iterator.toint()
                                        + cutlass.Int64(query_start + sub_r0 + lane) * cutlass.Int64(4),
                                        pop,
                                    )
                                elif use_cursor:
                                    lane_base = atomic_add_shared_i32(scnt_addr + Int32((sub_r0 + lane) * 4), pop)
                                else:
                                    lane_base = atomic_add_global_i32(
                                        mCandCnt.iterator.toint()
                                        + cutlass.Int64(query_start + sub_r0 + lane) * cutlass.Int64(4),
                                        pop,
                                    )
                            lt_mask = lanemask_lt()
                            for r in cutlass.range_constexpr(ROWS_PER_SUBTILE):
                                m = masks[r]
                                if m != cutlass.Uint32(0):
                                    base = cute.arch.shuffle_sync(lane_base, r)
                                    if exact_takes[r]:
                                        pos = base + Int32(cute.arch.popc(m & lt_mask))
                                        if pos < cand_cap:
                                            row_off = cutlass.Int64(e * ROWS_PER_SUBTILE + r)
                                            pos_bytes = cutlass.Int64(pos) * cutlass.Int64(4)
                                            store_global_b32(
                                                wg_val_base + row_off * val_row_bytes + pos_bytes,
                                                fp32_to_i32_bits(-sc_outs[r]),
                                            )
                                            store_global_b32(
                                                wg_idx_base + row_off * idx_row_bytes + pos_bytes,
                                                kv_idx,
                                            )

            if cutlass.const_expr(self.has_scnt):
                cute.arch.barrier(barrier_id=2, number_of_threads=self.num_math_threads)
                if cutlass.const_expr(self.single_split):
                    if tidx < self.block_q:
                        row_q = query_start + tidx
                        if row_q < num_q:
                            store_global_b32(
                                mCandCnt.iterator.toint() + cutlass.Int64(row_q) * cutlass.Int64(4), sCnt[tidx]
                            )
                elif use_cursor:
                    if tidx < self.block_q:
                        row_q = query_start + tidx
                        if row_q < num_q:
                            store_global_b32(
                                mCandCnt.iterator.toint() + cutlass.Int64(row_q) * cutlass.Int64(4), sCnt[tidx]
                            )
            else:
                cute.arch.barrier(barrier_id=2, number_of_threads=self.num_math_threads)
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
