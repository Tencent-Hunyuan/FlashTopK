# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""SM90 (Hopper) CuTe DSL scan for 4-head QSA block indexers: zero-Q-transpose WGMMA, BF16 or FP8.

  * Two ping-pong WGMMA math warpgroups (warps 0-7) + two TMA warps (warps 8-9), 384 threads total.
  * Parameterized over block_q in {32, 64, 128} (M=64 x N={128, 256} x K=128 WGMMA; block_q=128 reuses each KV
    stage across two N=256 passes).
  * Zero Q transpose: native row-major Q [num_q * 4, 128] places row 2i on lanes l in {0, 1} and row 2i+1 on
    l in {2, 3}. One shuffle_sync_bfly(..., offset=1) exchanges slot partial sums to complete exact (h0+h1)+(h2+h3)
    per lane, and one vote_ballot_sync with masks 0x33333333 / 0xCCCCCCCC emits both rows compactly.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import Float32, Int32
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, warpgroup
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from .common import (
    HEAD_DIM,
    QSA_HEADS,
    abs_f32,
    add_rn,
    atomic_add_global_i32,
    div_rn,
    fma_rn,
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
from .scan_sm100 import make_warp_uniform_i64, store_global_b32_if
from .scan_sm90 import atomic_add_shared_i32

BLOCK_KV = 64
NUM_HEADS = QSA_HEADS  # 4


class QsaScanSm90:
    """SM90 zero-Q-transpose 4-head QSA scan for block_q in {32, 64, 128}, BF16 or FP8 (unscaled or scaled)."""

    def __init__(
        self,
        *,
        block_q: int = 64,
        single_split: bool = False,
        bf16: bool = True,
        has_scales: bool = False,
        dense: bool = False,
        has_weights: bool = False,
        has_divisor: bool = False,
        pingpong: bool = True,
    ):
        if block_q not in (32, 64, 128):
            raise ValueError(f"QsaScanSm90 block_q must be 32, 64, or 128, got {block_q}")
        self.block_q = block_q
        self.single_split = single_split and not dense
        self.bf16 = bf16
        self.has_scales = has_scales and not bf16
        self.dense = dense
        self.has_weights = has_weights
        self.has_divisor = has_divisor
        self.pingpong = pingpong
        self.num_q_passes = 2 if block_q == 128 else 1
        self.pass_rows = block_q // self.num_q_passes
        self.mma_n = self.pass_rows * NUM_HEADS  # 128 or 256
        self.n_groups = self.mma_n // 8  # 16 or 32 column-groups (2 rows per group)
        self.num_stages = (2 if block_q == 128 else 4) if bf16 else (5 if block_q == 128 else 6)
        self.threads_per_cta = 384
        self.math_regs, self.other_regs = 232, 40
        self.acc_dtype = Float32
        self.mma_tiler = (BLOCK_KV, self.mma_n, HEAD_DIM)
        self.prescale_gate = (not dense) and (not has_weights) and (not self.has_scales) and has_divisor

    @cute.jit
    def __call__(
        self, kv: cute.Tensor, q: cute.Tensor, weights: cute.Tensor, kv_scales: cute.Tensor,
        row_start: cute.Tensor, row_end: cute.Tensor, origin: cute.Tensor, inv_delta: cute.Tensor,
        th_bucket: cute.Tensor, cand_val: cute.Tensor, cand_idx: cute.Tensor, cand_cnt: cute.Tensor,
        num_q: Int32, seq_len_kv: Int32, num_splits: Int32, inv_divisor: Float32, stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.bf16):
            kv_typed, b = kv, q
        else:
            kv_typed = cute.recast_tensor(kv, cutlass.Float8E4M3FN)
            b = cute.recast_tensor(q, cutlass.Float8E4M3FN)
        a = cute.make_tensor(
            kv_typed.iterator, cute.make_layout((seq_len_kv, HEAD_DIM, 1), stride=(kv_typed.layout.stride[0], 1, 0))
        )
        self.a_dtype, self.b_dtype = a.element_type, b.element_type
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            a.element_type, b.element_type, OperandMajorMode.K, OperandMajorMode.K,
            self.acc_dtype, (1, 1, 1), (BLOCK_KV, self.mma_n),
        )
        a_smem_staged = sm90_utils.make_smem_layout_a(
            utils.LayoutEnum.from_tensor(a), self.mma_tiler, a.element_type, 2 * self.num_stages
        )
        b_smem_staged = sm90_utils.make_smem_layout_b(
            utils.LayoutEnum.ROW_MAJOR, self.mma_tiler, b.element_type, self.num_q_passes
        )
        tma_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            tma_op, a, cute.slice_(a_smem_staged, (None, None, 0)), (BLOCK_KV, HEAD_DIM)
        )
        tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
            tma_op, b, cute.slice_(b_smem_staged, (None, None, 0)), (self.mma_n, HEAD_DIM)
        )
        tma_atom_s, tma_tensor_s = cpasync.make_tiled_tma_atom(
            tma_op, kv_scales, cute.make_layout((BLOCK_KV,)), (BLOCK_KV,)
        )
        elem_bytes = a.element_type.width // 8
        kv_bytes = BLOCK_KV * HEAD_DIM * elem_bytes
        self.kv_tx_bytes = (kv_bytes + BLOCK_KV * 4) if self.has_scales else kv_bytes
        self.q_tx_bytes = self.num_q_passes * self.mma_n * HEAD_DIM * elem_bytes

        @cute.struct
        class SharedStorage:
            kv_mbar: cute.struct.MemRange[cutlass.Int64, 2 * self.num_stages * 2]
            q_mbar: cute.struct.MemRange[cutlass.Int64, 2]

        num_tiles = (num_q + self.block_q - 1) // self.block_q
        self.kernel(
            tiled_mma, tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_s, tma_tensor_s,
            weights, row_start, row_end, origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt,
            num_q, seq_len_kv, num_splits, inv_divisor, a_smem_staged, b_smem_staged, SharedStorage,
        ).launch(grid=(num_tiles, num_splits, 1), block=[self.threads_per_cta, 1, 1], min_blocks_per_mp=1,
                 stream=stream)

    @cute.kernel
    def kernel(
        self, tiled_mma: cute.TiledMma, tma_atom_a: cute.CopyAtom, mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom, mB: cute.Tensor, tma_atom_s: cute.CopyAtom, mS: cute.Tensor,
        mW: cute.Tensor, mRowStart: cute.Tensor, mRowEnd: cute.Tensor, mOrigin: cute.Tensor,
        mInvDelta: cute.Tensor, mThBucket: cute.Tensor, mCandVal: cute.Tensor, mCandIdx: cute.Tensor,
        mCandCnt: cute.Tensor, num_q: Int32, seq_len_kv: Int32, num_splits: Int32, inv_divisor: Float32,
        a_smem_staged: cute.ComposedLayout, b_smem_staged: cute.ComposedLayout, SharedStorage: cutlass.Constexpr,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        S, block_q = self.num_stages, self.block_q
        query_start = (gdimx - 1 - bidx) * block_q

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
            if (num_splits > Int32(1)) & (union_hi > union_lo):
                u_lo_b = union_lo // BLOCK_KV
                u_hi_b = (union_hi + BLOCK_KV - 1) // BLOCK_KV
                blks_per_split = (u_hi_b - u_lo_b + num_splits - 1) // num_splits
                split_lo = min((u_lo_b + bidy * blks_per_split) * BLOCK_KV, seq_len_kv)
                split_hi = min((u_lo_b + (bidy + 1) * blks_per_split) * BLOCK_KV, seq_len_kv)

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
        q_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.q_mbar.data_ptr(), num_stages=1, producer_group=prod_group,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8), tx_count=self.q_tx_bytes,
            tidx=tidx, defer_sync=True,
        )
        kv_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
        for r in cutlass.range_constexpr(2):
            pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.kv_mbar.data_ptr() + r * S * 2, num_stages=S, producer_group=prod_group,
                consumer_group=kv_cons_group, tx_count=self.kv_tx_bytes, tidx=tidx, defer_sync=True,
            )
        ring = select_i32((warp_idx >= 4) & (warp_idx != 8), Int32(1), Int32(0))
        kv_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.kv_mbar.data_ptr() + ring * S * 2, num_stages=S, producer_group=prod_group,
            consumer_group=kv_cons_group, tx_count=self.kv_tx_bytes, tidx=tidx, defer_sync=True,
        )

        sKV = smem.allocate_tensor(
            self.a_dtype, a_smem_staged.outer, byte_alignment=1024, swizzle=a_smem_staged.inner
        )
        sQ = smem.allocate_tensor(
            self.b_dtype, b_smem_staged.outer, byte_alignment=1024, swizzle=b_smem_staged.inner
        )
        sScales = None
        if cutlass.const_expr(self.has_scales):
            sScales = smem.allocate_tensor(
                Float32, cute.make_layout((BLOCK_KV, 2 * S), stride=(1, BLOCK_KV)), byte_alignment=128
            )
        sW = None
        if cutlass.const_expr(self.has_weights):
            sW = smem.allocate_tensor(
                Float32, cute.make_layout((block_q, NUM_HEADS), stride=(NUM_HEADS, 1)), byte_alignment=16
            )
        sGate = smem.allocate_tensor(Float32, cute.make_layout((block_q,)), byte_alignment=16)
        sPreGate = None
        if cutlass.const_expr(self.prescale_gate):
            sPreGate = smem.allocate_tensor(Float32, cute.make_layout((block_q,)), byte_alignment=16)
        sWin = smem.allocate_tensor(Int32, cute.make_layout((block_q, 2), stride=(2, 1)), 16)
        sCnt = smem.allocate_tensor(Int32, cute.make_layout((block_q,)), 16)

        if has_work:
            if tidx < block_q:
                row_q = query_start + tidx
                row = min(row_q, num_q - 1)
                if cutlass.const_expr(not self.dense):
                    sCnt[tidx] = Int32(0)
                    g = loose_raw_gate(mInvDelta[row], mOrigin[row], mThBucket[row])
                    sGate[tidx] = g
                    if cutlass.const_expr(self.prescale_gate):
                        g_div = div_rn(g, inv_divisor)
                        g_slack = mul_rn(Float32(2.0**-21), fmax(abs_f32(g_div), Float32(1.0)))
                        sPreGate[tidx] = select_f32(
                            g > Float32(-3.4e38), sub_rn(g_div, g_slack), Float32(float("-inf"))
                        )
                s, e = seq_len_kv, Int32(0)
                if row_q < num_q:
                    s = max(min(mRowStart[row_q], seq_len_kv), split_lo)
                    e = min(min(mRowEnd[row_q], seq_len_kv), split_hi)
                sWin[(tidx, 0)], sWin[(tidx, 1)] = s, e
            if cutlass.const_expr(self.has_weights):
                for idx_w in cutlass.range(tidx, block_q * NUM_HEADS, 384, unroll=1):
                    r_w, h_w = idx_w // NUM_HEADS, idx_w % NUM_HEADS
                    sW[(r_w, h_w)] = mW[(min(query_start + r_w, num_q - 1), h_w)]
            pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)
            pipeline_init_wait(cluster_shape_mn=(1, 1))
            cute.arch.sync_threads()

        gA = cute.local_tile(cute.domain_offset((kv_start, 0, 0), mA), (BLOCK_KV, HEAD_DIM), (None, None, None))
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sKV, 0, 2), cute.group_modes(gA, 0, 2)
        )
        if cutlass.const_expr(self.has_scales):
            gS = cute.local_tile(cute.domain_offset((kv_start,), mS), (BLOCK_KV,), (None,))
            tSsS, tSgS = cpasync.tma_partition(
                tma_atom_s, 0, cute.make_layout(1), cute.group_modes(sScales, 0, 1), gS
            )
        gB = cute.local_tile(
            cute.domain_offset((query_start * NUM_HEADS, 0, 0), mB), (self.mma_n, HEAD_DIM), (None, None, None)
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2), cute.group_modes(gB, 0, 2)
        )

        if warp_idx >= 8:
            cute.arch.setmaxregister_decrease(self.other_regs)
            if has_work & (warp_idx < 10):
                g = warp_idx - 8
                if g == 0:
                    cpasync.prefetch_descriptor(tma_atom_a)
                    cpasync.prefetch_descriptor(tma_atom_b)
                    if cutlass.const_expr(self.has_scales):
                        cpasync.prefetch_descriptor(tma_atom_s)
                    q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    q_pipeline.producer_acquire(q_prod)
                    q_bar = q_pipeline.producer_get_barrier(q_prod)
                    for qp in cutlass.range_constexpr(self.num_q_passes):
                        cute.copy(tma_atom_b, tBgB[(None, qp, 0, 0)], tBsB[(None, qp)], tma_bar_ptr=q_bar)
                kv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, S)
                for t in cutlass.range((num_kv - g + 1) // 2, unroll=1):
                    kv_pipeline.producer_acquire(kv_prod)
                    bar, stage, blk = kv_pipeline.producer_get_barrier(kv_prod), g * S + kv_prod.index, 2 * t + g
                    cute.copy(tma_atom_a, tAgA[(None, blk, 0, 0)], tAsA[(None, stage)], tma_bar_ptr=bar)
                    if cutlass.const_expr(self.has_scales):
                        cute.copy(tma_atom_s, tSgS[(None, blk)], tSsS[(None, stage)], tma_bar_ptr=bar)
                    kv_prod.advance()
        else:
            cute.arch.setmaxregister_increase(self.math_regs)
            if not has_work:
                if cutlass.const_expr(self.single_split):
                    if tidx < block_q:
                        row_q = query_start + tidx
                        if row_q < num_q:
                            store_global_b32(
                                mCandCnt.iterator.toint() + cutlass.Int64(row_q) * cutlass.Int64(4), Int32(0)
                            )
            else:
                self._math(
                    tiled_mma, sKV, sQ, sW, sScales, sGate, sPreGate, sWin, sCnt, q_pipeline, kv_pipeline,
                    num_kv, kv_start, cover_lo, cover_hi, query_start, num_q, inv_divisor,
                    tidx, warp_idx, mCandVal, mCandIdx, mCandCnt,
                )
                if cutlass.const_expr(self.single_split):
                    cute.arch.barrier(barrier_id=1, number_of_threads=256)
                    if tidx < block_q:
                        row_q = query_start + tidx
                        if row_q < num_q:
                            store_global_b32(
                                mCandCnt.iterator.toint() + cutlass.Int64(row_q) * cutlass.Int64(4), sCnt[tidx]
                            )

    @cute.jit
    def _issue_wgmma(self, tiled_mma, acc, tCrA, tCrB, num_k: cutlass.Constexpr, stage, qp: cutlass.Constexpr):
        warpgroup.fence()
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        mma_atom.set(warpgroup.Field.ACCUMULATE, False)
        for k in cutlass.range_constexpr(num_k):
            cute.gemm(mma_atom, acc, tCrA[None, None, k, stage], tCrB[None, None, k, qp], acc)
            mma_atom.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.commit_group()

    @cute.jit
    def _issue_kv_wgmma(
        self, tiled_mma, acc, tCrA, tCrB, num_k: cutlass.Constexpr, kv_pipeline, kv_cons, g, t, count_other,
    ):
        """Wait for block t's KV stage and issue its pass-0 WGMMA in ping-pong turn; returns the stage."""
        kv_pipeline.consumer_wait(kv_cons)
        stage = g * self.num_stages + kv_cons.index
        if cutlass.const_expr(self.pingpong and self.num_q_passes == 1):
            if (g == 1) | (t > 0):
                cute.arch.barrier(barrier_id=2 + g, number_of_threads=256)
        self._issue_wgmma(tiled_mma, acc, tCrA, tCrB, num_k, stage, 0)
        if cutlass.const_expr(self.pingpong and self.num_q_passes == 1):
            if t + g < count_other:
                cute.arch.barrier_arrive(barrier_id=3 - g, number_of_threads=256)
        return stage

    @cute.jit
    def _score_pass(
        self, acc, sW, sGate, sPreGate, sWin, pass_base: cutlass.Constexpr,
        interior, my_key, scale_mul, is_odd, row_parity, h_base,
    ):
        """Branchless reduction of all n_groups from WGMMA acc into (raws, take_bits) so acc frees cleanly."""
        zero_f = Float32(0.0)
        raws = []
        take_bits = cutlass.Uint32(0)
        for i in cutlass.range_constexpr(self.n_groups):
            rl = pass_base + 2 * i + row_parity
            a0, a1 = fmax(acc[4 * i], zero_f), fmax(acc[4 * i + 1], zero_f)
            b0, b1 = fmax(acc[4 * i + 2], zero_f), fmax(acc[4 * i + 3], zero_f)
            if cutlass.const_expr(self.has_weights):
                w0, w1 = sW[(rl, h_base)], sW[(rl, h_base + 1)]
                p0, p1 = fma_rn(a1, w1, mul_rn(a0, w0)), fma_rn(b1, w1, mul_rn(b0, w0))
            else:
                p0, p1 = add_rn(a0, a1), add_rn(b0, b1)
            keep = select_f32(is_odd, p1, p0)
            other = cute.arch.shuffle_sync_bfly(select_f32(is_odd, p0, p1), offset=1)
            raw = add_rn(keep, other)
            if cutlass.const_expr((self.has_scales or self.has_divisor) and not self.prescale_gate):
                raw = mul_rn(raw, scale_mul)
            raws.append(raw)
            if cutlass.const_expr(not self.dense):
                fast_gate = sPreGate[rl] if self.prescale_gate else sGate[rl]
                in_win = interior | ((my_key >= sWin[(rl, 0)]) & (my_key < sWin[(rl, 1)]))
                take = (raw > fast_gate) & in_win
                take_bits = take_bits | cutlass.Uint32(select_i32(take, Int32(1 << i), Int32(0)))
        return raws, take_bits

    @cute.jit
    def _emit_pass(
        self, raws, take_bits, pass_base: cutlass.Constexpr, interior, my_key, query_start, num_q, inv_divisor,
        lane, row_parity, lt_mask, sGate, sWin, scnt_addr, cand_cap,
        tile_val_base, tile_idx_base, tile_cnt_base, val_row_bytes, idx_row_bytes,
    ):
        """Emit dense scores or sparse hits of one Q pass while the next WGMMA executes on Tensor Cores."""
        if cutlass.const_expr(self.dense):
            key_bytes = cutlass.Int64(my_key) * cutlass.Int64(4)
            dense_base = tile_val_base + cutlass.Int64(pass_base + row_parity) * val_row_bytes + key_bytes
            dense_step = val_row_bytes + val_row_bytes
            for i in cutlass.range_constexpr(self.n_groups):
                rl = pass_base + 2 * i + row_parity
                addr = dense_base + cutlass.Int64(i) * dense_step
                if interior:
                    store_global_b32(addr, fp32_to_i32_bits(raws[i]))
                else:
                    row_g = query_start + rl
                    inside = (row_g < num_q) & (my_key >= sWin[(rl, 0)]) & (my_key < sWin[(rl, 1)])
                    store_global_b32_if(inside, addr, fp32_to_i32_bits(raws[i]))
        else:
            if cutlass.Uint32(cute.arch.vote_ballot_sync(take_bits != cutlass.Uint32(0))) != cutlass.Uint32(0):
                for i in cutlass.range_constexpr(self.n_groups):
                    take = ((take_bits >> cutlass.Uint32(i)) & cutlass.Uint32(1)) != cutlass.Uint32(0)
                    b_all = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                    if b_all != cutlass.Uint32(0):
                        rl = pass_base + 2 * i + row_parity
                        sc_out = raws[i]
                        if cutlass.const_expr(self.prescale_gate):
                            sc_out = mul_rn(raws[i], inv_divisor)
                            take = take & (sc_out > sGate[rl])
                            b_all = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                        if b_all != cutlass.Uint32(0):
                            m_even = b_all & cutlass.Uint32(0x33333333)
                            m_odd = b_all & cutlass.Uint32(0xCCCCCCCC)
                            r_even = pass_base + 2 * i
                            lane_base = Int32(0)
                            for p_idx, p_lane, p_mask in ((0, 0, m_even), (1, 2, m_odd)):
                                if (lane == p_lane) & (p_mask != cutlass.Uint32(0)):
                                    cnt = Int32(cute.arch.popc(p_mask))
                                    if cutlass.const_expr(self.single_split):
                                        lane_base = atomic_add_shared_i32(
                                            scnt_addr + Int32((r_even + p_idx) * 4), cnt
                                        )
                                    else:
                                        lane_base = atomic_add_global_i32(
                                            tile_cnt_base + cutlass.Int64((r_even + p_idx) * 4), cnt,
                                        )
                            base = cute.arch.shuffle_sync(lane_base, row_parity * 2)
                            if take:
                                my_m = cutlass.Uint32(select_i32(row_parity != 0, Int32(m_odd), Int32(m_even)))
                                pos = base + Int32(cute.arch.popc(my_m & lt_mask))
                                if pos < cand_cap:
                                    rl64 = cutlass.Int64(rl)
                                    pos_bytes = cutlass.Int64(pos) * cutlass.Int64(4)
                                    store_global_b32(
                                        tile_val_base + rl64 * val_row_bytes + pos_bytes,
                                        fp32_to_i32_bits(-sc_out),
                                    )
                                    store_global_b32(
                                        tile_idx_base + rl64 * idx_row_bytes + pos_bytes,
                                        my_key,
                                    )

    @cute.jit
    def _math(
        self, tiled_mma, sKV, sQ, sW, sScales, sGate, sPreGate, sWin, sCnt, q_pipeline, kv_pipeline,
        num_kv, kv_start, cover_lo, cover_hi, query_start, num_q, inv_divisor,
        tidx, warp_idx, mCandVal, mCandIdx, mCandCnt,
    ):
        S, g = self.num_stages, warp_idx // 4
        lane, warp_in_wg = tidx % 32, warp_idx % 4
        thr_mma = tiled_mma.get_slice(tidx % 128)
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sKV))
        tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sQ))
        acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((BLOCK_KV, self.mma_n)), Float32)
        num_k = cute.size(tCrA.shape[2])

        cand_cap = mCandVal.layout.shape[1]
        val_row_bytes = make_warp_uniform_i64(mCandVal.layout.stride[0] * cutlass.Int64(4))
        idx_row_bytes = make_warp_uniform_i64(mCandIdx.layout.stride[0] * cutlass.Int64(4))
        tile_val_base = make_warp_uniform_i64(
            mCandVal.iterator.toint() + cutlass.Int64(query_start) * val_row_bytes
        )
        tile_idx_base = make_warp_uniform_i64(
            mCandIdx.iterator.toint() + cutlass.Int64(query_start) * idx_row_bytes
        )
        tile_cnt_base = make_warp_uniform_i64(
            mCandCnt.iterator.toint() + cutlass.Int64(query_start) * cutlass.Int64(4)
        )
        scnt_addr = sCnt.iterator.toint()

        lt_mask = lanemask_lt()
        is_odd = (lane & 1) != 0
        row_parity = (lane >> 1) & 1
        h_base = (lane & 1) * 2
        my_key_off = 16 * warp_in_wg + (lane >> 2) + (lane & 1) * 8

        q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, S)
        q_pipeline.consumer_wait(q_cons)

        # Software-pipelined WGMMA loop for block_q=32 (acc=64 + raws=16 -> STACK:0 on sm_90a):
        # issues block t+1's WGMMA before emitting block t's hits (matching ScanSm90).
        # For block_q in {64, 128} (acc=128 regs), ping-pong across the two warpgroups already overlaps
        # WGMMA with scoring/emission without spilling raws[32] across the 128-reg WGMMA accumulator.
        count = (num_kv - g + 1) // 2
        count_other = (num_kv - (1 - g) + 1) // 2
        if cutlass.const_expr(self.block_q == 32):
            stage = Int32(0)
            if count > 0:
                stage = self._issue_kv_wgmma(
                    tiled_mma, acc, tCrA, tCrB, num_k, kv_pipeline, kv_cons, g, Int32(0), count_other
                )
            for t in cutlass.range(count, unroll=1):
                blk = 2 * t + g
                blk_lo = kv_start + blk * BLOCK_KV
                my_key = blk_lo + my_key_off
                interior = cute.arch.make_warp_uniform(
                    Int32((blk_lo >= cover_lo) & (blk_lo + BLOCK_KV <= cover_hi))
                ) != Int32(0)

                warpgroup.wait_group(0)
                my_scale = Float32(1.0)
                if cutlass.const_expr(self.has_scales):
                    my_scale = sScales[(my_key_off, stage)]
                kv_pipeline.consumer_release(kv_cons)
                kv_cons.advance()
                scale_mul = mul_rn(my_scale, inv_divisor) if (self.has_scales and self.has_divisor) else (
                    my_scale if self.has_scales else (inv_divisor if self.has_divisor else Float32(1.0))
                )
                raws, take_bits = self._score_pass(
                    acc, sW, sGate, sPreGate, sWin, 0, interior, my_key, scale_mul, is_odd, row_parity, h_base
                )
                if t + 1 < count:
                    stage = self._issue_kv_wgmma(
                        tiled_mma, acc, tCrA, tCrB, num_k, kv_pipeline, kv_cons, g, t + 1, count_other
                    )
                self._emit_pass(
                    raws, take_bits, 0, interior, my_key, query_start, num_q, inv_divisor,
                    lane, row_parity, lt_mask, sGate, sWin, scnt_addr, cand_cap,
                    tile_val_base, tile_idx_base, tile_cnt_base, val_row_bytes, idx_row_bytes,
                )
        else:
            zero_f = Float32(0.0)
            for t in cutlass.range(count, unroll=1):
                blk = 2 * t + g
                blk_lo = kv_start + blk * BLOCK_KV
                my_key = blk_lo + my_key_off
                interior = cute.arch.make_warp_uniform(
                    Int32((blk_lo >= cover_lo) & (blk_lo + BLOCK_KV <= cover_hi))
                ) != Int32(0)

                kv_pipeline.consumer_wait(kv_cons)
                stage = g * S + kv_cons.index
                my_scale = Float32(1.0)
                if cutlass.const_expr(self.has_scales):
                    my_scale = sScales[(my_key_off, stage)]
                scale_mul = mul_rn(my_scale, inv_divisor) if (self.has_scales and self.has_divisor) else (
                    my_scale if self.has_scales else (inv_divisor if self.has_divisor else Float32(1.0))
                )

                for qp in cutlass.range_constexpr(self.num_q_passes):
                    if cutlass.const_expr(self.pingpong and self.num_q_passes == 1):
                        if (g == 1) | (t > 0):
                            cute.arch.barrier(barrier_id=2 + g, number_of_threads=256)
                    self._issue_wgmma(tiled_mma, acc, tCrA, tCrB, num_k, stage, qp)
                    if cutlass.const_expr(self.pingpong and self.num_q_passes == 1):
                        if t + g < count_other:
                            cute.arch.barrier_arrive(barrier_id=3 - g, number_of_threads=256)
                    warpgroup.wait_group(0)
                    if qp == self.num_q_passes - 1:
                        kv_pipeline.consumer_release(kv_cons)
                        kv_cons.advance()

                    pass_base = qp * self.pass_rows
                    key_bytes = cutlass.Int64(my_key) * cutlass.Int64(4)
                    dense_base = tile_val_base + cutlass.Int64(pass_base + row_parity) * val_row_bytes + key_bytes
                    dense_step = val_row_bytes + val_row_bytes
                    for i in cutlass.range_constexpr(self.n_groups):
                        rl = pass_base + 2 * i + row_parity
                        a0, a1 = fmax(acc[4 * i], zero_f), fmax(acc[4 * i + 1], zero_f)
                        b0, b1 = fmax(acc[4 * i + 2], zero_f), fmax(acc[4 * i + 3], zero_f)
                        if cutlass.const_expr(self.has_weights):
                            w0, w1 = sW[(rl, h_base)], sW[(rl, h_base + 1)]
                            p0, p1 = fma_rn(a1, w1, mul_rn(a0, w0)), fma_rn(b1, w1, mul_rn(b0, w0))
                        else:
                            p0, p1 = add_rn(a0, a1), add_rn(b0, b1)
                        keep = select_f32(is_odd, p1, p0)
                        other = cute.arch.shuffle_sync_bfly(select_f32(is_odd, p0, p1), offset=1)
                        raw = add_rn(keep, other)
                        if cutlass.const_expr((self.has_scales or self.has_divisor) and not self.prescale_gate):
                            raw = mul_rn(raw, scale_mul)

                        if cutlass.const_expr(self.dense):
                            addr = dense_base + cutlass.Int64(i) * dense_step
                            if interior:
                                store_global_b32(addr, fp32_to_i32_bits(raw))
                            else:
                                row_g = query_start + rl
                                inside = (row_g < num_q) & (my_key >= sWin[(rl, 0)]) & (my_key < sWin[(rl, 1)])
                                store_global_b32_if(inside, addr, fp32_to_i32_bits(raw))
                        else:
                            fast_gate = sPreGate[rl] if self.prescale_gate else sGate[rl]
                            in_win = interior | ((my_key >= sWin[(rl, 0)]) & (my_key < sWin[(rl, 1)]))
                            take = (raw > fast_gate) & in_win
                            b_all = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                            if b_all != cutlass.Uint32(0):
                                sc_out = raw
                                if cutlass.const_expr(self.prescale_gate):
                                    sc_out = mul_rn(raw, inv_divisor)
                                    take = take & (sc_out > sGate[rl])
                                    b_all = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                                if b_all != cutlass.Uint32(0):
                                    m_even = b_all & cutlass.Uint32(0x33333333)
                                    m_odd = b_all & cutlass.Uint32(0xCCCCCCCC)
                                    r_even = pass_base + 2 * i
                                    lane_base = Int32(0)
                                    for p_idx, p_lane, p_mask in ((0, 0, m_even), (1, 2, m_odd)):
                                        if (lane == p_lane) & (p_mask != cutlass.Uint32(0)):
                                            cnt = Int32(cute.arch.popc(p_mask))
                                            if cutlass.const_expr(self.single_split):
                                                lane_base = atomic_add_shared_i32(
                                                    scnt_addr + Int32((r_even + p_idx) * 4), cnt
                                                )
                                            else:
                                                lane_base = atomic_add_global_i32(
                                                    tile_cnt_base + cutlass.Int64((r_even + p_idx) * 4), cnt,
                                                )
                                    base = cute.arch.shuffle_sync(lane_base, row_parity * 2)
                                    if take:
                                        my_m = cutlass.Uint32(select_i32(row_parity != 0, Int32(m_odd), Int32(m_even)))
                                        pos = base + Int32(cute.arch.popc(my_m & lt_mask))
                                        if pos < cand_cap:
                                            rl64 = cutlass.Int64(rl)
                                            pos_bytes = cutlass.Int64(pos) * cutlass.Int64(4)
                                            store_global_b32(
                                                tile_val_base + rl64 * val_row_bytes + pos_bytes,
                                                fp32_to_i32_bits(-sc_out),
                                            )
                                            store_global_b32(
                                                tile_idx_base + rl64 * idx_row_bytes + pos_bytes,
                                                my_key,
                                            )

        q_pipeline.consumer_release(q_cons)
        q_cons.advance()
