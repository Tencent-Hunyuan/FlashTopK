"""Per-head activation rates on the planner's sampled keys."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05

from .common import HEAD_DIM, NUM_HEADS, abs_f32, select_f32, select_i32
from .prologue import EST_GROUP, PLAN_SAMPLES
from .scan_sm100 import named_barrier_sync_unaligned

# Persistent SM100 CTA geometry:
# - Structural/layout-derived: KEYS=128 matches tcgen05 UMMA M-tile so PLAN_SAMPLES=256 splits cleanly into
#   SAMPLE_TILES=2 TMEM tiles; ROWS=8 -> COLUMNS=ROWS*NUM_HEADS=256 hits SM100's maximum UMMA N-width
#   (2x baseline ROWS=4, N=128); THREADS=256 (2 warpgroups of 128) pairs 1:1 with the 2 TMEM tiles for parallel
#   LDTM.x32 epilogue readout.
# - Empirical (B200 16-rep symmetric ABBA, Exp 3D, bit-exact rates & seg_masks): moving R4/T128 non-persistent ->
#   R8/T256 non-persistent cuts 32K global time -21.1%..-21.6% (BF16 0.2850->0.2249 ms, FP8 0.2645->0.2074 ms);
#   persistent CTAs (launch.py: min(groups, sm_count)) amortize the 256-key TMA load once/SM (-13.6%..-26.8% further
#   across all 6 32K workloads); Q_STAGES=2 double-buffering overlaps next-group Q TMA with UMMA (BF16 global
#   0.1646->0.1604 ms [-43.7% vs base, 1.78x], FP8 global 0.1569 ms [-40.7% vs base, 1.69x], BF16 s16/s32
#   0.2637/0.2390 ms, FP8 s16/s32 0.2544/0.2295 ms; at 512 rows < sm_count, 0.0151/0.0133 vs 0.0125/0.0122 ms base).
ROWS = 8
KEYS = 128
COLUMNS = ROWS * NUM_HEADS
THREADS = 256
SAMPLE_TILES = PLAN_SAMPLES // KEYS
Q_STAGES = 2


class PlanHeadActivity:
    def __init__(self, bf16, estimate, seg_count=0):
        assert seg_count in (0, 16, 32), f"PlanHeadActivity supports seg_count in (0, 16, 32), got {seg_count}"
        self.bf16 = bf16
        self.estimate = estimate
        self.seg_count = seg_count
        self.compute_seg = seg_count > 0
        # Noise-filtered SNR threshold: sum(d) > tau * sum(|d|) <=> sum(d - tau*|d|) > 0, i.e.
        # positive-to-negative dot-product energy ratio > (1+tau)/(1-tau) ~= 2.08 at tau=0.35.
        # B200 same-version calibration across all 6 (16/32-seg x FP8/BF16 K=128 & BF16 K=64) paths + BF16 adapt
        # (Exp 3B, 84 cases + 12 controls): unified tau=0.35 ranked #1 overall (5678.41 ms vs count 5720.50,
        # tau=0.00 5698.32, 0.15 5682.55, 0.25 5688.83, 0.45 5690.59 ms; #1 on BF16 K=64 S16 at 367.34 ms / u=0.2629,
        # -19.5 ms vs count on BF16 K=64 S32; 0/12 control false enables).
        self.seg_tau = 0.35

    @cute.jit
    def __call__(
        self, q: cute.Tensor, keys: cute.Tensor, cols: cute.Tensor, starts: cute.Tensor, ends: cute.Tensor,
        rates: cute.Tensor, seg_masks: cute.Tensor, flag: cute.Tensor, seg_flag: cute.Tensor,
        rows: Int32, groups: Int32, num_ctas: Int32, stride: Int32, skip_est: Int32, gated: Int32, seg_mode: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(not self.bf16):
            q = cute.recast_tensor(q, cutlass.Float8E4M3FN)
            keys = cute.recast_tensor(keys, cutlass.Float8E4M3FN)
        q = cute.make_tensor(q.iterator, cute.append(q.layout, cute.make_layout(1, stride=0)))
        keys = cute.make_tensor(keys.iterator, cute.append(keys.layout, cute.make_layout(1, stride=0)))
        major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        mma = sm100_utils.make_trivial_tiled_mma(
            keys.element_type, q.element_type, major, major, Float32, tcgen05.CtaGroup.ONE, (KEYS, COLUMNS),
        )
        tile = (KEYS, COLUMNS, HEAD_DIM)
        cluster_shape = (1, 1)
        cluster = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
        ka = sm100_utils.make_smem_layout_a(mma, tile, keys.element_type, SAMPLE_TILES)
        qb = sm100_utils.make_smem_layout_b(mma, tile, q.element_type, Q_STAGES)
        k_atom, k_tma = cute.nvgpu.make_tiled_tma_atom_A(
            sm100_utils.cluster_shape_to_tma_atom_A(cluster_shape, mma.thr_id),
            keys, cute.slice_(ka, (None, None, None, 0)), tile, mma, cluster.shape,
        )
        q_atom, q_tma = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B(cluster_shape, mma.thr_id),
            q, cute.slice_(qb, (None, None, None, 0)), tile, mma, cluster.shape,
        )
        elem_bytes = q.element_type.width // 8
        self.k_tma_bytes = SAMPLE_TILES * KEYS * HEAD_DIM * elem_bytes
        self.q_tma_bytes = COLUMNS * HEAD_DIM * elem_bytes
        self.dtype = q.element_type

        @cute.struct
        class Shared:
            arrivals: cute.struct.MemRange[Int64, 1 + Q_STAGES + SAMPLE_TILES]
            tmem_addr: Int32

        self.kernel(
            mma, tile, ka, qb, k_atom, k_tma, q_atom, q_tma, cols, starts, ends, rates, seg_masks, flag, seg_flag,
            rows, groups, stride, skip_est, gated, seg_mode, Shared,
        ).launch(grid=(num_ctas, 1, 1), block=(THREADS, 1, 1), min_blocks_per_mp=1, stream=stream)

    @cute.kernel
    def kernel(
        self, mma: cute.TiledMma, tile: cutlass.Constexpr, ka: cute.ComposedLayout, qb: cute.ComposedLayout,
        k_atom: cute.CopyAtom, k_tma: cute.Tensor, q_atom: cute.CopyAtom, q_tma: cute.Tensor, cols: cute.Tensor,
        starts: cute.Tensor, ends: cute.Tensor, rates: cute.Tensor, seg_masks: cute.Tensor, flag: cute.Tensor,
        seg_flag: cute.Tensor, rows: Int32, groups: Int32, stride: Int32, skip_est: Int32, gated: Int32,
        seg_mode: Int32, Shared: cutlass.Constexpr,
    ):
        block, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        half = cute.arch.make_warp_uniform(warp >> Int32(2))
        epi_tidx = tid & Int32(127)
        lane = cute.arch.lane_idx()
        sub = lane >> Int32(3 if self.seg_count == 32 else 4)
        group_tiles = EST_GROUP // ROWS

        enabled = cutlass.Boolean(True)
        if cutlass.const_expr(not self.estimate):
            if gated != 0:
                enabled = flag[0] != 0
            if seg_mode > 0:
                enabled = enabled & (seg_flag[0] != 0)
            elif seg_mode < 0:
                enabled = enabled & (seg_flag[0] == 0)

        if enabled:
            cur_blk = block
            cur_row = rows
            while (cur_blk < groups) & (cur_row >= rows):
                if cutlass.const_expr(self.estimate):
                    fr = ((cur_blk // group_tiles) * stride * group_tiles + cur_blk % group_tiles) * ROWS
                else:
                    fr = cur_blk * ROWS
                ok = fr < rows
                if cutlass.const_expr(not self.estimate):
                    if (skip_est != 0) & (((fr // EST_GROUP) % stride) == Int32(0)):
                        ok = cutlass.Boolean(False)
                if ok:
                    cur_row = fr
                else:
                    cur_blk = cur_blk + gdim

            if cur_row < rows:
                smem = utils.SmemAllocator()
                storage = smem.allocate(Shared)
                bar_k = storage.arrivals.data_ptr()
                bar_q = bar_k + 1
                bar_mma = bar_q + Q_STAGES
                sk = smem.allocate_tensor(self.dtype, ka.outer, 128, swizzle=ka.inner)
                sq = smem.allocate_tensor(self.dtype, qb.outer, 128, swizzle=qb.inner)
                active = smem.allocate_tensor(Int32, cute.make_layout((8, COLUMNS), stride=(COLUMNS, 1)), 16)
                counts = smem.allocate_tensor(Int32, cute.make_layout((8, ROWS), stride=(ROWS, 1)), 16)
                if cutlass.const_expr(self.compute_seg):
                    seg_mask_s = smem.allocate_tensor(
                        Int32, cute.make_layout((ROWS, self.seg_count), stride=(self.seg_count, 1)), 16
                    )
                    seg_cnt_s = smem.allocate_tensor(
                        Int32, cute.make_layout((ROWS, self.seg_count), stride=(self.seg_count, 1)), 16
                    )
                if tid == 0:
                    for i in cutlass.range_constexpr(1 + Q_STAGES + SAMPLE_TILES):
                        cute.arch.mbarrier_init(bar_k + i, 1)
                    cute.arch.mbarrier_init_fence()
                cute.arch.sync_threads()

                thread_mma = mma.get_slice(0)
                ak = mma.make_fragment_A(sk)
                bq = mma.make_fragment_B(sq)
                acc = mma.make_fragment_C(cute.append(mma.partition_shape_C((KEYS, COLUMNS)), SAMPLE_TILES))
                tmem = utils.TmemAllocator(
                    storage.tmem_addr, allocator_warp_id=0, is_two_cta=False,
                    barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS),
                )
                tmem.allocate(utils.get_num_tmem_alloc_cols(acc))
                named_barrier_sync_unaligned(THREADS)
                tmem_ptr = tmem.retrieve_ptr(Float32)
                accumulators = cute.make_tensor(tmem_ptr, acc.layout)

                gk = cute.local_tile(k_tma, cute.slice_(tile, (None, 0, None)), (None, 0, 0))
                gq = cute.local_tile(q_tma, cute.slice_(tile, (0, None, None)), (None, 0, 0))
                dst_k, src_k = cpasync.tma_partition(
                    k_atom, 0, cute.make_layout(1), cute.group_modes(sk, 0, 3),
                    cute.group_modes(thread_mma.partition_A(gk), 0, 3),
                )
                dst_q, src_q = cpasync.tma_partition(
                    q_atom, 0, cute.make_layout(1), cute.group_modes(sq, 0, 3),
                    cute.group_modes(thread_mma.partition_B(gq), 0, 3),
                )

                # Load all 256 sample keys once per persistent CTA, plus the first Q tile into stage 0.
                if warp == 0:
                    if lane == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_k, self.k_tma_bytes)
                        cute.arch.mbarrier_arrive_and_expect_tx(bar_q, self.q_tma_bytes)
                    cute.arch.sync_warp()
                    for h_idx in cutlass.range_constexpr(SAMPLE_TILES):
                        cute.copy(k_atom, src_k[(None, h_idx)], dst_k[(None, h_idx)], tma_bar_ptr=bar_k)
                    cute.copy(q_atom, src_q[(None, cur_row // ROWS)], dst_q[(None, 0)], tma_bar_ptr=bar_q)
                    cute.arch.mbarrier_wait(bar_k, 0)

                readout = (KEYS, NUM_HEADS)
                load_op = sm100_utils.get_tmem_load_op(
                    tile, utils.LayoutEnum.ROW_MAJOR, Float32, Float32, readout, False,
                )
                fragment = cute.flat_divide(accumulators[((None, None), 0, 0, None)], readout)
                copy = tcgen05.make_tmem_copy(load_op, fragment[(None, None, 0, 0, 0)])
                thread_copy = copy.get_slice(epi_tidx)
                src = thread_copy.partition_S(fragment)
                coords = thread_copy.partition_D(cute.make_identity_tensor(readout))
                regs = cute.make_rmem_tensor_like(coords, Float32)
                sample = coords[0][0]
                k = cols[half * KEYS + sample]
                if cutlass.const_expr(self.seg_count == 32):
                    seg = warp * Int32(4) + sub
                else:
                    seg = warp * Int32(2) + sub
                zero = Float32(0.0)
                tau = Float32(self.seg_tau)

                active_idx = Int32(0)
                while cur_row < rows:
                    next_blk = cur_blk + gdim
                    next_row = rows
                    while (next_blk < groups) & (next_row >= rows):
                        if cutlass.const_expr(self.estimate):
                            fr = ((next_blk // group_tiles) * stride * group_tiles + next_blk % group_tiles) * ROWS
                        else:
                            fr = next_blk * ROWS
                        ok = fr < rows
                        if cutlass.const_expr(not self.estimate):
                            if (skip_est != 0) & (((fr // EST_GROUP) % stride) == Int32(0)):
                                ok = cutlass.Boolean(False)
                        if ok:
                            next_row = fr
                        else:
                            next_blk = next_blk + gdim

                    stage = active_idx & Int32(1)
                    q_ph = (active_idx >> Int32(1)) & Int32(1)
                    mma_ph = active_idx & Int32(1)

                    if warp == 0:
                        cute.arch.mbarrier_wait(bar_q + stage, q_ph)
                        for h_idx in cutlass.range_constexpr(SAMPLE_TILES):
                            dst = accumulators[(None, None, None, h_idx)]
                            mma.set(tcgen05.Field.ACCUMULATE, False)
                            for step in cutlass.range_constexpr(cute.size(ak.shape[2])):
                                cute.gemm(
                                    mma, dst, ak[(None, None, step, h_idx)], bq[(None, None, step, stage)], dst
                                )
                                mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(bar_mma + h_idx)
                        if next_row < rows:
                            nstage = stage ^ Int32(1)
                            if lane == 0:
                                cute.arch.mbarrier_arrive_and_expect_tx(bar_q + nstage, self.q_tma_bytes)
                            cute.arch.sync_warp()
                            cute.copy(
                                q_atom, src_q[(None, next_row // ROWS)], dst_q[(None, nstage)],
                                tma_bar_ptr=bar_q + nstage,
                            )

                    cute.arch.mbarrier_wait(bar_mma + half, mma_ph)
                    cute.arch.sync_warp()
                    for row in cutlass.range_constexpr(ROWS):
                        r = min(cur_row + row, rows - 1)
                        inside = (k >= starts[r]) & (k < ends[r])
                        in_ballot = cute.arch.vote_ballot_sync(inside)
                        n = Int32(cute.arch.popc(in_ballot))
                        if lane == 0:
                            counts[(warp, row)] = n
                        if cutlass.const_expr(self.seg_count == 32):
                            if (lane & Int32(7)) == Int32(0):
                                seg_cnt_s[(row, seg)] = Int32(
                                    cute.arch.popc((in_ballot >> cutlass.Uint32(sub * Int32(8))) & cutlass.Uint32(0xFF))
                                )
                        elif cutlass.const_expr(self.compute_seg):
                            if (lane & Int32(15)) == Int32(0):
                                seg_cnt_s[(row, seg)] = Int32(
                                    cute.arch.popc(
                                        (in_ballot >> cutlass.Uint32(sub * Int32(16))) & cutlass.Uint32(0xFFFF)
                                    )
                                )
                        cute.copy(copy, src[(None, None, None, 0, row, half)], regs)
                        dots = regs.load()
                        mask_sub = Int32(0)
                        for h in cutlass.range_constexpr(NUM_HEADS):
                            dval = dots[h]
                            positive = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(inside & (dval > zero))))
                            head_local = coords[h][1]
                            if lane == 0:
                                active[(warp, row * NUM_HEADS + head_local)] = positive
                            if cutlass.const_expr(self.compute_seg):
                                sval = select_f32(inside, dval - tau * abs_f32(dval), zero)
                                sval = sval + cute.arch.shuffle_sync_bfly(sval, 1)
                                sval = sval + cute.arch.shuffle_sync_bfly(sval, 2)
                                sval = sval + cute.arch.shuffle_sync_bfly(sval, 4)
                                if cutlass.const_expr(self.seg_count == 16):
                                    sval = sval + cute.arch.shuffle_sync_bfly(sval, 8)
                                mask_sub = mask_sub | select_i32(sval > zero, Int32(1) << head_local, Int32(0))
                        if cutlass.const_expr(self.seg_count == 32):
                            if (lane & Int32(7)) == Int32(0):
                                seg_mask_s[(row, seg)] = mask_sub
                        elif cutlass.const_expr(self.compute_seg):
                            if (lane & Int32(15)) == Int32(0):
                                seg_mask_s[(row, seg)] = mask_sub

                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_threads()

                    # Each warp (0..7) owns one query row (cur_row + warp) and lane (0..31) owns head/segment.
                    gr = cur_row + warp
                    den = Int32(0)
                    num = Int32(0)
                    for w in cutlass.range_constexpr(8):
                        den += counts[(w, warp)]
                        num += active[(w, tid)]
                    rate = Float32(0.5)
                    if den != 0:
                        rate = Float32(num) / Float32(den)
                    if gr < rows:
                        rates[(gr, lane)] = rate
                    if cutlass.const_expr(self.compute_seg):
                        gmask = Int32(cute.arch.vote_ballot_sync(rate >= Float32(0.5)))
                        if (gr < rows) & (lane < Int32(self.seg_count)):
                            m_out = select_i32(seg_cnt_s[(warp, lane)] > Int32(0), seg_mask_s[(warp, lane)], gmask)
                            seg_masks[(gr, lane)] = m_out

                    cute.arch.sync_threads()
                    cur_blk = next_blk
                    cur_row = next_row
                    active_idx = active_idx + Int32(1)

                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)
