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

from .common import HEAD_DIM, NUM_HEADS
from .prologue import EST_GROUP, PLAN_SAMPLES
from .scan_sm100 import named_barrier_sync_unaligned

ROWS = 4
KEYS = 128
COLUMNS = ROWS * NUM_HEADS
THREADS = 128
SAMPLE_TILES = PLAN_SAMPLES // KEYS


class PlanHeadActivity:
    def __init__(self, bf16, estimate):
        self.bf16 = bf16
        self.estimate = estimate

    @cute.jit
    def __call__(
        self, q: cute.Tensor, keys: cute.Tensor, cols: cute.Tensor, starts: cute.Tensor, ends: cute.Tensor,
        rates: cute.Tensor, flag: cute.Tensor, rows: Int32, groups: Int32, stride: Int32, skip_est: Int32,
        gated: Int32, stream: cuda.CUstream,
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
        qb = sm100_utils.make_smem_layout_b(mma, tile, q.element_type, 1)
        k_atom, k_tma = cute.nvgpu.make_tiled_tma_atom_A(
            sm100_utils.cluster_shape_to_tma_atom_A(cluster_shape, mma.thr_id),
            keys, cute.slice_(ka, (None, None, None, 0)), tile, mma, cluster.shape,
        )
        q_atom, q_tma = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B(cluster_shape, mma.thr_id),
            q, cute.slice_(qb, (None, None, None, 0)), tile, mma, cluster.shape,
        )
        self.tma_bytes = (SAMPLE_TILES * KEYS + COLUMNS) * HEAD_DIM * (q.element_type.width // 8)
        self.dtype = q.element_type

        @cute.struct
        class Shared:
            arrivals: cute.struct.MemRange[Int64, 1 + SAMPLE_TILES]
            tmem_addr: Int32

        self.kernel(
            mma, tile, ka, qb, k_atom, k_tma, q_atom, q_tma, cols, starts, ends, rates, flag,
            rows, stride, skip_est, gated, Shared,
        ).launch(grid=(groups, 1, 1), block=(THREADS, 1, 1), min_blocks_per_mp=1, stream=stream)

    @cute.kernel
    def kernel(
        self, mma: cute.TiledMma, tile: cutlass.Constexpr, ka: cute.ComposedLayout, qb: cute.ComposedLayout,
        k_atom: cute.CopyAtom, k_tma: cute.Tensor, q_atom: cute.CopyAtom, q_tma: cute.Tensor, cols: cute.Tensor,
        starts: cute.Tensor, ends: cute.Tensor, rates: cute.Tensor, flag: cute.Tensor, rows: Int32, stride: Int32,
        skip_est: Int32, gated: Int32, Shared: cutlass.Constexpr,
    ):
        block, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        group_tiles = EST_GROUP // ROWS
        first_row = block * ROWS
        enabled = cutlass.Boolean(True)
        if cutlass.const_expr(self.estimate):
            first_row = ((block // group_tiles) * stride * group_tiles + block % group_tiles) * ROWS
        else:
            if gated != 0:
                enabled = flag[0] != 0
            if skip_est != 0 and (first_row // EST_GROUP) % stride == 0:
                enabled = cutlass.Boolean(False)
        if enabled and first_row < rows:
            smem = utils.SmemAllocator()
            storage = smem.allocate(Shared)
            barriers = storage.arrivals.data_ptr()
            sk = smem.allocate_tensor(self.dtype, ka.outer, 128, swizzle=ka.inner)
            sq = smem.allocate_tensor(self.dtype, qb.outer, 128, swizzle=qb.inner)
            active = smem.allocate_tensor(Int32, cute.make_layout((4, COLUMNS), stride=(COLUMNS, 1)), 16)
            counts = smem.allocate_tensor(Int32, cute.make_layout((4, ROWS), stride=(ROWS, 1)), 16)
            if tid == 0:
                for i in cutlass.range_constexpr(1 + SAMPLE_TILES):
                    cute.arch.mbarrier_init(barriers + i, 1)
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

            if warp == 0:
                gk = cute.local_tile(k_tma, cute.slice_(tile, (None, 0, None)), (None, 0, 0))
                gq = cute.local_tile(q_tma, cute.slice_(tile, (0, None, None)), (first_row // ROWS, 0, 0))
                dst_k, src_k = cpasync.tma_partition(
                    k_atom, 0, cute.make_layout(1), cute.group_modes(sk, 0, 3),
                    cute.group_modes(thread_mma.partition_A(gk), 0, 3),
                )
                dst_q, src_q = cpasync.tma_partition(
                    q_atom, 0, cute.make_layout(1), cute.group_modes(sq, 0, 3),
                    cute.group_modes(thread_mma.partition_B(gq), 0, 3),
                )
                if lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(barriers, self.tma_bytes)
                cute.arch.sync_warp()
                cute.copy(q_atom, src_q, dst_q[(None, 0)], tma_bar_ptr=barriers)
                for half in cutlass.range_constexpr(SAMPLE_TILES):
                    cute.copy(k_atom, src_k[(None, half)], dst_k[(None, half)], tma_bar_ptr=barriers)
                cute.arch.mbarrier_wait(barriers, 0)
                for half in cutlass.range_constexpr(SAMPLE_TILES):
                    dst = accumulators[(None, None, None, half)]
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for step in cutlass.range_constexpr(cute.size(ak.shape[2])):
                        cute.gemm(mma, dst, ak[(None, None, step, half)], bq[(None, None, step, 0)], dst)
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(barriers + 1 + half)

            readout = (KEYS, 16)
            load_op = sm100_utils.get_tmem_load_op(
                tile, utils.LayoutEnum.ROW_MAJOR, Float32, Float32, readout, False,
            )
            fragment = cute.flat_divide(accumulators[((None, None), 0, 0, None)], readout)
            copy = tcgen05.make_tmem_copy(load_op, fragment[(None, None, 0, 0, 0)])
            thread_copy = copy.get_slice(tid)
            src = thread_copy.partition_S(fragment)
            coords = thread_copy.partition_D(cute.make_identity_tensor(readout))
            regs = cute.make_rmem_tensor_like(coords, Float32)
            sample = coords[0][0]

            for half in cutlass.range_constexpr(SAMPLE_TILES):
                cute.arch.mbarrier_wait(barriers + 1 + half, 0)
                cute.arch.sync_warp()
                k = cols[half * KEYS + sample]
                for row in cutlass.range_constexpr(ROWS):
                    r = min(first_row + row, rows - 1)
                    inside = (k >= starts[r]) & (k < ends[r])
                    n = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(inside)))
                    if lane == 0:
                        if cutlass.const_expr(half == 0):
                            counts[(warp, row)] = n
                        else:
                            counts[(warp, row)] += n
                    for chunk in cutlass.range_constexpr(NUM_HEADS // 16):
                        part = row * (NUM_HEADS // 16) + chunk
                        cute.copy(copy, src[(None, None, None, 0, part, half)], regs)
                        dots = regs.load()
                        for h in cutlass.range_constexpr(16):
                            positive = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(inside & (dots[h] > 0))))
                            head = part * 16 + coords[h][1]
                            if lane == 0:
                                if cutlass.const_expr(half == 0):
                                    active[(warp, head)] = positive
                                else:
                                    active[(warp, head)] += positive
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_threads()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
            row = first_row + tid // NUM_HEADS
            if row < rows:
                den = Int32(0)
                num = Int32(0)
                for w in cutlass.range_constexpr(4):
                    den += counts[(w, tid // NUM_HEADS)]
                    num += active[(w, tid)]
                rate = Float32(0.5)
                if den != 0:
                    rate = Float32(num) / Float32(den)
                rates[(row, tid % NUM_HEADS)] = rate
