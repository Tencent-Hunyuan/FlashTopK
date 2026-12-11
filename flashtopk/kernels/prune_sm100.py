# Copyright (c) 2025 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by the FlashTopK authors (2026): unified SM100 pruning kernel supporting
#   * 16-col (FP8/BF16, R=14): 16 rows/CTA row-split over shared 256-key KV tiles (4/2 KV stages).
#     FP8 uses the linear decomposition with a 3-stage N=144 TMEM ring. BF16 packs all 14 retained
#     heads plus both aggregates (agg_hi, agg_lo) into a single N=256 UMMA with a 2-stage TMEM ring.
#   * 24-col FP8 (R=22): 16 rows/CTA row-split over shared 128-key KV tiles (8 KV stages, halving
#     KV HBM traffic), lossless linear-term reduction (N=208, 0 ReLU ops), 2 x 256 TMEM cols,
#     double-buffered 16-col TMEM readout, 104 register-cached weights (0 spills).
#   * 24-col BF16 (R=22): 8 rows/CTA key-split over 128-key KV tiles (N=192, 2 KV stages/WG),
#     112 register-cached weights, early KV stage release.

"""SM100 FlashTopK key pruning in CuTe DSL (FP8 or BF16, 32 heads): the score upper bound,
the first of pruning's two kernels."""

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

from .common import abs_f32, fmax, loose_raw_gate, select_i32, store_global_b32
from .scan_sm100 import _RND_RN, named_barrier_sync_unaligned

BLOCK_KV = 128
SPLIT_KV = 256
COLS = 16
COLS_24 = 24
HEAD_DIM = 128
NUM_KV_STAGES = 4
NUM_KV_STAGES_24 = 8
NUM_W_REG_24 = 26  # first 13 retained heads (4 pairs x 26 = 104 floats) -> 0 stack spill at 224 regs
NUM_EPI_SUBTILES = 4
NUM_MATH_WG = 2
TMEM_TOTAL_COLS = 512


class PruneSm100:
    """SM100 score-upper-bound pruning kernel parameterized by ``bf16`` and ``cols`` (16 or 24).

    When ``use_lin`` is enabled (16-col and 24-col FP8), each row's retained heads' ReLU
    sum is split algebraically as

        sum_{c < R} wt_c relu(x_c) = sum_{c < R} (wt_c / 2) |x_c| + q_lin . k,

    where ``q_lin = sum_{c < R} (wt_c / 2) q_c`` is quantized into two extra operand rows
    (``lin_hi``, ``lin_lo``) computed on the Tensor Cores, and its L2 quantization residual is added
    to ``allowance`` via Cauchy-Schwarz in ``plan.py`` so the upper bound remains 100% sound.
    In the math warps, ``|x_c|`` folds into FFMA2's free ``.abs`` operand modifier (0 ReLU ops).

    Warp roles (384 threads):
      * row-split (16-col FP8/BF16, 24-col FP8): warps 0-7 math, warp 8 TMA, warp 9 UMMA;
      * key-split (24-col BF16): warps 0-7 math, warps 8-9 TMA, warp 10 UMMA.
    """

    def __init__(self, *, bf16: bool = False, cols: int = COLS):
        assert cols in (COLS, COLS_24), f"PruneSm100 supports cols in ({COLS}, {COLS_24}), got {cols}"
        self.bf16 = bf16
        self.cols = cols
        self.is_16 = cols == COLS
        self.row_split = not (bf16 and cols == COLS_24)
        self.use_lin = not bf16
        self.compact_bf16 = bf16 and self.is_16
        self.retained = cols - 2  # always full 14 or 22 retained heads (zero bound loosening)
        self.block_q = 16 if self.row_split else 8
        self.rows_per_wg = 8
        self.pairs_per_wg = 4
        self.q_stages = 2 if self.row_split and not self.compact_bf16 else 1
        self.q_cols = cols + (2 if self.use_lin else 0)
        self.w_cols = cols + (4 if self.use_lin else 0)
        # compact_bf16 packs all 16 rows x 16 cols (14 retained + agg_hi + agg_lo) into 1 UMMA: N=256, 2x256 TMEM.
        self.N = (
            self.block_q * self.cols
            if self.compact_bf16
            else self.rows_per_wg * cols + (16 if self.use_lin else 0)
        )
        self.tile_kv = SPLIT_KV if self.is_16 else BLOCK_KV
        self.norm_index = 0 if bf16 else 1
        self.num_kv_stages = (2 if bf16 else NUM_KV_STAGES) if self.is_16 else (2 if bf16 else NUM_KV_STAGES_24)
        self.a_stages = (2 * self.num_kv_stages) if self.is_16 else self.num_kv_stages
        self.num_tmem_stages = (2 if bf16 else 3) if self.is_16 else 1
        self.lin_chunk = 8 if self.is_16 else 12
        self.chunks_per_pair = 2 if self.is_16 else 3
        self.pair_floats = (4 if self.compact_bf16 else 12) if self.is_16 else (2 * self.q_cols + 4)
        self.num_w_reg = 28 if (self.is_16 or not self.use_lin) else NUM_W_REG_24
        self.kv_mbar_count = self.num_kv_stages * (2 if self.row_split else 4)
        self.tmem_mbar_count = (2 * self.num_tmem_stages) if self.is_16 else 4
        self.num_math_threads = 256
        self.threads_per_cta = 384
        # 256 * 224 + 128 * 56 = 64,512 == 384 * 168 regs: 0 stack spills across all warps.
        self.math_wg_registers = 224
        self.specialized_wg_registers = 56
        self.acc_dtype = Float32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape_mn = (1, 1)
        self.mma_tiler_mn = (BLOCK_KV, self.N)

    def _setup_mma(self, a_dtype, b_dtype, a_major, b_major):
        self.a_dtype, self.b_dtype = a_dtype, b_dtype
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            a_dtype, b_dtype, a_major, b_major, self.acc_dtype, self.cta_group, self.mma_tiler_mn
        )
        k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], k * (HEAD_DIM // k))
        self.cta_tile_shape_mnk = self.mma_tiler
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, a_dtype, self.a_stages
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, b_dtype, self.q_stages
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tiled_mma.make_fragment_C(acc_shape))
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,  # [seq_len_kv, 128] uint8 (FP8 E4M3 bits) or bf16
        q_pairs: cute.Tensor,  # [wg_blocks * N, 128, 1] uint8 or bf16
        w_prune: cute.Tensor,  # [num_q, w_cols] f32
        kv_scales: cute.Tensor,  # [>= seq_len_kv] f32
        knsc: cute.Tensor,  # [>= seq_len_kv] f32
        row_start: cute.Tensor,
        row_end: cute.Tensor,
        origin: cute.Tensor,
        inv_delta: cute.Tensor,
        th_bucket: cute.Tensor,
        allowance: cute.Tensor,  # [num_q] f32
        mask: cute.Tensor,  # [2 * tiles * mask_blocks * 4] i32
        flag: cute.Tensor,  # [1] i32
        num_q: Int32,
        seq_len_kv: Int32,
        mask_blocks: Int32,
        num_splits: Int32,
        expected_flag: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.bf16):
            kv_typed, b = kv, q_pairs
        else:
            kv_typed = cute.recast_tensor(kv, cutlass.Float8E4M3FN)
            b = cute.recast_tensor(q_pairs, cutlass.Float8E4M3FN)
        a = cute.make_tensor(
            kv_typed.iterator, cute.make_layout((seq_len_kv, HEAD_DIM, 1), stride=(kv_typed.layout.stride[0], 1, 0))
        )
        tiled_mma = self._setup_mma(
            a.element_type,
            b.element_type,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.ROW_MAJOR.mma_major_mode(),
        )
        tma_load_op = cpasync.CopyBulkTensorTileG2SOp()
        a_smem_single = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id),
            a,
            a_smem_single,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        b_smem_single = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id),
            b,
            b_smem_single,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        w_layout = cute.make_layout((self.block_q, self.w_cols), stride=(self.w_cols, 1))
        tma_atom_w, tma_tensor_w = cpasync.make_tiled_tma_atom(
            tma_load_op, w_prune, w_layout, (self.block_q, self.w_cols)
        )
        tma_atom_n, tma_tensor_n = cpasync.make_tiled_tma_atom(
            tma_load_op, knsc, cute.make_layout((self.tile_kv,)), (self.tile_kv,)
        )
        if cutlass.const_expr(self.bf16):
            tma_atom_s, tma_tensor_s = tma_atom_n, tma_tensor_n
        else:
            tma_atom_s, tma_tensor_s = cpasync.make_tiled_tma_atom(
                tma_load_op, kv_scales, cute.make_layout((self.tile_kv,)), (self.tile_kv,)
            )
        self.num_q_tma_bytes = (
            self.q_stages * cute.size_in_bytes(b.element_type, b_smem_single) + self.block_q * self.w_cols * 4
        )
        self.num_kv_tma_bytes = (
            self.tile_kv * HEAD_DIM * (a.element_type.width // 8)
            + (0 if self.compact_bf16 else self.norm_index + 1) * self.tile_kv * 4
        )

        @cute.struct
        class SharedStorage:
            kv_mbar: cute.struct.MemRange[cutlass.Int64, self.kv_mbar_count]
            q_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_mbar: cute.struct.MemRange[cutlass.Int64, self.tmem_mbar_count]
            tmem_holding_buf: Int32

        num_tiles = (num_q + self.block_q - 1) // self.block_q
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_w,
            tma_tensor_w,
            tma_atom_s,
            tma_tensor_s,
            tma_atom_n,
            tma_tensor_n,
            knsc,
            row_start,
            row_end,
            origin,
            inv_delta,
            th_bucket,
            allowance,
            mask,
            flag,
            num_q,
            seq_len_kv,
            mask_blocks,
            num_splits,
            expected_flag,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            SharedStorage,
        ).launch(
            grid=(num_tiles, num_splits, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_w: cute.CopyAtom,
        mW: cute.Tensor,
        tma_atom_s: cute.CopyAtom,
        mS: cute.Tensor,
        tma_atom_n: cute.CopyAtom,
        mN: cute.Tensor,
        mNorm: cute.Tensor,
        mRowStart: cute.Tensor,
        mRowEnd: cute.Tensor,
        mOrigin: cute.Tensor,
        mInvDelta: cute.Tensor,
        mThBucket: cute.Tensor,
        mAllowance: cute.Tensor,
        mMask: cute.Tensor,
        mFlag: cute.Tensor,
        num_q: Int32,
        seq_len_kv: Int32,
        mask_blocks: Int32,
        num_splits: Int32,
        expected_flag: Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        SharedStorage: cutlass.Constexpr,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        warpgroup_idx = warp_idx // 4
        tile = gdimx - 1 - bidx  # longest windows first
        query_start = tile * self.block_q

        flag_ok = expected_flag == Int32(0)
        if expected_flag != Int32(0):
            flag_ok = mFlag[0] == expected_flag
        total_blocks = (seq_len_kv + BLOCK_KV - 1) // BLOCK_KV
        blocks_per_split = (total_blocks + num_splits - 1) // num_splits
        split_lo = bidy * blocks_per_split * BLOCK_KV
        split_hi = min((bidy + 1) * blocks_per_split * BLOCK_KV, seq_len_kv)
        range_lo = seq_len_kv
        range_hi = Int32(0)
        cover_lo = Int32(0)
        cover_hi = seq_len_kv
        has_work = cutlass.Boolean(False)
        if flag_ok:
            lane = cute.arch.lane_idx()
            in_group = lane < self.block_q
            row = query_start + lane
            start = seq_len_kv
            end = Int32(0)
            if in_group & (row < num_q):
                start = max(min(mRowStart[row], seq_len_kv), split_lo)
                end = min(min(mRowEnd[row], seq_len_kv), split_hi)
            nonempty = end > start
            range_lo = cute.arch.make_warp_uniform(
                cute.arch.warp_redux_sync(select_i32(nonempty, start, seq_len_kv), "min")
            )
            range_hi = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(select_i32(nonempty, end, 0), "max"))
            # Lanes outside the group are neutral. Empty rows inside it disable the interior shortcut.
            cover_lo = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(
                select_i32(nonempty, start, select_i32(in_group, seq_len_kv, 0)), "max"
            ))
            cover_hi = cute.arch.make_warp_uniform(cute.arch.warp_redux_sync(
                select_i32(nonempty, end, select_i32(in_group, 0, seq_len_kv)), "min"
            ))
            has_work = range_hi > range_lo

        if has_work:
            kv_start = range_lo // BLOCK_KV * BLOCK_KV
            num_kv = (range_hi - kv_start + BLOCK_KV - 1) // BLOCK_KV

            is_tma = (warp_idx == 8) if cutlass.const_expr(self.row_split) else ((warp_idx == 8) | (warp_idx == 9))
            if is_tma:
                for atom in (tma_atom_a, tma_atom_b, tma_atom_w):
                    cpasync.prefetch_descriptor(atom)
                if cutlass.const_expr(not self.compact_bf16):
                    cpasync.prefetch_descriptor(tma_atom_n)
                if cutlass.const_expr(not self.bf16):
                    cpasync.prefetch_descriptor(tma_atom_s)

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)
            prod_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            q_pipeline = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.q_mbar.data_ptr(),
                num_stages=1,
                producer_group=prod_group,
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                tx_count=self.num_q_tma_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                tidx=tidx,
                defer_sync=True,
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf,
                barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=288),
                allocator_warp_id=0,
                is_two_cta=False,
            )
            thr_mma = tiled_mma.get_slice(0)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_tmem_stages))
            copy_atom_t2r = sm100_utils.get_tmem_load_op(
                self.cta_tile_shape_mnk, utils.LayoutEnum.ROW_MAJOR, self.acc_dtype, self.acc_dtype, (BLOCK_KV, 16), False
            )

            if cutlass.const_expr(self.row_split):
                if cutlass.const_expr(self.compact_bf16):
                    kv_pipeline = pipeline.PipelineTmaUmma.create(
                        barrier_storage=storage.kv_mbar.data_ptr(),
                        num_stages=self.num_kv_stages,
                        producer_group=prod_group,
                        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                        tx_count=self.num_kv_tma_bytes,
                        cta_layout_vmnk=cluster_layout_vmnk,
                        defer_sync=True,
                    )
                else:
                    kv_pipeline = pipeline.PipelineTmaAsync.create(
                        barrier_storage=storage.kv_mbar.data_ptr(),
                        num_stages=self.num_kv_stages,
                        producer_group=prod_group,
                        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 8),
                        tx_count=self.num_kv_tma_bytes,
                        cta_layout_vmnk=cluster_layout_vmnk,
                        tidx=tidx,
                        defer_sync=True,
                    )
                full_tmem = storage.tmem_mbar.data_ptr()
                empty_tmem = full_tmem + self.num_tmem_stages
                umma_pipes = None
                umma_pipeline_math = None
                if cutlass.const_expr(self.is_16):
                    if tidx == 0:
                        for i in cutlass.range_constexpr(self.num_tmem_stages):
                            cute.arch.mbarrier_init(full_tmem + i, 1)
                            cute.arch.mbarrier_init(empty_tmem + i, 8 if self.compact_bf16 else 4)
                        cute.arch.mbarrier_init_fence()
                else:
                    math_ring = min(warpgroup_idx, Int32(1))
                    umma_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
                    umma_pipes = [
                        pipeline.PipelineUmmaAsync.create(
                            barrier_storage=storage.tmem_mbar.data_ptr() + g * 2,
                            num_stages=1,
                            producer_group=prod_group,
                            consumer_group=umma_cons_group,
                            cta_layout_vmnk=cluster_layout_vmnk,
                            defer_sync=True,
                        )
                        for g in range(2)
                    ]
                    umma_pipeline_math = pipeline.PipelineUmmaAsync.create(
                        barrier_storage=storage.tmem_mbar.data_ptr() + math_ring * 2,
                        num_stages=1,
                        producer_group=prod_group,
                        consumer_group=umma_cons_group,
                        cta_layout_vmnk=cluster_layout_vmnk,
                        defer_sync=True,
                    )
                pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

                sKV = smem.allocate_tensor(
                    element_type=self.a_dtype,
                    layout=a_smem_layout_staged.outer,
                    byte_alignment=128,
                    swizzle=a_smem_layout_staged.inner,
                )
                sQ = smem.allocate_tensor(
                    element_type=self.b_dtype,
                    layout=b_smem_layout_staged.outer,
                    byte_alignment=128,
                    swizzle=b_smem_layout_staged.inner,
                )
                sW = smem.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout(
                        (self.block_q, self.w_cols, 1), stride=(self.w_cols, 1, self.block_q * self.w_cols)
                    ),
                    byte_alignment=128,
                )
                sVec = None
                if cutlass.const_expr(not self.compact_bf16):
                    sVec = smem.allocate_tensor(
                        element_type=Float32,
                        layout=cute.make_layout(
                            (self.tile_kv, self.num_kv_stages, self.norm_index + 1),
                            stride=(1, self.tile_kv, self.tile_kv * self.num_kv_stages),
                        ),
                        byte_alignment=128,
                    )
                sPair = smem.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout(
                        (2, self.pairs_per_wg, self.pair_floats),
                        stride=(self.pairs_per_wg * self.pair_floats, self.pair_floats, 1),
                    ),
                    byte_alignment=16,
                )
                sWin = smem.allocate_tensor(
                    element_type=Int32, layout=cute.make_layout((self.block_q, 2), stride=(2, 1)), byte_alignment=16
                )
                tCrA = tiled_mma.make_fragment_A(sKV)
                tCrB = tiled_mma.make_fragment_B(sQ)
                pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

                num_outer = (num_kv + 1) // 2 if cutlass.const_expr(self.is_16) else num_kv
                if warp_idx == 8:
                    cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
                    gA = cute.local_tile(
                        cute.domain_offset((kv_start, 0, 0), mA_mkl),
                        cute.slice_(self.mma_tiler, (None, 0, None)),
                        (None, None, None),
                    )
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sKV, 0, 3),
                        cute.group_modes(thr_mma.partition_A(gA), 0, 3),
                    )
                    if cutlass.const_expr(not self.bf16):
                        gS = cute.local_tile(cute.domain_offset((kv_start,), mS), (self.tile_kv,), (None,))
                        tSsS, tSgS = cpasync.tma_partition(
                            tma_atom_s, 0, cute.make_layout(1), cute.group_modes(sVec[(None, None, 0)], 0, 1), gS
                        )
                    if cutlass.const_expr(not self.compact_bf16):
                        gN = cute.local_tile(cute.domain_offset((kv_start,), mN), (self.tile_kv,), (None,))
                        tNsN, tNgN = cpasync.tma_partition(
                            tma_atom_n, 0, cute.make_layout(1),
                            cute.group_modes(sVec[(None, None, self.norm_index)], 0, 1), gN,
                        )
                    gB = cute.local_tile(
                        cute.domain_offset((tile * self.q_stages * self.N, 0, 0), mB_nkl),
                        cute.slice_(self.mma_tiler, (0, None, None)),
                        (None, None, None),
                    )
                    tBsB, tBgB = cpasync.tma_partition(
                        tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3),
                        cute.group_modes(thr_mma.partition_B(gB), 0, 3),
                    )
                    gW = cute.local_tile(
                        cute.domain_offset((query_start, 0), mW), (self.block_q, self.w_cols), (None, None)
                    )
                    tWsW, tWgW = cpasync.tma_partition(
                        tma_atom_w, 0, cute.make_layout(1), cute.group_modes(sW, 0, 2), cute.group_modes(gW, 0, 2)
                    )
                    q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    q_pipeline.producer_acquire(q_prod)
                    q_bar = q_pipeline.producer_get_barrier(q_prod)
                    cute.copy(tma_atom_b, tBgB[(None, 0, 0, 0)], tBsB[(None, 0)], tma_bar_ptr=q_bar)
                    if cutlass.const_expr(self.q_stages == 2):
                        cute.copy(tma_atom_b, tBgB[(None, 1, 0, 0)], tBsB[(None, 1)], tma_bar_ptr=q_bar)
                    cute.copy(tma_atom_w, tWgW[(None, 0, 0)], tWsW[(None, 0)], tma_bar_ptr=q_bar)
                    kv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_kv_stages)
                    for t in cutlass.range(num_outer, unroll=1):
                        kv_pipeline.producer_acquire(kv_prod)
                        bar = kv_pipeline.producer_get_barrier(kv_prod)
                        stage = kv_prod.index
                        if cutlass.const_expr(self.is_16):
                            cute.copy(tma_atom_a, tAgA[(None, 2 * t, 0, 0)], tAsA[(None, 2 * stage)], tma_bar_ptr=bar)
                            cute.copy(
                                tma_atom_a, tAgA[(None, 2 * t + 1, 0, 0)], tAsA[(None, 2 * stage + 1)], tma_bar_ptr=bar
                            )
                        else:
                            cute.copy(tma_atom_a, tAgA[(None, t, 0, 0)], tAsA[(None, stage)], tma_bar_ptr=bar)
                        if cutlass.const_expr(not self.bf16):
                            cute.copy(tma_atom_s, tSgS[(None, t)], tSsS[(None, stage)], tma_bar_ptr=bar)
                        if cutlass.const_expr(not self.compact_bf16):
                            cute.copy(tma_atom_n, tNgN[(None, t)], tNsN[(None, stage)], tma_bar_ptr=bar)
                        kv_prod.advance()
                elif warp_idx == 9:
                    cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
                    named_barrier_sync_unaligned(288)
                    tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                    q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_kv_stages)
                    num_k = cute.size(tCrA.shape[2])
                    q_pipeline.consumer_wait(q_cons)
                    if cutlass.const_expr(self.is_16):
                        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                        ts = Int32(0)
                        tph = Int32(0)
                        nstages = self.num_tmem_stages
                        for _t in cutlass.range(num_outer, unroll=1):
                            ready = kv_pipeline.consumer_try_wait(kv_cons)
                            kv_pipeline.consumer_wait(kv_cons, ready)
                            kv_stage = kv_cons.index
                            for half in cutlass.range_constexpr(2):
                                a_slice = 2 * kv_stage + half
                                for g in cutlass.range_constexpr(self.q_stages):
                                    cute.arch.mbarrier_wait(empty_tmem + ts, tph ^ 1)
                                    acc = tCtAcc_base[(None, None, None, ts)]
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                    for k in cutlass.range_constexpr(num_k):
                                        cute.gemm(
                                            tiled_mma, acc, tCrA[None, None, k, a_slice], tCrB[None, None, k, g], acc
                                        )
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    with cute.arch.elect_one():
                                        tcgen05.commit(full_tmem + ts)
                                    next_stage = ts + 1
                                    wrap = next_stage == nstages
                                    ts = select_i32(wrap, 0, next_stage)
                                    tph = tph ^ Int32(wrap)
                            if cutlass.const_expr(self.compact_bf16):
                                kv_pipeline.consumer_release(kv_cons)
                            kv_cons.advance()
                    else:
                        acc_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[(None, None, None, 0)]
                        acc_1 = cute.make_tensor(tmem_ptr + self.num_tmem_alloc_cols, tCtAcc_fake.layout)[
                            (None, None, None, 0)
                        ]
                        umma_prod_0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        umma_prod_1 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        for _j in cutlass.range(num_outer, unroll=1):
                            ready = kv_pipeline.consumer_try_wait(kv_cons)
                            kv_pipeline.consumer_wait(kv_cons, ready)
                            kv_stage = kv_cons.index

                            empty_0 = umma_pipes[0].producer_try_acquire(umma_prod_0)
                            umma_pipes[0].producer_acquire(umma_prod_0, empty_0)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for k in cutlass.range_constexpr(num_k):
                                cute.gemm(tiled_mma, acc_0, tCrA[None, None, k, kv_stage], tCrB[None, None, k, 0], acc_0)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            umma_pipes[0].producer_commit(umma_prod_0)
                            umma_prod_0.advance()

                            empty_1 = umma_pipes[1].producer_try_acquire(umma_prod_1)
                            umma_pipes[1].producer_acquire(umma_prod_1, empty_1)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for k in cutlass.range_constexpr(num_k):
                                cute.gemm(tiled_mma, acc_1, tCrA[None, None, k, kv_stage], tCrB[None, None, k, 1], acc_1)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            umma_pipes[1].producer_commit(umma_prod_1)
                            umma_prod_1.advance()

                            kv_cons.advance()
                elif warp_idx < 8:
                    self._run_math_row_split(
                        num_outer, kv_start, num_kv, cover_lo, cover_hi, split_lo, split_hi, query_start, tile,
                        num_q, seq_len_kv, mask_blocks, copy_atom_t2r, kv_pipeline, q_pipeline, full_tmem, empty_tmem,
                        umma_pipeline_math, sVec, sW, sPair, sWin, tCtAcc_fake, tidx, tmem, warpgroup_idx,
                        mRowStart, mRowEnd, mOrigin, mInvDelta, mThBucket, mAllowance, mMask, mNorm,
                    )
                else:
                    cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
            else:
                num_pairs = (num_kv + NUM_MATH_WG - 1) // NUM_MATH_WG
                kv_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 4)
                kv_pipes = [
                    pipeline.PipelineTmaAsync.create(
                        barrier_storage=storage.kv_mbar.data_ptr() + g * self.num_kv_stages * 2,
                        num_stages=self.num_kv_stages,
                        producer_group=prod_group,
                        consumer_group=kv_cons_group,
                        tx_count=self.num_kv_tma_bytes,
                        cta_layout_vmnk=cluster_layout_vmnk,
                        tidx=tidx,
                        defer_sync=True,
                    )
                    for g in range(2)
                ]
                math_ring = min(warpgroup_idx, Int32(1))
                kv_pipeline_math = pipeline.PipelineTmaAsync.create(
                    barrier_storage=storage.kv_mbar.data_ptr() + math_ring * self.num_kv_stages * 2,
                    num_stages=self.num_kv_stages,
                    producer_group=prod_group,
                    consumer_group=kv_cons_group,
                    tx_count=self.num_kv_tma_bytes,
                    cta_layout_vmnk=cluster_layout_vmnk,
                    tidx=tidx,
                    defer_sync=True,
                )
                umma_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
                umma_pipes = [
                    pipeline.PipelineUmmaAsync.create(
                        barrier_storage=storage.tmem_mbar.data_ptr() + g * 2,
                        num_stages=1,
                        producer_group=prod_group,
                        consumer_group=umma_cons_group,
                        cta_layout_vmnk=cluster_layout_vmnk,
                        defer_sync=True,
                    )
                    for g in range(2)
                ]
                umma_pipeline_math = pipeline.PipelineUmmaAsync.create(
                    barrier_storage=storage.tmem_mbar.data_ptr() + math_ring * 2,
                    num_stages=1,
                    producer_group=prod_group,
                    consumer_group=umma_cons_group,
                    cta_layout_vmnk=cluster_layout_vmnk,
                    defer_sync=True,
                )
                pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

                sKV = [
                    smem.allocate_tensor(
                        element_type=self.a_dtype,
                        layout=a_smem_layout_staged.outer,
                        byte_alignment=128,
                        swizzle=a_smem_layout_staged.inner,
                    )
                    for _ in range(2)
                ]
                sQ = smem.allocate_tensor(
                    element_type=self.b_dtype,
                    layout=b_smem_layout_staged.outer,
                    byte_alignment=128,
                    swizzle=b_smem_layout_staged.inner,
                )
                sW = smem.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout(
                        (self.block_q, self.w_cols, 1), stride=(self.w_cols, 1, self.block_q * self.w_cols)
                    ),
                    byte_alignment=128,
                )
                sVec = smem.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout(
                        (BLOCK_KV, self.num_kv_stages, 2),
                        stride=(1, BLOCK_KV, BLOCK_KV * self.num_kv_stages),
                    ),
                    byte_alignment=128,
                )
                sPair = smem.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout((self.block_q // 2, self.pair_floats), stride=(self.pair_floats, 1)),
                    byte_alignment=16,
                )
                sWin = smem.allocate_tensor(
                    element_type=Int32, layout=cute.make_layout((self.block_q, 2), stride=(2, 1)), byte_alignment=16
                )
                tCrA = [tiled_mma.make_fragment_A(sKV[g]) for g in range(2)]
                tCrB = tiled_mma.make_fragment_B(sQ)
                pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

                if (warp_idx == 8) | (warp_idx == 9):
                    cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
                    gA = cute.local_tile(
                        cute.domain_offset((kv_start, 0, 0), mA_mkl),
                        cute.slice_(self.mma_tiler, (None, 0, None)),
                        (None, None, None),
                    )
                    tCgA = thr_mma.partition_A(gA)
                    tA = [
                        cpasync.tma_partition(
                            tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sKV[g], 0, 3),
                            cute.group_modes(tCgA, 0, 3),
                        )
                        for g in range(2)
                    ]
                    gNorm = cute.local_tile(cute.domain_offset((kv_start,), mN), (BLOCK_KV,), (None,))
                    tVec = [
                        cpasync.tma_partition(
                            tma_atom_n, 0, cute.make_layout(1),
                            cute.group_modes(sVec[(None, None, g)], 0, 1), gNorm,
                        )
                        for g in range(2)
                    ]
                    group = warp_idx - 8
                    kv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_kv_stages)
                    if group == 0:
                        gB = cute.local_tile(
                            cute.domain_offset((tile * self.N, 0, 0), mB_nkl),
                            cute.slice_(self.mma_tiler, (0, None, None)),
                            (None, None, None),
                        )
                        tBsB, tBgB = cpasync.tma_partition(
                            tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3),
                            cute.group_modes(thr_mma.partition_B(gB), 0, 3),
                        )
                        gW = cute.local_tile(
                            cute.domain_offset((query_start, 0), mW), (self.block_q, self.w_cols), (None, None)
                        )
                        tWsW, tWgW = cpasync.tma_partition(
                            tma_atom_w, 0, cute.make_layout(1), cute.group_modes(sW, 0, 2), cute.group_modes(gW, 0, 2)
                        )
                        q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                        q_pipeline.producer_acquire(q_prod)
                        q_bar = q_pipeline.producer_get_barrier(q_prod)
                        cute.copy(tma_atom_b, tBgB[(None, 0, 0, 0)], tBsB[(None, 0)], tma_bar_ptr=q_bar)
                        cute.copy(tma_atom_w, tWgW[(None, 0, 0)], tWsW[(None, 0)], tma_bar_ptr=q_bar)
                    for g in cutlass.range_constexpr(2):
                        if group == g:
                            tAsA, tAgA = tA[g]
                            for pair in cutlass.range(num_pairs, unroll=1):
                                kv_pipes[g].producer_acquire(kv_prod)
                                bar = kv_pipes[g].producer_get_barrier(kv_prod)
                                stage = kv_prod.index
                                blk = pair * NUM_MATH_WG + g
                                cute.copy(tma_atom_a, tAgA[(None, blk, 0, 0)], tAsA[(None, stage)], tma_bar_ptr=bar)
                                tVs, tVg = tVec[g]
                                cute.copy(tma_atom_n, tVg[(None, blk)], tVs[(None, stage)], tma_bar_ptr=bar)
                                kv_prod.advance()
                elif warp_idx == 10:
                    cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
                    named_barrier_sync_unaligned(288)
                    tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                    acc_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[(None, None, None, 0)]
                    acc_1 = cute.make_tensor(tmem_ptr + self.num_tmem_alloc_cols, tCtAcc_fake.layout)[
                        (None, None, None, 0)
                    ]
                    q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    kv_cons_0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_kv_stages)
                    kv_cons_1 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_kv_stages)
                    umma_prod_0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    umma_prod_1 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    num_k = cute.size(tCrA[0].shape[2])
                    q_pipeline.consumer_wait(q_cons)
                    for _pair in cutlass.range(num_pairs, unroll=1):
                        ready = kv_pipes[0].consumer_try_wait(kv_cons_0)
                        empty = umma_pipes[0].producer_try_acquire(umma_prod_0)
                        kv_pipes[0].consumer_wait(kv_cons_0, ready)
                        umma_pipes[0].producer_acquire(umma_prod_0, empty)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k in cutlass.range_constexpr(num_k):
                            cute.gemm(
                                tiled_mma, acc_0, tCrA[0][None, None, k, kv_cons_0.index],
                                tCrB[None, None, k, 0], acc_0,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        kv_cons_0.advance()
                        umma_pipes[0].producer_commit(umma_prod_0)
                        umma_prod_0.advance()

                        ready = kv_pipes[1].consumer_try_wait(kv_cons_1)
                        empty = umma_pipes[1].producer_try_acquire(umma_prod_1)
                        kv_pipes[1].consumer_wait(kv_cons_1, ready)
                        umma_pipes[1].producer_acquire(umma_prod_1, empty)
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k in cutlass.range_constexpr(num_k):
                            cute.gemm(
                                tiled_mma, acc_1, tCrA[1][None, None, k, kv_cons_1.index],
                                tCrB[None, None, k, 0], acc_1,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        kv_cons_1.advance()
                        umma_pipes[1].producer_commit(umma_prod_1)
                        umma_prod_1.advance()
                elif warp_idx < 8:
                    self._run_math_key_split(
                        num_pairs, kv_start, num_kv, cover_lo, cover_hi, split_lo, split_hi, query_start, tile,
                        num_q, seq_len_kv, mask_blocks, copy_atom_t2r, kv_pipeline_math, q_pipeline,
                        umma_pipeline_math, sVec, sW, sPair, sWin, tCtAcc_fake, tidx, tmem, warpgroup_idx,
                        mRowStart, mRowEnd, mOrigin, mInvDelta, mThBucket, mAllowance, mMask,
                    )
                else:
                    cute.arch.setmaxregister_decrease(self.specialized_wg_registers)

    @cute.jit
    def _accum_abs_chunk(
        self, v, n_heads: cutlass.Constexpr, p: cutlass.Constexpr, w_base: cutlass.Constexpr,
        acc0, acc1, w_reg, sPair, wg,
    ):
        """Accumulate ``n_heads`` retained heads (6 or 8) with linear-term free ``.abs`` FFMA2."""
        for c in cutlass.range_constexpr(0, n_heads, 2):
            off = w_base + 2 * c
            w00 = w_reg[(p, off)] if cutlass.const_expr(off < self.num_w_reg) else sPair[(wg, p, off)]
            w01 = w_reg[(p, off + 1)] if cutlass.const_expr(off + 1 < self.num_w_reg) else sPair[(wg, p, off + 1)]
            w10 = w_reg[(p, off + 2)] if cutlass.const_expr(off + 2 < self.num_w_reg) else sPair[(wg, p, off + 2)]
            w11 = w_reg[(p, off + 3)] if cutlass.const_expr(off + 3 < self.num_w_reg) else sPair[(wg, p, off + 3)]
            acc0 = cute.arch.fma_packed_f32x2((abs_f32(v[2 * c]), abs_f32(v[2 * c + 1])), (w00, w01), acc0, rnd=_RND_RN)
            acc1 = cute.arch.fma_packed_f32x2(
                (abs_f32(v[2 * c + 2]), abs_f32(v[2 * c + 3])), (w10, w11), acc1, rnd=_RND_RN
            )
        return acc0, acc1

    @cute.jit
    def _pair_surv(
        self, acc0, acc1, agg_hi, agg_lo, w_agg_hi, w_agg_lo, allow, gates, scale, norm,
        interior, kv_idx, sWin, r0,
    ):
        """Whether either row of pair ``(r0, r0 + 1)`` keeps the key: ``bound > gate`` (NaN keeps) in window."""
        if cutlass.const_expr(self.compact_bf16):
            agg = cute.arch.add_packed_f32x2(agg_hi, agg_lo, rnd=_RND_RN)
        else:
            agg = cute.arch.fma_packed_f32x2(
                agg_lo, w_agg_lo, cute.arch.mul_packed_f32x2(agg_hi, w_agg_hi, rnd=_RND_RN), rnd=_RND_RN
            )
        reduced = cute.arch.add_packed_f32x2(
            cute.arch.add_packed_f32x2(acc0, acc1, rnd=_RND_RN),
            (-fmax(agg[0], Float32(0.0)), -fmax(agg[1], Float32(0.0))),
            rnd=_RND_RN,
        )
        if cutlass.const_expr(not self.compact_bf16):
            reduced = cute.arch.mul_packed_f32x2((scale, scale), reduced, rnd=_RND_RN)
        bound = cute.arch.fma_packed_f32x2(allow, (norm, norm), reduced, rnd=_RND_RN)
        g0, g1 = gates
        keep0 = (bound[0] > g0) | (bound[0] != bound[0]) | (g0 != g0)
        keep1 = (bound[1] > g1) | (bound[1] != bound[1]) | (g1 != g1)
        in0 = interior | ((kv_idx >= sWin[(r0, 0)]) & (kv_idx < sWin[(r0, 1)]))
        in1 = interior | ((kv_idx >= sWin[(r0 + 1, 0)]) & (kv_idx < sWin[(r0 + 1, 1)]))
        return (keep0 & in0) | (keep1 & in1)

    @cute.jit
    def _load_windows(self, tidx, query_start, num_q, seq_len_kv, split_lo, split_hi, mRowStart, mRowEnd, sWin):
        if tidx < self.block_q:
            row_q = query_start + tidx
            s = seq_len_kv
            e = Int32(0)
            if row_q < num_q:
                s = max(min(mRowStart[row_q], seq_len_kv), split_lo)
                e = min(min(mRowEnd[row_q], seq_len_kv), split_hi)
            sWin[(tidx, 0)] = s
            sWin[(tidx, 1)] = e

    @cute.jit
    def _eval_row_split_block(
        self, j, num_kv, kv_start, cover_lo, cover_hi, scale, norm, lin_vec, row0, m_coord, lane, tile_base,
        tTR_tAcc, tiled_copy_t2r, tTR_rAcc, tTR_rAcc2, w_reg, pm, sPair, sWin, mMask, warpgroup_idx,
        empty_tmem, ts, umma_pipeline_math, umma_cons,
    ):
        """Evaluate all 4 row-pairs for one 128-key block in row-split mode and write its 32-bit mask word."""
        blk_lo = kv_start + j * BLOCK_KV
        kv_idx = blk_lo + m_coord
        interior = (blk_lo >= cover_lo) & (blk_lo + BLOCK_KV <= cover_hi)
        surv = cutlass.Boolean(False)
        for p in cutlass.range_constexpr(self.pairs_per_wg):
            if cutlass.const_expr((p * self.chunks_per_pair) % 2 == 0):
                buf_a, buf_b = tTR_rAcc2, tTR_rAcc
            else:
                buf_a, buf_b = tTR_rAcc, tTR_rAcc2

            if cutlass.const_expr(self.is_16):
                w_agg_hi = (pm[(p, 0)], pm[(p, 1)])
                w_agg_lo = (pm[(p, 2)], pm[(p, 3)])
                w_lin_hi = (pm[(p, 4)], pm[(p, 5)])
                w_lin_lo = (pm[(p, 6)], pm[(p, 7)])
                allow = (pm[(p, 8)], pm[(p, 9)])
                gates = (pm[(p, 10)], pm[(p, 11)])
            else:
                w_lin_hi = (sPair[(warpgroup_idx, p, 48)], sPair[(warpgroup_idx, p, 49)])
                w_lin_lo = (sPair[(warpgroup_idx, p, 50)], sPair[(warpgroup_idx, p, 51)])
                w_agg_hi = (sPair[(warpgroup_idx, p, 44)], sPair[(warpgroup_idx, p, 45)])
                w_agg_lo = (sPair[(warpgroup_idx, p, 46)], sPair[(warpgroup_idx, p, 47)])
                allow = (sPair[(warpgroup_idx, p, 52)], sPair[(warpgroup_idx, p, 53)])
                gates = (sPair[(warpgroup_idx, p, 54)], sPair[(warpgroup_idx, p, 55)])

            acc0 = cute.arch.mul_packed_f32x2((lin_vec[4 * p], lin_vec[4 * p + 1]), w_lin_hi, rnd=_RND_RN)
            acc1 = cute.arch.mul_packed_f32x2((lin_vec[4 * p + 2], lin_vec[4 * p + 3]), w_lin_lo, rnd=_RND_RN)

            c0 = self.chunks_per_pair * p
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, c0 + 1)], buf_b)
            v0 = buf_a.load()
            acc0, acc1 = self._accum_abs_chunk(v0, 8, p, 0, acc0, acc1, w_reg, sPair, warpgroup_idx)

            if cutlass.const_expr(not self.is_16):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, c0 + 2)], buf_a)
                v1 = buf_b.load()
                acc0, acc1 = self._accum_abs_chunk(v1, 8, p, 16, acc0, acc1, w_reg, sPair, warpgroup_idx)
                last_src, next_dst, last_w_base = buf_a, buf_b, 32
            else:
                last_src, next_dst, last_w_base = buf_b, buf_a, 16

            if cutlass.const_expr(p + 1 < self.pairs_per_wg):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, c0 + self.chunks_per_pair)], next_dst)
            else:
                cute.arch.fence_view_async_tmem_load()
                if cutlass.const_expr(self.is_16):
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(empty_tmem + ts)
                else:
                    umma_pipeline_math.consumer_release(umma_cons)

            v_last = last_src.load()
            acc0, acc1 = self._accum_abs_chunk(v_last, 6, p, last_w_base, acc0, acc1, w_reg, sPair, warpgroup_idx)
            surv = surv | self._pair_surv(
                acc0, acc1, (v_last[12], v_last[13]), (v_last[14], v_last[15]),
                w_agg_hi, w_agg_lo, allow, gates, scale, norm, interior, kv_idx, sWin, row0 + 2 * p,
            )

        word = Int32(cute.arch.vote_ballot_sync(surv))
        if (lane == 0) & (j < num_kv):
            gblock = kv_start // BLOCK_KV + j
            store_global_b32(mMask.iterator.toint() + cutlass.Int64(tile_base + gblock * 4) * 4, word)

    @cute.jit
    def _eval_compact_bf16_block(
        self, j, num_kv, kv_start, cover_lo, cover_hi, norm, row0, m_coord, lane, tile_base,
        wide_src, wide_copy, wide_buf,
        w_reg, pm, sWin, mMask, empty_tmem, ts,
    ):
        blk_lo = kv_start + j * BLOCK_KV
        kv_idx = blk_lo + m_coord
        interior = (blk_lo >= cover_lo) & (blk_lo + BLOCK_KV <= cover_hi)
        zero = Float32(0.0)
        acc_even = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        acc_odd = cute.make_rmem_tensor(cute.make_layout(8), Float32)
        acc_even.fill(zero)
        acc_odd.fill(zero)
        surv = cutlass.Boolean(False)

        # 4 uniform 32-col wide loads = 128 cols/WG (14 retained heads + agg_hi + agg_lo across 8 rows).
        for part in cutlass.range_constexpr(3):
            dots = wide_buf.load()
            cute.copy(wide_copy, wide_src[(None, None, None, 0, part + 1)], wide_buf)
            if cutlass.const_expr(part == 2):
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(empty_tmem + ts)
            for chunk in cutlass.range_constexpr(2):
                for p in cutlass.range_constexpr(self.pairs_per_wg):
                    row = 2 * p
                    dot = 16 * chunk + row
                    base = 8 * part + 4 * chunk
                    even = cute.arch.fma_packed_f32x2(
                        (fmax(dots[dot], zero), fmax(dots[dot + 1], zero)),
                        (w_reg[(p, base)], w_reg[(p, base + 1)]),
                        (acc_even[row], acc_even[row + 1]), rnd=_RND_RN,
                    )
                    odd = cute.arch.fma_packed_f32x2(
                        (fmax(dots[dot + 8], zero), fmax(dots[dot + 9], zero)),
                        (w_reg[(p, base + 2)], w_reg[(p, base + 3)]),
                        (acc_odd[row], acc_odd[row + 1]), rnd=_RND_RN,
                    )
                    acc_even[row], acc_even[row + 1] = even
                    acc_odd[row], acc_odd[row + 1] = odd
        last = wide_buf.load()
        for p in cutlass.range_constexpr(self.pairs_per_wg):
            row = 2 * p
            even = cute.arch.fma_packed_f32x2(
                (fmax(last[row], zero), fmax(last[row + 1], zero)),
                (w_reg[(p, 24)], w_reg[(p, 25)]),
                (acc_even[row], acc_even[row + 1]), rnd=_RND_RN,
            )
            odd = cute.arch.fma_packed_f32x2(
                (fmax(last[row + 8], zero), fmax(last[row + 9], zero)),
                (w_reg[(p, 26)], w_reg[(p, 27)]),
                (acc_odd[row], acc_odd[row + 1]), rnd=_RND_RN,
            )
            surv = surv | self._pair_surv(
                even, odd,
                (last[16 + row], last[16 + row + 1]),
                (last[24 + row], last[24 + row + 1]),
                None, None,
                (pm[(p, 0)], pm[(p, 1)]), (pm[(p, 2)], pm[(p, 3)]),
                None, norm, interior, kv_idx, sWin, row0 + row,
            )
        word = Int32(cute.arch.vote_ballot_sync(surv))
        if (lane == 0) & (j < num_kv):
            gblock = kv_start // BLOCK_KV + j
            store_global_b32(mMask.iterator.toint() + cutlass.Int64(tile_base + gblock * 4) * 4, word)

    @cute.jit
    def _run_math_row_split(
        self,
        num_outer, kv_start, num_kv, cover_lo, cover_hi, split_lo, split_hi, query_start, tile,
        num_q, seq_len_kv, mask_blocks, copy_atom_t2r, kv_pipeline, q_pipeline, full_tmem, empty_tmem,
        umma_pipeline_math, sVec, sW, sPair, sWin, tCtAcc_fake, tidx, tmem, warpgroup_idx,
        mRowStart, mRowEnd, mOrigin, mInvDelta, mThBucket, mAllowance, mMask, mNorm,
    ):
        cute.arch.setmaxregister_increase(self.math_wg_registers)
        lane = cute.arch.lane_idx()
        quad = cute.arch.make_warp_uniform(cute.arch.warp_idx() % 4)
        tmem.allocate(TMEM_TOTAL_COLS if cutlass.const_expr(self.is_16) else 2 * self.num_tmem_alloc_cols)
        named_barrier_sync_unaligned(288)
        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
        epi_tidx = tidx % 128

        tmem_base = tmem_ptr if cutlass.const_expr(self.is_16) else tmem_ptr + warpgroup_idx * self.num_tmem_alloc_cols
        if cutlass.const_expr(self.compact_bf16):
            tmem_base = tmem_base + warpgroup_idx * (self.N // NUM_MATH_WG)
        tCtAcc_base = cute.make_tensor(tmem_base, tCtAcc_fake.layout)
        epi_sub_mn = (BLOCK_KV, 16)
        tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_sub_mn)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
        tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
        tTR_cC = thr_copy_t2r.partition_D(cute.make_identity_tensor(epi_sub_mn))
        tTR_rAcc = cute.make_rmem_tensor_like(tTR_cC, self.acc_dtype)
        tTR_rAcc2 = cute.make_rmem_tensor_like(tTR_cC, self.acc_dtype)
        m_coord = tTR_cC[0][0]

        if cutlass.const_expr(self.compact_bf16):
            wide_mn = (BLOCK_KV, 32)
            wide_atom = sm100_utils.get_tmem_load_op(
                self.cta_tile_shape_mnk, utils.LayoutEnum.ROW_MAJOR, self.acc_dtype, self.acc_dtype, wide_mn, False,
            )
            wide_acc = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], wide_mn)
            wide_copy = tcgen05.make_tmem_copy(wide_atom, wide_acc[(None, None, 0, 0, 0)])
            wide_thr = wide_copy.get_slice(epi_tidx)
            wide_src_base = wide_thr.partition_S(wide_acc)
            wide_coords = wide_thr.partition_D(cute.make_identity_tensor(wide_mn))
            wide_buf = cute.make_rmem_tensor_like(wide_coords, self.acc_dtype)

        q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        q_pipeline.consumer_wait(q_cons)
        R = self.retained
        self._load_windows(tidx, query_start, num_q, seq_len_kv, split_lo, split_hi, mRowStart, mRowEnd, sWin)
        if cutlass.const_expr(self.is_16):
            if tidx < self.block_q:
                r = tidx
                g_r, lr = r // self.rows_per_wg, r % self.rows_per_wg
                p_r, pr = lr // 2, lr % 2
                row = min(query_start + r, num_q - 1)
                a = self.pair_floats - 4
                for m_i in cutlass.range_constexpr(a // 2):
                    sPair[(g_r, p_r, 2 * m_i + pr)] = sW[(r, R + m_i, 0)]
                sPair[(g_r, p_r, a + pr)] = mAllowance[row]
                sPair[(g_r, p_r, a + 2 + pr)] = loose_raw_gate(mInvDelta[row], mOrigin[row], mThBucket[row])
        else:
            q_cols = self.q_cols
            total_w = self.block_q * q_cols
            for step_w in cutlass.range_constexpr(2):
                pos = tidx + step_w * self.num_math_threads
                if pos < total_w:
                    r, c = pos // q_cols, pos % q_cols
                    w = sW[(r, c, 0)]
                    if c < R:
                        w = w * Float32(0.5)
                    g_r, lr = r // self.rows_per_wg, r % self.rows_per_wg
                    sPair[(g_r, lr // 2, 2 * c + lr % 2)] = w
            if tidx < self.block_q:
                r = tidx
                g_r, lr = r // self.rows_per_wg, r % self.rows_per_wg
                row = min(query_start + r, num_q - 1)
                sPair[(g_r, lr // 2, 2 * q_cols + lr % 2)] = mAllowance[row]
                sPair[(g_r, lr // 2, 2 * q_cols + 2 + lr % 2)] = loose_raw_gate(
                    mInvDelta[row], mOrigin[row], mThBucket[row]
                )
        cute.arch.sync_warp()
        pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_math_threads).arrive_and_wait()

        row0 = warpgroup_idx * self.rows_per_wg
        w_reg = cute.make_rmem_tensor(
            cute.make_layout((self.pairs_per_wg, self.num_w_reg), stride=(self.num_w_reg, 1)), Float32
        )
        pm = None
        if cutlass.const_expr(self.is_16):
            pm = cute.make_rmem_tensor(
                cute.make_layout((self.pairs_per_wg, self.pair_floats), stride=(self.pair_floats, 1)), Float32
            )
            weight_factor = Float32(0.5 if self.use_lin else 1.0)
            for p in cutlass.range_constexpr(self.pairs_per_wg):
                for c in cutlass.range_constexpr(R):
                    w_reg[(p, 2 * c)] = sW[(row0 + 2 * p, c, 0)] * weight_factor
                    w_reg[(p, 2 * c + 1)] = sW[(row0 + 2 * p + 1, c, 0)] * weight_factor
                for m_i in cutlass.range_constexpr(self.pair_floats):
                    pm[(p, m_i)] = sPair[(warpgroup_idx, p, m_i)]
        else:
            for p in cutlass.range_constexpr(self.pairs_per_wg):
                for wi in cutlass.range_constexpr(self.num_w_reg):
                    w_reg[(p, wi)] = sPair[(warpgroup_idx, p, wi)]

        kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_kv_stages)
        tile_base = ((2 * tile + warpgroup_idx) * mask_blocks) * 4 + quad

        if cutlass.const_expr(self.is_16):
            nstages = self.num_tmem_stages
            ts = Int32(0) if cutlass.const_expr(self.compact_bf16) else warpgroup_idx
            tph = Int32(0)
            for t in cutlass.range(num_outer, unroll=1):
                kv_stage = kv_cons.index
                for half in cutlass.range_constexpr(2):
                    j = 2 * t + half
                    if cutlass.const_expr(self.compact_bf16):
                        key = kv_start + j * BLOCK_KV + m_coord
                        norm = Float32(0.0)
                        if key < seq_len_kv:
                            norm = mNorm[key]
                        cute.arch.mbarrier_wait(full_tmem + ts, tph)
                        cute.arch.sync_warp()
                        wide_src = wide_src_base[(None, None, None, None, None, ts)]
                        cute.copy(wide_copy, wide_src[(None, None, None, 0, 0)], wide_buf)
                        self._eval_compact_bf16_block(
                            j, num_kv, kv_start, cover_lo, cover_hi, norm, row0, m_coord, lane, tile_base,
                            wide_src, wide_copy, wide_buf, w_reg, pm, sWin, mMask, empty_tmem, ts,
                        )
                    else:
                        cute.arch.mbarrier_wait(full_tmem + ts, tph)
                        cute.arch.sync_warp()
                        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, ts)]
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, self.lin_chunk)], tTR_rAcc)
                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc2)
                        scale = sVec[(half * BLOCK_KV + m_coord, kv_stage, 0)]
                        norm = sVec[(half * BLOCK_KV + m_coord, kv_stage, 1)]
                        if cutlass.const_expr(half == 1):
                            cute.arch.sync_warp()
                            kv_pipeline.consumer_release(kv_cons)
                            kv_cons.advance()
                        lin_vec = tTR_rAcc.load()
                        self._eval_row_split_block(
                            j, num_kv, kv_start, cover_lo, cover_hi, scale, norm, lin_vec, row0, m_coord, lane,
                            tile_base, tTR_tAcc, tiled_copy_t2r, tTR_rAcc, tTR_rAcc2, w_reg, pm, sPair, sWin, mMask,
                            warpgroup_idx, empty_tmem, ts, None, None,
                        )
                    next_stage = ts + self.q_stages
                    wrap = next_stage >= nstages
                    ts = select_i32(wrap, next_stage - nstages, next_stage)
                    tph = tph ^ Int32(wrap)
        else:
            tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, 0)]
            umma_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            for j in cutlass.range(num_outer, unroll=1):
                umma_pipeline_math.consumer_wait(umma_cons)
                cute.arch.sync_warp()
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, self.lin_chunk)], tTR_rAcc)
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc2)
                scale = sVec[(m_coord, kv_cons.index, 0)]
                norm = sVec[(m_coord, kv_cons.index, 1)]
                cute.arch.sync_warp()
                kv_pipeline.consumer_release(kv_cons)
                kv_cons.advance()
                lin_vec = tTR_rAcc.load()
                self._eval_row_split_block(
                    j, num_kv, kv_start, cover_lo, cover_hi, scale, norm, lin_vec, row0, m_coord, lane, tile_base,
                    tTR_tAcc, tiled_copy_t2r, tTR_rAcc, tTR_rAcc2, w_reg, pm, sPair, sWin, mMask, warpgroup_idx,
                    empty_tmem, Int32(0), umma_pipeline_math, umma_cons,
                )
                umma_cons.advance()
                cute.arch.sync_warp()

        q_pipeline.consumer_release(q_cons)
        pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_math_threads).arrive_and_wait()
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)

    @cute.jit
    def _run_math_key_split(
        self,
        num_pairs, kv_start, num_kv, cover_lo, cover_hi, split_lo, split_hi, query_start, tile,
        num_q, seq_len_kv, mask_blocks, copy_atom_t2r, kv_pipeline_math, q_pipeline,
        umma_pipeline_math, sVec, sW, sPair, sWin, tCtAcc_fake, tidx, tmem, warpgroup_idx,
        mRowStart, mRowEnd, mOrigin, mInvDelta, mThBucket, mAllowance, mMask,
    ):
        cute.arch.setmaxregister_increase(self.math_wg_registers)
        lane = cute.arch.lane_idx()
        quad = cute.arch.make_warp_uniform(cute.arch.warp_idx() % 4)
        tmem.allocate(2 * self.num_tmem_alloc_cols)
        named_barrier_sync_unaligned(288)
        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
        tCtAcc = cute.make_tensor(tmem_ptr + warpgroup_idx * self.num_tmem_alloc_cols, tCtAcc_fake.layout)
        epi_tidx = tidx % 128
        epi_sub_mn = (BLOCK_KV, self.N // NUM_EPI_SUBTILES)
        tAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, None)], epi_sub_mn)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)[(None, None, None, None, None, 0)]
        tTR_cC = thr_copy_t2r.partition_D(cute.make_identity_tensor(epi_sub_mn))
        tTR_rAcc = cute.make_rmem_tensor_like(tTR_cC, self.acc_dtype)
        m_coord = tTR_cC[0][0]

        q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        q_pipeline.consumer_wait(q_cons)
        self._load_windows(tidx, query_start, num_q, seq_len_kv, split_lo, split_hi, mRowStart, mRowEnd, sWin)
        if tidx < self.block_q * self.cols:
            r, c = tidx // self.cols, tidx % self.cols
            w = sW[(r, c, 0)]
            if c < self.retained:
                w = w * Float32(0.5)
            sPair[(r // 2, 2 * c + r % 2)] = w
        if tidx < self.block_q:
            row = min(query_start + tidx, num_q - 1)
            sPair[(tidx // 2, 2 * self.cols + tidx % 2)] = mAllowance[row]
            sPair[(tidx // 2, 2 * self.cols + 2 + tidx % 2)] = loose_raw_gate(
                mInvDelta[row], mOrigin[row], mThBucket[row]
            )
        cute.arch.sync_warp()
        pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_math_threads).arrive_and_wait()

        w_reg = cute.make_rmem_tensor(cute.make_layout((4, self.num_w_reg), stride=(self.num_w_reg, 1)), Float32)
        for pp in cutlass.range_constexpr(4):
            for wi in cutlass.range_constexpr(self.num_w_reg):
                w_reg[(pp, wi)] = sPair[(pp, wi)]

        kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_kv_stages)
        umma_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        tile_base = (tile * mask_blocks) * 4 + quad
        for pair in cutlass.range(num_pairs, unroll=1):
            j = pair * NUM_MATH_WG + warpgroup_idx
            umma_pipeline_math.consumer_wait(umma_cons)
            cute.arch.sync_warp()
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc)
            norm = sVec[(m_coord, kv_cons.index, warpgroup_idx)]
            cute.arch.sync_warp()
            kv_pipeline_math.consumer_release(kv_cons)
            kv_cons.advance()
            cute.arch.fence_view_async_tmem_load()
            blk_lo = kv_start + j * BLOCK_KV
            kv_idx = blk_lo + m_coord
            interior = (blk_lo >= cover_lo) & (blk_lo + BLOCK_KV <= cover_hi)
            surv = cutlass.Boolean(False)
            for e in cutlass.range_constexpr(NUM_EPI_SUBTILES):
                if e > 0:
                    cute.arch.fence_view_async_tmem_load()
                if e == NUM_EPI_SUBTILES - 1:
                    umma_pipeline_math.consumer_release(umma_cons)
                    umma_cons.advance()
                acc = tTR_rAcc.load()
                if e + 1 < NUM_EPI_SUBTILES:
                    cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, e + 1)], tTR_rAcc)
                acc0 = (Float32(0.0), Float32(0.0))
                acc1 = (Float32(0.0), Float32(0.0))
                for c in cutlass.range_constexpr(0, self.retained, 2):
                    v0 = (acc[2 * c], acc[2 * c + 1])
                    p0 = cute.arch.add_packed_f32x2(v0, (abs_f32(v0[0]), abs_f32(v0[1])), rnd=_RND_RN)
                    w00 = w_reg[(e, 2 * c)] if cutlass.const_expr(2 * c < self.num_w_reg) else sPair[(e, 2 * c)]
                    w01 = w_reg[(e, 2 * c + 1)] if cutlass.const_expr(2 * c + 1 < self.num_w_reg) else sPair[(e, 2 * c + 1)]
                    acc0 = cute.arch.fma_packed_f32x2(p0, (w00, w01), acc0, rnd=_RND_RN)
                    v1 = (acc[2 * c + 2], acc[2 * c + 3])
                    p1 = cute.arch.add_packed_f32x2(v1, (abs_f32(v1[0]), abs_f32(v1[1])), rnd=_RND_RN)
                    w10 = w_reg[(e, 2 * c + 2)] if cutlass.const_expr(2 * c + 2 < self.num_w_reg) else sPair[(e, 2 * c + 2)]
                    w11 = w_reg[(e, 2 * c + 3)] if cutlass.const_expr(2 * c + 3 < self.num_w_reg) else sPair[(e, 2 * c + 3)]
                    acc1 = cute.arch.fma_packed_f32x2(p1, (w10, w11), acc1, rnd=_RND_RN)
                k = 2 * self.retained
                a = 2 * self.cols
                agg = cute.arch.fma_packed_f32x2(
                    (acc[k + 2], acc[k + 3]),
                    (sPair[(e, k + 2)], sPair[(e, k + 3)]),
                    cute.arch.mul_packed_f32x2((acc[k], acc[k + 1]), (sPair[(e, k)], sPair[(e, k + 1)]), rnd=_RND_RN),
                    rnd=_RND_RN,
                )
                reduced = cute.arch.add_packed_f32x2(
                    cute.arch.add_packed_f32x2(acc0, acc1, rnd=_RND_RN),
                    (-fmax(agg[0], Float32(0.0)), -fmax(agg[1], Float32(0.0))),
                    rnd=_RND_RN,
                )
                bound = cute.arch.fma_packed_f32x2(
                    (sPair[(e, a)], sPair[(e, a + 1)]),
                    (norm, norm),
                    reduced,
                    rnd=_RND_RN,
                )
                g0, g1 = sPair[(e, a + 2)], sPair[(e, a + 3)]
                keep = (
                    (bound[0] > g0) | (bound[0] != bound[0]) | (g0 != g0),
                    (bound[1] > g1) | (bound[1] != bound[1]) | (g1 != g1),
                )
                for half_row in cutlass.range_constexpr(2):
                    r = 2 * e + half_row
                    in_win = interior | ((kv_idx >= sWin[(r, 0)]) & (kv_idx < sWin[(r, 1)]))
                    surv = surv | (keep[half_row] & in_win)
            word = Int32(cute.arch.vote_ballot_sync(surv))
            if (lane == 0) & (j < num_kv):
                gblock = kv_start // BLOCK_KV + j
                store_global_b32(mMask.iterator.toint() + cutlass.Int64(tile_base + gblock * 4) * 4, word)
            cute.arch.sync_warp()

        q_pipeline.consumer_release(q_cons)
        pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_math_threads).arrive_and_wait()
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)
