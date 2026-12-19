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
#   * 16-col FP8 (R=14): 16 rows/CTA row-split over 256-key KV tiles (4 KV stages),
#     linear decomposition (N=144, 0 ReLU ops), 3-stage TMEM ring, double-buffered LDTM.x16.
#   * 24-col FP8 (R=22): 16 rows/CTA row-split over 256-key KV tiles (4 KV stages),
#     linear decomposition (N=208, 0 ReLU ops), 2 private TMEM slots (4-warp mbarriers),
#     column-major-across-8-rows operand, 128 register-cached weights (0 spills, 88% SM).
#   * 16-col BF16 K=128 / K=64 (R=14): 16 rows/CTA single-UMMA (N=256, 2-stage TMEM ring,
#     4x LDTM.x32, sVec TMA). K=128 uses packed FADD2(x, |x|); K=64 uses 1-BF16 agg + 1-BF16
#     lin (0 ReLU ops) with Joint Q+K Stiefel tail bound (88.5% SM).
#   * 24-col BF16 K=64 (R=22): 16 rows/CTA row-split over 256-key KV tiles (N=192, 2 private
#     TMEM slots, 6x LDTM.x32, 1-BF16 agg + 1-BF16 lin, 0 spills, 95% SM).
#   * 24-col BF16 K=128 (R=22): 8 rows/CTA key-split over 128-key KV tiles (N=192, 2 KV
#     stages/WG, 0 spills).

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

from .common import (
    abs_f32, copy_shared_16, cp_async_16, cp_async_mbarrier_arrive, fmax, loose_raw_gate, select_i32, store_global_b32,
)
from .scan_sm100 import _RND_RN, named_barrier_sync_unaligned

BLOCK_KV = 128
SPLIT_KV = 256
COLS = 16
COLS_24 = 24
HEAD_DIM = 128
NUM_KV_STAGES = 4
NUM_W_REG_24 = 32  # 16 heads x 2 rows/pair x 4 pairs = 128 floats -> 0 stack spill at 224 regs
NUM_EPI_SUBTILES = 4
NUM_MATH_WG = 2
TMEM_TOTAL_COLS = 512


class PruneSm100:
    """SM100 score-upper-bound pruning kernel parameterized by ``bf16``, ``cols`` (16 or 24),
    ``head_dim`` (128 full, or 64 for BF16 SVD-Q prefix early-stop with tail bound), and
    ``seg_count`` (0 for global negative aggregate, or 16/32 for prefetched PAA segment switching)."""

    def __init__(self, *, bf16: bool = False, cols: int = COLS, head_dim: int = HEAD_DIM, seg_count: int = 0):
        assert cols in (COLS, COLS_24), f"PruneSm100 supports cols in ({COLS}, {COLS_24}), got {cols}"
        assert head_dim in (64, HEAD_DIM), f"PruneSm100 supports head_dim in (64, {HEAD_DIM}), got {head_dim}"
        assert not (head_dim < HEAD_DIM and not bf16), "head_dim=64 prefix mode is BF16-only"
        assert seg_count in (0, 16, 32), f"PruneSm100 supports seg_count in (0, 16, 32), got {seg_count}"
        assert not (seg_count > 0 and cols != COLS), "seg_count > 0 is only supported for 16-col modes"
        self.bf16 = bf16
        self.cols = cols
        self.head_dim = head_dim
        self.seg_count = seg_count
        self.seg_mode = seg_count > 0
        self.seg_shift = 5 if seg_count == 32 else 4
        self.has_tail = head_dim < HEAD_DIM
        self.is_16 = cols == COLS
        self.row_split = not (bf16 and cols == COLS_24 and not self.has_tail)
        self.use_lin = not bf16
        self.use_bf16_lin = bf16 and self.has_tail
        self.compact = bf16 and self.is_16
        self.fast_fp8_24 = (not bf16) and (cols == COLS_24)
        self.rs192_k64 = bf16 and (cols == COLS_24) and self.has_tail
        self.private_2stg = self.fast_fp8_24 or self.rs192_k64
        self.retained = cols - 2  # 14 or 22 retained heads
        self.block_q = 16 if self.row_split else 8
        self.rows_per_wg = 8
        self.pairs_per_wg = 4
        self.q_stages = 2 if (self.row_split and not self.compact) else 1
        self.q_cols = cols + (2 if self.use_lin else 0)  # 16 (BF16 16c), 18 (FP8 16c), 24 (BF16 24c), 26 (FP8 24c)
        self.w_cols = cols + (4 if self.use_lin else 0)  # 16B TMA aligned: 16, 20, 24, 28
        self.N = (
            self.block_q * self.q_cols
            if self.compact
            else self.rows_per_wg * self.q_cols
        )
        self.tile_kv = SPLIT_KV if self.row_split else BLOCK_KV
        self.has_s = (not bf16) or self.has_tail
        self.norm_index = 1 if self.has_s else 0
        self.num_vec_ch = self.norm_index + 1
        self.num_kv_stages = (4 if self.has_tail else 2) if bf16 else NUM_KV_STAGES
        self.a_stages = (2 * self.num_kv_stages) if self.row_split else self.num_kv_stages
        self.num_tmem_stages = 1 if not self.row_split else (2 if (self.compact or self.private_2stg) else 3)
        self.lin_chunk = 8
        self.chunks_per_pair = 2
        if self.fast_fp8_24:
            self.num_w_reg = NUM_W_REG_24
            self.pair_floats = 12 + (2 * self.retained - self.num_w_reg)  # 12 meta + 12 overflow = 24
        elif self.rs192_k64:
            self.num_w_reg = NUM_W_REG_24
            self.pair_floats = 6 + (2 * self.retained - self.num_w_reg)  # 6 meta + 12 overflow = 18
        elif self.is_16:
            self.num_w_reg = 2 * self.retained
            self.pair_floats = (6 if self.has_tail else 4) if self.compact else 12
        else:
            # BF16 K=128 24-col key-split (32 floats = 16 heads in regs -> 12.65 ms, LOCAL:0)
            self.num_w_reg = NUM_W_REG_24
            self.pair_floats = 2 * self.q_cols + 4
        self.kv_mbar_count = self.num_kv_stages * (2 if self.row_split else 4)
        self.tmem_mbar_count = (2 * self.num_tmem_stages) if self.row_split else 4
        self.num_math_threads = 256
        self.threads_per_cta = 384
        # SM100 384-thread CTA register pool (65,536 regs/SM; B200 ABBA + cuobjdump):
        # - FP8 seg_mode and FP8 24-col (fast_fp8_24) use 232/40 (256*232 + 128*40 = 64,512 <= 65,536):
        #   * FP8 16-col seg_mode vs 224/56: -6.5%..-9.8% across 128K/512K/1M (6.89->6.21, 30.73->28.17,
        #     61.76->57.76 ms), paired with unroll=1 in FP8 `_commit_seg_sq_32t` for cuobjdump REG:168
        #     STACK:0 LDL:0 STL:0 (vs STACK:24 LDL:5 STL:5 with range_constexpr(8)).
        #   * FP8 24-col global (fast_fp8_24) vs 224/56: -1.15%..-2.22% across 256K/512K/1M (14.728->14.445,
        #     33.603->33.221, 60.803->59.483 ms, 12-rep ABBA, bit-exact), cuobjdump REG:168 STACK:0 LDL:0 STL:0.
        # - FP8 16-col global and all BF16 K=128/K=64 modes stay at 224/56 (256*224 + 128*56 = 64,512,
        #   REG:168 STACK:0 LDL:0 STL:0; FP8 16-col global at 232/40 spills STACK:24 LDL:9 STL:5 and slows
        #   -13.7%..-17.4%; BF16 K=128 seg_mode at 232/40 spills STACK:16 LDL:3 STL:3 and slows 88.41->88.55 ms).
        fp8_hi_reg = (not self.bf16) and (self.seg_mode or self.fast_fp8_24)
        self.math_wg_registers = 232 if fp8_hi_reg else 224
        self.specialized_wg_registers = 40 if fp8_hi_reg else 56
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
        self.mma_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], k * (self.head_dim // k))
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
        kv: cute.Tensor,  # [seq_len_kv, head_dim] uint8 (FP8 E4M3 bits) or bf16
        q_pairs: cute.Tensor,  # [wg_blocks * N, head_dim, 1] uint8 or bf16
        w_prune: cute.Tensor,  # [num_q, w_cols] f32
        kv_scales: cute.Tensor,  # [>= seq_len_kv] f32 (kv_scales for FP8, tail_norm for BF16 K=64)
        knsc: cute.Tensor,  # [>= seq_len_kv] f32
        row_start: cute.Tensor,
        row_end: cute.Tensor,
        origin: cute.Tensor,
        inv_delta: cute.Tensor,
        th_bucket: cute.Tensor,
        allowance: cute.Tensor,  # [num_q] f32
        l_tail: cute.Tensor,  # [num_q] f32 (used when head_dim < 128; dummy allowance otherwise)
        mask: cute.Tensor,  # [2 * tiles * mask_blocks * 4] i32
        flag: cute.Tensor,  # [1] i32
        q_seg: cute.Tensor,  # [seg_rows, head_dim] uint8 or bf16 (16-col segmented agg rows; dummy for 24-col)
        meta_seg: cute.Tensor,  # [meta_rows, 4] f32 (scale_hi, scale_lo, allow, l_tail; dummy for 24-col)
        seg_flag: cute.Tensor,  # [1] i32 (1 = enable 16-segment PAA switching)
        num_q: Int32,
        seq_len_kv: Int32,
        mask_blocks: Int32,
        num_splits: Int32,
        expected_flag: Int32,
        seg_enable: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.bf16):
            kv_typed, b = kv, q_pairs
        else:
            kv_typed = cute.recast_tensor(kv, cutlass.Float8E4M3FN)
            b = cute.recast_tensor(q_pairs, cutlass.Float8E4M3FN)
        a = cute.make_tensor(
            kv_typed.iterator, cute.make_layout((seq_len_kv, self.head_dim, 1), stride=(kv_typed.layout.stride[0], 1, 0))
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
            a, a_smem_single, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        b_smem_single = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id),
            b, b_smem_single, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        w_layout = cute.make_layout((self.block_q, self.w_cols), stride=(self.w_cols, 1))
        tma_atom_w, tma_tensor_w = cpasync.make_tiled_tma_atom(
            tma_load_op, w_prune, w_layout, (self.block_q, self.w_cols)
        )
        tma_atom_n, tma_tensor_n = cpasync.make_tiled_tma_atom(
            tma_load_op, knsc, cute.make_layout((self.tile_kv,)), (self.tile_kv,)
        )
        if cutlass.const_expr(self.has_s):
            tma_atom_s, tma_tensor_s = cpasync.make_tiled_tma_atom(
                tma_load_op, kv_scales, cute.make_layout((self.tile_kv,)), (self.tile_kv,)
            )
        else:
            tma_atom_s, tma_tensor_s = tma_atom_n, tma_tensor_n
        self.num_q_tma_bytes = (
            self.q_stages * cute.size_in_bytes(b.element_type, b_smem_single) + self.block_q * self.w_cols * 4
        )
        self.num_kv_tma_bytes = (
            self.tile_kv * self.head_dim * (a.element_type.width // 8)
            + self.num_vec_ch * self.tile_kv * 4
        )

        @cute.struct
        class SharedStorage:
            kv_mbar: cute.struct.MemRange[cutlass.Int64, self.kv_mbar_count]
            q_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_mbar: cute.struct.MemRange[cutlass.Int64, self.tmem_mbar_count]
            seg_mbar: cute.struct.MemRange[cutlass.Int64, 13 if self.seg_mode else 1]
            tmem_holding_buf: Int32

        num_tiles = (num_q + self.block_q - 1) // self.block_q
        self.kernel(
            tiled_mma,
            tma_atom_a, tma_tensor_a,
            tma_atom_b, tma_tensor_b,
            tma_atom_w, tma_tensor_w,
            tma_atom_s, tma_tensor_s,
            tma_atom_n, tma_tensor_n,
            row_start, row_end, origin, inv_delta, th_bucket, allowance, l_tail, mask, flag,
            q_seg, meta_seg, seg_flag,
            num_q, seq_len_kv, mask_blocks, num_splits, expected_flag, seg_enable,
            self.cluster_layout_vmnk, self.a_smem_layout_staged, self.b_smem_layout_staged, SharedStorage,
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
        tma_atom_a: cute.CopyAtom, mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom, mB_nkl: cute.Tensor,
        tma_atom_w: cute.CopyAtom, mW: cute.Tensor,
        tma_atom_s: cute.CopyAtom, mS: cute.Tensor,
        tma_atom_n: cute.CopyAtom, mN: cute.Tensor,
        mRowStart: cute.Tensor, mRowEnd: cute.Tensor, mOrigin: cute.Tensor, mInvDelta: cute.Tensor,
        mThBucket: cute.Tensor, mAllowance: cute.Tensor, mLTail: cute.Tensor, mMask: cute.Tensor, mFlag: cute.Tensor,
        mQSeg: cute.Tensor, mMetaSeg: cute.Tensor, mSegFlag: cute.Tensor,
        num_q: Int32, seq_len_kv: Int32, mask_blocks: Int32, num_splits: Int32, expected_flag: Int32, seg_enable: Int32,
        cluster_layout_vmnk: cute.Layout, a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout, SharedStorage: cutlass.Constexpr,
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
        if cutlass.const_expr(self.seg_mode):
            flag_ok = flag_ok & (mSegFlag[0] != Int32(0)) & (seg_enable != Int32(0))
        elif cutlass.const_expr(self.is_16):
            flag_ok = flag_ok & ((mSegFlag[0] == Int32(0)) | (seg_enable == Int32(0)))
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
                for atom in (tma_atom_a, tma_atom_b, tma_atom_w, tma_atom_n):
                    cpasync.prefetch_descriptor(atom)
                if cutlass.const_expr(self.has_s):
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
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, 1 if self.private_2stg else self.num_tmem_stages)
            )
            copy_atom_t2r = sm100_utils.get_tmem_load_op(
                self.cta_tile_shape_mnk, utils.LayoutEnum.ROW_MAJOR, self.acc_dtype, self.acc_dtype, (BLOCK_KV, 16), False
            )

            if cutlass.const_expr(self.row_split):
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
                seg_umma_done = storage.seg_mbar.data_ptr()
                seg_buf_ready = seg_umma_done + (1 if self.seg_mode else 0)
                seg_buf_done = seg_umma_done + (3 if self.seg_mode else 0)
                seg_meta_ready = seg_umma_done + (5 if self.seg_mode else 0)
                seg_meta_done = seg_umma_done + (9 if self.seg_mode else 0)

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
                sVec = smem.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout(
                        (self.tile_kv, self.num_kv_stages, self.num_vec_ch),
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
                sRange = smem.allocate_tensor(
                    element_type=Int32, layout=cute.make_layout((7,)), byte_alignment=16
                )
                if tidx == 0:
                    sRange[0] = kv_start
                    sRange[1] = num_kv
                    sRange[2] = cover_lo
                    sRange[3] = cover_hi
                    sRange[4] = split_lo
                    sRange[5] = split_hi
                    if cutlass.const_expr(self.seg_mode):
                        mid0 = min(kv_start + Int32(128), seq_len_kv - Int32(1))
                        sRange[6] = min(
                            Int32((cutlass.Int64(mid0) * cutlass.Int64(self.seg_count)) // cutlass.Int64(seq_len_kv)),
                            Int32(self.seg_count - 1),
                        )
                    else:
                        sRange[6] = Int32(0)
                    for i in cutlass.range_constexpr(self.num_tmem_stages):
                        cute.arch.mbarrier_init(full_tmem + i, 1)
                        cute.arch.mbarrier_init(empty_tmem + i, 8 if self.compact else 4)
                    if cutlass.const_expr(self.seg_mode):
                        cute.arch.mbarrier_init(seg_umma_done, 1)
                        for i in cutlass.range_constexpr(2):
                            cute.arch.mbarrier_init(seg_buf_ready + i, 32)
                            cute.arch.mbarrier_init(seg_buf_done + i, 1)
                        for i in cutlass.range_constexpr(4):
                            cute.arch.mbarrier_init(seg_meta_ready + i, 32)
                            cute.arch.mbarrier_init(seg_meta_done + i, 8)
                    cute.arch.mbarrier_init_fence()
                pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
                if cutlass.const_expr(self.seg_mode):
                    # Segmented prefetch buffers (B200 single-batch unified mirror-interleaved benchmark,
                    # cycle [(B1,M4),(B2,M2),(B2,M4),(B2,M8),(B2,M8),(B2,M4),(B2,M2),(B1,M4)] x 10 = 20 samples/cfg,
                    # calibration layer 15, 32K rows, bit-exact masks, cuobjdump REG:168 STACK:0 LOCAL:0 LDL:0 STL:0):
                    # - Operand buffer sSegBuf: fixed 2 stages (8 KB FP8 K=128, 16 KB BF16 K=128, 4 KB BF16 K=64)
                    #   hides Warp 8's 1-segment cp.async prefetch behind Warp 9's active-segment UMMA; vs 1-stage
                    #   (at sSegMeta=4) speeds up short/medium segments substantially: 4K S16 -21.7%/-22.9%
                    #   (FP8 0.444->0.347, BF16 0.645->0.497 ms), 16K S16 -11.5%/-11.2% (FP8 1.136->1.005, BF16
                    #   1.752->1.556 ms), FP8 128K 6.642->6.434 ms (-3.13%), FP8 512K 29.126->28.439 ms (-2.36%),
                    #   BF16 K=128 128K 10.257->10.060 ms (-1.92%), FP8 1M 58.240->57.650 ms (-1.01%), BF16 K=64
                    #   512K 25.974->25.717 ms (-0.99%); on 1M BF16 (128 outer tiles/seg amortizing prefetch), B1 vs B2
                    #   is flat within 0.5% (BF16 K=128 87.813->87.884 ms [+0.08%], K=64 51.379->51.618 ms [+0.46%]).
                    # - Metadata buffer sSegMeta: unified 4 stages (1024 B SMEM) vs 2 stages (512 B) and 8 stages
                    #   (2048 B) at fixed sSegBuf=2 across all 6 primary paths (M2 / M4 / M8 ms, spread = (max-min)/M4):
                    #     FP8  K=128 128K S16:  6.431 /  6.434 /  6.433 ms (spread 0.04%, M2/M4/M8 tied)
                    #     FP8  K=128   1M S32: 57.444 / 57.650 / 57.373 ms (spread 0.48%, M8 fastest)
                    #     BF16 K=128 128K S16: 10.062 / 10.060 / 10.062 ms (spread 0.02%, M4 fastest/tied)
                    #     BF16 K=128   1M S32: 87.747 / 87.884 / 87.919 ms (spread 0.20%, M2 med / M4 paired +0.13%)
                    #     BF16 K=64  512K S16: 25.429 / 25.717 / 25.700 ms (spread 1.12%, M2 fastest -1.12%)
                    #     BF16 K=64    1M S32: 50.884 / 51.618 / 51.332 ms (spread 1.42%, M2 fastest -1.42%)
                    #   Overall spread across the 6 primary paths is 0.02%–1.42% (0.02%–0.48% on K=128; 1.12%–1.42%
                    #   on BF16 K=64). cuobjdump SASS diff confirms M2/M4/M8 share identical SMEM base alignment
                    #   (0x100 for M2 & M4), identical 1-CTA/SM occupancy, and 100% identical UMMA+Math inner loops;
                    #   M2's -1.1%..-1.4% edge on BF16 K=64 stems only from merging `kn >= 2` with sSegBuf in Warp 8's
                    #   once-per-segment prefetch (-16 ins / 208 B I-cache alignment shift of LDTM.x32), saving <=0.73 ms
                    #   (<0.6% E2E on K=64 segmented calls). Conversely, on short segments (16K S16 = 4 tiles/seg,
                    #   4K BF16 S16 = 1 tile/seg), M2 incurs seg_meta_done backpressure (+0.61% on 16K FP8 1.012 vs
                    #   1.005 ms and BF16 1.565 vs 1.556 ms; +0.24% [+0.63% paired] on 4K BF16 0.498 vs 0.497 ms).
                    #   Unifying on 4 stages matches the 2-stage TMEM + 2-stage operand lookahead depth (up to 4 live
                    #   segments in flight) at 1 KB SMEM (0 occupancy impact) without M8's 2 KB + 16-mbarrier overhead
                    #   or path-specific ring-buffer specialization.
                    seg_buf_i32 = 1024 if (not self.bf16) else (512 if self.has_tail else 2048)
                    sSegBuf = smem.allocate_tensor(
                        element_type=Int32, layout=cute.make_layout((2 * seg_buf_i32,)), byte_alignment=128
                    )
                    sSegMeta = smem.allocate_tensor(
                        element_type=Float32,
                        layout=cute.make_layout((4, 2, 4, 8), stride=(64, 32, 8, 1)),
                        byte_alignment=16,
                    )
                else:
                    sSegBuf = sWin
                    sSegMeta = sPair
                tCrA = tiled_mma.make_fragment_A(sKV)
                tCrB = tiled_mma.make_fragment_B(sQ)
                pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

                if warp_idx == 8:
                    cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
                    kv_start_8 = cute.arch.make_warp_uniform(sRange[0])
                    num_kv_8 = cute.arch.make_warp_uniform(sRange[1])
                    num_outer = cute.arch.make_warp_uniform((num_kv_8 + Int32(1)) >> Int32(1))
                    gA = cute.local_tile(
                        cute.domain_offset((kv_start_8, 0, 0), mA_mkl),
                        cute.slice_(self.mma_tiler, (None, 0, None)),
                        (None, None, None),
                    )
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_atom_a, 0, cute.make_layout(1), cute.group_modes(sKV, 0, 3),
                        cute.group_modes(thr_mma.partition_A(gA), 0, 3),
                    )
                    if cutlass.const_expr(self.has_s):
                        gS = cute.local_tile(cute.domain_offset((kv_start_8,), mS), (self.tile_kv,), (None,))
                        tSsS, tSgS = cpasync.tma_partition(
                            tma_atom_s, 0, cute.make_layout(1), cute.group_modes(sVec[(None, None, 0)], 0, 1), gS
                        )
                    gN = cute.local_tile(cute.domain_offset((kv_start_8,), mN), (self.tile_kv,), (None,))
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
                    if cutlass.const_expr(self.seg_mode):
                        lane8 = cute.arch.lane_idx()
                        seg = cute.arch.make_warp_uniform(sRange[6])
                        self._prefetch_seg_32t(
                            sSegBuf, sSegMeta, mQSeg, mMetaSeg, tile, seg,
                            Int32(0), Int32(0), lane8, seg_buf_ready, seg_meta_ready,
                        )
                        t = Int32(0)
                        k_seg = Int32(0)
                        while t < num_outer:
                            t_end = num_outer
                            if seg < Int32(self.seg_count - 1):
                                seg_end_key = cute.arch.make_warp_uniform(
                                    Int32(
                                        (
                                            cutlass.Int64(seg + Int32(1)) * cutlass.Int64(seq_len_kv)
                                            + cutlass.Int64(self.seg_count - 1)
                                        )
                                        >> cutlass.Int64(self.seg_shift)
                                    )
                                )
                                t_end = cute.arch.make_warp_uniform(min(
                                    num_outer,
                                    max(t + Int32(1), (seg_end_key - kv_start_8 + Int32(127)) >> Int32(8)),
                                ))
                            if t_end < num_outer:
                                kn = k_seg + Int32(1)
                                bq = kn & Int32(1)
                                bm = kn & Int32(3)
                                if kn >= Int32(2):
                                    cute.arch.mbarrier_wait(seg_buf_done + bq, ((kn >> Int32(1)) & Int32(1)) ^ Int32(1))
                                if kn >= Int32(4):
                                    cute.arch.mbarrier_wait(seg_meta_done + bm, ((kn >> Int32(2)) & Int32(1)) ^ Int32(1))
                                next_seg = min(seg + Int32(1), Int32(self.seg_count - 1))
                                self._prefetch_seg_32t(
                                    sSegBuf, sSegMeta, mQSeg, mMetaSeg, tile, next_seg,
                                    bq, bm, lane8, seg_buf_ready, seg_meta_ready,
                                )
                            for _t in cutlass.range(t, t_end, unroll=1):
                                kv_pipeline.producer_acquire(kv_prod)
                                bar = kv_pipeline.producer_get_barrier(kv_prod)
                                stage = kv_prod.index
                                cute.copy(tma_atom_a, tAgA[(None, 2 * _t, 0, 0)], tAsA[(None, 2 * stage)], tma_bar_ptr=bar)
                                cute.copy(
                                    tma_atom_a, tAgA[(None, 2 * _t + 1, 0, 0)], tAsA[(None, 2 * stage + 1)], tma_bar_ptr=bar
                                )
                                if cutlass.const_expr(self.has_s):
                                    cute.copy(tma_atom_s, tSgS[(None, _t)], tSsS[(None, stage)], tma_bar_ptr=bar)
                                cute.copy(tma_atom_n, tNgN[(None, _t)], tNsN[(None, stage)], tma_bar_ptr=bar)
                                kv_prod.advance()
                            t = t_end
                            seg = seg + Int32(1)
                            k_seg = k_seg + Int32(1)
                    else:
                        for t_g in cutlass.range(num_outer, unroll=1):
                            kv_pipeline.producer_acquire(kv_prod)
                            bar = kv_pipeline.producer_get_barrier(kv_prod)
                            stage = kv_prod.index
                            cute.copy(tma_atom_a, tAgA[(None, 2 * t_g, 0, 0)], tAsA[(None, 2 * stage)], tma_bar_ptr=bar)
                            cute.copy(
                                tma_atom_a, tAgA[(None, 2 * t_g + 1, 0, 0)], tAsA[(None, 2 * stage + 1)], tma_bar_ptr=bar
                            )
                            if cutlass.const_expr(self.has_s):
                                cute.copy(tma_atom_s, tSgS[(None, t_g)], tSsS[(None, stage)], tma_bar_ptr=bar)
                            cute.copy(tma_atom_n, tNgN[(None, t_g)], tNsN[(None, stage)], tma_bar_ptr=bar)
                            kv_prod.advance()
                elif warp_idx == 9:
                    cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
                    kv_start_9 = cute.arch.make_warp_uniform(sRange[0])
                    num_kv_9 = cute.arch.make_warp_uniform(sRange[1])
                    num_outer = cute.arch.make_warp_uniform((num_kv_9 + Int32(1)) >> Int32(1))
                    named_barrier_sync_unaligned(288)
                    tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                    q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
                    kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_kv_stages)
                    num_k = cute.size(tCrA.shape[2])
                    q_pipeline.consumer_wait(q_cons)
                    if cutlass.const_expr(self.private_2stg):
                        acc_0 = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[(None, None, None, 0)]
                        acc_1 = cute.make_tensor(tmem_ptr + self.num_tmem_alloc_cols, tCtAcc_fake.layout)[
                            (None, None, None, 0)
                        ]
                        tph = Int32(0)
                        for _t in cutlass.range(num_outer, unroll=1):
                            ready = kv_pipeline.consumer_try_wait(kv_cons)
                            kv_pipeline.consumer_wait(kv_cons, ready)
                            kv_stage = kv_cons.index
                            for half in cutlass.range_constexpr(2):
                                a_slice = 2 * kv_stage + half
                                cute.arch.mbarrier_wait(empty_tmem + 0, tph ^ 1)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for k in cutlass.range_constexpr(num_k):
                                    cute.gemm(tiled_mma, acc_0, tCrA[None, None, k, a_slice], tCrB[None, None, k, 0], acc_0)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                with cute.arch.elect_one():
                                    tcgen05.commit(full_tmem + 0)
                                cute.arch.mbarrier_wait(empty_tmem + 1, tph ^ 1)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                                for k in cutlass.range_constexpr(num_k):
                                    cute.gemm(tiled_mma, acc_1, tCrA[None, None, k, a_slice], tCrB[None, None, k, 1], acc_1)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                with cute.arch.elect_one():
                                    tcgen05.commit(full_tmem + 1)
                                tph = tph ^ Int32(1)
                            kv_cons.advance()
                    else:
                        tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                        ts = Int32(0)
                        tph = Int32(0)
                        nstages = self.num_tmem_stages
                        if cutlass.const_expr(self.seg_mode):
                            lane9 = cute.arch.lane_idx()
                            seg = cute.arch.make_warp_uniform(sRange[6])
                            t = Int32(0)
                            k_seg = Int32(0)
                            while t < num_outer:
                                t_end = num_outer
                                if seg < Int32(self.seg_count - 1):
                                    seg_end_key = cute.arch.make_warp_uniform(
                                        Int32(
                                            (
                                                cutlass.Int64(seg + Int32(1)) * cutlass.Int64(seq_len_kv)
                                                + cutlass.Int64(self.seg_count - 1)
                                            )
                                            >> cutlass.Int64(self.seg_shift)
                                        )
                                    )
                                    t_end = cute.arch.make_warp_uniform(min(
                                        num_outer,
                                        max(t + Int32(1), (seg_end_key - kv_start_9 + Int32(127)) >> Int32(8)),
                                    ))
                                bq = k_seg & Int32(1)
                                ph_q = (k_seg >> Int32(1)) & Int32(1)
                                cute.arch.mbarrier_wait(seg_buf_ready + bq, ph_q)
                                if k_seg > Int32(0):
                                    cute.arch.mbarrier_wait(seg_umma_done, (k_seg - Int32(1)) & Int32(1))
                                self._commit_seg_sq_32t(sQ, sSegBuf, bq, lane9)
                                cute.arch.sync_warp()
                                cute.arch.fence_view_async_shared()
                                if lane9 == Int32(0):
                                    cute.arch.mbarrier_arrive(seg_buf_done + bq)
                                for _t in cutlass.range(t, t_end, unroll=1):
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
                                    kv_cons.advance()
                                if t_end < num_outer:
                                    with cute.arch.elect_one():
                                        tcgen05.commit(seg_umma_done)
                                t = t_end
                                seg = seg + Int32(1)
                                k_seg = k_seg + Int32(1)
                        else:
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
                                kv_cons.advance()
                elif warp_idx < 8:
                    self._run_math_row_split(
                        sRange, query_start, tile,
                        num_q, seq_len_kv, mask_blocks, copy_atom_t2r, kv_pipeline, q_pipeline, full_tmem, empty_tmem,
                        seg_meta_ready, seg_meta_done, sSegMeta, sVec, sW, sPair, sWin, tCtAcc_fake, tidx, tmem,
                        warpgroup_idx, mRowStart, mRowEnd, mOrigin, mInvDelta, mThBucket, mAllowance, mLTail, mMask,
                    )
                else:
                    cute.arch.setmaxregister_decrease(self.specialized_wg_registers)
            else:
                # BF16 K=128 24-col key-split (8 rows/CTA, N=192)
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
    def _accum_abs_chunk(self, v, n_heads: cutlass.Constexpr, p: cutlass.Constexpr, w_base: cutlass.Constexpr, acc0, acc1, w_reg):
        for c in cutlass.range_constexpr(0, n_heads, 2):
            off = w_base + 2 * c
            acc0 = cute.arch.fma_packed_f32x2(
                (abs_f32(v[2 * c]), abs_f32(v[2 * c + 1])), (w_reg[(p, off)], w_reg[(p, off + 1)]), acc0, rnd=_RND_RN
            )
            acc1 = cute.arch.fma_packed_f32x2(
                (abs_f32(v[2 * c + 2]), abs_f32(v[2 * c + 3])), (w_reg[(p, off + 2)], w_reg[(p, off + 3)]), acc1, rnd=_RND_RN
            )
        return acc0, acc1

    @cute.jit
    def _pair_surv(
        self, acc0, acc1, agg_hi, agg_lo, w_agg_hi, w_agg_lo, allow, gates, scale, norm,
        interior, kv_idx, sWin, r0, l_tail=None, tnorm=None,
    ):
        if cutlass.const_expr(self.compact):
            if cutlass.const_expr(self.use_bf16_lin):
                # agg_hi is single BF16 agg, agg_lo is single BF16 lin (both scale 1.0)
                s_abs = cute.arch.add_packed_f32x2(acc0, acc1, rnd=_RND_RN)
                reduced = cute.arch.add_packed_f32x2(
                    cute.arch.add_packed_f32x2(s_abs, agg_lo, rnd=_RND_RN),
                    (-fmax(agg_hi[0], Float32(0.0)), -fmax(agg_hi[1], Float32(0.0))),
                    rnd=_RND_RN,
                )
            else:
                agg = cute.arch.add_packed_f32x2(agg_hi, agg_lo, rnd=_RND_RN)
                reduced = cute.arch.add_packed_f32x2(
                    cute.arch.add_packed_f32x2(acc0, acc1, rnd=_RND_RN),
                    (-fmax(agg[0], Float32(0.0)), -fmax(agg[1], Float32(0.0))),
                    rnd=_RND_RN,
                )
        else:
            agg = cute.arch.fma_packed_f32x2(
                agg_lo, w_agg_lo, cute.arch.mul_packed_f32x2(agg_hi, w_agg_hi, rnd=_RND_RN), rnd=_RND_RN
            )
            reduced = cute.arch.add_packed_f32x2(
                cute.arch.add_packed_f32x2(acc0, acc1, rnd=_RND_RN),
                (-fmax(agg[0], Float32(0.0)), -fmax(agg[1], Float32(0.0))),
                rnd=_RND_RN,
            )
            reduced = cute.arch.mul_packed_f32x2((scale, scale), reduced, rnd=_RND_RN)
        bound = cute.arch.fma_packed_f32x2(allow, (norm, norm), reduced, rnd=_RND_RN)
        if cutlass.const_expr(self.has_tail):
            bound = cute.arch.fma_packed_f32x2(l_tail, (tnorm, tnorm), bound, rnd=_RND_RN)
        g0, g1 = gates
        keep0 = (bound[0] > g0) | (bound[0] != bound[0]) | (g0 != g0)
        keep1 = (bound[1] > g1) | (bound[1] != bound[1]) | (g1 != g1)
        res = cutlass.Boolean(False)
        if interior:
            res = keep0 | keep1
        else:
            in0 = (kv_idx >= sWin[(r0, 0)]) & (kv_idx < sWin[(r0, 1)])
            in1 = (kv_idx >= sWin[(r0 + 1, 0)]) & (kv_idx < sWin[(r0 + 1, 1)])
            res = (keep0 & in0) | (keep1 & in1)
        return res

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
    def _eval_fp8_16_block(
        self, j, num_kv, kv_start, cover_lo, cover_hi, scale, norm, lin_vec, row0, m_coord, lane, tile_base,
        tTR_tAcc, tiled_copy_t2r, tTR_rAcc, tTR_rAcc2, w_reg, pm, sWin, mMask, empty_tmem, ts,
        seg_vals=None,
    ):
        blk_lo = kv_start + j * BLOCK_KV
        kv_idx = blk_lo + m_coord
        interior = (blk_lo >= cover_lo) & (blk_lo + BLOCK_KV <= cover_hi)
        surv = cutlass.Boolean(False)
        for p in cutlass.range_constexpr(self.pairs_per_wg):
            buf_a, buf_b = tTR_rAcc2, tTR_rAcc
            if cutlass.const_expr(self.seg_mode):
                sv = seg_vals[p]
                w_agg_hi = (sv[0], sv[1])
                w_agg_lo = (sv[2], sv[3])
                allow = (sv[4], sv[5])
                w_lin_hi = (pm[(p, 0)], pm[(p, 1)])
                w_lin_lo = (pm[(p, 2)], pm[(p, 3)])
                gates = (pm[(p, 4)], pm[(p, 5)])
            else:
                w_agg_hi = (pm[(p, 0)], pm[(p, 1)])
                w_agg_lo = (pm[(p, 2)], pm[(p, 3)])
                w_lin_hi = (pm[(p, 4)], pm[(p, 5)])
                w_lin_lo = (pm[(p, 6)], pm[(p, 7)])
                allow = (pm[(p, 8)], pm[(p, 9)])
                gates = (pm[(p, 10)], pm[(p, 11)])

            acc0 = cute.arch.mul_packed_f32x2((lin_vec[4 * p], lin_vec[4 * p + 1]), w_lin_hi, rnd=_RND_RN)
            acc1 = cute.arch.mul_packed_f32x2((lin_vec[4 * p + 2], lin_vec[4 * p + 3]), w_lin_lo, rnd=_RND_RN)
            c0 = 2 * p
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, c0 + 1)], buf_b)
            v0 = buf_a.load()
            acc0, acc1 = self._accum_abs_chunk(v0, 8, p, 0, acc0, acc1, w_reg)

            if cutlass.const_expr(p + 1 < self.pairs_per_wg):
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, c0 + 2)], buf_a)
            else:
                cute.arch.fence_view_async_tmem_load()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(empty_tmem + ts)

            v_last = buf_b.load()
            acc0, acc1 = self._accum_abs_chunk(v_last, 6, p, 16, acc0, acc1, w_reg)
            surv = surv | self._pair_surv(
                acc0, acc1, (v_last[12], v_last[13]), (v_last[14], v_last[15]),
                w_agg_hi, w_agg_lo, allow, gates, scale, norm, interior, kv_idx, sWin, row0 + 2 * p,
            )

        word = Int32(cute.arch.vote_ballot_sync(surv))
        if (lane == 0) & (j < num_kv):
            gblock = kv_start // BLOCK_KV + j
            store_global_b32(mMask.iterator.toint() + cutlass.Int64(tile_base + gblock * 4) * 4, word)

    @cute.jit
    def _eval_compact_block(
        self, j, num_kv, kv_start, cover_lo, cover_hi, norm, tnorm, row0, m_coord, lane, tile_base,
        wide_src, wide_copy, wide_buf, w_reg, pm, sWin, mMask, empty_tmem, ts,
        seg_vals=None,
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
                    if cutlass.const_expr(self.use_bf16_lin):
                        d_ev = (abs_f32(dots[dot]), abs_f32(dots[dot + 1]))
                        d_od = (abs_f32(dots[dot + 8]), abs_f32(dots[dot + 9]))
                    else:
                        d_ev = cute.arch.add_packed_f32x2(
                            (dots[dot], dots[dot + 1]),
                            (abs_f32(dots[dot]), abs_f32(dots[dot + 1])), rnd=_RND_RN,
                        )
                        d_od = cute.arch.add_packed_f32x2(
                            (dots[dot + 8], dots[dot + 9]),
                            (abs_f32(dots[dot + 8]), abs_f32(dots[dot + 9])), rnd=_RND_RN,
                        )
                    even = cute.arch.fma_packed_f32x2(
                        d_ev, (w_reg[(p, base)], w_reg[(p, base + 1)]),
                        (acc_even[row], acc_even[row + 1]), rnd=_RND_RN,
                    )
                    odd = cute.arch.fma_packed_f32x2(
                        d_od, (w_reg[(p, base + 2)], w_reg[(p, base + 3)]),
                        (acc_odd[row], acc_odd[row + 1]), rnd=_RND_RN,
                    )
                    acc_even[row], acc_even[row + 1] = even
                    acc_odd[row], acc_odd[row + 1] = odd
        last = wide_buf.load()
        for p in cutlass.range_constexpr(self.pairs_per_wg):
            row = 2 * p
            if cutlass.const_expr(self.use_bf16_lin):
                d_ev = (abs_f32(last[row]), abs_f32(last[row + 1]))
                d_od = (abs_f32(last[row + 8]), abs_f32(last[row + 9]))
            else:
                d_ev = cute.arch.add_packed_f32x2(
                    (last[row], last[row + 1]), (abs_f32(last[row]), abs_f32(last[row + 1])), rnd=_RND_RN,
                )
                d_od = cute.arch.add_packed_f32x2(
                    (last[row + 8], last[row + 9]), (abs_f32(last[row + 8]), abs_f32(last[row + 9])), rnd=_RND_RN,
                )
            even = cute.arch.fma_packed_f32x2(
                d_ev, (w_reg[(p, 24)], w_reg[(p, 25)]), (acc_even[row], acc_even[row + 1]), rnd=_RND_RN,
            )
            odd = cute.arch.fma_packed_f32x2(
                d_od, (w_reg[(p, 26)], w_reg[(p, 27)]), (acc_odd[row], acc_odd[row + 1]), rnd=_RND_RN,
            )
            if cutlass.const_expr(self.seg_mode):
                sv = seg_vals[p]
                allow = (sv[0], sv[1])
                lt = (sv[2], sv[3]) if cutlass.const_expr(self.has_tail) else None
                gates = (pm[(p, 0)], pm[(p, 1)])
            else:
                allow = (pm[(p, 0)], pm[(p, 1)])
                lt = (pm[(p, 4)], pm[(p, 5)]) if cutlass.const_expr(self.has_tail) else None
                gates = (pm[(p, 2)], pm[(p, 3)])
            surv = surv | self._pair_surv(
                even, odd,
                (last[16 + row], last[17 + row]), (last[24 + row], last[25 + row]),
                None, None, allow, gates,
                None, norm, interior, kv_idx, sWin, row0 + row, l_tail=lt, tnorm=tnorm,
            )
        word = Int32(cute.arch.vote_ballot_sync(surv))
        if (lane == 0) & (j < num_kv):
            gblock = kv_start // BLOCK_KV + j
            store_global_b32(mMask.iterator.toint() + cutlass.Int64(tile_base + gblock * 4) * 4, word)

    @cute.jit
    def _prefetch_seg_32t(
        self, sSegBuf, sSegMeta, mQSeg, mMetaSeg, tile, seg, buf_q, buf_m, lane, seg_buf_ready, seg_meta_ready,
    ):
        """Async-prefetch segment `seg` agg rows + metadata from GMEM into double/quad-buffered SMEM (32 threads)."""
        seg_buf_bytes = 4096 if (not self.bf16) else (2048 if self.has_tail else 8192)
        buf_base = sSegBuf.iterator.toint() + buf_q * Int32(seg_buf_bytes)
        qseg_base = mQSeg.iterator.toint()
        seg_slot = cutlass.Int64(tile) * cutlass.Int64(self.seg_count) + cutlass.Int64(seg)
        if cutlass.const_expr(not self.bf16):
            # FP8 16-col K=128: 4096B = 256 x 16B (8 cp.async/lane).
            base_src = qseg_base + seg_slot * cutlass.Int64(4096)
            for rep in cutlass.range_constexpr(8):
                idx = rep * Int32(32) + lane
                cp_async_16(buf_base + idx * Int32(16), base_src + cutlass.Int64(idx * Int32(16)))
        elif cutlass.const_expr(not self.has_tail):
            # BF16 16-col K=128: 8192B = 512 x 16B (8 reps x 2 K-blocks/lane).
            base_src = qseg_base + seg_slot * cutlass.Int64(8192)
            for rep in cutlass.range_constexpr(8):
                idx = rep * Int32(32) + lane
                row = idx >> Int32(3)
                chunk = idx & Int32(7)
                row_src = base_src + cutlass.Int64(row * Int32(256))
                cp_async_16(buf_base + idx * Int32(16), row_src + cutlass.Int64(chunk * Int32(16)))
                cp_async_16(
                    buf_base + (Int32(256) + idx) * Int32(16),
                    row_src + cutlass.Int64((Int32(8) + chunk) * Int32(16)),
                )
        else:
            # BF16 16-col K=64: 2048B = 128 x 16B (4 cp.async/lane).
            base_src = qseg_base + seg_slot * cutlass.Int64(2048)
            for rep in cutlass.range_constexpr(4):
                idx = rep * Int32(32) + lane
                cp_async_16(buf_base + idx * Int32(16), base_src + cutlass.Int64(idx * Int32(16)))
        cp_async_mbarrier_arrive((seg_buf_ready + buf_q).toint())
        if lane < Int32(self.block_q):
            src_m = mMetaSeg.iterator.toint() + (seg_slot * cutlass.Int64(16) + cutlass.Int64(lane)) * cutlass.Int64(16)
            dst_m = sSegMeta.iterator.toint() + (buf_m * Int32(16) + lane) * Int32(16)
            cp_async_16(dst_m, src_m)
        cp_async_mbarrier_arrive((seg_meta_ready + buf_m).toint())

    @cute.jit
    def _commit_seg_sq_32t(self, sQ, sSegBuf, buf_q, lane):
        """Copy staged segment columns from `sSegBuf[buf_q]` into swizzled SMEM `sQ` (32 threads of Warp 9)."""
        seg_buf_bytes = 4096 if (not self.bf16) else (2048 if self.has_tail else 8192)
        sq_base = sQ.iterator.toint()
        base_swz = sq_base >> Int32(7)
        buf_base = sSegBuf.iterator.toint() + buf_q * Int32(seg_buf_bytes)
        if cutlass.const_expr(not self.bf16):
            for rep in cutlass.range(8, unroll=1):
                idx = rep * Int32(32) + lane
                r = idx >> Int32(4)
                a = (idx >> Int32(3)) & Int32(1)
                chunk = idx & Int32(7)
                stage = r >> Int32(3)
                lr = r & Int32(7)
                p = lr >> Int32(1)
                pr = lr & Int32(1)
                n = p * Int32(32) + Int32(28) + a * Int32(2) + pr
                dst_off = stage * Int32(self.N * 128) + n * Int32(128) + ((chunk ^ ((n + base_swz) & Int32(7))) * Int32(16))
                copy_shared_16(sq_base + dst_off, buf_base + idx * Int32(16))
        elif cutlass.const_expr(not self.has_tail):
            for rep in cutlass.range_constexpr(8):
                idx = rep * Int32(32) + lane
                r = idx >> Int32(4)
                a = (idx >> Int32(3)) & Int32(1)
                chunk = idx & Int32(7)
                wg = r >> Int32(3)
                lr = r & Int32(7)
                n = wg * Int32(128) + (Int32(14) + a) * Int32(8) + lr
                swz = (chunk ^ ((n + base_swz) & Int32(7))) * Int32(16)
                copy_shared_16(sq_base + n * Int32(128) + swz, buf_base + idx * Int32(16))
                copy_shared_16(
                    sq_base + Int32(self.N * 128) + n * Int32(128) + swz,
                    buf_base + (Int32(256) + idx) * Int32(16),
                )
        else:
            for rep in cutlass.range_constexpr(4):
                idx = rep * Int32(32) + lane
                r = idx >> Int32(3)
                chunk = idx & Int32(7)
                wg = r >> Int32(3)
                lr = r & Int32(7)
                n = wg * Int32(128) + Int32(14 * 8) + lr
                dst_off = n * Int32(128) + ((chunk ^ ((n + base_swz) & Int32(7))) * Int32(16))
                copy_shared_16(sq_base + dst_off, buf_base + idx * Int32(16))

    @cute.jit
    def _run_math_row_split(
        self,
        sRange, query_start, tile,
        num_q, seq_len_kv, mask_blocks, copy_atom_t2r, kv_pipeline, q_pipeline, full_tmem, empty_tmem,
        seg_meta_ready, seg_meta_done, sSegMeta, sVec, sW, sPair, sWin, tCtAcc_fake, tidx, tmem, warpgroup_idx,
        mRowStart, mRowEnd, mOrigin, mInvDelta, mThBucket, mAllowance, mLTail, mMask,
    ):
        cute.arch.setmaxregister_increase(self.math_wg_registers)
        kv_start = cute.arch.make_warp_uniform(sRange[0])
        num_kv = cute.arch.make_warp_uniform(sRange[1])
        cover_lo = cute.arch.make_warp_uniform(sRange[2])
        cover_hi = cute.arch.make_warp_uniform(sRange[3])
        split_lo = cute.arch.make_warp_uniform(sRange[4])
        split_hi = cute.arch.make_warp_uniform(sRange[5])
        num_outer = cute.arch.make_warp_uniform((num_kv + Int32(1)) >> Int32(1))
        lane = cute.arch.lane_idx()
        quad = cute.arch.make_warp_uniform(cute.arch.warp_idx() % 4)
        tmem.allocate(2 * self.num_tmem_alloc_cols if cutlass.const_expr(self.private_2stg) else TMEM_TOTAL_COLS)
        named_barrier_sync_unaligned(288)
        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
        epi_tidx = tidx % 128

        if cutlass.const_expr(self.private_2stg):
            tmem_base = tmem_ptr + warpgroup_idx * self.num_tmem_alloc_cols
        elif cutlass.const_expr(self.compact):
            tmem_base = tmem_ptr + warpgroup_idx * (self.N // NUM_MATH_WG)
        else:
            tmem_base = tmem_ptr
        tCtAcc_base = cute.make_tensor(tmem_base, tCtAcc_fake.layout)

        tTR_tAcc_base = None
        tiled_copy_t2r = None
        tTR_rAcc = None
        tTR_rAcc2 = None
        wide_src_base = None
        wide_copy = None
        wide_buf = None
        if cutlass.const_expr(self.compact or self.rs192_k64):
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
            m_coord = wide_coords[0][0]
        else:
            epi_sub_mn = (BLOCK_KV, 16)
            tAcc_epi = cute.flat_divide(tCtAcc_base[((None, None), 0, 0, None)], epi_sub_mn)
            tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
            thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
            tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)
            tTR_cC = thr_copy_t2r.partition_D(cute.make_identity_tensor(epi_sub_mn))
            tTR_rAcc = cute.make_rmem_tensor_like(tTR_cC, self.acc_dtype)
            tTR_rAcc2 = cute.make_rmem_tensor_like(tTR_cC, self.acc_dtype)
            m_coord = tTR_cC[0][0]

        q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
        q_pipeline.consumer_wait(q_cons)
        R = self.retained
        self._load_windows(tidx, query_start, num_q, seq_len_kv, split_lo, split_hi, mRowStart, mRowEnd, sWin)
        if tidx < self.block_q:
            r = tidx
            g_r, lr = r // self.rows_per_wg, r % self.rows_per_wg
            p_r, pr = lr // 2, lr % 2
            row = min(query_start + r, num_q - 1)
            n_meta = 4 if self.use_lin else 0
            a = 2 * n_meta
            for m_i in cutlass.range_constexpr(n_meta):
                sPair[(g_r, p_r, 2 * m_i + pr)] = sW[(r, R + m_i, 0)]
            sPair[(g_r, p_r, a + pr)] = mAllowance[row]
            sPair[(g_r, p_r, a + 2 + pr)] = loose_raw_gate(mInvDelta[row], mOrigin[row], mThBucket[row])
            if cutlass.const_expr(self.has_tail):
                sPair[(g_r, p_r, a + 4 + pr)] = mLTail[row]
            if cutlass.const_expr(self.fast_fp8_24 or self.rs192_k64):
                ov_base = 12 if self.fast_fp8_24 else 6
                for ex in cutlass.range_constexpr(R - self.num_w_reg // 2):
                    sPair[(g_r, p_r, ov_base + 2 * ex + pr)] = sW[(r, self.num_w_reg // 2 + ex, 0)] * Float32(0.5)
        cute.arch.sync_warp()
        pipeline.NamedBarrier(barrier_id=2, num_threads=self.num_math_threads).arrive_and_wait()

        row0 = warpgroup_idx * self.rows_per_wg
        w_reg = cute.make_rmem_tensor(
            cute.make_layout((self.pairs_per_wg, self.num_w_reg), stride=(self.num_w_reg, 1)), Float32
        )
        for p in cutlass.range_constexpr(self.pairs_per_wg):
            for c in cutlass.range_constexpr(self.num_w_reg // 2):
                w_reg[(p, 2 * c)] = sW[(row0 + 2 * p, c, 0)] * Float32(0.5)
                w_reg[(p, 2 * c + 1)] = sW[(row0 + 2 * p + 1, c, 0)] * Float32(0.5)

        pm = None
        if cutlass.const_expr(self.is_16):
            if cutlass.const_expr(self.seg_mode):
                pm_cols = 2 if self.compact else 6
                pm = cute.make_rmem_tensor(
                    cute.make_layout((self.pairs_per_wg, pm_cols), stride=(pm_cols, 1)), Float32
                )
                for p in cutlass.range_constexpr(self.pairs_per_wg):
                    if cutlass.const_expr(self.compact):
                        pm[(p, 0)] = sPair[(warpgroup_idx, p, 2)]
                        pm[(p, 1)] = sPair[(warpgroup_idx, p, 3)]
                    else:
                        pm[(p, 0)] = sPair[(warpgroup_idx, p, 4)]
                        pm[(p, 1)] = sPair[(warpgroup_idx, p, 5)]
                        pm[(p, 2)] = sPair[(warpgroup_idx, p, 6)]
                        pm[(p, 3)] = sPair[(warpgroup_idx, p, 7)]
                        pm[(p, 4)] = sPair[(warpgroup_idx, p, 10)]
                        pm[(p, 5)] = sPair[(warpgroup_idx, p, 11)]
            else:
                pm = cute.make_rmem_tensor(
                    cute.make_layout((self.pairs_per_wg, self.pair_floats), stride=(self.pair_floats, 1)), Float32
                )
                for p in cutlass.range_constexpr(self.pairs_per_wg):
                    for m_i in cutlass.range_constexpr(self.pair_floats):
                        pm[(p, m_i)] = sPair[(warpgroup_idx, p, m_i)]

        kv_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_kv_stages)
        tile_base = ((2 * tile + warpgroup_idx) * mask_blocks) * 4 + quad
        zero = Float32(0.0)

        if cutlass.const_expr(self.fast_fp8_24):
            # FP8-Fast24: N=208, SPLIT_KV=256, 2 private TMEM slots, double-buffered LDTM.x16, 0 spills!
            src = tTR_tAcc_base[(None, None, None, None, None, 0)]
            tph = Int32(0)
            for t in cutlass.range(num_outer, unroll=1):
                kv_stage = kv_cons.index
                for half in cutlass.range_constexpr(2):
                    j = 2 * t + half
                    cute.arch.mbarrier_wait(full_tmem + warpgroup_idx, tph)
                    cute.arch.sync_warp()
                    cute.copy(tiled_copy_t2r, src[(None, None, None, 0, 0)], tTR_rAcc)
                    cute.copy(tiled_copy_t2r, src[(None, None, None, 0, 1)], tTR_rAcc2)
                    scale = sVec[(half * BLOCK_KV + m_coord, kv_stage, 0)]
                    norm = sVec[(half * BLOCK_KV + m_coord, kv_stage, 1)]
                    if cutlass.const_expr(half == 1):
                        cute.arch.sync_warp()
                        kv_pipeline.consumer_release(kv_cons)
                        kv_cons.advance()
                    blk_lo = kv_start + j * BLOCK_KV
                    kv_idx = blk_lo + m_coord
                    interior = (blk_lo >= cover_lo) & (blk_lo + BLOCK_KV <= cover_hi)
                    acc_even = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    acc_odd = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    acc_even.fill(zero)
                    acc_odd.fill(zero)
                    for ch in cutlass.range_constexpr(11):
                        cur = tTR_rAcc if cutlass.const_expr(ch % 2 == 0) else tTR_rAcc2
                        v = cur.load()
                        cute.copy(tiled_copy_t2r, src[(None, None, None, 0, ch + 2)], cur)
                        if cutlass.const_expr(ch == 10):
                            cute.arch.fence_view_async_tmem_load()
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(empty_tmem + warpgroup_idx)
                        base = 4 * ch
                        for p in cutlass.range_constexpr(4):
                            r = 2 * p
                            if cutlass.const_expr(base + 3 < self.num_w_reg):
                                w00, w01 = w_reg[(p, base)], w_reg[(p, base + 1)]
                                w10, w11 = w_reg[(p, base + 2)], w_reg[(p, base + 3)]
                            else:
                                ex_off = 12 + (base - self.num_w_reg)
                                w00, w01 = sPair[(warpgroup_idx, p, ex_off)], sPair[(warpgroup_idx, p, ex_off + 1)]
                                w10, w11 = sPair[(warpgroup_idx, p, ex_off + 2)], sPair[(warpgroup_idx, p, ex_off + 3)]
                            even = cute.arch.fma_packed_f32x2(
                                (abs_f32(v[r]), abs_f32(v[r + 1])), (w00, w01), (acc_even[r], acc_even[r + 1]), rnd=_RND_RN
                            )
                            odd = cute.arch.fma_packed_f32x2(
                                (abs_f32(v[8 + r]), abs_f32(v[9 + r])), (w10, w11), (acc_odd[r], acc_odd[r + 1]), rnd=_RND_RN
                            )
                            acc_even[r], acc_even[r + 1] = even
                            acc_odd[r], acc_odd[r + 1] = odd
                    v_agg = tTR_rAcc2.load()
                    v_lin = tTR_rAcc.load()
                    surv = cutlass.Boolean(False)
                    for p in cutlass.range_constexpr(4):
                        r = 2 * p
                        ag = cute.arch.fma_packed_f32x2(
                            (v_agg[8 + r], v_agg[9 + r]), (sPair[(warpgroup_idx, p, 2)], sPair[(warpgroup_idx, p, 3)]),
                            cute.arch.mul_packed_f32x2(
                                (v_agg[r], v_agg[r + 1]), (sPair[(warpgroup_idx, p, 0)], sPair[(warpgroup_idx, p, 1)]), rnd=_RND_RN
                            ), rnd=_RND_RN,
                        )
                        lin = cute.arch.fma_packed_f32x2(
                            (v_lin[8 + r], v_lin[9 + r]), (sPair[(warpgroup_idx, p, 6)], sPair[(warpgroup_idx, p, 7)]),
                            cute.arch.mul_packed_f32x2(
                                (v_lin[r], v_lin[r + 1]), (sPair[(warpgroup_idx, p, 4)], sPair[(warpgroup_idx, p, 5)]), rnd=_RND_RN
                            ), rnd=_RND_RN,
                        )
                        reduced = cute.arch.add_packed_f32x2(
                            cute.arch.add_packed_f32x2(
                                cute.arch.add_packed_f32x2((acc_even[r], acc_even[r + 1]), (acc_odd[r], acc_odd[r + 1]), rnd=_RND_RN),
                                lin, rnd=_RND_RN,
                            ),
                            (-fmax(ag[0], zero), -fmax(ag[1], zero)), rnd=_RND_RN,
                        )
                        reduced = cute.arch.mul_packed_f32x2((scale, scale), reduced, rnd=_RND_RN)
                        bound = cute.arch.fma_packed_f32x2(
                            (sPair[(warpgroup_idx, p, 8)], sPair[(warpgroup_idx, p, 9)]), (norm, norm), reduced, rnd=_RND_RN
                        )
                        g0, g1 = sPair[(warpgroup_idx, p, 10)], sPair[(warpgroup_idx, p, 11)]
                        k0 = (bound[0] > g0) | (bound[0] != bound[0]) | (g0 != g0)
                        k1 = (bound[1] > g1) | (bound[1] != bound[1]) | (g1 != g1)
                        if interior:
                            surv = surv | k0 | k1
                        else:
                            i0 = (kv_idx >= sWin[(row0 + r, 0)]) & (kv_idx < sWin[(row0 + r, 1)])
                            i1 = (kv_idx >= sWin[(row0 + r + 1, 0)]) & (kv_idx < sWin[(row0 + r + 1, 1)])
                            surv = surv | (k0 & i0) | (k1 & i1)
                    word = Int32(cute.arch.vote_ballot_sync(surv))
                    if (lane == 0) & (j < num_kv):
                        gblock = kv_start // BLOCK_KV + j
                        store_global_b32(mMask.iterator.toint() + cutlass.Int64(tile_base + gblock * 4) * 4, word)
                    tph = tph ^ Int32(1)
        elif cutlass.const_expr(self.rs192_k64):
            # BF16-K64-RS192: N=192, SPLIT_KV=256, 2 private TMEM slots, 6x LDTM.x32, 1-BF16 agg+lin, 0 spills!
            wide_src = wide_src_base[(None, None, None, None, None, 0)]
            tph = Int32(0)
            for t in cutlass.range(num_outer, unroll=1):
                kv_stage = kv_cons.index
                for half in cutlass.range_constexpr(2):
                    j = 2 * t + half
                    cute.arch.mbarrier_wait(full_tmem + warpgroup_idx, tph)
                    cute.arch.sync_warp()
                    cute.copy(wide_copy, wide_src[(None, None, None, 0, 0)], wide_buf)
                    tnorm = sVec[(half * BLOCK_KV + m_coord, kv_stage, 0)]
                    norm = sVec[(half * BLOCK_KV + m_coord, kv_stage, 1)]
                    if cutlass.const_expr(half == 1):
                        cute.arch.sync_warp()
                        kv_pipeline.consumer_release(kv_cons)
                        kv_cons.advance()
                    blk_lo = kv_start + j * BLOCK_KV
                    kv_idx = blk_lo + m_coord
                    interior = (blk_lo >= cover_lo) & (blk_lo + BLOCK_KV <= cover_hi)
                    acc_even = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    acc_odd = cute.make_rmem_tensor(cute.make_layout(8), Float32)
                    acc_even.fill(zero)
                    acc_odd.fill(zero)
                    for part in cutlass.range_constexpr(5):
                        dots = wide_buf.load()
                        cute.copy(wide_copy, wide_src[(None, None, None, 0, part + 1)], wide_buf)
                        if cutlass.const_expr(part == 4):
                            cute.arch.fence_view_async_tmem_load()
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(empty_tmem + warpgroup_idx)
                        for chunk in cutlass.range_constexpr(2):
                            for p in cutlass.range_constexpr(4):
                                r = 2 * p
                                dot = 16 * chunk + r
                                base = 8 * part + 4 * chunk
                                if cutlass.const_expr(base + 3 < self.num_w_reg):
                                    w00, w01 = w_reg[(p, base)], w_reg[(p, base + 1)]
                                    w10, w11 = w_reg[(p, base + 2)], w_reg[(p, base + 3)]
                                else:
                                    ex_off = 6 + (base - self.num_w_reg)
                                    w00, w01 = sPair[(warpgroup_idx, p, ex_off)], sPair[(warpgroup_idx, p, ex_off + 1)]
                                    w10, w11 = sPair[(warpgroup_idx, p, ex_off + 2)], sPair[(warpgroup_idx, p, ex_off + 3)]
                                even = cute.arch.fma_packed_f32x2(
                                    (abs_f32(dots[dot]), abs_f32(dots[dot + 1])), (w00, w01), (acc_even[r], acc_even[r + 1]), rnd=_RND_RN
                                )
                                odd = cute.arch.fma_packed_f32x2(
                                    (abs_f32(dots[dot + 8]), abs_f32(dots[dot + 9])), (w10, w11), (acc_odd[r], acc_odd[r + 1]), rnd=_RND_RN
                                )
                                acc_even[r], acc_even[r + 1] = even
                                acc_odd[r], acc_odd[r + 1] = odd
                    last = wide_buf.load()
                    surv = cutlass.Boolean(False)
                    for p in cutlass.range_constexpr(4):
                        r = 2 * p
                        ex_off = 6 + (40 - self.num_w_reg)
                        w00, w01 = sPair[(warpgroup_idx, p, ex_off)], sPair[(warpgroup_idx, p, ex_off + 1)]
                        w10, w11 = sPair[(warpgroup_idx, p, ex_off + 2)], sPair[(warpgroup_idx, p, ex_off + 3)]
                        even = cute.arch.fma_packed_f32x2(
                            (abs_f32(last[r]), abs_f32(last[r + 1])), (w00, w01), (acc_even[r], acc_even[r + 1]), rnd=_RND_RN
                        )
                        odd = cute.arch.fma_packed_f32x2(
                            (abs_f32(last[r + 8]), abs_f32(last[r + 9])), (w10, w11), (acc_odd[r], acc_odd[r + 1]), rnd=_RND_RN
                        )
                        s_abs = cute.arch.add_packed_f32x2(even, odd, rnd=_RND_RN)
                        reduced = cute.arch.add_packed_f32x2(
                            cute.arch.add_packed_f32x2(s_abs, (last[24 + r], last[25 + r]), rnd=_RND_RN),
                            (-fmax(last[16 + r], zero), -fmax(last[17 + r], zero)), rnd=_RND_RN,
                        )
                        bound = cute.arch.fma_packed_f32x2(
                            (sPair[(warpgroup_idx, p, 0)], sPair[(warpgroup_idx, p, 1)]), (norm, norm), reduced, rnd=_RND_RN
                        )
                        bound = cute.arch.fma_packed_f32x2(
                            (sPair[(warpgroup_idx, p, 4)], sPair[(warpgroup_idx, p, 5)]), (tnorm, tnorm), bound, rnd=_RND_RN
                        )
                        g0, g1 = sPair[(warpgroup_idx, p, 2)], sPair[(warpgroup_idx, p, 3)]
                        k0 = (bound[0] > g0) | (bound[0] != bound[0]) | (g0 != g0)
                        k1 = (bound[1] > g1) | (bound[1] != bound[1]) | (g1 != g1)
                        if interior:
                            surv = surv | k0 | k1
                        else:
                            i0 = (kv_idx >= sWin[(row0 + r, 0)]) & (kv_idx < sWin[(row0 + r, 1)])
                            i1 = (kv_idx >= sWin[(row0 + r + 1, 0)]) & (kv_idx < sWin[(row0 + r + 1, 1)])
                            surv = surv | (k0 & i0) | (k1 & i1)
                    word = Int32(cute.arch.vote_ballot_sync(surv))
                    if (lane == 0) & (j < num_kv):
                        gblock = kv_start // BLOCK_KV + j
                        store_global_b32(mMask.iterator.toint() + cutlass.Int64(tile_base + gblock * 4) * 4, word)
                    tph = tph ^ Int32(1)
        else:
            # 16-col modes: compact BF16 (K=128 / K=64) or FP8 16-col (N=144, 3-stage TMEM)
            nstages = self.num_tmem_stages
            ts = Int32(0) if cutlass.const_expr(self.compact) else warpgroup_idx
            tph = Int32(0)
            if cutlass.const_expr(self.seg_mode):
                seg = cute.arch.make_warp_uniform(sRange[6])
                t = Int32(0)
                k_seg = Int32(0)
                while t < num_outer:
                    t_end = num_outer
                    if seg < Int32(self.seg_count - 1):
                        seg_end_key = cute.arch.make_warp_uniform(
                            Int32(
                                (
                                    cutlass.Int64(seg + Int32(1)) * cutlass.Int64(seq_len_kv)
                                    + cutlass.Int64(self.seg_count - 1)
                                )
                                >> cutlass.Int64(self.seg_shift)
                            )
                        )
                        t_end = cute.arch.make_warp_uniform(min(
                            num_outer,
                            max(t + Int32(1), (seg_end_key - kv_start + Int32(127)) >> Int32(8)),
                        ))
                    bm = cute.arch.make_warp_uniform(k_seg & Int32(3))
                    rd_ph = cute.arch.make_warp_uniform((k_seg >> Int32(2)) & Int32(1))
                    cute.arch.mbarrier_wait(seg_meta_ready + bm, rd_ph)
                    if cutlass.const_expr(self.compact):
                        if cutlass.const_expr(self.has_tail):
                            seg_vals = tuple(
                                (
                                    sSegMeta[(bm, warpgroup_idx, p, 4)],
                                    sSegMeta[(bm, warpgroup_idx, p, 5)],
                                    sSegMeta[(bm, warpgroup_idx, p, 6)],
                                    sSegMeta[(bm, warpgroup_idx, p, 7)],
                                )
                                for p in range(self.pairs_per_wg)
                            )
                        else:
                            seg_vals = tuple(
                                (
                                    sSegMeta[(bm, warpgroup_idx, p, 4)],
                                    sSegMeta[(bm, warpgroup_idx, p, 5)],
                                )
                                for p in range(self.pairs_per_wg)
                            )
                    else:
                        seg_vals = tuple(
                            (
                                sSegMeta[(bm, warpgroup_idx, p, 0)],
                                sSegMeta[(bm, warpgroup_idx, p, 1)],
                                sSegMeta[(bm, warpgroup_idx, p, 2)],
                                sSegMeta[(bm, warpgroup_idx, p, 3)],
                                sSegMeta[(bm, warpgroup_idx, p, 4)],
                                sSegMeta[(bm, warpgroup_idx, p, 5)],
                            )
                            for p in range(self.pairs_per_wg)
                        )
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(seg_meta_done + bm)
                    for ti in cutlass.range(t, t_end, unroll=1):
                        kv_stage = kv_cons.index
                        for half in cutlass.range_constexpr(2):
                            j = 2 * ti + half
                            if cutlass.const_expr(self.compact):
                                cute.arch.mbarrier_wait(full_tmem + ts, tph)
                                cute.arch.sync_warp()
                                wide_src_t = wide_src_base[(None, None, None, None, None, ts)]
                                cute.copy(wide_copy, wide_src_t[(None, None, None, 0, 0)], wide_buf)
                                norm = sVec[(half * BLOCK_KV + m_coord, kv_stage, self.norm_index)]
                                tnorm = sVec[(half * BLOCK_KV + m_coord, kv_stage, 0)] if cutlass.const_expr(self.has_tail) else zero
                                if cutlass.const_expr(half == 1):
                                    cute.arch.sync_warp()
                                    kv_pipeline.consumer_release(kv_cons)
                                    kv_cons.advance()
                                self._eval_compact_block(
                                    j, num_kv, kv_start, cover_lo, cover_hi, norm, tnorm, row0, m_coord, lane,
                                    tile_base, wide_src_t, wide_copy, wide_buf, w_reg, pm, sWin, mMask, empty_tmem, ts,
                                    seg_vals=seg_vals,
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
                                self._eval_fp8_16_block(
                                    j, num_kv, kv_start, cover_lo, cover_hi, scale, norm, lin_vec, row0, m_coord, lane,
                                    tile_base, tTR_tAcc, tiled_copy_t2r, tTR_rAcc, tTR_rAcc2, w_reg, pm, sWin, mMask,
                                    empty_tmem, ts, seg_vals=seg_vals,
                                )
                            next_stage = ts + self.q_stages
                            wrap = next_stage >= nstages
                            ts = select_i32(wrap, next_stage - nstages, next_stage)
                            tph = tph ^ Int32(wrap)
                    t = t_end
                    seg = seg + Int32(1)
                    k_seg = k_seg + Int32(1)
            else:
                for t_g in cutlass.range(num_outer, unroll=1):
                    kv_stage = kv_cons.index
                    for half in cutlass.range_constexpr(2):
                        j = 2 * t_g + half
                        if cutlass.const_expr(self.compact):
                            cute.arch.mbarrier_wait(full_tmem + ts, tph)
                            cute.arch.sync_warp()
                            wide_src_t = wide_src_base[(None, None, None, None, None, ts)]
                            cute.copy(wide_copy, wide_src_t[(None, None, None, 0, 0)], wide_buf)
                            norm = sVec[(half * BLOCK_KV + m_coord, kv_stage, self.norm_index)]
                            tnorm = sVec[(half * BLOCK_KV + m_coord, kv_stage, 0)] if cutlass.const_expr(self.has_tail) else zero
                            if cutlass.const_expr(half == 1):
                                cute.arch.sync_warp()
                                kv_pipeline.consumer_release(kv_cons)
                                kv_cons.advance()
                            self._eval_compact_block(
                                j, num_kv, kv_start, cover_lo, cover_hi, norm, tnorm, row0, m_coord, lane,
                                tile_base, wide_src_t, wide_copy, wide_buf, w_reg, pm, sWin, mMask, empty_tmem, ts,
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
                            self._eval_fp8_16_block(
                                j, num_kv, kv_start, cover_lo, cover_hi, scale, norm, lin_vec, row0, m_coord, lane,
                                tile_base, tTR_tAcc, tiled_copy_t2r, tTR_rAcc, tTR_rAcc2, w_reg, pm, sWin, mMask,
                                empty_tmem, ts,
                            )
                        next_stage = ts + self.q_stages
                        wrap = next_stage >= nstages
                        ts = select_i32(wrap, next_stage - nstages, next_stage)
                        tph = tph ^ Int32(wrap)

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
                    (sPair[(e, a)], sPair[(e, a + 1)]), (norm, norm), reduced, rnd=_RND_RN,
                )
                g0, g1 = sPair[(e, a + 2)], sPair[(e, a + 3)]
                keep = (
                    (bound[0] > g0) | (bound[0] != bound[0]) | (g0 != g0),
                    (bound[1] > g1) | (bound[1] != bound[1]) | (g1 != g1),
                )
                if interior:
                    surv = surv | keep[0] | keep[1]
                else:
                    for half_row in cutlass.range_constexpr(2):
                        r = 2 * e + half_row
                        in_win = (kv_idx >= sWin[(r, 0)]) & (kv_idx < sWin[(r, 1)])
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
