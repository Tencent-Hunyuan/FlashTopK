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
# Modified by the FlashTopK authors (2026): the epilogue and TMEM read-out of scan_sm100.py (derived from
# FlashInfer's selective-logits candidate kernel) behind a gather warpgroup that compacts the pruning pass's
# surviving keys into tiles by cp.async, one MMA per compact tile (or two row-split MMAs sharing each
# compact tile in block_q=16 mode).
"""SM100 FlashTopK refine in CuTe DSL (FP8 or BF16, 32 heads), the second kernel of key pruning: one CTA per
8-row (key-split) or 16-row (row-split) query tile and KV split scores in full the keys prune_sm100.py's mask
keeps for the tile, and leaves select the candidates the scan would.

  * block_q=8 (key-split WGs, 184/72 regs, 0 spills): gathers one 8-row mask plane into 4 compact tiles; UMMA
    alternates M=128 x N=256 MMAs across 2 TMEM stages, math WG w consumes stage w tiles with double-buffered
    16-col TMEM readout;
  * block_q=16 (row-split WGs, 184/72 regs, 0 spills): ORs two adjacent 8-row masks on the fly so both math WGs
    (WG 0: rows 0..7, WG 1: rows 8..15, N=256 each = 512 TMEM cols) share one compacted KV stream, cutting
    scattered cp.async HBM gather traffic on long sequences with double-buffered 16-col TMEM readout.

The gate stays at the seed. Warp roles (512 threads): 0-7 math, 8-11 gather, 12 Q loader, 13 UMMA.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32
from cutlass._mlir import ir
from cutlass._mlir.dialects import cute_nvgpu as nvgpu_ir, llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from .common import (
    abs_f32,
    atomic_add_global_i32,
    cp_async_4,
    cp_async_16,
    find_nth_set,
    fp32_to_i32_bits,
    load_global_v4_b32,
    loose_raw_gate,
    select_i32,
    store_global_b32,
)
from .scan_sm100 import _RND_RN, i32_bits_to_fp32, named_barrier_sync_unaligned
from .simt import atomic_add_shared_u32, store_shared_v4_b32

BLOCK_KV = 128
BLOCK_Q = 8
BLOCK_Q_16 = 16
NUM_HEADS = 32
HEAD_DIM = 128
NUM_TILES = 4
MAX_BLOCKS = 16384  # KV blocks a CTA's range may span: its survivor prefix is in shared memory
MAX_BLOCKS_BF16 = 4096  # BF16 compact tiles are twice as large: a shorter prefix keeps shared memory under 227 KB
MAX_BLOCKS_16 = 8192
MAX_BLOCKS_16_BF16 = 2048
NUM_W_IN_REG = 12  # 96 floats in registers + double-buffered 16-col TMEM readout -> 0 spills at 184/72 regs


@dsl_user_op
def _tma_address(atom, bar, *, loc=None, ip=None):
    executable = atom.with_(tma_bar_ptr=bar, loc=loc, ip=ip)
    address = nvgpu_ir.get_tma_desc_addr(
        ir.Type.parse("!cute.ptr<!cute_nvgpu.tma_descriptor_tiled, generic, align<64>>"),
        executable._trait.value, loc=loc, ip=ip,
    )
    raw = address.value if isinstance(address, cute.Pointer) else address
    return cutlass.Int64(nvgpu_ir.cast_tma_desc_to_integer(cutlass.Int64.mlir_type, raw, loc=loc, ip=ip))


@dsl_user_op
def _gather_four_rows(dst, desc, keys, bar, *, loc=None, ip=None):
    # Every lane issues a transfer into its own four-row slice of the tile.
    args = (Int32(dst), cutlass.Int64(desc), *(Int32(key) for key in keys), Int32(bar.toint()))
    llvm.inline_asm(
        None, [arg.ir_value(loc=loc, ip=ip) for arg in args],
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
        "[$0], [$1, {0, $2, $3, $4, $5}], [$6];",
        "r,l,r,r,r,r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


def _swizzled(slot, chunk):
    """Byte offset of 16-byte chunk `chunk` of row `slot` in a 128-row K-major tile with the 128-byte swizzle: the
    tile is 128-byte column blocks of all 128 rows (one for FP8 rows, two for BF16), each row's chunks XOR-ed with
    its row mod 8."""
    return (chunk // 8) * (BLOCK_KV * 128) + slot * 128 + (((slot % 8) ^ (chunk % 8)) * 16)


def max_blocks(bf16: bool, block_q: int = BLOCK_Q) -> int:
    if block_q == BLOCK_Q_16:
        return MAX_BLOCKS_16_BF16 if bf16 else MAX_BLOCKS_16
    return MAX_BLOCKS_BF16 if bf16 else MAX_BLOCKS


class RefineSm100:
    def __init__(self, *, bf16: bool = False, block_q: int = BLOCK_Q):
        assert block_q in (BLOCK_Q, BLOCK_Q_16), f"RefineSm100 supports block_q in ({BLOCK_Q}, {BLOCK_Q_16}), got {block_q}"
        self.bf16 = bf16
        self.block_q = block_q
        self.is16 = block_q == BLOCK_Q_16
        self.rows_per_wg = BLOCK_Q
        self.elem = cutlass.BFloat16 if bf16 else cutlass.Float8E4M3FN
        self.row_bytes = HEAD_DIM * (2 if bf16 else 1)
        self.tma_gather = not bf16
        self.num_tiles_smem = 2 if (self.is16 and bf16) else NUM_TILES
        self.q_stages = 2 if self.is16 else 1
        self.max_blocks = max_blocks(bf16, block_q)
        self.N = self.rows_per_wg * NUM_HEADS  # 256 per math warpgroup (2 x 256 = 512 TMEM cols)
        self.num_w_in_reg = NUM_W_IN_REG
        self.threads_per_cta = 512
        self.num_math_threads = 256
        # 256 * 184 + 256 * 72 = 65,536 regs: 0 stack spills across math and gather/TMA/UMMA warps.
        self.math_wg_registers = 184
        self.other_registers = 72
        self.mbar_count = 2 + 2 * self.num_tiles_smem + 4
        self.acc_dtype = Float32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.mma_tiler_mn = (BLOCK_KV, self.N)

    def _setup_mma(self, dtype):
        major = utils.LayoutEnum.ROW_MAJOR.mma_major_mode()
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            dtype, dtype, major, major, self.acc_dtype, self.cta_group, self.mma_tiler_mn
        )
        k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], k * (HEAD_DIM // k))
        self.cluster_layout_vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,))
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, dtype, self.num_tiles_smem
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, dtype, self.q_stages)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tiled_mma.make_fragment_C(acc_shape))
        return tiled_mma

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,  # [seq_len_kv, 128] uint8 (FP8 E4M3 bits) or bf16, gathered by cp.async
        q: cute.Tensor,  # [num_q * 32, 128, 1] uint8 or bf16
        weights: cute.Tensor,  # [num_q, 32] f32
        kv_scales: cute.Tensor,  # [>= seq_len_kv] f32
        mask: cute.Tensor,  # [num_q_tiles * mask_blocks * 4] i32: the pruning pass's, one 8-row tile a plane
        row_start: cute.Tensor,
        row_end: cute.Tensor,
        origin: cute.Tensor,
        inv_delta: cute.Tensor,
        th_bucket: cute.Tensor,
        cand_val: cute.Tensor,
        cand_idx: cute.Tensor,
        cand_cnt: cute.Tensor,
        flag: cute.Tensor,  # [1] i32: adaptive choice flag (ignored when expected_flag == 0)
        num_q: Int32,
        seq_len_kv: Int32,
        mask_blocks: Int32,
        num_splits: Int32,
        expected_flag: Int32,  # 0: always run; -1: run iff flag[0] != 0; >0: run iff flag[0] == expected_flag
        stream: cuda.CUstream,
    ):
        b = q if cutlass.const_expr(self.bf16) else cute.recast_tensor(q, cutlass.Float8E4M3FN)
        tiled_mma = self._setup_mma(b.element_type)
        b_smem_single = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id),
            b, b_smem_single, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape,
        )
        w_layout = cute.make_layout((self.block_q, NUM_HEADS), stride=(NUM_HEADS, 1))
        tma_atom_w, tma_tensor_w = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), weights, w_layout, (self.block_q, NUM_HEADS)
        )
        self.num_q_tma_bytes = (
            self.q_stages * cute.size_in_bytes(b.element_type, b_smem_single) + self.block_q * NUM_HEADS * 4
        )

        @cute.struct
        class SharedStorage:
            # q, count, full_tile[nt], empty_tile[nt], full_tmem[2], empty_tmem[2]
            mbar: cute.struct.MemRange[cutlass.Int64, self.mbar_count]
            tmem_holding_buf: Int32

        num_tiles = (num_q + self.block_q - 1) // self.block_q
        gather_atom = None
        if cutlass.const_expr(self.tma_gather):
            indices = cute.make_tensor(
                cute.recast_ptr(kv.iterator, dtype=Int32), cute.make_layout(kv.shape, stride=(1, 0)),
            )
            layout = cute.make_composed_layout(
                self.a_smem_layout_staged.inner, 0, cute.make_layout((4, HEAD_DIM), stride=(HEAD_DIM, 1)),
            )
            gather_atom, _ = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensor2DGather4G2SOp(), kv, layout, (4, HEAD_DIM), gmem_coord_tensor=indices,
            )
        self.kernel(
            tiled_mma, tma_atom_b, tma_tensor_b, tma_atom_w, tma_tensor_w, gather_atom, kv, kv_scales, mask, row_start, row_end,
            origin, inv_delta, th_bucket, cand_val, cand_idx, cand_cnt, flag, num_q, seq_len_kv, mask_blocks,
            num_splits, expected_flag, self.a_smem_layout_staged, self.b_smem_layout_staged, SharedStorage,
        ).launch(grid=(num_tiles, num_splits, 1), block=[self.threads_per_cta, 1, 1], min_blocks_per_mp=1, stream=stream)

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_w: cute.CopyAtom,
        mW: cute.Tensor,
        gather_atom: cute.CopyAtom,
        mKV: cute.Tensor,
        mScales: cute.Tensor,
        mMask: cute.Tensor,
        mRowStart: cute.Tensor,
        mRowEnd: cute.Tensor,
        mOrigin: cute.Tensor,
        mInvDelta: cute.Tensor,
        mThBucket: cute.Tensor,
        mCandVal: cute.Tensor,
        mCandIdx: cute.Tensor,
        mCandCnt: cute.Tensor,
        mFlag: cute.Tensor,
        num_q: Int32,
        seq_len_kv: Int32,
        mask_blocks: Int32,
        num_splits: Int32,
        expected_flag: Int32,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        SharedStorage: cutlass.Constexpr,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        tile = gdimx - 1 - bidx
        query_start = tile * self.block_q

        # Skip per-row window loads when adaptive pruning chose full scan (or another branch).
        flag_ok = expected_flag == Int32(0)
        if expected_flag != Int32(0):
            fval = mFlag[0]
            flag_ok = select_i32(expected_flag < Int32(0), fval != Int32(0), fval == expected_flag) != Int32(0)
        total_blocks = (seq_len_kv + BLOCK_KV - 1) // BLOCK_KV
        blocks_per_split = (total_blocks + num_splits - 1) // num_splits
        split_lo = bidy * blocks_per_split * BLOCK_KV
        split_hi = min((bidy + 1) * blocks_per_split * BLOCK_KV, seq_len_kv)
        range_lo = seq_len_kv
        range_hi = Int32(0)
        has_work = cutlass.Boolean(False)
        if flag_ok:
            for r in cutlass.range_constexpr(self.block_q):
                row = query_start + r
                s = seq_len_kv
                e = Int32(0)
                if row < num_q:
                    s = max(min(mRowStart[row], seq_len_kv), split_lo)
                    e = min(min(mRowEnd[row], seq_len_kv), split_hi)
                nonempty = e > s
                range_lo = min(range_lo, select_i32(nonempty, s, seq_len_kv))
                range_hi = max(range_hi, select_i32(nonempty, e, 0))
            has_work = range_hi > range_lo
        kv_start = range_lo // BLOCK_KV * BLOCK_KV
        nb = Int32(0)
        if has_work:
            nb = (range_hi - kv_start + BLOCK_KV - 1) // BLOCK_KV

        if has_work:
            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)
            mbar = storage.mbar.data_ptr()
            nt = self.num_tiles_smem
            q_bar, count_bar = mbar, mbar + 1
            full_tile, empty_tile = mbar + 2, mbar + 2 + nt
            full_tmem, empty_tmem = mbar + 2 + 2 * nt, mbar + 4 + 2 * nt
            sQ = smem.allocate_tensor(
                element_type=self.elem, layout=b_smem_layout_staged.outer, byte_alignment=1024,
                swizzle=b_smem_layout_staged.inner,
            )
            sTile = smem.allocate_tensor(
                element_type=self.elem, layout=a_smem_layout_staged.outer, byte_alignment=1024,
                swizzle=a_smem_layout_staged.inner,
            )
            sMetaIdx = smem.allocate_tensor(Int32, cute.make_layout((nt, BLOCK_KV), stride=(BLOCK_KV, 1)), 16)
            sMetaScale = smem.allocate_tensor(Float32, cute.make_layout((nt, BLOCK_KV), stride=(BLOCK_KV, 1)), 16)
            sPrefix = smem.allocate_tensor(Int32, cute.make_layout((self.max_blocks + 1,)), 16)
            sW = smem.allocate_tensor(
                Float32,
                cute.make_layout((self.block_q, NUM_HEADS, 1), stride=(NUM_HEADS, 1, self.block_q * NUM_HEADS)),
                128,
            )
            sWarpWeights = smem.allocate_tensor(
                Float32, cute.make_layout((8, self.rows_per_wg, NUM_HEADS), stride=(self.N + 4, NUM_HEADS, 1)), 16
            )
            sGate = smem.allocate_tensor(Float32, cute.make_layout((self.block_q,)), 16)
            sWin = smem.allocate_tensor(Int32, cute.make_layout((self.block_q, 2), stride=(2, 1)), 16)
            sCandCnt = smem.allocate_tensor(Int32, cute.make_layout((self.block_q,)), 16)
            # The survivor count, then the gather warps' totals.
            sCounts = smem.allocate_tensor(Int32, cute.make_layout((5,)), 16)

            if tidx == 0:
                cute.arch.mbarrier_init(q_bar, 1)
                cute.arch.mbarrier_init(count_bar, 1)
                empty_arrivals = 9 if self.is16 else 5  # 1 UMMA commit + 8 (row-split) or 4 (key-split) math warps
                for i in cutlass.range_constexpr(nt):
                    cute.arch.mbarrier_init(full_tile + i, 1)
                    cute.arch.mbarrier_init(empty_tile + i, empty_arrivals)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(full_tmem + i, 1)
                    cute.arch.mbarrier_init(empty_tmem + i, 4)
                cute.arch.mbarrier_init_fence()
            if tidx < self.block_q:
                if cutlass.const_expr(self.tma_gather):
                    sCandCnt[tidx] = Int32(0)
                row_q = query_start + tidx
                row = min(row_q, num_q - 1)
                sGate[tidx] = loose_raw_gate(mInvDelta[row], mOrigin[row], mThBucket[row])
                s = seq_len_kv
                e = Int32(0)
                if row_q < num_q:
                    s = max(min(mRowStart[row_q], seq_len_kv), split_lo)
                    e = min(min(mRowEnd[row_q], seq_len_kv), split_hi)
                sWin[(tidx, 0)] = s
                sWin[(tidx, 1)] = e
            cute.arch.sync_threads()

            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf, barrier_for_retrieve=pipeline.NamedBarrier(barrier_id=1, num_threads=288),
                allocator_warp_id=0, is_two_cta=False,
            )
            thr_mma = tiled_mma.get_slice(0)
            tCrA = tiled_mma.make_fragment_A(sTile)
            tCrB = tiled_mma.make_fragment_B(sQ)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))

            if warp_idx == 12:
                cute.arch.setmaxregister_decrease(self.other_registers)
                gB = cute.local_tile(
                    cute.domain_offset((query_start * NUM_HEADS, 0, 0), mB_nkl),
                    cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None),
                )
                tBsB, tBgB = cpasync.tma_partition(
                    tma_atom_b, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 3),
                    cute.group_modes(thr_mma.partition_B(gB), 0, 3),
                )
                gW = cute.local_tile(
                    cute.domain_offset((query_start, 0), mW), (self.block_q, NUM_HEADS), (None, None)
                )
                tWsW, tWgW = cpasync.tma_partition(
                    tma_atom_w, 0, cute.make_layout(1), cute.group_modes(sW, 0, 2), cute.group_modes(gW, 0, 2)
                )
                if lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(q_bar, self.num_q_tma_bytes)
                cute.arch.sync_warp()
                for qs in cutlass.range_constexpr(self.q_stages):
                    cute.copy(tma_atom_b, tBgB[(None, qs, 0, 0)], tBsB[(None, qs)], tma_bar_ptr=q_bar)
                cute.copy(tma_atom_w, tWgW[(None, 0, 0)], tWsW[(None, 0)], tma_bar_ptr=q_bar)
            elif warp_idx == 13:
                cute.arch.setmaxregister_decrease(self.other_registers)
                named_barrier_sync_unaligned(288)
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                num_k = cute.size(tCrA.shape[2])
                cute.arch.mbarrier_wait(count_bar, 0)
                tiles = (sCounts[0] + BLOCK_KV - 1) // BLOCK_KV
                cute.arch.mbarrier_wait(q_bar, 0)
                if cutlass.const_expr(self.is16):
                    accs = (
                        cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)[(None, None, None, 0)],
                        cute.make_tensor(tmem_ptr + self.num_tmem_alloc_cols, tCtAcc_fake.layout)[(None, None, None, 0)],
                    )
                    for t in cutlass.range(tiles, unroll=1):
                        s = t % nt
                        ph = t % 2
                        cute.arch.mbarrier_wait(full_tile + s, (t // nt) % 2)
                        for g in cutlass.range_constexpr(2):
                            cute.arch.mbarrier_wait(empty_tmem + g, ph ^ 1)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for k in cutlass.range_constexpr(num_k):
                                cute.gemm(tiled_mma, accs[g], tCrA[None, None, k, s], tCrB[None, None, k, g], accs[g])
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(full_tmem + g)
                                if cutlass.const_expr(g == 1):
                                    tcgen05.commit(empty_tile + s)
                else:
                    for t in cutlass.range(tiles, unroll=1):
                        s = t % nt
                        p = t % 2
                        cute.arch.mbarrier_wait(full_tile + s, (t // nt) % 2)
                        cute.arch.mbarrier_wait(empty_tmem + p, (t // 2) % 2 ^ 1)
                        acc = cute.make_tensor(tmem_ptr + p * self.num_tmem_alloc_cols, tCtAcc_fake.layout)[
                            (None, None, None, 0)
                        ]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k in cutlass.range_constexpr(num_k):
                            cute.gemm(tiled_mma, acc, tCrA[None, None, k, s], tCrB[None, None, k, 0], acc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(full_tmem + p)
                            tcgen05.commit(empty_tile + s)
            elif warp_idx >= 8:
                cute.arch.setmaxregister_decrease(self.other_registers)
                if warp_idx < 12:
                    self._gather(
                        tidx - self.num_math_threads, warp_idx - 8, lane, nb, kv_start, tile, mask_blocks, mMask, mKV,
                        mScales, gather_atom, sPrefix, sTile, sMetaIdx, sMetaScale, sCounts, count_bar, full_tile, empty_tile,
                    )
            else:
                self._run_math(
                    tidx, lane, warp_idx, tmem, tCtAcc_fake, sW, sWarpWeights, sMetaIdx, sMetaScale, sGate, sWin,
                    sCounts, q_bar, count_bar, full_tmem, empty_tmem, empty_tile, query_start, mCandVal, mCandIdx,
                    mCandCnt, sCandCnt, num_q, num_splits,
                )

    @cute.jit
    def _gather(
        self, gt, gw, lane, nb, kv_start, tile, mask_blocks, mMask, mKV, mScales, gather_atom, sPrefix, sTile, sMetaIdx,
        sMetaScale, sCounts, count_bar, full_tile, empty_tile,
    ):
        """Survivors per block into an exclusive prefix, then compact tiles t = gw (mod num_tiles_smem)."""
        plane0 = cutlass.Int64(2 * tile if cutlass.const_expr(self.is16) else tile)
        mask_base_0 = mMask.iterator.toint() + (plane0 * mask_blocks + kv_start // BLOCK_KV) * 16
        mask_base_1 = mMask.iterator.toint() + ((plane0 + 1) * mask_blocks + kv_start // BLOCK_KV) * 16
        run = (nb + 127) // 128
        b_lo = min(gt * run, nb)
        b_hi = min(b_lo + run, nb)
        local = Int32(0)
        if cutlass.const_expr(self.is16):
            for blk in cutlass.range(b_lo, b_hi, 2, unroll=1):
                w0a = load_global_v4_b32(mask_base_0 + cutlass.Int64(blk) * 16)
                w1a = load_global_v4_b32(mask_base_1 + cutlass.Int64(blk) * 16)
                b1 = min(blk + 1, b_hi - 1)
                w0b = load_global_v4_b32(mask_base_0 + cutlass.Int64(b1) * 16)
                w1b = load_global_v4_b32(mask_base_1 + cutlass.Int64(b1) * 16)
                ca = Int32(0)
                cb = Int32(0)
                for k in cutlass.range_constexpr(4):
                    ca = ca + Int32(cute.arch.popc(w0a[k] | w1a[k]))
                    cb = cb + Int32(cute.arch.popc(w0b[k] | w1b[k]))
                sPrefix[blk] = ca
                local = local + ca
                if blk + 1 < b_hi:
                    sPrefix[blk + 1] = cb
                    local = local + cb
        else:
            for blk in cutlass.range(b_lo, b_hi, 4, unroll=1):
                words = [load_global_v4_b32(mask_base_0 + cutlass.Int64(min(blk + u, b_hi - 1)) * 16) for u in range(4)]
                for u in cutlass.range_constexpr(4):
                    c = Int32(0)
                    for word in words[u]:
                        c = c + Int32(cute.arch.popc(word))
                    in_run = blk + u < b_hi
                    if in_run:
                        sPrefix[blk + u] = c
                    local = local + select_i32(in_run, c, 0)
        incl = local
        for off in cutlass.range_constexpr(5):
            # An up-shuffle's clamp is the lowest source lane: 0 (the default, 31, suits idx shuffles).
            up = cute.arch.shuffle_sync_up(incl, 1 << off, mask_and_clamp=0)
            if lane >= (1 << off):
                incl = incl + up
        if lane == 31:
            sCounts[1 + gw] = incl
        cute.arch.barrier(barrier_id=3, number_of_threads=128)
        base = Int32(0)
        total = Int32(0)
        for i in cutlass.range_constexpr(4):
            v = sCounts[1 + i]
            base = base + select_i32(i < gw, v, 0)
            total = total + v
        running = base + incl - local
        for blk in cutlass.range(b_lo, b_hi, unroll=1):
            c = sPrefix[blk]
            sPrefix[blk] = running
            running = running + c
        if gt == 0:
            sPrefix[nb] = total
            sCounts[0] = total
        cute.arch.barrier(barrier_id=3, number_of_threads=128)
        if gt == 0:
            cute.arch.mbarrier_arrive(count_bar)

        # The next tile's keys are located while the stage is still busy with this one.
        nt = self.num_tiles_smem
        tiles = (total + BLOCK_KV - 1) // BLOCK_KV
        tile_bytes = BLOCK_KV * self.row_bytes
        smem_base = sTile.iterator.toint()
        scale_smem = sMetaScale.iterator.toint()
        index_smem = sMetaIdx.iterator.toint()
        kv_base = mKV.iterator.toint()
        scale_base = mScales.iterator.toint()
        desc = None
        if cutlass.const_expr(self.tma_gather):
            desc = _tma_address(gather_atom, full_tile)
        if gw < nt:
            i0, i1, i2, i3 = Int32(0), Int32(0), Int32(0), Int32(0)
            if gw < tiles:
                i0, i1, i2, i3 = self._locate(gw, lane, nb, kv_start, total, mask_base_0, mask_base_1, sPrefix)
            for t in cutlass.range(gw, tiles, nt, unroll=1):
                s = t % nt
                cute.arch.mbarrier_wait(empty_tile + s, (t // nt) % 2 ^ 1)
                keys = (i0, i1, i2, i3)
                dst = smem_base + s * tile_bytes
                if cutlass.const_expr(self.tma_gather):
                    bar = full_tile + s
                    if lane == 0:
                        cute.arch.mbarrier_expect_tx(bar, tile_bytes)
                    cute.arch.sync_warp()
                    _gather_four_rows(dst + lane * 4 * self.row_bytes, desc, keys, bar)
                    offset = (s * BLOCK_KV + 4 * lane) * 4
                    v0 = fp32_to_i32_bits(mScales[i0])
                    v1 = fp32_to_i32_bits(mScales[i1])
                    v2 = fp32_to_i32_bits(mScales[i2])
                    v3 = fp32_to_i32_bits(mScales[i3])
                    # Padding repeats the last valid key and is excluded by the consumer's rank check.
                    store_shared_v4_b32(index_smem + offset, i0, i1, i2, i3)
                    store_shared_v4_b32(scale_smem + offset, v0, v1, v2, v3)
                else:
                    for j in cutlass.range_constexpr(4):
                        slot = j * 32 + lane
                        if t * BLOCK_KV + slot < total:
                            src = kv_base + cutlass.Int64(keys[j]) * self.row_bytes
                            for chunk in cutlass.range_constexpr(self.row_bytes // 16):
                                cp_async_16(dst + _swizzled(slot, chunk), src + chunk * 16)
                            sMetaIdx[(s, slot)] = keys[j]
                            cp_async_4(scale_smem + (s * BLOCK_KV + slot) * 4, scale_base + cutlass.Int64(keys[j]) * 4)
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(full_tile + s)
                if t + nt < tiles:
                    i0, i1, i2, i3 = self._locate(t + nt, lane, nb, kv_start, total, mask_base_0, mask_base_1, sPrefix)

    @cute.jit
    def _bit_in_mask(self, w, r):
        part = Int32(0)
        word = w[0]
        for i in cutlass.range_constexpr(3):
            cnt = Int32(cute.arch.popc(word))
            step = (part == i) & (r >= cnt)
            r = select_i32(step, r - cnt, r)
            part = select_i32(step, part + 1, part)
            word = select_i32(step, w[i + 1], word)
        return part * 32 + find_nth_set(word, r + 1)

    @cute.jit
    def _locate(self, t, lane, nb, kv_start, total, mask_base_0, mask_base_1, sPrefix):
        """Find each survivor's block in sPrefix, then its bit in that block's mask."""
        base = t * BLOCK_KV + (4 * lane if cutlass.const_expr(self.tma_gather) else lane)
        step = 1 if self.tma_gather else 32
        g0 = min(base, total - 1)
        g1 = min(base + step, total - 1)
        g2 = min(base + 2 * step, total - 1)
        g3 = min(base + 3 * step, total - 1)
        b0, b1, b2, b3 = Int32(0), Int32(0), Int32(0), Int32(0)
        length = nb
        while length > 1:
            half = length // 2
            b0 = select_i32(sPrefix[b0 + half] <= g0, b0 + half, b0)
            b1 = select_i32(sPrefix[b1 + half] <= g1, b1 + half, b1)
            b2 = select_i32(sPrefix[b2 + half] <= g2, b2 + half, b2)
            b3 = select_i32(sPrefix[b3 + half] <= g3, b3 + half, b3)
            length = length - half
        blks = (b0, b1, b2, b3)
        gs = (g0, g1, g2, g3)
        keys = []
        if cutlass.const_expr(self.is16):
            # Issue 2 pairs (4 x 128-bit mask loads) in parallel per half to keep MLP high with 0 spills.
            for pair in cutlass.range_constexpr(2):
                j0, j1 = 2 * pair, 2 * pair + 1
                w0a = load_global_v4_b32(mask_base_0 + cutlass.Int64(blks[j0]) * 16)
                w1a = load_global_v4_b32(mask_base_1 + cutlass.Int64(blks[j0]) * 16)
                w0b = load_global_v4_b32(mask_base_0 + cutlass.Int64(blks[j1]) * 16)
                w1b = load_global_v4_b32(mask_base_1 + cutlass.Int64(blks[j1]) * 16)
                ws = (
                    (w0a[0] | w1a[0], w0a[1] | w1a[1], w0a[2] | w1a[2], w0a[3] | w1a[3]),
                    (w0b[0] | w1b[0], w0b[1] | w1b[1], w0b[2] | w1b[2], w0b[3] | w1b[3]),
                )
                for u in cutlass.range_constexpr(2):
                    j = j0 + u
                    keys.append(kv_start + blks[j] * BLOCK_KV + self._bit_in_mask(ws[u], gs[j] - sPrefix[blks[j]]))
        else:
            words = [load_global_v4_b32(mask_base_0 + cutlass.Int64(b) * 16) for b in blks]
            for j in cutlass.range_constexpr(4):
                keys.append(kv_start + blks[j] * BLOCK_KV + self._bit_in_mask(words[j], gs[j] - sPrefix[blks[j]]))
        return keys[0], keys[1], keys[2], keys[3]

    @cute.jit
    def _run_math(
        self, tidx, lane, warp_idx, tmem, tCtAcc_fake, sW, sWarpWeights, sMetaIdx, sMetaScale, sGate, sWin, sCounts,
        q_bar, count_bar, full_tmem, empty_tmem, empty_tile, query_start, mCandVal, mCandIdx, mCandCnt,
        sCandCnt, num_q, num_splits,
    ):
        cute.arch.setmaxregister_increase(self.math_wg_registers)
        tmem.allocate(2 * self.num_tmem_alloc_cols)
        named_barrier_sync_unaligned(288)
        tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
        wg = warp_idx // 4
        row0 = wg * self.rows_per_wg if cutlass.const_expr(self.is16) else Int32(0)
        key = tidx % 128
        nt = self.num_tiles_smem

        # Double-buffered 16-col TMEM readout (32 regs total -> 0 spills at 184/72 regs for both block_q=8 and 16).
        epi_sub_mn = (BLOCK_KV, 16)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.mma_tiler, utils.LayoutEnum.ROW_MAJOR, self.acc_dtype, self.acc_dtype, (BLOCK_KV, 16), False
        )
        tCtAcc = cute.make_tensor(tmem_ptr + wg * self.num_tmem_alloc_cols, tCtAcc_fake.layout)
        tAcc_epi = cute.flat_divide(tCtAcc[((None, None), 0, 0, None)], epi_sub_mn)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(key)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)[(None, None, None, None, None, 0)]
        tTR_cC = thr_copy_t2r.partition_D(cute.make_identity_tensor(epi_sub_mn))
        tTR_rAcc = cute.make_rmem_tensor_like(tTR_cC, self.acc_dtype)
        tTR_rAcc2 = cute.make_rmem_tensor_like(tTR_cC, self.acc_dtype)
        slot = tTR_cC[0][0]  # the compact tile's row (TMEM lane) this thread reads
        lane_mask = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)
        cap = mCandVal.layout.shape[1]
        # With one split the CTA owns the complete candidate count for its rows.
        use_shared_count = (num_splits == 1) if cutlass.const_expr(self.tma_gather) else cutlass.Boolean(False)

        w_cache = cute.make_rmem_tensor(
            cute.make_layout((self.rows_per_wg, self.num_w_in_reg), stride=(self.num_w_in_reg, 1)), Float32
        )
        cute.arch.mbarrier_wait(count_bar, 0)
        n = sCounts[0]
        tiles = (n + BLOCK_KV - 1) // BLOCK_KV
        cute.arch.mbarrier_wait(q_bar, 0)
        # The warp's replica of the weights (lane = head): x + |x| heads w / 2, integer-ReLU heads w.
        factor = Float32(0.5)
        if (lane // 4) % 4 == 2:
            factor = Float32(1.0)
        for r in cutlass.range_constexpr(self.rows_per_wg):
            sWarpWeights[(warp_idx, r, lane)] = sW[(row0 + r, lane, 0)] * factor
        cute.arch.sync_warp()
        for r in cutlass.range_constexpr(self.rows_per_wg):
            for h in cutlass.range_constexpr(self.num_w_in_reg):
                w_cache[(r, h)] = sWarpWeights[(warp_idx, r, h)]

        t_start = Int32(0) if cutlass.const_expr(self.is16) else wg
        t_step = 1 if self.is16 else 2
        for t in cutlass.range(t_start, tiles, t_step, unroll=1):
            s = t % nt
            tmem_ph = (t % 2) if cutlass.const_expr(self.is16) else ((t // 2) % 2)
            cute.arch.mbarrier_wait(full_tmem + wg, tmem_ph)
            # TMEM loads are warp-aligned; a barrier wait may return with the warp diverged.
            cute.arch.sync_warp()
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, 0)], tTR_rAcc)
            valid = t * BLOCK_KV + slot < n
            kv_idx = select_i32(valid, sMetaIdx[(s, slot)], 0)
            scale = sMetaScale[(s, slot)]
            # Release compact tile metadata immediately so gather warps can refill it during math/STGs.
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(empty_tile + s)

            red = []
            for r in cutlass.range_constexpr(self.rows_per_wg):
                s0 = (Float32(0.0), Float32(0.0))
                s1 = (Float32(0.0), Float32(0.0))
                cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, 2 * r + 1)], tTR_rAcc2)
                acc_lo = tTR_rAcc.load()
                s0, s1 = self._accum_heads(acc_lo, w_cache, sWarpWeights, warp_idx, r, 0, s0, s1)
                if cutlass.const_expr(r + 1 < self.rows_per_wg):
                    cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, 0, 2 * r + 2)], tTR_rAcc)
                else:
                    cute.arch.fence_view_async_tmem_load()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(empty_tmem + wg)
                acc_hi = tTR_rAcc2.load()
                s0, s1 = self._accum_heads(acc_hi, w_cache, sWarpWeights, warp_idx, r, 16, s0, s1)
                sx, sy = cute.arch.add_packed_f32x2(s0, s1)
                red.append(sx + sy)

            masks = []
            any_mask = cutlass.Uint32(0)
            for r in cutlass.range_constexpr(0, self.rows_per_wg, 2):
                raw = cute.arch.mul_packed_f32x2((scale, scale), (red[r], red[r + 1]), rnd=_RND_RN)
                for i in cutlass.range_constexpr(2):
                    gr = row0 + r + i
                    take = valid & (raw[i] > sGate[gr]) & (kv_idx >= sWin[(gr, 0)]) & (kv_idx < sWin[(gr, 1)])
                    mr = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                    masks.append((mr, raw[i]))
                    any_mask = any_mask | mr
            if any_mask != cutlass.Uint32(0):
                # Every row's slots in one round trip: lane r reserves row (row0 + r)'s.
                lane_rows = cutlass.Uint32(0)
                for r in cutlass.range_constexpr(self.rows_per_wg):
                    lane_rows = cutlass.Uint32(select_i32(lane == r, Int32(masks[r][0]), Int32(lane_rows)))
                lane_base = Int32(0)
                if lane_rows != cutlass.Uint32(0):
                    hits = Int32(cute.arch.popc(lane_rows))
                    if use_shared_count:
                        lane_base = atomic_add_shared_u32(sCandCnt.iterator.toint() + (row0 + lane) * 4, hits)
                    else:
                        lane_base = atomic_add_global_i32(
                            mCandCnt.iterator.toint() + cutlass.Int64(query_start + row0 + lane) * 4, hits,
                        )
                for r in cutlass.range_constexpr(self.rows_per_wg):
                    m, raw_r = masks[r]
                    if m != cutlass.Uint32(0):
                        base = cute.arch.shuffle_sync(lane_base, r)
                        if (m >> cutlass.Uint32(lane)) & cutlass.Uint32(1) != cutlass.Uint32(0):
                            pos = base + Int32(cute.arch.popc(m & lane_mask))
                            if pos < cap:
                                out_row = cutlass.Int64(query_start + row0 + r)
                                store_global_b32(
                                    mCandVal.iterator.toint() + (out_row * mCandVal.layout.stride[0] + pos) * 4,
                                    fp32_to_i32_bits(-raw_r),
                                )
                                store_global_b32(
                                    mCandIdx.iterator.toint() + (out_row * mCandIdx.layout.stride[0] + pos) * 4, kv_idx
                                )
        cute.arch.barrier(barrier_id=2, number_of_threads=self.num_math_threads)
        if use_shared_count & (tidx < self.block_q) & (query_start + tidx < num_q):
            mCandCnt[query_start + tidx] = sCandCnt[tidx]
        tmem.relinquish_alloc_permit()
        tmem.free(tmem_ptr)

    @cute.jit
    def _accum_heads(
        self, acc, w_cache, sWarpWeights, warp, lr: cutlass.Constexpr, h0: cutlass.Constexpr, s0, s1,
    ):
        """Bit-exact head sums in scan_sm100.py's order over 16 heads starting at ``h0``."""
        for h in cutlass.range_constexpr(0, 16, 4):
            hh = h0 + h
            if cutlass.const_expr((hh // 4) % 4 != 2):
                a01 = cute.arch.add_packed_f32x2((acc[h], acc[h + 1]), (abs_f32(acc[h]), abs_f32(acc[h + 1])))
                a23 = cute.arch.add_packed_f32x2((acc[h + 2], acc[h + 3]), (abs_f32(acc[h + 2]), abs_f32(acc[h + 3])))
            else:
                a01 = tuple(i32_bits_to_fp32(cutlass.max(fp32_to_i32_bits(acc[h + i]), Int32(0))) for i in (0, 1))
                a23 = tuple(i32_bits_to_fp32(cutlass.max(fp32_to_i32_bits(acc[h + i]), Int32(0))) for i in (2, 3))
            w = [
                w_cache[(lr, hh + i)] if cutlass.const_expr(hh + i < self.num_w_in_reg) else sWarpWeights[(warp, lr, hh + i)]
                for i in range(4)
            ]
            s0 = cute.arch.fma_packed_f32x2(a01, (w[0], w[1]), s0, rnd=_RND_RN)
            s1 = cute.arch.fma_packed_f32x2(a23, (w[2], w[3]), s1, rnd=_RND_RN)
        return s0, s1
