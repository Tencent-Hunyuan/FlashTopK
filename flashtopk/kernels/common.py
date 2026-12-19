# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""What the kernels of every architecture share: the indexer's shape, the tiling the host side plans with, and PTX
helpers. Every float operation names its rounding, so no compiler choice (contraction, fast math) can change a bit."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass._mlir.dialects import arith, llvm, math
from cutlass.cutlass_dsl import dsl_user_op

NUM_HEADS = 32
QSA_HEADS = 4
HEAD_DIM = 128
HEAD_DIM_K64 = 64
NEXT_N = 8  # query rows of a DSA scan tile
QSA_BLOCK_Q = 64  # default query rows of a QSA scan tile
BLOCK_KV = 128  # keys of a KV block: KV splits and the pruning mask are counted in these
PRUNE_BLOCK_Q = 16  # query rows of a row-split pruning tile (SM90, SM100 16-col, FP8 24-col & BF16 K=64 24-col)
PRUNE_COLS = 16  # default columns of the pruning operand
PRUNE_COLS_24 = 24  # tighter 24-column pruning operand (SM100: 22 retained + 2 agg/lin; 16-row FP8/K=64, 8-row BF16 K=128)
REFINE_BLOCK_Q = 8  # query rows of a refine tile
# KV-position PAA segment constants (SM100 16-col FP8/BF16 K=128 & BF16 K=64):
# - SEG_COUNT=16 matches PlanHeadActivity's 256 samples / 16 half-warps (16 keys/seg, 4 warp-bfly shuffles).
# - SEG_COUNT_LONG=32 matches 32 quarter-warps (8 keys/seg, 3 warp-bfly shuffles).
# - SEG_LONG_MIN_KEYS=512K keeps segment width in 16K–32K keys (64–128 outer 256-key tiles) across [256K, 1M].
#   B200 calibration (current CuTe-planner version, all 10 calibration layers [0,8,15,23,31,38,46,54,62,69] x
#   9 lengths {128K,256K,400000,512K,524287,524289,650000,768K,1M} x 4 paths = 320 symmetric ABBA pairs):
#   * <=512K: 16-seg wins fp8_auto (1304.37 vs 1309.10 ms), bf16_forced_k128 (1930.31 vs 1944.16 ms, 5/5 lengths),
#     and bf16_forced_k64 at 512K (525.61 vs 527.03 ms); bf16_auto nearly tied (1938.97 vs 1936.26 ms).
#   * 1M (>512K): 32-seg wins 4/4 paths on both all-10 layers (fp8_auto 674.48 vs 679.23, bf16_auto 918.71 vs
#     928.54, bf16_forced_k128 996.27 vs 998.29, bf16_forced_k64 991.37 vs 999.06 ms) and the 6-layer subset
#     [0,15,23,38,46,62] (413.47 vs 415.38, 585.38 vs 592.54, 616.26 vs 622.08, 690.64 vs 693.79 ms; consistent
#     with the pre-CuTe 6-layer Exp 3A 4/4 1M win).
#   * >512K overall (10 layers): 32-seg wins bf16_auto (-11.68 ms: 650000 -4.50 ms, 1M -9.83 ms, 524289 +0.04%)
#     and bf16_forced_k64 (-1.22 ms), while near-boundary 524289 incurs <=0.81% on fp8_auto/forced paths.
#   * Unified 512K threshold beats always_16 (8090.08 vs 8099.29 ms) and always_32 (8092.10 ms) across 180 auto
#     pairs, beats T=650K/768K on bf16_auto (4771.16 vs 4775.44/4773.01 ms), and stays within 0.066% of T=768K
#     overall without splitting seg_count_for_kv by dtype or exceeding 32K keys/segment.
# - SEG_MIN_KEYS=4096 guarantees >=256 keys (1 outer tile) per segment for 16 segments.
SEG_COUNT = 16
SEG_COUNT_LONG = 32
SEG_LONG_MIN_KEYS = 512 * 1024
SEG_MIN_KEYS = 4096


def seg_count_for_kv(seq_len_kv: int) -> int:
    """Compile-time PAA segment count for a given KV length (32 above 512K, 16 otherwise)."""
    return SEG_COUNT_LONG if seq_len_kv > SEG_LONG_MIN_KEYS else SEG_COUNT


def seg_end_key(seg: int, seq_len_kv: int, seg_count: int = SEG_COUNT) -> int:
    """Exclusive upper key boundary ceil((seg + 1) * seq_len_kv / seg_count) of segment ``seg``.

    Matches the exact key-to-segment partition ``floor(key * seg_count / seq_len_kv) == seg``
    shared by PlanHeadActivity (``act_cols``), ``_plan_kernel``/``_plan_k64_kernel`` (``plan_cols``),
    and ``PruneSm100`` outer-tile midpoint switching.
    """
    return ((seg + 1) * seq_len_kv + seg_count - 1) // seg_count


def prune_block_q(cols: int = PRUNE_COLS, bf16: bool = False, head_dim: int = HEAD_DIM) -> int:
    """Query rows per SM100 pruning tile (8 for BF16 K=128 24-col key-split, 16 for all row-split modes)."""
    return REFINE_BLOCK_Q if (cols == PRUNE_COLS_24 and bf16 and head_dim == HEAD_DIM) else PRUNE_BLOCK_Q


@dsl_user_op
def store_global_b32(address, value, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [cutlass.Int64(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def store_global_v4_b32(address, v0, v1, v2, v3, *, loc=None, ip=None) -> None:
    """One 16-byte global vector store through a raw byte address."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(address).ir_value(loc=loc, ip=ip),
            Int32(v0).ir_value(loc=loc, ip=ip),
            Int32(v1).ir_value(loc=loc, ip=ip),
            Int32(v2).ir_value(loc=loc, ip=ip),
            Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atomic_add_global_i32(address, value, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [cutlass.Int64(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
            "atom.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def select_i32(predicate, true_value, false_value, *, loc=None, ip=None):
    return Int32(
        arith.select(
            cutlass.Boolean(predicate).ir_value(loc=loc, ip=ip),
            Int32(true_value).ir_value(loc=loc, ip=ip),
            Int32(false_value).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ctz_u32(x, *, loc=None, ip=None) -> Int32:
    """Count trailing zeros of nonzero uint32 x (2 PTX ops: brev + clz)."""
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [cutlass.Uint32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def lanemask_lt(*, loc=None, ip=None) -> cutlass.Uint32:
    """Hardware %lanemask_lt special register: bitmask of lanes strictly less than lane_idx (1-cycle S2R)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [],
            "mov.u32 $0, %lanemask_lt;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fp32_to_i32_bits(value, *, loc=None, ip=None) -> Int32:
    return Int32(llvm.bitcast(Int32.mlir_type, Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


@dsl_user_op
def abs_f32(value, *, loc=None, ip=None) -> Float32:
    return Float32(math.absf(Float32(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


def _f32_asm(op, *values, loc=None, ip=None) -> Float32:
    operands = ",".join(["=f"] + ["f"] * len(values))
    args = ", ".join(f"${i + 1}" for i in range(len(values)))
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Float32(v).ir_value(loc=loc, ip=ip) for v in values],
            f"{op} $0, {args};",
            operands,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _f32_asm("mul.rn.f32", a, b, loc=loc, ip=ip)


@dsl_user_op
def sub_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _f32_asm("sub.rn.f32", a, b, loc=loc, ip=ip)


@dsl_user_op
def add_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _f32_asm("add.rn.f32", a, b, loc=loc, ip=ip)


@dsl_user_op
def div_rn(a, b, *, loc=None, ip=None) -> Float32:
    return _f32_asm("div.rn.f32", a, b, loc=loc, ip=ip)


@dsl_user_op
def fma_rn(a, b, c, *, loc=None, ip=None) -> Float32:
    return _f32_asm("fma.rn.f32", a, b, c, loc=loc, ip=ip)


@dsl_user_op
def fmax(a, b, *, loc=None, ip=None) -> Float32:
    return _f32_asm("max.f32", a, b, loc=loc, ip=ip)


@dsl_user_op
def fmin(a, b, *, loc=None, ip=None) -> Float32:
    return _f32_asm("min.f32", a, b, loc=loc, ip=ip)


@dsl_user_op
def i32_to_f32_rn(value, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            Float32.mlir_type,
            [Int32(value).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f32.s32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def select_f32(predicate, true_value, false_value, *, loc=None, ip=None):
    return Float32(
        arith.select(
            cutlass.Boolean(predicate).ir_value(loc=loc, ip=ip),
            Float32(true_value).ir_value(loc=loc, ip=ip),
            Float32(false_value).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def loose_raw_gate(inv, origin, th_bucket) -> Float32:
    """A raw score below which no key passes the bucket gate
    fma(-inv, raw, c0) < th + 1 (c0 = -origin * inv), a little below the exact edge so rounding
    never excludes one; -inf where the bucket map is degenerate, at most FLT_MAX."""
    c0 = mul_rn(-origin, inv)
    o = i32_to_f32_rn(th_bucket + 1)
    valid = (inv > Float32(0.0)) & (inv <= Float32(3.4e38)) & (abs_f32(c0) <= Float32(3.4e38))
    slack = mul_rn(Float32(2.0**-16), fmax(fmax(abs_f32(c0), abs_f32(o)), Float32(1.0)))
    gate = fmin(div_rn(sub_rn(sub_rn(c0, o), slack), inv), Float32(3.4028234663852886e38))
    return select_f32(valid, gate, Float32(float("-inf")))


@dsl_user_op
def find_nth_set(word, n, *, loc=None, ip=None) -> Int32:
    """The position of the n-th (1-based) set bit of word, from bit 0."""
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [Int32(word).ir_value(loc=loc, ip=ip), Int32(n).ir_value(loc=loc, ip=ip)],
            "fns.b32 $0, $1, 0, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cp_async_16(smem_addr, gmem_addr, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_mbarrier_arrive(mbar_smem_addr, *, loc=None, ip=None) -> None:
    """Arrive on a shared-memory mbarrier once all prior cp.async issued by this thread complete (noinc)."""
    llvm.inline_asm(
        None,
        [Int32(mbar_smem_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def copy_shared_16(dst_smem_addr, src_smem_addr, *, loc=None, ip=None) -> None:
    """Copy 16 bytes from shared memory to shared memory via 128-bit vector ld/st."""
    llvm.inline_asm(
        None,
        [Int32(dst_smem_addr).ir_value(loc=loc, ip=ip), Int32(src_smem_addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 r0, r1, r2, r3; ld.shared.v4.b32 {r0, r1, r2, r3}, [$1]; st.shared.v4.b32 [$0], {r0, r1, r2, r3}; }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_4(smem_addr, gmem_addr, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def load_global_v4_b32(gmem_addr, *, loc=None, ip=None):
    """A 128-key block's four mask words with one 16-byte load."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([Int32.mlir_type] * 4),
        [cutlass.Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(Int32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(4))
