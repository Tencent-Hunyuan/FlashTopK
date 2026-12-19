# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Exact recovery of the rows the selection could not finish, enqueued on every call and decided on the device.

A row is bad when its candidates overflowed the buffer or it selected fewer than min(topk, window) keys. The
selection counts bad rows and records the first RECOVERY_ROWS of them; triage (kernels/triage.py) then picks:

  * per-row recovery, at most RECOVERY_ROWS bad rows: their q rows are gathered into slots, scored densely over their
    windows, and each slot's exact top-k replaces its row. Windows of at least SPLIT_MIN_KEYS keys are cut into
    slices whose top-ks are selected first, so a long row keeps the whole GPU busy;
  * whole-call recovery, more bad rows: every row is rescored densely, `chunk` rows at a time, and reselected;
  * nothing: every stage sees empty windows and unmapped slots, and returns at once.

A recovered row is the exact top-k of the dense scan's scores, which are the scan's own bits, in canonical order:
the output does not depend on which path produced it.
"""

from __future__ import annotations

import math

import torch

from .kernels import launch
from .kernels.common import HEAD_DIM, NEXT_N, NUM_HEADS, QSA_BLOCK_Q, QSA_HEADS
from .kernels.selection import RECOVERY_ROWS

SPLIT_MIN_KEYS = 32768
SPLIT_KEYS = 16384
MAX_SPLITS = 64


def recovery_splits(seq_len_kv: int, num_heads: int = NUM_HEADS) -> int:
    """Slices a per-row recovery slot is cut into: 8K-key slices for 4-head QSA (matching Select FAST_MAX), 16K for DSA."""
    if num_heads == QSA_HEADS:
        if seq_len_kv <= 8192:
            return 1
        return min(MAX_SPLITS, math.ceil(seq_len_kv / 8192))
    if seq_len_kv < SPLIT_MIN_KEYS:
        return 1
    return min(MAX_SPLITS, math.ceil(seq_len_kv / SPLIT_KEYS))


def dense_rows(arena_elements: int, seq_len_kv: int, num_q: int, tile_rows: int = NEXT_N) -> int:
    """Rows whole-call recovery scores at a time in an arena of `arena_elements` floats: whole query tiles."""
    rows = arena_elements // max(seq_len_kv, 1) // tile_rows * tile_rows
    return max(tile_rows, min(rows, math.ceil(num_q / tile_rows) * tile_rows))


def recovery_stage_rows(max_rows: int, max_kv: int, num_heads: int = NUM_HEADS) -> int:
    """Staging rows allocated for split-dense top-k (per-row recovery and QSA short-row direct dense)."""
    splits = recovery_splits(max_kv, num_heads) if max_kv > 0 else 1
    if splits <= 1:
        return 0
    rows = RECOVERY_ROWS * splits
    if num_heads == QSA_HEADS and max_rows > RECOVERY_ROWS and max_kv <= 65536:
        rows = max(rows, min(max_rows, 256) * splits)
    return rows


class Recovery:
    """One plan's recovery buffers, for up to `max_rows` rows and `max_kv` keys. `arena` is the call's float
    workspace (free once the selection has run), at least RECOVERY_ROWS * max_kv floats."""

    def __init__(self, max_rows: int, max_kv: int, topk: int, dtype: torch.dtype, arena: torch.Tensor,
                 num_heads: int = NUM_HEADS):
        dev = arena.device
        if arena.numel() < RECOVERY_ROWS * max_kv:
            raise ValueError("the recovery arena must hold RECOVERY_ROWS rows of dense scores")
        i32 = dict(dtype=torch.int32, device=dev)
        words_per_head = HEAD_DIM * torch.empty((), dtype=dtype).element_size() // 4
        self.topk = topk
        self.num_heads = num_heads
        self.arena = arena
        self._dev_index = dev.index if dev.index is not None else torch.cuda.current_device()
        self._arch = launch.arch_of(self._dev_index)
        self._sm_count = launch.sm_count(self._dev_index)
        self.row_map = torch.empty(RECOVERY_ROWS, **i32)
        self.slot_ks = torch.empty(RECOVERY_ROWS, **i32)
        self.slot_ke = torch.empty(RECOVERY_ROWS, **i32)
        self.q_gather = torch.zeros(RECOVERY_ROWS * num_heads * words_per_head, **i32)
        self.w_gather = torch.zeros(RECOVERY_ROWS, num_heads, dtype=torch.float32, device=dev)
        self.whole_map = torch.empty(max_rows, **i32)
        self.whole_ks = torch.empty(max_rows, **i32)
        self.whole_ke = torch.empty(max_rows, **i32)
        self.scratch = torch.empty(max(max_rows, RECOVERY_ROWS), **i32)
        self.max_splits = recovery_splits(max_kv, num_heads)
        stage_rows = recovery_stage_rows(max_rows, max_kv, num_heads)
        self.stage_scores = torch.empty(stage_rows, topk, dtype=torch.float32, device=dev)
        self.stage_indices = torch.empty(stage_rows, topk, **i32)
        self._q_slots = self.q_gather.view(dtype).view(RECOVERY_ROWS, num_heads, HEAD_DIM)
        self._slot_scratch = self.scratch[:RECOVERY_ROWS]
        self._scratch_f = self.scratch.view(torch.float32)
        self._arena_i = self.arena.view(torch.int32)
        self._whole_ks_f = self.whole_ks.view(torch.float32)
        self._unused_health, self._unused_bad = launch._unused_health(self._dev_index)

    def run(self, q, kv, kv_scales, weights, ks, ke, health, bad_rows, scores, indices,
            score_divisor: float = 1.0) -> None:
        """Enqueue the recovery of this call's selection (scores / indices, its health and bad-row table)."""
        num_q, seq_len_kv = q.shape[0], kv.shape[0]
        sm90 = self._arch == 9
        use_sm90_q = sm90 and self.num_heads == NUM_HEADS
        tile_rows = QSA_BLOCK_Q if self.num_heads == QSA_HEADS else NEXT_N
        launch.triage(health, bad_rows, ks, ke, q, weights, self.row_map, self.slot_ks, self.slot_ke, self.q_gather,
                      self.w_gather, self.whole_map[:num_q], self.whole_ks[:num_q], self.whole_ke[:num_q])

        # per-row: the gathered slots
        dense = self.arena[: RECOVERY_ROWS * seq_len_kv].view(RECOVERY_ROWS, seq_len_kv)
        q_slots = self._q_slots
        operand = launch.as_operand(q_slots).view(-1, HEAD_DIM, 1) if use_sm90_q else None
        slot_weights = None if weights is None else self.w_gather
        launch.scan_dense(q_slots, kv, kv_scales, slot_weights, self.slot_ks, self.slot_ke, dense,
                          self._slot_scratch, q_operand=operand, score_divisor=score_divisor)
        splits = min(self.max_splits, recovery_splits(seq_len_kv, self.num_heads))
        if splits > 1:
            stage = RECOVERY_ROWS * splits
            launch.select_dense(dense, self.slot_ks, self.slot_ke, self.row_map, self.stage_scores[:stage],
                                self.stage_indices[:stage], splits)
            launch.select_staged(self.stage_scores[:stage], self.stage_indices[:stage], self.row_map, scores, indices)
        else:
            launch.select_dense(dense, self.slot_ks, self.slot_ke, self.row_map, scores, indices)

        # whole call, `chunk` rows at a time (impossible to trigger when num_q <= RECOVERY_ROWS)
        if num_q <= RECOVERY_ROWS:
            return
        chunk = dense_rows(self.arena.numel(), seq_len_kv, num_q, tile_rows=tile_rows)
        if self.num_heads == QSA_HEADS and not sm90:
            # Hoist all Python dispatch, schedule, and compile lookups outside the whole-call chunk loop.
            bf16 = q.dtype == torch.bfloat16
            has_scales = (not bf16) and (kv_scales is not None)
            has_weights = weights is not None
            has_divisor = score_divisor != 1.0
            inv_div = 1.0 / score_divisor
            kv_op = launch.as_operand(kv)
            q_op = launch.as_operand(q)
            scales = launch.padded_scales(kv_scales) if has_scales else launch._ones(self._dev_index, 4)
            w_default = launch._dummy_qsa_weights(self._dev_index)
            sel_fn = launch._compile_select(scores.shape[1], launch.DENSE, True, False)
            u_health, u_bad = self._unused_health, self._unused_bad
            cached_rows = -1
            scan_fn = None
            num_splits = full_tiles = tail_chunks = 1
            for off in range(0, num_q, chunk):
                rows = min(chunk, num_q - off)
                if rows != cached_rows:
                    bq = launch.pick_qsa_sm100_block_q(rows, bf16, True)
                    num_splits, full_tiles, tail_chunks = launch.qsa_scan_schedule(
                        rows, seq_len_kv, self._sm_count, next_n=bq, dense=True
                    )
                    scan_fn = launch._compile_qsa_scan_sm100(bq, 1, bf16, has_scales, True, has_weights, has_divisor)
                    cached_rows = rows
                n_el = rows * seq_len_kv
                dense_f = self.arena[:n_el].view(rows, seq_len_kv)
                dense_i = self._arena_i[:n_el].view(rows, seq_len_kv)
                end = off + rows
                ks_p = self.whole_ks[off:end]
                ke_p = self.whole_ke[off:end]
                map_p = self.whole_map[off:end]
                ks_pf = self._whole_ks_f[off:end]
                gate_f = self._scratch_f[:rows]
                gate_i = self.scratch[:rows]
                w_p = weights[off:end] if has_weights else w_default
                scan_fn(
                    kv_op, q_op[off:end].view(rows * QSA_HEADS, HEAD_DIM, 1), w_p, scales, ks_p, ke_p,
                    gate_f, gate_f, gate_i, dense_f, dense_i, gate_i,
                    rows, seq_len_kv, num_splits, full_tiles, tail_chunks, inv_div,
                )
                sel_fn(
                    dense_f, dense_i, ks_p, ks_p, ke_p, map_p, ks_pf, ks_pf, ks_p,
                    scores, indices, u_health, u_bad, rows, 1, 0,
                )
            return
        full_operand = launch.q_operand_sm90(q) if use_sm90_q else None
        for off in range(0, num_q, chunk):
            rows = min(chunk, num_q - off)
            dense = self.arena[: rows * seq_len_kv].view(rows, seq_len_kv)
            part = slice(off, off + rows)
            operand = None
            if use_sm90_q:
                operand = full_operand[off * NUM_HEADS: (off + math.ceil(rows / NEXT_N) * NEXT_N) * NUM_HEADS]
            part_weights = None if weights is None else weights[part]
            launch.scan_dense(q[part], kv, kv_scales, part_weights, self.whole_ks[part], self.whole_ke[part], dense,
                              self.scratch[:rows], q_operand=operand, score_divisor=score_divisor)
            launch.select_dense(dense, self.whole_ks[part], self.whole_ke[part], self.whole_map[part], scores,
                                indices)
