"""Planned, device-driven Ascend execution. No data-dependent host dispatch."""

import weakref

import torch
import triton

from .ascend_workspace import Workspace
from . import ascend_kernels as kernels
from . import ascend_runtime as runtime


class Execution:
    def __init__(self, config):
        # The selector owns this executor; a reverse strong reference retains the arena.
        self.c = weakref.proxy(config)
        self.rows = self.length = -1
        self.workspace = None

    def plan(self, rows, length):
        rows = min(rows, self.c.chunk_size)
        if self.workspace is not None and rows <= self.rows and length <= self.length:
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Ascend workspace growth during capture; plan and warm up before capture")
        new_rows, new_length = max(rows, self.rows), max(length, self.length)
        workspace = Workspace(new_rows, new_length, self.c.topk, self.c.cap,
                              self.c.key_block, self.c.sample_size, self.c.device,
                              decode=self.c.dtype == torch.float8_e4m3fn and not self.c.native_fp8)
        self.rows, self.length, self.workspace = new_rows, new_length, workspace

    def select(self, values, keys, out_values, out_keys, index_base=0):
        from .ascend_selection import select_into, workspace_shape
        rows, padded = workspace_shape(*values.shape)
        w = self.workspace
        scratch = tuple(w[f"select_{kind}_{side}"][:rows * padded].view(rows, padded)
                        for side in ("a", "b") for kind in ("values", "keys"))
        select_into(values, keys, self.c.topk, out_values, out_keys, *scratch, index_base=index_base)

    def _block_views(self, rows, size):
        w = self.workspace
        return (w["scores"][:rows, :size],
                w["bounds"][:rows, :size],
                w["mask"][:rows, :triton.cdiv(size, 32)])

    def choose_plan(self, q, kv, weights, ks, ke, scales, gate):
        w, c = self.workspace, self.c
        runtime.fill_into(w["flag"], 0)
        if c.pruning == "off" or not kv.shape[0]:
            return False
        if c.pruning == "adaptive" and (kv.shape[0] < c.adaptive_min_keys
                                         or min(c.prune_costs[1], c.prune_costs24[1]) >= 1):
            return False
        rows, length = q.shape[0], kv.shape[0]
        runtime.plan_into(q, weights, w.plan_operands(16, rows))
        kernels.key_norms(kv, out=w["norms"][:length])
        if c.pruning == "always":
            if c.prune_cols == 24:
                runtime.plan_into(q, weights, w.plan_operands(24, rows))
            runtime.fill_into(w["flag"], 1 if c.prune_cols == 16 else 2)
        else:
            from .ascend_control import adaptive_decide
            runtime.plan_into(q, weights, w.plan_operands(24, rows))
            size = min(1024, length)
            start = ((length - size) // 64) * 32
            tiles = triton.cdiv(size, 32)
            bounds = w["probe_bounds"][:rows, :size]
            for width in (16, 24):
                mask = w[f"probe{width}"][:rows, :tiles]
                kernels.bound_block(w.plan_operands(width, rows), kv, ks, ke, gate,
                                    start, start + size, norms=w["norms"], kv_scales=scales,
                                    out=(bounds, mask), padded_store=True)
            adaptive_decide(w["probe16"][:rows, :tiles], w["probe24"][:rows, :tiles],
                            ks, ke, start, size, length, c.prune_costs, c.prune_costs24,
                            c.adaptive_threshold, w["flag"], w["estimate"])
        runtime.record_flag(w["flag"], w["call_flag"])
        return True

    def score(self, args, start, end, gate=None, planned=False, row_map=None, emit=None):
        q, kv, weights, ks, ke, scales = args
        rows, size = q.shape[0], end - start
        scores, bounds, mask = self._block_views(rows, size)
        w = self.workspace
        if planned:
            runtime.fill_into(w["mask"][:rows], 1)
            for width in (16, 24):
                kernels.bound_block(w.plan_operands(width, rows), kv, ks, ke, gate, start, end,
                                    norms=w["norms"], kv_scales=scales, out=(bounds, mask),
                                    flag=w["flag"], expected=1 if width == 16 else 2, stats=w["stats"],
                                    padded_store=True, simt_stats=self.c.simt_atomics)
        return kernels.score_block(q, kv, weights, ks, ke, start, end,
                                   tile_mask=mask if planned else None, kv_scales=scales,
                                   out=scores, row_map=row_map, emit=emit, native_fp8=self.c.native_fp8,
                                   padded_store=True)

    def exact(self, args, row_map=None, pruning=True):
        w, c = self.workspace, self.c
        rows, length = args[0].shape[0], args[1].shape[0]
        best_v, best_i = w["best_values"][:rows], w["best_keys"][:rows]
        local_v, local_i = w["local_values"][:rows], w["local_keys"][:rows]
        merge_v, merge_i = w["merge_values"][:rows], w["merge_keys"][:rows]
        runtime.fill_into(best_v, -float("inf"))
        runtime.fill_into(best_i, -1)
        planned, decided = False, False
        for start in range(0, length, c.key_block):
            end = min(start + c.key_block, length)
            runtime.last_column_into(best_v, w["gate"][:rows])
            if pruning and start and not decided and start >= c.topk:
                planned = self.choose_plan(*args[:5], args[5], w["gate"][:rows])
                decided = True
            scores = self.score(args, start, end, w["gate"][:rows], planned, row_map)
            self.select(scores, None, local_v, local_i, index_base=start)
            runtime.pack_merge_into(best_v, best_i, local_v, local_i, merge_v, merge_i)
            self.select(merge_v, merge_i, best_v, best_i)
        return best_v, best_i

    def candidate(self, args, out_values, out_keys):
        from .ascend_control import triage, scatter_recovery, aggregate_health, sample_gate
        w, c = self.workspace, self.c
        q, kv, weights, ks, ke, scales = args
        rows, length = q.shape[0], kv.shape[0]
        size = min(length, c.sample_size)
        positions = w["positions"][:size]
        runtime.positions_into(positions, length)
        sample = w["sample"][:rows, :size]
        sample = kernels.score_block(q, kv, weights, ks, ke, key_indices=positions,
                                     kv_scales=scales, out=sample, native_fp8=c.native_fp8, padded_store=True)
        gate = w["gate"][:rows]
        sample_gate(sample, ks, ke, c.topk, gate)
        planned = self.choose_plan(q, kv, weights, ks, ke, scales, gate)
        values, keys, counts = w["cand_values"][:rows, :c.cap], w["cand_keys"][:rows, :c.cap], w["counts"][:rows]
        runtime.fill_into(w["cand_values"][:rows], -float("inf"))
        runtime.fill_into(w["cand_keys"][:rows], -1)
        runtime.fill_into(counts, 0)
        for start in range(0, length, c.key_block):
            self.score(args, start, min(start + c.key_block, length), gate, planned,
                       emit=(gate, values, keys, counts))
        self.select(values, keys, out_values, out_keys)
        local_health, row_map = w["local_health"], w["row_map"][:rows]
        runtime.fill_into(local_health, 0)
        inverse = w["inverse_map"][:rows]
        triage(counts, out_keys, ks, ke, c.cap, row_map, local_health, inverse_map=inverse)
        recovered_v, recovered_i = self.exact(args, row_map=row_map, pruning=False)
        scatter_recovery(recovered_v, recovered_i, row_map, out_values, out_keys, inverse_map=inverse)
        aggregate_health(local_health, w["health"], use_simt=c.simt_atomics)

    def run(self, q, kv, weights, ks, ke, scales, out):
        from .ascend_control import validate_windows
        from ..topk import Info
        c = self.c
        rows, length = q.shape[0], kv.shape[0]
        self.plan(rows, length)
        w = self.workspace
        for name in ("health", "stats", "status", "call_flag"):
            runtime.fill_into(w[name], 0)
        runtime.fill_into(w["estimate"], 1.)
        q, kv, weights = q.contiguous(), kv.contiguous(), weights.contiguous()
        ks, ke = ks.contiguous(), ke.contiguous()
        scales = scales.reshape(-1).contiguous() if scales is not None else None
        if c.dtype == torch.float8_e4m3fn and not c.native_fp8:
            runtime.copy_into(kv, w["kv_decode"][:length])
            kv = w["kv_decode"][:length]
        if c.return_scores:
            scores, indices = out if out is not None else (
                torch.empty((rows, c.topk), device=q.device, dtype=torch.float32),
                torch.empty((rows, c.topk), device=q.device, dtype=torch.int32))
        else:
            scores = None
            indices = out if out is not None else torch.empty((rows, c.topk), device=q.device, dtype=torch.int32)
        for start in range(0, rows, c.chunk_size):
            end = min(start + c.chunk_size, rows)
            n = end - start
            qs = q[start:end]
            if c.dtype == torch.float8_e4m3fn and not c.native_fp8:
                runtime.copy_into(qs, w["q_decode"][:n])
                qs = w["q_decode"][:n]
            safe_ks, safe_ke = w["ks"][:n], w["ke"][:n]
            validate_windows(ks[start:end], ke[start:end], length, safe_ks, safe_ke, w["status"],
                             use_simt=c.simt_atomics)
            args = (qs, kv, weights[start:end], safe_ks, safe_ke, scales)
            vs = scores[start:end] if scores is not None else w["output_scores"][:n]
            ids = indices[start:end]
            dense = (c.mode == "auto" and (c.pruning == "off" or
                      (c.pruning == "adaptive" and (length < c.adaptive_min_keys or
                       min(c.prune_costs[1], c.prune_costs24[1]) >= 1)))
                     and length <= min(8192, 16 * c.topk, c.key_block, 2 * c.cap))
            if dense and length:
                self.select(self.score(args, 0, length), None, vs, ids)
            elif c.mode != "exact" and length:
                self.candidate(args, vs, ids)
            else:
                a, b = self.exact(args)
                runtime.copy_into(a, vs)
                runtime.copy_into(b, ids)
        estimate = w["estimate"] if c.pruning == "adaptive" and length >= c.adaptive_min_keys and min(c.prune_costs[1], c.prune_costs24[1]) < 1 else None
        c.last_info = Info(w["health"], w["call_flag"], estimate, w["stats"], w["status"])
        return out if out is not None else ((scores, indices) if c.return_scores else indices)
