# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Layer 2, against FP64: every returned score is within a rounding bound of the exact score, and no key whose exact
score clears the row's cutoff by more than twice that bound is missed."""

import pytest
import torch
from conftest import DTYPES, TOPK, make_call, requires_gpu

import flashtopk

pytestmark = requires_gpu

# FP32 accumulation over the 128-term dot products and the 32-head sum, with room for tensor-core accumulators
# that keep fewer than 24 bits between steps: 2^-20 per term of absolute mass.
REL = 192 * 2.0**-20


def exact_scores(q, kv, scales, weights):
    """FP64 scores and their absolute mass s_t sum_h |w_h| sum_d |q_hd k_td|: [rows, L] each."""
    qd, kd = q.double(), kv.double()
    dots = torch.einsum("rhd,td->rht", qd, kd)
    mass = torch.einsum("rhd,td->rht", qd.abs(), kd.abs())
    w = weights.double()[:, :, None]
    s = 1.0 if scales is None else scales.double()[None, :]
    return s * (w * dots.clamp(min=0)).sum(1), s * (w.abs() * mass).sum(1)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("pruning", ["off", "always"])
def test_fp64_bound(dtype, pruning):
    rows, L = 48, 6000
    q, kv, s, w, ks, ke = make_call(rows, L, dtype, seed=11, windows="causal")
    sel = flashtopk.Selector(TOPK, dtype=dtype, pruning=pruning, return_scores=True)
    scores, indices = sel.run(q, kv, w, ks, ke, s)
    exact, mass = exact_scores(q, kv, s, w)
    cols = torch.arange(L, device="cuda")
    inside = (cols[None] >= ks[:, None].long()) & (cols[None] < ke[:, None].long())
    exact = exact.masked_fill(~inside, float("-inf"))
    valid = indices >= 0
    at = indices.clamp(min=0).long()
    err = (scores.double() - exact.gather(1, at)).abs()
    bound = REL * mass.gather(1, at) + 1e-300
    assert bool(((err <= bound) | ~valid).all()), f"max error / bound {float((err / bound)[valid].max()):.3g}"

    # No clear miss: a key outside the selection does not beat the lowest selected key by more than both bounds.
    slack = 2 * REL * mass.max(1, keepdim=True).values
    lowest = exact.gather(1, at).masked_fill(~valid, float("inf")).min(1, keepdim=True).values
    chosen = torch.zeros(rows, L + 1, dtype=torch.bool, device="cuda")
    chosen.scatter_(1, torch.where(valid, indices.long(), L), True)
    missed = inside & ~chosen[:, :L] & (exact > lowest + slack)
    assert int(missed.sum()) == 0
    full = valid.sum(1) == (ke - ks).clamp(min=0).clamp(max=TOPK)
    assert bool(full.all())


@pytest.mark.parametrize("cols", [16, 24])
def test_sm100_bf16_k64_bound_and_exact(cols):
    """SM100 BF16 K=64 Joint Q+K Stiefel prefix bound (16-col N=256 and 24-col RS192) is 100% sound and
    produces bit-exact top-k matching full dense scan."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 only")
    from flashtopk import plan as planner
    from flashtopk.kernels import launch

    rows, L = 64, 8192
    q, kv, _, w, ks, ke = make_call(rows, L, torch.bfloat16, seed=17 + cols, windows="causal")
    # Inject strong low-rank structure so K=64 actually prunes aggressively
    u_r, _ = torch.linalg.qr(torch.randn(128, 64, device="cuda"))
    q = ((q.float() @ u_r) @ u_r.T).to(torch.bfloat16).contiguous()
    kv = ((kv.float() @ u_r) @ u_r.T).to(torch.bfloat16).contiguous()

    sel_ref = flashtopk.Selector(TOPK, dtype=torch.bfloat16, pruning="off", return_scores=True)
    ref_scores, ref_idx = sel_ref.run(q, kv, w, ks, ke, None)

    # Calibrate gates via a standard Selector pass, then invoke K=64 plan + prune_mask + refine directly
    sel = flashtopk.Selector(TOPK, dtype=torch.bfloat16, pruning="off", return_scores=True).plan(rows, L, warmup=False)
    num_samples = flashtopk.topk.sample_count(L)
    width = ((num_samples + 3) // 4) * 4
    sample = sel._arena[: rows * width].view(rows, width)
    origin, inv_delta, th_bucket = sel._origin[:rows], sel._inv_delta[:rows], sel._th_bucket[:rows]
    lo, hi, cand_cnt = sel._lo[:rows], sel._hi[:rows], sel._cand_cnt[:rows]
    launch.sample_scores(q, kv, None, w, ks, ke, num_samples, sample, cand_cnt, lo, hi, sel._health,
                         sel._sample_kv, sel._sample_scales)
    cap = flashtopk.topk.candidate_cap(TOPK, rows, L)
    seed_topk = min(TOPK + 1, cap)
    launch.seed_prep(sample, ks, ke, lo, hi, seed_topk, 2.0 * TOPK, min(32, seed_topk),
                     origin, inv_delta, th_bucket, cand_cnt)

    pl = planner._Plan(q, w, kv, None, ks, ke, origin, inv_delta, th_bucket, three_way=True, enable_k64=True)
    pl.prepare_k64_samples(kv, None)
    pl.project_kv_k64(kv, None)
    pl.rows_k64(rows, False, None, cols=cols, target_flag=3 if cols == 16 else 4, write_plan=True)
    qk, wk, allow, l_tail, kv_k64, knsc, tail_norm = pl.operands_k64(cols)

    cand_val = sel._arena[: rows * cap].view(rows, cap)
    cand_idx = sel._arena[rows * cap: 2 * rows * cap].view(torch.int32).view(rows, cap)
    mask = launch.prune_mask(qk, kv_k64, None, knsc, wk, allow, ks, ke, origin, inv_delta, th_bucket,
                             tail_norm=tail_norm, l_tail=l_tail)
    launch.prune_refine(q, kv, None, knsc, w, mask, ks, ke, origin, inv_delta, th_bucket,
                        cand_val, cand_idx, cand_cnt, block_q=16 if cols == 16 else 8)
    scores = torch.empty_like(ref_scores)
    indices = torch.empty_like(ref_idx)
    launch.select(cand_val, cand_idx, cand_cnt, ks, ke, scores, indices, sel._health, sel._bad_rows,
                  write_scores=True, gate=(origin, inv_delta, th_bucket))
    sel._recovery.run(q, kv, None, w, ks, ke, sel._health, sel._bad_rows, scores, indices)
    assert torch.equal(indices, ref_idx)
    assert torch.equal(scores.view(torch.int32), ref_scores.view(torch.int32))


def test_sm100_fp8_fast24_exact():
    """SM100 FP8-Fast24 (N=208, SPLIT_KV=256, col-major operand) produces bit-exact top-k matching full scan."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 only")
    from flashtopk import plan as planner
    from flashtopk.kernels import launch

    rows, L = 64, 8192
    q, kv, s, w, ks, ke = make_call(rows, L, torch.float8_e4m3fn, seed=29, windows="causal")
    sel_ref = flashtopk.Selector(TOPK, dtype=torch.float8_e4m3fn, pruning="off", return_scores=True)
    ref_scores, ref_idx = sel_ref.run(q, kv, w, ks, ke, s)

    sel = flashtopk.Selector(TOPK, dtype=torch.float8_e4m3fn, pruning="off", return_scores=True).plan(rows, L, warmup=False)
    num_samples = flashtopk.topk.sample_count(L)
    width = ((num_samples + 3) // 4) * 4
    sample = sel._arena[: rows * width].view(rows, width)
    origin, inv_delta, th_bucket = sel._origin[:rows], sel._inv_delta[:rows], sel._th_bucket[:rows]
    lo, hi, cand_cnt = sel._lo[:rows], sel._hi[:rows], sel._cand_cnt[:rows]
    launch.sample_scores(q, kv, s, w, ks, ke, num_samples, sample, cand_cnt, lo, hi, sel._health,
                         sel._sample_kv, sel._sample_scales)
    cap = flashtopk.topk.candidate_cap(TOPK, rows, L)
    seed_topk = min(TOPK + 1, cap)
    launch.seed_prep(sample, ks, ke, lo, hi, seed_topk, 1.8 * TOPK, min(32, seed_topk),
                     origin, inv_delta, th_bucket, cand_cnt)

    qp, wp, allow, knsc, _ = planner.plan_operands(q, w, kv, s, ks, ke, origin, inv_delta, th_bucket, cols=24)
    cand_val = sel._arena[: rows * cap].view(rows, cap)
    cand_idx = sel._arena[rows * cap: 2 * rows * cap].view(torch.int32).view(rows, cap)
    launch.prune_scan(q, qp, kv, s, knsc, w, wp, allow, ks, ke, origin, inv_delta, th_bucket,
                      cand_val, cand_idx, cand_cnt)
    scores = torch.empty_like(ref_scores)
    indices = torch.empty_like(ref_idx)
    launch.select(cand_val, cand_idx, cand_cnt, ks, ke, scores, indices, sel._health, sel._bad_rows,
                  write_scores=True, gate=(origin, inv_delta, th_bucket))
    sel._recovery.run(q, kv, s, w, ks, ke, sel._health, sel._bad_rows, scores, indices)
    assert torch.equal(indices, ref_idx)
    assert torch.equal(scores.view(torch.int32), ref_scores.view(torch.int32))
