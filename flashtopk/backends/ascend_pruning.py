# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Device-only BF16 planner for a retained-head plus two-column pruning bound.

FP8 callers decode E4M3FN exactly to BF16 before planning. Per-key scales are
applied to the bound by the consumer, with unsafe scales retaining the key.

Assumes round-to-nearest FP32 scalar operations/reductions in bound planning,
and BF16 conversion with relative error <= 2**-8 for normal values. Activation
sampling is only a heuristic and may use a differently rounded BF16 matmul.
For finite keys whose dot products and score arithmetic do not overflow or
underflow, the consumer evaluates::

    sum(folded[:cols-2] * relu(operands[:cols-2] @ k))
        - relu(operands[cols-2] @ k + operands[cols-1] @ k) + allowance * ||k||

Use an upward-bounded key norm. The consumer must bypass pruning for unsafe
keys/arithmetic and for rows with safe=False; safe certifies the plan only.
Nonzero input magnitudes outside [2**-30, 2**30] deliberately disable pruning.
The absolute guard includes a floor for flushed tiny planner intermediates.
Only torch is imported; there are no backend-specific imports or runtime calls.
"""

from __future__ import annotations

import torch


PRUNE_COLUMNS = 16
RETAINED_HEADS = 14
_U = 2.0**-24
_GAMMA128 = (128 * _U) / (1 - 128 * _U)
_BF16_U = 2.0**-8
_FLOOR = 2.0**-80


def _norm(x):
    """Scaled FP32 norm; the final mass guard covers its rounding error."""
    scale = x.abs().amax(dim=-1)
    normalized = x / scale.clamp(min=2.0**-100).unsqueeze(-1)
    return scale * (normalized * normalized).sum(dim=-1).sqrt()


def _input_ok(x):
    a = x.abs()
    return torch.isfinite(x) & (a <= 2.0**30) & ((a == 0) | (a >= 2.0**-30))


def _activation(q, sample_kv, sample_valid):
    rows = q.shape[0]
    if sample_kv is None:
        if sample_valid is not None:
            raise ValueError("sample_valid requires sample_kv")
        return q.new_full((rows, 32), 0.5)
    if sample_kv.device != q.device or sample_kv.dtype != torch.bfloat16:
        raise ValueError("sample_kv must be BF16 on q.device")
    if sample_kv.ndim != 2 or sample_kv.shape[1] != 128:
        raise ValueError("sample_kv must have shape [S, 128]")
    samples = sample_kv.shape[0]
    if sample_valid is None:
        valid = torch.ones((rows, samples), dtype=torch.bool, device=q.device)
    else:
        if sample_valid.device != q.device or sample_valid.dtype != torch.bool:
            raise ValueError("sample_valid must be bool on q.device")
        if tuple(sample_valid.shape) not in ((samples,), (rows, samples)):
            raise ValueError("sample_valid must have shape [S] or [R, S]")
        valid = sample_valid.expand(rows, samples)
    # Activation rates affect only bound tightness, so BF16 output rounding is
    # harmless here. Planning residuals and allowances still use FP32 scalars.
    ks = sample_kv.float()
    usable = _input_ok(ks).all(dim=-1)
    valid = valid & usable.unsqueeze(0)
    ks = torch.where(usable.unsqueeze(-1), ks, 0.0)
    count = valid.float().sum(dim=-1, keepdim=True)
    dots = torch.matmul(q.to(torch.bfloat16), ks.to(torch.bfloat16).t())
    active = ((dots > 0) & valid[:, None, :]).float().sum(dim=-1)
    return torch.where(count > 0, active / count.clamp(min=1), 0.5)


@torch.no_grad()
def build_plan(q, weights, sample_kv=None, sample_valid=None, cols=16):
    """Return (operands, folded, allowance, safe), all on q.device.

    q is BF16 [R,32,128]; weights is FP32 [R,32]. Optional sample_kv is
    BF16 [S,128], with a bool [S] or [R,S] validity mask. No valid samples
    gives activation probability .5. cols must be 16 or 24, retaining cols-2
    heads. Outputs are BF16 [R,cols,128], FP32 [R,cols] (last two entries
    are one), FP32 [R], and bool [R]. Consumers pad to 32 columns if needed
    by their dot implementation; the returned operands have logical width cols.

    Omitted positives use nonnegative projections and E_sep=sum w*||u||.
    Omitted negatives with p>=.5 form an aggregate stored as BF16 hi/lo.
    A 16*gamma_128 (cols=16) or 32*gamma_128 (cols=24) absolute L1-mass
    guard covers norm, residual, fold and
    aggregate FP32 errors, as well as both sides' dot/score rounding.
    The split adds (2**-8)**2 times aggregate mass plus FP32 slack; its
    absolute floor also covers BF16 flush-to-zero. Unsafe outputs have
    zero operands, finite folded weights, infinite allowance, safe=False.
    """
    if type(cols) is not int or cols not in (16, 24):
        raise ValueError("cols must be 16 or 24")
    retained_heads = cols - 2
    error_factor = 16 if cols == 16 else 32
    if q.ndim != 3 or tuple(q.shape[1:]) != (32, 128) or q.dtype != torch.bfloat16:
        raise ValueError("q must be BF16 with shape [R, 32, 128]")
    if (weights.dtype != torch.float32 or weights.device != q.device
            or tuple(weights.shape) != (q.shape[0], 32)):
        raise ValueError("weights must be FP32 [R, 32] on q.device")

    rows = q.shape[0]
    x = q.float()
    safe = _input_ok(x).all(dim=(-1, -2)) & _input_ok(weights).all(dim=-1)
    # Invalid rows cannot contaminate reductions or BF16 conversions.
    x = torch.where(safe[:, None, None], x, 0.0)
    w = torch.where(safe[:, None], weights, 0.0)
    p = _activation(x, sample_kv, sample_valid)
    qn = _norm(x)
    pos = w > 0
    strength = torch.where(pos, w * qn, w.abs() * qn * torch.minimum(p, 1 - p))
    tier = torch.where(pos, 2.0, 0.0) + strength / strength.amax(dim=-1, keepdim=True).clamp(min=2.0**-100)
    tier = torch.where(w != 0, tier, -1.0)
    # Sort FP32 priorities, never integer ranks (integer argsort may use AiCPU).
    order = torch.argsort(tier, dim=-1, descending=True, stable=True)
    kept = order[:, :retained_heads]
    omitted = order[:, retained_heads:]
    retained = x.gather(1, kept.unsqueeze(-1).expand(-1, -1, 128))
    remaining = x.gather(1, omitted.unsqueeze(-1).expand(-1, -1, 128))
    wr = w.gather(1, kept)
    wo = w.gather(1, omitted)
    po = p.gather(1, omitted)

    norm2 = (retained * retained).sum(dim=-1)
    gram = (remaining.unsqueeze(2) * retained.unsqueeze(1)).sum(dim=-1)
    # Maximizing dot/||anchor|| is equivalent to maximizing dot**2/norm2,
    # without squaring a potentially large dot product. Zero anchors get zero.
    gain = gram.clamp(min=0) / norm2.sqrt().clamp(min=2.0**-100).unsqueeze(1)
    anchor = gain.argmax(dim=-1)
    anchor_q = retained.gather(1, anchor.unsqueeze(-1).expand(-1, -1, 128))
    anchor_dot = gram.gather(2, anchor.unsqueeze(-1)).squeeze(-1)
    anchor_norm2 = norm2.gather(1, anchor)
    alpha = anchor_dot.clamp(min=0) / anchor_norm2.clamp(min=2.0**-100)
    # Any nonnegative coefficient defines a valid decomposition. Capping it
    # avoids extreme planner intermediates without relying on projection accuracy.
    alpha = torch.where(wo > 0, alpha.clamp(max=2.0**16), 0.0)
    wp = wo.clamp(min=0)
    projection = alpha.unsqueeze(-1) * anchor_q
    residual = remaining - projection
    e_sep = (wp * _norm(residual)).sum(dim=-1)
    contribution = wp * alpha
    slots = torch.arange(retained_heads, device=q.device)
    matches = anchor.unsqueeze(-1) == slots
    folded_main = wr + torch.where(matches, contribution.unsqueeze(-1), 0.0).sum(dim=1)

    aggregate_w = torch.where((wo < 0) & (po >= 0.5), -wo, 0.0)
    aggregate = (aggregate_w.unsqueeze(-1) * remaining).sum(dim=1)
    hi = aggregate.to(torch.bfloat16)
    lo = (aggregate - hi.float()).to(torch.bfloat16)

    # L1 masses dominate every L2 mass needed in the error proof, including
    # cancellation inside projections and the aggregate. They must be absolute
    # BEFORE reductions; the norm of the signed aggregate alone is insufficient.
    original_mass = (w.abs() * x.abs().sum(dim=-1)).sum(dim=-1)
    projected_mass = (contribution * anchor_q.abs().sum(dim=-1)).sum(dim=-1)
    folded_mass = (folded_main.abs() * retained.abs().sum(dim=-1)).sum(dim=-1)
    aggregate_mass = (aggregate_w * remaining.abs().sum(dim=-1)).sum(dim=-1)
    split_mass = hi.float().abs().sum(dim=-1) + lo.float().abs().sum(dim=-1)
    mass = original_mass + projected_mass + folded_mass + aggregate_mass + split_mass + e_sep
    # gamma_128 bounds any <=128-term FP32 dot/reduction. The wider plan
    # doubles the factor to conservatively cover its longer retained reduction
    # along with the composed planner and the <=32-head score reductions.
    # BF16 hi/lo conversion leaves at most u_b**2 times pre-cancellation mass,
    # plus FP32 subtraction/reduction error and the absolute underflow floor.
    quant_guard = (_BF16_U**2 + 4 * _U) * aggregate_mass
    allowance = (e_sep + quant_guard + error_factor * _GAMMA128 * mass + _FLOOR) * (1 + 4 * _GAMMA128)
    operands = torch.cat((retained.to(torch.bfloat16), hi.unsqueeze(1), lo.unsqueeze(1)), dim=1)
    folded = torch.cat((folded_main, w.new_ones((rows, 2))), dim=1)
    safe = (safe & torch.isfinite(allowance) & torch.isfinite(folded).all(dim=-1)
            & torch.isfinite(operands).all(dim=(-1, -2)))
    operands = torch.where(safe[:, None, None], operands, 0.0)
    folded = torch.where(safe[:, None], folded, 0.0)
    folded[:, retained_heads:] = 1.0
    allowance = torch.where(safe, allowance, torch.inf)
    return operands.contiguous(), folded.contiguous(), allowance, safe
