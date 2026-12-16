# SPDX-License-Identifier: Apache-2.0
"""Additional QSA checks mirroring the tolerance in tests/test_reference.py."""
import json

import torch

from check_qsa import make, stable
from qsa_sm120 import run


def main():
    torch.manual_seed(73012)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.05)
    rel = 1e-5
    slots = rows = diffs = sets = wrong = 0
    max_error = 0.0
    for b in (1, 2, 4):
        for n in (1024, 2048, 4096, 8158, 16384, 32768, 65536):
            args = make(b, n)
            q, k, pages, lo, hi = args
            for _ in range(3):
                q.normal_()
                k.normal_()
                keys = k[pages.long()].flatten(1, 2)
                dots = torch.einsum("bqhd,bkd->bqhk", q.float(), keys.float())
                ref = (dots.clamp_min_(0) * (128**-0.5)).sum(2).flatten(0, 1)
                cols = torch.arange(ref.shape[1], device=ref.device)
                ref.masked_fill_((cols < lo[:, None]) | (cols >= hi[:, None]), -torch.inf)
                truth = stable(ref)
                torch.cuda.set_sync_debug_mode("error")
                try:
                    ids = run(*args)
                finally:
                    torch.cuda.set_sync_debug_mode("default")
                scores = run(*args, score_only=True)
                assert torch.equal(ids, stable(scores))
                assert (ids >= 0).all()
                assert (ids.sort(1).values.diff(dim=1) > 0).all()
                err = (scores - ref).nan_to_num().abs().max().item()
                max_error = max(max_error, err)
                picked = ref.gather(1, ids.long()).amin(dim=1)
                kth = ref.gather(1, truth[:, -1:].long()).squeeze(1)
                changed = (truth.sort(1).values != ids.sort(1).values).any(1)
                wrong += (changed & (picked < kth - rel * kth.abs())).sum().item()
                diffs += (truth != ids).sum().item()
                sets += changed.sum().item()
                rows += ids.size(0)
                slots += ids.numel()
    report = {
        "rows": rows,
        "slots": slots,
        "relative_tie_tolerance": rel,
        "wrong_rows_beyond_ties": wrong,
        "rows_with_different_sets": sets,
        "positions_different": diffs,
        "max_abs_error": max_error,
        "stable_selection_errors": 0,
        "torch_sync_debug_mode": "passed",
    }
    print(json.dumps(report))
    assert wrong == 0


if __name__ == "__main__":
    main()
