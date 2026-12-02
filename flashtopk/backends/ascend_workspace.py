"""Shared Ascend workspace layout; importing this module needs only torch."""

import torch


def layout(rows, length, k, cap, block, samples, decode=True):
    if rows > 2**31 - 1:
        raise ValueError("Ascend row chunks must fit INT32 recovery indices")
    b = min(block, length)
    score_columns = (b + 31) // 32 * 32
    candidate_columns = (cap + 7) // 8 * 8
    s = min(samples, length)
    sample_columns = (s + 31) // 32 * 32
    probe = min(1024, length)
    mask_columns = (((b + 31) // 32 + 7) // 8) * 8
    probe_columns = (probe + 31) // 32 * 32
    probe_tiles = (((probe + 31) // 32 + 7) // 8) * 8
    width = max(cap, b, 2 * k)
    padded = max(128, 1 << (width - 1).bit_length())
    f, i, l = torch.float32, torch.int32, torch.int64
    spec = {
        "scores": ((rows, score_columns), f), "bounds": ((rows, score_columns), f),
        "mask": ((rows, mask_columns), i),
        "sample": ((rows, sample_columns), f), "positions": ((s,), l),
        "cand_values": ((rows, candidate_columns), f), "cand_keys": ((rows, candidate_columns), i),
        "counts": ((rows,), i), "gate": ((rows,), f),
        "best_values": ((rows, k), f), "best_keys": ((rows, k), i),
        "local_values": ((rows, k), f), "local_keys": ((rows, k), i),
        "merge_values": ((rows, 2 * k), f), "merge_keys": ((rows, 2 * k), i),
        "output_scores": ((rows, k), f),
        "ks": ((rows,), i), "ke": ((rows,), i), "row_map": ((rows,), i),
        "inverse_map": ((rows,), i),
        "health": ((8,), l), "local_health": ((8,), l),
        "stats": ((2,), l), "status": ((1,), l),
        "flag": ((1,), i), "call_flag": ((1,), i), "estimate": ((1,), f),
        "norms": ((length,), f),
        "probe_bounds": ((rows, probe_columns), f),
        "probe16": ((rows, probe_tiles), i),
        "probe24": ((rows, probe_tiles), i),
        "q_decode": ((rows if decode else 0, 32, 128), torch.bfloat16),
        "kv_decode": ((length if decode else 0, 128), torch.bfloat16),
    }
    for width in (16, 24):
        spec[f"p{width}"] = ((rows, width, 128), torch.bfloat16)
        spec[f"w{width}"] = ((rows, width), f)
        spec[f"e{width}"] = ((rows,), f)
        spec[f"safe{width}"] = ((rows,), i)
    for suffix in ("a", "b"):
        spec[f"select_values_{suffix}"] = ((rows * padded,), f)
        spec[f"select_keys_{suffix}"] = ((rows * padded,), i)
    return spec


def tensor_bytes(spec):
    total = 0
    for shape, dtype in spec.values():
        n = 1
        for dim in shape:
            n *= dim
        total += n * torch.empty((), dtype=dtype, device="meta").element_size()
    return total


class Workspace:
    def __init__(self, rows, length, k, cap, block, samples, device, decode=True):
        self.spec = layout(rows, length, k, cap, block, samples, decode=decode)
        self.buffers = {name: torch.empty(shape, dtype=dtype, device=device)
                        for name, (shape, dtype) in self.spec.items()}
        self.nbytes = tensor_bytes(self.spec)

    def __getitem__(self, name):
        return self.buffers[name]

    def plan_operands(self, width, rows):
        return tuple(self[f"{prefix}{width}"][:rows] for prefix in ("p", "w", "e", "safe"))
