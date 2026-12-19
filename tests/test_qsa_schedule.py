# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""Exercise SM100 launch decisions without allocating a GPU workspace."""

import math

import pytest
import torch

from flashtopk import Selector
from flashtopk.kernels import launch


@pytest.mark.parametrize("arch,topk", [(9, 512), (9, 2048), (10, 512), (10, 2048)])
def test_streaming_select_warmup(monkeypatch, arch, topk):
    """Only the tiled SM90 QSA path needs the additional streaming specialization."""
    for name in ("_compile_qsa_scan_sm90", "_compile_qsa_scan_sm100", "_compile_sample_gather",
                 "_compile_seed_prep", "_compile_triage"):
        monkeypatch.setattr(launch, name, lambda *args, **kwargs: None)
    calls = []

    def record(k, source, write_scores, has_gate, *, stream_dense=False):
        if stream_dense:
            calls.append((k, source, write_scores))

    monkeypatch.setattr(launch, "_compile_select", record)
    launch.warmup(arch, False, topk, 32, heads=4)
    expected = [(512, launch.DENSE, write) for write in (False, True)]
    assert calls == (expected if arch == 9 and topk == 512 else [])


@pytest.mark.parametrize("sms", [148, 152])
@pytest.mark.parametrize("tokens", [131072, 196608])
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_qsa_whole_call_grid(monkeypatch, sms, tokens, dtype):
    """Capture the arguments to the compiled scans, including the direct calls in Recovery.run."""
    monkeypatch.delenv("FLASHTOPK_QSA_BLOCK_Q", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(launch, "arch_of", lambda dev: 10)
    monkeypatch.setattr(launch, "sm_count", lambda dev: sms)
    monkeypatch.setattr(launch, "_unused_health", lambda dev: (None, None))

    def noop(*args, **kwargs):
        pass

    for name in ("_ones", "_dummy_qsa_weights"):
        monkeypatch.setattr(launch, name, noop)
    for name in ("_compile_sample_gather", "_compile_seed_prep", "_compile_triage"):
        monkeypatch.setattr(launch, name, lambda *args, **kwargs: noop)

    def standard_select(*args, **kwargs):
        assert not kwargs.get("stream_dense")
        return noop

    monkeypatch.setattr(launch, "_compile_select", standard_select)
    keys = tokens // 4
    recovery = []

    def capture(block_q, mode, bf16, scales, dense, weights, divisor):
        def record(*args):
            rows, width, splits, full, tail = args[-6:-1]
            if dense:
                assert (full, tail) == (math.ceil(rows / block_q), 1)
                if width == keys and rows > launch.RECOVERY_ROWS:
                    recovery.append((rows, splits))
            else:
                assert (splits, full, tail) == launch.pick_scan_schedule(rows, width, sms, next_n=block_q)

        return record

    monkeypatch.setattr(launch, "_compile_qsa_scan_sm100", capture)
    selector = Selector(512, num_heads=4, dtype=dtype, pruning="off", chunk_size=65536, device="meta")
    selector._dev_index, selector._arch = 0, 10
    q = torch.empty((tokens, 4, 128), dtype=dtype, device="meta")
    kv = torch.empty((keys, 128), dtype=dtype, device="meta")
    bounds = torch.empty(tokens, dtype=torch.int32, device="meta")
    selector.run(q, kv, None, bounds, bounds)

    # 192K leaves 256 rows per 64K chunk. These four tiles still split KV on grid.y.
    per_chunk = [(16384, 1)] * 4 if tokens == 131072 else [(10880, 1)] * 6 + [(256, sms // 4)]
    assert recovery == per_chunk * (tokens // 65536)
