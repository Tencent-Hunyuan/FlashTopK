# SPDX-License-Identifier: Apache-2.0
"""Experimental BF16 QSA, four queries per request, K=512. No service dependency."""

import ctypes as ct
from pathlib import Path

import torch

_lib = ct.CDLL(str(Path(__file__).with_name("libqsa_sm120.so")))
_launch = _lib.qsa
_launch.argtypes = [ct.c_void_p] * 9 + [ct.c_int] * 3 + [ct.c_float, ct.c_void_p]
_launch.restype = ct.c_int


def run(q, kv, pages, ks, ke, *, score_only=False, parallel=True):
    """Compute logical int32 indices [B*4,512] by score descending, then ID ascending.

    Supply finite BF16 data with finite intermediate results. Valid [ks,ke) windows
    must have mapped physical pages. No device-to-host bounds reads are performed.
    parallel=False chooses the single-CTA-per-row selection baseline. score_only=True
    returns dense FP32 scores with masked positions set to negative infinity.
    """
    if q.ndim != 4 or q.shape[1:] != (4, 4, 128) or q.dtype != torch.bfloat16:
        raise ValueError("expected BF16 queries [batch,4,4,128]")
    if kv.ndim != 3 or kv.shape[1:] != (16, 128) or kv.dtype != q.dtype:
        raise ValueError("expected BF16 keys [pages,16,128]")
    b = q.size(0)
    if not (1 <= b <= 256 and pages.ndim == 2 and pages.size(0) == b and 1 <= pages.size(1) <= 4096):
        raise ValueError("expected [batch,1..4096] page ids and batch in [1,256]")
    if not (ks.shape == ke.shape == (b * 4,) and ks.dtype == ke.dtype == pages.dtype == torch.int32):
        raise ValueError("expected int32 page ids and [batch*4] int32 window bounds")
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (12, 0):
        raise ValueError("only SM120 is implemented")
    args = (q, kv, pages, ks, ke)
    if any(t.device != q.device or not t.is_contiguous() for t in args):
        raise ValueError("inputs must be contiguous and on one GPU")
    if (q.data_ptr() | kv.data_ptr()) % 16 or not 1 <= kv.size(0) < 2**31:
        raise ValueError("invalid or unaligned KV/query storage")
    width = pages.size(1) * 16
    with torch.cuda.device(q.device):
        scores = torch.empty((b * 4, width), device=q.device, dtype=torch.float32)
        idx = None if score_only else torch.empty((b * 4, 512), device=q.device, dtype=torch.int32)
        use_hist = parallel and not score_only and width > 1024
        hist = torch.empty((4 * b, 260), dtype=torch.int32, device=q.device) if use_hist else None
        edge = torch.empty((4 * b, 1024), dtype=torch.int64, device=q.device) if use_hist else None
        rc = _launch(
            *(x.data_ptr() for x in args),
            scores.data_ptr(),
            None if idx is None else idx.data_ptr(),
            hist.data_ptr() if use_hist else None,
            edge.data_ptr() if use_hist else None,
            b,
            width,
            kv.size(0),
            128**-0.5,
            torch.cuda.current_stream().cuda_stream,
        )
    if rc:
        raise RuntimeError(f"CUDA launch returned {rc}")
    return scores if score_only else idx
