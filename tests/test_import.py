# Copyright (c) 2026 the FlashTopK authors. Licensed under the Apache License, Version 2.0.
"""The public API and custom op do not require the optional CUDA Python stack."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap


def test_import_without_cuda_dependencies():
    root = Path(__file__).resolve().parents[1]
    script = textwrap.dedent("""
        import importlib.abc
        import sys

        import torch

        blocked = {"cutlass", "cuda", "triton", "tvm_ffi", "torch_npu"}
        for name in list(sys.modules):
            if name.split(".")[0] in blocked:
                del sys.modules[name]

        class BlockCudaImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in blocked:
                    raise ModuleNotFoundError(
                        f"CUDA dependency deliberately unavailable: {fullname}", name=fullname
                    )

        sys.meta_path.insert(0, BlockCudaImports())
        import flashtopk
        from flashtopk.backends.ascend import AscendSelector, canonical_select

        assert AscendSelector.__name__ == "AscendSelector"
        import os
        os.environ["FLASHTOPK_ASCEND_CANDIDATE_CAP"] = "128"
        from flashtopk.backends.ascend_workspace import layout, tensor_bytes
        expected = tensor_bytes(layout(2, 16, 4, 128, 8192, 2048))
        assert flashtopk.workspace_bytes(2, 16, topk=4, device="npu") == expected
        assert flashtopk.workspace_bytes(3, 16, topk=4, device="npu") > expected
        try:
            flashtopk.workspace_bytes(2**31, 0, topk=4, chunk_size=2**31, device="npu")
        except ValueError as exc:
            assert "recovery indices" in str(exc)
        else:
            raise AssertionError("unrepresentable recovery row indices must be rejected before allocation")
        values, indices = canonical_select(
            torch.tensor([[1.0, 2.0, 2.0]]), torch.tensor([[0, 2, 1]]), 2
        )
        assert values.tolist() == [[2.0, 2.0]]
        assert indices.tolist() == [[1, 2]]

        public = {
            "DEFAULT_CHUNK_SIZE", "Info", "Selector", "ops", "select", "supported",
            "will_prune", "windows_from_cu_seqlens", "workspace_bytes",
        }
        assert set(flashtopk.__all__) == public
        for name in public:
            assert getattr(flashtopk, name) is not None, name

        q = torch.empty(2, 32, 128, dtype=torch.bfloat16)
        kv = torch.empty(16, 128, dtype=torch.bfloat16)
        assert flashtopk.supported(q, kv) is False
        assert flashtopk.supported(q) is False
        assert callable(torch.ops.flashtopk.select)

        # Meta dispatch exercises the registered fake implementation without a device kernel.
        q = q.to("meta")
        kv = kv.to("meta")
        weights = torch.empty(2, 32, device="meta")
        ks = torch.empty(2, dtype=torch.int32, device="meta")
        ke = torch.empty_like(ks)
        for return_scores in (False, True):
            scores, indices = torch.ops.flashtopk.select(
                q, kv, weights, ks, ke, None, 4, return_scores=return_scores
            )
            assert scores.shape == (2, 4 if return_scores else 0)
            assert scores.dtype == torch.float32
            assert indices.shape == (2, 4)
            assert indices.dtype == torch.int32
        assert not any(name.split(".")[0] in blocked for name in sys.modules)
    """)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=root, env=env,
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
