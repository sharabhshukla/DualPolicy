from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # test helpers (_reference, _models)

REQUIRE_GPU = os.environ.get("DUALPOLICY_REQUIRE_GPU", "") == "1"


def _cuopt_importable() -> bool:
    try:
        import cuopt.linear_programming.problem  # noqa: F401
    except Exception:
        return False
    return True


def _gpu_ready() -> tuple[bool, str]:
    if not _cuopt_importable():
        return False, "NVIDIA cuOpt is not importable"
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        return False, f"torch: {exc}"
    if not torch.cuda.is_available():
        return False, "no CUDA device visible to PyTorch"
    return True, ""


HAS_CUOPT = _cuopt_importable()
GPU_OK, GPU_WHY = _gpu_ready()


def pytest_configure(config):
    # registered here too so the suite runs outside the checkout (no pyproject)
    for line in (
        "gpu: requires a working NVIDIA cuOpt installation and CUDA GPU (strict GPU suite)",
        "slow: longer-running tests (examples, larger batches)",
        "native: needs the cuOpt Python modeling API importable (no solve)",
    ):
        config.addinivalue_line("markers", line)


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "gpu" in item.keywords and not GPU_OK:
            if REQUIRE_GPU:
                item.add_marker(pytest.mark.xfail(reason="", run=False, strict=True))
            else:
                item.add_marker(pytest.mark.skip(reason=f"GPU suite: {GPU_WHY}"))
        if "native" in item.keywords and not HAS_CUOPT:
            item.add_marker(pytest.mark.skip(reason="cuOpt modeling API not importable"))


def pytest_sessionstart(session):
    if REQUIRE_GPU and not GPU_OK:
        raise pytest.UsageError(
            f"DUALPOLICY_REQUIRE_GPU=1 but the GPU environment is not usable: {GPU_WHY}. "
            f"Strict GPU verification cannot pass on this machine."
        )
