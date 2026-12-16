"""Packaging and import hygiene (CPU)."""

from __future__ import annotations

import subprocess
import sys
from importlib import metadata, resources
from pathlib import Path

import dualpolicy as dp

ROOT = Path(__file__).resolve().parents[1]


def _run(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_import_is_lightweight():
    out = _run(
        "import sys, dualpolicy; "
        "print(sorted(m for m in ('cuopt','cvxpy','osqp','clarabel','cupy') if m in sys.modules)); "
        "import torch; print(torch.cuda.is_initialized())"
    )
    assert out.splitlines() == ["[]", "False"]


def test_public_api():
    expected = {
        "compile",
        "rhs",
        "linear_cost",
        "affine",
        "target",
        "output",
        "ValueLayer",
        "Evaluation",
        "SolveInfo",
        "SolverOptions",
        "DualPolicyError",
        "ModelStructureError",
        "InputValidationError",
        "SolverUnavailableError",
        "InfeasibleError",
        "UnboundedError",
        "SolverFailedError",
        "SolverMemoryError",
        "DualUnavailableError",
        "NumericalAccuracyError",
        "SolveError",
        "__version__",
    }
    assert expected <= set(dp.__all__)
    for name in dp.__all__:
        assert hasattr(dp, name)


def test_version_single_source():
    assert dp.__version__ == metadata.version("dualpolicy")
    pyproject = ROOT / "pyproject.toml"
    if pyproject.exists():  # running from a checkout
        assert f'version = "{dp.__version__}"' in pyproject.read_text()


def test_py_typed_and_no_test_code_in_package():
    files = {p.name for p in resources.files("dualpolicy").iterdir()}
    assert "py.typed" in files
    assert not any(n.startswith("test") or "reference" in n for n in files)


def test_requirements_have_no_alternate_solver():
    reqs = metadata.requires("dualpolicy") or []
    base = [r for r in reqs if "extra ==" not in r]
    names = {
        r.split(";")[0].split("[")[0].split(">")[0].split("<")[0].split("=")[0].strip().lower()
        for r in base
    }
    assert names == {"numpy", "scipy", "torch"}
    assert not any(
        n in " ".join(reqs).lower() for n in ("cvxpy", "osqp", "clarabel", "highspy", "scs")
    )


def test_license_metadata():
    meta = metadata.metadata("dualpolicy")
    assert meta.get("License-Expression") == "MIT"
    assert "LICENSE" in (meta.get_all("License-File") or [])
