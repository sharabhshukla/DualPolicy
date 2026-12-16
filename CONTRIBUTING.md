# Contributing

## Setup (checkout)

```bash
uv venv .envs/dev --python 3.13
VIRTUAL_ENV=.envs/dev uv pip install -e . pytest clarabel ruff mypy build twine
# GPU machines additionally:
VIRTUAL_ENV=.envs/dev uv pip install "cuopt-cu13==26.10.*" --extra-index-url https://pypi.nvidia.com
```

## Checks

```bash
ruff check src tests examples benchmarks acceptance_newsvendor.py
ruff format --check src tests examples benchmarks acceptance_newsvendor.py
mypy                                               # src/dualpolicy
python -m pytest -m "not gpu"                      # CPU suite (native tests skip without cuOpt)
DUALPOLICY_REQUIRE_GPU=1 python -m pytest -m gpu   # strict GPU suite: errors if no GPU/cuOpt
```

A GPU run with skipped tests is **not** GPU evidence. The strict command refuses
to start without a usable cuOpt and CUDA device.

## Rules

* Production code (`src/dualpolicy`) must not import a reference solver. Oracles
  and test doubles live in `tests/` (`_reference.py` uses Clarabel and is
  test-only).
* Keep cuOpt-version-specific code in `_native.py` and `_cuopt.py`.
* New numerical claims need a test against an analytic value or an independent
  oracle, and must not compare non-unique primal/dual vectors as if unique.
* Update `CHANGELOG.md` and, for behaviour changes, `docs/decision-log.md`.
