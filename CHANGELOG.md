# Changelog

All notable changes. Versions follow PEP 440.

## 0.2.0 (unreleased)

Released under the MIT license. Same feature set as the 0.1.0a2 build below,
renumbered for the first public release; project URLs added.

## 0.1.0a2 (local build only, never published)

### Breaking
- Models are written with NVIDIA cuOpt's native Python modeling API. CVXPY is no
  longer used or installed. See `docs/migration.md`.

### Added
- `dp.compile` for native `cuopt.linear_programming.problem.Problem` templates,
  with sparse affine bindings `dp.rhs`, `dp.linear_cost`, `dp.affine` (scaled,
  repeated and explicitly accumulated assignments) and targets via `dp.target`
  (variables or affine expressions with constants; scalar and vector).
- `dp.output` for detached primal reporting; `Evaluation.values`.
- Block-diagonal packing of independent scenarios with `chunk_size`, ragged
  chunks and an LRU structure cache.
- Direct cuOpt `DataModel`/`Solve` execution (barrier), per-scenario KKT
  acceptance checks, objective reconciliation and `SolveInfo` diagnostics.
- Exception hierarchy (`DualPolicyError` and subclasses); optional failure
  bisection (`diagnose_failures`); default 120 s time limit per packed solve.
- Opt-in native barrier sequence reuse (`SolverOptions(sequence_reuse=True)`).
- First-order-only autograd (`once_differentiable`).
- Examples: newsvendor (MLP), hydrogen storage (MLP, scenario-tree benchmark),
  multiperiod two-product logistics (GRU, closed-loop stage evaluator).
- `dualpolicy-doctor`, benchmark harness, CPU and strict GPU test suites,
  acceptance script, CI and release runbook.
- Release workflow: builds the wheel/sdist on Linux, tests the built wheel and
  uploads to PyPI (GitHub Release) or TestPyPI (manual) via Trusted Publishing.

## 0.1.0a1
- CVXPY-based alpha (historical; its sources were not part of this checkout).
