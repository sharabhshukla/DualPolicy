# Migrating from the CVXPY alpha (0.1.0a1) to 0.1.0a2

0.1.0a2 is an **intentional breaking change** to model construction. The tensor
calling convention, `Evaluation.cost` and `Evaluation.marginal` are unchanged.
CVXPY is no longer used or installed, and no compatibility layer is provided.

| alpha (CVXPY) | 0.1.0a2 (native cuOpt) |
|---|---|
| `cp.Problem(cp.Minimize(...), constraints)` | `Problem(...)`, `addVariable`, `addConstraint`, `setObjective(..., sense=MINIMIZE)` |
| `cp.Parameter()` in a constraint rhs, `inputs={"d": param}` | `inputs={"d": dp.rhs(row)}` |
| `cp.Parameter()` as a linear cost coefficient | `inputs={"p": dp.linear_cost(var)}` |
| parameter used in several places / scaled | `dp.affine(cost=[(v1, 0, 1.0), (v2, 0, 0.5)], rhs=[...])` |
| `targets={"q": expr}` with a CVXPY affine expression | `targets={"q": dp.target(expr)}` (variable or `2 * x + 7`) |
| vector target `x` (CVXPY vector variable) | `dp.target([x0, x1, ...])` |
| `cp.sum_squares(s)` soft-target penalty | `s * s` terms in the native objective |
| `x >= 0` constraint or `nonneg=True` | `addVariable(lb=0.0)` or an explicit row |
| CVXPY canonicalization + OSQP-format extraction | `_native.py` snapshot of the cuOpt model |
| `_cuopt.py` via CVXPY, Clarabel substituted in CPU tests | direct `DataModel`/`Solve`; test-only reference executor kept in `tests/` |
| `layer(demand=..., order=...)` → `out.cost`, `out.marginal` | unchanged |

New in 0.1.0a2: `dp.output`, `SolveInfo`, `SolverOptions` (`chunk_size`,
`diagnose_failures`, `time_limit`, `sequence_reuse`), the exception hierarchy, and
`dualpolicy-doctor`.

Note: the supplied checkout contained no alpha sources (only a `uv init`
scaffold), so the alpha's exact old signatures could not be inspected. The left
column is the alpha interface as described in the build specification.
