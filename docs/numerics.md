# Numerical conventions and acceptance checks

## Canonical form

For one scenario (inputs `w`, targets `u`):

```
V(w,u) = min_x ½ xᵀPx + qᵀx + k   s.t.  A x = b,  G x ≤ h,  lb ≤ x ≤ ub
q = q0 + Qw w     k = k0 + kwᵀw     b = b0 + Bw w + D u     h = h0 + Hw w
```

* Variable order is cuOpt's variable index order. Equality rows are the
  template's `==` rows in template order, followed by one row per target
  component. Inequality rows are the template's `<=` rows (as is) and `>=` rows
  (negated), in template order. Nothing relies on target rows being last: the
  target map is the sparse `D` block.
* A target `Σ aⱼxⱼ + c == u` becomes the row `Σ aⱼxⱼ = u − c`. The constant is
  subtracted exactly once.
* cuOpt's objective is `xᵀQx + cᵀx` with **no ½**, and `Q` is stored as entered.
  DualPolicy uses `P = Q + Qᵀ` internally and sends `Q = P/2` back to cuOpt. The
  cross term `x·y` gives `P₀₁ = P₁₀ = 1` (tested: `x² + xy + 2y² + 4` at (2, 3) has
  cost 32 and gradient [7, 14]).
* No matrix or parameter map is densified. Every map is stored as a SciPy CSR
  matrix.

## Lagrangian and gradient

`L = f + yᵀ(Ax − b) + zᵀ(Gx − h) − rᵀx` with `z ≥ 0`. At a regular optimum,
`∂V/∂b = −y`, so `∂V/∂u = −Dᵀy`. On cuOpt 26.10.1, `Solution.get_dual_solution()`
returns `∂V/∂(row rhs)` directly. This was verified by finite differences (test
`test_cuopt_dual_sign_convention_raw`). DualPolicy therefore uses
`y = −dual[eq rows]`, `z = −dual[≤ rows]` and negates exactly once. The PyTorch
backward is `dL/du_s = (dL/dV_s)·(−Dᵀy_s)`, implemented in a custom
`torch.autograd.Function` that uses `once_differentiable`, so double backward raises.

## Per-scenario acceptance checks

Each packed solve must report `Optimal`, and every scenario must pass these
checks (thresholds from `SolverOptions`, default `1e-6`):

| check | measure | threshold |
|---|---|---|
| equality residual | `‖Ax−b‖∞ / (1 + max(‖b‖∞, ‖Ax‖∞))` | feasibility_tolerance |
| inequality / bound violation | `max(Gx−h, lb−x, x−ub)₊`, each scaled by `1 + |rhs|` | feasibility_tolerance |
| stationarity | part of `r = Px+q+Aᵀy+Gᵀz` not explained by an active finite bound, `/ (1 + max‖·‖∞ of its terms)` | optimality_tolerance |
| dual feasibility | `max(−z)₊ / (1 + ‖z‖∞)` | optimality_tolerance |
| complementarity | `Σ|zᵢ sᵢ| + Σ bound terms`, divided by `max(own scale, chunk-average scale)` where scale = `1 + |V| + Σ|yᵢbᵢ| + Σ|zᵢhᵢ| + Σ|rⱼ·boundⱼ|` | optimality_tolerance |
| objective | `|Σ_s V_s − reported packed objective| / (1 + |Σ V_s|)` | optimality_tolerance |

Missing, mis-sized or non-finite duals raise `DualUnavailableError`. Zeros are
never substituted. Failed checks raise `NumericalAccuracyError` with the worst value.

**Why the chunk-average scale.** cuOpt 26.10's barrier stops at fixed internal
relative tolerances (1e-8) measured on the **packed** problem. Its public
`CUOPT_*_TOLERANCE` parameters configure PDLP and were measured to have no effect
on barrier results, so DualPolicy exposes no solver-tolerance knob. One scenario's
share of the packed complementarity can therefore exceed 1e-8 of its own scale by
up to a factor of about K. Measured on the logistics example, the per-scenario
relative complementarity grew from 1.8e-7 at K=256 to 4.3e-7 at K=512. Normalizing
by the chunk average keeps the check meaningful without rejecting solutions the
solver certified. If you need tighter per-scenario accuracy, use a smaller
`chunk_size`. Measured maxima are always reported in `out.info`.

## Degeneracy and nonunique multipliers

At LP points where the active set changes, `V` is not differentiable. Barrier
returns an interior (analytic-centre-like) multiplier, which is a valid
subgradient but not necessarily a one-sided slope. Tests check
`V(u+δ) ≥ V(u) + g·δ` there instead of central differences. Tied primal optima
(e.g. equal costs) make `out.values` one optimal solution among many. Costs and
marginals remain well-defined where `V` is differentiable.

## Tolerances used in tests

Gradient fixtures use absolute and relative tolerances of 1e-4 against analytic
values on real cuOpt (barrier objective accuracy ≈ 1e-8 relative). Finite
differences use two step sizes (1e-3, 1e-4, plus 1e-2 for checks of raw cuOpt
objectives, where solver noise divided by a small step dominates). Packed versus
individual solves agree to 1e-6 relative in cost.
