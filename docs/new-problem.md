# Adding a new problem

This guide covers a problem DualPolicy has never seen, using only the public
API. You never edit DualPolicy itself.

## 1. Write one scenario as a native cuOpt model

```python
from cuopt.linear_programming.problem import MINIMIZE, Problem
m = Problem("my_problem")
x = m.addVariable(lb=0.0, ub=50.0, name="production")     # bounds are kept exactly
y = m.addVariable(lb=0.0, name="overtime")
need = m.addConstraint(x + y >= 0.0, name="meet_demand")  # rhs is a placeholder
m.setObjective(3 * x + 8 * y + 0.01 * x * x, sense=MINIMIZE)
```

Rules:

* Continuous variables only. `INTEGER` and `SEMI_CONTINUOUS` are rejected.
* Use affine rows (`<=`, `>=`, `==`). Quadratic constraints are rejected.
* The objective must be minimized, and any quadratic part must be convex. Convexity
  is certified at compile time; see `docs/numerics.md`.
* One template is **one scenario**. If scenarios are coupled (a scenario tree with
  non-anticipativity, shared capacity across scenarios), model the coupled set as
  one template. DualPolicy only packs *independent* scenarios.
* Write bounds as variable bounds (`lb=`, `ub=`) or explicit rows (`x <= cap`).
  Keep constants on the right-hand side of rows whose rhs you bind. cuOpt stores
  `x + 3 <= cap` as `x <= cap - 3`, and `dp.rhs` replaces that stored value.

## 2. Register parameters (inputs)

Inputs are exogenous data that change per scenario. Bind them by **handle** (the
object returned by `addConstraint`/`addVariable`), never by name:

```python
import dualpolicy as dp
inputs = {
    "demand": dp.rhs(need),                    # [B]
    "unit_cost": dp.linear_cost(x),            # [B] replaces the 3 above
    # one price feeding two coefficients, scaled from $/MWh to $/kWh:
    # "price": dp.affine(cost=[(a, 0, 1e-3), (b, 0, 1e-3)]),
}
```

* A bound coefficient or rhs **replaces** the template number (a placeholder;
  zero is fine). Everything else is kept.
* Binding the same coefficient twice is rejected. If you intend a sum, create every
  contributing binding with `accumulate=True`.
* Handles from another model are rejected.

## 3. Choose targets and generate feasible ones

```python
targets = {"production": dp.target(x)}      # hard equality x == u
```

Targets are hard equalities, so the policy must output **reachable** values. Map
raw network outputs into the reachable set, and keep the map's dependence on the
current state differentiable:

```python
u = lower(state) + (upper(state) - lower(state)) * torch.sigmoid(raw)
```

If reachability cannot be guaranteed, use a soft target: add a free slack `s`
(`lb=-inf`), add `rho / 2 * s * s` to the objective, and target `x + s`. Choose
`rho` in cost units per squared target unit. With a finite `rho`, deviations can
occur even for reachable targets, and the penalty is part of `out.cost`.

## 4. Scale the objective

Aim for O(1)–O(1e3) costs and O(1) coefficients. DualPolicy's acceptance checks
are relative (see `docs/numerics.md`), but badly scaled data still hurts barrier
accuracy. Rescale units (thousands of items, $k) rather than loosening thresholds.

## 5. Tensor shapes

A scalar binding takes `[B]`; a list of `n` handles takes `[B, n]`. A length-one
list is a vector `[B, 1]`, not a scalar. Matrices and time series are flattened
by the caller; see `docs/shapes.md`. Use float32 or float64 tensors that are
finite, on `layer.device`, with the same `B` for every field. Nothing is broadcast
implicitly.

## 6. Sensitivity signs

`out.marginal["production"][s]` = change in scenario `s`'s minimal cost per unit
*increase* of the target. A positive value means "less is cheaper". Gradient
descent on `out.cost.mean()` moves the target against the marginal.

## 7. Debug infeasibility

* `dp.InfeasibleError` names the failing chunk. Use
  `dp.SolverOptions(diagnose_failures=True)` to bisect it down to the original
  batch indices.
* Infeasible or unbounded **QPs** are not certified by cuOpt's barrier. They run to
  `time_limit` (default 120 s) and raise `dp.SolverFailedError` with a hint.
  Lower `time_limit` while debugging.
* Check the template alone with `m.solve()` and fixed target values.
* Check bounds versus targets. For example, `order >= 0` makes a negative target
  infeasible.

## 8. Test gradients independently

```python
u0 = torch.tensor([10.0], dtype=torch.float64)
out = layer(demand=d, unit_cost=c, production=u0)
for eps in (1e-2, 1e-3):
    fd = (layer(demand=d, unit_cost=c, production=u0 + eps).cost
          - layer(demand=d, unit_cost=c, production=u0 - eps).cost) / (2 * eps)
    print(fd.item(), out.marginal["production"].item())
```

At a point where the active set changes (an LP kink), centered differences do not
apply. Check the subgradient inequality instead:
`V(u + δ) ≥ V(u) + marginal·δ` for small `δ` of both signs.

## Commands

From a checkout (developer):

```bash
python -m pytest -m "not gpu"                      # CPU suite
DUALPOLICY_REQUIRE_GPU=1 python -m pytest -m gpu   # strict GPU suite
```

As a PyPI user, only the installed package (`pip install "dualpolicy[cu13]"
--extra-index-url https://pypi.nvidia.com`) and your own script are needed:
`python my_problem.py`.
