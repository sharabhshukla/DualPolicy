# DualPolicy

Train PyTorch policies on the **realized optimal cost** of parametric linear and
convex quadratic programs solved by **NVIDIA cuOpt**.

You write an ordinary cuOpt Python model and an ordinary PyTorch policy.
DualPolicy binds named tensors to the model, solves many independent scenarios
in packed cuOpt solves, and returns a cost tensor you can call `.backward()` on.

```python
import dualpolicy as dp
layer = dp.compile(model, inputs={"demand": dp.rhs(balance)}, targets={"order": dp.target(order)})
out = layer(demand=demand_batch, order=policy(features).squeeze(-1))
out.cost.mean().backward()
```

> **Status: 0.1.0a2 alpha, built locally and not published to any package index.**
> Validated on one NVIDIA RTX 500 Ada (Laptop) GPU with cuOpt 26.10.1 (CUDA 13).
> See [docs/validation-report.md](docs/validation-report.md).

## Scope

For each independent scenario DualPolicy evaluates

```
V(w, u) = min_x  ½ xᵀPx + q(w)ᵀx + k(w)
          s.t.   A x = b(w) + D u,   G x ≤ h(w),   lb ≤ x ≤ ub
```

with fixed `P ⪰ 0`, `A`, `G` and bounds. Exogenous inputs `w` may change linear
costs, right-hand sides and the objective constant. Targets `u` are policy outputs,
each enforced as a hard equality `expr == u`. The gradient is
`∂V/∂u = −Dᵀy`, taken from the equality multipliers.

**Supported:** continuous LPs and convex QPs; first derivatives of the optimal
cost with respect to targets; scalar `[B]` and vector `[B, n]` fields; float32 or
float64 policies; CPU or CUDA tensors.

**Not supported:** derivatives of the optimal *decisions*, second derivatives,
derivatives with respect to inputs, MIPs, quadratic constraints, nonconvex
objectives, learned/parameter-dependent matrix coefficients, and differentiating
through solver iterations. At LP kinks, where the multiplier is not unique, the
returned gradient is *a* valid subgradient. Different valid subgradients are
possible.

Every solve runs on NVIDIA cuOpt (barrier method). There is no CPU fallback and no
solver selector. The `device` argument only controls where tensors live.

## Installation

DualPolicy is a pure-Python wheel. Solving requires Linux, an NVIDIA GPU (Volta or
newer) and a driver supporting CUDA 13 (driver ≥ 580). Use one CUDA variant
per environment. Python 3.11–3.14 (cuOpt 26.10 supports ≤ 3.14).

**From a local build (verified):**

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install dist/dualpolicy-0.1.0a2-py3-none-any.whl "cuopt-cu13==26.10.*" \
    --extra-index-url https://pypi.nvidia.com
dualpolicy-doctor          # versions + one real cuOpt solve with a known answer
```

PyPI's default Linux `torch` 2.15 wheels are CUDA 13.2 builds, which matches
`cuopt-cu13`. If cuOpt is already installed (conda, NGC container), install only
`pip install dist/dualpolicy-0.1.0a2-py3-none-any.whl`: cuOpt is deliberately not a
hard dependency, so pip will not replace it.

**Future PyPI users (not available yet: the package has not been published):**
`pip install "dualpolicy[cu13]" --extra-index-url https://pypi.nvidia.com`.

**Diagnosing problems:** `dualpolicy-doctor` prints Python/torch/CUDA/cuOpt versions
and runs a tiny solve. `import dualpolicy` never imports cuOpt or initialises CUDA.
A missing or broken cuOpt raises `dp.SolverUnavailableError` at the first solve. A
"CUDA driver version is insufficient" error means the driver is older than the
cuOpt/torch CUDA major version.

## Quickstart (complete)

```python
import torch
from cuopt.linear_programming.problem import MINIMIZE, Problem

import dualpolicy as dp

# 1. An ordinary cuOpt model: buy `order` before demand is known.
model = Problem("newsvendor")
q = model.addVariable(lb=0.0, name="order")      # $2 per item
s = model.addVariable(lb=0.0, name="surplus")    # $1 per unsold item
u = model.addVariable(lb=0.0, name="shortage")   # $7 per unmet item
balance = model.addConstraint(q + u - s == 0.0, name="demand_balance")
model.setObjective(2 * q + s + 7 * u, sense=MINIMIZE)

# 2. Bind data (rhs of the balance row) and the policy target (the order).
layer = dp.compile(model, inputs={"demand": dp.rhs(balance)},
                   targets={"order": dp.target(q)}, device="cpu", chunk_size=64)

# 3. Two demand scenarios share one order placed before demand is revealed.
quantity = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
out = layer(demand=torch.tensor([3.0, 8.0], dtype=torch.float64), order=quantity.expand(2))
loss = (torch.tensor([0.25, 0.75], dtype=torch.float64) * out.cost).sum()
loss.backward()
print(out.cost)               # tensor([12., 31.])   unweighted cost per scenario
print(out.marginal["order"])  # tensor([ 3., -5.])   d cost / d order per scenario
print(loss, quantity.grad)    # 26.25, -3.0
```

## Training a policy (complete)

`features` must contain only information available **when the order is placed**.
Here those are the calendar and a promotion flag. If you feed in the realized
demand, the policy can simply learn the answer and will fail in deployment.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from cuopt.linear_programming.problem import MINIMIZE, Problem
import dualpolicy as dp

model = Problem("newsvendor")
q, s, u = (model.addVariable(lb=0.0, name=n) for n in ("order", "surplus", "shortage"))
balance = model.addConstraint(q + u - s == 0.0, name="demand_balance")
model.setObjective(2 * q + s + 7 * u, sense=MINIMIZE)
layer = dp.compile(model, inputs={"demand": dp.rhs(balance)}, targets={"order": dp.target(q)})

g = torch.Generator().manual_seed(0)
def make(n):  # features known at order time -> demand revealed later
    x = torch.randn(n, 6, generator=g)
    d = (10 + 3 * x[:, 0] - 2 * x[:, 1] + torch.randn(n, generator=g)).clamp_min(0)
    return x, d.double()
x_train, d_train = make(2048)
x_test, d_test = make(1024)                      # held-out data
loader = DataLoader(TensorDataset(x_train, d_train), batch_size=256, shuffle=True, generator=g)

policy = torch.nn.Sequential(torch.nn.Linear(6, 32), torch.nn.SiLU(),
                             torch.nn.Linear(32, 1), torch.nn.Softplus())
optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2)
for epoch in range(10):
    for features, realized_demand in loader:
        optimizer.zero_grad(set_to_none=True)
        proposed_order = policy(features).squeeze(-1)
        evaluation = layer(demand=realized_demand, order=proposed_order)
        loss = evaluation.cost.mean()
        loss.backward()
        optimizer.step()

with torch.no_grad():
    learned = layer(demand=d_test, order=policy(x_test).squeeze(-1)).cost.mean()
    q58 = d_train.quantile(5 / 8)               # best constant order (critical ratio 5/8)
    baseline = layer(demand=d_test, order=torch.full_like(d_test, q58.item())).cost.mean()
print(f"held-out cost: policy {learned:.2f}  constant {baseline:.2f}")
```

## API in one page

| Call | Meaning |
|---|---|
| `dp.compile(model, *, targets, inputs=None, outputs=None, device="cpu", chunk_size=None, options=None)` | Snapshot a native cuOpt `Problem` (never modified) into a `dp.ValueLayer` (`nn.Module`). |
| `dp.rhs(row)` / `dp.rhs([r0, r1])` | Scalar `[B]` / vector `[B, 2]` field **replaces** row right-hand sides (sense kept). |
| `dp.linear_cost(x)` / `dp.linear_cost([x0, x1])` | Field replaces linear objective coefficients. The quadratic term, other coefficients and the constant are kept. |
| `dp.affine(n, rhs=[(row, comp, coef)], cost=[(var, comp, coef)], offset=[(comp, coef)], accumulate=False)` | General sparse affine binding: scaled or repeated assignments (one price used in several coefficients), and additive objective constants. |
| `dp.target(expr)` / `dp.target([e0, e1])` | Policy target: hard equality `expr == u`. `expr` is a variable or a fixed affine expression such as `2 * x + 7`. |
| `dp.output(expr)` | Report an affine expression at the optimum (detached; one optimal solution if not unique). |
| `layer(**fields) -> dp.Evaluation` | `cost [B]` (differentiable float64), `marginal[name]` (detached, shaped like the target), `values[name]`, `info` (`dp.SolveInfo`). |
| `dp.SolverOptions(chunk_size, feasibility_tolerance, optimality_tolerance, time_limit=120, diagnose_failures, sequence_reuse, ...)` | Memory bound, acceptance checks, failure bisection, opt-in barrier sequence reuse. |

**Sign convention:** `marginal[name][s, j]` is the change in scenario `s`'s
minimum cost per unit increase of target component `j`. It is unweighted: any
weights are applied by your loss. **Errors** all derive from `dp.DualPolicyError`:
`ModelStructureError`, `InputValidationError`, `SolverUnavailableError`, and the
`SolveError` family (`InfeasibleError`, `UnboundedError`, `SolverFailedError`,
`SolverMemoryError`, `DualUnavailableError`, `NumericalAccuracyError`). A failed
solve never returns partial gradients.

**Inputs are exogenous.** An input tensor that requires grad is rejected, because
returning a zero gradient for it would be silently wrong. Pass `x.detach()` if it
is data, or declare the quantity as a target if the policy chooses it.

**Soft targets.** Targets are hard. To allow deviations, add a free slack `s`
(`lb=-inf`), add `rho / 2 * s * s` to the objective (units: $ per squared target
unit) and bind `dp.target(x + s)`. The reported cost then includes the penalty,
and a finite `rho` permits deviations even when the target is reachable.
Physical constraints are never softened automatically.

## Documentation

* [docs/new-problem.md](docs/new-problem.md): adding a new problem, step by step
* [docs/numerics.md](docs/numerics.md): conventions, checks, thresholds, degeneracy
* [docs/shapes.md](docs/shapes.md): scalar/vector fields, flattening `[B, T, d]`
* [docs/sequential.md](docs/sequential.md): causal policies, full-path vs closed-loop evaluation
* [docs/runtime.md](docs/runtime.md): cuOpt interface, data residency, batching, reuse, concurrency, serialization
* [docs/migration.md](docs/migration.md): migrating from the CVXPY alpha
* [docs/decision-log.md](docs/decision-log.md), [docs/validation-report.md](docs/validation-report.md)
* Examples: [examples/newsvendor.py](examples/newsvendor.py) (MLP), [examples/hydrogen.py](examples/hydrogen.py) (MLP, QP benchmark), [examples/logistics.py](examples/logistics.py) (GRU, multistage)
* [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), [RELEASING.md](RELEASING.md)

## License

No license has been chosen yet; see [RELEASING.md](RELEASING.md). Until the
maintainer adds one, no license is granted.
