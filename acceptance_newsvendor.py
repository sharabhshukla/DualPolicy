"""Black-box acceptance check for DualPolicy (native NVIDIA cuOpt contract).

Run against an *installed* dualpolicy, outside the source tree:
    cd /tmp && python /path/to/acceptance_newsvendor.py
Requires a working NVIDIA cuOpt + CUDA GPU. Exits non-zero on any mismatch.
"""

import math

import torch
from cuopt.linear_programming.problem import MINIMIZE, Problem

import dualpolicy as dp

model = Problem("newsvendor")
q = model.addVariable(lb=0.0, name="order")
s = model.addVariable(lb=0.0, name="surplus")
u = model.addVariable(lb=0.0, name="shortage")
balance = model.addConstraint(q + u - s == 0.0, name="demand_balance")
model.setObjective(2 * q + s + 7 * u, sense=MINIMIZE)

layer = dp.compile(
    model,
    inputs={"demand": dp.rhs(balance)},
    targets={"order": dp.target(q)},
    device="cpu",
    chunk_size=64,
)

demand = torch.tensor([3.0, 8.0], dtype=torch.float64)


def value(d, o):
    return layer(
        demand=torch.tensor([d], dtype=torch.float64), order=torch.tensor([o], dtype=torch.float64)
    ).cost.item()


# individual slopes by centered differences, before any backward pass
for d, slope in ((3.0, 3.0), (8.0, -5.0)):
    fd = (value(d, 5.0 + 1e-3) - value(d, 5.0 - 1e-3)) / 2e-3
    assert math.isclose(fd, slope, abs_tol=1e-4), (d, fd)

quantity = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
out = layer(demand=demand, order=quantity.expand(2))
loss = (out.cost * out.cost.new_tensor([0.25, 0.75])).sum()
loss.backward()

TOL = 1e-4
assert out.cost.shape == (2,) and out.cost.dtype == torch.float64
assert all(
    math.isclose(a, b, abs_tol=TOL) for a, b in zip(out.cost.tolist(), [12.0, 31.0], strict=True)
)
assert all(
    math.isclose(a, b, abs_tol=TOL)
    for a, b in zip(out.marginal["order"].tolist(), [3.0, -5.0], strict=True)
)
assert math.isclose(loss.item(), 26.25, abs_tol=TOL)
assert math.isclose(quantity.grad.item(), -3.0, abs_tol=TOL)
assert not out.marginal["order"].requires_grad
print(
    "costs",
    out.cost.tolist(),
    "marginals",
    out.marginal["order"].tolist(),
    "weighted",
    loss.item(),
    "grad",
    quantity.grad.item(),
)
print(f"ACCEPTANCE PASSED (dualpolicy {dp.__version__}, {out.info.solver}, {out.info.method})")
