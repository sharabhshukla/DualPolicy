"""Real NVIDIA cuOpt integration (strict GPU suite).

Run:  DUALPOLICY_REQUIRE_GPU=1 python -m pytest -m gpu
Every test here performs actual cuOpt solves on the GPU. Nothing in this file
uses the CPU reference executor except as an explicitly labelled oracle.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from _native_models import random_native
from _reference import use_reference

import dualpolicy as dp

pytestmark = pytest.mark.gpu
f64 = torch.float64
INF = math.inf


def newsvendor_layer(**kw):
    from cuopt.linear_programming.problem import MINIMIZE, Problem

    model = Problem("newsvendor")
    q = model.addVariable(lb=0.0, name="order")
    s = model.addVariable(lb=0.0, name="surplus")
    u = model.addVariable(lb=0.0, name="shortage")
    balance = model.addConstraint(q + u - s == 0.0, name="demand_balance")
    model.setObjective(2 * q + s + 7 * u, sense=MINIMIZE)
    return dp.compile(
        model, inputs={"demand": dp.rhs(balance)}, targets={"order": dp.target(q)}, **kw
    )


def test_executor_is_cuopt():
    layer = newsvendor_layer()
    out = layer(demand=torch.tensor([3.0], dtype=f64), order=torch.tensor([5.0], dtype=f64))
    assert out.info.solver.startswith("cuopt 26.")
    assert out.info.method == "barrier"
    assert type(layer._executor).__name__ == "CuOptExecutor"


def test_gate_retail_lp():
    layer = newsvendor_layer(device="cpu", chunk_size=64)
    demand = torch.tensor([3.0, 8.0], dtype=f64)
    # centered differences of each individual slope BEFORE backward
    for s, slope in ((0, 3.0), (1, -5.0)):
        for eps in (1e-2, 1e-3):
            hi = layer(
                demand=demand[s : s + 1], order=torch.tensor([5.0 + eps], dtype=f64)
            ).cost.item()
            lo = layer(
                demand=demand[s : s + 1], order=torch.tensor([5.0 - eps], dtype=f64)
            ).cost.item()
            assert (hi - lo) / (2 * eps) == pytest.approx(slope, abs=1e-4)
    quantity = torch.tensor(5.0, dtype=f64, requires_grad=True)
    out = layer(demand=demand, order=quantity.expand(2))
    loss = (out.cost * out.cost.new_tensor([0.25, 0.75])).sum()
    loss.backward()
    np.testing.assert_allclose(out.cost.detach().numpy(), [12.0, 31.0], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(out.marginal["order"].numpy(), [3.0, -5.0], atol=1e-4, rtol=1e-4)
    assert loss.item() == pytest.approx(26.25, abs=1e-4)
    assert quantity.grad.item() == pytest.approx(-3.0, abs=1e-4)


def test_gate_affine_target():
    from cuopt.linear_programming.problem import MINIMIZE, Problem

    m = Problem("affine")
    x = m.addVariable(lb=-INF, name="x")
    m.setObjective(x * x, sense=MINIMIZE)
    layer = dp.compile(m, targets={"u": dp.target(2 * x + 7)}, outputs={"x": dp.output(x)})
    u = torch.tensor([13.0], dtype=f64, requires_grad=True)
    out = layer(u=u)
    out.cost.sum().backward()
    assert out.values["x"].item() == pytest.approx(3.0, abs=1e-4)
    assert out.cost.item() == pytest.approx(9.0, abs=1e-4)
    assert u.grad.item() == pytest.approx(3.0, abs=1e-4)


def test_gate_quadratic_convention_and_native_oracle():
    from cuopt.linear_programming.problem import MINIMIZE, Problem
    from cuopt.linear_programming.solver_settings import SolverSettings

    def build():
        m = Problem("qp")
        x = m.addVariable(lb=-INF, name="x")
        y = m.addVariable(lb=-INF, name="y")
        m.setObjective(x * x + x * y + 2 * y * y + 4, sense=MINIMIZE)
        return m, x, y

    m, x, y = build()
    layer = dp.compile(m, targets={"xy": dp.target([x, y])})
    xy = torch.tensor([[2.0, 3.0]], dtype=f64, requires_grad=True)
    out = layer(xy=xy)
    out.cost.sum().backward()
    assert out.cost.item() == pytest.approx(32.0, abs=1e-4)
    np.testing.assert_allclose(xy.grad.numpy(), [[7.0, 14.0]], atol=1e-4)
    # independently built native problem solved by cuOpt's own modeling API
    m2, x2, y2 = build()
    m2.addConstraint(x2 == 2.0, name="fx")
    m2.addConstraint(y2 == 3.0, name="fy")
    m2.solve(SolverSettings())
    assert m2.ObjValue == pytest.approx(32.0, abs=1e-4)
    # constant separately
    m3, x3, y3 = build()
    m3.setObjective(x3 * x3 + x3 * y3 + 2 * y3 * y3, sense=MINIMIZE)
    l3 = dp.compile(m3, targets={"xy": dp.target([x3, y3])})
    assert l3(xy=torch.tensor([[2.0, 3.0]], dtype=f64)).cost.item() == pytest.approx(28.0, abs=1e-4)


@pytest.mark.parametrize("qp", [True, False])
@pytest.mark.parametrize("seed", [0, 1])
def test_packed_matches_separate_and_oracle(seed, qp):
    model, h = random_native(seed, qp=qp)
    rows = h["rows"]
    inputs = {
        "eqrhs": dp.rhs(rows["eq"]),
        "lerhs": dp.rhs(rows["le"]),
        "cost0": dp.linear_cost(h["xs"][0]),
    }
    layer = dp.compile(model, inputs=inputs, targets={"t": dp.target(h["targets"])}, chunk_size=3)
    rng = np.random.default_rng(seed)
    B = 7  # ragged final chunk (3, 3, 1)
    h["x0"]
    eq0 = np.array([r.getRHS() for r in rows["eq"]])
    le0 = np.array([r.getRHS() for r in rows["le"]])
    data = {
        "eqrhs": torch.tensor(eq0 + rng.uniform(-0.05, 0.05, (B, len(eq0)))),
        "lerhs": torch.tensor(le0 + rng.uniform(-0.05, 0.05, (B, len(le0)))),
        "cost0": torch.tensor(rng.normal(size=B)),
        "t": torch.tensor(h["t0"] + rng.uniform(-0.05, 0.05, (B, 2))),
    }
    packed = layer(**data)
    assert packed.info.chunk_sizes == (3, 3, 1)
    singles = [layer(**{k: v[i : i + 1] for k, v in data.items()}) for i in range(B)]
    np.testing.assert_allclose(
        packed.cost.detach().numpy(), [s.cost.item() for s in singles], rtol=1e-6, atol=1e-6
    )
    # independent oracle (Clarabel, CPU) on identical compiled data
    oracle_layer = dp.compile(model, inputs=inputs, targets={"t": dp.target(h["targets"])})
    use_reference(oracle_layer)
    oracle = oracle_layer(**data)
    np.testing.assert_allclose(
        packed.cost.detach().numpy(), oracle.cost.detach().numpy(), rtol=1e-6, atol=1e-6
    )
    if qp:  # unique multipliers at these smooth points
        np.testing.assert_allclose(
            packed.marginal["t"].numpy(), oracle.marginal["t"].numpy(), rtol=1e-4, atol=1e-4
        )
        # centered differences with two step sizes
        for i in (0, 6):
            for j in range(2):
                for eps in (1e-3, 1e-4):
                    e = torch.zeros(1, 2, dtype=f64)
                    e[0, j] = eps
                    one = {k: v[i : i + 1] for k, v in data.items()}
                    vp = layer(**{**one, "t": one["t"] + e}).cost.item()
                    vm = layer(**{**one, "t": one["t"] - e}).cost.item()
                    assert packed.marginal["t"][i, j].item() == pytest.approx(
                        (vp - vm) / (2 * eps), rel=1e-3, abs=1e-3
                    )
    else:
        # LP: multipliers may be non-unique; check the subgradient inequality
        for i in (0, 6):
            one = {k: v[i : i + 1] for k, v in data.items()}
            g = packed.marginal["t"][i].numpy()
            for d in (np.array([0.02, 0.0]), np.array([0.0, -0.02]), np.array([0.01, 0.01])):
                vd = layer(**{**one, "t": one["t"] + torch.tensor(d)[None]}).cost.item()
                assert vd >= packed.cost[i].item() + g @ d - 1e-5


def test_tied_optima_and_inactive_rows():
    from cuopt.linear_programming.problem import MINIMIZE, Problem

    m = Problem("tie")
    a = m.addVariable(lb=0.0, ub=10.0, name="a")
    b = m.addVariable(lb=0.0, ub=10.0, name="b")
    c = m.addVariable(lb=0.0, name="c")
    need = m.addConstraint(a + b + c >= 0.0, name="need")
    m.addConstraint(a + b <= 100.0, name="never_binding")
    m.setObjective(a + b + 3 * c, sense=MINIMIZE)  # a, b tied
    layer = dp.compile(
        m,
        inputs={"need": dp.rhs(need)},
        targets={"c": dp.target(c)},
        outputs={"ab": dp.output(a + b)},
    )
    out = layer(need=torch.tensor([4.0, 15.0], dtype=f64), c=torch.tensor([1.0, 1.0], dtype=f64))
    # a + b = need - 1 (split between tied a, b is arbitrary); cost = need - 1 + 3
    np.testing.assert_allclose(out.cost.detach().numpy(), [6.0, 17.0], atol=1e-4)
    np.testing.assert_allclose(out.marginal["c"].numpy(), [2.0, 2.0], atol=1e-4)  # 3 - 1
    np.testing.assert_allclose(out.values["ab"].numpy(), [3.0, 14.0], atol=1e-4)
    # need 30 with c = 1 requires a + b >= 29 > 20 = upper bounds: infeasible
    with pytest.raises(dp.InfeasibleError):
        layer(need=torch.tensor([30.0], dtype=f64), c=torch.tensor([1.0], dtype=f64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_placement_forward_backward():
    layer = newsvendor_layer().to("cuda")
    assert layer.device.type == "cuda"
    policy = torch.nn.Linear(3, 1).double().cuda()
    feats = torch.randn(4, 3, dtype=f64, device="cuda")
    demand = torch.tensor([3.0, 8.0, 5.0, 6.0], dtype=f64, device="cuda")
    out = layer(demand=demand, order=policy(feats).squeeze(-1).abs() + 4.0)
    assert out.cost.device.type == "cuda" and out.marginal["order"].device.type == "cuda"
    out.cost.mean().backward()
    assert policy.weight.grad is not None and torch.isfinite(policy.weight.grad).all()
    # moving back invalidates the workspace and still works
    layer.to("cpu")
    assert layer._executor is None
    out2 = layer(demand=demand.cpu(), order=torch.full((4,), 5.0, dtype=f64))
    assert out2.cost.device.type == "cpu"


def test_training_step_reduces_loss():
    torch.manual_seed(0)
    layer = newsvendor_layer()
    policy = torch.nn.Sequential(
        torch.nn.Linear(2, 16), torch.nn.SiLU(), torch.nn.Linear(16, 1), torch.nn.Softplus()
    )
    opt = torch.optim.AdamW(policy.parameters(), lr=5e-2)
    feats = torch.randn(64, 2)
    demand = (10 + 3 * feats[:, 0] + torch.randn(64)).clamp_min(0).double()
    losses = []
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        out = layer(demand=demand, order=policy(feats).squeeze(-1))
        loss = out.cost.mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_real_failures_and_recovery():
    layer = newsvendor_layer(chunk_size=4)
    # unreachable target (order >= 0 is a native bound): infeasible LP
    with pytest.raises(dp.InfeasibleError) as info:
        layer(
            demand=torch.tensor([3.0, 4.0], dtype=f64), order=torch.tensor([5.0, -1.0], dtype=f64)
        )
    assert info.value.status == "PrimalInfeasible" and info.value.chunk == (0, 2)
    diag = layer.with_options(diagnose_failures=True)
    with pytest.raises(dp.InfeasibleError) as info2:
        diag(
            demand=torch.full((6,), 3.0, dtype=f64),
            order=torch.tensor([5.0, 5.0, 5.0, -2.0, 5.0, 5.0], dtype=f64),
        )
    assert info2.value.scenarios == (3,)
    out = layer(demand=torch.tensor([3.0, 8.0], dtype=f64), order=torch.full((2,), 5.0, dtype=f64))
    np.testing.assert_allclose(out.cost.detach().numpy(), [12.0, 31.0], atol=1e-4)


def test_qp_infeasible_reports_time_limit():
    from cuopt.linear_programming.problem import MINIMIZE, Problem

    m = Problem("qpinf")
    x = m.addVariable(lb=0.0, ub=1.0, name="x")
    m.setObjective(x * x, sense=MINIMIZE)
    layer = dp.compile(m, targets={"x": dp.target(x)}, options=dp.SolverOptions(time_limit=2.0))
    with pytest.raises(dp.SolveError, match="infeasible"):
        layer(x=torch.tensor([5.0], dtype=f64))
    ok = layer(x=torch.tensor([0.5], dtype=f64))
    assert ok.cost.item() == pytest.approx(0.25, abs=1e-5)


def test_cuopt_dual_sign_convention_raw():
    """Pin the raw convention DualPolicy relies on: dual == dV/d(rhs)."""
    import scipy.sparse as sp
    from cuopt.linear_programming import DataModel, Solve, SolverSettings
    from cuopt.linear_programming.solver_settings import SolverMethod

    def solve(rhs):
        d = DataModel()
        M = sp.csr_matrix(np.array([[1.0, 1.0], [1.0, -1.0]]))
        d.set_csr_constraint_matrix(M.data, M.indices.astype(np.int32), M.indptr.astype(np.int32))
        d.set_constraint_bounds(np.array(rhs))
        d.set_row_types(np.array([b"E", b"L"], dtype="S1"))
        d.set_objective_coefficients(np.array([1.0, 2.0]))
        d.set_quadratic_objective_matrix(
            np.array([0.5, 0.5]),
            np.array([0, 1], dtype=np.int32),
            np.array([0, 1, 2], dtype=np.int32),
        )
        d.set_variable_lower_bounds(np.full(2, -np.inf))
        d.set_variable_upper_bounds(np.full(2, np.inf))
        s = SolverSettings()
        s.set_parameter("method", SolverMethod.Barrier)
        s.set_parameter("log_to_console", False)
        return Solve(d, s)

    base = solve([3.0, 0.0])
    dual = np.asarray(base.get_dual_solution())
    for i in range(2):
        e = np.zeros(2)
        e[i] = 1e-2  # V is quadratic in the rhs here, so the centered difference is exact
        fd = (
            solve(np.array([3.0, 0.0]) + e).get_primal_objective()
            - solve(np.array([3.0, 0.0]) - e).get_primal_objective()
        ) / 2e-2
        assert dual[i] == pytest.approx(fd, abs=1e-4)


def test_real_unbounded_lp_is_reported():
    from cuopt.linear_programming.problem import MINIMIZE, Problem

    m = Problem("unbounded")
    x = m.addVariable(lb=0.0, name="x")
    y = m.addVariable(lb=-INF, name="y")  # free, negative cost, no bound
    m.addConstraint(x + 0 * y <= 10.0, name="cap")
    m.setObjective(x - y, sense=MINIMIZE)
    layer = dp.compile(m, targets={"x": dp.target(x)}, options=dp.SolverOptions(time_limit=10.0))
    with pytest.raises((dp.UnboundedError, dp.SolverFailedError)) as info:
        layer(x=torch.tensor([1.0], dtype=f64))
    assert info.value.status in ("DualInfeasible", "UnboundedOrInfeasible")
    assert "unbounded" in str(info.value).lower()
