"""Compilation of native cuOpt templates (modeling API only; numbers checked
with the test-only reference executor). Marked ``native``: skipped when the
cuOpt Python package is not importable."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
from _reference import use_reference

import dualpolicy as dp

pytestmark = pytest.mark.native
f64 = torch.float64
INF = math.inf


@pytest.fixture
def P():
    from cuopt.linear_programming.problem import MAXIMIZE, MINIMIZE, Problem

    return Problem, MINIMIZE, MAXIMIZE


def ref(layer):
    use_reference(layer)
    return layer


def newsvendor(P):
    Problem, MIN, _ = P
    m = Problem("newsvendor")
    q = m.addVariable(lb=0.0, name="order")
    s = m.addVariable(lb=0.0, name="surplus")
    u = m.addVariable(lb=0.0, name="shortage")
    bal = m.addConstraint(q + u - s == 0.0, name="demand_balance")
    m.setObjective(2 * q + s + 7 * u, sense=MIN)
    return m, q, s, u, bal


def test_newsvendor_native(P):
    m, q, _s, u, bal = newsvendor(P)
    layer = ref(
        dp.compile(
            m,
            inputs={"demand": dp.rhs(bal)},
            targets={"order": dp.target(q)},
            outputs={"short": dp.output(u)},
            chunk_size=64,
        )
    )
    qt = torch.tensor(5.0, dtype=f64, requires_grad=True)
    out = layer(demand=torch.tensor([3.0, 8.0], dtype=f64), order=qt.expand(2))
    (out.cost * out.cost.new_tensor([0.25, 0.75])).sum().backward()
    np.testing.assert_allclose(out.cost.detach().numpy(), [12, 31], atol=1e-6)
    np.testing.assert_allclose(out.marginal["order"].numpy(), [3, -5], atol=1e-6)
    np.testing.assert_allclose(out.values["short"].numpy(), [0, 3], atol=1e-6)
    assert qt.grad.item() == pytest.approx(-3.0, abs=1e-6)
    assert layer.options.chunk_size == 64


def test_template_not_mutated(P):
    m, q, _s, _u, bal = newsvendor(P)
    before = (
        copy.deepcopy(m._stale),
        m.model,
        m.constraint_csr_matrix,
        bal.RHS,
        q.Obj,
        len(m.getConstraints()),
        len(m.getVariables()),
    )
    dp.compile(m, inputs={"demand": dp.rhs(bal)}, targets={"order": dp.target(2 * q + 7)})
    after = (
        m._stale,
        m.model,
        m.constraint_csr_matrix,
        bal.RHS,
        q.Obj,
        len(m.getConstraints()),
        len(m.getVariables()),
    )
    assert before == after


def test_affine_target_constant_and_scale(P):
    """min x² s.t. 2x + 7 = u at u = 13: x = 3, V = 9, dV/du = 3."""
    Problem, MIN, _ = P
    m = Problem("affine")
    x = m.addVariable(lb=-INF, name="x")
    m.setObjective(x * x, sense=MIN)
    layer = ref(dp.compile(m, targets={"u": dp.target(2 * x + 7)}, outputs={"x": dp.output(x)}))
    out = layer(u=torch.tensor([13.0], dtype=f64))
    assert out.values["x"].item() == pytest.approx(3.0, abs=1e-6)
    assert out.cost.item() == pytest.approx(9.0, abs=1e-6)
    assert out.marginal["u"].item() == pytest.approx(3.0, abs=1e-6)


def test_quadratic_convention(P):
    """min x² + xy + 2y² + 4, targets x=2, y=3: V = 32, grad = [7, 14]."""
    Problem, MIN, _ = P
    m = Problem("qp")
    x = m.addVariable(lb=-INF, name="x")
    y = m.addVariable(lb=-INF, name="y")
    m.setObjective(x * x + x * y + 2 * y * y + 4, sense=MIN)
    layer = dp.compile(m, targets={"xy": dp.target([x, y])})
    np.testing.assert_allclose(layer._model.P.toarray(), [[2.0, 1.0], [1.0, 4.0]])
    assert layer._model.k0 == 4.0
    ref(layer)
    out = layer(xy=torch.tensor([[2.0, 3.0]], dtype=f64))
    assert out.cost.item() == pytest.approx(32.0, abs=1e-6)
    np.testing.assert_allclose(out.marginal["xy"].numpy(), [[7.0, 14.0]], atol=1e-6)
    # constant checked separately: same model without the constant
    m2 = Problem("qp0")
    x2 = m2.addVariable(lb=-INF, name="x")
    y2 = m2.addVariable(lb=-INF, name="y")
    m2.setObjective(x2 * x2 + x2 * y2 + 2 * y2 * y2, sense=MIN)
    l2 = ref(dp.compile(m2, targets={"xy": dp.target([x2, y2])}))
    assert l2(xy=torch.tensor([[2.0, 3.0]], dtype=f64)).cost.item() == pytest.approx(28.0, abs=1e-6)


def test_ge_rows_bounds_reordered_and_rhs_binding(P):
    """Same problem declared in two orders gives the same values/gradients."""
    Problem, MIN, _ = P

    def build(order):
        m = Problem("lp")
        vs = {}
        for name in order:
            vs[name] = m.addVariable(lb=0.0, ub=10.0, name=name)
        a, b = vs["a"], vs["b"]
        rows = {}
        for r in order if order[0] == "a" else order[::-1]:
            if r == "a":
                rows["need"] = m.addConstraint(a + b >= 0.0, name="need")
            else:
                rows["cap"] = m.addConstraint(a - 2 * b <= 0.0, name="cap")
        m.setObjective(3 * a + b * b, sense=MIN)
        return m, a, b, rows

    results = []
    for order in (["a", "b"], ["b", "a"]):
        m, a, _b, rows = build(order)
        layer = ref(
            dp.compile(
                m,
                inputs={"need": dp.rhs(rows["need"]), "cap": dp.rhs(rows["cap"])},
                targets={"a": dp.target(a)},
            )
        )
        out = layer(
            need=torch.tensor([4.0, 1.0], dtype=f64),
            cap=torch.tensor([1.0, 1.0], dtype=f64),
            a=torch.tensor([1.0, 2.0], dtype=f64),
        )
        results.append((out.cost.detach().numpy(), out.marginal["a"].numpy()))
    np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-7)
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-6)
    # analytic: need a + b >= 4 with a=1 -> b = 3: cost 3 + 9 = 12; dV/da = 3 - 2b = -3
    assert results[0][0][0] == pytest.approx(12.0, abs=1e-6)
    assert results[0][1][0] == pytest.approx(-3.0, abs=1e-5)
    # second scenario a=2, need 1: b >= 0, cap: 2 - 2b <= 1 -> b >= .5: cost 6 + .25
    assert results[0][0][1] == pytest.approx(6.25, abs=1e-6)


def test_linear_cost_zero_placeholder_and_preserved_terms(P):
    Problem, MIN, _ = P
    m = Problem("lc")
    x = m.addVariable(lb=-INF, name="x")
    y = m.addVariable(lb=-INF, name="y")
    m.addConstraint(x + y == 1.0, name="sum")
    m.setObjective(x * x + y * y + 5 * y + 2, sense=MIN)  # x has no linear term (placeholder 0)
    layer = ref(dp.compile(m, inputs={"cx": dp.linear_cost(x)}, targets={"y": dp.target(y)}))
    # y = 0.25 -> x = 0.75; V = .5625 + .0625 + 1.25 + 2 + cx * .75
    out = layer(cx=torch.tensor([0.0, 4.0], dtype=f64), y=torch.full((2,), 0.25, dtype=f64))
    np.testing.assert_allclose(out.cost.detach().numpy(), [3.875, 3.875 + 3.0], atol=1e-6)
    # dV/dy = 2y + 5 - (2x + cx)
    np.testing.assert_allclose(out.marginal["y"].numpy(), [0.5 + 5 - 1.5, 0.5 + 5 - 5.5], atol=1e-6)


def test_affine_repeated_and_scaled_price_and_accumulate(P):
    Problem, MIN, _ = P
    m = Problem("price")
    a = m.addVariable(lb=0.0, name="a")
    b = m.addVariable(lb=0.0, name="b")
    r = m.addConstraint(a + b >= 0.0, name="need")
    m.setObjective(0 * a + 0 * b, sense=MIN)
    price = dp.affine(cost=[(a, 0, 1.0), (b, 0, 2.0)])
    layer = ref(
        dp.compile(m, inputs={"price": price, "need": dp.rhs(r)}, targets={"a": dp.target(a)})
    )
    out = layer(
        price=torch.tensor([10.0], dtype=f64),
        need=torch.tensor([3.0], dtype=f64),
        a=torch.tensor([1.0], dtype=f64),
    )
    # a = 1, b = 2: 10 + 2*10*2 = 50
    assert out.cost.item() == pytest.approx(50.0, abs=1e-6)
    assert out.marginal["a"].item() == pytest.approx(10.0 - 20.0, abs=1e-6)
    # conflicting assignments rejected; explicit accumulate sums
    with pytest.raises(dp.ModelStructureError, match="accumulate=True"):
        dp.compile(
            m,
            inputs={"p1": dp.linear_cost(a), "p2": dp.linear_cost(a)},
            targets={"b": dp.target(b)},
        )
    layer2 = ref(
        dp.compile(
            m,
            inputs={
                "p1": dp.linear_cost(a, accumulate=True),
                "p2": dp.affine(cost=[(a, 0, 0.5)], accumulate=True),
                "need": dp.rhs(r),
            },
            targets={"b": dp.target(b)},
        )
    )
    o2 = layer2(
        p1=torch.tensor([2.0], dtype=f64),
        p2=torch.tensor([4.0], dtype=f64),
        need=torch.tensor([3.0], dtype=f64),
        b=torch.tensor([1.0], dtype=f64),
    )
    assert o2.cost.item() == pytest.approx((2.0 + 0.5 * 4.0) * 2.0, abs=1e-6)
    with pytest.raises(ValueError, match="twice"):
        dp.affine(cost=[(a, 0, 1.0), (a, 0, 2.0)])
    off = ref(
        dp.compile(
            m,
            inputs={"fee": dp.affine(offset=[(0, 3.0)]), "need": dp.rhs(r)},
            targets={"a": dp.target(a)},
        )
    )
    o3 = off(
        fee=torch.tensor([2.0], dtype=f64),
        need=torch.tensor([1.0], dtype=f64),
        a=torch.tensor([1.0], dtype=f64),
    )
    assert o3.cost.item() == pytest.approx(6.0, abs=1e-6)


def test_vector_bindings_and_length_one_vector(P):
    Problem, MIN, _ = P
    m = Problem("vec")
    xs = [m.addVariable(lb=0.0, name=f"x{i}") for i in range(3)]
    rows = [m.addConstraint(xs[i] >= 0.0, name=f"r{i}") for i in range(3)]
    m.setObjective(xs[0] + 2 * xs[1] + 3 * xs[2], sense=MIN)
    layer = ref(dp.compile(m, inputs={"floor": dp.rhs(rows)}, targets={"x0": dp.target([xs[0]])}))
    assert layer.field_shapes["x0"] == (1,)
    assert layer.field_shapes["floor"] == (3,)
    out = layer(
        floor=torch.tensor([[1.0, 2.0, 3.0]], dtype=f64), x0=torch.tensor([[1.5]], dtype=f64)
    )
    assert out.cost.item() == pytest.approx(1.5 + 4 + 9, abs=1e-6)
    assert out.marginal["x0"].shape == (1, 1)
    with pytest.raises(dp.InputValidationError):
        layer(floor=torch.tensor([[1.0, 2.0, 3.0]], dtype=f64), x0=torch.tensor([1.5], dtype=f64))


def test_flatten_unflatten_time_series(P):
    """[B, T, d] fields: flatten in PyTorch, bind rows in C order."""
    Problem, MIN, _ = P
    T, d = 3, 2
    m = Problem("ts")
    x = [[m.addVariable(lb=0.0, name=f"x_{t}_{k}") for k in range(d)] for t in range(T)]
    rows = [
        [m.addConstraint(x[t][k] >= 0.0, name=f"need_{t}_{k}") for k in range(d)] for t in range(T)
    ]
    m.setObjective(sum(((t + 1) * x[t][k] for t in range(T) for k in range(d)), 0.0), sense=MIN)
    flat_rows = [rows[t][k] for t in range(T) for k in range(d)]  # C order
    layer = ref(
        dp.compile(
            m,
            inputs={"need": dp.rhs(flat_rows)},
            targets={"x00": dp.target(x[0][0])},
            outputs={"x": dp.output([x[t][k] for t in range(T) for k in range(d)])},
        )
    )
    need = torch.arange(2 * T * d, dtype=f64).reshape(2, T, d) + 1.0
    out = layer(need=need.reshape(2, T * d), x00=need[:, 0, 0])
    xs = out.values["x"].reshape(2, T, d)  # unflatten
    torch.testing.assert_close(xs, need)


@pytest.mark.parametrize(
    "build, match",
    [
        ("mip", "integer"),
        ("max", "minimization"),
        ("nonconvex", "not convex"),
        ("qcons", "quadratic"),
        ("foreign_var", "foreign handle"),
        ("foreign_row", "foreign handle"),
        ("dup_target", "same expression"),
        ("scaled_dup_target", "same expression"),
        ("const_target", "constant"),
        ("quad_target", "affine"),
        ("name_clash", "unique"),
        ("bad_name", "identifier"),
        ("no_target", "At least one target"),
        ("raw_handle", "dp.rhs"),
        ("not_problem", "native cuOpt Problem"),
        ("bad_bounds", "lower bound"),
    ],
)
def test_compile_rejections(P, build, match):
    _Problem, MIN, MAX = P
    from cuopt.linear_programming.problem import INTEGER

    m, q, s, _u, bal = newsvendor(P)
    _other, oq, _, _, obal = newsvendor(P)
    kw = {"inputs": {"demand": dp.rhs(bal)}, "targets": {"order": dp.target(q)}}
    if build == "mip":
        m.addVariable(lb=0, ub=3, vtype=INTEGER, name="n")
    elif build == "max":
        m.setObjective(2 * q, sense=MAX)
    elif build == "nonconvex":
        m.setObjective(q * q - s * s, sense=MIN)
    elif build == "qcons":
        m.addConstraint(q * q + s * s <= 4.0, name="disk")
    elif build == "foreign_var":
        kw["targets"] = {"order": dp.target(oq)}
    elif build == "foreign_row":
        kw["inputs"] = {"demand": dp.rhs(obal)}
    elif build == "dup_target":
        kw["targets"] = {"order": dp.target(q), "again": dp.target(q)}
    elif build == "scaled_dup_target":
        kw["targets"] = {"order": dp.target(q), "again": dp.target(2 * q + 1)}
    elif build == "const_target":
        kw["targets"] = {"order": dp.target(3.0)}
    elif build == "quad_target":
        kw["targets"] = {"order": dp.target(q * q)}
    elif build == "name_clash":
        kw["targets"] = {"demand": dp.target(q)}
    elif build == "bad_name":
        kw["targets"] = {"order-1": dp.target(q)}
    elif build == "no_target":
        kw["targets"] = {}
    elif build == "raw_handle":
        kw["inputs"] = {"demand": bal}
    elif build == "not_problem":
        m = object()
    elif build == "bad_bounds":
        m.addVariable(lb=2.0, ub=1.0, name="bad")
    with pytest.raises((dp.ModelStructureError, TypeError), match=match):
        dp.compile(m, **kw)


def test_dense_hessian_cross_terms_eigen_check(P):
    Problem, MIN, _ = P
    m = Problem("dense")
    xs = [m.addVariable(lb=-INF, name=f"x{i}") for i in range(4)]
    # (x0+x1+x2+x3)^2 is rank-one PSD and not diagonally dominant -> eigen check
    e = xs[0] + xs[1] + xs[2] + xs[3]
    m.setObjective(e * e + 0.1 * xs[0] * xs[0] - 1.9 * xs[0] * xs[1], sense=MIN)
    with pytest.raises(dp.ModelStructureError, match="not convex"):
        dp.compile(m, targets={"x": dp.target(xs[0])})
    m.setObjective(e * e + xs[0] * xs[1], sense=MIN)  # adds an indefinite part: λ = -1
    with pytest.raises(dp.ModelStructureError, match="not convex"):
        dp.compile(m, targets={"x": dp.target(xs[0])})
    m.setObjective(e * e + xs[0] * xs[0] + xs[0] * xs[1] + xs[1] * xs[1], sense=MIN)
    dp.compile(m, targets={"x": dp.target(xs[0])})  # PSD with cross terms: accepted
