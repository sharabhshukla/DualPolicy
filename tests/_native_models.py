"""Random native cuOpt templates for GPU tests (test-only)."""

from __future__ import annotations

import math

import numpy as np


def random_native(
    seed: int,
    n: int = 6,
    m_eq: int = 2,
    m_le: int = 2,
    m_ge: int = 2,
    qp: bool = True,
    n_targets: int = 2,
):
    """Feasible-by-construction LP/QP template with mixed row senses, bounds,
    non-diagonal Hessian, objective constant and affine targets with constants.

    Returns (model, handles) where handles has rows/vars/targets for binding.
    """
    from cuopt.linear_programming.problem import (
        MINIMIZE,
        LinearExpression,
        Problem,
        QuadraticExpression,
    )

    rng = np.random.default_rng(seed)
    m = Problem(f"rand{seed}")
    x0 = rng.normal(size=n) * 0.3 + 0.5
    lb = np.where(rng.uniform(size=n) < 0.5, x0 - 2.0, -math.inf)
    ub = np.where(rng.uniform(size=n) < 0.5, x0 + 2.0, math.inf)
    if not qp:
        lb, ub = x0 - 3.0, x0 + 3.0
    xs = [m.addVariable(lb=float(lb[j]), ub=float(ub[j]), name=f"x{j}") for j in range(n)]

    def lin(coefs, const=0.0):
        return LinearExpression(xs, [float(c) for c in coefs], float(const))

    rows = {"eq": [], "le": [], "ge": []}
    for i in range(m_eq):
        a = rng.normal(size=n)
        a[i] = 0.0
        rows["eq"].append(m.addConstraint(lin(a) == float(a @ x0), name=f"eq{i}"))
    for i in range(m_le):
        a = rng.normal(size=n)
        rows["le"].append(m.addConstraint(lin(a) <= float(a @ x0 + 1.0), name=f"le{i}"))
    for i in range(m_ge):
        a = rng.normal(size=n)
        rows["ge"].append(m.addConstraint(lin(a) >= float(a @ x0 - 1.0), name=f"ge{i}"))
    c = rng.normal(size=n)
    if qp:
        L = rng.normal(size=(n, n))
        Q = 0.5 * (L @ L.T + 0.5 * np.eye(n))  # cuOpt convention: xᵀQx
        obj = QuadraticExpression(
            qmatrix=Q, qvars=xs, vars=xs, coefficients=list(map(float, c)), constant=1.25
        )
    else:
        obj = lin(c, 1.25)
    m.setObjective(obj, sense=MINIMIZE)
    targets = []
    for k in range(n_targets):
        a = np.zeros(n)
        a[k] = 1.0 + k
        a[(k + 3) % n] = -0.5
        targets.append(lin(a, 0.7 * (k + 1)))
    t_at_x0 = np.array(
        [
            float(
                np.dot(
                    [1.0 + k if j == k else (-0.5 if j == (k + 3) % n else 0.0) for j in range(n)],
                    x0,
                )
                + 0.7 * (k + 1)
            )
            for k in range(n_targets)
        ]
    )
    return m, {"xs": xs, "rows": rows, "targets": targets, "t0": t_at_x0, "x0": x0}
