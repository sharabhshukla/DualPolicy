"""Synthetic canonical models built without cuOpt (CPU suite)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from dualpolicy._model import CompiledModel, FieldSpec
from dualpolicy.layer import ValueLayer


def newsvendor_model() -> CompiledModel:
    """x = [order, surplus, shortage]; order + shortage - surplus = demand;
    target row order = u; all >= 0; cost 2 order + surplus + 7 shortage."""
    inf = np.inf
    return CompiledModel.build(
        P=sp.csr_matrix((3, 3)),
        A=sp.csr_matrix(np.array([[1.0, -1.0, 1.0], [1.0, 0.0, 0.0]])),
        G=sp.csr_matrix((0, 3)),
        lb=np.zeros(3),
        ub=np.full(3, inf),
        q0=np.array([2.0, 1.0, 7.0]),
        Qw=sp.csr_matrix((3, 1)),
        k0=0.0,
        kw=np.zeros(1),
        b0=np.zeros(2),
        Bw=sp.csr_matrix(np.array([[1.0], [0.0]])),
        D=sp.csr_matrix(np.array([[0.0], [1.0]])),
        h0=np.zeros(0),
        Hw=sp.csr_matrix((0, 1)),
        O=sp.csr_matrix(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        o0=np.zeros(2),
        inputs=(FieldSpec("demand", (), 0),),
        targets=(FieldSpec("order", (), 0),),
        outputs=(FieldSpec("surplus", (), 0), FieldSpec("shortage", (), 1)),
    )


def random_qp_model(
    seed: int,
    n: int = 6,
    m_eq_t: int = 2,
    m_in: int = 4,
    p: int = 3,
    lp: bool = False,
    n_targets: int = 2,
):
    """Random strictly convex QP (or LP with box bounds) with a non-diagonal
    Hessian, negative/zero/repeated coefficients, offsets, and targets on
    affine expressions. Always feasible for targets near 0 and |w| <= 1."""
    rng = np.random.default_rng(seed)
    if lp:
        P = sp.csr_matrix((n, n))
    else:
        L = rng.normal(size=(n, n))
        P = sp.csr_matrix(L @ L.T + 0.5 * np.eye(n))
    A_t = rng.normal(size=(m_eq_t, n))
    A_t[0, 0] = 0.0
    A_t[1 % m_eq_t, :] *= 3.0  # scaled row
    D_rows = rng.normal(size=(n_targets, n))
    D_rows[:, 1] = 0.0
    A = np.vstack([A_t, D_rows])
    m_eq = A.shape[0]
    G = rng.normal(size=(m_in, n))
    G[0, :] = G[1, :]  # repeated coefficients
    x0 = rng.normal(size=n) * 0.1
    b0 = A @ x0
    b0[m_eq_t:] = 0.0  # target rows: A x = u - const -> b0 = -const
    x0 = x0 + 0.5  # nonzero so target constants are nonzero
    b0[:m_eq_t] = A_t @ x0
    const = -(D_rows @ x0)  # target u = 0 is reachable at x0
    b0[m_eq_t:] = -const
    h0 = G @ x0 + 1.0 + rng.uniform(size=m_in)
    Bw = sp.csr_matrix(np.vstack([rng.normal(size=(m_eq_t, p)) * 0.1, np.zeros((n_targets, p))]))
    Hw = sp.csr_matrix(rng.normal(size=(m_in, p)) * 0.1)
    Qw = sp.csr_matrix(rng.normal(size=(n, p)))
    D = np.zeros((m_eq, n_targets))
    D[m_eq_t:, :] = np.eye(n_targets)
    lb = np.full(n, -np.inf)
    ub = np.full(n, np.inf)
    if lp:
        lb[:] = x0 - 5.0
        ub[:] = x0 + 5.0
    else:
        lb[2] = x0[2] - 3.0
        ub[3] = x0[3] + 4.0
    return (
        CompiledModel.build(
            P=P,
            A=sp.csr_matrix(A),
            G=sp.csr_matrix(G),
            lb=lb,
            ub=ub,
            q0=rng.normal(size=n),
            Qw=Qw,
            k0=1.5,
            kw=rng.normal(size=p),
            b0=b0,
            Bw=Bw,
            D=sp.csr_matrix(D),
            h0=h0,
            Hw=Hw,
            O=sp.csr_matrix(np.eye(n)),
            o0=np.zeros(n),
            inputs=(FieldSpec("w", (p,), 0),),
            targets=(FieldSpec("u", (n_targets,), 0),),
            outputs=(FieldSpec("x", (n,), 0),),
        ),
        const,
        x0,
    )


def layer_for(model: CompiledModel, **opts) -> ValueLayer:
    from _reference import use_reference

    from dualpolicy import SolverOptions

    layer = ValueLayer(model, options=SolverOptions(**opts))
    use_reference(layer)
    return layer
