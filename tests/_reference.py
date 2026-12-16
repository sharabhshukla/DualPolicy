"""Test-only independent reference executor (Clarabel interior point).

Lives outside the installed package. Used only as an explicit oracle or as a
test double in the CPU suite; it is never evidence of cuOpt behaviour.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from dualpolicy._engine import INFEASIBLE, OPTIMAL, UNBOUNDED, PackedSolution


class ReferenceExecutor:
    name = "clarabel-reference"
    version = "test"
    method = "interior-point"

    def __init__(self) -> None:
        import clarabel

        self._clarabel = clarabel
        self.calls = 0

    def solve(self, packed, q, b, h, offset, options):
        self.calls += 1
        x, y, z, status, obj = solve_reference(
            packed.P, packed.M, packed.K * packed.m_eq, q, b, h, packed.lb, packed.ub
        )
        if status != OPTIMAL:
            return PackedSolution(status, status)
        return PackedSolution(
            OPTIMAL, "Solved", x=x, y=y, z=z, objective=obj + offset, solve_seconds=None
        )


def solve_reference(P, M, n_eq, q, b, h, lb, ub, tol=1e-10):
    """min 0.5xᵀPx + qᵀx  s.t. M[:n_eq] x = b, M[n_eq:] x <= h, lb <= x <= ub.

    Returns x, y, z (DualPolicy convention: L = f + yᵀ(Ax-b) + zᵀ(Gx-h)),
    status, objective (without offset).
    """
    import clarabel

    n = P.shape[0]
    A = sp.csc_matrix(M[:n_eq])
    G = sp.csc_matrix(M[n_eq:])
    I = sp.identity(n, format="csc")
    has_lb, has_ub = np.isfinite(lb), np.isfinite(ub)
    rows = [A, G, -I[has_lb], I[has_ub]]
    rhs = [b, h, -lb[has_lb], ub[has_ub]]
    Aall = sp.vstack(rows, format="csc")
    ball = np.concatenate(rhs)
    cones = []
    if A.shape[0]:
        cones.append(clarabel.ZeroConeT(A.shape[0]))
    n_nonneg = G.shape[0] + int(has_lb.sum()) + int(has_ub.sum())
    if n_nonneg:
        cones.append(clarabel.NonnegativeConeT(n_nonneg))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = tol
    settings.tol_gap_rel = tol
    settings.tol_feas = tol
    settings.tol_ktratio = 1e-8
    Pu = sp.triu(sp.csc_matrix(P), format="csc")
    solver = clarabel.DefaultSolver(Pu, np.asarray(q, float), Aall, ball, cones, settings)
    sol = solver.solve()
    st = str(sol.status)
    if "PrimalInfeasible" in st:
        return None, None, None, INFEASIBLE, None
    if "DualInfeasible" in st:
        return None, None, None, UNBOUNDED, None
    if "Solved" not in st:
        return None, None, None, "failed", None
    x = np.asarray(sol.x)
    zall = np.asarray(sol.z)
    y = zall[: A.shape[0]]
    z = zall[A.shape[0] : A.shape[0] + G.shape[0]]
    obj = 0.5 * x @ (P @ x) + q @ x
    return x, y, z, OPTIMAL, float(obj)


def use_reference(layer):
    """Install the reference executor on a layer (test-only)."""
    ex = ReferenceExecutor()
    layer._executor = ex
    return ex
