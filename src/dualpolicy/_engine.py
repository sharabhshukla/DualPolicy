"""Chunked evaluation, numerical acceptance checks and sensitivity extraction.

This module is solver independent. It talks to an *executor* object with a
single ``solve`` method (see :class:`Executor`). The production executor is
:class:`dualpolicy._cuopt.CuOptExecutor`; tests may substitute an
independent reference executor explicitly, but the package contains none.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ._model import CompiledModel
from ._packing import PackedCache, PackedStructure
from .errors import (
    DualUnavailableError,
    InfeasibleError,
    NumericalAccuracyError,
    SolveError,
    SolverFailedError,
    SolverMemoryError,
    UnboundedError,
)
from .types import SolveInfo, SolverOptions

# Statuses an executor may report. Only "optimal" is accepted.
OPTIMAL = "optimal"
INFEASIBLE = "infeasible"
UNBOUNDED = "unbounded"
INFEASIBLE_OR_UNBOUNDED = "infeasible_or_unbounded"
OUT_OF_MEMORY = "out_of_memory"


@dataclass
class PackedSolution:
    """Executor output in DualPolicy's sign convention.

    ``y`` (equality multipliers) and ``z`` (inequality multipliers, ``z ≥ 0``)
    satisfy ``P x + q + Aᵀ y + Gᵀ z = 0`` at an optimum, i.e. the Lagrangian
    ``L = f + yᵀ(Ax − b) + zᵀ(Gx − h)``. ``objective`` is the solver-reported
    packed objective *including* the summed constant offsets.
    """

    status: str
    solver_status: str
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    z: np.ndarray | None = None
    objective: float | None = None
    solve_seconds: float | None = None
    message: str = ""
    workspace: str = "fresh"


class Executor(Protocol):
    name: str
    version: str
    method: str

    def solve(
        self,
        packed: PackedStructure,
        q: np.ndarray,
        b: np.ndarray,
        h: np.ndarray,
        offset: float,
        options: SolverOptions,
    ) -> PackedSolution: ...


@dataclass
class ChunkResult:
    values: np.ndarray  # (K,)
    sensitivity: np.ndarray  # (K, n_u)
    X: np.ndarray  # (K, n)
    status: str
    primal_res: float
    ineq_viol: float
    stationarity: float
    complementarity: float
    min_z: float | None
    objective_mismatch: float
    solver_seconds: float | None
    workspace: str = "fresh"


_REMEDY = {
    INFEASIBLE: (
        "Check that every target value is reachable for every scenario (targets are hard "
        "equality constraints). To soften a target, add a free slack variable s "
        "(lb=-inf), add 'rho / 2 * s * s' to the objective and bind dp.target(x + s). "
        "Physical constraints are never softened automatically."
    ),
    UNBOUNDED: (
        "The objective can decrease without bound for some scenario: add explicit affine "
        "bounds (e.g. 'x >= 0', 'x <= cap') on every variable with a negative cost direction."
    ),
    INFEASIBLE_OR_UNBOUNDED: (
        "The solver could not distinguish infeasibility from unboundedness. Check target "
        "reachability and that the objective is bounded below on the feasible set."
    ),
    OUT_OF_MEMORY: "Reduce chunk_size (SolverOptions(chunk_size=...)) to lower peak memory.",
}


def _raise_for_status(
    sol: PackedSolution, chunk: tuple[int, int], scenarios: list[int] | None
) -> None:
    where = f"packed solve of scenarios [{chunk[0]}, {chunk[1]})"
    if scenarios:
        where += f"; diagnostic bisection isolated original batch indices {scenarios}"
    elif scenarios is not None:
        where += "; diagnostic bisection could not isolate individual scenarios"
    msg = f"{where}: solver status {sol.solver_status!r}."
    if sol.message:
        msg += f" Solver message: {sol.message}."
    remedy = _REMEDY.get(sol.status)
    if remedy:
        msg += " " + remedy
    kw = {"status": sol.solver_status, "chunk": chunk, "scenarios": scenarios or None}
    if sol.status == INFEASIBLE:
        raise InfeasibleError(msg, **kw)  # type: ignore[arg-type]
    if sol.status == UNBOUNDED:
        raise UnboundedError(msg, **kw)  # type: ignore[arg-type]
    if sol.status == OUT_OF_MEMORY:
        raise SolverMemoryError(msg, **kw)  # type: ignore[arg-type]
    raise SolverFailedError(
        msg + " No gradients are returned for a failed solve. Consider a larger "
        "time_limit, rescaling the model, or SolverOptions(diagnose_failures=True).",
        **kw,  # type: ignore[arg-type]
    )


def _rowmax(a: np.ndarray) -> np.ndarray:
    if a.shape[1] == 0:
        return np.zeros(a.shape[0])
    return np.max(np.abs(a), axis=1)


def check_and_extract(
    model: CompiledModel,
    sol: PackedSolution,
    K: int,
    q: np.ndarray,
    k: np.ndarray,
    b: np.ndarray,
    h: np.ndarray,
    options: SolverOptions,
    chunk: tuple[int, int],
) -> ChunkResult:
    """Validate an *optimal* packed solution and extract values/sensitivities."""
    n, m_eq, m_in = model.n, model.m_eq, model.m_in
    status = sol.solver_status
    kw = {"status": status, "chunk": chunk}
    where = f"packed solve of scenarios [{chunk[0]}, {chunk[1]})"

    if sol.x is None or np.shape(sol.x) != (K * n,) or not np.all(np.isfinite(sol.x)):
        raise NumericalAccuracyError(
            f"{where}: solver reported {status!r} but the primal solution is missing, mis-sized "
            f"(expected {K * n}) or non-finite.",
            **kw,  # type: ignore[arg-type]
        )
    for name, vec, m in (("equality", sol.y, m_eq), ("inequality", sol.z, m_in)):
        if vec is None or np.shape(vec) != (K * m,) or not np.all(np.isfinite(vec)):
            got = None if vec is None else np.shape(vec)
            raise DualUnavailableError(
                f"{where}: {name} dual multipliers are missing, mis-sized or non-finite "
                f"(expected shape ({K * m},), got {got}). Gradients require dual values; "
                f"DualPolicy never substitutes zeros.",
                **kw,  # type: ignore[arg-type]
            )
    assert sol.y is not None and sol.z is not None
    X = sol.x.reshape(K, n)
    Y = sol.y.reshape(K, m_eq)
    Z = sol.z.reshape(K, m_in)

    PX = (model.P @ X.T).T
    values = 0.5 * np.einsum("ij,ij->i", X, PX) + np.einsum("ij,ij->i", q, X) + k

    AX = (model.A @ X.T).T
    eq_res = _rowmax(AX - b) / (1.0 + np.maximum(_rowmax(b), _rowmax(AX)))
    GX = (model.G @ X.T).T
    slack = h - GX
    if m_in:
        viol = np.max(np.maximum(-slack, 0.0), axis=1) / (1.0 + np.maximum(_rowmax(h), _rowmax(GX)))
    else:
        viol = np.zeros(K)
    # variable bounds (fixed): primal violation
    lb, ub = model.lb[None, :], model.ub[None, :]
    has_lb = np.isfinite(model.lb)
    has_ub = np.isfinite(model.ub)
    if has_lb.any() or has_ub.any():
        lo_v = np.where(
            has_lb[None, :], (lb - X) / (1.0 + np.abs(np.where(has_lb, model.lb, 0.0))), 0.0
        )
        up_v = np.where(
            has_ub[None, :], (X - ub) / (1.0 + np.abs(np.where(has_ub, model.ub, 0.0))), 0.0
        )
        viol = np.maximum(viol, np.maximum(np.max(lo_v, axis=1), np.max(up_v, axis=1)))
        viol = np.maximum(viol, 0.0)

    # Lagrangian gradient = bound multiplier (reduced cost) r. It may be
    # positive only at a finite lower bound and negative only at a finite
    # upper bound; elsewhere it must vanish (stationarity).
    AtY = (model.A.T @ Y.T).T
    GtZ = (model.G.T @ Z.T).T
    r = PX + q + AtY + GtZ
    scale = 1.0 + np.max(np.stack([_rowmax(PX), _rowmax(q), _rowmax(AtY), _rowmax(GtZ)]), axis=0)
    r_pos = np.maximum(r, 0.0)
    r_neg = np.maximum(-r, 0.0)
    unexplained = np.where(has_lb[None, :], 0.0, r_pos) + np.where(has_ub[None, :], 0.0, r_neg)
    stat = _rowmax(unexplained) / scale
    comp_bounds = np.sum(
        np.where(has_lb[None, :], r_pos * np.abs(X - np.where(has_lb, model.lb, 0.0)[None, :]), 0.0)
        + np.where(
            has_ub[None, :], r_neg * np.abs(np.where(has_ub, model.ub, 0.0)[None, :] - X), 0.0
        ),
        axis=1,
    )
    # Relative complementarity, normalized like a relative duality gap: by the
    # magnitude of the primal objective and of every dual-objective term.
    dual_terms = np.sum(np.abs(Y * b), axis=1) + np.sum(
        np.where(has_lb[None, :], r_pos * np.abs(np.where(has_lb, model.lb, 0.0))[None, :], 0.0)
        + np.where(has_ub[None, :], r_neg * np.abs(np.where(has_ub, model.ub, 0.0))[None, :], 0.0),
        axis=1,
    )
    if m_in:
        dual_terms = dual_terms + np.sum(np.abs(Z * h), axis=1)
    # cuOpt's barrier certifies complementarity for the *packed* problem
    # (relative to the summed objective terms of all K scenarios), so one
    # scenario is normalized by the larger of its own scale and the chunk
    # average. Smaller chunks therefore give tighter per-scenario accuracy.
    own_scale = 1.0 + np.abs(values) + dual_terms
    gap_scale = np.maximum(own_scale, float(np.mean(own_scale)))
    if m_in:
        comp = (np.sum(np.abs(Z * slack), axis=1) + comp_bounds) / gap_scale
        zscale = 1.0 + _rowmax(Z)
        dual_infeas = np.max(np.maximum(-Z, 0.0), axis=1) / zscale
        min_z = float(np.min(Z))
    else:
        comp = comp_bounds / gap_scale
        dual_infeas = np.zeros(K)
        min_z = None

    total = float(np.sum(values))
    if sol.objective is None or not np.isfinite(sol.objective):
        mismatch = float("nan")
    else:
        mismatch = abs(total - float(sol.objective)) / (1.0 + abs(total))

    ftol, otol = options.feasibility_tolerance, options.optimality_tolerance
    checks = [
        ("scaled equality residual", eq_res, ftol),
        ("scaled inequality or variable-bound violation", viol, ftol),
        (
            "scaled stationarity residual (Lagrangian gradient not explained by an active bound)",
            stat,
            otol,
        ),
        ("scaled dual infeasibility (negative inequality multiplier)", dual_infeas, otol),
        ("scaled complementarity gap", comp, otol),
    ]
    for label, arr, tol in checks:
        bad = np.flatnonzero(~(arr <= tol))
        if bad.size:
            worst = float(np.nanmax(arr)) if np.any(np.isfinite(arr)) else float("nan")
            raise NumericalAccuracyError(
                f"{where}: solver reported {status!r} but {label} = {worst:.3e} exceeds the "
                f"threshold {tol:.1e} for {bad.size} of {K} scenarios (chunk-local positions "
                f"{bad[:10].tolist()}{'…' if bad.size > 10 else ''}). Rescale the "
                f"model so data are O(1), reduce chunk_size (barrier accuracy is certified for "
                f"the packed sum), or loosen the acceptance threshold only if the residual is "
                f"understood.",
                **kw,  # type: ignore[arg-type]
            )
    if not (mismatch <= otol):
        raise NumericalAccuracyError(
            f"{where}: the solver-reported packed objective {sol.objective!r} differs from the "
            f"sum of reconstructed scenario values {total!r} (scaled gap {mismatch:.3e} > "
            f"{otol:.1e}). This indicates an objective-convention or offset mismatch.",
            **kw,  # type: ignore[arg-type]
        )

    sensitivity = -(model.D.T @ Y.T).T if model.n_targets else np.zeros((K, 0))
    return ChunkResult(
        values=values,
        sensitivity=np.ascontiguousarray(sensitivity),
        X=X.copy(),
        status=status,
        primal_res=float(np.max(eq_res)) if K else 0.0,
        ineq_viol=float(np.max(viol)) if K else 0.0,
        stationarity=float(np.max(stat)) if K else 0.0,
        complementarity=float(np.max(comp)) if K else 0.0,
        min_z=min_z,
        objective_mismatch=mismatch,
        solver_seconds=sol.solve_seconds,
        workspace=sol.workspace,
    )


def _solve_slice(
    model: CompiledModel,
    executor: Executor,
    cache: PackedCache,
    options: SolverOptions,
    q: np.ndarray,
    k: np.ndarray,
    b: np.ndarray,
    h: np.ndarray,
) -> PackedSolution:
    K = q.shape[0]
    packed = cache.get(K)
    try:
        return executor.solve(
            packed, q.reshape(-1), b.reshape(-1), h.reshape(-1), float(np.sum(k)), options
        )
    except MemoryError as exc:
        return PackedSolution(OUT_OF_MEMORY, "out_of_memory", message=str(exc))


def _bisect(
    model: CompiledModel,
    executor: Executor,
    cache: PackedCache,
    options: SolverOptions,
    data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    start: int,
    stop: int,
    out: list[int],
) -> None:
    """Record original indices of single scenarios that fail on their own.

    Only halves that fail are split further, so a single bad scenario in a
    chunk of K costs about 2·log2(K) extra solves.
    """
    q, k, b, h = data
    mid = (start + stop) // 2
    for lo, hi in ((start, mid), (mid, stop)):
        if hi <= lo:
            continue
        sol = _solve_slice(model, executor, cache, options, q[lo:hi], k[lo:hi], b[lo:hi], h[lo:hi])
        if sol.status != OPTIMAL:
            if hi - lo == 1:
                out.append(lo)
            else:
                _bisect(model, executor, cache, options, data, lo, hi, out)


def evaluate(
    model: CompiledModel,
    executor: Executor,
    cache: PackedCache,
    options: SolverOptions,
    W: np.ndarray,
    U: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, SolveInfo]:
    """Solve all scenarios; return ``values (B,)``, ``sens (B, n_u)``, ``X (B, n)``, info."""
    B = W.shape[0]
    t0 = time.perf_counter()
    q, k, b, h = model.scenario_data(W, U)
    assemble = time.perf_counter() - t0
    chunk = options.chunk_size or B
    bounds = [(s, min(s + chunk, B)) for s in range(0, B, chunk)]

    values = np.empty(B)
    sens = np.empty((B, model.n_targets))
    X = np.empty((B, model.n))
    results: list[ChunkResult] = []
    solve_t = 0.0
    extract_t = 0.0
    for lo, hi in bounds:
        t1 = time.perf_counter()
        packed = cache.get(hi - lo)
        t2 = time.perf_counter()
        assemble += t2 - t1
        try:
            sol = executor.solve(
                packed,
                q[lo:hi].reshape(-1),
                b[lo:hi].reshape(-1),
                h[lo:hi].reshape(-1),
                float(np.sum(k[lo:hi])),
                options,
            )
        except MemoryError as exc:
            sol = PackedSolution(OUT_OF_MEMORY, "out_of_memory", message=str(exc))
        t3 = time.perf_counter()
        solve_t += t3 - t2
        if sol.status != OPTIMAL:
            isolated: list[int] | None = None
            if options.diagnose_failures and hi - lo > 1:
                isolated = []
                _bisect(model, executor, cache, options, (q, k, b, h), lo, hi, isolated)
            elif options.diagnose_failures:
                isolated = [lo]
            _raise_for_status(sol, (lo, hi), isolated)
        try:
            res = check_and_extract(
                model, sol, hi - lo, q[lo:hi], k[lo:hi], b[lo:hi], h[lo:hi], options, (lo, hi)
            )
        except SolveError:
            discard = getattr(executor, "discard_workspace", None)
            if discard is not None:
                discard(hi - lo)  # never reuse a workspace that produced a rejected result
            raise
        values[lo:hi] = res.values
        sens[lo:hi] = res.sensitivity
        X[lo:hi] = res.X
        results.append(res)
        extract_t += time.perf_counter() - t3

    reported = [r.solver_seconds for r in results]
    min_zs = [r.min_z for r in results if r.min_z is not None]
    info = SolveInfo(
        solver=f"{executor.name} {executor.version}",
        method=executor.method,
        batch_size=B,
        chunk_sizes=tuple(hi - lo for lo, hi in bounds),
        solve_count=len(bounds),
        chunk_statuses=tuple(r.status for r in results),
        max_primal_residual=max(r.primal_res for r in results),
        max_inequality_violation=max(r.ineq_viol for r in results),
        max_stationarity_residual=max(r.stationarity for r in results),
        max_complementarity=max(r.complementarity for r in results),
        min_inequality_multiplier=min(min_zs) if min_zs else None,
        max_objective_mismatch=max(r.objective_mismatch for r in results),
        assemble_seconds=assemble,
        solve_seconds=solve_t,
        extract_seconds=extract_t,
        solver_reported_seconds=(
            float(sum(s for s in reported if s is not None))
            if all(s is not None for s in reported)
            else None
        ),
        workspace_modes=tuple(r.workspace for r in results),
    )
    return values, sens, X, info


__all__ = ["Executor", "PackedSolution", "SolveError", "evaluate"]
