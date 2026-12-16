"""Production executor: direct calls to NVIDIA cuOpt's local Python solver API.

Interface used (verified on cuOpt 26.10.1, ``cuopt-cu13``):
``cuopt.linear_programming.DataModel`` (CSR constraint matrix, ``E``/``L``
row types with right-hand sides, variable bounds, linear objective, objective
offset, quadratic objective) and ``cuopt.linear_programming.Solve`` with a
``SolverSettings`` requesting the **barrier** method (the only cuOpt method
that supports quadratic objectives; used for LPs as well so that LP and QP
share one dual convention). Crossover is off. The deprecated ``BatchSolve``
is never used.

Sequence reuse (opt-in, ``SolverOptions.sequence_reuse``): one ``DataModel``
per chunk size is kept with ``sequence_solve`` enabled; later calls with the
same chunk size call ``DataModel.update_linear_objective`` and
``DataModel.update_rhs`` and solve again, so barrier can skip ordering and
symbolic factorization. The objective offset is not an updatable field, so in
this mode the solver sees offset 0 and DualPolicy adds the summed offsets back.
Verified on 26.10.1 against fresh solves (primal, objective and duals agree to
~1e-12; tests/gpu/test_sequence_reuse.py).

Data residency: all problem data is assembled on the host (NumPy/SciPy) and
handed to cuOpt, which copies it to the GPU internally. Solutions are
returned to the host. No GPU residency or zero-copy is claimed.

Conventions established on hardware (see tests/gpu/test_cuopt_conventions.py):

* cuOpt minimizes ``xᵀ Q x + cᵀ x + offset`` (no 1/2 factor), so
  ``Q = P / 2`` for DualPolicy's ``0.5 xᵀ P x``.
* ``Solution.get_dual_solution()`` returns row multipliers equal to the
  derivative of the optimal value with respect to the row right-hand side.
  DualPolicy's Lagrangian ``L = f + yᵀ(Ax − b) + zᵀ(Gx − h)`` therefore uses
  ``y = −dual[eq rows]`` and ``z = −dual[≤ rows]`` (``z ≥ 0``).
"""

from __future__ import annotations

import warnings
from collections import OrderedDict
from typing import Any

import numpy as np

from ._engine import (
    INFEASIBLE,
    INFEASIBLE_OR_UNBOUNDED,
    OPTIMAL,
    OUT_OF_MEMORY,
    UNBOUNDED,
    PackedSolution,
)
from ._packing import PackedStructure
from .errors import SolverUnavailableError
from .types import SolverOptions

INSTALL_HINT = (
    "Install NVIDIA cuOpt for your CUDA version, e.g. "
    "'pip install \"dualpolicy[cu13]\" --extra-index-url https://pypi.nvidia.com', and check the "
    "environment with 'dualpolicy-doctor'. DualPolicy has no CPU fallback solver."
)

_STATUS_MAP = {
    "Optimal": OPTIMAL,
    "PrimalInfeasible": INFEASIBLE,
    "DualInfeasible": UNBOUNDED,
    "UnboundedOrInfeasible": INFEASIBLE_OR_UNBOUNDED,
}


def _load() -> dict[str, Any]:
    try:
        import cuopt
        from cuopt.linear_programming import DataModel, Solve, SolverSettings
        from cuopt.linear_programming.solver.solver_parameters import (
            CUOPT_CROSSOVER,
            CUOPT_LOG_TO_CONSOLE,
            CUOPT_METHOD,
            CUOPT_TIME_LIMIT,
        )

        try:
            from cuopt.linear_programming.solver.solver_parameters import CUOPT_SEQUENCE_SOLVE
        except ImportError:  # cuOpt < 26.10
            CUOPT_SEQUENCE_SOLVE = None
        from cuopt.linear_programming.solver_settings import SolverMethod
    except ImportError as exc:
        raise SolverUnavailableError(
            f"NVIDIA cuOpt could not be imported ({exc}). {INSTALL_HINT}"
        ) from exc
    except Exception as exc:  # CUDA runtime/driver discovery failures surface here
        raise SolverUnavailableError(
            f"NVIDIA cuOpt failed to initialise ({type(exc).__name__}: {exc}). {INSTALL_HINT}"
        ) from exc
    return {
        "version": str(getattr(cuopt, "__version__", "unknown")),
        "DataModel": DataModel,
        "Solve": Solve,
        "SolverSettings": SolverSettings,
        "Barrier": SolverMethod.Barrier,
        "p": {
            "method": CUOPT_METHOD,
            "crossover": CUOPT_CROSSOVER,
            "log": CUOPT_LOG_TO_CONSOLE,
            "time": CUOPT_TIME_LIMIT,
            "sequence": CUOPT_SEQUENCE_SOLVE,
        },
        "can_reuse": CUOPT_SEQUENCE_SOLVE is not None
        and hasattr(DataModel, "update_rhs")
        and hasattr(DataModel, "update_linear_objective"),
    }


class CuOptExecutor:
    """Solve one packed chunk with a fresh cuOpt barrier solve."""

    name = "cuopt"
    method = "barrier"

    def __init__(self) -> None:
        self._api = _load()
        self.version: str = self._api["version"]
        # chunk size -> (packed structure identity, settings key, DataModel)
        self._workspaces: OrderedDict[int, tuple[int, tuple[Any, ...], Any]] = OrderedDict()

    def clear_workspaces(self) -> None:
        self._workspaces.clear()

    def discard_workspace(self, K: int) -> None:
        self._workspaces.pop(K, None)

    def _settings(self, options: SolverOptions, sequence: bool = False) -> Any:
        api = self._api
        p = api["p"]
        s = api["SolverSettings"]()
        s.set_parameter(p["method"], api["Barrier"])
        s.set_parameter(p["crossover"], False)
        s.set_parameter(p["log"], bool(options.log_to_console))
        if options.time_limit is not None:
            s.set_parameter(p["time"], float(options.time_limit))
        if sequence:
            s.set_parameter(p["sequence"], True)
        return s

    def build_data_model(
        self, packed: PackedStructure, q: np.ndarray, b: np.ndarray, h: np.ndarray, offset: float
    ) -> Any:
        dm = self._api["DataModel"]()
        M = packed.M
        dm.set_csr_constraint_matrix(M.data, M.indices, M.indptr)
        dm.set_constraint_bounds(np.concatenate([b, h]).astype(np.float64, copy=False))
        dm.set_row_types(packed.row_types)
        dm.set_objective_coefficients(np.ascontiguousarray(q, dtype=np.float64))
        dm.set_objective_offset(float(offset))
        if packed.P.nnz:
            Pm = packed.P
            dm.set_quadratic_objective_matrix(0.5 * Pm.data, Pm.indices, Pm.indptr)
        dm.set_variable_lower_bounds(packed.lb)
        dm.set_variable_upper_bounds(packed.ub)
        return dm

    def _workspace_for(
        self, packed: PackedStructure, q: np.ndarray, rhs: np.ndarray, options: SolverOptions
    ) -> tuple[Any, str]:
        """Return (DataModel, mode) for a sequence-reuse solve."""
        key = (options.time_limit, options.log_to_console)
        hit = self._workspaces.get(packed.K)
        if hit is not None and hit[0] == id(packed) and hit[1] == key:
            dm = hit[2]
            try:
                dm.update_linear_objective(np.ascontiguousarray(q, dtype=np.float64))
                dm.update_rhs(np.ascontiguousarray(rhs, dtype=np.float64))
            except Exception as exc:  # update refused: fresh solve, record why
                self._workspaces.pop(packed.K, None)
                reason = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:160]
                return self._fresh_dm(packed, q, rhs), f"fresh (reuse disabled: {reason})"
            self._workspaces.move_to_end(packed.K)
            return dm, "sequence-update"
        dm = self._fresh_dm(packed, q, rhs)
        self._workspaces[packed.K] = (id(packed), key, dm)
        while len(self._workspaces) > options.max_cached_chunk_sizes:
            self._workspaces.popitem(last=False)
        return dm, "sequence-first"

    def _fresh_dm(self, packed: PackedStructure, q: np.ndarray, rhs: np.ndarray) -> Any:
        n_eq = packed.K * packed.m_eq
        return self.build_data_model(packed, q, rhs[:n_eq], rhs[n_eq:], 0.0)

    def solve(
        self,
        packed: PackedStructure,
        q: np.ndarray,
        b: np.ndarray,
        h: np.ndarray,
        offset: float,
        options: SolverOptions,
    ) -> PackedSolution:
        reuse = bool(options.sequence_reuse)
        mode = "fresh"
        if reuse and not self._api["can_reuse"]:
            reuse = False
            mode = "fresh (reuse disabled: installed cuOpt has no sequence-solve API)"
        if reuse:
            dm, mode = self._workspace_for(packed, q, np.concatenate([b, h]), options)
            solver_offset = 0.0
            settings = self._settings(options, sequence=True)
        else:
            dm = self.build_data_model(packed, q, b, h, offset)
            solver_offset = offset
            settings = self._settings(options)
        sol = self._run(dm, settings, packed, mode)
        if sol.status != OPTIMAL:
            self._workspaces.pop(packed.K, None)  # never reuse after a failure
        elif sol.objective is not None:
            sol.objective += offset - solver_offset
        return sol

    def _run(self, dm: Any, settings: Any, packed: PackedStructure, mode: str) -> PackedSolution:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                sol = self._api["Solve"](dm, settings)
        except MemoryError as exc:
            return PackedSolution(OUT_OF_MEMORY, "OutOfMemory", message=str(exc), workspace=mode)
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            if "out of memory" in text.lower() or "outofmemory" in text.lower():
                return PackedSolution(OUT_OF_MEMORY, "OutOfMemory", message=text, workspace=mode)
            if any(k in text.lower() for k in ("cuda", "driver", "no device", "libcu")):
                raise SolverUnavailableError(
                    f"NVIDIA cuOpt could not run a solve ({text}). {INSTALL_HINT}"
                ) from exc
            return PackedSolution("error", "Exception", message=text, workspace=mode)
        reason = str(sol.get_termination_reason())
        err = sol.get_error_status()
        err_name = getattr(err, "name", str(err))
        if err_name not in ("Success", "0"):
            msg = str(sol.get_error_message())
            st = OUT_OF_MEMORY if "Memory" in err_name else "error"
            return PackedSolution(st, f"{reason}/{err_name}", message=msg, workspace=mode)
        status = _STATUS_MAP.get(reason, "failed")
        if status != OPTIMAL:
            message = ""
            if reason == "TimeLimit" and packed.P.nnz:
                message = (
                    "cuOpt's barrier method does not certify infeasibility or unboundedness of "
                    "quadratic programs; hitting the time limit on a QP frequently means a "
                    "scenario is infeasible (e.g. an unreachable target) or unbounded"
                )
            return PackedSolution(status, reason, message=message, workspace=mode)
        x = np.array(sol.get_primal_solution(), dtype=np.float64, copy=True)
        dual = sol.get_dual_solution()
        n_eq = packed.K * packed.m_eq
        n_rows = n_eq + packed.K * packed.m_in
        if dual is None:
            y = z = None
        else:
            d = np.array(dual, dtype=np.float64, copy=True)
            if d.shape != (n_rows,):
                y = z = None
            else:
                y = -d[:n_eq]
                z = -d[n_eq:]
        try:
            obj = float(sol.get_primal_objective())
        except Exception:
            obj = None
        try:
            reported = float(sol.get_solve_time())
        except Exception:
            reported = None
        return PackedSolution(
            OPTIMAL, reason, x=x, y=y, z=z, objective=obj, solve_seconds=reported, workspace=mode
        )
