"""Exception hierarchy for DualPolicy.

Every exception raised deliberately by DualPolicy derives from
:class:`DualPolicyError`. Each concrete class also derives from the closest
built-in exception so that generic ``except ValueError`` style handlers keep
working.

==========================  ===============================================
Exception                   Raised when
==========================  ===============================================
``ModelStructureError``     The CVXPY model is outside the supported subset
                            (integer variables, parameter-dependent
                            matrices, nonlinear constraints, ...).
``InputValidationError``    Tensors passed to a layer have the wrong names,
                            shapes, dtypes, devices or non-finite values.
``SolverUnavailableError``  NVIDIA cuOpt (or its GPU runtime) cannot be
                            imported or initialised.
``InfeasibleError``         The solver proved a packed chunk infeasible.
``UnboundedError``          The solver proved a packed chunk unbounded.
``SolverFailedError``       Any other non-optimal termination (time limit,
                            numerical error, interruption, ...).
``SolverMemoryError``       The solver ran out of (device) memory.
``DualUnavailableError``    The solver returned no usable dual multipliers.
``NumericalAccuracyError``  An "optimal" solution failed DualPolicy's own
                            residual, dual-feasibility or complementarity
                            checks.
==========================  ===============================================
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = [
    "DualPolicyError",
    "DualUnavailableError",
    "InfeasibleError",
    "InputValidationError",
    "ModelStructureError",
    "NumericalAccuracyError",
    "SolveError",
    "SolverFailedError",
    "SolverMemoryError",
    "SolverUnavailableError",
    "UnboundedError",
]


class DualPolicyError(Exception):
    """Base class of every exception raised deliberately by DualPolicy."""


class ModelStructureError(DualPolicyError, ValueError):
    """The optimization model is outside the supported LP/convex-QP subset."""


class InputValidationError(DualPolicyError, ValueError):
    """Tensors passed to a :class:`~dualpolicy.ValueLayer` are invalid."""


class SolverUnavailableError(DualPolicyError, ImportError):
    """NVIDIA cuOpt or its CUDA runtime is not usable in this environment."""


class SolveError(DualPolicyError, RuntimeError):
    """Base class for failures of a packed solve.

    Attributes
    ----------
    status:
        Solver termination status string, when one was reported.
    chunk:
        ``(start, stop)`` half-open range of batch indices covered by the
        failing packed solve. The failure is established for the *chunk*;
        individual scenarios are only named in ``scenarios`` when the optional
        diagnostic bisection isolated them.
    scenarios:
        Original batch indices established as failing on their own, or
        ``None`` when they were not isolated.
    """

    def __init__(
        self,
        message: str,
        *,
        status: str | None = None,
        chunk: tuple[int, int] | None = None,
        scenarios: Sequence[int] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.chunk = chunk
        self.scenarios = None if scenarios is None else tuple(int(i) for i in scenarios)


class InfeasibleError(SolveError):
    """The solver reported a packed chunk as (primal) infeasible."""


class UnboundedError(SolveError):
    """The solver reported a packed chunk as unbounded (dual infeasible)."""


class SolverFailedError(SolveError):
    """Non-optimal termination other than infeasible/unbounded."""


class SolverMemoryError(SolveError, MemoryError):
    """The solver ran out of memory. Reduce ``chunk_size``."""


class DualUnavailableError(SolveError):
    """Dual multipliers are missing, mis-sized or non-finite."""


class NumericalAccuracyError(SolveError):
    """A solution reported as optimal failed DualPolicy's numerical checks."""
