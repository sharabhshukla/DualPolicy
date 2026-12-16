"""DualPolicy: differentiable optimal-value layers for PyTorch on NVIDIA cuOpt.

Define a parametric LP or convex QP once with cuOpt's native Python modeling
API, bind exogenous data and policy targets to it, and train any PyTorch
policy on the realized optimal cost of many independent scenarios::

    import dualpolicy as dp
    layer = dp.compile(model, inputs={"demand": dp.rhs(balance)},
                       targets={"order": dp.target(order)})
    out = layer(demand=demand_batch, order=policy(features).squeeze(-1))
    out.cost.mean().backward()

Only first derivatives of the optimal cost with respect to declared targets
are provided. See README.md for the exact mathematical scope.

Importing this package does not import cuOpt or initialise CUDA; cuOpt is
loaded on the first solve.
"""

from __future__ import annotations

from ._compile import compile
from ._version import __version__
from .bindings import Binding, Output, Target, affine, linear_cost, output, rhs, target
from .errors import (
    DualPolicyError,
    DualUnavailableError,
    InfeasibleError,
    InputValidationError,
    ModelStructureError,
    NumericalAccuracyError,
    SolveError,
    SolverFailedError,
    SolverMemoryError,
    SolverUnavailableError,
    UnboundedError,
)
from .layer import ValueLayer
from .types import Evaluation, SolveInfo, SolverOptions

__all__ = [
    "Binding",
    "DualPolicyError",
    "DualUnavailableError",
    "Evaluation",
    "InfeasibleError",
    "InputValidationError",
    "ModelStructureError",
    "NumericalAccuracyError",
    "Output",
    "SolveError",
    "SolveInfo",
    "SolverFailedError",
    "SolverMemoryError",
    "SolverOptions",
    "SolverUnavailableError",
    "Target",
    "UnboundedError",
    "ValueLayer",
    "__version__",
    "affine",
    "compile",
    "linear_cost",
    "output",
    "rhs",
    "target",
]
