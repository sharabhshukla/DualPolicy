"""Public result and option types."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

__all__ = ["Evaluation", "SolveInfo", "SolverOptions"]


@dataclass(frozen=True)
class SolverOptions:
    """Options controlling the cuOpt solve and DualPolicy's acceptance checks.

    Parameters
    ----------
    chunk_size:
        Maximum number of scenarios packed into one block-diagonal cuOpt
        solve. ``None`` packs the whole batch into one solve. Smaller values
        bound peak host and device memory; the final chunk may be smaller
        (ragged chunks are handled exactly; no sample is dropped, duplicated
        or reweighted).
    feasibility_tolerance:
        Acceptance threshold for DualPolicy's own scaled primal checks
        (equality residual and inequality violation, per scenario). See
        ``docs/numerics.md`` for the exact scaling.
    optimality_tolerance:
        Acceptance threshold for DualPolicy's own scaled dual checks
        (stationarity, dual feasibility, complementarity, and agreement of the
        reconstructed objective with the solver-reported packed objective).
        cuOpt 26.10's barrier method stops at fixed internal relative
        tolerances of 1e-8 for the *packed* problem (its public tolerance
        parameters configure PDLP, not barrier), so DualPolicy does not offer
        a solver-tolerance knob; see docs/numerics.md.
    time_limit:
        Wall-clock limit in seconds for *each* packed solve (``None``: no
        limit). A finite default is deliberate: on cuOpt 26.10 the barrier
        method does not detect infeasible or unbounded *QPs*; it runs until
        the time limit, which DualPolicy then reports as a failure that may be
        caused by infeasibility.
    diagnose_failures:
        When a packed solve fails, bisect the chunk with additional cuOpt
        solves to isolate the failing scenario indices. Off by default
        because it can cost up to ``O(K log K)`` extra solves.
    log_to_console:
        Forward cuOpt's own solver log to stdout.
    max_cached_chunk_sizes:
        Number of distinct packed chunk sizes whose block-diagonal structure
        (and, with ``sequence_reuse``, cuOpt workspace) is cached
        (least-recently-used eviction).
    sequence_reuse:
        Opt-in. Keep one cuOpt ``DataModel`` per chunk size with
        ``sequence_solve`` enabled and, on later calls with the same chunk
        size, update only its linear objective and right-hand sides so cuOpt's
        barrier reuses its ordering and symbolic factorization (cuOpt >=
        26.10). The quadratic term, matrix, row senses and bounds never change
        for a compiled layer, so every DualPolicy update is a legal update. A
        workspace is discarded after any non-optimal solve, on device moves
        and on cache eviction; if cuOpt refuses an update DualPolicy runs a
        fresh solve and records why in ``SolveInfo.workspace_modes``.
    """

    chunk_size: int | None = None
    feasibility_tolerance: float = 1e-6
    optimality_tolerance: float = 1e-6
    time_limit: float | None = 120.0
    diagnose_failures: bool = False
    log_to_console: bool = False
    max_cached_chunk_sizes: int = 4
    sequence_reuse: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size is not None and (
            isinstance(self.chunk_size, bool)
            or not isinstance(self.chunk_size, int)
            or self.chunk_size < 1
        ):
            raise ValueError(f"chunk_size must be a positive int or None, got {self.chunk_size!r}")
        for name in ("feasibility_tolerance", "optimality_tolerance"):
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and 0 < v < 1):
                raise ValueError(f"{name} must be a finite float in (0, 1), got {v!r}")
        if self.time_limit is not None and not (
            isinstance(self.time_limit, (int, float)) and self.time_limit > 0
        ):
            raise ValueError(f"time_limit must be positive or None, got {self.time_limit!r}")
        if not isinstance(self.max_cached_chunk_sizes, int) or self.max_cached_chunk_sizes < 1:
            raise ValueError("max_cached_chunk_sizes must be a positive int")


@dataclass(frozen=True)
class SolveInfo:
    """Immutable diagnostics for one forward call.

    Every numeric field is *measured* by DualPolicy from the returned primal
    and dual vectors, except the ``solver_*`` fields, which are copied from
    the solver. Fields that could not be measured are ``None``. Statuses are
    reported per packed solve (``chunk_statuses``); DualPolicy never invents
    per-scenario solver statuses.
    """

    solver: str
    """Solver name and version, e.g. ``"cuopt 26.10.1"``."""
    method: str
    """Continuous algorithm requested from the solver."""
    batch_size: int
    chunk_sizes: tuple[int, ...]
    """Scenario count of each packed solve, in batch order."""
    solve_count: int
    """Number of solver invocations (excluding diagnostic bisection)."""
    chunk_statuses: tuple[str, ...]
    """Termination status of each packed solve, as reported by the solver."""
    max_primal_residual: float
    """Max over scenarios of the scaled equality residual."""
    max_inequality_violation: float
    """Max over scenarios of the scaled inequality-row or variable-bound violation."""
    max_stationarity_residual: float
    """Max over scenarios of the scaled Lagrangian-gradient residual."""
    max_complementarity: float
    """Max over scenarios of the scaled complementarity gap ``zᵀ(h - Gx)``."""
    min_inequality_multiplier: float | None
    """Smallest inequality multiplier ``z`` (``None`` if no inequalities)."""
    max_objective_mismatch: float
    """Max over chunks of the scaled gap between the solver-reported packed
    objective and the sum of reconstructed scenario values."""
    assemble_seconds: float
    """Host time spent building scenario data and packed vectors."""
    solve_seconds: float
    """Wall time spent inside the solver call(s), including host staging."""
    extract_seconds: float
    """Host time spent on value/sensitivity extraction and checks."""
    solver_reported_seconds: float | None = None
    """Sum of the solver's self-reported solve times, if available."""
    workspace_modes: tuple[str, ...] = ()
    """Per packed solve: ``"fresh"``, ``"sequence-first"`` (workspace created),
    ``"sequence-update"`` (objective/rhs updated on an existing workspace) or
    ``"fresh (reuse disabled: <reason>)"``. Whether cuOpt actually reused its
    factorization is reported only in cuOpt's own log."""


@dataclass(frozen=True)
class Evaluation:
    """Result of :meth:`ValueLayer.forward`.

    Attributes
    ----------
    cost:
        Differentiable ``float64`` tensor of shape ``[B]`` on the caller's
        device: the unweighted optimal objective of each scenario, including
        constant offsets and declared penalty terms. Backpropagating through
        it yields ``dL/du = dL/dV * dV/du`` for every target tensor ``u``.
    marginal:
        Read-only mapping from target name to a detached ``float64`` tensor
        with the same shape as the supplied target tensor: the change in
        optimal cost per unit increase of that target component (unweighted).
    values:
        Read-only mapping from each declared output name to the detached
        value of that affine expression at the returned optimal solution.
        When the optimal solution is not unique this is *one* optimal
        solution, not a canonical one.
    info:
        :class:`SolveInfo` diagnostics.
    """

    cost: torch.Tensor
    marginal: Mapping[str, torch.Tensor]
    values: Mapping[str, torch.Tensor] = field(default_factory=dict)
    info: SolveInfo | None = None
