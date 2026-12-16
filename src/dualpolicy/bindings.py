"""Thin bindings from named tensor fields to a native NVIDIA cuOpt model.

A *binding* says how one named field (a scalar ``[B]`` or an ordered vector
``[B, n]`` tensor) enters the per-scenario optimization problem. Bindings are
plain descriptions; nothing touches the cuOpt model until
:func:`dualpolicy.compile`, which verifies that every handle belongs to the
model being compiled (by object identity and original row/column index, never
by display name).

Input bindings (exogenous data, no gradient):

* :func:`rhs` - replace constraint right-hand sides.
* :func:`linear_cost` - replace linear objective coefficients.
* :func:`affine` - general sparse affine map from a field into right-hand
  sides, linear costs and the objective constant (scaled or repeated
  assignments, e.g. one price used in several cost coefficients).

Target bindings (policy outputs, differentiable):

* :func:`target` - a hard equality ``expr == value`` added to DualPolicy's
  internal copy of the model.

Outputs (detached values reported at the optimum):

* :func:`output` - an affine expression evaluated at the returned solution.

Replacement semantics
---------------------
A right-hand side or linear cost bound by a field *replaces* the template
value: the template number is a placeholder and is never added to the field.
Unbound rows and coefficients, the quadratic term, variable bounds and row
senses are preserved exactly. The objective constant is the one exception: an
``offset`` term in :func:`affine` is *added* to the template constant.

Each right-hand side or cost coefficient may be bound by at most one field,
unless every binding touching it is created with ``accumulate=True``; then the
coefficient equals the explicit sum of all contributions. Within one
:func:`affine` binding, repeating the same ``(handle, component)`` pair is
rejected as contradictory.

``rhs`` follows cuOpt's normalized row form. ``model.addConstraint(x + 3 <=
cap)`` is stored as ``x <= cap - 3``; binding ``dp.rhs(row)`` then supplies the
whole normalized right-hand side (``row.getRHS()``), so the bound value is the
limit on ``x``. Keep constants on the right-hand side when a row will be bound.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = ["Binding", "Output", "Target", "affine", "linear_cost", "output", "rhs", "target"]


@dataclass(frozen=True)
class _Term:
    kind: str  # "rhs" | "cost" | "offset"
    handle: Any  # cuOpt Constraint, Variable, or None for "offset"
    component: int
    coefficient: float


@dataclass(frozen=True, eq=False)
class Binding:
    """Exogenous input binding produced by :func:`rhs`, :func:`linear_cost` or
    :func:`affine`. Use those helpers instead of constructing it directly."""

    shape: tuple[int, ...]
    terms: tuple[_Term, ...]
    accumulate: bool = False
    description: str = ""

    @property
    def size(self) -> int:
        return self.shape[0] if self.shape else 1

    def __repr__(self) -> str:
        return f"Binding({self.description or 'affine'}, shape={self.shape})"


@dataclass(frozen=True, eq=False)
class Target:
    """Policy target produced by :func:`target`."""

    shape: tuple[int, ...]
    expressions: tuple[Any, ...]

    def __repr__(self) -> str:
        return f"Target(shape={self.shape})"


@dataclass(frozen=True, eq=False)
class Output:
    """Reported affine expression produced by :func:`output`."""

    shape: tuple[int, ...]
    expressions: tuple[Any, ...]

    def __repr__(self) -> str:
        return f"Output(shape={self.shape})"


def _as_items(obj: Any, what: str) -> tuple[tuple[int, ...], list[Any]]:
    """Scalar handle -> shape (); list/tuple -> shape (n,). Strings rejected."""
    if isinstance(obj, (list, tuple)):
        items = list(obj)
        if not items:
            raise ValueError(f"{what}: an empty list cannot be bound; pass at least one item.")
        return (len(items),), items
    if isinstance(obj, (str, bytes)) or obj is None:
        raise TypeError(
            f"{what}: expected a native cuOpt handle or a list of handles, got {obj!r}. "
            f"Bind by handle (the object returned by addConstraint/addVariable), not by name."
        )
    return (), [obj]


def rhs(rows: Any, *, accumulate: bool = False) -> Binding:
    """Bind a scalar field to one row's right-hand side, or an ordered vector
    field to the right-hand sides of a list of rows.

    ``dp.rhs(row)`` -> field shape ``[B]``; ``dp.rhs([r0, r1])`` -> ``[B, 2]``
    where component ``i`` replaces the right-hand side of ``rows[i]``.
    The row's sense (``<=``, ``>=``, ``==``) is preserved.
    """
    shape, items = _as_items(rows, "dp.rhs")
    terms = tuple(_Term("rhs", h, i, 1.0) for i, h in enumerate(items))
    return Binding(shape, terms, accumulate, "rhs")


def linear_cost(variables: Any, *, accumulate: bool = False) -> Binding:
    """Bind a scalar field to one variable's linear objective coefficient, or an
    ordered vector field to the coefficients of a list of variables.

    The quadratic objective term, all other linear coefficients and the
    objective constant are preserved. A zero placeholder coefficient in the
    template is fine.
    """
    shape, items = _as_items(variables, "dp.linear_cost")
    terms = tuple(_Term("cost", h, i, 1.0) for i, h in enumerate(items))
    return Binding(shape, terms, accumulate, "linear_cost")


def _component(c: Any, shape: tuple[int, ...], what: str) -> int:
    if isinstance(c, bool) or not isinstance(c, int):
        raise TypeError(f"{what}: component index must be an int, got {c!r}")
    size = shape[0] if shape else 1
    if not 0 <= c < size:
        raise ValueError(f"{what}: component {c} out of range for field shape {list(shape)}")
    return c


def _coef(v: Any, what: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise TypeError(f"{what}: coefficient must be a real number, got {v!r}") from None
    if f != f or f in (float("inf"), float("-inf")):
        raise ValueError(f"{what}: coefficient must be finite, got {v!r}")
    return f


def affine(
    shape: int | tuple[int, ...] | None = None,
    *,
    rhs: Iterable[tuple[Any, int, float]] = (),
    cost: Iterable[tuple[Any, int, float]] = (),
    offset: Iterable[tuple[int, float]] = (),
    accumulate: bool = False,
) -> Binding:
    """General sparse affine input binding.

    Parameters
    ----------
    shape:
        ``None`` or ``()`` for a scalar field ``[B]``; ``n`` or ``(n,)`` for a
        vector field ``[B, n]``.
    rhs:
        Triples ``(row, component, coefficient)``: the right-hand side of
        ``row`` becomes ``Σ coefficient * field[component]`` over its triples.
    cost:
        Triples ``(variable, component, coefficient)`` for linear objective
        coefficients, with the same replacement rule.
    offset:
        Pairs ``(component, coefficient)`` *added* to the objective constant.
    accumulate:
        Allow other ``accumulate=True`` bindings to contribute to the same
        right-hand sides / coefficients (the result is their explicit sum).

    Example: one scalar ``price`` multiplies two purchase variables, and the
    hourly cost is quoted per MWh while the decision is in kWh::

        dp.affine(cost=[(buy_a, 0, 1e-3), (buy_b, 0, 1e-3)])
    """
    if shape is None or shape == ():
        shp: tuple[int, ...] = ()
    elif isinstance(shape, int) and not isinstance(shape, bool):
        shp = (shape,)
    elif isinstance(shape, tuple) and len(shape) == 1 and isinstance(shape[0], int):
        shp = (shape[0],)
    else:
        raise ValueError(
            f"dp.affine: shape must be None, (), n or (n,), got {shape!r}. Matrix-shaped fields "
            f"are flattened by the caller; see docs/shapes.md."
        )
    if shp and shp[0] < 1:
        raise ValueError("dp.affine: vector length must be positive")
    terms: list[_Term] = []
    seen: set[tuple[str, int, int]] = set()
    for kind, triples in (("rhs", rhs), ("cost", cost)):
        for t in triples:
            if not (isinstance(t, (tuple, list)) and len(t) == 3):
                raise TypeError(
                    f"dp.affine({kind}=...): expected (handle, component, coefficient), got {t!r}"
                )
            h, c, v = t
            comp = _component(c, shp, f"dp.affine({kind}=...)")
            key = (kind, id(h), comp)
            if key in seen:
                raise ValueError(
                    f"dp.affine: ({kind}, component {comp}) is assigned twice to the same handle; "
                    f"combine the coefficients into one term."
                )
            seen.add(key)
            terms.append(_Term(kind, h, comp, _coef(v, f"dp.affine({kind}=...)")))
    for pair in offset:
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
            raise TypeError(
                f"dp.affine(offset=...): expected (component, coefficient), got {pair!r}"
            )
        c, v = pair
        comp = _component(c, shp, "dp.affine(offset=...)")
        key = ("offset", 0, comp)
        if key in seen:
            raise ValueError(f"dp.affine: offset component {comp} assigned twice")
        seen.add(key)
        terms.append(_Term("offset", None, comp, _coef(v, "dp.affine(offset=...)")))
    if not terms:
        raise ValueError("dp.affine: at least one rhs, cost or offset term is required")
    return Binding(shp, tuple(terms), accumulate, "affine")


def target(expressions: Any) -> Target:
    """Bind a policy target to a variable or fixed affine expression.

    ``dp.target(x)`` -> scalar target ``[B]``; ``dp.target(2 * x + 7)`` ->
    scalar target whose value ``u`` enforces ``2 x + 7 == u``;
    ``dp.target([x0, x1])`` -> vector target ``[B, 2]``.

    The equality is *hard*. For a soft target add a free slack variable ``s``
    (``lb=-inf``), add ``rho / 2 * s * s`` to the objective and bind
    ``dp.target(x + s)``.
    """
    shape, items = _as_items(expressions, "dp.target")
    return Target(shape, tuple(items))


def output(expressions: Any) -> Output:
    """Report the value of a variable or affine expression at the optimum.

    Outputs are detached (no gradient). When the optimal solution is not
    unique the reported value belongs to *one* optimal solution.
    """
    shape, items = _as_items(expressions, "dp.output")
    return Output(shape, tuple(items))
