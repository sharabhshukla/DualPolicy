"""Compilation of a native cuOpt template plus bindings into a CompiledModel."""

from __future__ import annotations

import keyword
from collections.abc import Mapping
from typing import Any

import numpy as np
import scipy.sparse as sp

from ._model import CompiledModel, FieldSpec
from ._native import NativeSnapshot, check_convex, snapshot
from .bindings import Binding, Output, Target
from .errors import ModelStructureError
from .layer import ValueLayer
from .types import SolverOptions

__all__ = ["compile"]


def _check_names(groups: Mapping[str, Mapping[str, Any]]) -> None:
    seen: dict[str, str] = {}
    for kind, fields in groups.items():
        if not isinstance(fields, Mapping):
            raise TypeError(
                f"{kind} must be a dict mapping names to bindings, got {type(fields).__name__}"
            )
        for name in fields:
            if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
                raise ModelStructureError(
                    f"{kind} name {name!r} is not a valid Python identifier; field names are "
                    f"passed as keyword arguments."
                )
            if name == "self":
                raise ModelStructureError("'self' cannot be used as a field name.")
            if name in seen:
                raise ModelStructureError(
                    f"Field name '{name}' is used both as {seen[name]} and as {kind}; names must "
                    f"be unique across inputs, targets and outputs."
                )
            seen[name] = kind


def _var_index(snap: NativeSnapshot, v: Any, where: str) -> int:
    get = getattr(v, "getIndex", None)
    if get is None or not hasattr(v, "getLowerBound"):
        raise ModelStructureError(f"{where}: expected a cuOpt Variable, got {type(v).__name__}.")
    j = get()
    if not (isinstance(j, (int, np.integer)) and 0 <= j < snap.n and snap.variables[j] is v):
        raise ModelStructureError(
            f"{where}: variable {getattr(v, 'VariableName', '?')!r} does not belong to the model "
            f"being compiled (foreign handle). Bind handles returned by this model's addVariable."
        )
    return int(j)


def _row_index(snap: NativeSnapshot, row_lookup: dict[int, int], con: Any, where: str) -> int:
    if not hasattr(con, "getRHS") or not hasattr(con, "getSense"):
        raise ModelStructureError(
            f"{where}: expected a cuOpt Constraint (the object returned by addConstraint), got "
            f"{type(con).__name__}."
        )
    i = row_lookup.get(id(con))
    if i is None or snap.constraints[i] is not con:
        raise ModelStructureError(
            f"{where}: constraint {getattr(con, 'ConstraintName', '?')!r} does not belong to the "
            f"model being compiled (foreign handle)."
        )
    return i


def _linear_form(snap: NativeSnapshot, expr: Any, where: str) -> tuple[dict[int, float], float]:
    """Return ``({var_index: coef}, constant)`` of a Variable or LinearExpression."""
    if isinstance(expr, (int, float, np.number)):
        raise ModelStructureError(f"{where}: a constant ({expr!r}) cannot be a target or output.")
    if hasattr(expr, "getVariable1") or hasattr(expr, "qvars1"):
        raise ModelStructureError(
            f"{where}: quadratic expressions are not affine. Targets and outputs must be "
            f"variables or fixed affine expressions such as 2 * x + 7."
        )
    if hasattr(expr, "getIndex") and hasattr(expr, "getLowerBound"):
        return {_var_index(snap, expr, where): 1.0}, 0.0
    if (
        hasattr(expr, "getVariables")
        and hasattr(expr, "getCoefficients")
        and hasattr(expr, "getConstant")
    ):
        coefs: dict[int, float] = {}
        for v, a in zip(expr.getVariables(), expr.getCoefficients(), strict=True):
            j = _var_index(snap, v, where)
            coefs[j] = coefs.get(j, 0.0) + float(a)
        coefs = {j: a for j, a in coefs.items() if a != 0.0}
        const = float(expr.getConstant())
        if not all(np.isfinite(a) for a in coefs.values()) or not np.isfinite(const):
            raise ModelStructureError(f"{where}: non-finite coefficient.")
        return coefs, const
    raise ModelStructureError(
        f"{where}: expected a cuOpt Variable or LinearExpression, got {type(expr).__name__}."
    )


def compile(
    model: Any,
    *,
    targets: Mapping[str, Target],
    inputs: Mapping[str, Binding] | None = None,
    outputs: Mapping[str, Output] | None = None,
    device: str | Any = "cpu",
    chunk_size: int | None = None,
    options: SolverOptions | None = None,
) -> ValueLayer:
    """Compile a native NVIDIA cuOpt ``Problem`` template into a :class:`ValueLayer`.

    Parameters
    ----------
    model:
        A ``cuopt.linear_programming.problem.Problem`` with continuous
        variables, affine constraints and a convex linear or quadratic
        objective to MINIMIZE. The template is read, never modified. Later
        edits to it do not affect the compiled layer; recompile instead.
    targets:
        ``{name: dp.target(...)}``. Each target component adds one hard
        equality ``expr == value`` to DualPolicy's internal model. At least
        one target is required.
    inputs:
        ``{name: dp.rhs(...) | dp.linear_cost(...) | dp.affine(...)}``
        exogenous data bindings.
    outputs:
        ``{name: dp.output(...)}`` affine expressions reported (detached) at
        the optimum.
    device:
        Device on which the layer accepts and returns tensors. This controls
        tensor placement only; every solve runs on NVIDIA cuOpt.
    chunk_size:
        Shorthand for ``SolverOptions(chunk_size=...)``.
    options:
        :class:`SolverOptions`.
    """
    inputs = dict(inputs or {})
    targets = dict(targets or {})
    outputs = dict(outputs or {})
    _check_names({"input": inputs, "target": targets, "output": outputs})
    if not targets:
        raise ModelStructureError("At least one target is required (dp.target(...)).")
    for name, b in inputs.items():
        if not isinstance(b, Binding):
            raise ModelStructureError(
                f"input '{name}' must be created with dp.rhs, dp.linear_cost or dp.affine, got "
                f"{type(b).__name__}."
            )
    for name, t in targets.items():
        if not isinstance(t, Target):
            raise ModelStructureError(f"target '{name}' must be created with dp.target(...).")
    for name, o in outputs.items():
        if not isinstance(o, Output):
            raise ModelStructureError(f"output '{name}' must be created with dp.output(...).")

    opts = options or SolverOptions()
    if chunk_size is not None:
        opts = SolverOptions(**{**opts.__dict__, "chunk_size": chunk_size})

    snap = snapshot(model)
    check_convex(snap.P, snap.var_names)
    cmodel = build_model(snap, inputs, targets, outputs)
    layer = ValueLayer(cmodel, options=opts)
    return layer.to(device)


def build_model(
    snap: NativeSnapshot,
    inputs: Mapping[str, Binding],
    targets: Mapping[str, Target],
    outputs: Mapping[str, Output],
) -> CompiledModel:
    n = snap.n
    # ---------------------------------------------------------------- rows
    eq_rows: list[int] = []
    in_rows: list[tuple[int, float]] = []
    row_pos: dict[int, tuple[str, int, float]] = {}
    for i, s in enumerate(snap.row_sense):
        if s == "E":
            row_pos[i] = ("eq", len(eq_rows), 1.0)
            eq_rows.append(i)
        else:
            sign = 1.0 if s == "L" else -1.0
            row_pos[i] = ("in", len(in_rows), sign)
            in_rows.append((i, sign))

    # ------------------------------------------------------------ inputs
    in_specs: list[FieldSpec] = []
    off = 0
    for name, b in inputs.items():
        in_specs.append(FieldSpec(name, b.shape, off))
        off += b.size
    p = off
    row_lookup = {id(c): i for i, c in enumerate(snap.constraints)}
    q0 = snap.c.copy()
    k0 = snap.const
    kw = np.zeros(p)
    b0 = np.array([snap.row_rhs[i] for i in eq_rows], dtype=np.float64)
    h0 = np.array([sign * snap.row_rhs[i] for i, sign in in_rows], dtype=np.float64)
    Q_t: list[tuple[int, int, float]] = []
    B_t: list[tuple[int, int, float]] = []
    H_t: list[tuple[int, int, float]] = []
    owners: dict[tuple[str, int], list[tuple[str, bool]]] = {}
    for spec, (name, b) in zip(in_specs, inputs.items(), strict=True):
        touched: set[tuple[str, int]] = set()
        for term in b.terms:
            col = spec.offset + term.component
            where = f"input '{name}'"
            if term.kind == "offset":
                kw[col] += term.coefficient
                continue
            if term.kind == "cost":
                j = _var_index(snap, term.handle, where)
                key = ("cost", j)
                Q_t.append((j, col, term.coefficient))
            else:
                i = _row_index(snap, row_lookup, term.handle, where)
                key = ("rhs", i)
                kind, r, sign = row_pos[i]
                (B_t if kind == "eq" else H_t).append((r, col, sign * term.coefficient))
            if key not in touched:
                touched.add(key)
                owners.setdefault(key, []).append((name, b.accumulate))
    for key, own in owners.items():
        if len(own) > 1 and not all(acc for _, acc in own):
            label = (
                f"linear cost of variable '{snap.var_names[key[1]]}'"
                if key[0] == "cost"
                else f"right-hand side of constraint '{snap.row_names[key[1]]}'"
            )
            raise ModelStructureError(
                f"The {label} is bound by several inputs {[n_ for n_, _ in own]}. Conflicting "
                f"assignments are rejected; create every contributing binding with "
                f"accumulate=True to intend an explicit sum."
            )
        # replacement semantics: template value is a placeholder
        if key[0] == "cost":
            q0[key[1]] = 0.0
        else:
            kind, r, _ = row_pos[key[1]]
            if kind == "eq":
                b0[r] = 0.0
            else:
                h0[r] = 0.0

    # ------------------------------------------------------------ targets
    t_specs: list[FieldSpec] = []
    A_t: list[tuple[int, int, float]] = []
    for r_local, i in enumerate(eq_rows):
        for j, a in zip(snap.row_cols[i], snap.row_vals[i], strict=True):
            A_t.append((r_local, int(j), float(a)))
    G_t: list[tuple[int, int, float]] = []
    for r_local, (i, sign) in enumerate(in_rows):
        for j, a in zip(snap.row_cols[i], snap.row_vals[i], strict=True):
            G_t.append((r_local, int(j), sign * float(a)))
    m_eq_template = len(eq_rows)
    b_extra: list[float] = []
    D_t: list[tuple[int, int, float]] = []
    seen_forms: dict[tuple[tuple[int, float], ...], str] = {}
    off = 0
    for name, t in targets.items():
        spec = FieldSpec(name, t.shape, off)
        t_specs.append(spec)
        for comp, expr in enumerate(t.expressions):
            label = f"target '{name}'" + (f"[{comp}]" if t.shape else "")
            coefs, const = _linear_form(snap, expr, label)
            if not coefs:
                raise ModelStructureError(f"{label}: the expression has no variables.")
            items = sorted(coefs.items())
            lead = items[0][1]
            form = tuple((j, a / lead) for j, a in items)
            if form in seen_forms:
                raise ModelStructureError(
                    f"{label} constrains the same expression (up to scaling) as "
                    f"{seen_forms[form]}. Duplicate targets over-determine the model and make "
                    f"multipliers non-unique; bind each decision once."
                )
            seen_forms[form] = label
            r = m_eq_template + len(b_extra)
            for j, a in items:
                A_t.append((r, j, a))
            b_extra.append(-const)  # Σ a x + const == u  ->  Σ a x == u − const
            D_t.append((r, spec.offset + comp, 1.0))
        off += spec.size
    nu = off
    m_eq = m_eq_template + len(b_extra)
    m_in = len(in_rows)
    b0 = np.concatenate([b0, np.asarray(b_extra)])

    # ------------------------------------------------------------ outputs
    o_specs: list[FieldSpec] = []
    O_t: list[tuple[int, int, float]] = []
    o0: list[float] = []
    off = 0
    for name, o in outputs.items():
        spec = FieldSpec(name, o.shape, off)
        o_specs.append(spec)
        for comp, expr in enumerate(o.expressions):
            label = f"output '{name}'" + (f"[{comp}]" if o.shape else "")
            coefs, const = _linear_form(snap, expr, label)
            for j, a in coefs.items():
                O_t.append((off + comp, j, a))
            o0.append(const)
        off += spec.size
    no = off

    def coo(trip: list[tuple[int, int, float]], shape: tuple[int, int]) -> sp.csr_matrix:
        if not trip:
            return sp.csr_matrix(shape)
        r, c_, v = zip(*trip, strict=True)
        return sp.coo_matrix((v, (r, c_)), shape=shape).tocsr()

    return CompiledModel.build(
        P=snap.P,
        A=coo(A_t, (m_eq, n)),
        G=coo(G_t, (m_in, n)),
        lb=snap.lb,
        ub=snap.ub,
        q0=q0,
        Qw=coo(Q_t, (n, p)),
        k0=k0,
        kw=kw,
        b0=b0,
        Bw=coo(B_t, (m_eq, p)),
        D=coo(D_t, (m_eq, nu)),
        h0=h0,
        Hw=coo(H_t, (m_in, p)),
        O=coo(O_t, (no, n)),
        o0=np.asarray(o0),
        inputs=tuple(in_specs),
        targets=tuple(t_specs),
        outputs=tuple(o_specs),
    )
