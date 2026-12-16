"""Version-specific reader for native NVIDIA cuOpt ``Problem`` templates.

This is the only module that touches the structure of cuOpt's Python modeling
objects. Tested against cuOpt 26.10.x (``cuopt-cu13``). It reads, never
writes:

* ``Problem.getVariables()`` and per-variable ``getIndex``, ``getLowerBound``,
  ``getUpperBound``, ``getObjectiveCoefficient``, ``getVariableType``,
  ``getVariableName`` (public API);
* ``Problem.getConstraints()`` and per-row ``getSense``, ``getRHS``,
  ``getConstraintName``, ``is_quadratic``, ``index`` and the row's
  coefficient dictionary ``vindex_coeff_dict`` (attribute used by cuOpt's own
  CSR assembly; there is no public read-only per-row sparse accessor, and the
  public ``Problem.getCSR()`` rebuilds the template's internal DataModel
  cache as a side effect, which DualPolicy avoids);
* ``Problem.ObjSense``, ``Problem.ObjConstant`` and ``Problem.getQCSR()``
  (public). cuOpt's objective is ``xᵀ Q x + cᵀ x + const`` *without* a 1/2
  factor and ``Q`` is stored as entered (not necessarily symmetric);
  DualPolicy converts to ``0.5 xᵀ P x`` with ``P = Q + Qᵀ``.

If any expected attribute is missing the reader raises
:class:`~dualpolicy.errors.ModelStructureError` naming it, instead of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .errors import ModelStructureError

TESTED_CUOPT_SERIES = "26.10"


@dataclass
class NativeSnapshot:
    n: int
    lb: np.ndarray
    ub: np.ndarray
    c: np.ndarray
    const: float
    P: sp.csr_matrix  # 0.5 xᵀ P x convention, symmetric
    row_cols: list[np.ndarray]
    row_vals: list[np.ndarray]
    row_sense: list[str]  # "E" | "L" | "G"
    row_rhs: np.ndarray
    variables: list[Any]  # identity handles, only used during compile
    constraints: list[Any]
    var_names: list[str]
    row_names: list[str]


def _need(obj: Any, attr: str, what: str) -> Any:
    if not hasattr(obj, attr):
        raise ModelStructureError(
            f"{what} has no attribute {attr!r}; this cuOpt version's modeling objects differ "
            f"from the tested {TESTED_CUOPT_SERIES}.x layout. Install a tested cuOpt release."
        )
    return getattr(obj, attr)


def _code(value: Any) -> str:
    v = getattr(value, "value", value)
    if isinstance(v, bytes):
        v = v.decode()
    return str(v)


def is_native_problem(model: Any) -> bool:
    return all(hasattr(model, a) for a in ("getVariables", "getConstraints", "getQCSR", "ObjSense"))


def snapshot(model: Any) -> NativeSnapshot:
    """Read a template problem into plain arrays without mutating it."""
    if not is_native_problem(model):
        raise ModelStructureError(
            f"dp.compile expects a native cuOpt Problem "
            f"(cuopt.linear_programming.problem.Problem), got {type(model).__name__}."
        )
    variables = list(model.getVariables())
    n = len(variables)
    if n == 0:
        raise ModelStructureError("The model has no variables.")
    lb = np.empty(n)
    ub = np.empty(n)
    c = np.empty(n)
    names: list[str] = []
    for j, v in enumerate(variables):
        idx = _need(v, "getIndex", "Variable")()
        if idx != j:
            raise ModelStructureError(
                f"Variable at position {j} reports index {idx}; the template is inconsistent."
            )
        vtype = _code(_need(v, "getVariableType", "Variable")())
        name = v.getVariableName() or f"C{j}"
        names.append(name)
        if vtype != "C":
            kind = {"I": "integer", "S": "semi-continuous"}.get(vtype, repr(vtype))
            raise ModelStructureError(
                f"Variable '{name}' (index {j}) is {kind}. DualPolicy supports continuous LPs "
                f"and convex QPs only: MIP duals do not define optimal-value gradients. Use a "
                f"continuous relaxation if appropriate."
            )
        lb[j] = float(v.getLowerBound())
        ub[j] = float(v.getUpperBound())
        c[j] = float(v.getObjectiveCoefficient())
        if np.isnan(lb[j]) or np.isnan(ub[j]) or lb[j] == np.inf or ub[j] == -np.inf:
            raise ModelStructureError(f"Variable '{name}' has invalid bounds [{lb[j]}, {ub[j]}].")
        if lb[j] > ub[j]:
            raise ModelStructureError(
                f"Variable '{name}' has lower bound {lb[j]} > upper bound {ub[j]}; the model is "
                f"infeasible for every scenario."
            )
        if not np.isfinite(c[j]):
            raise ModelStructureError(f"Variable '{name}' has non-finite objective coefficient.")

    sense_obj = _code(model.ObjSense)
    if sense_obj not in ("1", "MINIMIZE", "sense.MINIMIZE"):
        raise ModelStructureError(
            "Only minimization is supported. Negate the objective and use MINIMIZE; the "
            "reported cost is then the negated maximum."
        )
    const = float(model.ObjConstant)
    if not np.isfinite(const):
        raise ModelStructureError("The objective constant is not finite.")

    qcsr = model.getQCSR()
    if qcsr is None:
        P = sp.csr_matrix((n, n))
    else:
        indptr = np.asarray(qcsr.row_pointers, dtype=np.int64)
        indices = np.asarray(qcsr.column_indices, dtype=np.int64)
        data = np.asarray(qcsr.values, dtype=np.float64)
        rows = indptr.shape[0] - 1
        if rows > n or (indices.size and int(indices.max()) >= n):
            raise ModelStructureError(
                "The quadratic objective references variables outside the model."
            )
        if not np.all(np.isfinite(data)):
            raise ModelStructureError("The quadratic objective has non-finite coefficients.")
        Q = sp.csr_matrix((data, indices, indptr), shape=(rows, n))
        Q.resize((n, n))
        P = sp.csr_matrix(Q + Q.T)
        P.sum_duplicates()
        P.eliminate_zeros()

    constraints = list(model.getConstraints())
    row_cols: list[np.ndarray] = []
    row_vals: list[np.ndarray] = []
    row_sense: list[str] = []
    rhs: list[float] = []
    row_names: list[str] = []
    linear_constraints = []
    for i, con in enumerate(constraints):
        cname = _need(con, "getConstraintName", "Constraint")() or f"R{i}"
        if getattr(con, "is_quadratic", False):
            raise ModelStructureError(
                f"Constraint '{cname}' is quadratic. Only affine constraints are supported."
            )
        if getattr(con, "index", i) != i:
            raise ModelStructureError(f"Constraint '{cname}' reports an inconsistent index.")
        coeffs = _need(con, "vindex_coeff_dict", "Constraint")
        cols = np.fromiter(coeffs.keys(), dtype=np.int64, count=len(coeffs))
        vals = np.fromiter(coeffs.values(), dtype=np.float64, count=len(coeffs))
        if cols.size and (int(np.min(cols)) < 0 or int(np.max(cols)) >= n):
            raise ModelStructureError(f"Constraint '{cname}' references unknown variables.")
        if not np.all(np.isfinite(vals)):
            raise ModelStructureError(f"Constraint '{cname}' has non-finite coefficients.")
        sense = _code(con.getSense())
        if sense not in ("E", "L", "G"):
            raise ModelStructureError(f"Constraint '{cname}' has unsupported sense {sense!r}.")
        r = float(con.getRHS())
        if not np.isfinite(r):
            raise ModelStructureError(f"Constraint '{cname}' has a non-finite right-hand side.")
        order = np.argsort(cols, kind="stable")
        row_cols.append(cols[order])
        row_vals.append(vals[order])
        row_sense.append(sense)
        rhs.append(r)
        row_names.append(cname)
        linear_constraints.append(con)

    return NativeSnapshot(
        n=n,
        lb=lb,
        ub=ub,
        c=c,
        const=const,
        P=P,
        row_cols=row_cols,
        row_vals=row_vals,
        row_sense=row_sense,
        row_rhs=np.asarray(rhs, dtype=np.float64),
        variables=variables,
        constraints=linear_constraints,
        var_names=names,
        row_names=row_names,
    )


DENSE_EIG_LIMIT = 2000


def check_convex(P: sp.csr_matrix, var_names: list[str], rel_tol: float = 1e-9) -> str:
    """Certify that the symmetric matrix ``P`` is positive semidefinite.

    Strategy (restricted to the rows/columns that carry quadratic terms):

    1. Nonnegative diagonal and diagonal dominance (Gershgorin) — exact
       sufficient certificate, no eigen-solve.
    2. Otherwise, if the support has at most ``DENSE_EIG_LIMIT`` variables,
       a dense symmetric eigenvalue decomposition; accept when
       ``λ_min ≥ −rel_tol · max(1, |λ_max|)``.
    3. Otherwise a shift-free Lanczos estimate of ``λ_min``; accept only if it
       converges and satisfies the same tolerance. Non-convergence is
       reported as unsupported rather than assumed convex.

    Returns a short description of the certificate used.
    """
    if P.nnz == 0:
        return "linear objective"
    support = np.unique(
        np.concatenate([P.indices, np.repeat(np.arange(P.shape[0]), np.diff(P.indptr))])
    )
    S = P[support][:, support].tocsr()
    diag = S.diagonal()
    off = np.asarray(abs(S).sum(axis=1)).ravel() - np.abs(diag)
    if np.all(diag >= 0) and np.all(diag >= off - 1e-14 * np.maximum(1.0, np.abs(diag))):
        return "diagonally dominant Hessian"
    if S.shape[0] <= DENSE_EIG_LIMIT:
        w, V = np.linalg.eigh(S.toarray())
        lam_min, lam_max = float(w[0]), float(w[-1])
        vec = V[:, 0]
    else:
        try:
            w_max = spla.eigsh(
                S, k=1, which="LA", return_eigenvectors=False, tol=1e-8, maxiter=20 * S.shape[0]
            )
            w_min, vecs = spla.eigsh(S, k=1, which="SA", tol=1e-8, maxiter=20 * S.shape[0])
        except spla.ArpackNoConvergence:
            raise ModelStructureError(
                f"Could not certify convexity of the quadratic objective (Lanczos did not "
                f"converge on a {S.shape[0]}-variable Hessian). Write the quadratic as a sum of "
                f"squares of auxiliary variables (diagonal Hessian) so convexity is certified "
                f"exactly."
            ) from None
        lam_min, lam_max = float(w_min[0]), float(w_max[0])
        vec = vecs[:, 0]
    if lam_min < -rel_tol * max(1.0, abs(lam_max)):
        worst = support[np.argsort(-np.abs(vec))[:5]]
        raise ModelStructureError(
            f"The quadratic objective is not convex: smallest Hessian eigenvalue {lam_min:.3e} "
            f"(tolerance {-rel_tol * max(1.0, abs(lam_max)):.1e}). Variables most involved: "
            f"{[var_names[i] for i in worst]}. Only convex QPs (positive semidefinite Hessian) "
            f"are supported."
        )
    return "eigenvalue check"
