"""Immutable, solver-independent representation of one compiled scenario.

For one scenario with exogenous data ``w`` (all inputs flattened and
concatenated in registration order) and policy targets ``u`` (all targets
flattened and concatenated in registration order) the model is::

    V(w, u) = min_x  0.5 xᵀ P x + q(w)ᵀ x + k(w)
              s.t.   A x = b(w, u)
                     G x ≤ h(w)
                     lb ≤ x ≤ ub        (fixed, entries may be ±inf)

    q(w) = q0 + Qw w        k(w) = k0 + kwᵀ w
    b(w, u) = b0 + Bw w + D u
    h(w) = h0 + Hw w

``P`` (symmetric PSD), ``A``, ``G`` and all maps are fixed sparse matrices.
Rows and columns follow CVXPY's canonical ordering; nothing assumes that the
rows produced by target constraints come last: the target dependence is the
``D`` block of the extracted right-hand-side map.

Lagrangian convention ``L = f + yᵀ(Ax − b) + zᵀ(Gx − h) − rᵀx`` with
``z ≥ 0`` and bound multiplier (reduced cost) ``r = Px + q + Aᵀy + Gᵀz``,
``r ≥ 0`` only where ``x`` is at a finite lower bound and ``r ≤ 0`` only where
``x`` is at a finite upper bound. At a regular optimum ``∂V/∂u = −Dᵀ y``.

``≥`` rows of the native model are stored negated as ``≤`` rows in ``G``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

__all__ = ["CompiledModel", "FieldSpec"]


@dataclass(frozen=True)
class FieldSpec:
    """A named scalar or vector field.

    ``shape`` is ``()`` for scalars and ``(n,)`` for vectors. ``offset`` is the
    position of the field's first component in the concatenated vector of its
    kind (``w``, ``u`` or the output vector).
    """

    name: str
    shape: tuple[int, ...]
    offset: int

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) if self.shape else 1


def _freeze_array(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=np.float64, copy=True, order="C")
    a.setflags(write=False)
    return a


def _freeze_sparse(m: sp.spmatrix | sp.sparray, shape: tuple[int, int]) -> sp.csr_matrix:
    m = sp.csr_matrix(m, dtype=np.float64, shape=shape)
    m.sum_duplicates()
    m.eliminate_zeros()
    m.sort_indices()
    for arr in (m.data, m.indices, m.indptr):
        arr.setflags(write=False)
    return m


@dataclass(frozen=True, eq=False)
class CompiledModel:
    """Compiled single-scenario model; see module docstring for the maths."""

    n: int
    m_eq: int
    m_in: int
    P: sp.csr_matrix
    A: sp.csr_matrix
    G: sp.csr_matrix
    lb: np.ndarray
    ub: np.ndarray
    q0: np.ndarray
    Qw: sp.csr_matrix
    k0: float
    kw: np.ndarray
    b0: np.ndarray
    Bw: sp.csr_matrix
    D: sp.csr_matrix
    h0: np.ndarray
    Hw: sp.csr_matrix
    O: sp.csr_matrix
    o0: np.ndarray
    inputs: tuple[FieldSpec, ...]
    targets: tuple[FieldSpec, ...]
    outputs: tuple[FieldSpec, ...]

    @staticmethod
    def build(
        *,
        P: sp.spmatrix,
        A: sp.spmatrix,
        G: sp.spmatrix,
        lb: np.ndarray,
        ub: np.ndarray,
        q0: np.ndarray,
        Qw: sp.spmatrix,
        k0: float,
        kw: np.ndarray,
        b0: np.ndarray,
        Bw: sp.spmatrix,
        D: sp.spmatrix,
        h0: np.ndarray,
        Hw: sp.spmatrix,
        O: sp.spmatrix,
        o0: np.ndarray,
        inputs: tuple[FieldSpec, ...],
        targets: tuple[FieldSpec, ...],
        outputs: tuple[FieldSpec, ...],
    ) -> CompiledModel:
        n = int(np.asarray(q0).shape[0])
        m_eq = int(np.asarray(b0).shape[0])
        m_in = int(np.asarray(h0).shape[0])
        p = sum(f.size for f in inputs)
        nu = sum(f.size for f in targets)
        no = sum(f.size for f in outputs)
        return CompiledModel(
            n=n,
            m_eq=m_eq,
            m_in=m_in,
            P=_freeze_sparse(P, (n, n)),
            A=_freeze_sparse(A, (m_eq, n)),
            G=_freeze_sparse(G, (m_in, n)),
            lb=_freeze_array(np.asarray(lb).reshape(n)),
            ub=_freeze_array(np.asarray(ub).reshape(n)),
            q0=_freeze_array(q0),
            Qw=_freeze_sparse(Qw, (n, p)),
            k0=float(k0),
            kw=_freeze_array(np.asarray(kw).reshape(p)),
            b0=_freeze_array(b0),
            Bw=_freeze_sparse(Bw, (m_eq, p)),
            D=_freeze_sparse(D, (m_eq, nu)),
            h0=_freeze_array(h0),
            Hw=_freeze_sparse(Hw, (m_in, p)),
            O=_freeze_sparse(O, (no, n)),
            o0=_freeze_array(np.asarray(o0).reshape(no)),
            inputs=inputs,
            targets=targets,
            outputs=outputs,
        )

    @property
    def n_inputs(self) -> int:
        return sum(f.size for f in self.inputs)

    @property
    def n_targets(self) -> int:
        return sum(f.size for f in self.targets)

    @property
    def is_qp(self) -> bool:
        return self.P.nnz > 0

    def scenario_data(
        self, W: np.ndarray, U: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``q (K,n)``, ``k (K,)``, ``b (K,m_eq)``, ``h (K,m_in)``.

        ``W`` has shape ``(K, n_inputs)`` and ``U`` shape ``(K, n_targets)``.
        """
        q = self.q0[None, :] + (self.Qw @ W.T).T
        k = self.k0 + W @ self.kw
        b = self.b0[None, :] + (self.Bw @ W.T).T + (self.D @ U.T).T
        h = self.h0[None, :] + (self.Hw @ W.T).T
        return (
            np.ascontiguousarray(q),
            np.ascontiguousarray(k),
            np.ascontiguousarray(b),
            np.ascontiguousarray(h),
        )

    def nbytes(self) -> int:
        """Approximate host memory held by the compiled representation."""
        total = 0
        for m in (self.P, self.A, self.G, self.Qw, self.Bw, self.D, self.Hw, self.O):
            total += m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
        for a in (self.lb, self.ub, self.q0, self.kw, self.b0, self.h0, self.o0):
            total += a.nbytes
        return total
