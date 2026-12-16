"""Block-diagonal packing of independent scenarios.

For a chunk of ``K`` scenarios the packed problem is::

    min   Σ_s  0.5 x_sᵀ P x_s + q_sᵀ x_s + k_s
    s.t.  (I_K ⊗ A) x = [b_0; …; b_{K-1}]
          (I_K ⊗ G) x ≤ [h_0; …; h_{K-1}]

with ``x = [x_0; x_1; …; x_{K-1}]`` (scenario-major). The packed constraint
matrix stacks all equality rows (scenario-major) above all inequality rows
(scenario-major). Scenarios share no variables or constraints, so the packed
optimum is the concatenation of independent scenario optima. Coupled models
(e.g. scenario trees with non-anticipativity constraints) must be written as
*one* scenario; they are never split here.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ._model import CompiledModel
from .errors import SolverMemoryError

INT32_MAX = 2**31 - 1


@dataclass(frozen=True, eq=False)
class PackedStructure:
    """Fixed block-diagonal structure for ``K`` scenarios (CSR, host)."""

    K: int
    n: int
    m_eq: int
    m_in: int
    P: sp.csr_matrix  # (K n, K n), symmetric, 0.5 xᵀ P x convention
    M: sp.csr_matrix  # (K (m_eq + m_in), K n): [I⊗A ; I⊗G], int32 indices
    lb: np.ndarray  # (K n,)
    ub: np.ndarray  # (K n,)
    row_types: np.ndarray  # (K (m_eq + m_in),) 'E' then 'L', dtype S1

    def nbytes(self) -> int:
        mats = sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in (self.P, self.M))
        return mats + self.lb.nbytes + self.ub.nbytes + self.row_types.nbytes


def _guard(K: int, model: CompiledModel) -> None:
    sizes = {
        "variables": K * model.n,
        "rows": K * (model.m_eq + model.m_in),
        "constraint nonzeros": K * (model.A.nnz + model.G.nnz),
        "Hessian nonzeros": K * model.P.nnz,
    }
    too_big = {k: v for k, v in sizes.items() if v > INT32_MAX}
    if too_big:
        raise SolverMemoryError(
            f"A packed chunk of {K} scenarios exceeds 32-bit sparse index limits ({too_big}). "
            f"Reduce chunk_size."
        )


def _int32_csr(m: sp.csr_matrix) -> sp.csr_matrix:
    out = sp.csr_matrix(
        (m.data.astype(np.float64), m.indices.astype(np.int32), m.indptr.astype(np.int32)),
        shape=m.shape,
    )
    out.has_sorted_indices = True
    return out


def build_packed(model: CompiledModel, K: int) -> PackedStructure:
    _guard(K, model)
    I = sp.identity(K, format="csr", dtype=np.float64)
    P = sp.kron(I, model.P, format="csr")
    A = sp.kron(I, model.A, format="csr")
    G = sp.kron(I, model.G, format="csr")
    M = sp.vstack([A, G], format="csr")
    for m in (P, M):
        m.sort_indices()
    types = np.empty(K * (model.m_eq + model.m_in), dtype="S1")
    types[: K * model.m_eq] = b"E"
    types[K * model.m_eq :] = b"L"
    return PackedStructure(
        K=K,
        n=model.n,
        m_eq=model.m_eq,
        m_in=model.m_in,
        P=_int32_csr(P),
        M=_int32_csr(M),
        lb=np.tile(model.lb, K),
        ub=np.tile(model.ub, K),
        row_types=types,
    )


class PackedCache:
    """Bounded LRU cache of :class:`PackedStructure` keyed by chunk size."""

    def __init__(self, model: CompiledModel, max_entries: int) -> None:
        self._model = model
        self._max = max_entries
        self._entries: OrderedDict[int, PackedStructure] = OrderedDict()

    def get(self, K: int) -> PackedStructure:
        hit = self._entries.get(K)
        if hit is not None:
            self._entries.move_to_end(K)
            return hit
        ps = build_packed(self._model, K)
        self._entries[K] = ps
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)
        return ps

    def clear(self) -> None:
        self._entries.clear()

    def sizes(self) -> tuple[int, ...]:
        return tuple(self._entries)
