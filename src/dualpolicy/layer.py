"""The :class:`ValueLayer` PyTorch module."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
from torch import nn

from ._autograd import optimal_value
from ._engine import Executor, evaluate
from ._model import CompiledModel
from ._packing import PackedCache
from ._validation import validate_fields
from .types import Evaluation, SolverOptions

__all__ = ["ValueLayer"]


class ValueLayer(nn.Module):
    """Differentiable optimal value of a compiled parametric LP/convex QP.

    Create instances with :func:`dualpolicy.compile`. Call the layer with one
    keyword tensor per registered input and target::

        out = layer(demand=demand_batch, order=policy(features).squeeze(-1))
        out.cost.mean().backward()

    Scalar fields take tensors of shape ``[B]``; vector fields of length ``n``
    take ``[B, n]``. Every scenario ``s`` is solved independently with NVIDIA
    cuOpt. ``out.cost`` is differentiable with respect to the target tensors
    only (first order). Inputs are exogenous data.

    The layer holds no trainable parameters. Its solver workspace (packed
    structure cache and cuOpt handle) is instance-local, is rebuilt lazily
    after ``.to(...)``, pickling or ``copy.deepcopy``, and is never
    serialized. A single layer instance serializes concurrent ``forward``
    calls with a lock; use separate instances for parallel solves.
    """

    def __init__(self, model: CompiledModel, *, options: SolverOptions | None = None) -> None:
        super().__init__()
        self._model = model
        self._options = options or SolverOptions()
        self.register_buffer(
            "_device_anchor", torch.empty(0, dtype=torch.float64), persistent=False
        )
        self._executor: Executor | None = None
        self._cache: PackedCache | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ props
    @property
    def device(self) -> torch.device:
        """Device on which tensors must be supplied and results are returned."""
        anchor = self._device_anchor
        assert isinstance(anchor, torch.Tensor)
        return anchor.device

    @property
    def options(self) -> SolverOptions:
        return self._options

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self._model.inputs)

    @property
    def target_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self._model.targets)

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self._model.outputs)

    @property
    def field_shapes(self) -> Mapping[str, tuple[int, ...]]:
        """Per-scenario shape of every input, target and output field."""
        specs = (*self._model.inputs, *self._model.targets, *self._model.outputs)
        return MappingProxyType({f.name: f.shape for f in specs})

    @property
    def problem_size(self) -> Mapping[str, int]:
        """Canonical single-scenario size: variables, equality and inequality rows."""
        m = self._model
        return MappingProxyType(
            {
                "variables": m.n,
                "equality_rows": m.m_eq,
                "inequality_rows": m.m_in,
                "inputs": m.n_inputs,
                "targets": m.n_targets,
            }
        )

    def with_options(self, **changes: Any) -> ValueLayer:
        """Return a new layer sharing the compiled model with modified options."""
        fields = {**self._options.__dict__, **changes}
        new = ValueLayer(self._model, options=SolverOptions(**fields))
        return new.to(self.device)

    # --------------------------------------------------------------- caching
    def _invalidate(self) -> None:
        self._executor = None
        if self._cache is not None:
            self._cache.clear()
        self._cache = None

    def _apply(self, fn: Any, recurse: bool = True) -> ValueLayer:
        before = self.device
        out = super()._apply(fn, recurse)
        if self.device != before:
            self._invalidate()
        return out

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_executor"] = None
        state["_cache"] = None
        state.pop("_lock", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def _get_executor(self) -> Executor:
        if self._executor is None:
            from ._cuopt import CuOptExecutor

            self._executor = CuOptExecutor()
        return self._executor

    def _get_cache(self) -> PackedCache:
        if self._cache is None:
            self._cache = PackedCache(self._model, self._options.max_cached_chunk_sizes)
        return self._cache

    # --------------------------------------------------------------- forward
    def forward(self, **fields: torch.Tensor) -> Evaluation:
        """Evaluate the optimal cost of every scenario in the batch.

        Parameters
        ----------
        **fields:
            One tensor per registered input and target name. Scalar fields:
            shape ``[B]``; vector fields of length ``n``: ``[B, n]``. Dtype
            ``float32`` or ``float64``; all on :attr:`device`.

        Returns
        -------
        Evaluation
            ``cost`` (differentiable, ``[B]``, float64), ``marginal`` (detached
            per-target sensitivities), ``values`` (declared outputs) and
            ``info``.
        """
        device = self.device
        B, W, U, target_shapes = validate_fields(self._model, fields, device)
        U_host = U.detach().to("cpu").numpy()
        with self._lock:
            executor = self._get_executor()
            values, sens, X, info = evaluate(
                self._model, executor, self._get_cache(), self._options, W, U_host
            )
        v_t = torch.as_tensor(values, dtype=torch.float64).to(device)
        s_t = torch.as_tensor(sens, dtype=torch.float64).to(device)
        cost = optimal_value(v_t, s_t, U)

        marginal: dict[str, torch.Tensor] = {}
        for spec in self._model.targets:
            block = sens[:, spec.offset : spec.offset + spec.size]
            t = torch.tensor(np.array(block), dtype=torch.float64, device=device)
            marginal[spec.name] = t.reshape(target_shapes[spec.name])

        outputs: dict[str, torch.Tensor] = {}
        if self._model.outputs:
            O = (self._model.O @ X.T).T + self._model.o0[None, :]
            for spec in self._model.outputs:
                block = O[:, spec.offset : spec.offset + spec.size]
                t = torch.tensor(np.array(block), dtype=torch.float64, device=device)
                outputs[spec.name] = t.reshape((B, *spec.shape))

        return Evaluation(
            cost=cost,
            marginal=MappingProxyType(marginal),
            values=MappingProxyType(outputs),
            info=info,
        )

    def extra_repr(self) -> str:
        m = self._model
        return (
            f"inputs={list(self.input_names)}, targets={list(self.target_names)}, "
            f"outputs={list(self.output_names)}, variables={m.n}, eq_rows={m.m_eq}, "
            f"ineq_rows={m.m_in}, qp={m.is_qp}, device={self.device}"
        )
