"""First-order-only autograd bridge for optimal values.

The forward pass of :class:`_OptimalValue` *returns* precomputed optimal
values; the solver is never called during backward. The saved sensitivity
``S[s] = ∂V_s/∂u_s`` (detached) implements the vector-Jacobian product::

    dL/du_s = (dL/dV_s) * S[s]

Because ``u`` is built from the caller's target tensors with ordinary torch
operations (cast, reshape, concatenate), PyTorch routes the gradient back
through those operations to the user's policy, so weights, means, slices,
shared/expanded tensors and repeated forwards compose correctly.

Second-order derivatives are *not* supported: ``once_differentiable`` makes a
double backward raise instead of silently returning zeros.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd.function import once_differentiable


class _OptimalValue(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, values: torch.Tensor, sensitivity: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(sensitivity)
        return values.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_cost: torch.Tensor) -> tuple[None, None, torch.Tensor | None]:
        (sensitivity,) = ctx.saved_tensors
        if not ctx.needs_input_grad[2]:
            return None, None, None
        return None, None, grad_cost.unsqueeze(-1).to(sensitivity.dtype) * sensitivity


def optimal_value(values: torch.Tensor, sensitivity: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Attach detached optimal ``values`` (B,) to targets ``u`` (B, n_u)."""
    return _OptimalValue.apply(values.detach(), sensitivity.detach(), u)
