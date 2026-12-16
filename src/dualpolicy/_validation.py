"""Validation of named tensors passed to a ValueLayer."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from ._model import CompiledModel, FieldSpec
from .errors import InputValidationError

SUPPORTED_DTYPES = (torch.float32, torch.float64)


def same_device(a: torch.device, b: torch.device) -> bool:
    if a.type != b.type:
        return False
    if a.type == "cpu":
        return True
    ia = a.index if a.index is not None else torch.cuda.current_device()
    ib = b.index if b.index is not None else torch.cuda.current_device()
    return bool(ia == ib)


def _expected(spec: FieldSpec) -> str:
    return "[B]" if spec.shape == () else f"[B, {spec.shape[0]}]"


def _check_tensor(name: str, kind: str, spec: FieldSpec, t: object, device: torch.device) -> int:
    if not isinstance(t, torch.Tensor):
        raise InputValidationError(
            f"{kind} '{name}' must be a torch.Tensor of shape {_expected(spec)}, got "
            f"{type(t).__name__}. Wrap data with torch.as_tensor(..., dtype=torch.float64)."
        )
    if not t.is_floating_point():
        raise InputValidationError(
            f"{kind} '{name}' has non-floating dtype {t.dtype}; pass torch.float32 or "
            f"torch.float64 (e.g. tensor.to(torch.float64))."
        )
    if t.dtype not in SUPPORTED_DTYPES:
        raise InputValidationError(
            f"{kind} '{name}' has unsupported precision {t.dtype}; only torch.float32 and "
            f"torch.float64 are supported. Cast explicitly, e.g. tensor.to(torch.float32)."
        )
    if not same_device(t.device, device):
        raise InputValidationError(
            f"{kind} '{name}' is on device {t.device} but the layer is on {device}. Move the "
            f"tensor (tensor.to({str(device)!r})) or the layer (layer.to(...)); DualPolicy "
            f"never moves tensors implicitly."
        )
    if spec.shape == ():
        if t.ndim != 1:
            hint = " Use tensor.squeeze(-1)." if t.ndim == 2 and t.shape[-1] == 1 else ""
            hint = " Add a batch dimension, e.g. tensor.reshape(1)." if t.ndim == 0 else hint
            raise InputValidationError(
                f"{kind} '{name}' is a scalar field and expects shape [B]; got "
                f"{list(t.shape)}.{hint}"
            )
    else:
        n = spec.shape[0]
        if t.ndim != 2 or t.shape[1] != n:
            hint = (
                " Add a batch dimension with tensor.unsqueeze(0)."
                if t.ndim == 1 and t.shape[0] == n
                else ""
            )
            raise InputValidationError(
                f"{kind} '{name}' is a vector field of length {n} and expects shape [B, {n}]; "
                f"got {list(t.shape)}.{hint} Broadcasting is never applied implicitly."
            )
    return int(t.shape[0])


def validate_fields(
    model: CompiledModel, fields: Mapping[str, object], device: torch.device
) -> tuple[int, np.ndarray, torch.Tensor, dict[str, torch.Size]]:
    """Validate named tensors.

    Returns ``(B, W, U, target_shapes)`` where ``W`` is a host float64 array
    ``(B, n_inputs)`` (exogenous, detached) and ``U`` a float64 tensor
    ``(B, n_targets)`` on ``device`` that stays connected to the caller's
    autograd graph.
    """
    expected = [f.name for f in model.inputs] + [f.name for f in model.targets]
    missing = [n for n in expected if n not in fields]
    extra = sorted(n for n in fields if n not in expected)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"unexpected {extra}")
        raise InputValidationError(
            f"Invalid layer arguments: {'; '.join(parts)}. Expected exactly the inputs "
            f"{[f.name for f in model.inputs]} and targets {[f.name for f in model.targets]}."
        )

    sizes: dict[str, int] = {}
    for kind, specs in (("input", model.inputs), ("target", model.targets)):
        for spec in specs:
            sizes[spec.name] = _check_tensor(spec.name, kind, spec, fields[spec.name], device)
    batch_sizes = set(sizes.values())
    if len(batch_sizes) != 1:
        raise InputValidationError(
            f"All fields must share the batch dimension B; got {sizes}. "
            f"Broadcasting is never applied implicitly: expand tensors explicitly "
            f"(e.g. tensor.expand(B)) if a value is shared across scenarios."
        )
    (B,) = batch_sizes
    if B < 1:
        raise InputValidationError("Empty batch (B = 0) is not allowed.")

    for kind, specs in (("input", model.inputs), ("target", model.targets)):
        for spec in specs:
            t = fields[spec.name]
            assert isinstance(t, torch.Tensor)
            finite = torch.isfinite(t.detach()).all()
            if not bool(finite):
                raise InputValidationError(
                    f"{kind} '{spec.name}' contains NaN or infinite values; all values must be "
                    f"finite."
                )

    if torch.is_grad_enabled():
        for spec in model.inputs:
            t = fields[spec.name]
            assert isinstance(t, torch.Tensor)
            if t.requires_grad:
                raise InputValidationError(
                    f"input '{spec.name}' requires grad, but inputs are exogenous: DualPolicy "
                    f"only differentiates the optimal cost with respect to declared targets and "
                    f"would otherwise return a silently wrong (zero) gradient. Pass "
                    f"'{spec.name}=tensor.detach()' if the input is meant to be treated as data, "
                    f"or declare the quantity as a target if it is a policy decision."
                )

    if model.inputs:
        w_parts = []
        for spec in model.inputs:
            t = fields[spec.name]
            assert isinstance(t, torch.Tensor)
            w_parts.append(t.detach().to(device="cpu", dtype=torch.float64).reshape(B, spec.size))
        W = torch.cat(w_parts, dim=1).numpy().copy()
    else:
        W = np.zeros((B, 0))

    u_parts = []
    target_shapes: dict[str, torch.Size] = {}
    for spec in model.targets:
        t = fields[spec.name]
        assert isinstance(t, torch.Tensor)
        target_shapes[spec.name] = t.shape
        u_parts.append(t.to(torch.float64).reshape(B, spec.size))
    U = torch.cat(u_parts, dim=1)
    return B, W, U, target_shapes
