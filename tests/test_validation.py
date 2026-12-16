"""Input validation of named tensors (no solve needed for most cases)."""

from __future__ import annotations

import pytest
import torch
from _models import layer_for, newsvendor_model, random_qp_model

import dualpolicy as dp

f64 = torch.float64


@pytest.fixture
def layer():
    return layer_for(newsvendor_model())


def ok(B=2):
    return {"demand": torch.full((B,), 4.0, dtype=f64), "order": torch.full((B,), 5.0, dtype=f64)}


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda f: f.pop("demand"), "missing"),
        (lambda f: f.update(extra=torch.zeros(2, dtype=f64)), "unexpected"),
        (lambda f: f.update(demand=torch.zeros(3, dtype=f64)), "batch dimension"),
        (lambda f: f.update(demand=torch.zeros(2, 1, dtype=f64)), r"squeeze"),
        (lambda f: f.update(demand=torch.tensor(4.0, dtype=f64)), r"expects shape \[B\]"),
        (lambda f: f.update(demand=torch.zeros(2, dtype=torch.int64)), "non-floating"),
        (lambda f: f.update(demand=torch.zeros(2, dtype=torch.float16)), "unsupported precision"),
        (lambda f: f.update(demand=torch.zeros(2, dtype=torch.bfloat16)), "unsupported precision"),
        (
            lambda f: f.update(demand=torch.tensor([1.0, float("nan")], dtype=f64)),
            "NaN or infinite",
        ),
        (lambda f: f.update(order=torch.tensor([1.0, float("inf")], dtype=f64)), "NaN or infinite"),
        (lambda f: f.update(demand=[1.0, 2.0]), "torch.Tensor"),
        (lambda f: f.update(demand=torch.zeros(2, dtype=f64, requires_grad=True)), "exogenous"),
    ],
)
def test_rejections(layer, mutate, match):
    f = ok()
    mutate(f)
    with pytest.raises(dp.InputValidationError, match=match):
        layer(**f)


def test_empty_batch(layer):
    with pytest.raises(dp.InputValidationError, match="Empty batch"):
        layer(demand=torch.zeros(0, dtype=f64), order=torch.zeros(0, dtype=f64))


def test_input_grad_allowed_under_no_grad_and_detach(layer):
    d = torch.full((2,), 4.0, dtype=f64, requires_grad=True)
    out = layer(demand=d.detach(), order=torch.full((2,), 5.0, dtype=f64))
    assert out.cost.shape == (2,)
    with torch.no_grad():
        layer(demand=d, order=torch.full((2,), 5.0, dtype=f64))


def test_vector_field_shapes():
    layer = layer_for(random_qp_model(1)[0])
    W = torch.zeros(2, 3, dtype=f64)
    with pytest.raises(dp.InputValidationError, match=r"\[B, 2\]"):
        layer(w=W, u=torch.zeros(2, dtype=f64))
    with pytest.raises(dp.InputValidationError, match="unsqueeze"):
        layer(w=W, u=torch.zeros(2, dtype=f64)[None, :].squeeze(0))
    with pytest.raises(dp.InputValidationError, match=r"\[B, 3\]"):
        layer(w=torch.zeros(2, 3, 1, dtype=f64), u=torch.zeros(2, 2, dtype=f64))
    out = layer(w=torch.zeros(1, 3, dtype=f64), u=torch.zeros(1, 2, dtype=f64))  # B = 1 kept
    assert out.cost.shape == (1,)
    assert out.marginal["u"].shape == (1, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_device_mismatch(layer):
    with pytest.raises(dp.InputValidationError, match="device"):
        layer(demand=torch.zeros(2, dtype=f64, device="cuda"), order=torch.zeros(2, dtype=f64))


def test_meta_device_rejected(layer):
    with pytest.raises(dp.InputValidationError, match="device"):
        layer(demand=torch.zeros(2, dtype=f64, device="meta"), order=torch.zeros(2, dtype=f64))


def test_options_validation():
    for bad in (
        {"chunk_size": 0},
        {"chunk_size": 2.5},
        {"chunk_size": True},
        {"optimality_tolerance": 0},
        {"feasibility_tolerance": float("nan")},
        {"time_limit": -1},
        {"max_cached_chunk_sizes": 0},
    ):
        with pytest.raises(ValueError):
            dp.SolverOptions(**bad)
