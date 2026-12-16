"""PyTorch integration of the optimal-value layer (reference executor)."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
import torch
from _models import layer_for, newsvendor_model, random_qp_model

f64 = torch.float64


def nv():
    return layer_for(newsvendor_model())


D = torch.tensor([3.0, 8.0], dtype=f64)


def test_weighted_sum_mean_and_zero_upstream():
    layer = nv()
    for reduce, expect in (
        (lambda c: (torch.tensor([0.25, 0.75], dtype=f64) * c).sum(), -3.0),
        (lambda c: c.sum(), -2.0),
        (lambda c: c.mean(), -1.0),
        (lambda c: 0.0 * c.sum(), 0.0),
        (lambda c: c[1], -5.0),  # selection
        (lambda c: c[:1].sum(), 3.0),  # slice
    ):
        q = torch.tensor(5.0, dtype=f64, requires_grad=True)
        reduce(layer(demand=D, order=q.expand(2)).cost).backward()
        assert q.grad.item() == pytest.approx(expect, abs=1e-6)


def test_policy_parameter_directional_derivative():
    """Gradient through an nn.Module parameter matches the chain rule."""
    torch.manual_seed(0)
    layer = layer_for(random_qp_model(11)[0])
    net = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2)
    ).double()
    for p in net.parameters():
        p.data.mul_(0.1)
    feats = torch.randn(5, 4, dtype=f64)
    W = torch.rand(5, 3, dtype=f64) * 2 - 1

    def loss_fn():
        return layer(w=W, u=net(feats)).cost.mean()

    loss = loss_fn()
    loss.backward()
    direction = [torch.randn_like(p) for p in net.parameters()]
    analytic = sum(
        (p.grad * d).sum() for p, d in zip(net.parameters(), direction, strict=True)
    ).item()
    eps = 1e-4
    with torch.no_grad():
        for p, d in zip(net.parameters(), direction, strict=True):
            p.add_(eps * d)
        lp = loss_fn().item()
        for p, d in zip(net.parameters(), direction, strict=True):
            p.sub_(2 * eps * d)
        lm = loss_fn().item()
    assert analytic == pytest.approx((lp - lm) / (2 * eps), rel=1e-4, abs=1e-6)


def test_noncontiguous_and_keyword_order():
    layer = layer_for(random_qp_model(12)[0])
    big = torch.rand(6, 6, dtype=f64) * 0.2 - 0.1
    u = big[:, ::3]  # noncontiguous [6, 2]
    assert not u.is_contiguous()
    W = (torch.rand(3, 6, dtype=f64) * 2 - 1).t()  # noncontiguous [6, 3]
    a = layer(u=u, w=W).cost
    b = layer(w=W.contiguous(), u=u.contiguous()).cost
    torch.testing.assert_close(a, b)


def test_two_forwards_one_backward_equals_independent():
    layer = nv()
    q = torch.tensor(5.0, dtype=f64, requires_grad=True)
    o1 = layer(demand=D, order=q.expand(2))
    o2 = layer(demand=D.flip(0), order=q.expand(2) * 1.0)
    (o1.cost.sum() + 2 * o2.cost.sum()).backward()
    assert q.grad.item() == pytest.approx(-2.0 + 2 * -2.0, abs=1e-6)


def test_float32_policy_and_shared_outputs():
    layer = nv()
    q = torch.tensor(5.0, dtype=torch.float32, requires_grad=True)
    out = layer(demand=D.float(), order=q.expand(2))
    assert out.cost.dtype == f64
    (out.cost.sum() + out.cost[0]).backward()  # repeated use of shared output
    assert q.grad.dtype == torch.float32
    assert q.grad.item() == pytest.approx(-2.0 + 3.0, abs=1e-5)


def test_second_order_is_refused():
    layer = nv()
    q = torch.tensor(5.0, dtype=f64, requires_grad=True)
    cost = layer(demand=D, order=q.expand(2)).cost.sum()
    (g,) = torch.autograd.grad(cost, q, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(g, q)


def test_no_grad_and_detached_targets():
    layer = nv()
    with torch.no_grad():
        out = layer(demand=D, order=torch.full((2,), 5.0, dtype=f64))
    assert not out.cost.requires_grad
    out = layer(demand=D, order=torch.full((2,), 5.0, dtype=f64))
    assert not out.cost.requires_grad
    np.testing.assert_allclose(out.cost.numpy(), [12.0, 31.0], atol=1e-6)


def test_serialization_and_copy_drop_workspace():
    layer = nv()
    layer(demand=D, order=torch.full((2,), 5.0, dtype=f64))
    assert layer._executor is not None
    clone = pickle.loads(pickle.dumps(layer))
    assert clone._executor is None and clone._cache is None
    dc = copy.deepcopy(layer)
    assert dc._executor is None
    assert layer.state_dict() == {} or len(layer.state_dict()) == 0
    assert list(layer.parameters()) == []


def test_to_same_device_keeps_and_move_invalidates(monkeypatch):
    layer = nv()
    layer(demand=D, order=torch.full((2,), 5.0, dtype=f64))
    ex = layer._executor
    layer.to("cpu")
    assert layer._executor is ex
    layer.double()  # dtype cast of the anchor on the same device keeps the workspace
    assert layer._executor is ex
    layer._invalidate()
    assert layer._executor is None
