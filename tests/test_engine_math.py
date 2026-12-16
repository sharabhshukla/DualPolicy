"""Solver-independent math: objective reconstruction, sensitivities, packing.

Uses synthetic canonical models and the test-only Clarabel reference
executor. These tests establish DualPolicy's own math, not cuOpt behaviour.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _models import layer_for, newsvendor_model, random_qp_model
from _reference import solve_reference

import dualpolicy as dp

f64 = torch.float64


def test_newsvendor_contract_with_reference():
    layer = layer_for(newsvendor_model())
    quantity = torch.tensor(5.0, dtype=f64, requires_grad=True)
    out = layer(demand=torch.tensor([3.0, 8.0], dtype=f64), order=quantity.expand(2))
    w = torch.tensor([0.25, 0.75], dtype=f64)
    loss = (w * out.cost).sum()
    loss.backward()
    np.testing.assert_allclose(out.cost.detach().numpy(), [12.0, 31.0], atol=1e-6)
    np.testing.assert_allclose(out.marginal["order"].numpy(), [3.0, -5.0], atol=1e-6)
    assert loss.item() == pytest.approx(26.25, abs=1e-6)
    assert quantity.grad.item() == pytest.approx(-3.0, abs=1e-6)
    np.testing.assert_allclose(out.values["surplus"].numpy(), [2.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(out.values["shortage"].numpy(), [0.0, 3.0], atol=1e-6)


def _direct_value(model, w, u):
    q, k, b, h = model.scenario_data(w[None, :], u[None, :])
    ps = __import__("dualpolicy._packing", fromlist=["build_packed"]).build_packed(model, 1)
    _x, _y, _z, st, obj = solve_reference(ps.P, ps.M, model.m_eq, q[0], b[0], h[0], ps.lb, ps.ub)
    assert st == "optimal"
    return obj + k[0]


@pytest.mark.parametrize("lp", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_values_and_centered_differences(seed, lp):
    model, _const, _ = random_qp_model(seed, lp=lp)
    layer = layer_for(model)
    rng = np.random.default_rng(100 + seed)
    W = rng.uniform(-1, 1, size=(3, 3))
    U = rng.uniform(-0.2, 0.2, size=(3, 2))
    out = layer(w=torch.tensor(W), u=torch.tensor(U))
    for s in range(3):
        v = _direct_value(model, W[s], U[s])
        assert out.cost[s].item() == pytest.approx(v, rel=1e-7, abs=1e-7)
    if lp:
        return  # LP derivatives checked at verified smooth points elsewhere
    for s in range(3):
        for j in range(2):
            for eps in (1e-3, 1e-4):
                e = np.zeros(2)
                e[j] = eps
                fd = (
                    _direct_value(model, W[s], U[s] + e) - _direct_value(model, W[s], U[s] - e)
                ) / (2 * eps)
                g = out.marginal["u"][s, j].item()
                assert g == pytest.approx(fd, rel=1e-4, abs=1e-4)


def test_constant_offset_and_affine_target_constant():
    """Targets are 'a·x + const == u'; b0 holds -const exactly once."""
    model, const, _ = random_qp_model(3)
    layer = layer_for(model)
    W = np.zeros((1, 3))
    U = np.array([[0.05, -0.1]])
    out = layer(w=torch.tensor(W), u=torch.tensor(U))
    x = out.values["x"].numpy()[0]
    A_target = model.A.toarray()[-2:]
    np.testing.assert_allclose(A_target @ x + const, U[0], atol=1e-7)
    # objective includes k0 = 1.5
    val = 0.5 * x @ model.P @ x + model.q0 @ x + 1.5
    assert out.cost.item() == pytest.approx(val, abs=1e-7)


@pytest.mark.parametrize("B", [1, 2, 7, 33])
@pytest.mark.parametrize("chunk", [None, 1, 3, 5])
def test_packing_matches_individual(B, chunk):
    model, _, _ = random_qp_model(5)
    rng = np.random.default_rng(B)
    W = torch.tensor(rng.uniform(-1, 1, size=(B, 3)))
    U = torch.tensor(rng.uniform(-0.2, 0.2, size=(B, 2)))
    packed = layer_for(model, chunk_size=chunk)(w=W, u=U)
    single = [layer_for(model)(w=W[i : i + 1], u=U[i : i + 1]) for i in range(B)]
    np.testing.assert_allclose(
        packed.cost.detach().numpy(), [s.cost.item() for s in single], rtol=1e-7, atol=1e-7
    )
    np.testing.assert_allclose(
        packed.marginal["u"].numpy(),
        np.vstack([s.marginal["u"].numpy() for s in single]),
        rtol=1e-5,
        atol=1e-6,
    )
    expected_chunks = (
        (B,) if chunk is None else tuple(min(chunk, B - s) for s in range(0, B, chunk))
    )
    assert packed.info.chunk_sizes == expected_chunks
    assert sum(packed.info.chunk_sizes) == B


def test_permutation_and_repetition_invariance():
    model, _, _ = random_qp_model(6)
    rng = np.random.default_rng(0)
    W = torch.tensor(rng.uniform(-1, 1, size=(5, 3)))
    U = torch.tensor(rng.uniform(-0.2, 0.2, size=(5, 2)))
    layer = layer_for(model, chunk_size=2)
    base = layer(w=W, u=U)
    perm = torch.tensor([3, 0, 4, 1, 2])
    p = layer(w=W[perm], u=U[perm])
    np.testing.assert_allclose(p.cost.detach().numpy(), base.cost.detach().numpy()[perm], rtol=1e-7)
    # repeating a scenario leaves its mean gradient invariant
    u1 = U[:1].clone().requires_grad_(True)
    layer(w=W[:1], u=u1).cost.mean().backward()
    u3 = U[:1].clone().requires_grad_(True)
    layer(w=W[:1].expand(3, 3), u=u3.expand(3, 2)).cost.mean().backward()
    np.testing.assert_allclose(u1.grad.numpy(), u3.grad.numpy(), rtol=1e-6, atol=1e-8)


def test_changing_batch_sizes_and_cache_bound():
    model, _, _ = random_qp_model(7)
    layer = layer_for(model, chunk_size=4, max_cached_chunk_sizes=2)
    rng = np.random.default_rng(1)
    for B in (1, 4, 6, 9, 3, 4):
        W = torch.tensor(rng.uniform(-1, 1, size=(B, 3)))
        U = torch.tensor(rng.uniform(-0.2, 0.2, size=(B, 2)))
        out = layer(w=W, u=U)
        assert out.cost.shape == (B,)
        assert len(layer._cache.sizes()) <= 2


def test_lp_kink_subgradient():
    """Newsvendor at demand == order: V is kinked; marginal must be a valid
    subgradient in [-5, 3] (one-sided slopes), not a forced central value."""
    layer = layer_for(newsvendor_model())
    out = layer(demand=torch.tensor([5.0], dtype=f64), order=torch.tensor([5.0], dtype=f64))
    g = out.marginal["order"].item()
    assert -5.0 - 1e-6 <= g <= 3.0 + 1e-6
    v0 = out.cost.item()
    for d in (-0.5, 0.5, 2.0):
        vd = layer(
            demand=torch.tensor([5.0], dtype=f64), order=torch.tensor([5.0 + d], dtype=f64)
        ).cost.item()
        assert vd >= v0 + g * d - 1e-6  # subgradient inequality (convex in u)


def test_marginals_are_detached_snapshots():
    layer = layer_for(newsvendor_model())
    u = torch.tensor([5.0, 5.0], dtype=f64, requires_grad=True)
    out1 = layer(demand=torch.tensor([3.0, 8.0], dtype=f64), order=u)
    m1 = out1.marginal["order"].clone()
    out2 = layer(demand=torch.tensor([8.0, 3.0], dtype=f64), order=u)
    assert not out1.marginal["order"].requires_grad
    torch.testing.assert_close(out1.marginal["order"], m1)
    with pytest.raises(TypeError):
        out1.marginal["order"] = m1  # read-only mapping
    # delayed backward of the first forward uses its own sensitivities
    (out1.cost.sum()).backward()
    torch.testing.assert_close(u.grad, torch.tensor([3.0, -5.0], dtype=f64), atol=1e-6, rtol=0)
    del out2


def test_info_fields():
    layer = layer_for(newsvendor_model(), chunk_size=1)
    out = layer(
        demand=torch.tensor([3.0, 8.0, 5.5], dtype=f64), order=torch.full((3,), 5.0, dtype=f64)
    )
    info = out.info
    assert isinstance(info, dp.SolveInfo)
    assert info.batch_size == 3 and info.solve_count == 3 and info.chunk_sizes == (1, 1, 1)
    assert len(info.chunk_statuses) == 3
    assert info.max_primal_residual < 1e-6
    with pytest.raises(AttributeError):
        info.batch_size = 4  # frozen
