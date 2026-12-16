"""Cross-domain examples: fixtures, independent checks and causality."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import hydrogen
import logistics
import newsvendor

f64 = torch.float64


# ------------------------------------------------------------------ retail
@pytest.mark.gpu
def test_newsvendor_contract_and_training():
    c = newsvendor.contract_check(newsvendor.build_layer())
    assert c["cost_0"] == pytest.approx(12, abs=1e-4) and c["cost_1"] == pytest.approx(31, abs=1e-4)
    assert c["marginal_0"] == pytest.approx(3, abs=1e-4) and c["marginal_1"] == pytest.approx(
        -5, abs=1e-4
    )
    assert c["weighted_cost"] == pytest.approx(26.25, abs=1e-4) and c["grad"] == pytest.approx(
        -3, abs=1e-4
    )
    res = newsvendor.train(epochs=8, n_train=1000, n_test=1000, verbose=False)
    assert res["test_cost_mlp"] < res["test_cost_quantile"]


def test_newsvendor_features_exclude_same_day_demand():
    x, d = newsvendor.make_data(500, 3)
    # no feature is (an affine function of) the realized demand
    for j in range(x.shape[1]):
        r = np.corrcoef(x[:, j].double().numpy(), d.numpy())[0, 1]
        assert abs(r) < 0.95


# ---------------------------------------------------------------- hydrogen
@pytest.mark.gpu
def test_hydrogen_lp_fixtures():
    fx = hydrogen.lp_fixtures()
    np.testing.assert_allclose(fx["cost"], [430.0, 230.0], atol=1e-4)
    np.testing.assert_allclose(fx["marginal"], [-3.0, 1.0], atol=1e-4)
    np.testing.assert_allclose(fx["grad"], [-3.0, 1.0], atol=1e-4)


@pytest.mark.gpu
def test_hydrogen_wind_equality_matches_inequality():
    eq = hydrogen.build_layer(wear=0.25)
    ineq = hydrogen.build_layer(wear=0.25, wind_as_equality=False)
    prices = torch.tensor([[40.0, 100.0], [80.0, 20.0], [55.0, 55.0]], dtype=f64)
    wind = torch.tensor([[3.0, 0.0], [1.0, 4.0], [0.0, 2.5]], dtype=f64)
    tgt = torch.tensor([550.0, 470.0, 520.0], dtype=f64)
    a = eq(price=prices, wind=wind, storage_1=tgt)
    b = ineq(price=prices, wind=wind, storage_1=tgt)
    np.testing.assert_allclose(a.cost.numpy(), b.cost.numpy(), atol=1e-4)
    np.testing.assert_allclose(
        a.marginal["storage_1"].numpy(), b.marginal["storage_1"].numpy(), atol=1e-3
    )


@pytest.mark.gpu
def test_hydrogen_quadratic_benchmark_independent():
    val, firsts = hydrogen.benchmark_scenario_tree()
    assert val == pytest.approx(369.75, abs=1e-3)
    assert firsts[40.0] == pytest.approx(600.0, abs=1e-3)
    assert firsts[80.0] == pytest.approx(460.0, abs=1e-3)
    # the same benchmark through DualPolicy at the analytic targets
    layer = hydrogen.build_layer(wear=0.25)
    prices = torch.tensor(hydrogen.PATHS, dtype=f64)
    tg = torch.tensor([600.0, 600.0, 460.0, 460.0], dtype=f64)
    out = layer(
        price=prices, wind=torch.tensor(hydrogen.WIND, dtype=f64).expand(4, 2), storage_1=tg
    )
    assert out.cost.mean().item() == pytest.approx(369.75, abs=1e-3)


@pytest.mark.gpu
@pytest.mark.slow
def test_hydrogen_learned_policy_near_benchmark():
    res = hydrogen.train(steps=300, verbose=False)
    assert res["expected_cost"] == pytest.approx(369.75, rel=0.01)
    assert res["expected_cost"] >= 369.75 - 1e-3  # cannot beat the non-anticipative optimum
    assert res["target_price40"] > res["target_price80"]


@pytest.mark.gpu
def test_hydrogen_gradient_direction_flips():
    fx = hydrogen.lp_fixtures()
    assert fx["grad"][0] < 0 < fx["grad"][1]  # high 2nd price: store less; low: store more


# --------------------------------------------------------------- logistics
def _policy():
    torch.manual_seed(0)
    return logistics.OrderPolicy()


def test_logistics_shared_prefix_leaves_early_targets_unchanged():
    paths = logistics.make_paths(2, 5)
    paths = {k: v.clone() for k, v in paths.items()}
    k = 4
    for key in ("demand", "z"):
        paths[key][1, :k] = paths[key][0, :k]  # identical history up to k
    paths["start"][1] = paths["start"][0]
    paths["demand"][1, k:] += 7.0  # different unobserved suffix
    paths["z"][1, k:] -= 2.0
    feats = logistics.features(paths).float()
    orders = _policy()(feats)
    # orders at t <= k-1 use features 0..k-1 only (feature at t includes d[t-1], z[t])
    torch.testing.assert_close(orders[0, :k], orders[1, :k])
    assert not torch.allclose(orders[0, k:], orders[1, k:])


def test_logistics_features_are_causal():
    paths = logistics.make_paths(1, 9)
    f0 = logistics.features(paths)
    for t in range(logistics.T):
        p2 = {k: v.clone() for k, v in paths.items()}
        p2["demand"][:, t:] += 5.0  # change demand from day t on
        f1 = logistics.features(p2)
        torch.testing.assert_close(f0[:, : t + 1], f1[:, : t + 1])  # day-t features unchanged


def test_logistics_hidden_state_reset_and_batch_independence():
    paths = logistics.make_paths(5, 11)
    feats = logistics.features(paths).float()
    pol = _policy()
    together = pol(feats)
    alone = torch.cat([pol(feats[i : i + 1]) for i in range(5)])
    # float32 GRU kernels round differently for different batch sizes (~1e-6);
    # a leak between trajectories would show up at O(1) scale.
    torch.testing.assert_close(together, alone, rtol=1e-5, atol=1e-5)
    orders = together
    assert torch.all(orders >= 0) and torch.all(orders.sum(-1) <= logistics.C + 1e-9)


@pytest.mark.gpu
def test_logistics_closed_loop_state_feedback_and_ordering():
    paths = logistics.make_paths(16, 21)
    orders = torch.rand(16, logistics.T, 2, dtype=f64) * 14
    stage = logistics.build_stage_layer()
    layer = logistics.build_full_path_layer()
    cl = logistics.closed_loop(stage, paths, orders)
    fp = logistics.full_path(layer, paths, orders)
    # perfect-foresight recourse is a lower bound on any causal recourse
    assert torch.all(fp.cost <= cl["cost"] + 1e-4)
    # state feedback: inventory recursion with realized expedites
    inv = cl["inventory"]
    position = paths["start"]
    for t in range(logistics.T):
        net = position - paths["demand"][:, t]
        assert torch.all(inv[:, t] >= net - 1e-6)  # expedites only add stock
        assert torch.all(inv[:, t] <= net + logistics.EMAX + 1e-6)
        position = inv[:, t] + orders[:, t]
    # full-path expedites respect their bounds; backlog non-negative
    assert torch.all(fp.values["expedite"] >= -1e-7) and torch.all(
        fp.values["expedite"] <= logistics.EMAX + 1e-7
    )
    assert torch.all(fp.values["backlog"] >= -1e-7)


@pytest.mark.gpu
@pytest.mark.slow
def test_logistics_training_beats_baseline():
    res = logistics.train(epochs=6, n_train=256, n_test=128, verbose=False)
    assert res["closed_loop_test_cost"] < res["closed_loop_test_cost_constant_baseline"]
    assert (
        res["full_path_test_cost_perfect_foresight_recourse"] <= res["closed_loop_test_cost"] + 1e-4
    )
    assert res["max_capacity_use"] <= logistics.C + 1e-9 and res["min_order"] >= 0
