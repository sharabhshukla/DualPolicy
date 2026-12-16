"""Failure normalization with test-double executors (CPU)."""

from __future__ import annotations

import builtins

import numpy as np
import pytest
import torch
from _models import layer_for, newsvendor_model
from _reference import ReferenceExecutor

import dualpolicy as dp
from dualpolicy._engine import PackedSolution

f64 = torch.float64


class Faulty(ReferenceExecutor):
    """Wraps the reference executor and corrupts results on demand."""

    def __init__(self, mode, bad_demand=None):
        super().__init__()
        self.mode = mode
        self.bad_demand = bad_demand

    def solve(self, packed, q, b, h, offset, options):
        if self.mode == "bad_scenario":
            # scenario-major b: [balance_0, target_0, balance_1, target_1, ...]
            demands = b.reshape(packed.K, packed.m_eq)[:, 0]
            if np.any(demands == self.bad_demand):
                return PackedSolution("infeasible", "PrimalInfeasible")
            return super().solve(packed, q, b, h, offset, options)
        status = {
            "infeasible": ("infeasible", "PrimalInfeasible"),
            "unbounded": ("unbounded", "DualInfeasible"),
            "ambiguous": ("infeasible_or_unbounded", "UnboundedOrInfeasible"),
            "timelimit": ("failed", "TimeLimit"),
            "oom": ("out_of_memory", "OutOfMemory"),
        }.get(self.mode)
        if status:
            return PackedSolution(*status)
        sol = super().solve(packed, q, b, h, offset, options)
        if self.mode == "no_duals":
            sol.y = None
        elif self.mode == "short_duals":
            sol.z = sol.z[:-1] if sol.z.size else np.zeros(1)
            sol.y = sol.y[:-1]
        elif self.mode == "nan_duals":
            sol.y = sol.y.copy()
            sol.y[0] = np.nan
        elif self.mode == "nan_primal":
            sol.x = sol.x.copy()
            sol.x[0] = np.nan
        elif self.mode == "corrupt_primal":
            sol.x = sol.x + 0.5
        elif self.mode == "corrupt_dual":
            sol.y = sol.y + 0.5
        elif self.mode == "wrong_objective":
            sol.objective = sol.objective + 10.0
        return sol


def make(mode, **kw):
    layer = layer_for(newsvendor_model(), **kw)
    layer._executor = Faulty(mode, **({"bad_demand": 99.0} if mode == "bad_scenario" else {}))
    return layer


ARGS = {"demand": torch.tensor([3.0, 8.0], dtype=f64), "order": torch.full((2,), 5.0, dtype=f64)}


@pytest.mark.parametrize(
    "mode, exc, status",
    [
        ("infeasible", dp.InfeasibleError, "PrimalInfeasible"),
        ("unbounded", dp.UnboundedError, "DualInfeasible"),
        ("ambiguous", dp.SolverFailedError, "UnboundedOrInfeasible"),
        ("timelimit", dp.SolverFailedError, "TimeLimit"),
        ("oom", dp.SolverMemoryError, "OutOfMemory"),
        ("no_duals", dp.DualUnavailableError, "Solved"),
        ("short_duals", dp.DualUnavailableError, "Solved"),
        ("nan_duals", dp.DualUnavailableError, "Solved"),
        ("nan_primal", dp.NumericalAccuracyError, "Solved"),
        ("corrupt_primal", dp.NumericalAccuracyError, "Solved"),
        ("corrupt_dual", dp.NumericalAccuracyError, "Solved"),
        ("wrong_objective", dp.NumericalAccuracyError, "Solved"),
    ],
)
def test_failure_normalization(mode, exc, status):
    layer = make(mode)
    q = torch.tensor(5.0, dtype=f64, requires_grad=True)
    with pytest.raises(exc) as info:
        layer(demand=ARGS["demand"], order=q.expand(2))
    err = info.value
    assert isinstance(err, dp.SolveError) and isinstance(err, dp.DualPolicyError)
    assert err.status == status
    assert err.chunk == (0, 2)
    assert q.grad is None  # no partial gradients


def test_one_bad_scenario_isolated_by_bisection_and_recovery():
    demand = torch.tensor([3.0, 8.0, 99.0, 4.0, 5.0, 6.0, 7.0], dtype=f64)
    order = torch.full((7,), 5.0, dtype=f64)
    layer = make("bad_scenario", chunk_size=4, diagnose_failures=True)
    with pytest.raises(dp.InfeasibleError) as info:
        layer(demand=demand, order=order)
    assert info.value.chunk == (0, 4)
    assert info.value.scenarios == (2,)
    assert "original batch indices [2]" in str(info.value)
    # without diagnostics: chunk only, no fabricated per-scenario status
    layer2 = make("bad_scenario", chunk_size=4)
    with pytest.raises(dp.InfeasibleError) as info2:
        layer2(demand=demand, order=order)
    assert info2.value.scenarios is None
    # recovery: the same layer works on good data afterwards
    good = demand.clone()
    good[2] = 4.5
    out = layer(demand=good, order=order)
    assert out.cost.shape == (7,)
    assert out.cost[0].item() == pytest.approx(12.0, abs=1e-6)


def test_missing_cuopt_is_reported(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "cuopt" or name.startswith("cuopt."):
            raise ImportError("No module named 'cuopt' (simulated)")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from dualpolicy._cuopt import CuOptExecutor

    with pytest.raises(dp.SolverUnavailableError, match="dualpolicy\\[cu13\\]"):
        CuOptExecutor()
    layer = dp.ValueLayer(newsvendor_model())
    with pytest.raises(dp.SolverUnavailableError):
        layer(**ARGS)
    assert isinstance(dp.SolverUnavailableError("x"), ImportError)


def test_rejected_result_discards_reuse_workspace():
    layer = make("corrupt_primal")
    discarded = []
    layer._executor.discard_workspace = discarded.append
    with pytest.raises(dp.NumericalAccuracyError):
        layer(**ARGS)
    assert discarded == [2]
