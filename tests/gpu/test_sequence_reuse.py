"""Native cuOpt barrier sequence reuse (opt-in) vs fresh solves, real GPU."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import dualpolicy as dp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import hydrogen
import newsvendor

pytestmark = pytest.mark.gpu
f64 = torch.float64


def capture_fd(fn):
    sys.stdout.flush()
    r, w = os.pipe()
    saved = os.dup(1)
    os.dup2(w, 1)
    os.close(w)
    try:
        res = fn()
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
    chunks = []
    while True:
        data = os.read(r, 1 << 16)
        if not data:
            break
        chunks.append(data)
    os.close(r)
    return res, b"".join(chunks).decode(errors="ignore")


def sequence():
    base_p = torch.tensor([[40.0, 100.0], [80.0, 20.0], [55.0, 70.0]], dtype=f64)
    base_w = torch.tensor([[3.0, 0.0], [1.0, 4.0], [2.0, 1.0]], dtype=f64)
    base_t = torch.tensor([550.0, 470.0, 520.0], dtype=f64)
    return [
        (base_p, base_w, base_t),
        (base_p * 1.3, base_w, base_t),  # prices (linear objective)
        (base_p * 1.3, base_w * 0.5, base_t),  # wind (rhs)
        (base_p * 1.3, base_w * 0.5, base_t - 20.0),  # targets (rhs)
        (base_p, base_w, base_t),  # back to the original data
    ]


def test_reuse_matches_fresh_and_actually_reuses():
    fresh = hydrogen.build_layer(wear=0.25)
    reuse = hydrogen.build_layer(
        wear=0.25, options=dp.SolverOptions(sequence_reuse=True, log_to_console=True)
    )
    modes, logs = [], []
    for p, w, t in sequence():
        tr = t.clone().requires_grad_(True)
        a, log = capture_fd(lambda tr=tr, p=p, w=w: reuse(price=p, wind=w, storage_1=tr))
        b = fresh(price=p, wind=w, storage_1=t)
        a.cost.sum().backward()
        modes.append(a.info.workspace_modes)
        logs.append(log)
        np.testing.assert_allclose(a.cost.detach().numpy(), b.cost.numpy(), rtol=1e-8, atol=1e-7)
        np.testing.assert_allclose(
            a.marginal["storage_1"].numpy(), b.marginal["storage_1"].numpy(), rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            tr.grad.numpy(), b.marginal["storage_1"].numpy(), rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(a.values["power"].numpy(), b.values["power"].numpy(), atol=1e-5)
    assert modes[0] == ("sequence-first",)
    assert all(m == ("sequence-update",) for m in modes[1:])
    assert all("reusing cache" in log for log in logs[1:]), "cuOpt did not report cache reuse"
    assert "reusing cache" not in logs[0]
    assert fresh(
        price=sequence()[0][0], wind=sequence()[0][1], storage_1=sequence()[0][2]
    ).info.workspace_modes == ("fresh",)


def test_reuse_ragged_chunks_and_failure_invalidation():
    layer = hydrogen.build_layer(
        wear=0.25, options=dp.SolverOptions(sequence_reuse=True, chunk_size=2, time_limit=5.0)
    )
    ref = hydrogen.build_layer(wear=0.25, chunk_size=2)
    p = torch.tensor([[40.0, 100.0], [80.0, 20.0], [55.0, 70.0]], dtype=f64)
    w = torch.tensor([[3.0, 0.0]] * 3, dtype=f64)
    t = torch.tensor([550.0, 470.0, 520.0], dtype=f64)
    first = layer(price=p, wind=w, storage_1=t)
    assert first.info.workspace_modes == ("sequence-first", "sequence-first")  # K = 2 and K = 1
    second = layer(price=p * 0.9, wind=w, storage_1=t + 5)
    assert second.info.workspace_modes == ("sequence-update", "sequence-update")
    np.testing.assert_allclose(
        second.cost.numpy(), ref(price=p * 0.9, wind=w, storage_1=t + 5).cost.numpy(), rtol=1e-8
    )
    # unreachable target (storage_1 > 600 needs > 10 MW): QP barrier hits the time limit
    with pytest.raises(dp.SolveError):
        layer(price=p, wind=w, storage_1=torch.tensor([550.0, 470.0, 900.0], dtype=f64))
    after = layer(price=p, wind=w, storage_1=t)
    assert after.info.workspace_modes[0] == "sequence-update"  # K = 2 chunk was fine
    assert after.info.workspace_modes[1] == "sequence-first"  # failed K = 1 workspace dropped
    np.testing.assert_allclose(after.cost.numpy(), first.cost.numpy(), rtol=1e-8)


def test_reuse_lp_and_device_move():
    layer = newsvendor.build_layer().with_options(sequence_reuse=True)
    ref = newsvendor.build_layer()
    for d in ([3.0, 8.0], [4.0, 9.0], [3.0, 8.0]):
        dd = torch.tensor(d, dtype=f64)
        o = torch.full((2,), 5.0, dtype=f64)
        a, b = layer(demand=dd, order=o), ref(demand=dd, order=o)
        np.testing.assert_allclose(a.cost.numpy(), b.cost.numpy(), atol=1e-6)
        np.testing.assert_allclose(
            a.marginal["order"].numpy(), b.marginal["order"].numpy(), atol=1e-6
        )
    if torch.cuda.is_available():
        layer.to("cuda")
        assert layer._executor is None  # workspaces dropped on device change
        out = layer(
            demand=torch.tensor([3.0, 8.0], dtype=f64, device="cuda"),
            order=torch.full((2,), 5.0, dtype=f64, device="cuda"),
        )
        assert out.info.workspace_modes == ("sequence-first",)
