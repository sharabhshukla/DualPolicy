"""Example A - retail order quantity under uncertainty (newsvendor LP).

Problem (one scenario = one store-day; units: items and dollars)
    order    q >= 0   items bought before demand is known   ($2 / item)
    surplus  s >= 0   unsold items                           ($1 / item disposal)
    shortage u >= 0   unmet demand                           ($7 / item lost margin)
    q + u - s == demand

The order is the policy *target*; demand is *recourse information*: it is
revealed after ordering and only enters the optimization (surplus/shortage are
the optimizer's recourse). The cost of a scenario is
    V(demand, q) = 2 q + max(q - demand, 0) + 7 max(demand - q, 0).

Features must contain only information available when the order is placed
(calendar, promotion flag, yesterday's sales, a price index, ...). Feeding the
realized demand of the same day would let the policy "order" the answer and
the trained model would fail in deployment.

Shapes: features [B, 6] float32, demand [B] float64, order [B].
Baselines: (i) the exact two-scenario contract check, (ii) the best constant
order = the empirical 5/8 critical-ratio quantile of training demand
(F(q*) = (7 - 2) / (7 + 1) = 5/8), compared out of sample with an MLP.

Run:  python examples/newsvendor.py [--epochs 40] [--seed 0]
Requires NVIDIA cuOpt and a CUDA GPU (all solves use cuOpt).
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import dualpolicy as dp

CRITICAL_RATIO = 5.0 / 8.0


def build_layer(chunk_size: int | None = 256) -> dp.ValueLayer:
    from cuopt.linear_programming.problem import MINIMIZE, Problem

    model = Problem("newsvendor")
    q = model.addVariable(lb=0.0, name="order")
    s = model.addVariable(lb=0.0, name="surplus")
    u = model.addVariable(lb=0.0, name="shortage")
    balance = model.addConstraint(q + u - s == 0.0, name="demand_balance")
    model.setObjective(2 * q + s + 7 * u, sense=MINIMIZE)
    return dp.compile(
        model,
        inputs={"demand": dp.rhs(balance)},
        targets={"order": dp.target(q)},
        chunk_size=chunk_size,
    )


def contract_check(layer: dp.ValueLayer) -> dict[str, float]:
    """The exact two-scenario contract: costs 12/31, marginals +3/-5, grad -3."""
    quantity = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
    out = layer(demand=torch.tensor([3.0, 8.0], dtype=torch.float64), order=quantity.expand(2))
    weights = torch.tensor([0.25, 0.75], dtype=torch.float64)
    loss = (weights * out.cost).sum()
    loss.backward()
    return {
        "cost_0": out.cost[0].item(),
        "cost_1": out.cost[1].item(),
        "marginal_0": out.marginal["order"][0].item(),
        "marginal_1": out.marginal["order"][1].item(),
        "weighted_cost": loss.item(),
        "grad": quantity.grad.item(),
    }


def make_data(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded synthetic store-days. Features are known at order time."""
    g = np.random.default_rng(seed)
    weekday = g.integers(0, 7, n)
    promo = (g.uniform(size=n) < 0.2).astype(float)
    price_idx = g.normal(1.0, 0.1, n)
    yesterday = g.gamma(9.0, 1.2, n)  # yesterday's sales (observed)
    temperature = g.normal(0.0, 1.0, n)
    base = 8.0 + 3.0 * np.sin(2 * np.pi * weekday / 7) + 6.0 * promo - 5.0 * (price_idx - 1.0)
    base += 0.3 * (yesterday - 10.8) + 1.0 * temperature
    demand = np.maximum(0.0, base + g.normal(0.0, 1.5 + 0.5 * promo, n))
    feats = np.stack(
        [
            np.sin(2 * np.pi * weekday / 7),
            np.cos(2 * np.pi * weekday / 7),
            promo,
            (price_idx - 1.0) / 0.1,
            (yesterday - 10.8) / 3.6,
            temperature,
        ],
        axis=1,
    )
    return torch.tensor(feats, dtype=torch.float32), torch.tensor(demand, dtype=torch.float64)


def train(
    epochs: int = 40, seed: int = 0, n_train: int = 2000, n_test: int = 2000, verbose: bool = True
) -> dict[str, float]:
    torch.manual_seed(seed)
    layer = build_layer()
    x_tr, d_tr = make_data(n_train, seed)
    x_te, d_te = make_data(n_test, seed + 1)  # held-out data from a different seed

    policy = torch.nn.Sequential(
        torch.nn.Linear(6, 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, 1),
        torch.nn.Softplus(),
    )
    with torch.no_grad():  # start near the average demand (a reasonable prior)
        policy[2].bias.fill_(float(d_tr.mean()))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2)
    loader = DataLoader(
        TensorDataset(x_tr, d_tr),
        batch_size=256,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    for epoch in range(epochs):
        for features, realized_demand in loader:
            optimizer.zero_grad(set_to_none=True)
            proposed_order = policy(features).squeeze(-1)
            evaluation = layer(demand=realized_demand, order=proposed_order)
            loss = evaluation.cost.mean()
            loss.backward()
            optimizer.step()
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:3d}  train cost {loss.item():8.3f}")

    with torch.no_grad():
        learned = layer(demand=d_te, order=policy(x_te).squeeze(-1)).cost.mean().item()
        q_const = float(np.quantile(d_tr.numpy(), CRITICAL_RATIO))
        constant = layer(demand=d_te, order=torch.full_like(d_te, q_const)).cost.mean().item()
        mean_order = (
            layer(demand=d_te, order=torch.full_like(d_te, float(d_tr.mean()))).cost.mean().item()
        )
    return {
        "test_cost_mlp": learned,
        "test_cost_quantile": constant,
        "test_cost_mean_order": mean_order,
        "quantile_order": q_const,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    check = contract_check(build_layer())
    print("contract check:", {k: round(v, 6) for k, v in check.items()})
    res = train(args.epochs, args.seed)
    print(f"held-out mean cost  MLP policy        : {res['test_cost_mlp']:.3f}")
    print(
        f"held-out mean cost  5/8-quantile order : {res['test_cost_quantile']:.3f} "
        f"(q = {res['quantile_order']:.2f})"
    )
    print(f"held-out mean cost  mean-demand order  : {res['test_cost_mean_order']:.3f}")


if __name__ == "__main__":
    main()
