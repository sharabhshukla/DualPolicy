"""Example C - two products sharing replenishment capacity over several periods.

Units: items, dollars, one period = one day. Horizon T = 8 periods.

Chronology in period t (t = 0 .. T-1), per product i in {a, b}:
  1. Observe: yesterday's demand d[t-1, i] (0 with a flag at t = 0), today's
     leading indicator z[t, i] (signals tomorrow's demand d[t+1, i]) and the
     calendar. Nothing from day t's demand or later is observed.
  2. Learned TARGET: order o[t, i] >= 0, placed now, arrives at the start of
     t + 1 (lead time 1). Hard shared limit o[t, a] + o[t, b] <= C = 30.
  3. Demand d[t, i] is realized. OPTIMIZED ACTION (recourse, free): expedite
     e[t, i] in [0, 5] items delivered immediately at $4 / item.
  4. REALIZED NEXT STATE: net inventory n[t, i] = h[t, i] - k[t, i]
     = n[t-1, i] + o[t-1, i] + e[t, i] - d[t, i]   (backlog k >= 0 carries over).
Costs: purchase $1 / ordered item, holding $0.2 / item / day, backlog
$3 / item / day, expedite $4 / item, convex smoothing 0.05 Σ (o[t] - o[t-1])².
Initial condition: start[i] = n[-1, i] + o[-1, i] (inventory + pipeline).
Terminal treatment: no salvage value; the order placed at T-1 arrives after
the horizon (purchase cost only); end-of-horizon backlog is charged one day.

Policy: a GRU reads the causal feature sequence [B, T, 7] and emits orders
through a feasible mapping total = C * sigmoid(.), split = softmax(.), so the
capacity row is never violated. Hidden state starts at zero for every
trajectory (reset at trajectory boundaries).

Two evaluations are reported separately:
* full-path cost: one cuOpt QP per path with orders fixed by the policy and
  expedites/backlogs chosen with knowledge of the *whole* demand path. This is
  the training objective. Its recourse uses perfect foresight and is NOT an
  implementable policy.
* closed-loop cost: a stage-by-stage rollout. At each period a separate cuOpt
  stage model chooses expedites given only the realized state and today's
  demand (with a linear cost-to-go proxy of $6 per backlogged item), the
  realized next state is passed on, and true costs are accumulated.
The gradient used in training is the target gradient of the full-path value;
it generally differs from the gradient of the realized closed-loop cost.

Shapes: demand_a/demand_b [B, T]; start [B, 2]; order_a/order_b [B, T].
Run:  python examples/logistics.py [--epochs 30] [--seed 0]
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

import dualpolicy as dp

T, C, EMAX = 8, 30.0, 5.0
PURCHASE, HOLD, BACKLOG, EXPEDITE, SMOOTH = 1.0, 0.2, 3.0, 4.0, 0.05
BACKLOG_TO_GO = 6.0  # stage evaluator's cost-to-go proxy per backlogged item
MU = (11.0, 8.0)
PRODUCTS = ("a", "b")


# ----------------------------------------------------------------- templates
def build_full_path_layer(**kw) -> dp.ValueLayer:
    from cuopt.linear_programming.problem import MINIMIZE, Problem

    m = Problem("logistics_full_path")
    o = [[m.addVariable(lb=0.0, name=f"o_{t}_{i}") for i in PRODUCTS] for t in range(T)]
    e = [[m.addVariable(lb=0.0, ub=EMAX, name=f"e_{t}_{i}") for i in PRODUCTS] for t in range(T)]
    h = [[m.addVariable(lb=0.0, name=f"h_{t}_{i}") for i in PRODUCTS] for t in range(T)]
    k = [[m.addVariable(lb=0.0, name=f"k_{t}_{i}") for i in PRODUCTS] for t in range(T)]
    bal = [[None, None] for _ in range(T)]
    for t in range(T):
        for i in range(2):
            lhs = h[t][i] - k[t][i] - e[t][i]
            if t > 0:
                lhs = lhs - h[t - 1][i] + k[t - 1][i] - o[t - 1][i]
            bal[t][i] = m.addConstraint(lhs == 0.0, name=f"balance_{t}_{PRODUCTS[i]}")
        m.addConstraint(o[t][0] + o[t][1] <= C, name=f"capacity_{t}")
    obj = 0.0
    for t in range(T):
        for i in range(2):
            obj = obj + PURCHASE * o[t][i] + HOLD * h[t][i] + BACKLOG * k[t][i] + EXPEDITE * e[t][i]
            if t > 0:
                dlt = o[t][i] - o[t - 1][i]
                obj = obj + SMOOTH * dlt * dlt
    m.setObjective(obj, sense=MINIMIZE)
    demand = {
        f"demand_{p}": dp.affine(T, rhs=[(bal[t][i], t, -1.0) for t in range(T)], accumulate=True)
        for i, p in enumerate(PRODUCTS)
    }
    start = dp.affine(2, rhs=[(bal[0][0], 0, 1.0), (bal[0][1], 1, 1.0)], accumulate=True)
    return dp.compile(
        m,
        inputs={**demand, "start": start},
        targets={
            f"order_{p}": dp.target([o[t][i] for t in range(T)]) for i, p in enumerate(PRODUCTS)
        },
        outputs={
            "expedite": dp.output([e[t][i] for t in range(T) for i in range(2)]),
            "backlog": dp.output([k[t][i] for t in range(T) for i in range(2)]),
        },
        **kw,
    )


def build_stage_layer(**kw) -> dp.ValueLayer:
    """One period. Inputs: net position before expediting (state + arrival -
    demand), previous orders (for smoothing). Targets: today's orders."""
    from cuopt.linear_programming.problem import MINIMIZE, Problem

    m = Problem("logistics_stage")
    o = [m.addVariable(lb=0.0, name=f"o_{i}") for i in PRODUCTS]
    prev = [m.addVariable(lb=-math.inf, name=f"prev_{i}") for i in PRODUCTS]
    e = [m.addVariable(lb=0.0, ub=EMAX, name=f"e_{i}") for i in PRODUCTS]
    h = [m.addVariable(lb=0.0, name=f"h_{i}") for i in PRODUCTS]
    k = [m.addVariable(lb=0.0, name=f"k_{i}") for i in PRODUCTS]
    bal = [
        m.addConstraint(h[i] - k[i] - e[i] == 0.0, name=f"balance_{p}")
        for i, p in enumerate(PRODUCTS)
    ]
    fix_prev = [m.addConstraint(prev[i] == 0.0, name=f"prev_{p}") for i, p in enumerate(PRODUCTS)]
    m.addConstraint(o[0] + o[1] <= C, name="capacity")
    obj = 0.0
    for i in range(2):
        d = o[i] - prev[i]
        obj = (
            obj
            + PURCHASE * o[i]
            + HOLD * h[i]
            + BACKLOG_TO_GO * k[i]
            + EXPEDITE * e[i]
            + SMOOTH * d * d
        )
    m.setObjective(obj, sense=MINIMIZE)
    return dp.compile(
        m,
        inputs={"net": dp.rhs(bal), "prev_order": dp.rhs(fix_prev)},
        targets={"order": dp.target(o)},
        outputs={
            "expedite": dp.output(e),
            "hold": dp.output(h),
            "backlog": dp.output(k),
            "inventory": dp.output([h[i] - k[i] for i in range(2)]),
        },
        **kw,
    )


# ---------------------------------------------------------------------- data
def make_paths(n: int, seed: int) -> dict[str, torch.Tensor]:
    """Seeded paths. z[t] (observed at t) drives d[t+1]."""
    g = np.random.default_rng(seed)
    z = g.normal(size=(n, T + 1, 2))  # index 0 is z[-1], observed before the horizon
    phase = g.uniform(0, 2 * np.pi, size=(n, 1, 1))
    t = np.arange(T)[None, :, None]
    mu = np.array(MU)[None, None, :]
    d = (
        mu
        + 2.0 * np.sin(2 * np.pi * t / 7 + phase)
        + 3.0 * z[:, :T, :]
        + g.normal(0, 1.0, (n, T, 2))
    )
    d = np.maximum(0.0, d)
    start = g.uniform(5.0, 20.0, size=(n, 2))
    return {
        "demand": torch.tensor(d),
        "z": torch.tensor(z[:, 1:, :]),
        "start": torch.tensor(start),
        "phase": torch.tensor(phase[:, 0, 0]),
    }


def features(paths: dict[str, torch.Tensor]) -> torch.Tensor:
    """Causal features [B, T, 7]: lagged demand (2), first-step flag, today's
    indicator (2), calendar sin/cos. Day-t demand is never included."""
    d, z = paths["demand"], paths["z"]
    B = d.shape[0]
    lag = torch.cat([torch.zeros(B, 1, 2, dtype=d.dtype), d[:, :-1, :]], dim=1)
    first = torch.zeros(B, T, 1, dtype=d.dtype)
    first[:, 0, 0] = 1.0
    t = torch.arange(T, dtype=d.dtype)
    cal = torch.stack([torch.sin(2 * math.pi * t / 7), torch.cos(2 * math.pi * t / 7)], -1)
    return torch.cat([lag, first, z, cal.expand(B, T, 2)], dim=-1)


class Normalizer:
    """Feature standardization fitted on training data only (no leakage)."""

    def __init__(self, train_feats: torch.Tensor) -> None:
        flat = train_feats.reshape(-1, train_feats.shape[-1])
        self.mean = flat.mean(0)
        self.std = flat.std(0).clamp_min(1e-6)

    def __call__(self, f: torch.Tensor) -> torch.Tensor:
        return ((f - self.mean) / self.std).float()


class OrderPolicy(torch.nn.Module):
    """Causal GRU -> feasible orders (sum <= C, each >= 0)."""

    def __init__(self, n_in: int = 7, hidden: int = 32) -> None:
        super().__init__()
        self.gru = torch.nn.GRU(n_in, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 3)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:  # [B, T, 7] -> [B, T, 2]
        h, _ = self.gru(feats)  # zero initial state: reset per trajectory
        z = self.head(h)
        total = C * torch.sigmoid(z[..., :1])
        split = torch.softmax(z[..., 1:], dim=-1)
        return (total * split).double()


# ---------------------------------------------------------------- evaluation
def full_path(layer: dp.ValueLayer, paths, orders: torch.Tensor) -> dp.Evaluation:
    return layer(
        demand_a=paths["demand"][..., 0],
        demand_b=paths["demand"][..., 1],
        start=paths["start"],
        order_a=orders[..., 0],
        order_b=orders[..., 1],
    )


def closed_loop(stage: dp.ValueLayer, paths, orders: torch.Tensor) -> dict[str, torch.Tensor]:
    """Stage-by-stage rollout using only realized state and today's demand."""
    d = paths["demand"]
    B = d.shape[0]
    position = paths["start"].clone()  # inventory + pipeline available at t = 0
    prev = orders[:, 0, :]  # no smoothing charge at t = 0
    cost = torch.zeros(B, dtype=torch.float64)
    backlog = torch.zeros(B, dtype=torch.float64)
    expedite = torch.zeros(B, dtype=torch.float64)
    inv_trace = []
    with torch.no_grad():
        for t in range(T):
            net = position - d[:, t, :]
            out = stage(net=net, prev_order=prev, order=orders[:, t, :])
            v = out.values
            cost += (
                PURCHASE * orders[:, t, :]
                + HOLD * v["hold"]
                + BACKLOG * v["backlog"]
                + EXPEDITE * v["expedite"]
                + SMOOTH * (orders[:, t, :] - prev) ** 2
            ).sum(-1)
            backlog += v["backlog"].sum(-1)
            expedite += v["expedite"].sum(-1)
            inv_trace.append(v["inventory"])
            position = v["inventory"] + orders[:, t, :]  # realized next state + arrival
            prev = orders[:, t, :]
    return {
        "cost": cost,
        "backlog_units": backlog,
        "expedite_units": expedite,
        "inventory": torch.stack(inv_trace, 1),
    }


def train(
    epochs: int = 30, seed: int = 0, n_train: int = 512, n_test: int = 256, verbose: bool = True
) -> dict[str, float]:
    torch.manual_seed(seed)
    layer = build_full_path_layer(chunk_size=128)
    stage = build_stage_layer()
    tr, te = make_paths(n_train, seed), make_paths(n_test, seed + 1000)
    norm = Normalizer(features(tr))
    f_tr, f_te = norm(features(tr)), norm(features(te))
    policy = OrderPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        perm = torch.randperm(n_train, generator=gen)
        for s in range(0, n_train, 64):
            idx = perm[s : s + 64]
            batch = {k: v[idx] for k, v in tr.items()}
            opt.zero_grad(set_to_none=True)
            loss = full_path(layer, batch, policy(f_tr[idx])).cost.mean()
            loss.backward()
            opt.step()
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:3d}  full-path train cost {loss.item():8.2f}")

    with torch.no_grad():
        orders = policy(f_te)
        base_orders = (
            torch.tensor(
                [float(tr["demand"][..., i].mean()) for i in range(2)], dtype=torch.float64
            )
            .expand(n_test, T, 2)
            .clone()
        )
        fp = full_path(layer, te, orders)
        cl = closed_loop(stage, te, orders)
        cl_base = closed_loop(stage, te, base_orders)
    return {
        "full_path_train_cost": loss.item(),
        "full_path_test_cost_perfect_foresight_recourse": fp.cost.mean().item(),
        "closed_loop_test_cost": cl["cost"].mean().item(),
        "closed_loop_test_cost_constant_baseline": cl_base["cost"].mean().item(),
        "closed_loop_backlog_units": cl["backlog_units"].mean().item(),
        "closed_loop_backlog_units_baseline": cl_base["backlog_units"].mean().item(),
        "closed_loop_expedite_units": cl["expedite_units"].mean().item(),
        "max_capacity_use": (orders.sum(-1)).max().item(),
        "min_order": orders.min().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for k, v in train(args.epochs, args.seed).items():
        print(f"{k:50s} {v:10.3f}")


if __name__ == "__main__":
    main()
