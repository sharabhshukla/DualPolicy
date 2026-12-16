"""Example B - hydrogen storage with an electrolyser (two hours).

Units: hydrogen in kg, power in MW (one-hour periods, so MW == MWh per
period), prices in $/MWh.

Physics per hour t (t = 1, 2):
    power p_t = grid_t + renew_t,      0 <= p_t <= 10 MW
    renew_t + spill_t == wind_t        (renewables are free; spill >= 0)
    storage_t = storage_{t-1} + 20 * p_t - 100     (20 kg per MWh, 100 kg delivered)
    storage_0 = 500 kg, storage_2 == 500 kg (terminal requirement)
Cost: Σ price_t * grid_t  [+ 0.25 * Σ p_t²: a *toy* wear proxy, quadratic case only]

The time-varying renewable limit ``renew_t <= wind_t`` is written as the
equality ``renew_t + spill_t == wind_t`` so that wind enters only an equality
right-hand side (the form cuOpt's barrier sequence reuse can update); the two
formulations are compared in tests/test_examples.py.

Bindings: prices -> dp.linear_cost on the grid variables (vector [B, 2]);
wind -> dp.rhs on the wind rows ([B, 2]); the policy target is the first-hour
storage level storage_1 (scalar [B]).

Chronology: the first-hour target is chosen knowing only the first-hour price.
The second-hour price is revealed afterwards and only the optimizer's recourse
(hour-2 power) may use it. The policy therefore receives price_1 only.

Fixtures (no wear, wind [3, 0], target 550 kg):
    prices [40, 100] -> cost 430, marginal -3 $/kg (store less)
    prices [40,  20] -> cost 230, marginal +1 $/kg (store more)
Quadratic benchmark (wear 0.25 Σ p², four equally likely price paths with
first price 40 or 80 and second price 100 or 20): the best non-anticipative
targets are 600 kg (price 40) and 460 kg (price 80) with expected cost 369.75.

Run:  python examples/hydrogen.py [--steps 300] [--seed 0]
"""

from __future__ import annotations

import argparse
import itertools

import torch

import dualpolicy as dp

S0, DELIVERY, YIELD, PMAX = 500.0, 100.0, 20.0, 10.0
WIND = (3.0, 0.0)


def build_template(wear: float = 0.0, wind_as_equality: bool = True):
    from cuopt.linear_programming.problem import MINIMIZE, Problem

    m = Problem("hydrogen")
    grid = [m.addVariable(lb=0.0, name=f"grid_{t}") for t in (1, 2)]
    renew = [m.addVariable(lb=0.0, name=f"renew_{t}") for t in (1, 2)]
    store = [m.addVariable(lb=0.0, name=f"storage_{t}") for t in (1, 2)]
    power = [grid[t] + renew[t] for t in range(2)]
    wind_rows = []
    for t in range(2):
        if wind_as_equality:
            spill = m.addVariable(lb=0.0, name=f"spill_{t + 1}")
            wind_rows.append(m.addConstraint(renew[t] + spill == WIND[t], name=f"wind_{t + 1}"))
        else:
            wind_rows.append(m.addConstraint(renew[t] <= WIND[t], name=f"wind_{t + 1}"))
        m.addConstraint(power[t] <= PMAX, name=f"pmax_{t + 1}")
    m.addConstraint(store[0] - YIELD * power[0] == S0 - DELIVERY, name="balance_1")
    m.addConstraint(store[1] - store[0] - YIELD * power[1] == -DELIVERY, name="balance_2")
    m.addConstraint(store[1] == S0, name="terminal")
    obj = 40.0 * grid[0] + 100.0 * grid[1]  # placeholder prices (replaced by bindings)
    if wear:
        obj = obj + wear * (power[0] * power[0] + power[1] * power[1])
    m.setObjective(obj, sense=MINIMIZE)
    return m, {"grid": grid, "wind_rows": wind_rows, "store": store, "power": power}


def build_layer(wear: float = 0.0, wind_as_equality: bool = True, **kw) -> dp.ValueLayer:
    m, h = build_template(wear, wind_as_equality)
    return dp.compile(
        m,
        inputs={"price": dp.linear_cost(h["grid"]), "wind": dp.rhs(h["wind_rows"])},
        targets={"storage_1": dp.target(h["store"][0])},
        outputs={"power": dp.output(h["power"])},
        **kw,
    )


def lp_fixtures(layer: dp.ValueLayer | None = None) -> dict[str, list[float]]:
    layer = layer or build_layer()
    prices = torch.tensor([[40.0, 100.0], [40.0, 20.0]], dtype=torch.float64)
    target = torch.full((2,), 550.0, dtype=torch.float64, requires_grad=True)
    out = layer(
        price=prices, wind=torch.tensor([WIND, WIND], dtype=torch.float64), storage_1=target
    )
    out.cost.sum().backward()
    return {
        "cost": out.cost.tolist(),
        "marginal": out.marginal["storage_1"].tolist(),
        "grad": target.grad.tolist(),
    }


PATHS = [(p1, p2) for p1, p2 in itertools.product((40.0, 80.0), (100.0, 20.0))]


def benchmark_scenario_tree(wear: float = 0.25) -> tuple[float, dict[float, float]]:
    """Independent check: one coupled cuOpt QP over all four paths with
    non-anticipativity (paths sharing price_1 share storage_1). Solved with
    cuOpt's own modeling API, not with DualPolicy."""
    from cuopt.linear_programming.problem import MINIMIZE, Problem
    from cuopt.linear_programming.solver_settings import SolverSettings

    m = Problem("tree")
    first = {p1: m.addVariable(lb=0.0, name=f"s1_{int(p1)}") for p1 in (40.0, 80.0)}
    obj = 0.0
    for k, (p1, p2) in enumerate(PATHS):
        g = [m.addVariable(lb=0.0, name=f"g{t}_{k}") for t in range(2)]
        r = [m.addVariable(lb=0.0, ub=WIND[t], name=f"r{t}_{k}") for t in range(2)]
        s2 = m.addVariable(lb=0.0, name=f"s2_{k}")
        pw = [g[t] + r[t] for t in range(2)]
        for t in range(2):
            m.addConstraint(pw[t] <= PMAX, name=f"pmax{t}_{k}")
        m.addConstraint(first[p1] - YIELD * pw[0] == S0 - DELIVERY, name=f"b1_{k}")
        m.addConstraint(s2 - first[p1] - YIELD * pw[1] == -DELIVERY, name=f"b2_{k}")
        m.addConstraint(s2 == S0, name=f"term_{k}")
        obj = obj + 0.25 * (p1 * g[0] + p2 * g[1] + wear * (pw[0] * pw[0] + pw[1] * pw[1]))
    m.setObjective(obj, sense=MINIMIZE)
    settings = SolverSettings()
    settings.set_parameter("log_to_console", False)
    m.solve(settings)
    return float(m.ObjValue), {p1: float(v.getValue()) for p1, v in first.items()}


def train(steps: int = 300, seed: int = 0, verbose: bool = True) -> dict[str, float]:
    """Learn storage_1 = f(price_1) from sampled price paths."""
    torch.manual_seed(seed)
    layer = build_layer(wear=0.25)
    policy = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    opt = torch.optim.Adam(policy.parameters(), lr=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    gen = torch.Generator().manual_seed(seed)
    s0 = torch.tensor(S0, dtype=torch.float64)

    def target_of(price1: torch.Tensor, incoming: torch.Tensor) -> torch.Tensor:
        # Reachable first-hour storage given the incoming state:
        # [incoming - 100, incoming - 100 + 20 * PMAX]; sigmoid keeps it feasible.
        z = policy(((price1 - 60.0) / 20.0).float().unsqueeze(-1)).squeeze(-1).double()
        return incoming - DELIVERY + YIELD * PMAX * torch.sigmoid(z)

    for step in range(steps):
        idx = torch.randint(0, 4, (64,), generator=gen)
        prices = torch.tensor(PATHS, dtype=torch.float64)[idx]
        wind = torch.tensor(WIND, dtype=torch.float64).expand(64, 2)
        opt.zero_grad(set_to_none=True)
        out = layer(price=prices, wind=wind, storage_1=target_of(prices[:, 0], s0.expand(64)))
        loss = out.cost.mean()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and step % 100 == 0:
            print(f"step {step:4d}  mean cost {loss.item():9.3f}")

    with torch.no_grad():
        prices = torch.tensor(PATHS, dtype=torch.float64)
        targets = target_of(prices[:, 0], s0.expand(4))
        exp_cost = (
            layer(
                price=prices,
                wind=torch.tensor(WIND, dtype=torch.float64).expand(4, 2),
                storage_1=targets,
            )
            .cost.mean()
            .item()
        )
    return {
        "expected_cost": exp_cost,
        "target_price40": targets[0].item(),
        "target_price80": targets[2].item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    fx = lp_fixtures()
    print(
        "LP fixtures (target 550 kg): prices [40,100] -> cost {:.4f}, marginal {:.4f} $/kg;"
        " prices [40,20] -> cost {:.4f}, marginal {:.4f} $/kg".format(
            fx["cost"][0], fx["marginal"][0], fx["cost"][1], fx["marginal"][1]
        )
    )
    val, firsts = benchmark_scenario_tree()
    print(f"scenario-tree benchmark (independent cuOpt QP): {val:.4f}, targets {firsts}")
    res = train(args.steps, args.seed)
    print(
        f"learned policy: expected cost {res['expected_cost']:.4f} (benchmark 369.75), "
        f"targets {res['target_price40']:.2f} kg @40, {res['target_price80']:.2f} kg @80"
    )


if __name__ == "__main__":
    main()
