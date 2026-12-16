"""``dualpolicy-doctor``: report the environment and run one tiny real cuOpt solve."""

from __future__ import annotations

import platform
import sys


def main() -> int:
    from . import __version__

    print(f"dualpolicy {__version__}")
    print(f"python     {sys.version.split()[0]} ({platform.platform()})")
    ok = True
    try:
        import torch

        cuda = torch.cuda.is_available()
        print(
            f"torch      {torch.__version__} (built for CUDA {torch.version.cuda}); "
            f"CUDA available: {cuda}"
        )
        if cuda:
            print(f"           device 0: {torch.cuda.get_device_name(0)}")
    except Exception as exc:  # pragma: no cover - diagnostic output only
        ok = False
        print(f"torch      FAILED: {exc}")
    try:
        import cuopt

        print(f"cuopt      {cuopt.__version__} ({cuopt.__file__})")
    except Exception as exc:
        print(f"cuopt      NOT IMPORTABLE: {type(exc).__name__}: {exc}")
        print(
            "           Install: pip install 'dualpolicy[cu13]' --extra-index-url "
            "https://pypi.nvidia.com  (match the CUDA major version of your driver)"
        )
        return 1
    try:
        import torch
        from cuopt.linear_programming.problem import MINIMIZE, Problem

        import dualpolicy as dp

        m = Problem("doctor")
        x = m.addVariable(lb=0.0, name="x")
        s = m.addVariable(lb=0.0, name="s")
        row = m.addConstraint(x + s >= 0.0, name="need")
        m.setObjective(x * x + 3 * s, sense=MINIMIZE)
        layer = dp.compile(m, inputs={"need": dp.rhs(row)}, targets={"x": dp.target(x)})
        xt = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
        out = layer(need=torch.tensor([2.0], dtype=torch.float64), x=xt)
        out.cost.sum().backward()
        assert xt.grad is not None
        expect_cost, expect_grad = 1.0 + 3.0, 2.0 - 3.0
        good = (
            abs(out.cost.item() - expect_cost) < 1e-6 and abs(xt.grad.item() - expect_grad) < 1e-6
        )
        print(
            f"solve      cost={out.cost.item():.6f} (expect {expect_cost}), "
            f"grad={xt.grad.item():.6f} (expect {expect_grad}) -> {'OK' if good else 'MISMATCH'}"
        )
        print(f"           {out.info.solver}, method={out.info.method}")
        ok = ok and good
    except Exception as exc:
        print(f"solve      FAILED: {type(exc).__name__}: {exc}")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
