"""Reproducible DualPolicy benchmark.

Compares, on identical compiled models and acceptance thresholds:
  * one-at-a-time : cuOpt, one scenario per solve (chunk_size=1)
  * packed        : cuOpt, block-diagonal packing (chunk_size=--chunk)
  * packed+reuse  : packed, plus native barrier sequence reuse
                    (SolverOptions(sequence_reuse=True)); the policy changes
                    targets every step, so every repetition is an update.

Numerical agreement of the two modes is validated before any timing.

Measured (median and p95 over --reps timed repetitions after --warmup):
  compile_s     cold dp.compile (template snapshot + sparse maps), once
  first_call_s  first forward incl. cuOpt import/initialisation, once
  assemble_s    host data assembly + packed-structure lookup (SolveInfo)
  solve_s       wall time inside cuOpt Solve calls incl. host->device
                staging done by cuOpt (SolveInfo.solve_seconds)
  extract_s     value / sensitivity extraction and numerical checks
  backward_s    loss.backward() through the layer (+ policy)
  step_s        full training step: policy forward, layer, backward, AdamW
  throughput    scenarios per second of a full training step
Host<->device transfers inside cuOpt are not separately observable through
its Python API and are included in solve_s. Memory: peak_rss_mb is the
process high-water resident set size (getrusage); gpu_used_mb is device-wide
used memory reported by NVML after the run (all processes, includes cuOpt and
the CUDA context; PyTorch allocator statistics would NOT cover cuOpt).

Usage:
  python benchmarks/bench.py --model logistics --size 8 --batch 256 --chunk 64 --reps 5 --seed 0
  python benchmarks/bench.py --model newsvendor --batch 1024 --chunk 256
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

import dualpolicy as dp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))


def build(model: str, size: int, chunk: int | None):
    if model == "newsvendor":
        import newsvendor

        layer = newsvendor.build_layer(chunk_size=chunk)

        def data(B, g):
            return {"demand": torch.tensor(g.gamma(9.0, 1.2, B))}, {"order": (B,)}
    elif model == "logistics":
        import logistics

        logistics.T = size
        layer = logistics.build_full_path_layer(chunk_size=chunk)

        def data(B, g):
            p = logistics.make_paths(B, int(g.integers(1 << 30)))
            return (
                {
                    "demand_a": p["demand"][..., 0],
                    "demand_b": p["demand"][..., 1],
                    "start": p["start"],
                },
                {"order_a": (B, size), "order_b": (B, size)},
            )
    else:
        raise SystemExit(f"unknown model {model}")
    return layer, data


def pct(xs, q):
    return float(np.percentile(np.asarray(xs), q))


def run(args) -> dict:
    g = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    packed, data = build(args.model, args.size, args.chunk)
    compile_s = time.perf_counter() - t0
    single = packed.with_options(chunk_size=1)
    reuse = packed.with_options(sequence_reuse=True)
    inputs, tshapes = data(args.batch, g)
    targets = {k: (torch.rand(*s, dtype=torch.float64) * 8 + 2) for k, s in tshapes.items()}

    t0 = time.perf_counter()
    out_p = packed(**inputs, **targets)
    first_call_s = time.perf_counter() - t0
    out_s = single(**inputs, **targets)
    gap = float((out_p.cost - out_s.cost).abs().max() / (1 + out_s.cost.abs().max()))
    if gap > 1e-6:
        raise SystemExit(f"validation failed: packed vs one-at-a-time scaled cost gap {gap:.2e}")
    reuse(**inputs, **targets)  # create workspaces, then validate an update
    targets2 = {k: v * 1.01 for k, v in targets.items()}
    out_r, out_p2 = reuse(**inputs, **targets2), packed(**inputs, **targets2)
    gap_r = float((out_r.cost - out_p2.cost).abs().max() / (1 + out_p2.cost.abs().max()))
    if gap_r > 1e-6 or not all(m == "sequence-update" for m in out_r.info.workspace_modes):
        raise SystemExit(
            f"validation failed: reuse gap {gap_r:.2e}, modes {out_r.info.workspace_modes}"
        )

    results = {}
    n_targets = sum(int(np.prod(s[1:])) if len(s) > 1 else 1 for s in tshapes.values())
    for mode, layer in (("one-at-a-time", single), ("packed", packed), ("packed+reuse", reuse)):
        if mode == "one-at-a-time" and args.batch > args.max_single:
            results[mode] = {"skipped": f"batch > --max-single ({args.max_single})"}
            continue
        policy = torch.nn.Linear(4, n_targets).double()
        opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)
        feats = torch.randn(args.batch, 4, dtype=torch.float64)
        rec = {k: [] for k in ("assemble_s", "solve_s", "extract_s", "backward_s", "step_s")}
        for rep in range(args.warmup + args.reps):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            raw = policy(feats).abs() + 2.0
            tg, off = {}, 0
            for k, s in tshapes.items():
                w = int(np.prod(s[1:])) if len(s) > 1 else 1
                tg[k] = raw[:, off : off + w].reshape(s)
                off += w
            out = layer(**inputs, **tg)
            tb = time.perf_counter()
            out.cost.mean().backward()
            backward = time.perf_counter() - tb
            opt.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step = time.perf_counter() - ts
            if rep >= args.warmup:
                rec["assemble_s"].append(out.info.assemble_seconds)
                rec["solve_s"].append(out.info.solve_seconds)
                rec["extract_s"].append(out.info.extract_seconds)
                rec["backward_s"].append(backward)
                rec["step_s"].append(step)
        summary = {k: {"median": statistics.median(v), "p95": pct(v, 95)} for k, v in rec.items()}
        summary["throughput_scenarios_per_s"] = args.batch / summary["step_s"]["median"]
        summary["solve_count_per_step"] = out.info.solve_count
        results[mode] = summary

    gpu_used = None
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_used = pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
        gpu_name = pynvml.nvmlDeviceGetName(h)
    except Exception:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    import cuopt

    return {
        "args": vars(args),
        "versions": {
            "dualpolicy": dp.__version__,
            "cuopt": cuopt.__version__,
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
        "hardware": {"gpu": gpu_name, "cpu": platform.processor() or platform.machine()},
        "problem_size": dict(packed.problem_size),
        "validation_scaled_cost_gap": gap,
        "validation_reuse_scaled_cost_gap": gap_r,
        "compile_s": compile_s,
        "first_call_s": first_call_s,
        "modes": results,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "gpu_used_mb_device_wide": gpu_used,
        "sample_count": args.reps,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="logistics", choices=["newsvendor", "logistics"])
    ap.add_argument("--size", type=int, default=8, help="periods for logistics")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--max-single", type=int, default=256, help="skip one-at-a-time mode above this batch size"
    )
    ap.add_argument("--out", type=Path, default=None, help="write JSON here")
    args = ap.parse_args()
    res = run(args)
    text = json.dumps(res, indent=2, default=str)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
