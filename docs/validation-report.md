# Validation report: DualPolicy 0.2.0 (published to PyPI 2026-12-16)

The implementation was validated as 0.1.0a2 and renumbered to 0.2.0 (MIT
license, project URLs, two typing-only fixes for numpy 2.5 stubs). The 0.2.0
distributions were rebuilt and re-verified on the same hardware; rows below marked
0.2.0 come from that re-run. Benchmark JSON files record the 0.1.0a2 build that
was timed.

Date: 2026-12-16. Everything below was run on one machine. "GPU evidence" means
an actual NVIDIA cuOpt solve on the GPU. CPU-reference results (test-only
Clarabel oracle or synthetic test doubles) are labelled separately and are
**not** GPU evidence.

## Environment

| item | value |
|---|---|
| GPU | NVIDIA RTX 500 Ada Generation Laptop GPU, 4 GB, compute capability 8.9 |
| driver | 620.85.02 (CUDA UMD 13.5) |
| OS | Fedora, Linux 7.3.8-300.fc45.x86_64 |
| Python (dev, clean env) | 3.13.11 |
| torch | 2.15.0+cu132 (`torch.cuda.is_available() == True`) |
| cuOpt | cuopt-cu13 26.10.1 (`cuopt.__version__ == "26.10.01"`) |
| numpy / scipy | 2.4.6 / 1.18.1 |
| CPU oracle (tests only) | clarabel 0.11.1 |
| solver method | cuOpt barrier, crossover off, default presolve, time limit 120 s |

## Distributions

`dist/dualpolicy-0.2.0-py3-none-any.whl` and `dist/dualpolicy-0.2.0.tar.gz`; checksums in
`dist/SHA256SUMS` (kept outside the sdist, which contains this report).

* Built from a clean copy of the tree (no envs, IDE files or caches) with
  `python -m build` (backend uv_build 0.13.15).
* `twine check --strict`: PASSED for both.
* Wheel rebuilt from the sdist: identical file list. Rebuilding the wheel from
  unchanged sources reproduced the same sha256.
* Wheel contents: `dualpolicy/*.py` and `py.typed` only. Sdist: sources, tests,
  examples, benchmark, docs, acceptance script. Neither contains caches,
  binaries, raw data, local paths or credentials. The author name and email come
  from the original scaffold metadata.
* Clean env (Python 3.13.11): `pip check` reports no broken requirements;
  `dualpolicy` is imported from site-packages; `cvxpy`, `osqp`, `scs` and `highspy`
  are absent.
* Requirements: `numpy>=2.0`, `scipy>=1.13`, `torch>=2.6`; extra
  `cu13 = cuopt-cu13>=26.10,<26.12`. No CVXPY, OSQP, SCS, HiGHS or Clarabel.

## Test results

| suite | where | passed | failed | skipped | notes |
|---|---|---|---|---|---|
| ruff check / ruff format --check / mypy | dev env | clean | 0 | – | 15 source files type-checked |
| 0.2.0 full suite, dev env (editable), `DUALPOLICY_REQUIRE_GPU=1` | real GPU + CPU | 136 | 0 | 0 | 28 GPU-marked tests, 108 CPU/native |
| 0.2.0 full suite **from the sdist**, against the **installed wheel** in a clean env, outside the tree, `DUALPOLICY_REQUIRE_GPU=1` | real GPU + CPU | 136 | 0 | 0 | an earlier run found one test assuming a checkout (`test_version_single_source`); fixed |
| CPU suite on **minimum versions**: Python 3.11.14, torch 2.6.0+cpu, numpy 2.0.2, scipy 1.13.1, no cuOpt, installed wheel (run before the real unbounded-LP GPU test was added) | CPU only (CPU reference / test doubles) | 80 | 0 | 27 | 26 native tests skip (cuOpt not importable), 1 needs CUDA; `DUALPOLICY_REQUIRE_GPU=1` correctly refuses to start |
| acceptance_newsvendor.py (0.2.0 installed wheel, run outside the tree) | real GPU | PASS | – | – | costs [12, 31], marginals [3, −5], weighted 26.25, grad −3 |
| `dualpolicy-doctor` (clean env) | real GPU | OK | – | – | cost 4.0, grad −1.0 as expected |
| CI workflows (`.github/workflows`) | GitHub | – | – | – | **not run** (no remote; not pushed) |
| other GPUs/drivers, cuopt-cu12, Python 3.12/3.14 | – | – | – | – | **not run** |

## Acceptance gates on real cuOpt (GPU evidence)

| gate | expected | measured | discrepancy |
|---|---|---|---|
| retail LP costs | 12, 31 | 12.0, 31.0 | 0 (printed to 1e-6) |
| retail marginals | +3, −5 | 3.0, −5.0 | 0 |
| centered differences of each slope (ε = 1e-2, 1e-3) | +3, −5 | within 1e-4 | < 1e-4 |
| weighted cost / shared gradient | 26.25 / −3 | 26.25 / −3.0 | 0 |
| affine target `min x²`, `2x+7=u`, u=13 | x=3, V=9, dV/du=3 | 3, 9, 3 | < 1e-4 |
| quadratic convention `x²+xy+2y²+4` at (2,3) | V=32, ∇=[7,14] | 32, [7,14] | < 1e-4; constant separately 28; independent native `Problem.solve()` 32 |
| hydrogen LP, prices [40,100] / [40,20] | 430, −3 / 230, +1 | 430.0000, −3.0000 / 230.0000, 1.0000 | < 1e-4 |
| hydrogen wear benchmark (independent coupled cuOpt QP) | 369.75; 600 / 460 kg | 369.7500; 599.99999 / 460.00000 | < 1e-5 |
| hydrogen learned policy (300 steps, seed 0) | ≥ 369.75 | 370.27; 598.75 / 459.97 kg | +0.14 % (learned, not hardcoded) |
| wind `==` (with spill) vs `<=` formulations | equal | equal | < 1e-4 cost, < 1e-3 marginal |
| raw cuOpt dual = dV/d(rhs) (finite difference) | equal | equal | < 1e-4 |
| packed vs separate cuOpt solves (LP and QP, ragged 3/3/1) | equal | equal | < 1e-6 rel. cost |
| packed cuOpt vs Clarabel oracle (same compiled data) | equal | equal | cost < 1e-6, QP marginals < 1e-4 |
| QP marginals vs centered differences (two step sizes) | equal | equal | < 1e-3 |
| LP marginals at random points | subgradient inequality | holds | – |
| sequence reuse vs fresh (price → wind → target → original) | equal | equal | cost < 1e-8 rel., marginals < 1e-6; raw x/dual ≈ 1e-12 |

## Examples (real cuOpt, seed 0)

| example | policy | baseline | result |
|---|---|---|---|
| A retail newsvendor, 2000 train / 2000 held-out | MLP (6→32→1, Softplus) | best constant order (5/8 quantile) | held-out mean cost **23.26** vs **30.86** (mean-demand order 31.18), 40 epochs |
| B hydrogen storage | MLP on first-hour price only | analytic non-anticipative benchmark | **370.27** vs 369.75 |
| C two-product logistics, T=8, 512 train / 256 held-out | GRU | constant orders at mean demand | closed-loop **176.81** vs **211.78**; backlog units 0.74 vs 1.36; max capacity use 25.5 ≤ 30; full-path perfect-foresight value 173.30 (not implementable) |

## Performance (real GPU)

See `docs/runtime.md` for the table. In summary, packing raised training-step
throughput 16–103× over one-scenario-at-a-time solves on these small models
(median step 10.26 s → 0.641 s for logistics T=24 at B=256; 0.732 s → 0.0071 s for
the newsvendor at B=256).
Opt-in sequence reuse added 1.45–1.67× on QPs and was 2.3× slower on a tiny LP.
Every timed mode was first validated numerically (gaps ≤ 2e-7).

## Remaining risks and gaps

* **Single hardware point.** One laptop GPU, one driver, cuOpt 26.10.1, CUDA 13.
  cuopt-cu12 and data-centre GPUs are unverified.
* **cuOpt internals.** Row coefficients are read from `Constraint.vindex_coeff_dict`.
  The dual sign and the "no ½" objective convention are pinned by GPU tests and
  would catch a change, but a future cuOpt could break the reader. It fails
  loudly if attributes vanish.
* **Barrier accuracy is certified for packed sums**, so per-scenario
  complementarity loosens with K (normalization documented in `docs/numerics.md`).
* **Infeasible/unbounded QPs** are only detected by the time limit (cuOpt 26.10).
* **LP degeneracy**: returned multipliers are valid subgradients, not unique.
* **Convexity certification** of large non-diagonally-dominant Hessians uses
  Lanczos and may refuse a convex model rather than accept it unverified.
* **CI**: the CPU workflow passes on GitHub (lint, dist, tests on 3.11/3.13). The
  GPU workflow is manual-only (Actions → gpu → Run workflow) and needs a
  self-hosted `gpu-trusted` runner. The release workflow
  published 0.2.0 from GitHub Release `v0.2.0` (build and CPU tests passed first).
* **Release status**: on PyPI; the uploaded wheel and sdist have the same SHA-256
  as the locally verified files. A fresh environment installed
  `dualpolicy[cu13]==0.2.0` from PyPI and passed `dualpolicy-doctor` and the
  acceptance script on the GPU. See RELEASING.md.
