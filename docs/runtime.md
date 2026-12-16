# Runtime: cuOpt interface, data residency, batching, reuse

## Interface used

* **Model authors:** cuOpt's native Python modeling API
  (`cuopt.linear_programming.problem.Problem`). DualPolicy reads it once at
  `dp.compile` through public accessors plus each row's `vindex_coeff_dict`. The
  public `getCSR()` is avoided because it rebuilds the template's internal
  DataModel cache. The template is never modified; this is tested. Edit it and
  recompile to change structure.
* **Solves:** the local low-level `cuopt.linear_programming.DataModel` and
  `Solve(data_model, settings)`, barrier method, crossover off. `BatchSolve`
  (deprecated) is not used. No server, cloud account or credentials are required.
  Tested release: cuOpt 26.10.1 (`cuopt-cu13`). All version-specific reading
  lives in `src/dualpolicy/_native.py` and `_cuopt.py`.

## Where data lives

* Compile time: sparse maps and fixed structure as host SciPy CSR matrices.
* Each forward: scenario data is assembled on the **host** in NumPy float64 and
  handed to cuOpt. cuOpt copies it to the GPU internally, and primal and dual
  vectors come back to the host. **Host staging remains.** No GPU residency,
  zero-copy, DLPack or CuPy path is claimed or used.
* Costs and marginals are created on the layer's device. With `layer.to("cuda")`
  and CUDA policies, `out.cost` and gradients are CUDA tensors (tested). The
  solver data path is the same as on CPU.

## Batching

Each chunk of `K` independent scenarios is one block-diagonal problem
(`I_K ⊗ P`, `[I_K ⊗ A; I_K ⊗ G]`, tiled bounds; scenario-major variables;
all equality rows before all inequality rows). Its objective is the unweighted
sum of scenario objectives. Each scenario's value is reconstructed from its own
`x`, `P`, `q` and `k`, and the sum is checked against the solver's reported
objective. `chunk_size` bounds memory. Ragged final chunks are exact. Packed
structures are cached per chunk size with LRU eviction (`max_cached_chunk_sizes`).
32-bit sparse index overflow is rejected before allocation. Coupled scenarios
must be modelled as one template; they are never split.

## Sequence reuse (opt-in)

`SolverOptions(sequence_reuse=True)` keeps one cuOpt `DataModel` per chunk size
with `sequence_solve` on. Later calls update only the linear objective
(`update_linear_objective`) and right-hand sides (`update_rhs`), which are the
only quantities DualPolicy ever changes. So the matrix, quadratic term, row senses
and bounds stay fixed, as cuOpt requires. The objective offset is not updatable,
so the solver sees offset 0 and DualPolicy adds it back. A workspace is dropped
after any non-optimal solve, on device moves and on eviction. If cuOpt refuses an
update, DualPolicy solves fresh and records the reason in
`SolveInfo.workspace_modes`.

Verified on 26.10.1 (tests/gpu/test_sequence_reuse.py):

* cuOpt's log reports `reusing cache` on every update.
* Through price → wind → target changes and a return to the original data,
  costs, marginals, gradients and primal outputs match fresh solves (primal and
  dual agree to about 1e-12 in the raw probe).
* Ragged chunks keep separate workspaces, and a failed chunk's workspace is
  rebuilt.

Whether reuse pays off depends on the model. On the benchmark below it improved
QP training-step throughput by 1.45–1.67×, but made a tiny LP 2.3× slower. That is
why it is opt-in.

## Concurrency, devices, serialization, lifetime

* A layer holds no trainable parameters. Save policy weights separately; a layer
  is rebuilt from its template by calling `dp.compile` again.
* `forward` takes a per-layer lock. Use separate layer instances for parallel
  solves. Solver workspaces are instance-local.
* `.to(device)` to a different device, `copy.deepcopy` and pickling drop the
  workspace, and it is rebuilt lazily. CUDA handles are never serialized.
* `import dualpolicy` never imports cuOpt or initialises CUDA.

## Measured performance (RTX 500 Ada Laptop GPU, 4 GB; cuOpt 26.10.01; torch 2.15.0+cu132; Python 3.13.11)

`python benchmarks/bench.py --model <m> --size <T> --batch <B> --chunk <K> --reps 7 --seed 0`.
Values are medians of 7 timed repetitions after 1 warm-up. Full JSON, including
p95, is in `benchmarks/results/`. Numerical agreement (packed vs one-at-a-time,
reuse vs packed) is checked before timing.

| model (vars/eq/ineq per scenario) | B | K | one-at-a-time step (s) | packed step (s) | packed + reuse step (s) |
|---|---|---|---|---|---|
| newsvendor (3/2/0) | 256 | 256 | 0.732 | 0.0071 | 0.0162 |
| logistics T=8 (64/32/8) | 128 | 64 | 4.350 | 0.175 | 0.120 |
| logistics T=8 | 512 | 128 | skipped | 0.461 | 0.276 |
| logistics T=24 (192/96/24) | 256 | 256 | 10.26 | 0.641 | 0.410 |

Solver time dominates every step. Host assembly, extraction and backward each
take at most a few milliseconds. These numbers are for this laptop GPU only; no
speedup is extrapolated to other hardware and no chunk size is recommended
beyond these measurements.
