# Decision log (departures from the build specification and notable choices)

1. **No alpha sources were present.** The checkout was a `uv init` scaffold
   (`version = "0.1.0"`, `requires-python >= 3.15`, a hello-world `main`), with
   no `starter/`, archive, tests or `acceptance_newsvendor.py`. DualPolicy was
   implemented from the contract. `acceptance_newsvendor.py` was created from
   addendum Section 2.
2. **Version.** Built and validated as `0.1.0a2`; renumbered to **`0.2.0`** by the
   maintainer for the first public release (MIT license chosen at the same time).
   Historical note: the scaffold's `0.1.0` was uv's placeholder and was never
   released. The contract targets the alpha series, so `0.1.0a2` was chosen even
   though it sorts below `0.1.0` under PEP 440; `0.2.0` resolves that ordering.
3. **Python ≥ 3.11 instead of ≥ 3.15.** CVXPY (original plan) had no cp315 wheels,
   and cuOpt 26.10 supports Python ≤ 3.14. `.python-version` is now 3.13. The
   scaffold's `.venv` (3.15) was left untouched; development used `.envs/`.
4. **Build backend kept as `uv_build`** (the user's choice). The version's single
   source is `pyproject.toml`, read at runtime through `importlib.metadata`.
5. **Console script.** The scaffold's `dualpolicy = dualpolicy:main` hello world
   was replaced by `dualpolicy-doctor` (environment and solver diagnosis).
6. **Native cuOpt frontend (addendum).** The CVXPY frontend was implemented first
   in outline only. On receiving the addendum it was replaced before release with
   native bindings. CVXPY appears nowhere in the package, dependencies or docs
   (except migration notes).
7. **Row reading uses `Constraint.vindex_coeff_dict`.** There is no public
   read-only per-row sparse accessor, and `Problem.getCSR()` mutates the
   template's DataModel cache. The access is isolated in `_native.py` and fails
   with a clear error if the attribute is missing.
8. **Barrier for LPs too.** Barrier is the only cuOpt method for QPs. Using it for
   LPs as well gives one dual convention and interior multipliers, which are valid
   subgradients at degenerate points.
9. **No solver-tolerance option.** Measured: `CUOPT_*_TOLERANCE` parameters did
   not change barrier results (1e-8 to 1e-10 gave identical residuals); in the
   source checkout, barrier uses fixed internal 1e-8 relative tolerances. The
   option was removed rather than shipping a knob with no effect.
10. **Chunk-aware complementarity normalization.** Barrier certifies the packed
    problem, so per-scenario complementarity is normalized by
    `max(own scale, chunk-average scale)`. See `docs/numerics.md`. This was a
    real false failure found by the examples at K = 64 and K = 256, not a
    tolerance loosened to pass a test.
11. **Default `time_limit = 120 s`.** cuOpt 26.10 barrier does not detect
    infeasible or unbounded QPs (measured: it runs to the time limit). Without a
    finite default, a bad target would hang training.
12. **Inputs requiring grad are rejected**, not silently detached. This is the
    contract's "expose no misleading gradient".
13. **Sequence reuse is opt-in.** It was verified correct, but it is slower on a
    tiny LP (measured). It is gated on the installed cuOpt exposing
    `update_rhs`, `update_linear_objective` and `CUOPT_SEQUENCE_SOLVE`.
14. **Variable bounds stay native** (not converted to rows). Bound multipliers
    are recomputed independently as `r = Px+q+Aᵀy+Gᵀz` and checked for sign and
    complementarity, so cuOpt's reduced costs are not trusted blindly.
15. **No CuPy/DLPack path.** Host staging is explicit. No GPU residency is claimed.
16. **Maximization is rejected**, not silently negated, to avoid sign confusion
    in reported costs and marginals.
17. **The hydrogen example's renewable limit** is written as
    `renew + spill == wind` (an equality rhs, reuse-friendly), and its equivalence
    with `renew <= wind` is tested.
18. **MIT license** (maintainer decision), declared with PEP 639 metadata
    (`license = "MIT"`, `license-files`) and no license classifier, since PEP 639
    disallows combining the two.
