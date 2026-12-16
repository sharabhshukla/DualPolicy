# Releasing (maintainer runbook)

Publication is **disabled**. Nothing has been uploaded to PyPI or TestPyPI. No
project name has been registered.

## Release blockers (maintainer decisions)

1. **License.** None has been chosen, so no LICENSE file or license metadata
   exists. Add one before any distribution.
2. **Project URLs / maintainer metadata.** Homepage, repository and issue tracker
   are not set. The author entry comes from the original scaffold.
3. **Name ownership.** Check whether `dualpolicy` is free on PyPI and register it
   under the maintainer's account. Availability does not imply ownership.
4. **Version.** `0.1.0a2` sorts below the scaffold's `0.1.0` (never released);
   confirm. See docs/decision-log.md.
5. **GPU validation on release hardware.** Run the strict GPU suite on the
   target GPU and driver (one laptop GPU has been validated so far).

## Steps

```bash
git clean -xdf -e .envs                     # clean tree
python -m build                             # sdist + wheel
python -m twine check --strict dist/*
python -m build --wheel --outdir /tmp/fromsdist dist/dualpolicy-*.tar.gz  # wheel from sdist
python -m venv /tmp/rel && /tmp/rel/bin/pip install dist/*.whl "cuopt-cu13==26.10.*" pytest clarabel \
    --extra-index-url https://pypi.nvidia.com
cd /tmp && /tmp/rel/bin/python -m pip check && /tmp/rel/bin/dualpolicy-doctor
/tmp/rel/bin/python /path/to/acceptance_newsvendor.py
DUALPOLICY_REQUIRE_GPU=1 /tmp/rel/bin/python -m pytest /path/to/tests -m gpu -p no:cacheprovider
```

Publishing uses PyPI **Trusted Publishing** via `.github/workflows/release.yml`.
It triggers only on a manually dispatched run from a protected tag in the
`pypi` environment with required reviewers. It uses `id-token: write`, has no
stored API tokens, and its publish step is disabled (`if: false`) until the
blockers above are resolved.
