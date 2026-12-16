# Releasing (maintainer runbook)

Publication is **automated but release-gated**: `.github/workflows/release.yml`
uploads only when a GitHub Release is published or the workflow is run
manually. As of 2026-12-16 nothing has been uploaded and the name `dualpolicy`
is unclaimed on PyPI and TestPyPI.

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

## Automated release (`.github/workflows/release.yml`)

Builds the universal wheel (`py3-none-any`) and sdist on Linux, checks them
(`twine check --strict`, wheel-from-sdist, tag == version), runs the CPU test
suite against the built wheel on Python 3.11 and 3.13, then uploads with PyPI
**Trusted Publishing** (OIDC). No API token is stored anywhere.

| trigger | uploads to |
|---|---|
| publish a GitHub Release tagged `v<version>` (e.g. `v0.1.0a2`) | PyPI |
| Actions → release → Run workflow → `testpypi` (default) | TestPyPI |
| Actions → release → Run workflow → `pypi` | PyPI |

Pushes and pull requests never upload.

### One-time setup (maintainer)

1. **PyPI**: https://pypi.org/manage/account/publishing/ → *Add a new pending
   publisher*: project `dualpolicy`, owner `sharabhshukla`, repository
   `DualPolicy`, workflow `release.yml`, environment `pypi`.
2. **TestPyPI** (optional, recommended for a dry run): same at
   https://test.pypi.org/manage/account/publishing/ with environment `testpypi`.
3. **GitHub**: Settings → Environments → create `pypi` (add yourself as a
   required reviewer so every upload needs an approval click) and `testpypi`.
4. Resolve the blockers above (at least the license) before the first real
   upload. PyPI versions are immutable: a version can never be re-uploaded.

### Releasing

1. Bump `version` in `pyproject.toml`, update `CHANGELOG.md`, merge to `main`.
2. Optional dry run: run the workflow with `testpypi`, then
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple dualpolicy==<version>`.
3. Create a GitHub Release with tag `v<version>` and publish it. Approve the
   `pypi` environment deployment when prompted.
