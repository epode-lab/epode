# Development conventions

The same in every Epode repository, so that a contributor who knows one knows all of them.

## Environment

- **Python 3.10 to 3.12.** CI runs 3.10 and 3.12. Code may not need a newer version.
- **One install command per repository:** `pip install -e ".[dev]"`. The package's metadata is in `pyproject.toml`; a
  repository of run scripts that is not a package says so in its README and lists what the scripts need in `requirements/`.
- **The CPU test suite needs no GPU, no model weights and no network.** Tests that need any of them are in their own files
  and skip themselves when the resource is missing; CI then checks that the resource is there, so a skip cannot hide a failure.
- **Caches and scratch files** stay out of the repository (`.gitignore`); no machine-specific paths in code that is meant to
  be reused.

## Code

- **Lint:** `ruff check .`, configured in `pyproject.toml` (line length 160; rules `E`, `F`, `W`, `I`, `B`). Records of past
  runs that are kept as they were are excluded by path, and the exclusion is written down.
- **Tests:** `python -m pytest`. A fix for a defect comes with a test that fails without the fix.
- **Version:** one place per package (`__version__`, read by `pyproject.toml`). A release tag `vX.Y.Z` must equal that
  version; CI refuses a tag that does not.
- **Changes** that a user would notice are written in `CHANGELOG.md` under the version they ship in.

## Safety defaults

These are the defaults; each can be turned off explicitly, never implicitly.

- **Code from outside does not run by default.** `trust_remote_code` is off; turning it on for a model on the Hub needs the
  commit hash that was read. Dataset loader scripts run at a fixed commit. Checkpoints load weights-only.
- **Agents read; they do not write or execute unless allowed.** Tool kinds `write`, `exec` and `net` are named explicitly.
- **Generated code runs with limits, and the documentation says what the limits are not.** Nothing is called a sandbox that
  is a subprocess.
- **Failures are counted as failures of the right thing.** A request that failed is not a wrong answer; a checker that crashed
  is not a wrong answer; a run that could not finish exits with a non-zero status and still writes its report.
- **Servers listen on 127.0.0.1** unless told otherwise.

## Records and results

- Times are UTC. No host names, addresses or locations in code, comments, records or results.
- Every reported number has a [result class](result-classes.md) and names its [experiment record](experiment-record.md) or
  [evaluation report](evaluation-result.md).
- Data sources are in a registry with their licences, checked by `python -m epode_lib.provenance`; "to confirm" is a valid
  entry and is reported as such, not hidden.

## Continuous integration

Every repository calls the shared workflow in
[`epode-lab/.github`](https://github.com/epode-lab/.github/blob/main/.github/workflows/python-ci.yml): lint, a compile check
of every file, the CPU tests on Python 3.10 and 3.12, and the tag-equals-version check on release tags. The repositories that
share an interface also run the cross-repository test (server, agent harness and evaluation backend on one tiny model).
