# Development conventions

The same in every Epode repository, so that a contributor who knows one knows all of them.

## Environment

- **Python 3.10 to 3.12.** CI runs the tests on 3.10 and 3.12 and the wheel on 3.10, 3.11 and 3.12. Code may not need a newer
  version.
- **One install command per repository:** `pip install -e ".[dev]"`. The package's metadata is in `pyproject.toml`; a
  repository of run scripts that is not a package says so in its README and lists what the scripts need in `requirements/`.
- **Users install a release wheel with one command:**
  `pip install https://github.com/epode-lab/<repository>/releases/download/vX.Y.Z/<wheel>`. There is no package index yet.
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

## Packaging and releases

- **`pyproject.toml` has the same shape in every repository:** setuptools >= 77, an SPDX licence string with
  `license-files`, `readme`, the author, `requires-python = ">=3.10"`, classifiers for Python 3.10, 3.11 and 3.12, and the
  same project URLs (Homepage, Source, Issues, Changelog, Specifications).
- **Every dependency has a lower and an upper bound**, the upper one at the next major version (`transformers>=4.56,<5`).
  Optional groups (`[hf]`, `[tasks]`, `[dev]`) follow the same rule.
- **CI builds the wheel on every push.** It installs the wheel alone into an empty environment on Python 3.10, 3.11 and 3.12
  and uses it from outside the checkout, so a missing dependency or package file fails the build.
- **A release is a tag `vX.Y.Z`** equal to the package version. On the tag, CI builds the release files (wheel and source
  archive, or a source archive for a repository of scripts), checks the wheel in an empty environment, and attaches the files
  and `SHA256SUMS` to the GitHub release of the tag
  ([`release.yml`](https://github.com/epode-lab/.github/blob/main/.github/workflows/release.yml)).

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

Every repository calls the shared workflows in
[`epode-lab/.github`](https://github.com/epode-lab/.github/tree/main/.github/workflows):

- `python-ci.yml`: lint, a compile check of every file, the CPU tests on Python 3.10 and 3.12, the wheel check on 3.10 to 3.12,
  and the tag-equals-version check on release tags;
- `integration.yml`: the five code repositories together. It runs one tool call through the server, the agent harness and the
  evaluation backend, and checks the written files against the specifications. It then runs [Tiny Epode](../tiny/README.md)
  (the whole pipeline on a model trained from scratch on CPU) and its quick start as written. The quick start's run must be
  identical to the first run;
- `release.yml`: the release files on a tag.
