# Changelog

## 0.2.0 (2026-12-24)

- `specs/`: versioned specifications shared by the Epode repositories (checkpoint, inference API, evaluation result, experiment
  record), the result classes Official / Experimental / Estimated, development conventions and a threat model, with JSON
  schemas, examples and `tests/test_specs.py`.
- `make smoke` (`tools/smoke/`): the whole stack on a tiny model on CPU; it runs in the shared CI of every repository.
- `docs/ROADMAP.md`: milestones v0.2 to v1.0 with acceptance criteria.
- README: a one-person research project; the reconstructed part of the Canto 3.3B loss curve; the inference comparison on the
  same model first.
- CI through the shared workflows of `epode-lab/.github`; unreferenced snapshot copies of pipeline scripts removed.
- `epode_lib` 0.2.0: unchanged code; the version follows the repository release.

## 0.1.0

First release.
