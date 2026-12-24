# Changelog

## 0.3.0 (2026-12-25)

- The Odyssey trainer stops when no checkpoint has the outer-round state it needs, instead of falling back to the unfiltered list
  (`ck = good or ck`).
- Specifications: evaluation result 1.2 commits the report and its samples as one unit (`samples` with SHA-256 and `run_id`),
  carries per-record `key` and `request` hashes, and pairs comparisons by `request`.

- Tiny Epode: a GRPO stage after DPO. It uses the epode-posttraining RL code (`pt_rl.advantages`, `pt_rl.policy_update`) on four
  seeded samples per training sum. The evaluation report names the served weights by the SHA-256 the server lists. The library
  versions are fixed by `tiny/constraints.txt`, which CI and the quick start use.

- The Odyssey trainer writes the spike guard's state (gradient-norm EMA, consecutive skips) into every checkpoint and candidate
  snapshot, and both resume paths restore it. Before this, only the per-rank shards carried it, so a single-file resume restarted
  the guard's average. This is checked by reading the code (`tests/test_checkpoint_state.py`); resume equivalence on a GPU is
  still open.
- Specifications: evaluation result 1.2 (`fingerprint`, per-task `request`, reply-count and resume rules); inference API (integer
  budgets, default under the cap, 503 and 504, the serving limits of epode-inference).

- Tiny Epode (`tiny/`, `make tiny`): the whole pipeline on a model trained from scratch on CPU in a few minutes. It covers generated
  CC0 data, a tokenizer with the Epode control tokens, pretraining with a checkpoint manifest, SFT and DPO with the
  epode-posttraining trainers, serving, evaluation with epode-eval, agent tasks with epode-agent, and three experiment records.
  Every written file is checked against `specs/`. Two runs are identical (`tiny/compare.py`), and the scores are checked against
  `tiny/expected.json`. The quick start in `tiny/README.md` is run as written in CI. It replaces `tools/smoke/`.
- Data scripts name the library-books source generically; its Hub path is read from `LIBRARY_BOOKS_HF`.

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
