# Epode specifications

The interfaces the Epode repositories share. Each one has a name and a version, written `epode.<name>/<major>` (a minor version
may follow: `epode.eval.result/1.1`). Files and responses that follow a specification carry that string, so a reader can tell what
it is looking at before it trusts a field.

| Specification | Identifier | Written by | Read by | Checked by |
|---|---|---|---|---|
| [Checkpoint](checkpoint.md) | `epode.checkpoint/1` | trainers (`epode`, `epode-posttraining`), `epode_infer.checkpoint convert` | `epode-inference`, `epode-eval`, vLLM and llama.cpp converters | `epode-inference` `tests/test_checkpoint.py`; `python -m epode_infer.checkpoint verify` |
| [Inference API](inference-api.md) | `epode.inference-api/1` | `epode-inference` server (and any OpenAI-compatible server that serves an Epode model) | `epode-eval` server backend, `epode-agent` client | `epode-inference` `tests/test_server.py`, `tests/test_server_tools.py`, `tests/integration/` |
| [Evaluation result](evaluation-result.md) | `epode.eval.result/1` | `epode-eval` (`python -m epode_eval.run`) | result tables, model cards, release checks | `epode-eval` `tests/test_run.py`; [`schemas/eval-result-1.schema.json`](schemas/eval-result-1.schema.json) |
| [Experiment record](experiment-record.md) | `epode.experiment/1` | every training, post-training and evaluation run that is reported | result tables, the technical report | [`schemas/experiment-1.schema.json`](schemas/experiment-1.schema.json) |
| [Result classes](result-classes.md) | policy | every table and chart | readers | review of each README and card |
| [Threat model](threat-model.md) | policy | `epode-eval`, `epode-agent`, `epode-inference` | users | the default-permission and loading tests named in it |
| [Development conventions](development.md) | policy | every repository | contributors, CI | the shared CI workflow in [`epode-lab/.github`](https://github.com/epode-lab/.github) |

## Versions

- **Major** (`/1` → `/2`): a reader of the old version cannot read the new one correctly (a field changed meaning, a required
  field went away). Writers move first; readers accept both for at least one release.
- **Minor** (`/1` → `/1.1`): additions an old reader can ignore (a new optional field, a new outcome that old readers count as
  "other"). A reader must accept any minor version of a major version it knows, and must ignore fields it does not know.
- A change to a specification is a pull request to this folder that names the change in each repository that implements it. The
  text here and the tests in the implementing repository change together.

## What is implemented

A specification says what the interface is; this table says how far each repository is, so that nobody has to guess.

| | Implemented and tested on CPU | Not yet |
|---|---|---|
| Checkpoint `/1` | safetensors layout, weights-only loading, the manifest and `verify` in `epode-inference` | trainers do not write the manifest yet (it is written at conversion); released checkpoints predate it |
| Inference API `/1` | every field in the specification, in `epode-inference`; clients in `epode-eval` and `epode-agent`; one tool call across the three repositories | function calling of the Odyssey chat model measured through this server on a GPU (scores so far come from vLLM); continuous batching (requests join a running batch) |
| Evaluation result `/1` | `epode-eval` chat suite | the other suites of `epode-eval` (long context, RealBench, fresh text, frontier) still write their own JSON; results published before this version have no `schema` field and are classed by hand |
| Experiment record `/1` | the schema and an example | existing runs are recorded in each folder's own README and JSON files; new runs adopt the record |

The work that closes the right-hand column is in the [roadmap](../docs/ROADMAP.md).
