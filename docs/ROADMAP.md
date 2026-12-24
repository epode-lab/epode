# Epode Lab roadmap

What is planned across the Epode repositories, in the order it will be done. Every item has an acceptance criterion: a check
that someone other than the author can run and that either passes or does not. An item is done when its criterion is met on
`main` with CI green, not when the code is written.

Repositories: [epode](https://github.com/epode-lab/epode) (models, training, specifications),
[epode-posttraining](https://github.com/epode-lab/epode-posttraining),
[epode-eval](https://github.com/epode-lab/epode-eval),
[epode-inference](https://github.com/epode-lab/epode-inference),
[epode-agent](https://github.com/epode-lab/epode-agent) (its own harness and training plan are in
[its roadmap](https://github.com/epode-lab/epode-agent/blob/main/docs/ROADMAP.md)).

| Milestone | Theme | Done when |
|---|---|---|
| **v0.2** | Reproducibility | every published number can be traced to a report or record, and a newcomer can run the whole stack on a tiny model in minutes |
| **v0.3** | Unified APIs | the repositories exchange checkpoints, requests and results only through the versioned [specifications](../specs) |
| **v0.4** | Public developer release | someone outside the project can install, run and extend each part from its documentation alone |
| **v1.0** | Stable research platform | the specifications are frozen, and a full model result can be reproduced from release assets |

## Already in place

- Versioned specifications with JSON schemas and examples: checkpoint, inference API, evaluation result, experiment record,
  result classes, development conventions ([`specs/`](../specs)).
- Evaluation: every item has one outcome (correct, wrong, refused, empty, timeout, server error, scorer error, unscored); a run
  with an incomplete task exits non-zero and always writes its report; code shipped with a model is off by default and needs a
  fixed commit.
- Inference server: tool calling (`tools`, `tool_calls`, `tool` messages), `stop_token_ids`, refusal of unsupported fields;
  checkpoint manifest with hashes and `verify`.
- Agent harness: read-only by default, with writing and execution named explicitly; one source for the version; a statement of
  what is and is not isolated.
- One CI workflow shared by all repositories, and a cross-repository test: one tool call through the inference server, the agent
  harness and the evaluation backend, on a tiny model on CPU.
- [Tiny Epode](../tiny/README.md) (`make tiny`): the whole pipeline on a model trained from scratch on CPU in a few minutes. It
  covers generated CC0 data, a tokenizer with the Epode control tokens, pretraining with a checkpoint manifest, SFT and DPO with
  the epode-posttraining trainers, serving with epode-inference, evaluation with epode-eval, agent tasks with epode-agent, and
  three experiment records, with every written file checked against the schemas. In the shared integration CI on every push,
  two runs must be identical, the scores must lie within the tolerances of `tiny/expected.json`, and the quick start is run
  as written.
- Packaging: the same `pyproject.toml` shape in every repository, a lower and an upper bound on every dependency, the wheel
  installed alone and used on Python 3.10–3.12 in CI, and on a tag the release files with `SHA256SUMS` attached by the shared
  `release.yml` ([conventions](../specs/development.md#packaging-and-releases)).
- Documentation site sources (`site/build.py`): the specifications, every repository's README, the cards, the roadmap and a
  results page generated from records and reports. It is built in CI and not deployed.
- The index of experiment records ([`experiments/README.md`](../experiments/README.md)), written by a script and checked in CI.
  It shows which rows of the main result tables have a record yet; none do (R4).
- Post-training: a root `pyproject.toml`; CPU tests of each trainer family (SFT loss weights and batching, DPO layout and the
  gradient of its loss, GRPO and rejection-sampled advantages, the compact AdamW against `torch.optim.AdamW`, weight
  interpolation) and of the self-tests kept next to the code; the checks that need a GPU or weights are listed in the README.
- Evaluation: `--resume` (only items without an answer are asked again; a resumed report equals an uninterrupted one),
  `epode-eval report` and `epode-eval compare` (paired interval per task).
- Agent bench runs are written as evaluation reports too (`scores.json`, one task per family, with per-run marks), so
  `epode-eval report` and `compare` read them.
- A [threat model](../specs/threat-model.md): what each part executes, with which rights, what is enforced and how to run it
  safely; each default is checked by a named test.
- Releases with assets, from v0.2.0 (epode-agent v0.4.0) on: wheels and source archives of the packages, the specification
  schemas, result files, and a `SHA256SUMS` that verifies; tags are checked against the package version in CI.
- Every open roadmap item is an issue with its milestone and the label `roadmap` (the item ids below link to them); items
  that suit a first contribution are labelled `good first issue`; the pull request template asks which specification a change
  touches.
- Inference server: batching of concurrent requests, `GET /metrics` (latency and time-to-first-token percentiles, tokens per
  second), a test with 32 concurrent requests, streamed and not, with no reply lost or mixed up.

## v0.2 — Reproducibility

| # | Item | Repository | Acceptance criterion |
|---|---|---|---|
| [R1](https://github.com/epode-lab/epode-eval/issues/1) | Re-measure the published chat-suite and frontier numbers with outcome accounting | epode-eval | every chat and frontier number in the READMEs and cards comes from a report with `schema: epode.eval.result/1`, `status: complete`, `result_class: official`; the reports are in `results/`; any number that moved by more than its 95 % interval is noted |
| [R2](https://github.com/epode-lab/epode-inference/issues/3) | Verify chat rendering and tool calling of the Odyssey chat model through `epode-inference` on a GPU | epode-inference, epode-eval | the server's prompt is token-identical to the training renderer on 1,000 conversations (tool conversations included) with the real tokenizer; BFCL measured through this server is within the 95 % interval of the vLLM measurement |
| [R4](https://github.com/epode-lab/epode/issues/3) | Experiment records for the headline results | epode, epode-posttraining | every row of the main result tables names a record in `experiments/` that validates against `epode.experiment/1` in CI |
| [R7](https://github.com/epode-lab/epode/issues/4) | Data licences | epode | every source in the two registries has either a confirmed licence or a recorded decision (keep for research, replace, remove before a commercial release); `python -m epode_lib.provenance` reports no entry as "to confirm"; the data card table matches the registries |
| [R8](https://github.com/epode-lab/epode-eval/issues/2) | Container runner for generated code | epode-eval | `--code-runner docker` runs HumanEval, MBPP and LiveCodeBench programs with no network and a read-only root; on a reference model the scores equal the subprocess runner's within the 95 % interval |

## v0.3 — Unified APIs

| # | Item | Repository | Acceptance criterion |
|---|---|---|---|
| [U1](https://github.com/epode-lab/epode-eval/issues/3) | Every evaluation suite writes `epode.eval.result/1` | epode-eval | long context, RealBench, fresh text, fluid, language, UEval and the frontier runner write reports that validate against the schema; none of them counts a failed request as a wrong answer (a test per suite) |
| [U3](https://github.com/epode-lab/epode/issues/5) | Trainers write the checkpoint manifest | epode, epode-posttraining | a checkpoint saved by each trainer passes `python -m epode_infer.checkpoint verify`; the loaders refuse a checkpoint whose hashes do not match |
| [U5](https://github.com/epode-lab/epode-posttraining/issues/1) | One chat renderer | epode-posttraining, epode-eval, epode-inference | the training renderer, the Jinja template and the server layout come from one source; CI proves token identity on a public tokenizer for plain, system and tool conversations |
| [U6](https://github.com/epode-lab/epode-agent/issues/1) | Isolation for agent execution | epode-agent | with `--isolate` the `exec` tools run in a container that sees only the workspace and has no network unless `net` is allowed; a test shows that a command cannot read a file outside the workspace; `fetch_url` refuses local and private addresses unless they are allow-listed |

## v0.4 — Public developer release

| # | Item | Acceptance criterion |
|---|---|---|
| [P1](https://github.com/epode-lab/epode/issues/6) | Documentation site (GitHub Pages) | one site built in CI from the specifications, the READMEs and the result reports; every result table on it is generated from reports, not typed |
| [P2](https://github.com/epode-lab/epode/issues/7) | Installable packages | `epode-eval`, `epode-agent` and `epode-infer` install from a package index or from release wheels with one command each, on Python 3.10–3.12, and their quick starts run as written (tested in CI) |
| [P3](https://github.com/epode-lab/epode/issues/8) | A quick start that needs no private weights | a small checkpoint or the tiny model of `make smoke` (now `make tiny`) lets a reader run inference, one evaluation task and one agent task from the documentation |

## v1.0 — Stable research platform

| # | Item | Acceptance criterion |
|---|---|---|
| [S1](https://github.com/epode-lab/epode/issues/9) | Frozen specifications | version 1 of each specification is declared stable; a conformance suite can be run against any implementation; a deprecation policy is written and followed for one change |
| [S2](https://github.com/epode-lab/epode/issues/10) | Odyssey 15B, final | every number in its model card is Official with a report or record; the card, the reports and the checkpoint manifest are release assets |
| [S3](https://github.com/epode-lab/epode/issues/11) | A reproduction from data to score | one small model is rebuilt from the data registry to its evaluation by the documented commands, and its scores land within a stated tolerance of the published ones |
| [S4](https://github.com/epode-lab/epode/issues/12) | Integration on a GPU | the cross-repository test also runs on a GPU with a real checkpoint on a schedule, so that a change which breaks the real path is found within a day |

## How this document changes

An item is added with its criterion or not at all. When an item is done, it moves to "Already in place" with the commit or release
that met its criterion. Dates are not promised here; the order is.
