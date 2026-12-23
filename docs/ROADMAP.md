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

## v0.2 — Reproducibility

| # | Item | Repository | Acceptance criterion |
|---|---|---|---|
| R1 | Re-measure the published chat-suite and frontier numbers with outcome accounting | epode-eval | every chat and frontier number in the READMEs and cards comes from a report with `schema: epode.eval.result/1`, `status: complete`, `result_class: official`; the reports are in `results/`; any number that moved by more than its 95 % interval is noted |
| R2 | Verify chat rendering and tool calling of the Odyssey chat model through `epode-inference` on a GPU | epode-inference, epode-eval | the server's prompt is token-identical to the training renderer on 1,000 conversations (tool conversations included) with the real tokenizer; BFCL measured through this server is within the 95 % interval of the vLLM measurement |
| R3 | `make smoke`: the whole stack on a tiny model | epode (driver), all | one command trains a tiny model for a few steps, converts the checkpoint (manifest verified), serves it, runs two evaluation tasks and one agent task, and exits 0 in under 5 minutes on a CPU; it runs in CI |
| R4 | Experiment records for the headline results | epode, epode-posttraining | every row of the main result tables names a record in `experiments/` that validates against `epode.experiment/1` in CI |
| R5 | Release assets | all | each release has attached: the result reports it cites, the specification schemas (epode), a wheel and source archive where the repository is a package, and a `SHA256SUMS` file that verifies |
| R6 | Packaging and trainer tests for post-training | epode-posttraining | `pip install -e .` works from a root `pyproject.toml`; each trainer family (SFT, DPO, rejection-sampled fine-tuning, RL, weight interpolation) has at least one CPU test of what it must get right (loss mask, sign and reference of the preference loss, reward and advantage arithmetic, interpolation weights); the test scripts now scattered in the tree run in CI or are documented as GPU scripts |
| R7 | Data licences | epode | every source in the two registries has either a confirmed licence or a recorded decision (keep for research, replace, remove before a commercial release); `python -m epode_lib.provenance` reports no entry as "to confirm"; the data card table matches the registries |
| R8 | Estimated curves are visibly estimates | epode | in every chart that shows an estimate, the estimated part is labelled on the chart where it is drawn and looks different from measured data; the caption names the class |
| R9 | Container runner for generated code | epode-eval | `--code-runner docker` runs HumanEval, MBPP and LiveCodeBench programs with no network and a read-only root; on a reference model the scores equal the subprocess runner's within the 95 % interval |

## v0.3 — Unified APIs

| # | Item | Repository | Acceptance criterion |
|---|---|---|---|
| U1 | Every evaluation suite writes `epode.eval.result/1` | epode-eval | long context, RealBench, fresh text, fluid, language, UEval and the frontier runner write reports that validate against the schema; none of them counts a failed request as a wrong answer (a test per suite) |
| U2 | One command line with resume and reports | epode-eval | `epode-eval run`, `resume` (answers kept, only failed and missing items asked again; the resumed report equals an uninterrupted one on a deterministic backend), `report` (Markdown and HTML from one or more reports) and `compare` (paired interval of two reports) |
| U3 | Trainers write the checkpoint manifest | epode, epode-posttraining | a checkpoint saved by each trainer passes `python -m epode_infer.checkpoint verify`; the loaders refuse a checkpoint whose hashes do not match |
| U4 | Concurrent serving with latency metrics | epode-inference | requests are batched (N concurrent requests finish in less than N × the single-request time on the tiny model); time to first token, tokens per second and request latency percentiles are exported; a test runs 32 concurrent requests, streamed and not, with no lost or mixed-up reply |
| U5 | One chat renderer | epode-posttraining, epode-eval, epode-inference | the training renderer, the Jinja template and the server layout come from one source; CI proves token identity on a public tokenizer for plain, system and tool conversations |
| U6 | Isolation for agent execution | epode-agent | with `--isolate` the `exec` tools run in a container that sees only the workspace and has no network unless `net` is allowed; a test shows that a command cannot read a file outside the workspace; `fetch_url` refuses local and private addresses unless they are allow-listed |
| U7 | Agent runs recorded as evaluation results | epode-agent, epode-eval | `epode-agent bench` writes `epode.eval.result/1` with run errors as `server_error`, so agent and chat results share tables and tooling |

## v0.4 — Public developer release

| # | Item | Acceptance criterion |
|---|---|---|
| P1 | Documentation site (GitHub Pages) | one site built in CI from the specifications, the READMEs and the result reports; every result table on it is generated from reports, not typed |
| P2 | Installable packages | `epode-eval`, `epode-agent` and `epode-infer` install from a package index or from release wheels with one command each, on Python 3.10–3.12, and their quick starts run as written (tested in CI) |
| P3 | A quick start that needs no private weights | a small checkpoint or the tiny model of `make smoke` lets a reader run inference, one evaluation task and one agent task from the documentation |
| P4 | Contribution path | every roadmap item is an issue with a milestone; issues suitable for a first contribution are labelled; a pull request template names the specification a change touches |
| P5 | Threat model | one document says what the evaluation and agent code may execute, with which rights, and how to run each safely; the defaults in code match it (tests) |

## v1.0 — Stable research platform

| # | Item | Acceptance criterion |
|---|---|---|
| S1 | Frozen specifications | version 1 of each specification is declared stable; a conformance suite can be run against any implementation; a deprecation policy is written and followed for one change |
| S2 | Odyssey 15B, final | every number in its model card is Official with a report or record; the card, the reports and the checkpoint manifest are release assets |
| S3 | A reproduction from data to score | one small model is rebuilt from the data registry to its evaluation by the documented commands, and its scores land within a stated tolerance of the published ones |
| S4 | Integration on a GPU | the cross-repository test also runs on a GPU with a real checkpoint on a schedule, so that a change which breaks the real path is found within a day |

## How this document changes

An item is added with its criterion or not at all. When an item is done, it moves to "Already in place" with the commit or release
that met its criterion. Dates are not promised here; the order is.
