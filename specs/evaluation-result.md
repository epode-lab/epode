# Evaluation result — `epode.eval.result/1`

The report an evaluation run writes (`scores.json` of `python -m epode_eval.run`), and the rules that decide whether its
numbers may be published as a result. The purpose is that a number in a table can always be traced to a report that says how
many items were asked, how many were answered, and what happened to the rest.

## The report

A run of two small stand-in tasks, written by the runner itself: `capitals` is complete, `sums` lost one request to the
server, so the run is incomplete and experimental (the full file, with the flat keys, is
[`examples/eval-result-1.json`](examples/eval-result-1.json)).

```json
{
 "schema": "epode.eval.result/1",
 "harness": {
  "name": "epode-eval",
  "version": "0.2.0"
 },
 "model": "example-model",
 "backend": {
  "kind": "callable"
 },
 "created": "2026-01-01T00:00:00Z",
 "finished": "2026-01-01T00:00:05Z",
 "args": {
  "tasks": [
   "capitals",
   "sums"
  ],
  "limit": 0,
  "full": false,
  "strict": true
 },
 "status": "incomplete",
 "result_class": "experimental",
 "incomplete": [
  "sums"
 ],
 "outcomes": {
  "correct": 4,
  "wrong": 1,
  "refused": 0,
  "empty": 1,
  "timeout": 0,
  "server_error": 1,
  "scorer_error": 0,
  "unscored": 0
 },
 "tasks": {
  "capitals": {
   "status": "complete",
   "n": 4,
   "outcomes": {
    "correct": 2,
    "wrong": 1,
    "refused": 0,
    "empty": 1,
    "timeout": 0,
    "server_error": 0,
    "scorer_error": 0,
    "unscored": 0
   },
   "metrics": {
    "capitals_n": 4,
    "capitals_stop": 75.0,
    "capitals_loop": 0.0,
    "capitals_len": 2.0,
    "capitals": 50.0,
    "capitals_ci95": [
     0.0,
     100.0
    ]
   },
   "ci95": [
    0.0,
    100.0
   ],
   "problems": [],
   "seconds": 2.5
  },
  "sums": {
   "status": "incomplete",
   "n": 3,
   "outcomes": {
    "correct": 2,
    "wrong": 0,
    "refused": 0,
    "empty": 0,
    "timeout": 0,
    "server_error": 1,
    "scorer_error": 0,
    "unscored": 0
   },
   "metrics": {
    "sums_n": 3,
    "sums_stop": 66.67,
    "sums_loop": 0.0,
    "sums_len": 0.7,
    "sums": 66.67,
    "sums_ci95": [
     0.0,
     100.0
    ]
   },
   "ci95": [
    0.0,
    100.0
   ],
   "problems": [
    "1 of 3 items: server_error"
   ],
   "seconds": 2.5
  }
 }
}
```

The top level also repeats every metric as a flat key (`"capitals": 50.0`, `"capitals_n": 4`, `"capitals_status": "complete"`), which
is what reports before this version held; readers written for those keep working.

| Field | Meaning |
|---|---|
| `schema` | this specification and its version |
| `harness` | the program that wrote the report |
| `model`, `backend` | what was evaluated and how it was reached. The address of a server is never recorded |
| `created`, `finished` | UTC |
| `args` | the tasks asked for and the options that change the numbers; `resumed: true` when answers of an earlier run were kept (minor version 1.1; a resumed run asks only items without an answer and checks every item again) |
| `fingerprint` | what makes two runs the same run (minor version 1.2): `model`, `identity` (below), the `backend` settings that change answers (sampling, chat template, revision; not time-outs or retries), `harness` version, `full`. A run is resumed only into a report with the same fingerprint |
| `fingerprint.identity` | the immutable identity of the weights, or null: `weights` (SHA-256 of the weight files, from the model folder's manifest or reported by an epode-inference server on `/v1/models`), `commit` (a 40-character Hub commit), or `checkpoint` / `manifest` hashes given by the user. A model name, a path or a server address is not an identity |
| `status` | `complete`, `incomplete` (at least one task is not complete), `aborted` (the run was interrupted) |
| `result_class` | `official` or `experimental` ([result classes](result-classes.md)) |
| `incomplete` | the tasks whose status is not `complete` |
| `outcomes` | the sum of the tasks' outcomes |
| `tasks[name]` | one entry for **every** task that was asked for, also when it could not be loaded or never ran; `request` (1.2): the token budget, the number of items and a SHA-256 of their messages and tools. Answers are reused on resume only if it is unchanged |

### Outcomes

Every item ends in exactly one outcome, so the outcomes of a task add up to its `n`.

| Outcome | Meaning | Counts in the score as |
|---|---|---|
| `correct` | the model answered and the checker accepted the answer | correct |
| `wrong` | the model answered and the checker rejected the answer | not correct |
| `refused` | the reply opens by declining to answer | not correct |
| `empty` | the server answered with no text and no tool call | not correct |
| `timeout` | no answer within the time limit, after the retries | not correct, and the task is not complete |
| `server_error` | the request failed (connection, HTTP error, unreadable response) | not correct, and the task is not complete |
| `scorer_error` | the checker failed on the item, or generated code could not be started | not correct, and the task is not complete |
| `unscored` | the task gives this item no mark | not part of the score |

`refused` and `empty` split the answers that were not correct; they never change a score. A reader that does not know an
outcome added by a later minor version counts it as not correct.

### Task status

| Status | Meaning |
|---|---|
| `complete` | the data loaded, every item was answered, the checker ran on every item with the documented rule |
| `incomplete` | some items ended in `timeout`, `server_error` or `scorer_error`; or the checker ran with a weaker rule than documented (a checker library is missing). `problems` says which |
| `load_error` | the task's data could not be loaded |
| `run_error` | the backend raised while answering |
| `not_run` | the run ended before the task |

## Rules for writers

1. Try every task that was asked for. One task failing does not stop the others.
2. Always write the report: at the end and when interrupted, with its samples, as one commit. `samples.jsonl` is written whole
   and renamed first, then `scores.json`, which records the samples file's SHA-256, record count and `run_id` (`samples`, 1.2).
   A report and a samples file that do not match are never read as one result (a resume refuses them). While the run goes, the
   report is in `progress.json`. An interrupted resume keeps the earlier samples of every task it did not finish.
   Every sample record carries `key` (a hash of what the item asks: messages and tools), `request` (the key with the token
   budget) and `run_id`.
3. A request that failed is never an empty answer. A checker that crashed is never a wrong answer.
4. Items without an answer or without a mark count as not correct in the metrics of their task, so that an incomplete task can
   read low and never high. Its numbers are for diagnosis.
5. Every item asked for gets exactly one outcome. A backend that returns fewer replies than requests has lost some, and
   which ones cannot be known: none of that batch is used (all `server_error`). A backend that returns more, or a scorer that returns a different number of marks than items, makes the task
   fail. Counts are never taken from what came back.
6. Resume only the same run, and only when it names its weights. Without an `identity`, a resume is refused (the same name can
   serve other weights) unless the user forces it, and the forced report is never Official. A different model, backend setting,
   harness or item set, or an earlier report that cannot show what it was (no report, no fingerprint), is refused. The resumed run covers every task of the earlier one, so none of its samples is
   dropped. An earlier answer is reused only for the same `request` (matched by hash, never by position). An empty task list
   is refused.
7. Exit with status 0 only if `status` is `complete`. In strict mode (the default) any other status exits with 2.
8. `result_class` is `official` only if the run is strict, has no item limit, its status is `complete`, it names its weights
   (`fingerprint.identity`; otherwise `result_class_note` says why it is Experimental), and every task in it is a
   benchmark with a named protocol. A task made from the user's own items (epode-eval `--qa`) or from generated items (Tiny Epode) is
   never Official.

## Rules for readers

- Compare two runs only on items they were asked in exactly the same way: pair records by `request`, not by `i`. Report how many
  items are shared; refuse a paired test when none is.

- Check `schema` first; refuse a major version you do not know.
- Publish a number only from a task whose status is `complete`. A table that mixes in a number from an incomplete task has to
  say so next to the number.
- A report without a `schema` field predates this specification. Its numbers were produced without the outcome accounting;
  they are classed by the rules in [result classes](result-classes.md).

## Checked by

`epode-eval` `tests/test_run.py` and `tests/test_backends.py` (every outcome, every status, the exit status, the report after an
interruption, a load error in the last task) and the JSON schema [`schemas/eval-result-1.schema.json`](schemas/eval-result-1.schema.json),
which the example [`examples/eval-result-1.json`](examples/eval-result-1.json) (written by the runner itself) is validated
against in this repository's tests.
