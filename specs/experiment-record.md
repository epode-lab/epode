# Experiment record — `epode.experiment/1`

One JSON file per run that the project reports a number from: a pretraining phase, a post-training round, an evaluation, a
benchmark of the inference engine. It answers four questions without reading logs: what was run, on what, with which code, and
what came out.

The values below are placeholders that show the shape of a record.

```json
{
 "schema": "epode.experiment/1",
 "id": "example-posttraining-round",
 "kind": "posttraining",
 "title": "An example: one reinforcement-learning round on a chat model",
 "started": "2026-01-01T09:00:00Z",
 "finished": "2026-01-01T17:30:00Z",
 "status": "finished",
 "code": {
  "repository": "epode-lab/epode-posttraining",
  "commit": "0000000",
  "entry": "path/to/run_script.sh"
 },
 "inputs": {
  "checkpoint": {
   "name": "example-sft",
   "step": 1000,
   "tokens": 4000000000
  },
  "data": [
   {
    "name": "example_prompts_v1",
    "rows": 10000,
    "licence": "see the data card"
   }
  ],
  "config": "path/to/config.json"
 },
 "environment": {
  "gpu": "1 x H100",
  "precision": "bf16",
  "framework": "torch 2.8"
 },
 "outputs": {
  "checkpoint": {
   "name": "example-chat-r1"
  },
  "results": [
   {
    "metric": "ifeval",
    "value": 50.0,
    "n": 541,
    "class": "official",
    "report": "results/example_chat_r1/scores.json"
   }
  ]
 },
 "notes": "What changed against the previous round, and what did not work."
}
```

| Field | Required | Meaning |
|---|---|---|
| `schema`, `id`, `kind`, `status` | yes | `kind`: `pretraining`, `posttraining`, `evaluation`, `inference-benchmark`, `data`. `status`: `finished`, `stopped`, `failed` |
| `started`, `finished` | `started` | UTC |
| `code` | yes | repository, commit and the entry script, so that the run can be started again |
| `inputs.checkpoint` | when the run starts from one | name, step, tokens trained |
| `inputs.data` | yes for training | every data set with its size; licences by reference to the data card |
| `environment` | yes | GPU model and count, precision, framework version. **No host names, addresses, paths outside the repository, or location** |
| `outputs.results[]` | when a number is reported | metric, value, number of items, the [result class](result-classes.md), and the report it comes from |
| `notes` | no | what a reader needs to interpret the result; failed attempts belong here |

Rules:

- A number in a README or a card names the record (or the evaluation report) it comes from.
- A run that failed or was stopped keeps its record, with `status` saying so. Negative results are results.
- Records live next to the code they describe (`experiments/` of each repository) and are plain JSON, so that they can be
  listed and checked by a script. The schema is [`schemas/experiment-1.schema.json`](schemas/experiment-1.schema.json).
