# epode_lib

Small, dependency-light, unit-tested building blocks shared by the Epode projects. Everything runs on CPU; the only
required dependency is NumPy (PyTorch is needed only for `train.averaging`, and only when you pass tensors in).

```bash
pip install -e ".[dev]"      # from the repository root
python -m pytest
```

| Package | What it answers |
|---|---|
| `evalstats` | Is the difference between two evaluation runs real? Paired bootstrap, exact McNemar, macro averages over tasks, unbiased pass@k, and how much of a yes/no accuracy change is only a shifted answer balance |
| `textqual` | Is this text source clean? Per-document signals (ASCII punctuation in Chinese, Traditional script, speaker-labelled synthetic dialogues, web chrome, markup leftovers, repeated lines), a Chinese punctuation repair, and a per-source health report with regression checks |
| `genqual` | Is the generated text degenerate, and which verified samples should self-training keep? seq-rep-n, rep-w, distinct-n, loop detection, and a selection that keeps rare correct solutions and weights hard problems |
| `train` | Checkpoint averaging with explicit weightings and exact accumulation, and the warm-up / stable / decay schedule |
| `provenance` | Under which terms is each data source used? Licence strings classified (SPDX ids, family, commercial use), registry checks |

## Comparing two evaluation runs

Two checkpoints scored on the same items mostly agree; only the items they disagree on say which is better. Use
per-item scores, not two aggregate numbers:

```python
from epode_lib.evalstats import compare_runs, min_detectable_difference

# task -> {item id -> score}; 0/1 for accuracy, any number for F1 or exact match
out = compare_runs(run_a, run_b)
for task, r in out.items():
    print(f"{task:16s} {100 * r.diff:+.2f}  [{100 * r.ci_low:+.2f}, {100 * r.ci_high:+.2f}]  p={r.p_value:.3f}")
# out["macro"] is the unweighted mean over tasks (avg8-style), with items resampled inside each task

min_detectable_difference(1000, disagreement=0.10)   # 0.028: a 1,000-item task cannot resolve less than 2.8 points
```

With per-item files from the harness (`FE_ITEMS=1` in `odyssey/evaluation/harness/flag_eval.py` writes
`<unit>.items.jsonl.gz` next to each result), the whole comparison is one command:

```bash
python -m epode_lib.evalstats evals/step_34000/units evals/step_33500/units
```

It prints every task's difference with its 95 % interval, a Holm-adjusted p-value and a verdict. `regression_gate`
fails a checkpoint only when a drop exceeds both a floor and twice its paired standard error, instead of a fixed
tolerance that is smaller than the noise of a single task.

`pass_at_k_table` gives pass@k with the unbiased estimator and a bootstrap interval over problems.
`prior_shift_report(gold, margin_a, margin_b)` takes `loglik(yes) - loglik(no)` per item and splits an accuracy change
into a *separation part* (what changed at an equal yes-rate) and a *balance part* (what the shifted yes/no balance
costs). A drop that is all balance and no AUC change is not lost ability.

## Checking a text source

```bash
python -m epode_lib.textqual docs.jsonl --sample 5000 --out health.json
python -m epode_lib.textqual docs_rebuilt.jsonl --baseline health.json   # exit status 1 if a flag rate grew
```

```python
from epode_lib.textqual import fix_punctuation, flag_document, halfwidth_rate

halfwidth_rate("今天很好,我们走吧.")                  # 1.0: every mark after a Chinese character is ASCII
fix_punctuation("今天天气很好,我们去公园吧.")           # ('今天天气很好，我们去公园吧。', 2)
flag_document(document)                              # e.g. ['halfwidth_punct', 'web_chrome']; [] when clean
```

The thresholds in `textqual.signals.DEFAULT_THRESHOLDS` are conservative starting points. Before filtering a source
with them, label a sample and check what they remove.

## Selecting verified samples for self-training

```python
from epode_lib.genqual import cluster_key_code, select_verified

# every sampled completion, wrong ones included: {"problem": id, "text": completion, "correct": bool}
kept = select_verified(samples, key=cluster_key_code, max_per_problem=4, max_rate=0.95)
```

Correct samples are clustered per problem (Python programs are compared after removing names, comments, docstrings
and type hints; they are parsed, never executed), clusters are served round-robin with the rarest first, and a problem
contributes more samples the less often the model solved it.

## Averaging checkpoints

```python
import torch
from epode_lib.train import average_state_dicts, averaging_weights

states = [torch.load(p, map_location="cpu", mmap=True, weights_only=True) for p in paths]   # oldest first
merged = average_state_dicts(states, averaging_weights(len(states), "tail_ramp"))
```

Sixteen-bit weights are accumulated in float32 and float32 weights in float64, then cast back, so the average is not
rounded at every addition. Integer buffers and names matched by `skip` are taken from the newest checkpoint.

## Checking data licences

```bash
python -m epode_lib.provenance odyssey/data/pipeline/code/sources.py --json licences.json
```

The registry is read through its syntax tree and never executed. The report groups sources by licence family, lists
sources whose licence is missing, marked as not settled, non-commercial, a provider agreement, or per-record without the
per-record field kept, flags synthetic sources, and shows how many spellings one licence has. It supports review; it is
not legal advice.
