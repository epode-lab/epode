"""Per-item scores written by the evaluation harness, and a command-line paired comparison of two runs.

The harness (odyssey/evaluation/harness/flag_eval.py with FE_ITEMS=1) writes, next to each unit's result JSON, a file
``<unit>.items.jsonl.gz`` with one line per scored item:

    {"task": "arc_easy", "doc_id": 17, "doc_hash": "...", "scores": {"acc": 1.0, "acc_norm": 1.0}}

Older runs (FE_LOG_SAMPLES=1) wrote ``<unit>.items.json`` instead: lm-eval's full sample records, ``{task: [sample, ...]}``,
each sample with ``doc_id``, ``doc_hash``, ``metrics`` (the metric names) and one field per metric. Both are read.

``read_items`` turns one or more such files (or a directory holding them) into ``{task: {item id: score}}``, the input
of ``compare_runs``. The item id is ``doc_hash`` when present (stable when a task is sharded or reordered), else
``doc_id``.

    python -m epode_lib.evalstats RUN_A RUN_B [--metric acc_norm] [--tasks arc_easy,piqa]

prints the per-task paired differences with 95 % intervals, the macro average, and a Holm-adjusted verdict per task.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from typing import Dict, Hashable, Iterable, List, Optional, Sequence

from .decide import holm
from .paired import compare_runs

# Metric used per task when none is given: acc_norm where it exists (avg8 convention), WinoGrande and BoolQ use acc.
PREFERRED = ("acc_norm", "acc", "exact_match", "pass@1", "pass_at_1", "f1", "em")
ACC_ONLY = ("winogrande", "boolq")


def _files(path: str) -> List[str]:
    if os.path.isdir(path):
        out = []
        for root, _, names in os.walk(path):
            out += [os.path.join(root, n) for n in names if n.endswith((".items.jsonl.gz", ".items.json"))]
        return sorted(out)
    return [path]


def pick_metric(task: str, scores: Dict[str, float], metric: Optional[str] = None) -> Optional[str]:
    if metric is not None:
        return metric if metric in scores else None
    if any(task.startswith(p) for p in ACC_ONLY) and "acc" in scores:
        return "acc"
    for m in PREFERRED:
        if m in scores:
            return m
    return None


def read_items(paths: Iterable[str] | str, metric: Optional[str] = None) -> Dict[str, Dict[Hashable, float]]:
    """``{task: {item id: score}}`` from harness item files; a repeated item id within a task raises."""
    if isinstance(paths, str):
        paths = [paths]
    out: Dict[str, Dict[Hashable, float]] = {}
    for p in paths:
        for f in _files(p):
            for task, key, scores in _records(f):
                m = pick_metric(task, scores, metric)
                if m is None:
                    continue
                bucket = out.setdefault(task, {})
                if key in bucket:
                    raise ValueError(f"{f}: item {key!r} of task {task!r} appears twice")
                bucket[key] = float(scores[m])
    return out


def _records(path: str):
    """(task, item id, {metric: score}) for every item of one file, in either format."""
    if path.endswith(".items.json"):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh) or {}
        for task, rows in data.items():
            for r in rows:
                scores = {m: float(r[m]) for m in r.get("metrics", []) if isinstance(r.get(m), (int, float, bool))}
                yield task, r.get("doc_hash") or r.get("doc_id"), scores
        return
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                yield r["task"], r.get("doc_hash") or r.get("doc_id"), r.get("scores", {})


def format_table(results, alpha: float = 0.05) -> str:
    names = [t for t in results if t != "macro"]
    adj = dict(zip(names, holm([results[t].p_value for t in names])))
    lines = [f"{'task':28s} {'items':>6s} {'a':>7s} {'b':>7s} {'a-b':>7s}  {'95% interval':>17s}  {'p (Holm)':>9s}  verdict"]
    for t in names + ["macro"]:
        r = results[t]
        p = adj.get(t, r.p_value)
        verdict = "a better" if p < alpha and r.diff > 0 else "b better" if p < alpha and r.diff < 0 else "no difference shown"
        lines.append(f"{t:28s} {r.n:6d} {100 * r.mean_a:7.2f} {100 * r.mean_b:7.2f} {100 * r.diff:+7.2f}  "
                     f"[{100 * r.ci_low:+6.2f}, {100 * r.ci_high:+6.2f}]  {p:9.4f}  {verdict}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m epode_lib.evalstats", description="Paired comparison of two evaluation runs.")
    ap.add_argument("run_a", help="item file or directory of run a")
    ap.add_argument("run_b", help="item file or directory of run b")
    ap.add_argument("--metric", help="metric to compare (default: acc_norm, acc for WinoGrande and BoolQ, then acc, ...)")
    ap.add_argument("--tasks", help="comma-separated tasks (default: all tasks present in both runs)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args(argv)
    ra, rb = read_items(a.run_a, a.metric), read_items(a.run_b, a.metric)
    tasks = a.tasks.split(",") if a.tasks else sorted(set(ra) & set(rb))
    if not tasks:
        print("the two runs share no task")
        return 2
    print(format_table(compare_runs(ra, rb, tasks=tasks, n_boot=a.n_boot)))
    return 0
