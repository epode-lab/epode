"""Data health report: run the signal battery over a sample of documents and summarise it per source.

Use it at two points: when a new source is first looked at (a 5,000-document sample is enough to see a 1 % defect),
and as a regression check each time a source is rebuilt (``HealthReport.regressions`` compares with a stored report).

Command line:

    python -m epode_lib.textqual docs.jsonl --field text --sample 5000 --out health.json

reads one JSON object per line. ``--baseline old_health.json`` prints the flags whose rate grew.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional

from .signals import DEFAULT_THRESHOLDS, doc_signals, flag_document

_SUMMARISED = ("chars", "mean_line_len", "cjk_share", "halfwidth_punct", "traditional", "repeated_lines", "markup_leftover",
               "web_chrome", "seq_rep_8", "short_lines", "code_share", "latex_share")


@dataclass
class HealthReport:
    documents: int
    characters: int
    flag_rate: Dict[str, float]                      # share of documents carrying each flag
    flagged_char_share: Dict[str, float]             # share of characters in documents carrying each flag
    any_flag_rate: float
    signal_stats: Dict[str, Dict[str, float]]        # mean, p50, p90, p99 over documents where the signal is defined
    examples: Dict[str, List[str]] = field(default_factory=dict)   # up to k excerpts per flag, for reading

    def to_json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=False, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "HealthReport":
        return cls(**json.loads(s))

    def regressions(self, baseline: "HealthReport", *, abs_tol: float = 0.005, rel_tol: float = 0.25) -> Dict[str, Dict[str, float]]:
        """Flags whose document rate grew by more than ``abs_tol`` and by more than ``rel_tol`` of the baseline rate."""
        out = {}
        for name in sorted(set(self.flag_rate) | set(baseline.flag_rate)):
            now, was = self.flag_rate.get(name, 0.0), baseline.flag_rate.get(name, 0.0)
            if now - was > abs_tol and now - was > rel_tol * was:
                out[name] = {"baseline": was, "now": now}
        return out


def _quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    i = q * (len(sorted_vals) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (i - lo)


def health_report(
    docs: Iterable[str],
    *,
    sample: Optional[int] = None,
    seed: int = 0,
    thresholds: Optional[Mapping[str, float]] = None,
    examples_per_flag: int = 3,
    excerpt_chars: int = 240,
) -> HealthReport:
    """Summarise the quality signals of ``docs``.

    With ``sample`` the documents are reservoir-sampled, so ``docs`` may be a one-pass stream of unknown length.
    """
    rng = random.Random(seed)
    if sample is not None:
        if sample <= 0:
            raise ValueError("sample must be positive")
        kept: List[str] = []
        for i, d in enumerate(docs):
            if len(kept) < sample:
                kept.append(d)
            else:
                j = rng.randint(0, i)
                if j < sample:
                    kept[j] = d
        docs = kept
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    n_docs = n_chars = n_any = 0
    flag_docs: Counter = Counter()
    flag_chars: Counter = Counter()
    values: Dict[str, List[float]] = defaultdict(list)
    examples: Dict[str, List[str]] = defaultdict(list)
    for d in docs:
        s = doc_signals(d)
        flags = flag_document(d, th, s)
        n_docs += 1
        n_chars += len(d)
        n_any += bool(flags)
        for f in flags:
            flag_docs[f] += 1
            flag_chars[f] += len(d)
            if len(examples[f]) < examples_per_flag:
                examples[f].append(" ".join(d[:excerpt_chars].split()))
        for k in _SUMMARISED:
            v = s.get(k)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                values[k].append(float(v))
    if n_docs == 0:
        raise ValueError("no documents")
    stats = {}
    for k, vs in values.items():
        vs.sort()
        stats[k] = {"n": float(len(vs)), "mean": sum(vs) / len(vs), "p50": _quantile(vs, 0.5), "p90": _quantile(vs, 0.9), "p99": _quantile(vs, 0.99)}
    return HealthReport(
        documents=n_docs, characters=n_chars,
        flag_rate={k: v / n_docs for k, v in sorted(flag_docs.items())},
        flagged_char_share={k: v / max(n_chars, 1) for k, v in sorted(flag_chars.items())},
        any_flag_rate=n_any / n_docs, signal_stats=stats, examples=dict(examples),
    )


def _read_jsonl(path: str, field_name: str) -> Iterable[str]:
    with (sys.stdin if path == "-" else open(path, encoding="utf-8", errors="replace")) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                v = json.loads(line).get(field_name)
            except (json.JSONDecodeError, AttributeError):
                continue
            if isinstance(v, str):
                yield v


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m epode_lib.textqual", description="Quality-signal summary of a JSONL text file.")
    ap.add_argument("path", help="JSONL file, or - for standard input")
    ap.add_argument("--field", default="text")
    ap.add_argument("--sample", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the full report as JSON")
    ap.add_argument("--baseline", help="an earlier report; exit status 1 if any flag rate regressed")
    a = ap.parse_args(argv)
    rep = health_report(_read_jsonl(a.path, a.field), sample=a.sample, seed=a.seed)
    print(f"{rep.documents} documents, {rep.characters} characters, {rep.any_flag_rate:.2%} with at least one flag")
    for k, v in sorted(rep.flag_rate.items(), key=lambda kv: -kv[1]):
        print(f"  {k:18s} {v:7.2%} of documents  {rep.flagged_char_share[k]:7.2%} of characters")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(rep.to_json())
    if a.baseline:
        with open(a.baseline, encoding="utf-8") as f:
            reg = rep.regressions(HealthReport.from_json(f.read()))
        for k, v in reg.items():
            print(f"REGRESSION {k}: {v['baseline']:.2%} -> {v['now']:.2%}")
        return 1 if reg else 0
    return 0

