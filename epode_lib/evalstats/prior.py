"""Answer-prior diagnostics for yes/no (and other two-way) tasks.

A two-way task is scored by comparing two log-likelihoods, so its accuracy depends on two different things: how well
the model separates the classes, and where its yes/no balance sits. Fine-tuning often moves the balance (the model
starts to prefer "no") without changing the separation, and accuracy then drops by several points although nothing was
unlearned. The functions here take, per item, the gold label and the margin ``loglik(yes) - loglik(no)`` and report

    auc                threshold-free separation (probability that a random positive outranks a random negative)
    yes_rate           fraction of items answered yes at threshold 0
    accuracy           at threshold 0 (what the benchmark reports)
    accuracy_matched   after moving the threshold so that the yes-rate equals the gold base rate
    accuracy_oracle    best accuracy any single threshold reaches (an upper bound, fitted on the same items)

and, for two runs, how much of the accuracy change is a balance shift and how much is separation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass(frozen=True)
class BinarySummary:
    n: int
    base_rate: float           # fraction of gold positives
    yes_rate: float            # fraction predicted positive at threshold 0
    accuracy: float
    tpr: float                 # recall on gold positives
    tnr: float                 # recall on gold negatives
    balanced_accuracy: float
    auc: float
    accuracy_matched: float    # threshold moved so that yes_rate == base_rate
    accuracy_oracle: float
    threshold_oracle: float

    def as_dict(self) -> dict:
        return asdict(self)


def _check(gold: Sequence[int], margin: Sequence[float]):
    g = np.asarray(gold)
    m = np.asarray(margin, dtype=np.float64)
    if g.ndim != 1 or m.ndim != 1 or g.size != m.size or g.size == 0:
        raise ValueError("gold and margin must be non-empty one-dimensional arrays of the same length")
    if not np.all((g == 0) | (g == 1)):
        raise ValueError("gold must hold 0/1 labels")
    if not np.all(np.isfinite(m)):
        raise ValueError("margin contains NaN or infinity")
    return g.astype(bool), m


def auc(gold: Sequence[int], margin: Sequence[float]) -> float:
    """Area under the ROC curve by the rank-sum formula, ties counted as one half. NaN if one class is absent."""
    g, m = _check(gold, margin)
    n_pos, n_neg = int(g.sum()), int((~g).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(m, kind="mergesort")
    sorted_m = m[order]
    ranks = np.empty(m.size, dtype=np.float64)
    # average ranks over ties
    bounds = np.flatnonzero(np.r_[True, sorted_m[1:] != sorted_m[:-1], True])
    for s, e in zip(bounds[:-1], bounds[1:]):
        ranks[order[s:e]] = 0.5 * (s + e - 1) + 1.0
    return float((ranks[g].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _acc_at(g: np.ndarray, m: np.ndarray, thr: float) -> float:
    return float(np.mean((m > thr) == g))


def _matched_threshold(m: np.ndarray, target_yes_rate: float) -> float:
    """Threshold t such that mean(m > t) is as close as possible to the target."""
    s = np.sort(m)
    n = s.size
    k = int(round(target_yes_rate * n))          # number of items to answer yes
    if k <= 0:
        return float(s[-1])
    if k >= n:
        return float(s[0] - 1.0)
    lo, hi = s[n - k - 1], s[n - k]
    return float(lo) if lo == hi else float(0.5 * (lo + hi))


def binary_summary(gold: Sequence[int], margin: Sequence[float]) -> BinarySummary:
    """Summary of one run on a two-way task. ``margin`` > 0 means the model answers positive."""
    g, m = _check(gold, margin)
    pred = m > 0
    pos, neg = g, ~g
    tpr = float(pred[pos].mean()) if pos.any() else float("nan")
    tnr = float((~pred[neg]).mean()) if neg.any() else float("nan")
    base = float(g.mean())
    # Oracle threshold: scan the midpoints between sorted margins.
    s = np.unique(m)
    cands = np.r_[s[0] - 1.0, 0.5 * (s[1:] + s[:-1]), s[-1] + 1.0]
    order = np.argsort(m, kind="mergesort")
    gs = g[order]
    # for threshold below all margins everything is predicted positive
    pos_below = np.r_[0, np.cumsum(gs)]          # positives among the i smallest margins
    neg_below = np.r_[0, np.cumsum(~gs)]
    cut = np.searchsorted(m[order], cands, side="right")
    acc = (neg_below[cut] + (gs.sum() - pos_below[cut])) / g.size
    best = int(np.argmax(acc))
    bal = float(np.nanmean([tpr, tnr]))
    return BinarySummary(
        n=int(g.size), base_rate=base, yes_rate=float(pred.mean()), accuracy=float(np.mean(pred == g)),
        tpr=tpr, tnr=tnr, balanced_accuracy=bal, auc=auc(g, m),
        accuracy_matched=_acc_at(g, m, _matched_threshold(m, base)),
        accuracy_oracle=float(acc[best]), threshold_oracle=float(cands[best]),
    )


def prior_shift_report(gold: Sequence[int], margin_a: Sequence[float], margin_b: Sequence[float]) -> Dict[str, float]:
    """Split the accuracy change from run a (reference) to run b into a balance part and a separation part.

    ``b_at_a_rate`` is b's accuracy after its threshold is moved so that it answers yes as often as a does. Then

        separation_part = b_at_a_rate - accuracy(a)      what b gains or loses at the same yes-rate
        balance_part    = accuracy(b) - b_at_a_rate      what the shift of the yes/no balance costs or gains

    and the two add up to the reported accuracy change. ``delta_auc`` is the threshold-free check of the separation
    part: when it is near zero and ``balance_part`` carries the change, the model did not get worse at the task.
    """
    sa, sb = binary_summary(gold, margin_a), binary_summary(gold, margin_b)
    g, mb = _check(gold, margin_b)
    b_at_a = _acc_at(g, mb, _matched_threshold(mb, sa.yes_rate))
    return {
        "accuracy_a": sa.accuracy,
        "accuracy_b": sb.accuracy,
        "delta_accuracy": sb.accuracy - sa.accuracy,
        "yes_rate_a": sa.yes_rate,
        "yes_rate_b": sb.yes_rate,
        "base_rate": sa.base_rate,
        "b_at_a_rate": b_at_a,
        "separation_part": b_at_a - sa.accuracy,
        "balance_part": sb.accuracy - b_at_a,
        "auc_a": sa.auc,
        "auc_b": sb.auc,
        "delta_auc": sb.auc - sa.auc,
    }
