"""Paired comparison of two evaluation runs scored on the same items.

Two checkpoints evaluated on the same test set are not independent samples: most items are answered the same way by
both, and only the items on which they disagree carry information about which one is better. Comparing two accuracies
with two separate standard errors therefore overstates the noise, and comparing them with no standard error at all
(reading 69.50 against 69.44) invites decisions on noise. The functions here work on per-item scores:

    paired_bootstrap   confidence interval of mean(a) - mean(b), resampling items (or clusters of items)
    mcnemar_exact      exact test on the discordant pairs of two binary score vectors
    compare_runs       per-task table plus the macro average over tasks (for averages such as avg8), resampling items
                       inside each task so that every task keeps its weight
    mean_stderr        mean and (optionally clustered) standard error of one run
    min_detectable_difference   how large a difference a test set of n items can resolve

Scores are numbers per item: 0/1 for accuracy-type metrics, any real number otherwise (F1, exact match, log-likelihood).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Dict, Hashable, Mapping, Optional, Sequence, Tuple

import numpy as np

_N01 = NormalDist()


@dataclass(frozen=True)
class PairedResult:
    """Outcome of one paired comparison. ``diff`` is mean(a) - mean(b)."""

    n: int
    mean_a: float
    mean_b: float
    diff: float
    stderr: float            # standard error of the mean per-item difference
    ci_low: float            # bootstrap percentile interval of diff
    ci_high: float
    p_value: float           # two-sided; exact McNemar when both runs are binary, else the normal approximation
    n_a_only: int            # items a got right and b got wrong (binary runs only, else -1)
    n_b_only: int
    test: str                # "mcnemar_exact" or "paired_z"

    @property
    def significant(self) -> bool:
        """True when the 95 % interval excludes zero."""
        return self.ci_low > 0.0 or self.ci_high < 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def _as_float(x: Sequence[float], name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinity")
    return a


def _cluster_index(clusters: Sequence[Hashable], n: int) -> Tuple[np.ndarray, int]:
    if len(clusters) != n:
        raise ValueError(f"clusters has {len(clusters)} entries for {n} items")
    ids: Dict[Hashable, int] = {}
    idx = np.fromiter((ids.setdefault(c, len(ids)) for c in clusters), dtype=np.int64, count=n)
    return idx, len(ids)


def mean_stderr(scores: Sequence[float], clusters: Optional[Sequence[Hashable]] = None) -> Tuple[float, float]:
    """Mean and standard error of the mean.

    With ``clusters`` (for example the passage an item belongs to in a reading-comprehension set) the standard error is
    the cluster-robust one: items of one cluster are allowed to be correlated. It is never smaller than what the data
    support and is usually larger than the naive value when clusters hold several items.
    """
    x = _as_float(scores, "scores")
    n = x.size
    m = float(x.mean())
    if n == 1:
        return m, float("nan")
    if clusters is None:
        return m, float(x.std(ddof=1) / math.sqrt(n))
    idx, g = _cluster_index(clusters, n)
    if g == 1:
        return m, float("nan")
    sums = np.bincount(idx, weights=x - m, minlength=g)
    var = (g / (g - 1)) * float(np.sum(sums ** 2)) / (n * n)
    return m, math.sqrt(var)


def _log_binom_pmf_half(k: int, n: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)


def mcnemar_exact(a: Sequence[float], b: Sequence[float]) -> Tuple[int, int, float]:
    """Exact McNemar test for two binary score vectors on the same items.

    Returns ``(n_a_only, n_b_only, p)`` where ``n_a_only`` counts items a got right and b got wrong, and ``p`` is the
    two-sided exact binomial p-value of that split under the hypothesis that both directions are equally likely.
    """
    x, y = _as_float(a, "a"), _as_float(b, "b")
    if x.size != y.size:
        raise ValueError(f"a has {x.size} items, b has {y.size}")
    if not (np.all((x == 0) | (x == 1)) and np.all((y == 0) | (y == 1))):
        raise ValueError("mcnemar_exact needs 0/1 scores")
    n10 = int(np.sum((x == 1) & (y == 0)))
    n01 = int(np.sum((x == 0) & (y == 1)))
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    logs = [_log_binom_pmf_half(i, n) for i in range(k + 1)]
    top = max(logs)
    tail = math.exp(top) * sum(math.exp(v - top) for v in logs)
    return n10, n01, min(1.0, 2.0 * tail)


def _bootstrap_means(d: np.ndarray, n_boot: int, rng: np.random.Generator, idx: Optional[np.ndarray], g: int) -> np.ndarray:
    """Bootstrap distribution of mean(d). Resamples clusters when ``idx`` is given, items otherwise."""
    n = d.size
    out = np.empty(n_boot, dtype=np.float64)
    if idx is None:
        # Draw multinomial counts instead of index arrays (no gather). Row sums are written as (c * d).sum rather than
        # c @ d: some BLAS builds raise spurious floating-point warnings on integer-by-float matmul.
        chunk = max(1, min(n_boot, 4_000_000 // max(n, 1)))
        p = np.full(n, 1.0 / n)
        for s in range(0, n_boot, chunk):
            c = rng.multinomial(n, p, size=min(chunk, n_boot - s))
            out[s:s + c.shape[0]] = (c * d).sum(axis=1) / n
        return out
    sums = np.bincount(idx, weights=d, minlength=g)
    sizes = np.bincount(idx, minlength=g).astype(np.float64)
    chunk = max(1, min(n_boot, 4_000_000 // max(g, 1)))
    p = np.full(g, 1.0 / g)
    for s in range(0, n_boot, chunk):
        c = rng.multinomial(g, p, size=min(chunk, n_boot - s))
        out[s:s + c.shape[0]] = (c * sums).sum(axis=1) / (c * sizes).sum(axis=1)
    return out


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
    clusters: Optional[Sequence[Hashable]] = None,
) -> PairedResult:
    """Compare two runs scored on the same items, in the same order.

    The confidence interval is the percentile interval of the bootstrap distribution of mean(a - b). The p-value is the
    exact McNemar p when both vectors are 0/1 and no clusters are given, and the paired z-test otherwise.
    """
    x, y = _as_float(a, "a"), _as_float(b, "b")
    if x.size != y.size:
        raise ValueError(f"a has {x.size} items, b has {y.size}; the runs must cover the same items")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")
    d = x - y
    n = d.size
    idx, g = (None, 0) if clusters is None else _cluster_index(clusters, n)
    _, se = mean_stderr(d, clusters)
    boots = _bootstrap_means(d, n_boot, np.random.default_rng(seed), idx, g)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    binary = bool(np.all((x == 0) | (x == 1)) and np.all((y == 0) | (y == 1)))
    diff = float(d.mean())
    if binary and clusters is None:
        n10, n01, p = mcnemar_exact(x, y)
        test = "mcnemar_exact"
    else:
        n10 = int(np.sum((x == 1) & (y == 0))) if binary else -1
        n01 = int(np.sum((x == 0) & (y == 1))) if binary else -1
        if se > 0 and math.isfinite(se):
            p = 2.0 * (1.0 - _N01.cdf(abs(diff) / se))
        else:
            p = 1.0 if diff == 0 else 0.0
        test = "paired_z"
    return PairedResult(n, float(x.mean()), float(y.mean()), diff, se, float(lo), float(hi), float(p), n10, n01, test)


def compare_runs(
    run_a: Mapping[str, Mapping[Hashable, float]],
    run_b: Mapping[str, Mapping[Hashable, float]],
    *,
    n_boot: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
    tasks: Optional[Sequence[str]] = None,
) -> Dict[str, PairedResult]:
    """Per-task paired comparison plus the macro average over tasks.

    ``run_a`` and ``run_b`` map task name -> {item id -> score}. Only items present in both runs are used; a task whose
    two runs do not share every item raises, because silently dropping items changes the metric.

    The entry ``"macro"`` is the unweighted mean over tasks (how avg8-style numbers are defined). Its interval comes
    from resampling items inside each task independently, so a large task does not dominate and each task keeps its
    1/T weight. Its p-value is the z-test on the combined standard error.
    """
    names = list(tasks) if tasks is not None else sorted(set(run_a) & set(run_b))
    if not names:
        raise ValueError("the two runs share no task")
    out: Dict[str, PairedResult] = {}
    rng = np.random.default_rng(seed)
    macro_boot = np.zeros(n_boot, dtype=np.float64)
    var = 0.0
    for t in names:
        if t not in run_a or t not in run_b:
            raise KeyError(f"task {t!r} is missing from one of the runs")
        ia, ib = run_a[t], run_b[t]
        if set(ia) != set(ib):
            only_a, only_b = len(set(ia) - set(ib)), len(set(ib) - set(ia))
            raise ValueError(f"task {t!r}: item sets differ ({only_a} only in a, {only_b} only in b)")
        keys = sorted(ia, key=repr)
        x = np.array([ia[k] for k in keys], dtype=np.float64)
        y = np.array([ib[k] for k in keys], dtype=np.float64)
        out[t] = paired_bootstrap(x, y, n_boot=n_boot, level=level, seed=int(rng.integers(2 ** 31)))
        macro_boot += _bootstrap_means(x - y, n_boot, rng, None, 0)
        if math.isfinite(out[t].stderr):
            var += out[t].stderr ** 2
    k = len(names)
    macro_boot /= k
    diff = sum(out[t].diff for t in names) / k
    se = math.sqrt(var) / k
    lo, hi = np.quantile(macro_boot, [(1 - level) / 2, 1 - (1 - level) / 2])
    p = 2.0 * (1.0 - _N01.cdf(abs(diff) / se)) if se > 0 else (1.0 if diff == 0 else 0.0)
    out["macro"] = PairedResult(
        sum(out[t].n for t in names),
        sum(out[t].mean_a for t in names) / k,
        sum(out[t].mean_b for t in names) / k,
        diff, se, float(lo), float(hi), float(p), -1, -1, "paired_z",
    )
    return out


def min_detectable_difference(n: int, disagreement: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true accuracy difference a paired test on ``n`` items detects with the given power.

    ``disagreement`` is the fraction of items on which the two runs differ (measure it on a pair of real checkpoints;
    neighbouring checkpoints of one run typically disagree on 5-15 % of multiple-choice items). Uses the normal
    approximation var(a - b) ~= disagreement for small differences.

    Example: 1,000 items and 10 % disagreement resolve about 2.8 points; a 0.3-point change needs about 87,000 items.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < disagreement <= 1.0:
        raise ValueError("disagreement must be in (0, 1]")
    z = _N01.inv_cdf(1 - alpha / 2) + _N01.inv_cdf(power)
    return z * math.sqrt(disagreement / n)
