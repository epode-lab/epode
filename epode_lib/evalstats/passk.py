"""pass@k from n samples per problem.

The estimator is the unbiased one of Chen et al., "Evaluating Large Language Models Trained on Code" (2021): with c
correct samples out of n drawn for a problem, the probability that at least one of k samples drawn without replacement
is correct is 1 - C(n - c, k) / C(n, k). Averaging min(1, c > 0) over the first k samples instead is biased downward,
and 1 - (1 - c/n)^k is biased as well.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple, Union

import numpy as np

Outcome = Union[Sequence[bool], Tuple[int, int]]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one problem with ``c`` correct samples out of ``n``."""
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    if n - c < k:
        return 1.0
    # prod_{i = n-c+1}^{n} (1 - k / i) equals C(n-c, k) / C(n, k) and stays in [0, 1] without large factorials.
    i = np.arange(n - c + 1, n + 1, dtype=np.float64)
    return float(1.0 - np.prod(1.0 - k / i))


def _counts(outcomes: Iterable[Outcome]) -> Tuple[np.ndarray, np.ndarray]:
    ns, cs = [], []
    for o in outcomes:
        if isinstance(o, tuple) and len(o) == 2 and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in o):
            n, c = int(o[0]), int(o[1])
        else:
            n, c = len(o), int(sum(bool(v) for v in o))
        if n == 0:
            raise ValueError("a problem has no samples")
        ns.append(n)
        cs.append(c)
    if not ns:
        raise ValueError("no problems")
    return np.asarray(ns), np.asarray(cs)


def pass_at_k_table(
    outcomes: Iterable[Outcome],
    ks: Sequence[int] = (1, 2, 4, 8, 16, 32),
    *,
    n_boot: int = 2_000,
    level: float = 0.95,
    seed: int = 0,
) -> Dict[int, Dict[str, float]]:
    """pass@k over a problem set, with a bootstrap interval over problems.

    ``outcomes`` holds one entry per problem: either the list of per-sample pass/fail flags or a ``(n, c)`` pair.
    Values of k larger than a problem's n are skipped for the whole table (pass@k is undefined there).
    Returns ``{k: {"pass_at_k", "ci_low", "ci_high", "problems"}}``.

    The interval covers the choice of problems only. Sampling noise inside a problem is already averaged out by the
    estimator, and its remaining variance is small next to the between-problem variance for n >= 2k.
    """
    ns, cs = _counts(outcomes)
    rng = np.random.default_rng(seed)
    m = ns.size
    table: Dict[int, Dict[str, float]] = {}
    for k in ks:
        if k < 1 or k > int(ns.min()):
            continue
        per = np.array([pass_at_k(int(n), int(c), k) for n, c in zip(ns, cs)])
        counts = rng.multinomial(m, np.full(m, 1.0 / m), size=n_boot)
        boots = (counts * per).sum(axis=1) / m
        lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
        table[k] = {"pass_at_k": float(per.mean()), "ci_low": float(lo), "ci_high": float(hi), "problems": float(m)}
    return table
