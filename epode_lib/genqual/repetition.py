"""Repetition and stopping metrics for generated text.

All functions take a sequence of hashable tokens (token ids, words or characters), so they work on raw model output
without a tokenizer round trip.

    seq_rep_n   1 - |unique n-grams| / |n-grams| within one sequence (Welleck et al., 2020, "Neural Text Generation
                with Unlikelihood Training"; they report n = 4)
    rep_w       fraction of tokens that already occur among the previous w tokens (the same paper's rep/l)
    distinct_n  |unique n-grams| / |n-grams| over a set of sequences (Li et al., 2016); higher is more diverse
    find_loop   detects the degenerate tail "A B C A B C A B C ..." and reports where it starts
    generation_report   the above over a batch, plus how the generations ended (stop token, length limit, loop)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Hashable, Iterable, Optional, Sequence


def _ngrams(seq: Sequence[Hashable], n: int):
    return (tuple(seq[i:i + n]) for i in range(len(seq) - n + 1))


def seq_rep_n(seq: Sequence[Hashable], n: int = 4) -> float:
    """Share of duplicated n-grams in one sequence; 0.0 when the sequence is shorter than n."""
    if n < 1:
        raise ValueError("n must be at least 1")
    total = len(seq) - n + 1
    if total <= 0:
        return 0.0
    return 1.0 - len(set(_ngrams(seq, n))) / total


def rep_w(seq: Sequence[Hashable], w: int = 16) -> float:
    """Fraction of tokens (from the second on) that occur among the previous ``w`` tokens."""
    if w < 1:
        raise ValueError("w must be at least 1")
    if len(seq) < 2:
        return 0.0
    hits = sum(seq[i] in seq[max(0, i - w):i] for i in range(1, len(seq)))
    return hits / (len(seq) - 1)


def distinct_n(seqs: Iterable[Sequence[Hashable]], n: int = 2) -> float:
    """Unique n-grams divided by all n-grams over a collection of sequences; NaN when there is no n-gram."""
    seen = set()
    total = 0
    for s in seqs:
        for g in _ngrams(s, n):
            seen.add(g)
            total += 1
    return len(seen) / total if total else float("nan")


@dataclass(frozen=True)
class Loop:
    start: int       # index where the periodic tail begins
    period: int      # length of the repeated unit
    repeats: float   # how many times the unit occurs in the tail (may end mid-unit)


def find_loop(seq: Sequence[Hashable], *, max_period: int = 64, min_repeats: int = 3, min_tail: int = 12) -> Optional[Loop]:
    """Detect a periodic tail: the sequence ends in the same unit repeated at least ``min_repeats`` times.

    Returns the loop with the shortest period, extended backwards as far as the periodicity holds, or None. The tail
    must also be at least ``min_tail`` tokens long, so that "ha ha ha" in ordinary text is not reported.
    """
    n = len(seq)
    for p in range(1, min(max_period, n // min_repeats) + 1):
        # length of the longest suffix with period p
        k = 0
        while k < n - p and seq[n - 1 - k] == seq[n - 1 - k - p]:
            k += 1
        tail = k + p
        if k >= p * (min_repeats - 1) and tail >= min_tail:
            return Loop(start=n - tail, period=p, repeats=tail / p)
    return None


def generation_report(
    generations: Sequence[Sequence[Hashable]],
    *,
    stop_token: Optional[Hashable] = None,
    max_new_tokens: Optional[int] = None,
    n: int = 4,
) -> Dict[str, float]:
    """Batch summary: mean seq-rep-n, mean rep-16, distinct-1/2, and how generations ended.

    A generation "stopped" when its last token is ``stop_token``; it "hit the limit" when it has ``max_new_tokens``
    tokens and did not stop; it "looped" when ``find_loop`` reports a periodic tail. The stop token itself is excluded
    from the repetition statistics.
    """
    if not generations:
        raise ValueError("no generations")
    bodies, stopped, limit, looped = [], 0, 0, 0
    for g in generations:
        ended = stop_token is not None and len(g) > 0 and g[-1] == stop_token
        body = g[:-1] if ended else g
        bodies.append(body)
        stopped += ended
        limit += (not ended) and max_new_tokens is not None and len(g) >= max_new_tokens
        looped += find_loop(body) is not None
    m = len(generations)
    return {
        "generations": float(m),
        "mean_length": sum(len(b) for b in bodies) / m,
        f"seq_rep_{n}": sum(seq_rep_n(b, n) for b in bodies) / m,
        "rep_16": sum(rep_w(b, 16) for b in bodies) / m,
        "distinct_1": distinct_n(bodies, 1),
        "distinct_2": distinct_n(bodies, 2),
        "stop_rate": stopped / m,
        "limit_rate": limit / m,
        "loop_rate": looped / m,
    }
