"""Decisions from many comparisons at once.

Comparing two checkpoints on twenty tasks at the 5 % level reports about one "significant" task by chance alone.
``holm`` controls the chance of any false finding (family-wise error); ``benjamini_hochberg`` controls the expected
share of false findings among the reported ones (false discovery rate) and finds more when many effects are real.

``regression_gate`` replaces a fixed tolerance ("fail if a task drops by more than 0.3 points") with one that scales with
the paired noise of the task: a drop fails the gate only when it exceeds both a floor and z times its paired standard
error. A fixed 0.3-point tolerance is below the noise of most single tasks and fails good checkpoints at random.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from .paired import PairedResult


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, in the input order (monotone, capped at 1)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adj[i] = running
    return adj


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg adjusted p-values (q-values), in the input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i], reverse=True)
    adj = [0.0] * m
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k                                          # 1-based rank in ascending order
        running = min(running, p_values[i] * m / rank)
        adj[i] = min(1.0, running)
    return adj


@dataclass(frozen=True)
class GateResult:
    passed: bool
    diff: float          # candidate - reference
    threshold: float     # largest drop that still passes (a positive number)
    stderr: float
    reason: str


def regression_gate(result: PairedResult, *, floor: float = 0.003, z: float = 2.0) -> GateResult:
    """Pass unless the candidate (run a) is worse than the reference (run b) by more than max(floor, z * paired SE).

    ``floor`` and the result are fractions (0.003 = 0.3 points).
    """
    thr = max(floor, z * result.stderr)
    if result.diff >= -thr:
        return GateResult(True, result.diff, thr, result.stderr, "within noise" if result.diff < 0 else "not worse")
    return GateResult(False, result.diff, thr, result.stderr, f"drop {-result.diff:.4f} exceeds {thr:.4f}")
