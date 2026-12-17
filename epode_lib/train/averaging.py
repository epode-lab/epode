"""Weighted averaging of checkpoints in weight space.

Averaging the weights of several checkpoints of one run (uniformly over a late window, or with more weight on recent
ones) usually evaluates better than the last checkpoint alone while the learning rate is still high, because the
iterates scatter around a better point than any single one of them. This module provides the weightings and a
memory-bounded averaging routine.

Design points:

  * one tensor at a time: for every parameter name the tensors of all checkpoints are combined and released before the
    next name is read, so peak memory is about one checkpoint plus one tensor per source (pass memory-mapped state
    dicts for large models);
  * accumulation in float32 for 16-bit weights and in float64 for float32 weights, then a cast back to the original
    dtype, so that the average of bf16 checkpoints is not rounded at every addition;
  * non-floating tensors (step counters, integer buffers) are not averaged: the value from the last checkpoint is kept;
  * strict by default: all checkpoints must have exactly the same names, shapes and dtypes.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Mapping, Optional, Sequence


def averaging_weights(n: int, kind: str = "uniform", *, tail: int = 5, first: float = 3.0, step: float = 2.0, decay: float = 0.9) -> List[float]:
    """Normalised weights for ``n`` checkpoints ordered from oldest to newest.

    kind
        "uniform"   1/n each
        "linear"    proportional to 1, 2, ..., n
        "exp"       proportional to decay ** (n - 1 - i): an exponential moving average over checkpoints
        "tail_ramp" weight 1 for all but the last ``tail`` checkpoints, which get first, first + step, ... (with the
                    defaults the last five get 3, 5, 7, 9, 11): a uniform average that leans towards the newest ones
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if kind == "uniform":
        w = [1.0] * n
    elif kind == "linear":
        w = [float(i + 1) for i in range(n)]
    elif kind == "exp":
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        w = [decay ** (n - 1 - i) for i in range(n)]
    elif kind == "tail_ramp":
        if tail < 0 or first <= 0 or step < 0:
            raise ValueError("need tail >= 0, first > 0 and step >= 0")
        t = min(tail, n)
        w = [1.0] * (n - t) + [first + step * i for i in range(t)]
    else:
        raise ValueError(f"unknown kind {kind!r}")
    s = math.fsum(w)
    return [x / s for x in w]


def _check_weights(weights: Sequence[float], n: int) -> List[float]:
    if len(weights) != n:
        raise ValueError(f"{len(weights)} weights for {n} checkpoints")
    if any((not math.isfinite(w)) or w < 0 for w in weights):
        raise ValueError("weights must be finite and not negative")
    s = math.fsum(weights)
    if s <= 0:
        raise ValueError("weights sum to zero")
    return [w / s for w in weights]


def average_state_dicts(
    states: Sequence[Mapping[str, "object"]],
    weights: Optional[Sequence[float]] = None,
    *,
    skip: Optional[Callable[[str], bool]] = None,
) -> Dict[str, "object"]:
    """Weighted average of state dicts holding torch tensors.

    ``weights`` defaults to uniform and is normalised to sum to one. ``skip(name)`` returning True copies the tensor
    from the last checkpoint instead of averaging it (use it for buffers that must not be mixed).
    """
    import torch

    if not states:
        raise ValueError("no checkpoints")
    w = _check_weights(weights if weights is not None else [1.0] * len(states), len(states))
    names = list(states[-1].keys())
    for i, s in enumerate(states[:-1]):
        if set(s.keys()) != set(names):
            missing = sorted(set(names) - set(s.keys()))[:3]
            extra = sorted(set(s.keys()) - set(names))[:3]
            raise KeyError(f"checkpoint {i} has different parameter names (missing {missing}, unexpected {extra})")
    out: Dict[str, object] = {}
    for name in names:
        ref = states[-1][name]
        if not torch.is_tensor(ref):
            out[name] = ref
            continue
        for i, s in enumerate(states[:-1]):
            t = s[name]
            if t.shape != ref.shape or t.dtype != ref.dtype:
                raise ValueError(f"{name}: checkpoint {i} has {tuple(t.shape)} {t.dtype}, the last one {tuple(ref.shape)} {ref.dtype}")
        if not ref.is_floating_point() or (skip is not None and skip(name)):
            out[name] = ref.clone()
            continue
        acc_dtype = torch.float64 if ref.dtype in (torch.float32, torch.float64) else torch.float32
        acc = torch.zeros(ref.shape, dtype=acc_dtype)
        for wi, s in zip(w, states):
            if wi:
                acc.add_(s[name].to(dtype=acc_dtype, device="cpu"), alpha=wi)
        out[name] = acc.to(ref.dtype)
    return out


def interpolate_state_dicts(a: Mapping[str, "object"], b: Mapping[str, "object"], alpha: float, **kwargs) -> Dict[str, "object"]:
    """``(1 - alpha) * a + alpha * b``. Non-floating tensors and skipped names are taken from ``b``."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    return average_state_dicts([a, b], [1.0 - alpha, alpha], **kwargs)
