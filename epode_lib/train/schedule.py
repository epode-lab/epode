"""Warm-up, stable, decay learning-rate schedule.

The schedule has three phases, counted in optimizer steps:

    warm-up   steps [0, warmup)                       linear from 0 to the base rate
    stable    steps [warmup, total - decay_steps)     the base rate
    decay     steps [total - decay_steps, total]      from the base rate down to final_ratio * base

Keeping the stable phase open-ended is what makes one long run usable at many budgets: any checkpoint of the stable
phase can be finished with its own short decay (``decay_from_now``), and that decayed model is what a run of that
length would have produced. Checkpoints taken before any decay understate what the model can do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class WSDSchedule:
    base_lr: float
    total_steps: int
    warmup_steps: int = 0
    decay_steps: int = 0
    final_ratio: float = 0.1
    shape: str = "linear"            # "linear", "cosine" or "sqrt" (1 - sqrt(progress))

    def __post_init__(self) -> None:
        if self.base_lr <= 0:
            raise ValueError("base_lr must be positive")
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if self.warmup_steps < 0 or self.decay_steps < 0:
            raise ValueError("warmup_steps and decay_steps must not be negative")
        if self.warmup_steps + self.decay_steps > self.total_steps:
            raise ValueError("warm-up and decay together are longer than the run")
        if not 0.0 <= self.final_ratio <= 1.0:
            raise ValueError("final_ratio must be in [0, 1]")
        if self.shape not in ("linear", "cosine", "sqrt"):
            raise ValueError(f"unknown shape {self.shape!r}")

    @property
    def decay_start(self) -> int:
        return self.total_steps - self.decay_steps

    def multiplier(self, step: int) -> float:
        """Learning-rate multiplier in [0, 1] for the given step (the step about to be taken, starting at 0)."""
        if step < 0:
            raise ValueError("step must not be negative")
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        if self.decay_steps == 0 or step < self.decay_start:
            return 1.0
        progress = min(1.0, (step - self.decay_start) / self.decay_steps)
        if self.shape == "linear":
            keep = 1.0 - progress
        elif self.shape == "cosine":
            keep = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            keep = 1.0 - math.sqrt(progress)
        return self.final_ratio + (1.0 - self.final_ratio) * keep

    def lr(self, step: int) -> float:
        return self.base_lr * self.multiplier(step)

    def phase(self, step: int) -> str:
        if step < self.warmup_steps:
            return "warmup"
        if self.decay_steps and step >= self.decay_start:
            return "decay"
        return "stable"


def decay_from_now(base_lr: float, current_step: int, decay_steps: int, *, final_ratio: float = 0.1, shape: str = "linear") -> WSDSchedule:
    """Schedule that finishes a run of the stable phase: decay starts at ``current_step`` and lasts ``decay_steps``.

    The returned schedule has no warm-up and ``total_steps = current_step + decay_steps``; evaluate it only for steps
    from ``current_step`` on.
    """
    if current_step < 0 or decay_steps <= 0:
        raise ValueError("current_step must not be negative and decay_steps must be positive")
    return WSDSchedule(base_lr, current_step + decay_steps, 0, decay_steps, final_ratio, shape)
