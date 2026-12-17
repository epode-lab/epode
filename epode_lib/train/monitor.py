"""Watch a training log for the failures that cost runs: loss spikes, gradient-norm surges, skipped steps, stalls, and a
loss that stops improving.

The input is the trainer's JSON-lines log. Two kinds of lines are used:

  * ``{"event": "step_audit", ...}`` every step: ``step``, ``loss_full``, ``gnorm_full``, ``skipped``, ``tokens``, ``time``;
  * progress lines every KF_LOG_EVERY steps (no ``event`` key): ``step``, ``loss``, ``gnorm``, ``lr``, ``tok_s`` and the
    router statistics of the MoE layers: ``router_cv`` (largest per-layer coefficient of variation of the expert load),
    ``cv_layers`` (one value per MoE layer), ``load_min`` / ``load_max`` (least and most used expert, relative to the mean
    load) and ``dead`` (experts that received no token).

Router health (``check_router``): in a healthy Odyssey run router_cv stays near 0.1 and the load between about 0.65 and
2 times the mean; the early-layer oscillation of 2026-12-04 reached router_cv 1.7. The default limits sit well between.

Spikes are judged against the recent past, not a fixed threshold: a step is a spike when its value lies more than
``z`` robust standard deviations above the median of the previous ``window`` steps (robust SD = 1.4826 x median absolute
deviation). A data-mix switch changes the loss level for good; ``level_shift`` reports when the median of the latest
window has moved, which is not an alarm by itself.

    python -m epode_lib.train.monitor log.jsonl [--window 50] [--z 6]

exits with status 1 when there is a spike, a surge, a skipped step, a stall or a router alarm in the last ``--recent``
steps (warnings are printed but do not change the status).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Sequence


@dataclass(frozen=True)
class Alert:
    step: int
    kind: str           # loss_spike, gnorm_surge, skipped, stall, non_finite
    value: float
    reference: float    # the median (or typical step time) it was compared with
    detail: str


def read_steps(lines: Iterable[str]) -> List[Dict]:
    out = []
    for line in lines:
        line = line.strip()
        if not line or '"step_audit"' not in line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("event") == "step_audit" and isinstance(r.get("step"), int):
            out.append(r)
    out.sort(key=lambda r: r["step"])
    return out


def read_progress(lines: Iterable[str]) -> List[Dict]:
    """Progress lines that carry router statistics, one per step (the last line wins if a step repeats after a resume)."""
    by_step: Dict[int, Dict] = {}
    for line in lines:
        if '"router_cv"' not in line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r.get("step"), int) and "event" not in r:
            r.pop("epochs", None)
            by_step[r["step"]] = r
    return [by_step[k] for k in sorted(by_step)]


def check_router(rows: Sequence[Dict], *, cv_warn: float = 0.25, cv_alarm: float = 0.4, layer_jump: float = 3.0,
                 load_min_floor: float = 0.3, load_max_ceiling: float = 4.0, slow: float = 0.75, window: int = 30) -> List[Dict]:
    """Router and throughput alerts from progress lines.

    router_cv above ``cv_warn`` / ``cv_alarm``; one layer's cv more than ``layer_jump`` times that layer's median over the
    previous ``window`` lines (an oscillation starting in one layer); experts with no tokens; the least / most used expert
    outside [``load_min_floor``, ``load_max_ceiling``] times the mean; tokens per second below ``slow`` times the recent
    median (a slowdown such as a jammed disk or a competing process).
    """
    out: List[Dict] = []
    for i, r in enumerate(rows):
        s = r["step"]
        cv = r.get("router_cv")
        if isinstance(cv, (int, float)):
            if cv >= cv_alarm:
                out.append(asdict(Alert(s, "router_cv_alarm", cv, cv_alarm, "expert load is far from balanced")))
            elif cv >= cv_warn:
                out.append(asdict(Alert(s, "router_cv_warn", cv, cv_warn, "expert load drifting from balance")))
        layers = r.get("cv_layers") or []
        past = [p.get("cv_layers") or [] for p in rows[max(0, i - window):i]]
        if len(past) >= 5:
            for j, v in enumerate(layers):
                hist = [p[j] for p in past if len(p) > j]
                if len(hist) >= 5:
                    med = statistics.median(hist)
                    if med > 0 and v > layer_jump * med and v > 0.15:
                        out.append(asdict(Alert(s, "layer_cv_jump", v, med, f"MoE layer {j}: {v / med:.1f}x its recent median")))
        if r.get("dead"):
            out.append(asdict(Alert(s, "dead_experts", float(r["dead"]), 0.0, "experts received no token")))
        lo, hi = r.get("load_min"), r.get("load_max")
        if isinstance(lo, (int, float)) and lo < load_min_floor:
            out.append(asdict(Alert(s, "expert_starved", lo, load_min_floor, "least used expert below the floor")))
        if isinstance(hi, (int, float)) and hi > load_max_ceiling:
            out.append(asdict(Alert(s, "expert_overloaded", hi, load_max_ceiling, "most used expert above the ceiling")))
        tps = [p.get("tok_s") for p in rows[max(0, i - window):i] if isinstance(p.get("tok_s"), (int, float))]
        if len(tps) >= 5 and isinstance(r.get("tok_s"), (int, float)):
            med = statistics.median(tps)
            if r["tok_s"] < slow * med:
                out.append(asdict(Alert(s, "slowdown", r["tok_s"], med, f"{r['tok_s'] / med:.0%} of the recent tokens per second")))
    return out


def _robust(xs: Sequence[float]):
    med = statistics.median(xs)
    mad = statistics.median(abs(x - med) for x in xs)
    return med, 1.4826 * mad


def check_steps(steps: Sequence[Dict], *, window: int = 50, z: float = 6.0, min_rel: float = 0.02, stall_factor: float = 5.0) -> Dict:
    """Alerts and a summary over parsed step records.

    ``min_rel``: a loss spike must also exceed the median by this fraction (so that a perfectly flat loss, whose MAD is
    zero, does not alarm on noise). ``stall_factor``: a gap between consecutive steps longer than this many times the
    median step time is a stall.
    """
    alerts: List[Alert] = []
    loss = [float(r.get("loss_full", float("nan"))) for r in steps]
    gn = [float(r.get("gnorm_full", float("nan"))) for r in steps]
    times = [r.get("time") for r in steps]
    dts = [b - a for a, b in zip(times, times[1:]) if a is not None and b is not None and b > a]
    typical_dt = statistics.median(dts) if dts else float("nan")
    for i, r in enumerate(steps):
        s = r["step"]
        if r.get("skipped"):
            alerts.append(Alert(s, "skipped", 1.0, 0.0, "the trainer skipped this update"))
        for name, xs in (("loss", loss), ("gnorm", gn)):
            v = xs[i]
            if not math.isfinite(v):
                alerts.append(Alert(s, "non_finite", v, float("nan"), f"{name} is not finite"))
                continue
            past = [x for x in xs[max(0, i - window):i] if math.isfinite(x)]
            if len(past) < min(window, 10):
                continue
            med, sd = _robust(past)
            if name == "loss":
                if v > med + max(z * sd, min_rel * abs(med)):
                    alerts.append(Alert(s, "loss_spike", v, med, f"{(v - med) / max(sd, 1e-12):.1f} robust SD above the median"))
            elif v > med + z * max(sd, 0.05 * med) and v > 2.0 * med:
                alerts.append(Alert(s, "gnorm_surge", v, med, f"{v / med:.1f}x the median"))
        if i > 0 and dts and times[i] is not None and times[i - 1] is not None:
            gap = times[i] - times[i - 1]
            if gap > stall_factor * typical_dt:
                alerts.append(Alert(s, "stall", gap, typical_dt, f"{gap:.0f} s since the previous step"))
    summary: Dict = {"steps": len(steps)}
    if steps:
        fin = [x for x in loss if math.isfinite(x)]
        summary.update(first_step=steps[0]["step"], last_step=steps[-1]["step"], seconds_per_step=typical_dt)
        if len(fin) >= 2 * window:
            a, b = statistics.median(fin[-2 * window:-window]), statistics.median(fin[-window:])
            summary.update(loss_median_prev=a, loss_median_last=b, level_shift=b - a)
        if typical_dt and math.isfinite(typical_dt) and steps[-1].get("tokens"):
            summary["tokens_per_second"] = steps[-1]["tokens"] / typical_dt
    return {"alerts": [asdict(a) for a in alerts], "summary": summary}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m epode_lib.train.monitor", description="Check a training log for spikes and stalls.")
    ap.add_argument("log")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--z", type=float, default=6.0)
    ap.add_argument("--recent", type=int, default=100, help="exit status 1 only for alerts within the last N steps")
    a = ap.parse_args(argv)
    with open(a.log, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    steps, progress = read_steps(lines), read_progress(lines)
    rep = check_steps(steps, window=a.window, z=a.z)
    rep["alerts"] += check_router(progress)
    rep["alerts"].sort(key=lambda x: x["step"])
    s = rep["summary"]
    if progress:
        s["router_cv_last"] = progress[-1].get("router_cv")
        s["last_step"] = max(s.get("last_step", 0), progress[-1]["step"])
    print(json.dumps(s))
    last = s.get("last_step", 0)
    recent = [x for x in rep["alerts"] if x["step"] > last - a.recent and not x["kind"].endswith("_warn")]
    for x in rep["alerts"]:
        print(f"step {x['step']:>7d} {x['kind']:12s} {x['value']:.4g} (reference {x['reference']:.4g}) {x['detail']}")
    return 1 if recent else 0


if __name__ == "__main__":
    raise SystemExit(main())
