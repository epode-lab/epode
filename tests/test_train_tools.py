"""epode_lib.train: the warm-up / stable / decay schedule and checkpoint averaging."""
import math

import pytest

from epode_lib.train import WSDSchedule, averaging_weights, decay_from_now


def test_wsd_phases_and_values():
    s = WSDSchedule(base_lr=4e-4, total_steps=71_526, warmup_steps=2_000, decay_steps=7_153, final_ratio=0.1)
    assert s.decay_start == 64_373
    assert s.lr(0) == pytest.approx(4e-4 / 2000) and s.lr(1_999) == pytest.approx(4e-4)
    assert s.phase(0) == "warmup" and s.phase(2_000) == "stable" and s.phase(64_372) == "stable" and s.phase(64_373) == "decay"
    assert s.lr(30_000) == 4e-4 and s.lr(64_373) == pytest.approx(4e-4)
    assert s.lr(71_526) == pytest.approx(4e-5) and s.lr(80_000) == pytest.approx(4e-5)      # clamps after the end
    mid = 64_373 + 7_153 / 2
    assert s.multiplier(int(mid)) == pytest.approx(0.55, abs=1e-3)                           # halfway between 1.0 and 0.1
    lrs = [s.lr(t) for t in range(0, 71_527, 97)]
    peak = lrs.index(max(lrs))
    assert all(a <= b + 1e-18 for a, b in zip(lrs[:peak], lrs[1:peak + 1]))                  # rises, then never rises again
    assert all(a >= b - 1e-18 for a, b in zip(lrs[peak:], lrs[peak + 1:]))


@pytest.mark.parametrize("shape, half", [("linear", 0.5), ("cosine", 0.5), ("sqrt", 1 - math.sqrt(0.5))])
def test_decay_shapes_share_endpoints(shape, half):
    s = WSDSchedule(1.0, 1_000, 0, 400, final_ratio=0.0, shape=shape)
    assert s.multiplier(600) == pytest.approx(1.0) and s.multiplier(1_000) == pytest.approx(0.0)
    assert s.multiplier(800) == pytest.approx(half)


def test_decay_from_now_and_validation():
    s = decay_from_now(4e-4, 33_500, 100)
    assert s.total_steps == 33_600 and s.lr(33_500) == pytest.approx(4e-4) and s.lr(33_600) == pytest.approx(4e-5)
    assert s.lr(33_550) == pytest.approx(4e-4 * 0.55)
    assert WSDSchedule(1e-3, 100).lr(57) == 1e-3                                             # no warm-up, no decay
    for bad in (dict(base_lr=0, total_steps=10), dict(base_lr=1, total_steps=10, warmup_steps=6, decay_steps=6),
                dict(base_lr=1, total_steps=10, shape="step"), dict(base_lr=1, total_steps=10, final_ratio=1.5)):
        with pytest.raises(ValueError):
            WSDSchedule(**bad)
    with pytest.raises(ValueError):
        decay_from_now(1e-3, 10, 0)


def test_averaging_weights():
    assert averaging_weights(4) == [0.25] * 4
    assert averaging_weights(3, "linear") == pytest.approx([1 / 6, 2 / 6, 3 / 6])
    w = averaging_weights(26, "tail_ramp")                                                   # 21 ones, then 3, 5, 7, 9, 11
    assert sum(w) == pytest.approx(1.0) and w[0] == pytest.approx(1 / 56) and w[-1] == pytest.approx(11 / 56)
    assert averaging_weights(3, "tail_ramp") == pytest.approx([3 / 15, 5 / 15, 7 / 15])      # fewer checkpoints than the tail
    e = averaging_weights(3, "exp", decay=0.5)
    assert e == pytest.approx([1 / 7, 2 / 7, 4 / 7])
    with pytest.raises(ValueError):
        averaging_weights(0)
    with pytest.raises(ValueError):
        averaging_weights(3, "median")


def test_average_state_dicts():
    torch = pytest.importorskip("torch")
    from epode_lib.train import average_state_dicts, interpolate_state_dicts

    def sd(v, step):
        return {"w": torch.full((2, 3), v, dtype=torch.bfloat16), "b": torch.full((3,), v, dtype=torch.float32),
                "step": torch.tensor(step), "router.bias": torch.full((4,), v, dtype=torch.float32), "note": "meta"}

    a, b, c = sd(1.0, 100), sd(2.0, 200), sd(4.0, 300)
    avg = average_state_dicts([a, b, c], [1, 1, 2])
    assert avg["w"].dtype == torch.bfloat16 and avg["b"].dtype == torch.float32
    assert torch.allclose(avg["b"], torch.full((3,), 2.75)) and torch.allclose(avg["w"].float(), torch.full((2, 3), 2.75))
    assert avg["step"].item() == 300 and avg["note"] == "meta"                               # not averaged: taken from the last
    kept = average_state_dicts([a, b, c], skip=lambda n: n.startswith("router."))
    assert torch.equal(kept["router.bias"], c["router.bias"]) and torch.allclose(kept["b"], torch.full((3,), 7 / 3))
    mix = interpolate_state_dicts(a, c, 0.35)
    assert torch.allclose(mix["b"], torch.full((3,), 1 * 0.65 + 4 * 0.35))
    assert a["b"][0].item() == 1.0                                                           # inputs are not modified

    # bf16 keeps only 8 significant bits: summing in bf16 would lose the small terms, the float32 accumulator does not
    tiny = [{"w": torch.tensor([256.0], dtype=torch.bfloat16)}] + [{"w": torch.tensor([1.0], dtype=torch.bfloat16)}] * 255
    naive = tiny[0]["w"].clone()
    for t in tiny[1:]:
        naive += t["w"]
    assert naive.item() == 256.0                                                             # every +1 was rounded away
    assert average_state_dicts(tiny)["w"].float().item() == pytest.approx(511 / 256, rel=1e-2)

    with pytest.raises(KeyError):
        average_state_dicts([{"w": a["w"]}, {"v": a["w"]}])
    with pytest.raises(ValueError):
        average_state_dicts([{"w": a["w"]}, {"w": a["b"]}])
    with pytest.raises(ValueError):
        average_state_dicts([a, b], [1, -1])
    with pytest.raises(ValueError):
        interpolate_state_dicts(a, b, 1.5)


def _log(n=300, spike_at=None, surge_at=None, skip_at=None, stall_at=None, shift_at=None, shift=0.03, seed=0):
    import json
    import random

    rnd = random.Random(seed)
    t = 1_797_000_000.0
    lines = ['{"event": "start", "step": 0}']
    for s in range(1, n + 1):
        loss = 1.70 + rnd.gauss(0, 0.01) + (shift if shift_at and s >= shift_at else 0.0)
        gn = 0.02 + rnd.gauss(0, 0.001)
        if s == spike_at:
            loss += 0.4
        if s == surge_at:
            gn *= 8
        t += 96.0 + rnd.gauss(0, 1) + (2000 if s == stall_at else 0)
        lines.append(json.dumps({"time": t, "event": "step_audit", "step": s, "loss_full": loss, "gnorm_full": gn,
                                 "skipped": s == skip_at, "tokens": 4194304, "data_sha256": "x"}))
    return lines


def test_monitor_quiet_run_has_no_alerts():
    from epode_lib.train import check_steps, read_steps

    rep = check_steps(read_steps(_log()))
    assert rep["alerts"] == []
    s = rep["summary"]
    assert s["steps"] == 300 and s["last_step"] == 300 and 95 < s["seconds_per_step"] < 97
    assert 43_000 < s["tokens_per_second"] < 44_500 and abs(s["level_shift"]) < 0.01


def test_monitor_finds_each_failure():
    from epode_lib.train import check_steps, read_steps

    rep = check_steps(read_steps(_log(spike_at=200, surge_at=150, skip_at=120, stall_at=250)))
    got = {(a["step"], a["kind"]) for a in rep["alerts"]}
    assert got == {(200, "loss_spike"), (150, "gnorm_surge"), (120, "skipped"), (250, "stall")}


def test_monitor_level_shift_is_not_a_spike():
    from epode_lib.train import check_steps, read_steps

    rep = check_steps(read_steps(_log(shift_at=251, shift=0.03)))      # a mix switch: +0.03 for good, 3 SD of the noise
    assert rep["alerts"] == []
    assert 0.02 < rep["summary"]["level_shift"] < 0.04


def test_monitor_cli(tmp_path, capsys):
    from epode_lib.train.monitor import main

    p = tmp_path / "log.jsonl"
    p.write_text("\n".join(_log(n=200, spike_at=190)) + "\nnot json\n")
    assert main([str(p)]) == 1 and "loss_spike" in capsys.readouterr().out
    p.write_text("\n".join(_log(n=200)))
    assert main([str(p)]) == 0


def _progress(n=60, bad=None):
    import json

    rows = []
    for k in range(1, n + 1):
        cv_layers = [0.06 + 0.002 * (j % 5) for j in range(24)]
        r = {"time": 1.797e9 + 960 * k, "step": 10 * k, "loss": 1.84, "gnorm": 0.028, "lr": 0.0004, "tok_s": 92000 + 50 * (k % 7),
             "router_cv": 0.1, "cv_mean": 0.064, "cv_layers": cv_layers, "load_min": 0.74, "load_max": 1.3, "dead": 0,
             "epochs": {"fwedu4_c000": 0.47}}
        if bad and k == bad[0]:
            r.update(bad[1])
            if "layer0" in r:
                r["cv_layers"] = [r.pop("layer0")] + cv_layers[1:]
        rows.append(json.dumps(r))
    return rows


def test_router_quiet_and_each_alert():
    from epode_lib.train import check_router, read_progress

    assert check_router(read_progress(_progress())) == []
    cases = [({"router_cv": 0.3}, "router_cv_warn"), ({"router_cv": 1.7, "layer0": 1.7}, "router_cv_alarm"),
             ({"layer0": 0.4}, "layer_cv_jump"), ({"dead": 2}, "dead_experts"), ({"load_min": 0.1}, "expert_starved"),
             ({"load_max": 6.0}, "expert_overloaded"), ({"tok_s": 40000}, "slowdown")]
    for change, kind in cases:
        kinds = {a["kind"] for a in check_router(read_progress(_progress(bad=(40, change))))}
        assert kind in kinds, (change, kinds)


def test_progress_lines_deduplicate_resumed_steps():
    from epode_lib.train import read_progress

    lines = _progress(5) + _progress(5)[2:]                         # a resume repeats steps 30-50
    rows = read_progress(lines)
    assert [r["step"] for r in rows] == [10, 20, 30, 40, 50] and "epochs" not in rows[0]
