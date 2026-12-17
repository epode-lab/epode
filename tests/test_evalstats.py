"""epode_lib.evalstats: paired comparisons, pass@k and answer-prior diagnostics, checked against values worked out by hand
or by brute force."""
import itertools
import math

import numpy as np
import pytest

from epode_lib.evalstats import (
    auc,
    binary_summary,
    compare_runs,
    mcnemar_exact,
    mean_stderr,
    min_detectable_difference,
    paired_bootstrap,
    pass_at_k,
    pass_at_k_table,
    prior_shift_report,
)


def test_mean_stderr_plain_and_clustered():
    m, se = mean_stderr([1, 0, 1, 1])
    assert m == 0.75 and math.isclose(se, math.sqrt(0.25 / 4), rel_tol=1e-12)      # sample variance 0.25
    # Two clusters whose items agree perfectly: only two independent observations, so the clustered error is larger.
    x = [1, 1, 1, 1, 0, 0, 0, 0]
    _, naive = mean_stderr(x)
    _, clustered = mean_stderr(x, clusters=["p"] * 4 + ["q"] * 4)
    assert clustered > naive
    assert math.isclose(clustered, math.sqrt(2 * (2 ** 2 + 2 ** 2)) / 8, rel_tol=1e-12)


def test_mcnemar_exact_matches_binomial():
    a = [1] * 9 + [0] * 1 + [1] * 40      # 9 items only a solves, 1 item only b solves, 40 both
    b = [0] * 9 + [1] * 1 + [1] * 40
    n10, n01, p = mcnemar_exact(a, b)
    assert (n10, n01) == (9, 1)
    assert math.isclose(p, 2 * (1 + 10) / 2 ** 10, rel_tol=1e-12)                  # 2 * P(X <= 1), X ~ Bin(10, 1/2)
    assert mcnemar_exact([1, 0, 1], [1, 0, 1]) == (0, 0, 1.0)
    with pytest.raises(ValueError):
        mcnemar_exact([0.5, 1], [1, 0])


def test_paired_bootstrap_sees_what_unpaired_errors_hide():
    rng = np.random.default_rng(1)
    n = 4000
    base = rng.random(n) < 0.7
    a = base.copy()
    flip = rng.choice(np.flatnonzero(~base), size=80, replace=False)               # a solves 80 more items, loses none
    a[flip] = True
    r = paired_bootstrap(a.astype(float), base.astype(float), seed=3)
    assert math.isclose(r.diff, 0.02, abs_tol=1e-12)
    assert r.significant and r.ci_low > 0.015 and r.ci_high < 0.025
    assert (r.n_a_only, r.n_b_only, r.test) == (80, 0, "mcnemar_exact") and r.p_value < 1e-20
    # The two unpaired standard errors would not separate 72 % from 70 % on 4,000 items.
    unpaired = math.hypot(mean_stderr(a.astype(float))[1], mean_stderr(base.astype(float))[1])
    assert r.diff < 2 * unpaired and r.stderr < unpaired / 4


def test_paired_bootstrap_no_difference_and_determinism():
    rng = np.random.default_rng(5)
    a = (rng.random(2000) < 0.6).astype(float)
    b = a.copy()
    swap = rng.choice(2000, size=200, replace=False)
    b[swap] = rng.permutation(a[swap])                                             # same accuracy, different items
    r1, r2 = paired_bootstrap(a, b, seed=9), paired_bootstrap(a, b, seed=9)
    assert r1 == r2 and r1.diff == 0.0 and not r1.significant and r1.p_value == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])


def test_paired_bootstrap_real_valued_scores():
    rng = np.random.default_rng(2)
    b = rng.random(500)
    a = b + 0.05 + rng.normal(0, 0.1, 500)
    r = paired_bootstrap(a, b, seed=0)
    assert r.test == "paired_z" and r.n_a_only == -1
    assert r.ci_low < 0.05 < r.ci_high and r.significant


def test_compare_runs_macro_weights_tasks_equally():
    rng = np.random.default_rng(0)
    big = {i: float(rng.random() < 0.5) for i in range(5000)}
    small = {i: 0.0 for i in range(100)}
    run_b = {"big": big, "small": small}
    run_a = {"big": dict(big), "small": {i: 1.0 if i < 20 else 0.0 for i in range(100)}}    # +20 points on the small task only
    out = compare_runs(run_a, run_b, seed=1)
    assert out["big"].diff == 0.0 and math.isclose(out["small"].diff, 0.2)
    assert math.isclose(out["macro"].diff, 0.1) and out["macro"].significant         # mean over tasks, not over items
    assert out["macro"].n == 5100
    with pytest.raises(ValueError):
        compare_runs({"t": {1: 1.0, 2: 0.0}}, {"t": {1: 1.0}})


def test_min_detectable_difference_examples():
    assert math.isclose(min_detectable_difference(1000, 0.10), 0.0280, abs_tol=2e-4)
    n = 87_000
    assert 0.0029 < min_detectable_difference(n, 0.10) < 0.0031


def test_pass_at_k_against_enumeration():
    for n, c, k in [(5, 2, 1), (5, 2, 3), (8, 3, 4), (6, 0, 2), (6, 6, 6), (7, 5, 3)]:
        flags = [1] * c + [0] * (n - c)
        subsets = list(itertools.combinations(range(n), k))
        exact = sum(any(flags[i] for i in s) for s in subsets) / len(subsets)
        assert math.isclose(pass_at_k(n, c, k), exact, rel_tol=1e-12, abs_tol=1e-12)
    assert pass_at_k(200, 1, 100) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        pass_at_k(4, 1, 5)


def test_pass_at_k_table_accepts_flags_and_counts():
    outcomes = [[True, False, False, False], (4, 0), [True, True, True, True], (4, 2)]
    t = pass_at_k_table(outcomes, ks=(1, 2, 4, 8), n_boot=500)
    assert set(t) == {1, 2, 4}                                                     # k = 8 exceeds the 4 samples per problem
    assert math.isclose(t[1]["pass_at_k"], (0.25 + 0 + 1 + 0.5) / 4)
    assert math.isclose(t[4]["pass_at_k"], 0.75)
    assert t[1]["ci_low"] <= t[1]["pass_at_k"] <= t[1]["ci_high"]
    assert t[1]["pass_at_k"] < t[2]["pass_at_k"] < t[4]["pass_at_k"]


def test_auc_with_ties_and_degenerate_classes():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]) == 1.0
    assert auc([1, 1, 0, 0], [0.1, 0.2, 0.3, 0.4]) == 0.0
    assert auc([0, 1, 0, 1], [1.0, 1.0, 1.0, 1.0]) == 0.5
    assert math.isclose(auc([0, 1, 1, 0], [0.1, 0.1, 0.9, 0.5]), (0.5 + 0 + 1 + 1) / 4)      # the four positive-negative pairs
    assert math.isnan(auc([1, 1], [0.2, 0.3]))


def test_prior_shift_is_separated_from_discrimination():
    rng = np.random.default_rng(7)
    n = 6000
    gold = (rng.random(n) < 0.62).astype(int)                                      # BoolQ-like base rate
    margin_a = np.where(gold == 1, 1.0, -1.0) + rng.normal(0, 1.2, n)
    margin_b = margin_a - 0.9                                                      # same ranking, shifted towards "no"
    rep = prior_shift_report(gold, margin_a, margin_b)
    assert rep["delta_accuracy"] < -0.04 and rep["yes_rate_b"] < rep["yes_rate_a"] - 0.15
    assert abs(rep["delta_auc"]) < 1e-12                                           # separation is unchanged
    assert abs(rep["separation_part"]) < 0.002                                     # the whole drop is the balance
    assert math.isclose(rep["separation_part"] + rep["balance_part"], rep["delta_accuracy"], abs_tol=1e-12)
    s = binary_summary(gold, margin_b)
    assert s.accuracy_matched > s.accuracy + 0.03 and s.accuracy_oracle >= s.accuracy_matched - 1e-9
    assert math.isclose(s.accuracy, s.base_rate * s.tpr + (1 - s.base_rate) * s.tnr, abs_tol=1e-12)


def test_binary_summary_oracle_threshold_small_case():
    s = binary_summary([0, 0, 1, 1, 1], [-3.0, -1.0, -2.0, -0.5, 2.0])
    assert s.accuracy == 0.6 and s.yes_rate == 0.2
    assert s.accuracy_oracle == 0.8 and -3.0 < s.threshold_oracle < -2.0


def test_holm_and_benjamini_hochberg():
    from epode_lib.evalstats import benjamini_hochberg, holm

    p = [0.001, 0.03, 0.04]
    assert holm(p) == pytest.approx([0.003, 0.06, 0.06])          # only the first survives at 0.05
    assert benjamini_hochberg(p) == pytest.approx([0.003, 0.04, 0.04])   # all three survive at 0.05
    assert holm([0.04, 0.001]) == pytest.approx([0.04, 0.002])     # input order is kept
    assert holm([]) == [] and benjamini_hochberg([0.5]) == [0.5]


def test_regression_gate_scales_with_noise():
    from epode_lib.evalstats import regression_gate

    n = 1000
    ref = np.array([1.0] * 700 + [0.0] * 300)
    cand = ref.copy()
    cand[:20] = 0.0                                                 # 20 items lost, none gained: -2.0 points
    r = paired_bootstrap(cand, ref, seed=0)
    assert math.isclose(r.diff, -0.02) and math.isclose(r.stderr, math.sqrt(0.02 * 0.98 / (n - 1)), rel_tol=1e-9)
    g = regression_gate(r)
    assert not g.passed and math.isclose(g.threshold, 2 * r.stderr)
    small = cand.copy()
    small[:20] = ref[:20]
    small[:3] = 0.0                                                 # -0.3 points
    assert regression_gate(paired_bootstrap(small, ref, seed=0)).passed


def test_read_items_and_cli(tmp_path, capsys):
    import gzip
    import json

    from epode_lib.evalstats import read_items
    from epode_lib.evalstats.items import main

    rng = np.random.default_rng(0)

    def write(path, shift):
        with gzip.open(path, "wt") as f:
            for task, base in (("arc_easy", 0.75), ("boolq", 0.7)):
                for i in range(400):
                    acc = float(rng.random() < base + shift)
                    f.write(json.dumps({"task": task, "doc_id": i, "doc_hash": f"{task}-{i}", "scores": {"acc": acc, "acc_norm": acc}}) + "\n")

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    write(tmp_path / "a" / "core.items.jsonl.gz", 0.0)
    write(tmp_path / "b" / "core.items.jsonl.gz", 0.0)
    ra = read_items(str(tmp_path / "a"))
    assert set(ra) == {"arc_easy", "boolq"} and len(ra["arc_easy"]) == 400
    assert main([str(tmp_path / "a"), str(tmp_path / "b"), "--n-boot", "500"]) == 0
    out = capsys.readouterr().out
    assert "arc_easy" in out and "macro" in out and "95% interval" in out
    dup = tmp_path / "dup.items.jsonl.gz"
    with gzip.open(dup, "wt") as f:
        f.write(json.dumps({"task": "t", "doc_id": 1, "scores": {"acc": 1}}) + "\n")
        f.write(json.dumps({"task": "t", "doc_id": 1, "scores": {"acc": 0}}) + "\n")
    with pytest.raises(ValueError):
        read_items(str(dup))


def test_read_items_accepts_full_lm_eval_samples(tmp_path):
    import json

    from epode_lib.evalstats import read_items

    samples = {"piqa": [{"doc_id": i, "doc_hash": f"h{i}", "metrics": ["acc", "acc_norm"], "acc": float(i % 2), "acc_norm": 1.0,
                         "resps": [["x"]], "doc": {"goal": "g"}} for i in range(6)],
               "winogrande": [{"doc_id": 0, "doc_hash": "w0", "metrics": ["acc"], "acc": True}]}
    p = tmp_path / "unit.items.json"
    p.write_text(json.dumps(samples))
    got = read_items(str(tmp_path))
    assert got["piqa"] == {f"h{i}": 1.0 for i in range(6)}                    # acc_norm preferred
    assert read_items(str(p), metric="acc")["piqa"]["h1"] == 1.0 and got["winogrande"] == {"w0": 1.0}
