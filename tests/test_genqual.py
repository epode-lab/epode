"""epode_lib.genqual: repetition metrics and the diversity-preserving selection of verified samples."""
import math

import pytest

from epode_lib.genqual import (
    cluster_key_code,
    cluster_key_text,
    distinct_n,
    find_loop,
    generation_report,
    rep_w,
    select_verified,
    seq_rep_n,
)


def test_seq_rep_n_hand_values():
    assert seq_rep_n([1, 2, 3, 4, 5, 6], 4) == 0.0
    assert seq_rep_n([1, 2, 3], 4) == 0.0
    # a b a b a b: bigrams ab ba ab ba ab -> 2 unique of 5
    assert math.isclose(seq_rep_n("ababab", 2), 1 - 2 / 5)
    assert math.isclose(seq_rep_n([7] * 10, 4), 1 - 1 / 7)
    with pytest.raises(ValueError):
        seq_rep_n([1, 2], 0)


def test_rep_w_and_distinct_n():
    assert rep_w([1, 2, 3, 4], 16) == 0.0
    assert rep_w([1, 1, 1, 1], 16) == 1.0
    assert math.isclose(rep_w([1, 2, 3, 1], 2), 0.0)             # the earlier 1 is outside the window of 2
    assert math.isclose(rep_w([1, 2, 3, 1], 3), 1 / 3)
    assert distinct_n([[1, 2, 3], [1, 2, 4]], 1) == 4 / 6
    assert distinct_n([[1, 2, 3], [1, 2, 4]], 2) == 3 / 4
    assert math.isnan(distinct_n([[1]], 2))


def test_find_loop_reports_start_period_and_repeats():
    seq = list(range(100, 120)) + [1, 2, 3] * 6
    loop = find_loop(seq)
    assert loop is not None and (loop.start, loop.period, loop.repeats) == (20, 3, 6.0)
    # the loop may stop in the middle of a unit
    loop = find_loop(list(range(50, 60)) + [1, 2, 3, 4] * 4 + [1, 2])
    assert loop.period == 4 and loop.start == 10 and loop.repeats == 4.5
    assert find_loop([5] * 20).period == 1
    assert find_loop(list(range(200))) is None
    assert find_loop("ha ha ha".split()) is None                 # too short to count as degenerate
    assert find_loop([1, 2, 3] * 2 + [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11, 12]) is None   # repetition is not at the end


def test_generation_report_endings():
    stop = 0
    gens = [
        [5, 6, 7, 8, 9, stop],                                   # stopped
        list(range(10, 42)),                                     # hit the 32-token limit without repeating
        list(range(50, 60)) + [3, 4] * 11,                       # looped into the limit
    ]
    r = generation_report(gens, stop_token=stop, max_new_tokens=32)
    assert r["stop_rate"] == pytest.approx(1 / 3) and r["limit_rate"] == pytest.approx(2 / 3)
    assert r["loop_rate"] == pytest.approx(1 / 3)
    assert r["seq_rep_4"] > 0 and 0 < r["distinct_2"] < 1
    with pytest.raises(ValueError):
        generation_report([])


A = '''
def add_all(xs):
    """Sum a list."""
    total = 0
    for x in xs:   # loop
        total += x
    return total
'''
A_RENAMED = '''
def solve(values: list) -> int:
    acc = 0
    for item in values:
        acc += item
    return acc
'''
B = '''
def add_all(xs):
    return sum(xs)
'''


def test_cluster_key_code_ignores_names_comments_and_hints():
    assert cluster_key_code(A) == cluster_key_code(A_RENAMED)
    assert cluster_key_code(A) != cluster_key_code(B)
    assert cluster_key_code(B) == cluster_key_code("def f(q):\n\n    return   sum( q )  # same thing\n")
    # builtins are not renamed: sum and max are different programs
    assert cluster_key_code(B) != cluster_key_code("def add_all(xs):\n    return max(xs)\n")
    # recursion: the function's own name is renamed consistently
    f1 = "def fact(n):\n    return 1 if n < 2 else n * fact(n - 1)\n"
    f2 = "def g(k):\n    return 1 if k < 2 else k * g(k - 1)\n"
    assert cluster_key_code(f1) == cluster_key_code(f2)
    assert cluster_key_code("def broken(:\n  pass").startswith("text:")


def test_cluster_key_text():
    assert cluster_key_text("The answer is 42.") == cluster_key_text("the  answer is 42")
    assert cluster_key_text("The answer is 42.") != cluster_key_text("The answer is 43.")


def _samples():
    s = []
    # easy: 8 of 8 correct, 7 of them one approach and 1 a second approach
    s += [{"problem": "easy", "text": A.replace("total", f"t{i}"), "correct": True} for i in range(7)]
    s += [{"problem": "easy", "text": B, "correct": True}]
    # hard: 2 of 8 correct, two different approaches
    s += [{"problem": "hard", "text": A, "correct": True}, {"problem": "hard", "text": B, "correct": True}]
    s += [{"problem": "hard", "text": f"def f(x): return {i}", "correct": False} for i in range(6)]
    # unsolved
    s += [{"problem": "never", "text": "def f(x): return 0", "correct": False} for _ in range(8)]
    return s


def test_select_verified_keeps_rare_solutions_and_weights_hard_problems():
    sel = select_verified(_samples(), key=cluster_key_code, max_per_problem=4, seed=1)
    by = {}
    for x in sel:
        by.setdefault(x.problem, []).append(x)
    assert set(by) == {"easy", "hard"}                            # the unsolved problem contributes nothing
    assert len(by["easy"]) == 1 and by["easy"][0].text == B       # one sample, and it is the rare approach
    assert by["easy"][0].clusters == 2 and by["easy"][0].solve_rate == 1.0
    assert len(by["hard"]) == 2 and {x.cluster for x in by["hard"]} == {cluster_key_code(A), cluster_key_code(B)}
    assert by["hard"][0].solve_rate == 0.25
    assert sel == select_verified(_samples(), key=cluster_key_code, max_per_problem=4, seed=1)


def test_select_verified_rate_window_and_round_robin():
    s = _samples()
    assert {x.problem for x in select_verified(s, key=cluster_key_code, max_rate=0.9)} == {"hard"}
    assert {x.problem for x in select_verified(s, key=cluster_key_code, min_rate=0.5)} == {"easy"}
    # a medium problem with one dominant cluster: the quota is filled across clusters first, then by depth
    med = [{"problem": "m", "text": f"answer {i % 2}", "correct": True} for i in range(2)]
    med += [{"problem": "m", "text": "Answer  0!", "correct": True}, {"problem": "m", "text": "x", "correct": False}]
    med += [{"problem": "m", "text": "y", "correct": False}] * 2
    sel = select_verified(med, max_per_problem=5)
    assert len(sel) == 3 and sel[0].cluster != sel[1].cluster and sel[2].cluster == cluster_key_text("answer 0")
    with pytest.raises(ValueError):
        select_verified(s, max_per_problem=0)
