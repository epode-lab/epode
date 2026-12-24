"""The Odyssey trainer (odyssey/training/stack/code_owner/train_owner_generic.py) needs a GPU, so its resume is checked here by reading
the code: every checkpoint it writes with optimizer state also carries the spike guard's state (gradient-norm EMA and skip count), and
both resume paths (single file and per-rank shards) read it back. Without it a resumed run restarts the guard's average and judges
gradient spikes against a different baseline than an uninterrupted run. Resume equivalence on a GPU is roadmap work (S4)."""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINER = os.path.join(ROOT, "odyssey", "training", "stack", "code_owner", "train_owner_generic.py")


def _dict_keys(node):
    return {k.arg for k in node.keywords} if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "dict" else set()


def test_every_checkpoint_with_optimizer_state_carries_the_guard_state():
    tree = ast.parse(open(TRAINER, encoding="utf-8").read())
    payloads = [n for n in ast.walk(tree) if "om" in _dict_keys(n) and "model" in _dict_keys(n)]
    assert len(payloads) >= 3                                         # sharded, single file, background writer
    missing = [n.lineno for n in payloads if "guard_state" not in _dict_keys(n)]
    assert missing == [], f"checkpoint payloads without guard_state at lines {missing}"


def test_both_resume_paths_restore_the_guard_state():
    src = open(TRAINER, encoding="utf-8").read()
    assert src.count("guard_restore = r0.get('guard_state')") == 1     # per-rank shards
    assert src.count("guard_restore = sd.get('guard_state')") == 1     # single file
    assert "ema_g, skipped = guard_restore['ema_g'], guard_restore['skipped']" in src


def test_resume_never_falls_back_to_checkpoints_without_their_outer_state():
    """Checkpoints taken where an outer round started are usable only with that round's state. If none qualifies, the trainer stops;
    it used to fall back to the unfiltered list (`ck = good or ck`) and resume from a checkpoint without the state it needs."""
    src = open(TRAINER, encoding="utf-8").read()
    assert "good or ck" not in src
    assert "if not good:" in src and "ck = good\n" in src
