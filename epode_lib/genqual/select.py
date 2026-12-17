"""Choose which verified samples to train on, without collapsing diversity.

Self-training on a model's own verified answers (expert iteration) raises single-sample accuracy, but if every correct
sample is kept the training set is dominated by the easy problems and by the one solution the model already prefers.
The model then becomes more certain and less varied: pass@1 rises while pass@k for large k falls.

``select_verified`` counters both effects:

  * per problem, correct samples are grouped into clusters of equivalent solutions (``cluster_key_code`` compares
    Python programs after removing comments, docstrings, formatting and variable names; ``cluster_key_text`` compares
    answers after removing case, spacing and punctuation); samples are then taken round-robin across clusters, so a
    rare correct approach is kept before a fifth copy of the common one;
  * the number of samples kept per problem depends on how hard the problem was for the model: problems it almost
    always solves contribute one sample, problems it rarely solves contribute up to ``max_per_problem``;
  * problems outside ``[min_rate, max_rate]`` can be dropped: never-solved ones have nothing to learn from, and
    always-solved ones teach nothing new.
"""

from __future__ import annotations

import ast
import hashlib
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Hashable, Iterable, List, Mapping


@dataclass(frozen=True)
class Selected:
    problem: Hashable
    text: str
    cluster: str         # cluster key of the sample within its problem
    solve_rate: float    # correct / total samples of the problem
    clusters: int        # number of distinct correct clusters of the problem


class _Canon(ast.NodeTransformer):
    """Rename every locally bound name to v0, v1, ... in order of first appearance, and drop docstrings."""

    def __init__(self) -> None:
        self.names: Dict[str, str] = {}

    def _name(self, n: str) -> str:
        return self.names.setdefault(n, f"v{len(self.names)}")

    def _strip_doc(self, node):
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
        return node

    def visit_Module(self, node):
        return self.generic_visit(self._strip_doc(node))

    def visit_FunctionDef(self, node):
        node = self._strip_doc(node)
        node.name = self._name(node.name)
        node.returns = None
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        return self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        node = self._strip_doc(node)
        node.name = self._name(node.name)
        return self.generic_visit(node)

    def visit_arg(self, node):
        node.arg = self._name(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node):
        # Names that are only read and never bound here (builtins, imports) keep their spelling.
        if isinstance(node.ctx, (ast.Store, ast.Del)) or node.id in self.names:
            node.id = self._name(node.id)
        return node

    def visit_AnnAssign(self, node):
        node = self.generic_visit(node)
        if node.value is None:
            return None
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)


def _bound_names(tree: ast.AST) -> List[str]:
    seen: List[str] = []
    for node in ast.walk(tree):
        name = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.arg):
            name = node.arg
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            name = node.id
        if name is not None and name not in seen:
            seen.append(name)
    return seen


def cluster_key_code(source: str) -> str:
    """Key that is equal for Python programs differing only in comments, docstrings, layout, type hints or the
    names of the functions, arguments and variables they define. Source that does not parse falls back to
    ``cluster_key_text``. The source is parsed, never executed.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return "text:" + cluster_key_text(source)
    canon = _Canon()
    # Register bound names first, in source order, so that a use before its (later) binding is renamed consistently.
    for name in sorted(_bound_names(tree), key=lambda s: _first_pos(tree, s)):
        canon._name(name)
    tree = canon.visit(tree)
    dump = ast.dump(tree, annotate_fields=False, include_attributes=False)
    return "ast:" + hashlib.sha1(dump.encode("utf-8")).hexdigest()[:16]


def _first_pos(tree: ast.AST, name: str):
    best = (10 ** 9, 10 ** 9)
    for node in ast.walk(tree):
        hit = (
            (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name)
            or (isinstance(node, ast.arg) and node.arg == name)
            or (isinstance(node, ast.Name) and node.id == name)
        )
        if hit and hasattr(node, "lineno"):
            best = min(best, (node.lineno, node.col_offset))
    return best


_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def cluster_key_text(text: str) -> str:
    """Key that is equal for texts differing only in case, white space and punctuation."""
    t = _WS.sub(" ", _PUNCT.sub(" ", text.lower())).strip()
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


def _quota(rate: float, max_per_problem: int) -> int:
    """Samples to keep for a problem solved with this rate: 1 at rate 1, rising linearly to the maximum at rate 0."""
    return max(1, min(max_per_problem, 1 + int(round((1.0 - rate) * (max_per_problem - 1)))))


def select_verified(
    samples: Iterable[Mapping],
    *,
    key: Callable[[str], str] = cluster_key_text,
    max_per_problem: int = 4,
    min_rate: float = 0.0,
    max_rate: float = 1.0,
    prefer_short: bool = True,
    seed: int = 0,
) -> List[Selected]:
    """Select training samples from on-policy samples that were checked by a verifier.

    ``samples``: mappings with ``problem`` (hashable id), ``text`` (the completion) and ``correct`` (bool). Every
    sampled completion must be passed in, wrong ones included, because the solve rate needs the denominator.

    Problems with a solve rate outside ``[min_rate, max_rate]`` or with no correct sample are skipped. Within a
    problem the correct samples are clustered with ``key``; clusters are visited round-robin, rarest first, and inside
    a cluster the shortest sample goes first when ``prefer_short`` (ties and the non-short order are broken by a seeded
    shuffle, so the result is reproducible).
    """
    if max_per_problem < 1:
        raise ValueError("max_per_problem must be at least 1")
    if not 0.0 <= min_rate <= max_rate <= 1.0:
        raise ValueError("need 0 <= min_rate <= max_rate <= 1")
    total: Dict[Hashable, int] = defaultdict(int)
    correct: Dict[Hashable, List[str]] = defaultdict(list)
    order: List[Hashable] = []
    for s in samples:
        p = s["problem"]
        if p not in total:
            order.append(p)
        total[p] += 1
        if s["correct"]:
            correct[p].append(s["text"])
    out: List[Selected] = []
    for p in order:
        good = correct.get(p, [])
        if not good:
            continue
        rate = len(good) / total[p]
        if rate < min_rate or rate > max_rate:
            continue
        rng = random.Random(f"{seed}:{p!r}")
        clusters: Dict[str, List[str]] = defaultdict(list)
        for t in good:
            clusters[key(t)].append(t)
        for members in clusters.values():
            members[:] = list(dict.fromkeys(members))            # exact duplicates carry no extra information
            rng.shuffle(members)
            if prefer_short:
                members.sort(key=len)
        ranked = sorted(clusters.items(), key=lambda kv: (len(kv[1]), kv[0]))   # rarest cluster first
        quota = _quota(rate, max_per_problem)
        depth = 0
        while quota > 0 and any(depth < len(m) for _, m in ranked):
            for ck, members in ranked:
                if quota == 0:
                    break
                if depth < len(members):
                    out.append(Selected(p, members[depth], ck, rate, len(clusters)))
                    quota -= 1
            depth += 1
    return out
