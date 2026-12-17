"""Check a data-source registry for licence problems without executing it.

A registry is a Python file that defines sources as ``dict(repo=..., license=..., ...)`` calls (or dict literals) inside
a top-level ``{name: entry}`` mapping, as odyssey/data/pipeline/code/sources.py does. ``read_registry`` reads it through
the syntax tree, so the file's code is never run; only literal values are taken.

    python -m epode_lib.provenance odyssey/data/pipeline/code/sources.py [--json out.json]

``check_registry`` reports, per source: a missing licence, a licence marked as not settled, a non-commercial licence,
a provider agreement that must be read, a per-record licence whose licence field is not kept in the metadata, and
synthetic data (whose generator model may add its own terms). It also lists the different spellings used for one
licence across the registry, which make filtering by licence unreliable.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from .licenses import ORDER, classify_license

SEVERITY = {"missing": 3, "unresolved": 3, "non_commercial": 3, "custom": 2, "per_item_no_meta": 2, "synthetic": 1, "unknown": 2}


@dataclass(frozen=True)
class Finding:
    source: str
    kind: str
    severity: int
    detail: str


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return None


def _entry(node) -> Optional[Dict]:
    """Fields of a ``dict(...)`` call or a ``{...}`` literal; non-literal values become None, ``meta=_meta([...])`` keeps
    the list of metadata keys."""
    out: Dict = {}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        pairs = [(k.arg, k.value) for k in node.keywords if k.arg]
    elif isinstance(node, ast.Dict):
        pairs = [(_literal(k), v) for k, v in zip(node.keys, node.values) if k is not None]
    else:
        return None
    for k, v in pairs:
        if not isinstance(k, str):
            continue
        if k == "meta" and isinstance(v, ast.Call) and v.args:
            out[k] = _literal(v.args[0])
        else:
            out[k] = _literal(v)
    return out


def read_registry(path: str) -> Dict[str, Dict]:
    """``{source name: fields}`` for every top-level mapping whose values are source entries with a ``repo`` or
    ``license`` field."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    sources: Dict[str, Dict] = {}
    for node in tree.body:
        value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
        if isinstance(value, ast.Dict):
            for k, v in zip(value.keys, value.values):
                name = _literal(k) if k is not None else None
                e = _entry(v)
                if isinstance(name, str) and e is not None and ("repo" in e or "license" in e):
                    sources[name] = e
    return sources


def check_registry(sources: Dict[str, Dict]) -> Dict:
    findings: List[Finding] = []
    by_family: Dict[str, List[str]] = defaultdict(list)
    spellings: Dict[str, set] = defaultdict(set)
    for name, e in sorted(sources.items()):
        lic = e.get("license")
        info = classify_license(lic if isinstance(lic, str) else "")
        by_family[info.family].append(name)
        for sid in info.spdx:
            spellings[sid].add(info.text)
        if not isinstance(lic, str) or not lic.strip():
            findings.append(Finding(name, "missing", SEVERITY["missing"], "no licence recorded"))
            continue
        if info.unresolved:
            findings.append(Finding(name, "unresolved", SEVERITY["unresolved"], lic))
        if info.family == "non_commercial":
            findings.append(Finding(name, "non_commercial", SEVERITY["non_commercial"], lic))
        if info.family == "custom":
            findings.append(Finding(name, "custom", SEVERITY["custom"], lic))
        if info.family == "unknown":
            findings.append(Finding(name, "unknown", SEVERITY["unknown"], lic))
        if info.family == "per_item":
            meta = e.get("meta") or []
            if not (isinstance(meta, (list, tuple)) and any("licen" in str(m) for m in meta)):
                findings.append(Finding(name, "per_item_no_meta", SEVERITY["per_item_no_meta"],
                                        f"{lic}; the per-record licence field is not kept in meta"))
        if e.get("synthetic") is True or "SYNTHETIC" in str(e.get("sel_desc", "")):
            findings.append(Finding(name, "synthetic", SEVERITY["synthetic"],
                                    "generated text: if a model wrote it, that model's terms may apply as well as the dataset's"))
    findings.sort(key=lambda f: (-f.severity, f.kind, f.source))
    variants = {sid: sorted(v) for sid, v in sorted(spellings.items()) if len(v) > 1}
    return {
        "sources": len(sources),
        "by_family": {k: sorted(v) for k, v in sorted(by_family.items(), key=lambda kv: _order_index(kv[0]))},
        "commercial_ready": sorted(n for n, e in sources.items()
                                   if classify_license(str(e.get("license") or "")).commercial == "yes"),
        "findings": [asdict(f) for f in findings],
        "spelling_variants": variants,
    }


def _order_index(family: str) -> int:
    return ORDER.index(family) if family in ORDER else len(ORDER)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m epode_lib.provenance", description="Licence check of a data-source registry.")
    ap.add_argument("registry")
    ap.add_argument("--json", help="write the full report as JSON")
    a = ap.parse_args(argv)
    rep = check_registry(read_registry(a.registry))
    print(f"{rep['sources']} sources; {len(rep['commercial_ready'])} with a licence that allows commercial training as written")
    for fam, names in rep["by_family"].items():
        print(f"  {fam:15s} {len(names):3d}")
    print(f"{len(rep['findings'])} findings:")
    for f in rep["findings"]:
        print(f"  [{f['severity']}] {f['kind']:17s} {f['source']:28s} {f['detail'][:110]}")
    if rep["spelling_variants"]:
        print("one licence, several spellings:")
        for sid, v in rep["spelling_variants"].items():
            print(f"  {sid}: {len(v)} spellings")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1, ensure_ascii=False)
    return 1 if any(f["severity"] >= 3 for f in rep["findings"]) else 0
