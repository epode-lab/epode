"""Release gate for a Hugging Face style model folder.

    python -m epode_lib.release FOLDER [--write-manifest]

Errors (exit status 1):
  * weights in a pickle format (*.pt, *.pth, *.bin, *.pkl, *.ckpt): a downloaded pickle can run code on load;
    releases carry safetensors only
  * no safetensors weights, no config.json, or a safetensors index that names a missing shard
  * no tokenizer (tokenizer.json or tokenizer.model)
  * no model card (README.md), or a card without a ``license:`` line in its front matter
  * anything that looks like a credential in a text file (Hugging Face, OpenAI-style, GitHub, AWS keys, private keys)
  * benchmark test data (files named like test/validation splits of a benchmark, *.jsonl with "canonical_solution")
  * SHA256SUMS present but not matching the files
Warnings:
  * no SHA256SUMS manifest (``--write-manifest`` writes one)
  * ``auto_map`` in config.json (the folder needs trust_remote_code: list it in the card)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

PICKLE_EXT = (".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt")
TEXT_EXT = (".json", ".md", ".txt", ".py", ".yaml", ".yml", ".cfg", ".toml", ".jinja", ".model.txt")
SECRETS = [
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]
BENCH_NAME = re.compile(r"(?i)(gsm8k|humaneval|mbpp|mmlu|arc|hellaswag|winogrande|boolq|piqa|sciq|openbookqa|truthfulqa|ceval|cmmlu)"
                        r".*(test|valid|dev|eval)")


@dataclass(frozen=True)
class ReleaseIssue:
    level: str        # "error" or "warning"
    path: str
    message: str


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _files(folder: str) -> List[str]:
    out = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d != ".git"]
        out += [os.path.relpath(os.path.join(root, n), folder) for n in names]
    return sorted(out)


def write_manifest(folder: str) -> str:
    """Write SHA256SUMS (sha256sum format) for every file except the manifest itself; returns its path."""
    path = os.path.join(folder, "SHA256SUMS")
    with open(path, "w") as f:
        for rel in _files(folder):
            if rel != "SHA256SUMS":
                f.write(f"{_sha256(os.path.join(folder, rel))}  {rel}\n")
    return path


def _front_matter(card: str) -> Dict[str, str]:
    if not card.startswith("---"):
        return {}
    end = card.find("\n---", 3)
    block = card[3:end] if end != -1 else ""
    out = {}
    for line in block.splitlines():
        if ":" in line and not line.startswith((" ", "-")):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def check_release(folder: str) -> List[ReleaseIssue]:
    issues: List[ReleaseIssue] = []

    def err(p, m):
        issues.append(ReleaseIssue("error", p, m))

    def warn(p, m):
        issues.append(ReleaseIssue("warning", p, m))

    if not os.path.isdir(folder):
        return [ReleaseIssue("error", folder, "not a folder")]
    files = _files(folder)
    names = set(files)
    for rel in files:
        if rel.endswith(PICKLE_EXT):
            err(rel, "pickle-format file: release weights as safetensors only")
        if BENCH_NAME.search(os.path.basename(rel)) and rel.endswith((".jsonl", ".json", ".parquet", ".csv")):
            err(rel, "looks like benchmark test data")
        if rel.endswith(TEXT_EXT) or rel in ("README.md", "LICENSE", "NOTICE"):
            p = os.path.join(folder, rel)
            if os.path.getsize(p) > 50 * 2 ** 20:
                continue
            with open(p, encoding="utf-8", errors="replace") as f:
                text = f.read()
            for what, pat in SECRETS:
                if pat.search(text):
                    err(rel, f"contains what looks like a {what}")
            if rel.endswith(".jsonl") and '"canonical_solution"' in text:
                err(rel, "contains benchmark solutions")
    st = [f for f in files if f.endswith(".safetensors")]
    if not st:
        err(".", "no safetensors weights")
    if "model.safetensors.index.json" in names:
        with open(os.path.join(folder, "model.safetensors.index.json")) as f:
            shards = set(json.load(f).get("weight_map", {}).values())
        for s in sorted(shards - names):
            err("model.safetensors.index.json", f"names a missing shard {s}")
    if "config.json" not in names:
        err(".", "no config.json")
    else:
        with open(os.path.join(folder, "config.json")) as f:
            cfg = json.load(f)
        if "auto_map" in cfg:
            warn("config.json", "auto_map present: loading needs trust_remote_code=True; say so in the model card")
    if not ({"tokenizer.json", "tokenizer.model"} & names):
        err(".", "no tokenizer (tokenizer.json or tokenizer.model)")
    if "README.md" not in names:
        err(".", "no model card (README.md)")
    else:
        with open(os.path.join(folder, "README.md"), encoding="utf-8") as f:
            fm = _front_matter(f.read())
        if not fm.get("license"):
            err("README.md", "the card's front matter has no license field")
    if "SHA256SUMS" in names:
        with open(os.path.join(folder, "SHA256SUMS")) as f:
            for line in f:
                if not line.strip():
                    continue
                digest, rel = line.rstrip("\n").split(None, 1)
                rel = rel.lstrip("*")
                p = os.path.join(folder, rel)
                if not os.path.exists(p):
                    err("SHA256SUMS", f"lists {rel}, which is missing")
                elif _sha256(p) != digest:
                    err(rel, "does not match SHA256SUMS")
        listed = {line.split(None, 1)[1].strip().lstrip("*") for line in open(os.path.join(folder, "SHA256SUMS")) if line.strip()}
        for rel in sorted(names - listed - {"SHA256SUMS"}):
            err(rel, "not listed in SHA256SUMS")
    else:
        warn(".", "no SHA256SUMS manifest (run with --write-manifest)")
    return issues


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m epode_lib.release", description="Release gate for a model folder.")
    ap.add_argument("folder")
    ap.add_argument("--write-manifest", action="store_true", help="write SHA256SUMS before checking")
    a = ap.parse_args(argv)
    if a.write_manifest:
        print("wrote", write_manifest(a.folder))
    issues = check_release(a.folder)
    for i in issues:
        print(f"{i.level.upper():7s} {i.path}: {i.message}")
    n = sum(i.level == "error" for i in issues)
    print("release check passed" if n == 0 else f"release check FAILED: {n} errors")
    return 1 if n else 0
