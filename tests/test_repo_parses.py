"""Every Python file in the repository must parse. A text-cleanup pass once deleted code fragments silently (role
names in chat messages); this catches any such damage before it is pushed. Runs on Python 3.12+, the version the scripts
were written for (some use 3.12-only syntax such as nested quotes in f-strings)."""
import ast
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _tracked_python_files():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.py"], capture_output=True, text=True, timeout=60, check=True).stdout
        return [ROOT / p for p in out.split()]
    except (OSError, subprocess.SubprocessError):
        return sorted(ROOT.rglob("*.py"))


@pytest.mark.skipif(sys.version_info < (3, 12), reason="the scripts target Python 3.12")
def test_every_python_file_parses():
    bad = []
    for p in _tracked_python_files():
        try:
            ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
        except SyntaxError as e:
            bad.append(f"{p.relative_to(ROOT)}:{e.lineno}: {e.msg}")
    assert bad == []


def test_no_damaged_chat_roles():
    """The specific damage seen before: a role name cut out of a chat message or a role table."""
    import re

    pat = re.compile(r'"role": ?"content"|\["role"\] ?[!=]= ?"content"|\{"system": ?\d+, ?"assistant": ?\d+\}|\("system", "assistant"\)')
    bad = []
    for p in _tracked_python_files():
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if pat.search(line):
                bad.append(f"{p.relative_to(ROOT)}:{i}")
    assert bad == []
