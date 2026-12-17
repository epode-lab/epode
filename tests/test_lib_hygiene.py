"""epode_lib must stay portable and safe to import: no paths of the training machines, no unpickling, no shell, no
sys.path edits, no work at import time. Checked on the syntax tree, so comments and docstrings that mention these
things are fine."""
import ast
import pathlib

import pytest

LIB = pathlib.Path(__file__).resolve().parent.parent / "epode_lib"
FILES = sorted(LIB.rglob("*.py"))
MACHINE_PREFIXES = ("/opt/", "/workspace/", "/root/", "/home/", "/mnt/", "/data/")


def _calls(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            owner = f.value.id if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) else ""
            yield node, owner, name


def _docstring_nodes(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


def problems(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docs = _docstring_nodes(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            if node.value.startswith(MACHINE_PREFIXES):
                found.append(f"line {node.lineno}: machine path {node.value!r}")
    for node, owner, name in _calls(tree):
        kw = {k.arg: k.value for k in node.keywords}
        if owner == "torch" and name == "load":
            w = kw.get("weights_only")
            if not (isinstance(w, ast.Constant) and w.value is True):
                found.append(f"line {node.lineno}: torch.load without weights_only=True")
        if owner in ("pickle", "dill", "cloudpickle") and name in ("load", "loads"):
            found.append(f"line {node.lineno}: {owner}.{name}")
        if owner == "os" and name in ("system", "popen"):
            found.append(f"line {node.lineno}: os.{name}")
        if owner == "subprocess" and isinstance(kw.get("shell"), ast.Constant) and kw["shell"].value is True:
            found.append(f"line {node.lineno}: subprocess with shell=True")
        if name in ("eval", "exec") and not owner:
            found.append(f"line {node.lineno}: {name}()")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "path" and isinstance(node.value, ast.Name) and node.value.id == "sys":
            found.append(f"line {node.lineno}: sys.path")
    for stmt in tree.body:                                   # module level: definitions, imports and constants only
        allowed = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)
        is_doc = isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        is_main = isinstance(stmt, ast.If) and "__name__" in ast.dump(stmt.test)
        is_entry = path.name == "__main__.py"
        if not (isinstance(stmt, allowed) or is_doc or is_main or is_entry):
            found.append(f"line {stmt.lineno}: module-level {type(stmt).__name__} runs at import")
    return found


def test_library_files_found():
    assert len(FILES) >= 10


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(LIB)))
def test_library_file_is_portable_and_safe(path):
    assert problems(path) == []


def test_checker_catches_what_it_should(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text(
        'import os, sys, torch, subprocess, pickle\n'
        'sys.path.insert(0, "/opt/x")\n'
        'W = torch.load("a.pt")\n'
        'V = torch.load("a.pt", weights_only=False)\n'
        'pickle.loads(b"")\n'
        'subprocess.run("ls", shell=True)\n'
        'os.system("ls")\n'
        'print("hello")\n'
        'def f():\n    """Reads /opt/data in production."""\n    return torch.load("b.pt", weights_only=True)\n')
    got = " | ".join(problems(bad))
    for expected in ("machine path '/opt/x'", "line 3: torch.load", "line 4: torch.load", "pickle.loads", "shell=True",
                     "os.system", "sys.path", "module-level Expr"):
        assert expected in got, expected
    assert "Reads /opt/data" not in got and "line 11" not in got
