"""experiments/: every record follows epode.experiment/1, the index (experiments/README.md) is current, and a README result row
that names a record matches it (tools/experiments/index.py --check)."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")


def _records():
    for dirpath, _, files in os.walk(EXP):
        for f in sorted(files):
            if f.endswith(".json"):
                yield os.path.join(dirpath, f)


@pytest.mark.parametrize("path", list(_records()) or [None])
def test_record_follows_the_schema(path):
    if path is None:
        pytest.skip("no records yet")
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.load(open(os.path.join(ROOT, "specs", "schemas", "experiment-1.schema.json")))
    doc = json.load(open(path))
    errors = [e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(doc)]
    assert errors == [], (path, errors)
    assert os.path.basename(path) == doc["id"] + ".json"


def test_index_is_current_and_rows_match_their_records():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "experiments", "index.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
