"""The specifications in specs/: every schema is a valid JSON Schema, every example follows its schema, and the rules that the
schemas encode hold (an official evaluation result is complete, strict and unlimited; records carry no host or location)."""
import copy
import glob
import json
import os

import pytest

jsonschema = pytest.importorskip("jsonschema")
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "specs")
PAIRS = {"eval-result-1": "eval-result-1", "checkpoint-manifest-1": "checkpoint-manifest-1", "experiment-1": "experiment-1"}


def load(kind, name):
    with open(os.path.join(ROOT, kind, name)) as f:
        return json.load(f)


def errors(schema, doc):
    return sorted(e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(doc))


def test_schemas_are_valid_and_every_one_has_an_example():
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "schemas", "*.schema.json")))
    assert files == sorted(s + ".schema.json" for s in PAIRS)
    for f in files:
        jsonschema.Draft202012Validator.check_schema(load("schemas", f))
        assert os.path.exists(os.path.join(ROOT, "examples", PAIRS[f[:-len(".schema.json")]] + ".json"))


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_examples_follow_their_schemas(name):
    assert errors(load("schemas", name + ".schema.json"), load("examples", PAIRS[name] + ".json")) == []


def test_evaluation_result_rules():
    schema, doc = load("schemas", "eval-result-1.schema.json"), load("examples", "eval-result-1.json")
    assert doc["status"] == "incomplete" and doc["result_class"] == "experimental"            # the example lost a request
    for name, task in doc["tasks"].items():
        assert sum(task["outcomes"].values()) == task["n"], name                             # every item has exactly one outcome
    assert {k: sum(t["outcomes"][k] for t in doc["tasks"].values()) for k in doc["outcomes"]} == doc["outcomes"]
    lie = copy.deepcopy(doc)
    lie["result_class"] = "official"                                                           # an incomplete run cannot be official
    assert errors(schema, lie)
    ok = copy.deepcopy(doc)
    ok.update(status="complete", result_class="official", incomplete=[])
    assert errors(schema, ok) == []
    ok["args"]["limit"] = 50                                                                   # nor can a run on a subset
    assert errors(schema, ok)
    old = copy.deepcopy(doc)
    del old["schema"]                                                                          # a report from before the specification
    assert errors(schema, old)
    newer = copy.deepcopy(doc)
    newer["schema"] = "epode.eval.result/2"
    assert errors(schema, newer)


def test_records_carry_no_host_or_location():
    schema, doc = load("schemas", "experiment-1.schema.json"), load("examples", "experiment-1.json")
    for key in ("hostname", "ip", "location", "city"):
        bad = copy.deepcopy(doc)
        bad["environment"][key] = "x"
        assert errors(schema, bad), key
    bad = copy.deepcopy(doc)
    bad["outputs"]["results"][0]["class"] = "final"                                            # only the three result classes exist
    assert errors(schema, bad)


def test_checkpoint_manifest_rules():
    schema, doc = load("schemas", "checkpoint-manifest-1.schema.json"), load("examples", "checkpoint-manifest-1.json")
    for change in ({"format": "pickle"}, {"weights": []}, {"weights": [{"file": "../x.safetensors", "bytes": 1, "sha256": "0" * 64}]},
                   {"weights": [{"file": "model.safetensors", "bytes": 1, "sha256": "abc"}]}):
        assert errors(schema, dict(doc, **change)), change
