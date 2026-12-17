"""epode_lib.release: a clean folder passes; every kind of problem is reported as an error."""
import json

from epode_lib.release import check_release, write_manifest
from epode_lib.release.check import main

CARD = "---\nlicense: cc-by-nc-4.0\nlanguage:\n- en\n---\n# Model\n"


def make(tmp_path, **extra):
    d = tmp_path / "rel"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}      ")
    (d / "config.json").write_text(json.dumps({"model_type": "epode"}))
    (d / "tokenizer.json").write_text("{}")
    (d / "README.md").write_text(CARD)
    for name, content in extra.items():
        (d / name.replace("__", ".")).write_text(content)
    return d


def errors(d):
    return {(i.path, i.message.split(":")[0]) for i in check_release(str(d)) if i.level == "error"}


def test_clean_folder_passes_after_manifest(tmp_path, capsys):
    d = make(tmp_path)
    assert errors(d) == set()
    assert any(i.level == "warning" and "SHA256SUMS" in i.message for i in check_release(str(d)))
    assert main([str(d), "--write-manifest"]) == 0 and "passed" in capsys.readouterr().out
    (d / "tokenizer.json").write_text('{"changed": true}')
    assert ("tokenizer.json", "does not match SHA256SUMS") in errors(d)
    (d / "extra.txt").write_text("x")
    assert ("extra.txt", "not listed in SHA256SUMS") in errors(d)


def test_every_problem_is_an_error(tmp_path):
    d = make(tmp_path, pytorch_model__bin="x", notes__md="token hf_" + "a" * 34, gsm8k_test__jsonl="{}")
    (d / "README.md").write_text("# no front matter\n")
    (d / "tokenizer.json").unlink()
    got = errors(d)
    assert ("pytorch_model.bin", "pickle-format file") in got
    assert ("notes.md", "contains what looks like a Hugging Face token") in got
    assert ("gsm8k_test.jsonl", "looks like benchmark test data") in got
    assert ("README.md", "the card's front matter has no license field") in got
    assert (".", "no tokenizer (tokenizer.json or tokenizer.model)") in got


def test_index_with_missing_shard(tmp_path):
    d = make(tmp_path)
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}))
    assert ("model.safetensors.index.json", "names a missing shard model-00001-of-00002.safetensors") in errors(d)


def test_write_manifest_format(tmp_path):
    d = make(tmp_path)
    p = write_manifest(str(d))
    lines = open(p).read().splitlines()
    assert len(lines) == 4 and all(len(x.split("  ", 1)[0]) == 64 for x in lines)
