"""epode_lib.provenance: licence strings as they appear on dataset cards, and the registry check (read through the syntax
tree, never executed)."""
import pytest

from epode_lib.provenance import check_registry, classify_license, read_registry


@pytest.mark.parametrize("text, spdx, family, commercial", [
    ("apache-2.0 (Ultra-FineWeb card)", ("Apache-2.0",), "permissive", "yes"),
    ("odc-by", ("ODC-By-1.0",), "attribution", "yes"),
    ("cc-by-4.0", ("CC-BY-4.0",), "attribution", "yes"),
    ("cc-by-sa-3.0 / gfdl", ("CC-BY-SA-3.0", "GFDL-1.3-or-later"), "share_alike", "yes"),
    ("CC-BY-SA (common-pile StackExchange)", ("LicenseRef-CC-BY-SA",), "share_alike", "yes"),
    ("cc-by-nc-4.0", ("LicenseRef-CC-BY-NC",), "non_commercial", "no"),
    ("CC BY-NC-SA 4.0", ("LicenseRef-CC-BY-NC-SA",), "non_commercial", "no"),
    ("public domain (Project Gutenberg)", ("LicenseRef-public-domain",), "public_domain", "yes"),
    ("NVIDIA Data Agreement for Model Training (gated)", (), "custom", "check"),
    ("odc-by / per-paper open licence", ("ODC-By-1.0",), "per_item", "check"),
    ("CC (common-pile libretexts)", (), "unknown", "check"),
    ("", (), "unknown", "check"),
])
def test_classify_license(text, spdx, family, commercial):
    info = classify_license(text)
    assert (info.spdx, info.family, info.commercial) == (spdx, family, commercial)


def test_unresolved_licence_is_never_commercial_ready():
    info = classify_license("apache-2.0 (to confirm)")
    assert info.unresolved and info.commercial == "check"


REGISTRY = '''
def _meta(keys):
    return lambda r: r

raise SystemExit("this file must never be executed by the checker")

SOURCES = {
    "a": dict(repo="org/a", license="apache-2.0", group="en_web"),
    "b": dict(repo="org/b", license="cc-by-nc-4.0"),
    "c": dict(repo="org/c", license="odc-by (per-subset licences)", meta=_meta(["id", "url"])),
    "d": dict(repo="org/d", license="odc-by / per-paper open licence", meta=_meta(["id", "license"])),
    "e": dict(repo="org/e", license="Common Crawl ToU + vendor terms (to confirm)"),
    "f": dict(repo="org/f", license="ODC-BY", synthetic=True),
    "g": dict(repo="org/g", sel_desc="no licence field"),
    "h": {"repo": "org/h", "license": "cc-by-4.0", "sel_desc": "actual, not synthetic"},
}
'''


def test_registry_check_finds_each_problem(tmp_path):
    p = tmp_path / "sources.py"
    p.write_text(REGISTRY)
    src = read_registry(str(p))                                    # would raise SystemExit if the file were executed
    assert set(src) == set("abcdefgh") and src["d"]["meta"] == ["id", "license"]
    rep = check_registry(src)
    kinds = {(f["source"], f["kind"]) for f in rep["findings"]}
    assert ("b", "non_commercial") in kinds and ("e", "unresolved") in kinds and ("g", "missing") in kinds
    assert ("c", "per_item_no_meta") in kinds and ("d", "per_item_no_meta") not in kinds
    assert ("f", "synthetic") in kinds and ("h", "synthetic") not in kinds
    assert rep["findings"][0]["severity"] == 3
    assert set(rep["commercial_ready"]) == {"a", "f", "h"}
    assert rep["spelling_variants"] == {"ODC-By-1.0": ["ODC-BY", "odc-by (per-subset licences)", "odc-by / per-paper open licence"]}


def test_cli_exit_status(tmp_path, capsys):
    from epode_lib.provenance.registry import main

    p = tmp_path / "s.py"
    p.write_text('S = {"a": dict(repo="x", license="mit")}\n')
    assert main([str(p)]) == 0
    p.write_text('S = {"a": dict(repo="x", license="cc-by-nc-4.0")}\n')
    assert main([str(p)]) == 1 and "non_commercial" in capsys.readouterr().out
