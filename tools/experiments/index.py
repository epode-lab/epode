#!/usr/bin/env python3
"""index.py [--check]: write experiments/README.md, the index of the experiment records (specs/experiment-record.md).

Two tables, both generated:
  * the records in experiments/ (every *.json there, which must follow epode.experiment/1): id, kind, status, the results and
    their class, the code they ran;
  * the rows of the two main result tables of the README (base models, post-trained models): for each row, the record it names
    (a link to experiments/<id>.json in its last cell) or that it names none yet.

--check: exit with status 1 if experiments/README.md is not what this script would write (CI runs this), or if a README row names a
record that does not exist or whose results differ from the row.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(ROOT, "experiments")
TABLES = ("## Results", "### Post-trained models")


def records():
    out = []
    for dirpath, _, files in os.walk(EXP):
        for f in sorted(files):
            if f.endswith(".json"):
                p = os.path.join(dirpath, f)
                with open(p) as fh:
                    out.append((os.path.relpath(p, EXP), json.load(fh)))
    return sorted(out, key=lambda r: r[0])


def readme_rows():
    """[(table, header, row cells)] of the two main result tables of README.md."""
    text = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    rows = []
    for title in TABLES:
        sec = text[text.index(title):]
        block = []
        for line in sec.splitlines()[1:]:
            if line.startswith("|"):
                block.append(line)
            elif block:
                break
        lines = block
        header = [c.strip() for c in lines[0].strip("|").split("|")]
        for line in lines[2:]:
            rows.append((title.strip("# "), header, [c.strip() for c in line.strip("|").split("|")]))
    return rows


def row_record(cells):
    m = re.search(r"\(experiments/([^)]+\.json)\)", cells[-1])
    return m.group(1) if m else None


def build():
    recs = records()
    lines = ["# Experiment records", "",
             "One JSON file per run that a published number comes from, in the format of",
             "[`epode.experiment/1`](../specs/experiment-record.md). This page is written by",
             "[`tools/experiments/index.py`](../tools/experiments/index.py); CI checks that it is current and that every record follows",
             "the [schema](../specs/schemas/experiment-1.schema.json).", "",
             "## Records", "",
             "| Record | Kind | Status | Results (class) | Code |", "|---|---|---|---|---|"]
    for rel, r in recs:
        res = "; ".join(f"{x['metric']} {x['value']} ({x['class']})" for x in (r.get("outputs") or {}).get("results", [])) or "—"
        code = r.get("code") or {}
        lines.append(f"| [`{r['id']}`]({rel}) | {r['kind']} | {r['status']} | {res} | {code.get('repository', '')} "
                     f"`{str(code.get('commit', ''))[:10]}` {code.get('entry', '')} |")
    if not recs:
        lines.append("| (none yet) | | | | |")
    lines += ["", "## Rows of the main result tables", "",
              "Each row of the two result tables in the [README](../README.md) should name the record of the run its numbers come",
              "from (roadmap item R4). A row without one is documented only in the place given here.", "",
              "| Table | Model | Record |", "|---|---|---|"]
    for table, _, cells in readme_rows():
        rec = row_record(cells)
        name = re.sub(r"[*_]", "", cells[0]).strip()
        lines.append(f"| {table} | {name} | " + (f"[`{rec}`]({rec})" if rec else
                     "none yet: the raw evaluation output is not in this repository; the numbers are documented in the model card and the "
                     "technical report") + " |")
    lines += ["", "Records written by a run that is repeated in CI, such as [Tiny Epode](../tiny/README.md), are kept in that run's",
              "output (`tiny_run/experiments/`) and in the CI artifacts, not here: they change with every run of the code.", ""]
    return "\n".join(lines)


def check_rows(recs):
    by_path = dict(recs); bad = []
    for table, header, cells in readme_rows():
        rec = row_record(cells)
        if rec is None:
            continue
        if rec not in by_path:
            bad.append(f"{cells[0]}: names experiments/{rec}, which does not exist")
            continue
        values = {x["metric"].lower(): x["value"] for x in (by_path[rec].get("outputs") or {}).get("results", [])}
        for h, c in zip(header[1:-1], cells[1:-1]):
            num = re.sub(r"[*_]", "", c)
            if re.fullmatch(r"-?\d+(\.\d+)?", num) and h.lower() in values and abs(values[h.lower()] - float(num)) > 1e-9:
                bad.append(f"{cells[0]} {h}: README {num}, record {values[h.lower()]}")
    return bad


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    text = build(); path = os.path.join(EXP, "README.md")
    if "--check" in argv:
        bad = check_rows(records())
        current = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
        if current != text:
            bad.append("experiments/README.md is not current: run python tools/experiments/index.py")
        for b in bad:
            print("FAIL " + b)
        return 1 if bad else 0
    os.makedirs(EXP, exist_ok=True)
    open(path, "w", encoding="utf-8").write(text)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
