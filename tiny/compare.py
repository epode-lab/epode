#!/usr/bin/env python3
"""compare.py RUN_A RUN_B: two Tiny Epode runs (folders written by tiny/run.py) must be the same run.

Compared from each run's summary.json: the SHA-256 of the generated data files and of the tokenizer, the SHA-256 of the base and chat
checkpoint weights, and every score. Exit status 0 when all are equal, 1 otherwise (with the differences listed). Runs on different
library versions, CPU types or thread counts may differ in the last bits of the weights; compare runs of one environment.
"""
import json
import os
import sys


def load(run):
    with open(os.path.join(run, "summary.json")) as f:
        return json.load(f)


def differences(a, b):
    out = []
    for key in ("data", "weights", "results"):
        for k in sorted(set(a[key]) | set(b[key])):
            if a[key].get(k) != b[key].get(k):
                out.append(f"{key}.{k}: {a[key].get(k)} != {b[key].get(k)}")
    if a["tokenizer"] != b["tokenizer"]:
        out.append("tokenizer differs")
    if a["environment"] != b["environment"]:
        out.append(f"environments differ ({a['environment']} vs {b['environment']}): bitwise equality is not expected")
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    a, b = load(argv[0]), load(argv[1])
    diff = differences(a, b)
    for d in diff:
        print("DIFF " + d)
    if not diff:
        print(f"identical: data, tokenizer, weights ({', '.join(f'{k} {v[:12]}' for k, v in a['weights'].items())}) and scores "
              f"{json.dumps(a['results'])}")
    return 1 if diff else 0


if __name__ == "__main__":
    raise SystemExit(main())
