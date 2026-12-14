#!/usr/bin/env python3
"""reweight_topics.py CLASSIFIED.jsonl [EXTRA_CLASSIFIED.jsonl] -- MIX=label:path ... - English topic / format distribution of a mix,
estimated from the 12-14 audit samples (each group's sampled docs are a token-weighted pick, so within a group every sampled doc counts
equally and the group counts by its share in the mix). Groups with no samples use a proxy group (fwiki / fwshort -> wiki); a group with
neither is reported as "unsampled". The planned next mix (zh_ref -> zhrefs 0.75 %, ccnews 0.12 %, ibooks 2.0 %, from nemohq) is built
from the 30500 mix when its label is "next"."""
import collections, json, re, sys

args = sys.argv[1:]
cut = args.index("--")
files, mixes = args[:cut], [a.split(":", 1) for a in args[cut + 1:]]
rows = [json.loads(l) for f in files for l in open(f)]
by = collections.defaultdict(list)
for r in rows:
    if r.get("topic"):
        by[r["group"]].append(r)
PROXY = {"fwiki": "wiki", "fwshort": "wiki"}
grp = lambda k: re.sub(r"_c\d+$", "", k)


def load(path):
    g = collections.Counter()
    for k, v in (x.split("=") for x in open(path).read().strip().split(",")):
        g[grp(k)] += float(v)
    return g


def next_from(g):
    g = collections.Counter(g); add = 0.0075 + 0.0012 + 0.020 - g["zh_ref"]
    g["zhrefs"] = 0.0075; del g["zh_ref"]; g["ccnews"] = 0.0012; g["ibooks"] = 0.020; g["nemohq"] -= add
    return g


res = {}
for label, path in mixes:
    g = load(path) if label != "next" else next_from(load(path))
    topic, fmt, en, uns = collections.Counter(), collections.Counter(), 0.0, collections.Counter()
    for k, s in g.items():
        src = by.get(k) or by.get(PROXY.get(k, ""))
        if not src:
            if k not in ("zh", "zh_ref", "zhrefs", "zh_ency", "zh_math", "fwzh", "fwzhmisc"):
                uns[k] += s
            continue
        n_all = sum(1 for r in rows if r["group"] == (k if by.get(k) else PROXY[k]))   # all sampled docs of the group (incl. Chinese)
        w = s / max(1, n_all)
        for r in src:
            topic[r["topic"]] += w; fmt[r["fmt"]] += w; en += w
    res[label] = (topic, fmt, en, uns)
for name, idx in (("topic", 0), ("format", 1)):
    keys = sorted(res[mixes[-1][0]][idx], key=lambda k: -res[mixes[-1][0]][idx][k])
    print(f"\n{name:28s}" + "".join(f"{l:>9s}" for l, _ in mixes))
    for k in keys:
        print(f"{k:28s}" + "".join(f"{100 * res[l][idx][k] / res[l][2]:9.2f}" for l, _ in mixes))
for l, _ in mixes:
    print(l, "English classified share of mix", round(100 * res[l][2], 2), "% ; unsampled", {k: round(100 * v, 3) for k, v in res[l][3].items()})
