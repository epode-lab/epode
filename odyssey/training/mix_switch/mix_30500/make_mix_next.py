#!/usr/bin/env python3
"""make_mix_next.py MIX_30500.txt REELS_ROOT OUT.

From the 30500 mix (sha16 8020603a88494c41):
- zh_ref t2s: the old zh_ref chunks (67 % traditional Chinese; zh_ref_c000..c002 at 0.30 %) are replaced by zhrefs_c000 (the same
  documents converted with OpenCC t2s, 2023 wiki_zh articles that FineWiki zh supersedes dropped; 3.63B tokens) at the original 0.75 %.
- CC-News (cc_news, 2016-2019 English news; 0.27B tokens; proxy CCN5: best HellaSwag / nemohq / FineWiki BPB of 17 arms): 3 passes over
  the rest of stage 1 (~700B tokens) -> 0.12 %.
- Institutional Books (1830-1929 English library books, cleaned; licence noncommercial, no redistribution; proxy IBK5: long-book BPB
  1.500 -> 1.456): every ibooks_c* chunk in REELS_ROOT with QA_PASS, by tokens, min(2.0 %, 3 passes over ~700B tokens).
  Kept at 2 % with Gutenberg (ref_long 1.2 %) so pre-1930 prose stays a small share (no output-style drift).
- Public task training sets a little up (the 30500 cap of ~3 passes over the rest of
  stage 1 is relaxed to ~4-6 passes): rshort (HotpotQA, MuSiQue, GSM8K train, OBQA, StrategyQA, WorldTree; 22.6M tokens)
  0.008 -> 0.020 %, mcq10 (MMLU aux / SciQ / ARC / OBQA / MedMCQA / QASC / AQuA train, 10 options) 0.05 -> 0.08 %, qapool
  (qa_pool v1 human-labelled train splits) 0.05 -> 0.08 %, boolqt (BoolQ train) 0.0003 -> 0.001 %.
- Every change is balanced on nemohq so the shares sum to exactly 1."""
import collections, glob, hashlib, json, os, re, sys

src, root, out = sys.argv[1:4]
mix = dict((k, float(v)) for k, v in (x.split("=") for x in open(src).read().strip().split(",")))
grp = lambda k: re.sub(r"_c\d+$", "", k)
tot = lambda g: sum(v for k, v in mix.items() if grp(k) == g)
REST = 700e9


def toks(c):
    return json.load(open(os.path.join(root, c, "CHUNK.json")))["stats"]["tokens"]


def add_by_tokens(chunks, share):
    t = {c: toks(c) for c in chunks}
    for c in chunks:
        mix[c] = share * t[c] / sum(t.values())
    return t


n0 = tot("nemohq"); old = sum(mix.values())
for k in [k for k in mix if grp(k) == "zh_ref"]:
    del mix[k]
T = add_by_tokens(["zhrefs_c000"], 0.0075)
T.update(add_by_tokens(["ccnews_c000"], min(0.0012, 3 * toks("ccnews_c000") / REST)))
ib = sorted(os.path.basename(d) for d in glob.glob(os.path.join(root, "ibooks_c*")) if os.path.exists(os.path.join(d, "QA_PASS")))
ibt = sum(toks(c) for c in ib)
ib_share = min(0.020, 3 * ibt / REST)
T.update(add_by_tokens(ib, ib_share))


def scale(g, target):
    f = target / tot(g)
    for k in mix:
        if grp(k) == g:
            mix[k] *= f


for g_, v in dict(rshort=0.00020, mcq10=0.00080, qapool=0.00080, boolqt=0.00001).items():
    scale(g_, v)
over = sum(mix.values()) - 1.0
nem = [k for k in mix if grp(k) == "nemohq"]
f = (n0 - over) / n0
for k in nem:
    mix[k] *= f
assert abs(sum(mix.values()) - 1.0) < 1e-12 and min(mix.values()) > 0, (sum(mix.values()), min(mix.values()))
vals = {k: round(v, 6) for k, v in mix.items()}
for k in [k for k, v in vals.items() if v <= 0]:
    vals[k] = 0.000001
big = max(nem, key=lambda k: vals[k])
vals[big] = round(vals[big] + (1.0 - sum(vals.values())), 6)
s = ",".join(f"{k}={v:.6f}" for k, v in vals.items())
open(out, "w").write(s + "\n")
g = collections.Counter()
for k, v in vals.items():
    g[grp(k)] += v
print("chunks", len(vals), "sum", round(sum(vals.values()), 9), "sha16", hashlib.sha256((s + "\n").encode()).hexdigest()[:16])
print("ibooks chunks", ib, "tokens", ibt, "share", round(100 * ib_share, 3), "%")
print("new chunk tokens (B):", {k: round(v / 1e9, 3) for k, v in T.items()})
for k in ("nemohq", "zh", "math_syn", "math_web", "fwedu4", "fwiki", "wiki", "zhrefs", "zh_ref", "ccnews", "ibooks", "ref_long", "rshort", "mcq10", "qapool", "boolqt"):
    print(f"  {k:10s} {100 * g[k]:7.3f}%")
