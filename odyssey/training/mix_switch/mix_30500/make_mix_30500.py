#!/usr/bin/env python3
"""make_mix_30500.py MIX_29500.txt REELS_ROOT OUT.

From the live 29500 mix:
- FineWiki English: body-text chunks fwiki_c000..c003 2.30% (by tokens), stubs fwshort_c000 0.03%; the table-heavy chunk fwtab_c000
  failed chunk_qa (line_rep 0.31, rep4 0.33 > 0.15) and stays out;
  the old wiki_en chunks wiki_c000..c004 2.00% -> 0.80% (FineWiki is the newer, cleaner dump of the same encyclopedia).
- FineWiki Chinese (OpenCC t2s): fwzh_c000 0.35%, fwzhmisc_c000 0.02%; the old zh_ref chunks 0.75 -> 0.30% (the 12-14 audit: 67 %
  of zh_ref documents are traditional Chinese - finepdfs_zh from TW / HK sources and the 2023 wiki_zh - never converted).
- math_syn 9.00 -> 7.00%, math_web 6.00 -> 8.00% (audit: 33 % of math_syn documents are tutor dialogues, 24 % carry assistant openers
  such as 'Certainly!' / 'Great question!'; natural math text takes the difference).
- Small pools capped at about 3 passes over the rest of stage 1 (~700B tokens): fwet 0.80 -> 0.10%, howto 0.60 -> 0.08%,
  rshort 0.10 -> 0.008%, mcq10 0.15 -> 0.05%, qapool 0.10 -> 0.05%, boolqt 0.005 -> 0.0003%, kknow 0.06 -> 0.035%,
  kchid 0.008 -> 0.004%, kcode 0.006 -> 0.004%.
- fwedu4 6.42 -> 5.00% (pool 18.5B, already repeated).
- ref_long (Gutenberg 3.03B + DOAB 0.54B + LibreTexts) 0.74 -> 1.20% (12-14 topic audit: narrative / creative writing only 1.4 %
  of English tokens; ~2.8 passes over the rest of stage 1).
- Every change is balanced on nemohq (Nemotron-CC high quality, pool 154B) so the shares sum to exactly 1.
SwallowCode-v2 stays out (chunk_qa line_rep 0.24 > 0.15 at the 12-13 gate; needs line dedup and a new gate first)."""
import collections, hashlib, json, os, re, sys

src, root, out = sys.argv[1:4]
mix = dict((k, float(v)) for k, v in (x.split("=") for x in open(src).read().strip().split(",")))
grp = lambda k: re.sub(r"_c\d+$", "", k)
tot = lambda g: sum(v for k, v in mix.items() if grp(k) == g)


def scale(g, target):
    f = target / tot(g)
    for k in mix:
        if grp(k) == g:
            mix[k] *= f


def add_by_tokens(chunks, share):
    toks = {c: json.load(open(os.path.join(root, c, "CHUNK.json")))["stats"]["tokens"] for c in chunks}
    t = sum(toks.values())
    for c in chunks:
        mix[c] = share * toks[c] / t
    return toks


n0 = tot("nemohq")
before = sum(mix.values())
scale("wiki", 0.0080)
toks = add_by_tokens(["fwiki_c000", "fwiki_c001", "fwiki_c002", "fwiki_c003"], 0.0230)
toks.update(add_by_tokens(["fwshort_c000"], 0.0003))
toks.update(add_by_tokens(["fwzh_c000"], 0.0035)); toks.update(add_by_tokens(["fwzhmisc_c000"], 0.0002))
scale("zh_ref", 0.0030); scale("ref_long", 0.0120); scale("math_syn", 0.0700); scale("math_web", 0.0800)
for g, v in dict(fwet=0.0010, howto=0.0008, rshort=0.00008, mcq10=0.0005, qapool=0.0005, boolqt=0.000003, kknow=0.00035,
                 kchid=0.00004, kcode=0.00004, fwedu4=0.0500).items():
    scale(g, v)
over = sum(mix.values()) - 1.0
scale("nemohq", n0 - over)
assert abs(sum(mix.values()) - 1.0) < 1e-12 and min(mix.values()) > 0, (sum(mix.values()), min(mix.values()))
vals = {k: round(v, 6) for k, v in mix.items()}
for k in [k for k, v in vals.items() if v <= 0]:            # shares below 0.5e-6 round to 0: keep them at the smallest printable value
    vals[k] = 0.000001
big = max((k for k in vals if grp(k) == "nemohq"), key=lambda k: vals[k])
vals[big] = round(vals[big] + (1.0 - sum(vals.values())), 6)
s = ",".join(f"{k}={v:.6f}" for k, v in vals.items())
open(out, "w").write(s + "\n")
g = collections.Counter()
for k, v in vals.items():
    g[grp(k)] += v
print("chunks", len(vals), "sum", round(sum(vals.values()), 9), "sha16", hashlib.sha256((s + "\n").encode()).hexdigest()[:16])
print("new chunk tokens (B):", {k: round(v / 1e9, 3) for k, v in toks.items()})
for k in ("nemohq", "zh", "math_syn", "code_src", "code", "math_web", "sci", "fwedu4", "wiki", "fwiki", "fwshort", "zh_ref", "fwzh",
          "fwzhmisc", "ref_long", "fwet", "howto", "mcq10", "qapool", "rshort", "kelm2", "uspto", "boolqt", "kknow", "chat"):
    print(f"  {k:10s} {100 * g[k]:7.3f}%")
