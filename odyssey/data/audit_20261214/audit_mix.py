#!/usr/bin/env python3
"""audit_mix.py MIX_FILE REELS_ROOT TOKENIZER OUT_DIR [EXTRA_ROOT] - sample documents from every data group of a training mix and run
rule checks (before the 30500 switch).

Sampling: per group, round(share x N_TOTAL) documents (env N_TOTAL default 3000, clamped to [N_MIN, N_MAX], default 24 / 150);
per-document token length and the group share are saved so mix-level figures can be weighted by tokens or by documents; chunks of the group drawn by their mix share, a part file
by size, a random token offset; the document is the span between the surrounding <|eot|> (id 0) tokens (cut at 12k tokens). Reads only
a few KB per document (np.memmap), so it is light enough to run next to the trainer at nice 19 / ionice idle.

Checks per document (flags):
  garbled   replacement characters, mojibake (Ã, â€) or > 2 % control characters
  boiler    cookie / subscribe / login / copyright / ad phrases (English and Chinese), or > 4 URLs per 1k characters
  repeat    > 30 % duplicate lines, or one line > 15 % of all lines (>= 8 lines)
  nsfw      explicit sexual keywords (English and Chinese)
  ai_style  assistant phrasing: "Certainly!", "As an AI", "I hope this helps", "当然！", "作为一个AI", "希望对你有帮助" ...
  markup    leftover markup: <|...|>, [br], $P$, (I_M_G), HTML tags, &nbsp;
  short     < 200 characters
  lang      a Chinese group with < 20 % CJK characters, or an English group with > 30 % CJK
Writes OUT_DIR/stats.json (per group: n, flag counts) and OUT_DIR/samples.jsonl (group, chunk, flags, text up to 4,000 characters)."""
import collections, glob, json, os, random, re, sys

import numpy as np
from tokenizers import Tokenizer

mix_file, root, tokp, out = sys.argv[1:5]
extra = sys.argv[5] if len(sys.argv) > 5 else None
os.makedirs(out, exist_ok=True)
rng = random.Random(20261214)
tok = Tokenizer.from_file(tokp)
mix = dict((k, float(v)) for k, v in (x.split("=") for x in open(mix_file).read().strip().split(",")))
grp = lambda k: re.sub(r"_c\d+$", "", k)
groups = collections.defaultdict(dict)
for k, v in mix.items():
    groups[grp(k)][k] = v

ZH_GROUPS = {"zh", "zh_ref", "zh_ency", "zh_math", "fwzh", "fwzhmisc"}
BOIL = re.compile(r"(accept (all )?cookies|cookie policy|subscribe to (our|the) newsletter|sign up for|log ?in to|all rights reserved|"
                  r"privacy policy|terms of (use|service)|click here|advertisement|share this (article|post)|"
                  r"版权所有|免责声明|点击(这里|查看|下载)|扫码|关注(我们|公众号)|广告|登录后|注册账号)", re.I)
URL = re.compile(r"https?://|www\.")
NSFW = re.compile(r"\b(porn|xxx|nude|naked|sex(?:ual)? (?:video|chat)|horny|blowjob|escort service)\b|色情|成人视频|裸聊|约炮|黄片", re.I)
AIS = re.compile(r"(Certainly!|Sure!|As an AI|as a language model|I hope this helps|I'd be happy to help|Great question|"
                 r"当然！|当然可以！|作为一个(AI|人工智能)|希望(这)?对你有(所)?帮助|很高兴为你)", re.I)
MARK = re.compile(r"<\|[a-z_/]+\|>|\[br\]|\$P\$|\(I_M_G\)|</?(div|span|p|br|td|tr|table|script|style)\b|&nbsp;|&amp;", re.I)
MOJI = re.compile(r"Ã.|â€|ï¿½|�")
CJK = re.compile(r"[一-鿿]")


def flags(text, g):
    f = []
    n = max(1, len(text))
    if MOJI.search(text) or sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\t\r") / n > 0.02:
        f.append("garbled")
    if len(BOIL.findall(text)) >= 2 or len(URL.findall(text)) * 1000 / n > 4:
        f.append("boiler")
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if len(lines) >= 8:
        c = collections.Counter(lines)
        if 1 - len(c) / len(lines) > 0.30 or c.most_common(1)[0][1] / len(lines) > 0.15:
            f.append("repeat")
    if NSFW.search(text):
        f.append("nsfw")
    if AIS.search(text):
        f.append("ai_style")
    if MARK.search(text):
        f.append("markup")
    if len(text) < 200:
        f.append("short")
    cjk = len(CJK.findall(text)) / n
    if (g in ZH_GROUPS and cjk < 0.20) or (g not in ZH_GROUPS and cjk > 0.30):
        f.append("lang")
    return f


def chunk_dir(ch):
    for r in (root, extra):
        if r and os.path.isdir(os.path.join(r, ch)):
            return os.path.join(r, ch)
    return None


def sample_doc(d):
    parts = sorted(glob.glob(os.path.join(d, "part-*.u16")))
    sizes = [os.path.getsize(p) // 2 for p in parts]
    p = rng.choices(parts, weights=sizes)[0]
    a = np.memmap(p, dtype=np.uint16, mode="r")
    pos = rng.randrange(len(a))
    lo = pos
    while lo > 0 and a[lo] != 0 and pos - lo < 12000:
        lo -= 1
    hi = pos + 1
    while hi < len(a) and a[hi] != 0 and hi - lo < 12000:
        hi += 1
    ids = [int(x) for x in a[lo + 1 if a[lo] == 0 else lo:hi]]
    return tok.decode(ids), len(ids)


stats, fo = {}, open(os.path.join(out, "samples.jsonl"), "w")
for g, chs in sorted(groups.items(), key=lambda x: -sum(x[1].values())):
    share = sum(chs.values())
    NT, MN = int(os.environ.get("N_TOTAL", "3000")), int(os.environ.get("N_MIN", "24")); MX = int(os.environ.get("N_MAX", "150"))
    n = max(MN, min(MX, round(share * NT)))
    cnt = collections.Counter(); got = 0
    avail = {c: w for c, w in chs.items() if chunk_dir(c)}
    if not avail:
        stats[g] = dict(share=round(100 * share, 3), n=0, missing=True); continue
    for _ in range(n):
        ch = rng.choices(list(avail), weights=list(avail.values()))[0]
        try:
            t, ntok = sample_doc(chunk_dir(ch))
        except Exception as e:  # noqa: BLE001
            cnt["read_error"] += 1; continue
        fl = flags(t, g); got += 1
        for x in fl:
            cnt[x] += 1
        fo.write(json.dumps(dict(group=g, chunk=ch, share=share, n_group=n, tokens=ntok, flags=fl, chars=len(t), text=t[:4000]), ensure_ascii=False) + "\n")
    stats[g] = dict(share=round(100 * share, 3), n=got, **{k: v for k, v in cnt.items()})
    print(g, stats[g], flush=True)
fo.close()
json.dump(stats, open(os.path.join(out, "stats.json"), "w"), indent=1, ensure_ascii=False)
print("AUDIT_DONE", sum(s.get("n", 0) for s in stats.values()), "docs")
