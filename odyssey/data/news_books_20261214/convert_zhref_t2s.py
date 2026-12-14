#!/usr/bin/env python3
"""convert_zhref_t2s.py OUT_CHUNK FW_ROOT IN_PART [IN_PART ...] - the zh_ref reels (finepdfs_zh, finepdfs_edu_zh_top and the 2023 wiki_zh;
the 12-14 audit found 67 % of these documents in traditional Chinese) re-packed in simplified Chinese (planned share restored after re-packing).

Per document (span between <|eot|> tokens): decode, OpenCC t2s, re-tokenize with the same tokenizer. Documents whose first line (after
t2s, without "# ") is a FineWiki Chinese title are dropped: the 2023 wiki_zh article is superseded by the 2025 FineWiki one (fwzh_c000 /
fwzhmisc_c000 under FW_ROOT). Input parts are processed one at a time (the wrapper pulls each part and deletes it afterwards); each
input part becomes output part(s) of <= 1 Gtok under /opt/fd1t/staging/OUT_CHUNK; CHUNK.json is (re)written after every part in the
same schema as stage_chunk.py, so the chunk then goes through the usual gate (decon_v2, junk, compaction, keys, chunk_qa)."""
import glob, json, os, sys, time

import numpy as np
import opencc
from tokenizers import Tokenizer

CH, FW, INS = sys.argv[1], sys.argv[2], sys.argv[3:]
O = f"/opt/fd1t/staging/{CH}"; os.makedirs(O, exist_ok=True)
T = Tokenizer.from_file("/opt/fd1t/tok/bpe65536_r1.json"); CC = opencc.OpenCC("t2s"); EOT, PARTTOK = 0, 1_000_000_000
t0 = time.time()
STATE = os.path.join(O, "STATE.json")
st = json.load(open(STATE)) if os.path.exists(STATE) else dict(parts=[], docs_in=0, docs_out=0, changed=0, wiki_dup=0, special=0,
                                                              short=0, tokens_in=0, tokens_out=0, inputs=[])


def doc_spans(a):
    z = np.flatnonzero(a == EOT)
    for s, e in zip(z, np.append(z[1:], len(a))):
        if e - s > 1:
            yield s + 1, e


titles = set()
for c in ("fwzh_c000", "fwzhmisc_c000"):
    for p in sorted(glob.glob(os.path.join(FW, c, "part-*.u16"))):
        a = np.memmap(p, dtype=np.uint16, mode="r")
        heads = [a[s:min(e, s + 40)].tolist() for s, e in doc_spans(a)]
        for i in range(0, len(heads), 20000):
            for h in T.decode_batch(heads[i:i + 20000]):
                t = h.split("\n", 1)[0].lstrip("# ").strip()
                if t:
                    titles.add(t)
print("fw titles", len(titles), round(time.time() - t0), "s", flush=True)


def flush(buf):
    n = len(st["parts"]); fn = f"{O}/part-{n:04d}.u16"
    a = np.concatenate(buf); a.tofile(fn + ".tmp"); os.replace(fn + ".tmp", fn)
    st["parts"].append([os.path.basename(fn), int(len(a))])


for p in INS:
    if os.path.basename(p) in st["inputs"]:
        continue
    a = np.memmap(p, dtype=np.uint16, mode="r"); spans = list(doc_spans(a)); st["tokens_in"] += int(len(a))
    buf, cur = [], 0
    for i in range(0, len(spans), 4000):
        sl = spans[i:i + 4000]; st["docs_in"] += len(sl)
        texts = T.decode_batch([a[s:e].tolist() for s, e in sl])
        keep = []
        for t in texts:
            s2 = CC.convert(t)
            if s2 != t:
                st["changed"] += 1
            if s2.split("\n", 1)[0].lstrip("# ").strip() in titles:
                st["wiki_dup"] += 1; continue
            if len(s2) < 40:
                st["short"] += 1; continue
            keep.append(s2)
        for e in T.encode_batch(keep, add_special_tokens=False):
            if not e.ids or min(e.ids) < 32:
                st["special"] += 1; continue
            x = np.array([EOT] + e.ids, dtype=np.uint16); buf.append(x); cur += len(x); st["docs_out"] += 1; st["tokens_out"] += len(x)
            if cur >= PARTTOK:
                flush(buf); buf, cur = [], 0
    if buf:
        flush(buf)
    st["inputs"].append(os.path.basename(p)); json.dump(st, open(STATE, "w"))
    print("part done", os.path.basename(p), {k: v for k, v in st.items() if k not in ("parts", "inputs")}, round(time.time() - t0), "s", flush=True)

card = {"group": "zh_ref", "chunk": CH, "parts": len(st["parts"]),
        "stats": {"docs": st["docs_in"], "kept": st["docs_out"], "dup": st["wiki_dup"], "low": 0, "rule": st["short"] + st["special"], "val": 0,
                  "reject": 0, "para_dup": 0, "para_chars_removed": 0, "tokens": st["tokens_out"]},
        "tokens_by_source": {"zh_ref_t2s": st["tokens_out"]},
        "cuts": {"zh_ref_t2s": {"group": "zh_ref", "domain": "zh_ref", "top": None,
                                "gate": "zh_ref (finepdfs_zh, finepdfs_edu_zh_top, wiki_zh) converted with OpenCC t2s; 2023 wiki_zh "
                                        "articles with a FineWiki zh title dropped"}},
        "filter_counts": {k: st[k] for k in ("docs_in", "docs_out", "changed", "wiki_dup", "short", "special")},
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "builder": "audit_20261214/convert_zhref_t2s.py", "inputs": st["inputs"]}
json.dump(card, open(f"{O}/CHUNK.json", "w"), indent=1, ensure_ascii=False)
print("CONVERT_DONE", CH, card["filter_counts"], st["tokens_out"], "tokens", round(time.time() - t0), "s", flush=True)
