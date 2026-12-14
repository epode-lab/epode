#!/usr/bin/env python3
"""clean_ibooks.py OUT.jsonl.zst SEED NFILES - Institutional Books (institutional/institutional-books-hl; licence: noncommercial only,
no redistribution - never push this data or chunks built from it anywhere public). Owner 2026-12-14: narrative / everyday top-up.
Selection (metadata): English (language_gen eng), ocr_score_gen >= 90, no likely-duplicate flag, first date 1830-1929 (older scans
carry long-s OCR such as 'fhall'), topic not LAW / BIBLIOGRAPHY (court records, tax forms, catalogues), PHILOSOPHY. PSYCHOLOGY. RELIGION
kept at 50 % (sampled). Cleaning (per book, text_by_page_gen): drop pages with > 15 % digits (indexes, tables, catalogues) and pages
whose lines are mostly short / non-alphabetic (tables, lists); drop page-number lines and short running headers (first / last line of
a page that is short and all caps or carries the page number); join hyphenated line breaks; drop books with long-s residue (> 1 per
1,000 words of fhall / fuch / firft / moft / alfo / faid / fome ...), books that lose > 40 % of their pages, and books < 3,000 chars."""
import collections, io, json, os, random, re, sys
import pyarrow.parquet as pq, zstandard
from huggingface_hub import HfFileSystem

out, seed, nf = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fs = HfFileSystem(); rng = random.Random(seed); R = "datasets/institutional/institutional-books-hl/data"
IDX = os.environ.get("IB_IDX")   # full build (): a file of parquet indices instead of a seeded sample
files = [f"{R}/train-{i:05d}-of-09831.parquet" for i in ([int(x) for x in open(IDX).read().split()] if IDX else rng.sample(range(9831), nf))]
COLS = ["barcode_src", "title_src", "author_src", "date1_src", "language_gen", "ocr_score_gen", "topic_or_subject_gen",
        "likely_duplicates_barcodes_gen", "text_by_page_gen"]
LONGS = re.compile(r"\b(fhall|fuch|firft|moft|alfo|faid|fome|himfelf|itfelf|thofe|thefe|muft|fince|fubject|ufe|reafon)\b", re.I)
NUMLINE = re.compile(r"^\W*([0-9]{1,4}|[ivxlcdm]{1,7})\W*$", re.I)
c = collections.Counter(); kept_tok = 0


def keep_meta(r):
    d = str(r["date1_src"] or "")
    if r["language_gen"] != "eng": return "lang"
    if (r["ocr_score_gen"] or 0) < 90: return "ocr"
    if r["likely_duplicates_barcodes_gen"]: return "dupflag"
    if not (d[:4].isdigit() and 1830 <= int(d[:4]) <= 1929): return "date"
    t = r["topic_or_subject_gen"] or ""
    if t.startswith("LAW") or t.startswith("BIBLIOGRAPHY"): return "topic"
    if t.startswith("PHILOSOPHY") and rng.random() < 0.5: return "religion_half"
    return None


def clean_page(p):
    ls = [l.rstrip() for l in p.split("\n")]
    body = [l for l in ls if l.strip()]
    if not body: return None
    txt = "\n".join(body)
    if sum(ch.isdigit() for ch in txt) > 0.15 * len(txt): return None
    short = sum(1 for l in body if len(l) < 25 or sum(ch.isalpha() for ch in l) < 0.6 * len(l))
    if len(body) >= 6 and short > 0.6 * len(body): return None
    for idx in (0, -1):                          # running header / footer
        if body and len(body[idx]) < 60 and (NUMLINE.match(body[idx]) or body[idx].strip().isupper() or re.search(r"\d", body[idx])):
            body.pop(idx)
    body = [l for l in body if not NUMLINE.match(l)]
    return "\n".join(body) if body else None


with open(out, "wb") as fh, zstandard.ZstdCompressor(level=6).stream_writer(fh) as w:
    for fi, f in enumerate(files):
        try:
            rows = pq.ParquetFile(fs.open(f, "rb", block_size=16 << 20)).read(columns=COLS).to_pylist()
        except Exception as e:  # noqa: BLE001
            c["file_err"] += 1; print("ERR", f, str(e)[:100], flush=True); continue
        for r in rows:
            c["books"] += 1; why = keep_meta(r)
            if why: c["drop_" + why] += 1; continue
            pages = r["text_by_page_gen"] or []
            cp = [clean_page(p) for p in pages if p]
            good = [p for p in cp if p]
            if not pages or len(good) < 0.6 * len(pages): c["drop_pages"] += 1; continue
            t = "\n".join(good)
            t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)                    # hyphenated line breaks
            t = re.sub(r"[ \t]+", " ", t); t = re.sub(r"\n{3,}", "\n\n", t).strip()
            words = max(1, len(t.split()))
            if len(LONGS.findall(t)) * 1000 / words > 1: c["drop_longs"] += 1; continue
            if len(t) < 3000: c["drop_short"] += 1; continue
            title = (r["title_src"] or "").strip().rstrip(" ./:;")
            doc = (title + "\n\n" + t) if title and title.lower()[:30] not in t[:2000].lower() else t
            w.write((json.dumps(dict(text=doc, src="ibooks", barcode=r["barcode_src"], date=r["date1_src"], topic=r["topic_or_subject_gen"]),
                                ensure_ascii=False) + "\n").encode())
            c["kept"] += 1; kept_tok += len(doc) // 4
        if fi % 10 == 9: print(fi + 1, "files", dict(c), "approx tok", kept_tok, flush=True)
print("IBOOKS_CLEAN_DONE", dict(c), "approx tok", kept_tok, flush=True)
