#!/usr/bin/env python3
"""probe_ib.py OUT.json - Institutional Books (institutional/institutional-books-hl, ~983k public-domain library books; gated; terms accepted for the
terms 2026-12-14; licence: noncommercial only, no redistribution). Phase 1: metadata of 200 random files (small columns only) ->
English / OCR / topic / duplicate / token statistics. Phase 2: text of English books with OCR >= 90 from 30 files, a random 4,000-char
window per book, FineWeb-Edu + WebOrganizer topic / format labels, plus examples to read by hand."""
import collections, json, random, re, sys
import pyarrow.parquet as pq, torch
from huggingface_hub import HfFileSystem
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

fs = HfFileSystem(); rng = random.Random(14); R = "datasets/institutional/institutional-books-hl/data"
files = [f"{R}/train-{i:05d}-of-09831.parquet" for i in rng.sample(range(9831), 200)]
META = ["barcode_src", "title_src", "author_src", "date1_src", "language_gen", "ocr_score_gen", "topic_or_subject_gen", "genre_or_form_src",
        "token_count_o200k_base_gen", "likely_duplicates_barcodes_gen", "page_count_src"]
rows = []
for f in files:
    try:
        rows += pq.ParquetFile(fs.open(f, "rb", block_size=4 << 20)).read(columns=META).to_pylist()
    except Exception as e:  # noqa: BLE001
        print("meta err", f, str(e)[:100], flush=True)
print("meta rows", len(rows), flush=True)
tok = lambda rs: sum(r["token_count_o200k_base_gen"] or 0 for r in rs)
eng = [r for r in rows if r["language_gen"] == "eng"]
ocr = [r for r in eng if (r["ocr_score_gen"] or 0) >= 90]
nodup = [r for r in ocr if not r["likely_duplicates_barcodes_gen"]]
scale = 9831 / len(files)
st = dict(books_total_est=round(len(rows) * scale), tokens_total_est_B=round(tok(rows) * scale / 1e9, 1),
          eng_share_books=round(len(eng) / len(rows), 3), eng_tokens_est_B=round(tok(eng) * scale / 1e9, 1),
          eng_ocr90_tokens_est_B=round(tok(ocr) * scale / 1e9, 1), eng_ocr90_nodupflag_tokens_est_B=round(tok(nodup) * scale / 1e9, 1),
          topics_eng_ocr90_by_tokens={k: round(v / max(1, tok(ocr)), 3) for k, v in sorted(collections.Counter(
              {t: sum(r["token_count_o200k_base_gen"] or 0 for r in ocr if r["topic_or_subject_gen"] == t) for t in {r["topic_or_subject_gen"] for r in ocr}}).items(), key=lambda x: -x[1])[:14]},
          dates_eng=collections.Counter((str(r["date1_src"])[:3] + "0s") if str(r["date1_src"])[:1] in "12" else "?" for r in eng).most_common(12),
          languages=collections.Counter(r["language_gen"] for r in rows).most_common(10))
print(json.dumps(st, ensure_ascii=False), flush=True)

texts, meta = [], []
for f in rng.sample(files, 30):
    t = pq.ParquetFile(fs.open(f, "rb", block_size=16 << 20)).read(columns=META[:7] + ["text_by_page_gen"]).to_pylist()
    for r in t:
        if r["language_gen"] != "eng" or (r["ocr_score_gen"] or 0) < 90:
            continue
        s = "\n".join(p for p in (r["text_by_page_gen"] or []) if p)
        if len(s) < 8000:
            continue
        a = rng.randrange(len(s) // 10, max(len(s) // 10 + 1, len(s) - 4000)); texts.append(s[a:a + 4000])
        meta.append({k: r[k] for k in META[:7]})
print("text samples", len(texts), flush=True)
EVERY = {"Entertainment", "Sports & Fitness", "Food & Dining", "Travel", "Home & Hobbies", "Social Life", "Fashion & Beauty", "Transportation",
         "Games", "Art & Design", "Literature"}
NARR = {"Creative Writing", "News Article", "News (Org.)", "Personal Blog", "Nonfiction Writing", "User Review", "Comment Section", "Audio Transcript"}


def run(name, xs, remote=False, maxlen=512, **kw):
    tk = AutoTokenizer.from_pretrained(name, trust_remote_code=remote)
    m = AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=remote, dtype=torch.bfloat16, **kw).cuda().eval(); out = []
    with torch.no_grad():
        for i in range(0, len(xs), 32):
            out.append(m(**tk(xs[i:i + 32], truncation=True, max_length=maxlen, padding=True, return_tensors="pt").to("cuda")).logits.float().cpu())
    return torch.cat(out)


G = dict(use_memory_efficient_attention=False, unpad_inputs=False)
edu = run("HuggingFaceFW/fineweb-edu-classifier", texts)[:, 0].tolist()
tc = AutoConfig.from_pretrained("WebOrganizer/TopicClassifier", trust_remote_code=True); fc = AutoConfig.from_pretrained("WebOrganizer/FormatClassifier", trust_remote_code=True)
tl = [tc.id2label[int(i)] for i in run("WebOrganizer/TopicClassifier", ["\n\n" + t for t in texts], True, 1024, **G).argmax(1)]
fl = [fc.id2label[int(i)] for i in run("WebOrganizer/FormatClassifier", ["\n\n" + t for t in texts], True, 1024, **G).argmax(1)]
n = len(texts)
st2 = dict(n=n, edu_mean=round(sum(edu) / n, 2), everyday=round(sum(t in EVERY for t in tl) / n, 3), narrative_fmt=round(sum(f in NARR for f in fl) / n, 3),
           topics=collections.Counter(tl).most_common(12), formats=collections.Counter(fl).most_common(12))
print(json.dumps(st2, ensure_ascii=False), flush=True)
ex = [dict(meta[i], topic=tl[i], fmt=fl[i], edu=round(edu[i], 2), text=texts[i][:1500]) for i in rng.sample(range(n), min(40, n))]
json.dump(dict(meta_stats=st, text_stats=st2, examples=ex), open(sys.argv[1], "w"), indent=1, ensure_ascii=False, default=str)
print("IB_PROBE_DONE")
