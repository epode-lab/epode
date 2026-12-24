#!/usr/bin/env python3
"""probe_candidates.py OUT.json - topic / genre / educational-score profile of candidate sources for the everyday / news / narrative
top-up (). Reads a few parquet row groups straight from the Hub (HfFileSystem, nothing stored on disk),
samples N documents per source and labels them with the same classifiers as the mix audit (FineWeb-Edu, WebOrganizer topic / format)."""
import json, os, random, sys
import pyarrow.parquet as pq, torch
from huggingface_hub import HfFileSystem
from transformers import AutoModelForSequenceClassification, AutoTokenizer

N = 1200
SRC = {"nemocc_v21_hq": "datasets/nvidia/Nemotron-CC-v2.1/High-Quality/part_000007.parquet",
       "fineweb_10bt": "datasets/HuggingFaceFW/fineweb/sample/10BT/005_00000.parquet",
       "cc_news": "datasets/vblagoje/cc_news/plain_text/train-00002-of-00005.parquet",
       "gutenberg_en": None, "inst_books": os.environ.get("LIBRARY_BOOKS_FILE")}   # one parquet file of the library-books collection
SRC = {k: v for k, v in SRC.items() if v is not None or k == "gutenberg_en"}
fs = HfFileSystem(); rng = random.Random(7)
SRC["gutenberg_en"] = sorted(p for p in fs.glob("datasets/manu/project_gutenberg/data/en-*.parquet"))[3]
EVERY = {"Entertainment", "Sports & Fitness", "Food & Dining", "Travel", "Home & Hobbies", "Social Life", "Fashion & Beauty",
         "Transportation", "Games", "Art & Design", "Literature"}
NARR = {"Creative Writing", "News Article", "News (Org.)", "Personal Blog", "Nonfiction Writing", "User Review", "Comment Section", "Audio Transcript"}


def load(path):
    f = pq.ParquetFile(fs.open(path, "rb", block_size=8 << 20)); cols = f.schema_arrow.names
    col = next(c for c in ("text", "content", "text_by_page_gen", "text_by_page_src") if c in cols)
    rgs = rng.sample(range(f.num_row_groups), min(2, f.num_row_groups)); docs = []
    for g in rgs:
        for t in f.read_row_group(g, columns=[col]).column(col).to_pylist():
            if isinstance(t, list):
                t = "\n".join(x for x in t if x)
            if t and len(t) > 300:
                docs.append(t)
    rng.shuffle(docs)
    # long books: classify a random 4,000-character window, like a training row would show
    out = []
    for t in docs[:N]:
        if len(t) > 6000:
            s = rng.randrange(0, len(t) - 4000); t = t[s:s + 4000]
        out.append(t[:4000])
    return out, col, f.metadata.num_rows


def run(name, texts, remote=False, maxlen=512, bs=32, **kw):
    tk = AutoTokenizer.from_pretrained(name, trust_remote_code=remote)
    m = AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=remote, torch_dtype=torch.bfloat16, **kw).cuda().eval()
    res = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            x = tk(texts[i:i + bs], truncation=True, max_length=maxlen, padding=True, return_tensors="pt").to("cuda")
            res.append(m(**x).logits.float().cpu())
    del m; torch.cuda.empty_cache()
    return torch.cat(res), getattr(AutoModelForSequenceClassification, "_c", None)


GTE = dict(use_memory_efficient_attention=False, unpad_inputs=False)
from transformers import AutoConfig
tcfg = AutoConfig.from_pretrained("WebOrganizer/TopicClassifier", trust_remote_code=True)
fcfg = AutoConfig.from_pretrained("WebOrganizer/FormatClassifier", trust_remote_code=True)
report = {}
for k, p in SRC.items():
    try:
        texts, col, rows = load(p)
    except Exception as e:  # noqa: BLE001
        report[k] = dict(error=str(e)[:200]); print(k, "ERR", str(e)[:200], flush=True); continue
    edu, _ = run("HuggingFaceFW/fineweb-edu-classifier", texts, bs=64)
    top, _ = run("WebOrganizer/TopicClassifier", ["\n\n" + t for t in texts], remote=True, maxlen=1024, **GTE)
    fmt, _ = run("WebOrganizer/FormatClassifier", ["\n\n" + t for t in texts], remote=True, maxlen=1024, **GTE)
    tl = [tcfg.id2label[int(i)] for i in top.argmax(1)]; fl = [fcfg.id2label[int(i)] for i in fmt.argmax(1)]; e = edu[:, 0].tolist()
    n = len(texts)
    ev = [i for i in range(n) if tl[i] in EVERY]; nr = [i for i in range(n) if fl[i] in NARR]
    good = [i for i in range(n) if (tl[i] in EVERY or fl[i] in NARR) and e[i] >= 1.5 and fl[i] not in ("Spam / Ads", "Truncated", "Product Page", "Content Listing")]
    from collections import Counter
    report[k] = dict(path=p, column=col, rows_in_file=rows, n=n, edu_mean=round(sum(e) / n, 2), everyday=round(len(ev) / n, 3), narrative_fmt=round(len(nr) / n, 3),
                     usable_everyday_or_narrative=round(len(good) / n, 3), topics=Counter(tl).most_common(10), formats=Counter(fl).most_common(10),
                     examples=[texts[i][:300] for i in rng.sample(good, min(6, len(good)))])
    print(k, {x: report[k][x] for x in ("n", "edu_mean", "everyday", "narrative_fmt", "usable_everyday_or_narrative")}, flush=True)
json.dump(report, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print("PROBE_DONE")
