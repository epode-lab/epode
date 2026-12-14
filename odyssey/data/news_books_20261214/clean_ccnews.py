#!/usr/bin/env python3
"""clean_ccnews.py OUT.jsonl.zst - CC-News (vblagoje/cc_news, 2017-2019 English news, ~708k articles) for the everyday / news top-up
(everyday / news top-up). Streams the 5 parquet files from the Hub (nothing stored), doc = title + body; drops < 600 characters, exact
duplicate bodies, boilerplate lines (share / subscribe / cookie / "Read more" / photo credits); then labels each article with the
WebOrganizer format classifier (first 512 tokens) and keeps only News Article / News (Org.) / Nonfiction Writing / Personal Blog /
Knowledge Article / Audio Transcript (drops Product Page, Content Listing, Spam / Ads, Truncated ...)."""
import hashlib, io, json, re, sys
import pyarrow.parquet as pq, torch, zstandard
from huggingface_hub import HfFileSystem
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

out = sys.argv[1]; fs = HfFileSystem()
BOIL = re.compile(r"^(share this|share on|follow us|subscribe|sign up|click here|read more|related:|advertisement|photo:|image:|getty images|"
                  r"\(photo|copyright|all rights reserved|this material may not be published|cookie|privacy policy|terms of)", re.I)
KEEP = {"News Article", "News (Org.)", "Nonfiction Writing", "Personal Blog", "Knowledge Article", "Audio Transcript"}
docs, seen, c = [], set(), dict(read=0, short=0, dup=0)
for p in sorted(fs.glob("datasets/vblagoje/cc_news/plain_text/*.parquet")):
    t = pq.read_table(fs.open(p, "rb", block_size=16 << 20), columns=["title", "text", "domain", "date"]).to_pylist()
    for r in t:
        c["read"] += 1
        body = "\n".join(l.strip() for l in (r["text"] or "").split("\n") if l.strip() and not BOIL.match(l.strip()))
        if len(body) < 600: c["short"] += 1; continue
        h = hashlib.md5(body.encode()).hexdigest()
        if h in seen: c["dup"] += 1; continue
        seen.add(h); title = (r["title"] or "").strip()
        docs.append(dict(text=(title + "\n\n" + body) if title and not body.startswith(title) else body, src="cc_news", domain=r["domain"], date=r["date"]))
    print(p.rsplit("/", 1)[1], c, len(docs), flush=True)
name = "WebOrganizer/FormatClassifier"; cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
tk = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
m = AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=True, dtype=torch.bfloat16, use_memory_efficient_attention=False,
                                                       unpad_inputs=False).cuda().eval()
from collections import Counter
fc = Counter(); kept = 0
with open(out, "wb") as fh, zstandard.ZstdCompressor(level=6).stream_writer(fh) as w, torch.no_grad():
    for i in range(0, len(docs), 128):
        b = docs[i:i + 128]
        x = tk(["\n\n" + d["text"][:3000] for d in b], truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
        for d, k in zip(b, m(**x).logits.argmax(1).tolist()):
            lab = cfg.id2label[k]; fc[lab] += 1
            if lab in KEEP:
                d["fmt"] = lab; w.write((json.dumps(d, ensure_ascii=False) + "\n").encode()); kept += 1
        if i % 51200 == 0: print("classified", i, kept, flush=True)
print("CCNEWS_DONE", c, "after_rules", len(docs), "kept", kept, fc.most_common(), flush=True)
