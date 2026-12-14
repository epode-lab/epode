#!/usr/bin/env python3
"""classify_samples.py SAMPLES.jsonl OUT.jsonl - quality / topic / format labels for the audit samples (English documents only:
< 20 % CJK characters): FineWeb-Edu classifier (educational score 0-5), WebOrganizer TopicClassifier and FormatClassifier (24 classes
each). Chinese documents get no classifier label (none is available) and are graded by reading."""
import json, re, sys
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

src, out = sys.argv[1:3]
CJK = re.compile(r"[一-鿿]")
docs = [json.loads(l) for l in open(src)]
en = [i for i, d in enumerate(docs) if len(CJK.findall(d["text"])) / max(1, len(d["text"])) < 0.2]
dev = "cuda"
def run(name, texts, remote=False, maxlen=512, bs=64, **kw):
    tk = AutoTokenizer.from_pretrained(name, trust_remote_code=remote)
    m = AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=remote, torch_dtype=torch.bfloat16, **kw).to(dev).eval()
    res = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            x = tk(texts[i:i + bs], truncation=True, max_length=maxlen, padding=True, return_tensors="pt").to(dev)
            res.append(m(**x).logits.float().cpu())
    return torch.cat(res), m.config
texts = [docs[i]["text"] for i in en]
edu, _ = run("HuggingFaceFW/fineweb-edu-classifier", texts)
GTE = dict(use_memory_efficient_attention=False, unpad_inputs=False)   # no xformers on the A40 env
top, tc = run("WebOrganizer/TopicClassifier", [f"\n\n{t}" for t in texts], remote=True, maxlen=1024, bs=32, **GTE)
fmt, fc = run("WebOrganizer/FormatClassifier", [f"\n\n{t}" for t in texts], remote=True, maxlen=1024, bs=32, **GTE)
with open(out, "w") as fo:
    for k, i in enumerate(en):
        d = docs[i]
        fo.write(json.dumps(dict(idx=i, group=d["group"], share=d["share"], n_group=d["n_group"], tokens=d["tokens"],
                                 edu=round(float(edu[k, 0]), 3), topic=tc.id2label[int(top[k].argmax())], fmt=fc.id2label[int(fmt[k].argmax())])) + "\n")
print("CLASSIFIED", len(en), "English docs of", len(docs))
