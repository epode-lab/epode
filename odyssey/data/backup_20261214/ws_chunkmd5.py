import os, json, hashlib, time
U = json.load(open("/opt/fd1t/uh_chunkmd5.json")); WS = "/workspace/flagship_data_1t_20261130/reels_s1"; bad = []
for c, u in sorted(U.items()):
    d = os.path.join(WS, c)
    card = hashlib.md5(open(os.path.join(d, "CHUNK.json"), "rb").read()).hexdigest()
    ws = {fn: os.path.getsize(os.path.join(d, fn)) for fn in os.listdir(d)}
    probs = []
    if card != u["card"]: probs.append("CHUNK.json content differs")
    for fn, sz in u["files"].items():
        if fn not in ws: probs.append(fn + " missing")
        elif ws[fn] != sz: probs.append(fn + " size")
    if probs: bad.append((c, probs[:3]))
    time.sleep(0.05)
print("checked", len(U), "bad", len(bad))
for b in bad: print(b)
