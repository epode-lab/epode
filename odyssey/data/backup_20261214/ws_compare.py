import os, json, collections, time
U = json.load(open("/opt/fd1t/uh_state_20261214.json"))
WS = "/workspace/flagship_data_1t_20261130/reels_s1"; NEW = "/workspace/odyssey_newdata_20261214/MANIFEST.tsv"
newb = {l.split("\t")[0] for l in open(NEW)} if os.path.exists(NEW) else set()
res = collections.defaultdict(list); bytes_ = collections.Counter()
for c, parts in sorted(U.items()):
    if parts is None:
        res["not_on_uh"].append(c); continue
    tot = sum(v[0] for k, v in parts.items() if k.endswith(".u16"))
    if c in newb:
        res["ok_newdata_backup"].append(c); bytes_["ok_newdata_backup"] += tot; continue
    d = os.path.join(WS, c)
    try:
        ws = {fn: os.stat(os.path.join(d, fn)) for fn in os.listdir(d)}
    except FileNotFoundError:
        res["missing_on_ws"].append(c); bytes_["missing_on_ws"] += tot; continue
    bad = []
    for fn, (sz, mt, pc) in parts.items():
        if not fn.endswith(".u16") and fn != "CHUNK.json": continue
        w = ws.get(fn)
        if w is None: bad.append(fn + ":missing")
        elif w.st_size != sz: bad.append(fn + ":size")
        elif pc: bad.append(fn + ":pclean")
        elif int(w.st_mtime) < mt - 60: bad.append(fn + ":older")
    if bad:
        res["differs"].append((c, bad[:4], len(bad))); bytes_["differs"] += tot
    else:
        res["ok_same"].append(c); bytes_["ok_same"] += tot
    time.sleep(0.05)
for k, v in res.items():
    print(k, len(v), round(bytes_[k] / 2**30, 1), "GiB")
    for x in v[:60]: print("   ", x)
