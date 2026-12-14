import os, json, hashlib, sys
N = "/opt/fd1t/reels_s1_c20261210"; out = {}
for c in sys.argv[1:]:
    d = os.path.join(N, c)
    files = {fn: os.path.getsize(os.path.join(d, fn)) for fn in os.listdir(d) if os.path.isfile(os.path.join(d, fn))}
    out[c] = dict(card=hashlib.md5(open(os.path.join(d, "CHUNK.json"), "rb").read()).hexdigest(), files=files)
json.dump(out, open("/opt/uh/mix_next/uh_chunkmd5.json", "w")); print(len(out))
