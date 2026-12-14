import os, json, re, sys
N = "/opt/fd1t/reels_s1_c20261210"; O = "/opt/fd1t/reels_s1"
mix = set()
for f in sys.argv[1:]:
    mix |= {x.split("=")[0] for x in open(f).read().strip().split(",")}
out = {}
for c in sorted(mix):
    d = os.path.join(N, c); parts = {}
    if not os.path.isdir(d):
        out[c] = None; continue
    for fn in sorted(os.listdir(d)):
        p = os.path.join(d, fn)
        if not os.path.isfile(p): continue
        st = os.stat(p); o = os.path.join(O, c, fn)
        pclean = os.path.exists(o) and os.stat(o).st_ino != st.st_ino
        parts[fn] = [st.st_size, int(st.st_mtime), pclean]
    out[c] = parts
json.dump(out, open("/opt/uh/mix_next/uh_state_20261214.json", "w"))
print(len(out), "chunks;", sum(len(v or {}) for v in out.values()), "files")
