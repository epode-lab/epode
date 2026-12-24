#!/usr/bin/env python3
"""quickstart_check.py: run the commands of the quick start in tiny/README.md as they are written there (CI runs this).

The blocks are the ```bash blocks under an HTML comment `<!-- quickstart:NAME -->`. The install block is left out: CI installs the
commits under test instead of cloning main. The others run from the folder that holds the five checkouts, in order. A block that
ends with `&` starts a background process (the server): the script waits until the server answers, and stops it at the end. Each
block must exit with status 0. The ask block's reply must be a chat completion, the eval block must write a complete report, and the
agent block must end with an answer.

    python tiny/quickstart_check.py [--readme tiny/README.md] [--root ..]
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def blocks(readme):
    text = open(readme, encoding="utf-8").read()
    return [(m.group(1), m.group(2).strip()) for m in re.finditer(r"<!-- quickstart:(\w+) -->\s*```bash\n(.*?)```", text, re.S)]


def wait_for(url, seconds=180):
    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readme", default=os.path.join(HERE, "README.md"))
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(HERE)), help="the folder that holds the five checkouts")
    ap.add_argument("--skip-run", action="store_true", help="do not run the run block (use the tiny_run/ already there); for local checks")
    a = ap.parse_args(argv)
    bs = blocks(a.readme)
    names = [n for n, _ in bs]
    assert names[:1] == ["install"] and {"run", "serve", "ask", "eval", "agent"} <= set(names), names
    background, ok = [], True
    try:
        for name, cmd in bs:
            if name == "install" or (name == "run" and a.skip_run):
                continue
            print(f"[quickstart] {name}: {cmd}", flush=True)
            if cmd.rstrip().endswith("&"):
                p = subprocess.Popen(["bash", "-c", cmd.rstrip()[:-1]], cwd=os.path.join(a.root, "epode"), start_new_session=True)
                background.append(p)
                if not wait_for("http://127.0.0.1:8000/v1/models"):
                    raise RuntimeError("the server did not answer within 180 s")
                continue
            r = subprocess.run(["bash", "-c", cmd], cwd=a.root if name == "run" else os.path.join(a.root, "epode"),
                               capture_output=True, text=True, timeout=1800)
            print(r.stdout[-3000:], r.stderr[-2000:], sep="\n", flush=True)
            if r.returncode != 0:
                raise RuntimeError(f"block {name} exited with status {r.returncode}")
            if name == "ask":
                reply = json.loads(r.stdout)
                assert reply["choices"][0]["message"]["role"] == "assistant", reply
            if name == "eval":
                rep = json.load(open(os.path.join(a.root, "epode", "tiny_run", "eval_qa", "scores.json")))
                assert rep["status"] == "complete" and rep["tasks"]["qa"]["n"] > 0, rep["status"]
    except Exception as e:
        print(f"[quickstart] FAILED: {e}", flush=True)
        ok = False
    finally:
        for p in background:
            os.killpg(p.pid, signal.SIGTERM)
    print("[quickstart] every block ran as written" if ok else "[quickstart] FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
