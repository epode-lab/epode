#!/bin/bash
# run_proxy5.sh (A40; 2026-12-14 Dubai narrative / everyday top-up): proxy A/B for Institutional Books pilot (IBK5) and
# CC-News (CCN5), same protocol as run_proxy4.sh (92M, 300M tokens, new data 5 %; compare with controls A / A2 / A3 / N5).
# Also stages + gates the Institutional Books pilot as chunk ibooks_c000 (NOT for public repos: licence noncommercial, no redistribution).
set -u; D=/opt/flag_eval; P=$D/data_hunt; N=$D/newdata_proxy5; L=$N/run.log; PY=/opt/omni-tide-20261102/.venv/bin/python; mkdir -p $N
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false TRITON_CACHE_DIR=/opt/cache/triton \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say(){ echo "$(date -u +%T) $*" >> $L; }
mkin(){ local arm=$1 src=$2; mkdir -p $N/in_$arm; [ -s $N/in_$arm/docs.jsonl ] && return
  $PY - "$src" "$N/in_$arm/docs.jsonl" <<"PYX"
import io, json, random, sys, zstandard
src, out = sys.argv[1:3]; docs = []
with open(src, "rb") as fh:
    for l in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
        d = json.loads(l); docs.append(dict(text=d["text"], src=d.get("src", "x")))
random.Random(5).shuffle(docs); n = 0
with open(out, "w") as fo:
    for d in docs:
        fo.write(json.dumps(d, ensure_ascii=False) + "\n"); n += len(d["text"])
        if n > 150_000_000: break
print("docs written", out, n)
PYX
}
run(){ local arm=$1 rows=$2 g
  while :; do
    if ! ps -eo args | grep -q "^bash /opt/flag_eval/run_step_eval.sh"; then
      for g in 0 2 3 4; do
        [ $(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1024 ] && mkdir $D/gpu_lock/$g 2>/dev/null && break 2
      done
    fi
    sleep 30
  done
  [ -s $N/$arm/result.json ] && { say "$arm done before"; rmdir $D/gpu_lock/$g; return; }
  say "$arm on GPU $g"; t0=$(date +%s)
  FRAC=5 SYN_ROWS=$rows CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $P/proxy_train.py $arm $N/$arm > $N/$arm.out 2>&1
  say "$arm rc=$? $(( $(date +%s) - t0 )) s $(grep -h RESULT $N/$arm.out | cut -c1-120)"; rmdir $D/gpu_lock/$g 2>/dev/null; }
arm_job(){ local arm=$1 src=$2 donepat=$3 log=$4
  until grep -q "$donepat" $log 2>/dev/null; do sleep 60; done
  mkin $arm $src >> $L 2>&1
  [ -s $N/ROWS_$arm/CARD.json ] || nice -n 10 $PY $P/qform/qform_rows.py $N/in_$arm $N/ROWS_$arm >> $L 2>&1
  say "rows $arm: $(python3 -c "import json;d=json.load(open(\"$N/ROWS_$arm/CARD.json\"));print(d[\"rows\"], d[\"tokens\"])")"
  run $arm $N/ROWS_$arm/rows.u16; }
gate_ib(){ until grep -q IBOOKS_CLEAN_DONE /opt/fd1t/logs/ibooks_pilot.log 2>/dev/null; do sleep 60; done
  cd /opt/fd1t; source code/env.sh; CH=ibooks_c000; G=/opt/fd1t/logs/ibooks_gate.log
  nice -n 10 $PY code/stage_chunk.py $CH books ibooks "Institutional Books pilot (80 files); licence noncommercial, no redistribution" /opt/fd1t/raw/ibooks/ibooks_pilot.jsonl.zst >> $G 2>&1 || { say "$CH STAGE_FAIL"; return; }
  FB="nice -n 10 $PY code/fix_blockers"; export FD1T_REELS_ROOT=/opt/fd1t/staging
  $FB/decon_v2_scan_reels.py --chunk $CH --procs 12 --root /opt/fd1t/staging >> $G 2>&1 || { say "$CH SCAN_FAIL"; return; }
  $FB/junk_refine.py --chunk $CH >> $G 2>&1 || { say "$CH JUNK_FAIL"; return; }
  $FB/compact_reels_chunk.py --chunk $CH --decon fix_blockers/decon_v2 --extra fix_blockers/decon_v2/$CH/JUNK_CONFIRMED.jsonl --min-free-gb 10 >> $G 2>&1 || { say "$CH COMPACT_FAIL"; return; }
  mv fix_blockers/reels_clean/$CH reels_s1/$CH && rm -rf staging/$CH
  $FB/heldout_clean_v1.py keys --chunks $CH >> $G 2>&1 || say "$CH KEYS_FAIL"
  $FB/chunk_qa.py $CH >> $G 2>&1
  [ -f fix_blockers/qa/$CH.pass ] && say "$CH QA_PASS" || say "$CH QA_FAIL: $(python3 -c "import json;d=json.load(open(\"fix_blockers/qa/$CH.json\"));print(d.get(\"metrics\"), d.get(\"fails\"))" 2>/dev/null | cut -c1-300)"; }
arm_job IBK5 /opt/fd1t/raw/ibooks/ibooks_pilot.jsonl.zst IBOOKS_CLEAN_DONE /opt/fd1t/logs/ibooks_pilot.log & sleep 5
arm_job CCN5 /opt/fd1t/raw/ccnews/ccnews_clean.jsonl.zst "CCNEWS_DONE\|STAGED" /opt/fd1t/logs/ccnews_20261214.log &
gate_ib &
wait; say PROXY5_DONE
