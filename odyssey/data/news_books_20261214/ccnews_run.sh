#!/bin/bash
# ccnews_run.sh (A40, 2026-12-14): clean + format-filter CC-News, pack staging chunk ccnews_c000, then the usual gate.
set -u; cd /opt/fd1t; source code/env.sh; L=/opt/fd1t/logs/ccnews_20261214.log; say(){ echo "$(date -u +%T) $*" | tee -a $L; }
for g in 4 3; do [ $(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1024 ] && mkdir /opt/flag_eval/gpu_lock/$g 2>/dev/null && break; g=; done
[ -z "$g" ] && { say NO_GPU; exit 1; }
mkdir -p /opt/fd1t/raw/ccnews
HF_HOME=/opt/hf_home CUDA_VISIBLE_DEVICES=$g nice -n 10 /opt/omni-tide-20261102/.venv/bin/python code/clean_ccnews.py /opt/fd1t/raw/ccnews/ccnews_clean.jsonl.zst 2>&1 | grep -vE "Warn|warn" >> $L
rmdir /opt/flag_eval/gpu_lock/$g
grep -q CCNEWS_DONE $L || { say CLEAN_FAIL; exit 1; }
CH=ccnews_c000
nice -n 10 $PY code/stage_chunk.py $CH news ccnews "CC-News 2017-2019, rules + format filter" /opt/fd1t/raw/ccnews/ccnews_clean.jsonl.zst >> $L 2>&1 && say "$CH STAGED" || { say STAGE_FAIL; exit 1; }
NI="nice -n 10"; FB="$NI $PY code/fix_blockers"; export FD1T_REELS_ROOT=/opt/fd1t/staging
$FB/decon_v2_scan_reels.py --chunk $CH --procs 12 --root /opt/fd1t/staging >> fix_blockers/logs/decon_v2_$CH.log 2>&1 && say "$CH SCAN ok" || { say "$CH SCAN_FAIL"; exit 1; }
$FB/junk_refine.py --chunk $CH >> fix_blockers/logs/junk_refine_$CH.log 2>&1 && say "$CH JUNK ok" || { say "$CH JUNK_FAIL"; exit 1; }
$FB/compact_reels_chunk.py --chunk $CH --decon fix_blockers/decon_v2 --extra fix_blockers/decon_v2/$CH/JUNK_CONFIRMED.jsonl --min-free-gb 10 >> fix_blockers/logs/compact_$CH.log 2>&1 && say "$CH COMPACTED" || { say "$CH COMPACT_FAIL"; exit 1; }
mv fix_blockers/reels_clean/$CH reels_s1/$CH && rm -rf staging/$CH && say "$CH MOVED to reels_s1"
$FB/heldout_clean_v1.py keys --chunks $CH >> fix_blockers/logs/heldout_keys_$CH.log 2>&1 && say "$CH KEYS ok" || say "$CH KEYS_FAIL"
$FB/chunk_qa.py $CH >> fix_blockers/logs/chunk_qa_$CH.log 2>&1
[ -f fix_blockers/qa/$CH.pass ] && say "$CH QA_PASS" || say "$CH QA_FAIL: $(python3 -c "import json;d=json.load(open(\"fix_blockers/qa/$CH.json\"));print({k:v for k,v in d.items() if k in (\"fails\",\"metrics\")})" 2>/dev/null | cut -c1-300)"
say CCNEWS_ALL_DONE
