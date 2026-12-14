#!/bin/bash
# ibooks_full2.sh (A40; 2026-12-14 ~11:05 Dubai): takes over from ibooks_full.sh, whose stage of the 4.7B-token batch 1 was OOM-killed
# (cgroup 251 GB, evals + merges running). Each 1,000-file batch is staged as TWO chunks of 4 cleaner shards (~2.3B tokens each):
# batch b -> ibooks_c00(2b-1) (shards 0-3) and ibooks_c00(2b) (shards 4-7); one stage / gate at a time. Batch 2 cleaners (started by
# ibooks_full.sh) are waited for by their log lines; batches 3 and 4 are cleaned here. Licence: noncommercial, no redistribution.
set -u; cd /opt/fd1t; source code/env.sh; L=/opt/fd1t/logs/ibooks_full.log; say(){ echo "$(date -u +%T) $*" | tee -a $L; }
D=/opt/fd1t/raw/ibooks
gate(){ CH=$1; shift; G=/opt/fd1t/logs/ibooks_gate_$CH.log; rm -rf staging/$CH
  nice -n 10 $PY code/stage_chunk.py $CH books ibooks "Institutional Books full build (500 files); licence noncommercial, no redistribution" "$@" >> $G 2>&1 || { say "$CH STAGE_FAIL"; return; }
  FB="nice -n 10 $PY code/fix_blockers"; export FD1T_REELS_ROOT=/opt/fd1t/staging
  $FB/decon_v2_scan_reels.py --chunk $CH --procs 12 --root /opt/fd1t/staging >> $G 2>&1 || { say "$CH SCAN_FAIL"; return; }
  $FB/junk_refine.py --chunk $CH >> $G 2>&1 || { say "$CH JUNK_FAIL"; return; }
  $FB/compact_reels_chunk.py --chunk $CH --decon fix_blockers/decon_v2 --extra fix_blockers/decon_v2/$CH/JUNK_CONFIRMED.jsonl --min-free-gb 10 >> $G 2>&1 || { say "$CH COMPACT_FAIL"; return; }
  mv fix_blockers/reels_clean/$CH reels_s1/$CH && rm -rf staging/$CH
  $FB/heldout_clean_v1.py keys --chunks $CH >> $G 2>&1 || say "$CH KEYS_FAIL"
  $FB/chunk_qa.py $CH >> $G 2>&1
  [ -f fix_blockers/qa/$CH.pass ] && say "$CH QA_PASS $(python3 -c "import json;print(json.load(open(\"reels_s1/$CH/CHUNK.json\"))[\"stats\"][\"tokens\"])")" || say "$CH QA_FAIL: $(python3 -c "import json;d=json.load(open(\"fix_blockers/qa/$CH.json\"));print(d.get(\"metrics\"), d.get(\"fails\"))" 2>/dev/null | cut -c1-300)"; }
clean(){ b=$1; say "batch $b clean start"; pids=""
  for s in 0 1 2 3 4 5 6 7; do
    IB_IDX=$D/idx_b${b}_s$s.txt nice -n 15 $PY code/clean_ibooks.py $D/ibooks_b${b}_s$s.jsonl.zst $((20261214 + b * 10 + s)) 0 > /opt/fd1t/logs/ibooks_b${b}_s$s.log 2>&1 & pids="$pids $!"
  done; for p in $pids; do wait $p; done; }
done_b(){ for s in 0 1 2 3 4 5 6 7; do grep -q IBOOKS_CLEAN_DONE /opt/fd1t/logs/ibooks_b${1}_s$s.log 2>/dev/null || return 1; done; }
gates(){ for b in 1 2 3 4; do
    until done_b $b || [ -f /opt/fd1t/logs/ibooks_b${b}.abandon ]; do sleep 60; done
    done_b $b || { say "batch $b not cleaned, skipped"; continue; }
    [ "$(df --output=avail -BG /opt | tail -1 | tr -dc 0-9)" -ge 35 ] || { say "batch $b: < 35G free, stop gating"; break; }
    gate ibooks_c00$((2 * b - 1)) $D/ibooks_b${b}_s0.jsonl.zst $D/ibooks_b${b}_s1.jsonl.zst $D/ibooks_b${b}_s2.jsonl.zst $D/ibooks_b${b}_s3.jsonl.zst
    gate ibooks_c00$((2 * b)) $D/ibooks_b${b}_s4.jsonl.zst $D/ibooks_b${b}_s5.jsonl.zst $D/ibooks_b${b}_s6.jsonl.zst $D/ibooks_b${b}_s7.jsonl.zst
  done; }
say "ibooks_full2 took over (two chunks per batch, one stage at a time)"
gates & GP=$!
until done_b 2; do pgrep -f "clean_ibooks.py $D/ibooks_b2_" > /dev/null || { done_b 2 || { say "batch 2 cleaners gone without DONE"; touch /opt/fd1t/logs/ibooks_b2.abandon; }; break; }; sleep 60; done
say "batch 2 clean done: $(grep -h IBOOKS_CLEAN_DONE /opt/fd1t/logs/ibooks_b2_s*.log | grep -o "approx tok [0-9]*" | awk '{s+=$3} END {print s}') approx tok"
for b in 3 4; do
  [ "$(df --output=avail -BG /opt | tail -1 | tr -dc 0-9)" -ge 45 ] || { say "batch $b: < 45G free, not cleaned"; touch /opt/fd1t/logs/ibooks_b$b.abandon; continue; }
  clean $b; done_b $b || touch /opt/fd1t/logs/ibooks_b$b.abandon
  say "batch $b clean done: $(grep -h IBOOKS_CLEAN_DONE /opt/fd1t/logs/ibooks_b${b}_s*.log | grep -o "approx tok [0-9]*" | awk '{s+=$3} END {print s}') approx tok"
done
wait $GP; say "IBOOKS_FULL_DONE"
