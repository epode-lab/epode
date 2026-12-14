#!/bin/bash
# ibooks_gate3.sh (A40; 2026-12-14 ~12:15 Dubai): gates the remaining book chunks ibooks_c002..c008 (cleaning of all 4 batches is done)
# one at a time with the low-memory stager; ends with IBOOKS_FULL_DONE (ship_books2.sh waits for it). Licence: noncommercial, no redistribution.
set -u; cd /opt/fd1t; source code/env.sh; L=/opt/fd1t/logs/ibooks_full.log; say(){ echo "$(date -u +%T) $*" | tee -a $L; }
D=/opt/fd1t/raw/ibooks
gate(){ CH=$1; shift; G=/opt/fd1t/logs/ibooks_gate_$CH.log; rm -rf staging/$CH
  nice -n 10 $PY code/stage_chunk_lowmem.py $CH books ibooks "Institutional Books full build (500 files); licence noncommercial, no redistribution" "$@" >> $G 2>&1 || { say "$CH STAGE_FAIL"; return; }
  FB="nice -n 10 $PY code/fix_blockers"; export FD1T_REELS_ROOT=/opt/fd1t/staging
  $FB/decon_v2_scan_reels.py --chunk $CH --procs 12 --root /opt/fd1t/staging >> $G 2>&1 || { say "$CH SCAN_FAIL"; return; }
  $FB/junk_refine.py --chunk $CH >> $G 2>&1 || { say "$CH JUNK_FAIL"; return; }
  $FB/compact_reels_chunk.py --chunk $CH --decon fix_blockers/decon_v2 --extra fix_blockers/decon_v2/$CH/JUNK_CONFIRMED.jsonl --min-free-gb 10 >> $G 2>&1 || { say "$CH COMPACT_FAIL"; return; }
  mv fix_blockers/reels_clean/$CH reels_s1/$CH && rm -rf staging/$CH
  $FB/heldout_clean_v1.py keys --chunks $CH >> $G 2>&1 || say "$CH KEYS_FAIL"
  $FB/chunk_qa.py $CH >> $G 2>&1
  [ -f fix_blockers/qa/$CH.pass ] && say "$CH QA_PASS $(python3 -c "import json;print(json.load(open(\"reels_s1/$CH/CHUNK.json\"))[\"stats\"][\"tokens\"])")" || say "$CH QA_FAIL: $(python3 -c "import json;d=json.load(open(\"fix_blockers/qa/$CH.json\"));print(d.get(\"metrics\"), d.get(\"fails\"))" 2>/dev/null | cut -c1-300)"; }
say "ibooks_gate3 took over: c002..c008 with stage_chunk_lowmem.py"
for n in 2 3 4 5 6 7 8; do
  [ -f fix_blockers/qa/ibooks_c00$n.pass ] && { say "ibooks_c00$n already passed"; continue; }
  [ "$(df --output=avail -BG /opt | tail -1 | tr -dc 0-9)" -ge 25 ] || { say "ibooks_c00$n: < 25G free, stop"; break; }
  b=$(( (n + 1) / 2 )); [ $((n % 2)) = 1 ] && s="0 1 2 3" || s="4 5 6 7"
  gate ibooks_c00$n $(for i in $s; do echo $D/ibooks_b${b}_s$i.jsonl.zst; done)
done
say "IBOOKS_FULL_DONE"
