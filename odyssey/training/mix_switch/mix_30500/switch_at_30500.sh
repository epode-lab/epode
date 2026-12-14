#!/bin/bash
# switch_at_30500.sh (uh; 2026-12-14 Dubai): same protocol as switch_at_29500.sh, mix MIX_30500.txt. armed 04:29 Dubai 2026-12-14.
# Protocol of switch_to_clean.sh / switch_at_16000.sh:
#  0. precheck: every new chunk is in the reels root with CHUNK.json and a QA_PASS marker copied from the A40 gate; mix file sha matches.
#     If the precheck fails at the checkpoint, NOTHING is stopped (training continues on the old mix) and SWITCH_SKIPPED is logged.
#  1. wait until step 29000's checkpoint is complete (92028597429 bytes) and unchanged for 120 s;
#  2. stop the trainer by exact PIDs (command lines checked): python 59769, flock 59768, run_uh_c.sh 59742;
#  3. launch run_uh_d.sh from step 29000 (only --mix changes) + checkpoint offload / export watchers on the new run dir;
#  4. success = a finite step_audit after 29000 with loss < 2.3 within 40 min; otherwise stop the new run by PID and relaunch run_uh_c.sh
#     from step 29000 on the old mix (FALLBACK). The old watchers keep running to back up / export step 29000.
set -u; STEP=30500; L=/opt/uh/mix_30500/switch.log; say(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
R=/opt/fd1t/reels_s1_c20261210; NEWC="fwiki_c000 fwiki_c001 fwiki_c002 fwiki_c003 fwshort_c000 fwzh_c000 fwzhmisc_c000"
CK=/opt/uh/r29500_run_e/step_00$STEP.pt; TR=671646; FL=671645; SH=671619
tr "\0" " " < /proc/$TR/cmdline 2>/dev/null | grep -q "kl_entry.py --out /opt/uh/r29500_run_e" || { say "trainer pid $TR not as expected"; exit 1; }
tr "\0" " " < /proc/$SH/cmdline 2>/dev/null | grep -q "run_uh_e.sh" || { say "run_uh_e.sh pid $SH not as expected"; exit 1; }
say "armed: waiting for $CK"
until [ -f $CK ] && [ "$(stat -c %s $CK)" -gt 92000000000 ]; do sleep 30; done
s1=$(stat -c %Y $CK); sleep 120; [ "$(stat -c %Y $CK)" = "$s1" ] || { say "ckpt still changing - abort, nothing stopped"; exit 1; }
ok=1; for c in $NEWC; do [ -f $R/$c/CHUNK.json ] && [ -f $R/$c/QA_PASS ] && ls $R/$c/part-*.u16 > /dev/null 2>&1 || { say "precheck: $c missing or not passed"; ok=0; }; done
[ "$(sha256sum /opt/uh/mix_30500/MIX_30500.txt | cut -c1-16)" = 8020603a88494c41 ] || { say "precheck: mix sha mismatch"; ok=0; }
[ $ok = 1 ] || { say "SWITCH_SKIPPED: training continues on the old mix"; exit 0; }
say "checkpoint ready; last step: $(grep step_audit /opt/uh/r29500_run_e/log.jsonl | tail -1 | grep -o '"step": [0-9]*')"
kill $TR; for i in $(seq 60); do kill -0 $TR 2>/dev/null || break; sleep 5; done
kill -0 $TR 2>/dev/null && { kill -9 $TR; sleep 10; }
for p in $FL $SH; do kill $p 2>/dev/null; done
for i in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
echo "$(date -u +%FT%TZ) killed by PID: trainer $TR $FL $SH (mix switch at $STEP)" >> /opt/uh/ACTIONS.log
say "stopped trainer; GPU apps: '$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')'"
SRC_CK=$CK setsid nohup bash /opt/uh/run_uh_f.sh > /opt/uh/run_uh_f.out 2>&1 < /dev/null &
sleep 30; OUT=/opt/uh/r${STEP}_run_f
setsid nohup bash /opt/uh/uh_ckpt_offload.sh $OUT > /dev/null 2>&1 < /dev/null &
setsid nohup bash /opt/uh/uh_export_watch.sh $OUT > /dev/null 2>&1 < /dev/null &
say "launched run_uh_f.sh from $STEP -> $OUT; watchers on $OUT"
for i in $(seq 80); do
  sleep 30
  l=$(grep step_audit $OUT/log.jsonl 2>/dev/null | tail -1)
  st=$(echo "$l" | grep -o '"step": [0-9]*' | grep -o '[0-9]*'); lo=$(echo "$l" | grep -o '"loss_full": [0-9.]*' | grep -o '[0-9.]*$')
  if [ -n "$st" ] && [ "$st" -gt $STEP ] && python3 -c "import sys; v = float('$lo'); sys.exit(0 if v == v and v < 2.3 else 1)" 2>/dev/null; then
    say "SWITCH_DONE: step $st loss $lo on the new mix"; exit 0; fi
done
say "no healthy step within 40 min - FALLBACK to the old mix"
P=$(pgrep -f "^/opt/te-venv/bin/python /opt/uh/kl_entry.py --out $OUT " | head -1); [ -n "$P" ] && kill $P && echo "$(date -u +%FT%TZ) killed by PID: $P (new-mix run, fallback)" >> /opt/uh/ACTIONS.log
for i in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
SRC_CK=$CK setsid nohup bash /opt/uh/run_uh_e.sh > /opt/uh/run_uh_e_fb.out 2>&1 < /dev/null &
sleep 30; setsid nohup bash /opt/uh/uh_ckpt_offload.sh /opt/uh/r${STEP}_run_e > /dev/null 2>&1 < /dev/null &
setsid nohup bash /opt/uh/uh_export_watch.sh /opt/uh/r${STEP}_run_e > /dev/null 2>&1 < /dev/null &
say "FALLBACK launched run_uh_e.sh from $STEP -> /opt/uh/r${STEP}_run_e"
