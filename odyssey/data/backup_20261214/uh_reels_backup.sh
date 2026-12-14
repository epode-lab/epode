#!/bin/bash
# uh_reels_backup.sh (uh; 2026-12-14 ~12:35 Dubai): the 36 training chunks whose /workspace copy is stale or missing (compacted / pclean-
# rewritten since 11-30, or never copied) -> /workspace/odyssey_reels_c20261210/<chunk>/ as plain files (no compression: no CPU on the
# trainer host), plus fmt_v4_1, heldout_v1 and tok. One rsync at a time, nice 19 / ionice idle, --bwlimit; pauses while the checkpoint
# offload is copying (at most 2 writers on the volume) and while the volume probe is slow. Throttle: if the trainer's step time rises
# above 43.5 s (normal 41.0) the bandwidth limit is halved (floor 40 MB/s); verification = same file list and sizes on both sides.
set -u; L=/opt/uh/reels_backup_20261214.log; W=/workspace/odyssey_reels_c20261210; R=/opt/fd1t/reels_s1_c20261210
say(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
probe(){ local s=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null || return 1; [ $(( ($(date +%s%N)-s)/1000000 )) -le 5000 ]; }
steptime(){ grep -a step_audit $(ls -td /opt/uh/r*_run_*/ | head -1)log.jsonl 2>/dev/null | tail -11 | python3 -c "
import sys,json; t=[json.loads(l)['time'] for l in sys.stdin]; print(round((t[-1]-t[0])/(len(t)-1),1) if len(t)>2 else 41.0)"; }
BW=150000
waitok(){ while pgrep -f "rsync -r --size-only --no-perms --no-owner --no-group --inplace /opt/uh/r" > /dev/null; do say "checkpoint offload running - pause"; sleep 120; done
  until probe; do say "volume slow - wait"; sleep 120; done
  st=$(steptime); if python3 -c "import sys; sys.exit(0 if $st > 43.5 else 1)"; then BW=$(( BW / 2 )); [ $BW -lt 40000 ] && BW=40000; say "step time $st s - bwlimit $BW KB/s"; fi; }
mkdir -p $W
say "start: $(wc -l < /opt/uh/mix_next/uh_backup_list.txt) chunks + fmt_v4_1 + heldout_v1 + tok"
while read c; do
  [ -d $R/$c ] || { say "$c missing on uh"; continue; }
  waitok
  nice -n 19 ionice -c3 rsync -r --size-only --no-perms --no-owner --no-group --inplace --bwlimit=$BW $R/$c $W/ >> $L 2>&1
  a=$(cd $R/$c && find . -type f -printf "%p %s\n" | sort | md5sum | cut -c1-12); b=$(cd $W/$c && find . -type f -printf "%p %s\n" | sort | md5sum | cut -c1-12)
  [ "$a" = "$b" ] && say "$c OK ($(du -sh $R/$c | cut -f1)) step time $(steptime) s" || say "$c LIST/SIZE MISMATCH $a $b"
done < /opt/uh/mix_next/uh_backup_list.txt
for s in /opt/fd1t/fmt_v4_1 /opt/fd1t/reels_s1/heldout_v1 /opt/fd1t/tok; do waitok; nice -n 19 ionice -c3 rsync -r --size-only --no-perms --no-owner --no-group --inplace --bwlimit=$BW $s $W/ >> $L 2>&1 && say "$(basename $s) OK"; done
say "REELS_BACKUP_DONE"
