#!/bin/bash
# backup_newdata_20261214.sh (A40): back up the reels chunks added after the 12-10 clean build (and the build code) to the network volume.
# One writer, one chunk at a time: tar | zstd -3 -T4 streamed to /workspace/odyssey_newdata_20261214/<chunk>.tar.zst while the stream's md5 is
# taken; then the file is read back (ionice idle) and its md5 must match. Health probe before each chunk (head of AGENTS.md < 5 s, else wait).
# Book chunks ibooks_c002..c008 are added once ibooks_gate3.sh logs IBOOKS_FULL_DONE. Institutional Books: private backup only, no redistribution.
set -u; cd /opt/fd1t/reels_s1; W=/workspace/odyssey_newdata_20261214; L=/opt/fd1t/logs/backup_newdata_20261214.log
say(){ echo "$(date -u +%T) $*" | tee -a $L; }; mkdir -p $W
probe(){ for i in $(seq 30); do s=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null && [ $(( ($(date +%s%N) - s) / 1000000 )) -lt 5000 ] && return 0; say "volume slow, waiting"; sleep 60; done; return 1; }
one(){ c=$1; [ -d $c ] || { say "$c missing"; return; }; grep -q "^$c	" $W/MANIFEST.tsv 2>/dev/null && { say "$c already backed up"; return; }
  probe || { say "volume unhealthy - stop"; exit 1; }
  a=$(tar cf - $c | zstd -q -3 -T4 | tee $W/$c.tar.zst | md5sum | cut -c1-32)
  b=$(ionice -c3 nice -n 19 md5sum < $W/$c.tar.zst | cut -c1-32); sz=$(stat -c %s $W/$c.tar.zst)
  tok=$(python3 -c "import json;print(json.load(open('$c/CHUNK.json'))['stats']['tokens'])" 2>/dev/null)
  [ "$a" = "$b" ] && { printf "%s\t%s\t%s\t%s\t%s\n" $c $sz $a "$tok" "$(date -u +%FT%TZ)" >> $W/MANIFEST.tsv; say "$c OK $sz bytes md5 $a"; } || say "$c MD5 MISMATCH $a $b"; }
say "start"
for c in boolqt_c000 fwet_c000 howto_c000 kelm2_c000 mcq10_c000 rshort_c000 uspto_c000 ccnews_c000 fwiki_c000 fwiki_c001 fwiki_c002 fwiki_c003 fwshort_c000 fwzh_c000 fwzhmisc_c000 zhrefs_c000 ibooks_c000 ibooks_c001; do one $c; done
probe && { tar cf - -C /opt/fd1t code --exclude='*.pyc' --exclude='__pycache__' | zstd -q -3 -T4 > $W/fd1t_code_20261214.tar.zst; tar cf - -C /opt/fd1t/raw ibooks/idx_b1_s0.txt $(cd /opt/fd1t/raw && ls ibooks/idx_*.txt) | zstd -q > $W/ibooks_file_index.tar.zst; say "code + book file index saved"; }
until grep -q IBOOKS_FULL_DONE /opt/fd1t/logs/ibooks_full.log; do sleep 120; done
for n in 2 3 4 5 6 7 8; do [ -f /opt/fd1t/fix_blockers/qa/ibooks_c00$n.pass ] && one ibooks_c00$n; done
say "BACKUP_DONE $(wc -l < $W/MANIFEST.tsv) chunks"
