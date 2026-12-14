#!/bin/bash
# a40_eval_backup_20261214.sh (A40): after backup_newdata_20261214.sh has written its chunks and is only waiting for the book chunks (so at
# most 2 writers on the volume with the uh training-data backup), copy the best averaged weights (ramp21000_to_30000, avg21000_to_30000 =
# base for later merges) and the whole eval folder without checkpoints (results, code, eval sets, proxy outputs) to
# /workspace/odyssey_eval_20261214/. Weights: rsync + size check + md5 read-back; folder: tar | zstd -3 -T4 with md5 read-back.
set -u; W=/workspace/odyssey_eval_20261214; L=/opt/fd1t/logs/a40_eval_backup_20261214.log; say(){ echo "$(date -u +%T) $*" | tee -a $L; }
probe(){ for i in $(seq 30); do s=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null && [ $(( ($(date +%s%N) - s) / 1000000 )) -lt 5000 ] && return 0; sleep 60; done; return 1; }
until grep -q "code + book file index saved" /opt/fd1t/logs/backup_newdata_20261214.log; do sleep 60; done
mkdir -p $W; say "start"
for f in ramp21000_to_30000.pt avg21000_to_30000.pt; do
  probe || { say "volume unhealthy"; exit 1; }
  a=$(md5sum < /opt/flag_eval/ckpt_avg/$f | cut -c1-32)
  nice -n 19 ionice -c3 rsync -r --size-only --no-perms --no-owner --no-group --inplace /opt/flag_eval/ckpt_avg/$f $W/
  b=$(ionice -c3 md5sum < $W/$f | cut -c1-32)
  [ "$a" = "$b" ] && { echo "$f	$(stat -c %s $W/$f)	$a" >> $W/MANIFEST.tsv; say "$f OK md5 $a"; } || say "$f MD5 MISMATCH $a $b"
done
probe && { a=$(tar cf - -C /opt flag_eval --exclude=flag_eval/ckpt --exclude=flag_eval/ckpt_avg --exclude='*.pyc' | zstd -q -3 -T4 | tee $W/flag_eval_no_ckpt_20261214.tar.zst | md5sum | cut -c1-32)
  b=$(ionice -c3 md5sum < $W/flag_eval_no_ckpt_20261214.tar.zst | cut -c1-32)
  [ "$a" = "$b" ] && { echo "flag_eval_no_ckpt_20261214.tar.zst	$(stat -c %s $W/flag_eval_no_ckpt_20261214.tar.zst)	$a" >> $W/MANIFEST.tsv; say "flag_eval folder OK md5 $a"; } || say "flag_eval MD5 MISMATCH"; }
say "EVAL_BACKUP_DONE"
