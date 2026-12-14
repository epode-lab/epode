#!/bin/bash
# a40_more_backup_20261214.sh (A40): the rest of the A40 /opt that is worth keeping, after a40_eval_backup_20261214.sh is done and once
# ramp21000_to_30500 is built. Waits while backup_newdata_20261214.sh is writing a book chunk (at most 2 writers with the uh backup).
# Weights: rsync + md5 read-back; folders: tar | zstd -3 -T4 with md5 read-back. Destination /workspace/odyssey_eval_20261214/.
# Not copied (re-downloadable or rebuildable): hf_home caches, /opt/cache, /opt/tmp, milob_ab (already on the volume), raw/ibooks (rebuilt
# from the Hub with the saved file index), staging (in progress).
set -u; W=/workspace/odyssey_eval_20261214; L=/opt/fd1t/logs/a40_more_backup_20261214.log; say(){ echo "$(date -u +%T) $*" | tee -a $L; }
probe(){ for i in $(seq 30); do s=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null && [ $(( ($(date +%s%N) - s) / 1000000 )) -lt 5000 ] && return 0; sleep 60; done; return 1; }
gate(){ while pgrep -f "tar cf - ibooks_c" > /dev/null; do sleep 60; done; probe || { say "volume unhealthy - stop"; exit 1; }; }
until grep -q EVAL_BACKUP_DONE /opt/fd1t/logs/a40_eval_backup_20261214.log 2>/dev/null; do sleep 60; done
say "start"
wt(){ f=$1; gate; a=$(md5sum < $f | cut -c1-32); nice -n 19 ionice -c3 rsync -r --size-only --no-perms --no-owner --no-group --inplace $f $W/
  b=$(ionice -c3 md5sum < $W/$(basename $f) | cut -c1-32)
  [ "$a" = "$b" ] && { printf "%s\t%s\t%s\n" $(basename $f) $(stat -c %s $f) $a >> $W/MANIFEST.tsv; say "$(basename $f) OK md5 $a"; } || say "$(basename $f) MD5 MISMATCH"; }
tz(){ name=$1; shift; gate; a=$(nice -n 19 tar cf - "$@" | zstd -q -3 -T4 | tee $W/$name.tar.zst | md5sum | cut -c1-32)
  b=$(ionice -c3 md5sum < $W/$name.tar.zst | cut -c1-32)
  [ "$a" = "$b" ] && { printf "%s\t%s\t%s\n" $name.tar.zst $(stat -c %s $W/$name.tar.zst) $a >> $W/MANIFEST.tsv; say "$name OK md5 $a"; } || say "$name MD5 MISMATCH"; }
wt /opt/flag_eval/ckpt/saga_x24q.f16.pt
cd /opt
tz fd1t_state_20261214 fd1t/fix_blockers fd1t/decon fd1t/dedup_para fd1t/norm fd1t/audit_fw_20261214 fd1t/logs fd1t/tok fd1t/raw/ccnews fd1t/raw/dclm_hq2 fd1t/DELETION_LOG.txt fd1t/ACTIONS.log
tz data_hunt_20261214 howto_v1 reason_v1 kdata_audit kpack_v1 dl_new
tz rrl_20261214 rrl
tz hf_eval_20261214 hf_eval
tz eval_setup_20261214 eval_setup
tz env_omni_tide_20261214 omni-tide-20261102
tz env_fd1t_venv_20261214 fd1t/venv
until grep -q "eval ramp30500" /opt/flag_eval/results/merge_30500.log 2>/dev/null; do sleep 60; done
wt /opt/flag_eval/ckpt_avg/ramp21000_to_30500.pt
say "MORE_BACKUP_DONE"
