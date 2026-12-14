#!/bin/bash
# uh_small_backup_20261214.sh (uh): after uh_reels_backup.sh is done, copy the uh scripts, mix folders and training logs (no checkpoints)
# to /workspace/odyssey_reels_c20261210/uh_scripts_logs_20261214.tar.zst (tar | zstd -3 -T2, nice 19), md5 read-back.
set -u; L=/opt/uh/reels_backup_20261214.log; W=/workspace/odyssey_reels_c20261210; say(){ echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
until grep -q REELS_BACKUP_DONE $L; do sleep 120; done
cd /opt; a=$(nice -n 19 tar cf - --exclude='*.pt' --exclude='*.pt.*' --exclude='uh/r*_run*/quack_counts' uh | nice -n 19 zstd -q -3 -T2 | tee $W/uh_scripts_logs_20261214.tar.zst | md5sum | cut -c1-32)
b=$(ionice -c3 md5sum < $W/uh_scripts_logs_20261214.tar.zst | cut -c1-32)
[ "$a" = "$b" ] && say "uh scripts/logs OK $(stat -c %s $W/uh_scripts_logs_20261214.tar.zst) bytes md5 $a" || say "uh scripts/logs MD5 MISMATCH"
say "UH_SMALL_DONE"
