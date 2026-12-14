#!/bin/bash
# fix_size_30500.sh (uh; 2026-12-14 ~11:12 Dubai): the 30500 switch never fired - it waits for checkpoint size 92028597429, but the
# r29500_run_e checkpoints are 92028597621 bytes (the size depends on the stored mix string). Size checks become "> 92 GB" (the switch
# still waits until the file is unchanged for 120 s). sed -i writes a new file, so the running run_uh_e.sh keeps reading its old copy.
set -u; A=/opt/uh/ACTIONS.log
for f in /opt/uh/run_uh_e.sh /opt/uh/run_uh_f.sh; do
  cp $f $f.bak_size_20261214
  sed -i 's#\[ "$(stat -c %s $SRC_CK)" = 92028597429 \]#[ "$(stat -c %s $SRC_CK)" -gt 92000000000 ]#' $f
  grep -q '"$(stat -c %s $SRC_CK)" -gt 92000000000' $f && bash -n $f && echo "fixed $f" || { echo "FIX FAILED $f"; exit 1; }
done
S=/opt/uh/mix_30500/switch_at_30500.sh; P=711000
cmd=$(tr "\0" " " < /proc/$P/cmdline 2>/dev/null)
[ "$cmd" = "bash /opt/uh/mix_30500/switch_at_30500.sh " ] || { echo "switch pid $P not as expected: '$cmd'"; exit 1; }
kill $P && echo "$(date -u +%FT%TZ) killed by PID $P (switch_at_30500.sh stuck on checkpoint size 92028597429; real size 92028597621) - relaunched with a size > 92 GB check" >> $A
cp $S $S.bak_size_20261214
sed -i 's#until \[ -f $CK \] && \[ "$(stat -c %s $CK)" = 92028597429 \]; do sleep 30; done#until [ -f $CK ] \&\& [ "$(stat -c %s $CK)" -gt 92000000000 ]; do sleep 30; done#' $S
grep -q '"$(stat -c %s $CK)" -gt 92000000000 ]; do sleep 30; done' $S && bash -n $S || { echo "switch FIX FAILED"; exit 1; }
echo "$(date -u +%FT%TZ) size check fixed; relaunching (checkpoint step_0030500.pt is $(stat -c %s /opt/uh/r29500_run_e/step_0030500.pt) bytes)" >> /opt/uh/mix_30500/switch.log
setsid nohup bash $S > /dev/null 2>&1 < /dev/null &
echo "$(date -u +%FT%TZ) relaunched switch_at_30500.sh pid $!" >> $A
sleep 5; tail -3 /opt/uh/mix_30500/switch.log
