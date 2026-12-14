#!/bin/bash
# merge_30000.sh (A40; 2026-12-14 ~10:50 Dubai): merges after step 30000 with the standing ramp rule.
# (1) avg21000_to_30000 = uniform 19-point = 18/19 x avg21000_to_29500 + 1/19 x 30000 (base for later merges; core eval only)
# (2) ramp21000_to_30000: old points 1, newest five 2..6 -> 28000 gets 1 (its single file was deleted 12-14 for space), 28500 -> 3,
#     29000 -> 4, 29500 -> 5, 30000 -> 6 (sum 33) = avg19 x 19/33 + 28500 x 2/33 + 29000 x 3/33 + 29500 x 4/33 + 30000 x 5/33; full eval.
# Space: avg21000_to_29500 is deleted once avg19 exists (superseded base; standing rule; logged by a40_clean.sh);
# ramp21000_to_29500 (current best) is kept until ramp30000 is evaluated.
D=/opt/flag_eval; PY=/opt/omni-tide-20261102/.venv/bin/python; S=$D/ckpt/step_00; A=$D/ckpt_avg; L=$D/results/merge_30000.log
echo "$(date -u +%T) building avg19" >> $L
nice -n 19 $PY $D/avg_weighted.py $A/avg21000_to_30000.pt $A/avg21000_to_29500.pt:0.9473684211 ${S}30000.pt:0.0526315789 >> $L 2>&1 || { echo BUILD1_FAILED >> $L; exit 1; }
bash /opt/tmp/a40_clean.sh $A/avg21000_to_29500.pt >> $L 2>&1
echo "$(date -u +%T) building ramp30000" >> $L
nice -n 19 $PY $D/avg_weighted.py $A/ramp21000_to_30000.pt $A/avg21000_to_30000.pt:0.5757575758 ${S}28500.pt:0.0606060606 ${S}29000.pt:0.0909090909 ${S}29500.pt:0.1212121212 ${S}30000.pt:0.1515151515 >> $L 2>&1 || { echo BUILD2_FAILED >> $L; exit 1; }
df -h /opt | tail -1 >> $L
echo "$(date -u +%T) eval ramp" >> $L
( CKPT=$A/ramp21000_to_30000.pt bash $D/run_step_eval.sh ramp21000_to_30000 >> $L 2>&1; echo "$(date -u +%T) RAMP_EVAL_DONE" >> $L ) &
sleep 120
CKPT=$A/avg21000_to_30000.pt EVAL_EXTRA=0 bash $D/run_step_eval.sh avg21000_to_30000 >> $L 2>&1; echo "$(date -u +%T) AVG19_EVAL_DONE" >> $L
wait
