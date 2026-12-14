#!/bin/bash
# merge_30500.sh (A40; 2026-12-14): recency-weighted average after step 30500 with the standing rule (older checkpoints 1, newest five 2..6):
# 21000..28000 -> 1 each (15), 28500 -> 2, 29000 -> 3, 29500 -> 4, 30000 -> 5, 30500 -> 6 (sum 35)
# = avg21000_to_30000 (uniform 19) x 19/35 + 28500 x 1/35 + 29000 x 2/35 + 29500 x 3/35 + 30000 x 4/35 + 30500 x 6/35 (identical weights,
# no 20-point base file needed now: A40 /opt has 58 GB free). ramp21000_to_29500 (superseded by ramp21000_to_30000) is deleted first
# (standing rule: A40 low on space -> delete superseded checkpoints; logged). Full eval of the result.
D=/opt/flag_eval; PY=/opt/omni-tide-20261102/.venv/bin/python; S=$D/ckpt/step_00; A=$D/ckpt_avg; L=$D/results/merge_30500.log
bash /opt/tmp/a40_clean.sh $A/ramp21000_to_29500.pt >> $L 2>&1
echo "$(date -u +%T) building ramp30500" >> $L
nice -n 19 $PY $D/avg_weighted.py $A/ramp21000_to_30500.pt $A/avg21000_to_30000.pt:0.5428571429 ${S}28500.pt:0.0285714286 ${S}29000.pt:0.0571428571 ${S}29500.pt:0.0857142857 ${S}30000.pt:0.1142857143 ${S}30500.pt:0.1714285714 >> $L 2>&1 || { echo BUILD_FAILED >> $L; exit 1; }
df -h /opt | tail -1 >> $L
echo "$(date -u +%T) eval ramp30500" >> $L
CKPT=$A/ramp21000_to_30500.pt bash $D/run_step_eval.sh ramp21000_to_30500 >> $L 2>&1; echo "$(date -u +%T) RAMP_EVAL_DONE" >> $L
