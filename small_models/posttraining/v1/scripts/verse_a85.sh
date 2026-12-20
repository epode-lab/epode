#!/bin/bash
# verse_a85.sh: redo the Verse interpolation (DPO-2 model with the base, 0.85) that failed on a key-name check in interp.py,
# evaluate it fully and let it compete with the current best.
source /opt/posttrain_v1/env.sh; cd /opt/posttrain_v1
export CUDA_MPS_PIPE_DIRECTORY=/opt/tmp/mps CUDA_MPS_LOG_DIRECTORY=/opt/tmp/mps_log PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=pipeline.log; say(){ echo "$(date -u +%FT%TZ) [verse a85] $*" >> $L; }
rm -rf runs/5verse_dpo2i_a85 evals/verse_dpo2_a85 evals/chat_verse_dpo2_a85.*
$PY code/interp.py weights/Verse-1B-Base runs/5verse_dpo2/final runs/5verse_dpo2i 0.85 > logs/interp2_verse.log 2>&1 || { say "interp failed again"; exit 1; }
$PY code/chat_eval.py /opt/posttrain_v1/runs/5verse_dpo2i_a85 evals/chat_verse_dpo2_a85.json > evals/chat_verse_dpo2_a85.log 2>&1; bash code/eval_suite.sh /opt/posttrain_v1/runs/5verse_dpo2i_a85 verse_dpo2_a85
read CUR CDIR < best/verse/WHICH.txt
B=$($PY code/select_best.py verse_dpo2_a85 $CUR --ref verse_instruct_released 2>> logs/select_verse_extra.log | tail -1)
say "a85 vs $CUR: $B ($(grep "^verse_dpo2_a85 " logs/select_verse_extra.log | tail -1 | cut -c1-240))"
[ "$B" = verse_dpo2_a85 ] && { rsync -a runs/5verse_dpo2i_a85/ best/verse/ && echo "verse_dpo2_a85 runs/5verse_dpo2i_a85" > best/verse/WHICH.txt; }
