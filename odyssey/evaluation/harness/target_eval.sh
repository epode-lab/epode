#!/bin/bash
# target_eval.sh CKPT TAG [CFG] (A40; targeted evals for the known weak spots, on the optimised eval path).
# Weak spots (12-14 Saga comparison + output review): everyday commonsense (HellaSwag), yes/no reading (BoolQ), narrative (LAMBADA),
# English fact QA (TriviaQA, NQ), maths (GSM8K CoT), repetition / stopping (stop_rep_test), plus the 14-prompt output showcase.
# Path: fast_env.sh = official BF16 weights, fused np2 kernels + FastLL (validated 12-13: MMLU 48.70 -> 48.80, avg8 68.46 -> 68.45 vs all-off,
# greedy 100 % identical); no deployment quantisation (official evals stay BF16). GPUs 0/2/3/4 only (never 1), gpu_lock, waits while
# run_step_eval.sh runs. Results: results/target/TAG/{units/*.json, stop_rep.json, showcase.md, SUMMARY.txt}.
set -u; C=$1; TAG=$2; D=/opt/flag_eval; CFG=${3:-$D/full_C.json}; O=$D/results/target/$TAG; mkdir -p $O/units $O/claim; L=$O/run.log
source $D/fast_env.sh; export HF_ALLOW_CODE_EVAL=1; PY=/opt/omni-tide-20261102/.venv/bin/python
say(){ echo "$(date -u +%T) $*" >> $L; }
UNITS="hs0|hellaswag|0|auto|64
zs7|arc_easy,arc_challenge,piqa,winogrande,boolq,openbookqa,sciq|0|auto|64
lamb0|lambada_openai|0|auto|64
tqa5|triviaqa|5|64|0
nq5|nq_open|5|64|0
gsm8|gsm8k_cot|8|64|0
_stop_rep|-|-|-|-
_showcase|-|-|-|-"
claim(){ while :; do
    if ! ps -eo args | grep -q "^bash /opt/flag_eval/run_step_eval.sh"; then
      for g in 0 2 3 4; do [ $(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1024 ] && mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done
    fi; sleep 20; done; }
worker(){ local g; g=$(claim); say "worker GPU $g"
  echo "$UNITS" | while IFS='|' read -r n t f b m; do
    mkdir $O/claim/$n 2>/dev/null || continue; t0=$(date +%s)
    case $n in
      _stop_rep) CUDA_VISIBLE_DEVICES=$g $PY $D/stop_rep_test.py $C $O/stop_rep.json > $O/stop_rep.log 2>&1 ;;
      _showcase) CUDA_VISIBLE_DEVICES=$g $PY $D/gen_examples_lang.py $C $O/showcase.md $CFG > $O/showcase.log 2>&1 ;;
      *) FE_MAXBS=$m CUDA_VISIBLE_DEVICES=$g nice -n 5 $PY $D/flag_eval.py $C $CFG $O/units/$n.json $t $f $b > $O/units/$n.log 2>&1 ;;
    esac
    say "$n rc=$? $(( $(date +%s) - t0 )) s GPU $g"
  done; rmdir $D/gpu_lock/$g; say "worker GPU $g done"; }
say "start $C ($CFG)"; for i in 1 2 3; do worker & sleep 30; done; wait
python3 - $O > $O/SUMMARY.txt <<'PY'
import json, glob, os, sys
O = sys.argv[1]
for f in sorted(glob.glob(f"{O}/units/*.json")):
    try: r = json.load(open(f)).get("results", json.load(open(f)))
    except Exception as e: print(os.path.basename(f), "ERR", e); continue
    for task, v in r.items():
        if isinstance(v, dict):
            ms = {k.split(",")[0]: round(100 * x, 2) for k, x in v.items() if isinstance(x, (int, float)) and "stderr" not in k and k.split(",")[0] in ("acc", "acc_norm", "exact_match", "em")}
            if ms: print(f"{task:22s} {ms}")
if os.path.exists(f"{O}/stop_rep.json"): print("stop_rep", json.dumps(json.load(open(f"{O}/stop_rep.json")))[:400])
PY
say "TARGET_DONE"; cat $O/SUMMARY.txt >> $L
