#!/bin/bash
# run_uh.sh gate|run (pod uhar30bqmssza1 1x B300): continue Odyssey from step 20340 on the
# single-card lossless 4M stack). = kl_pod_20261206/run_kl.sh (the single-card run that passed its gate vs the dual flagship at 16651..16660)
# with only these changes, to match the j4x run (2x B300, 20000 -> 20340):
#   mix = /opt/j4x/mix_v5.txt (sha16 bb01371c07911594, the j4x mix since step 20000) on the cleaned reels (rebuilt from sidecars)
#   gate: start from the j4x step-20000 pair checkpoint converted to single, steps 20001..20010, --no-save; compared with the j4x
#         log.jsonl (data sha per step must be equal, loss within 2e-4)
#   run : start from the j4x step-20340 pair checkpoint converted to single, --save-every 500, validation every 250
# Every other env var and hyper-parameter is run_kl.sh's (= the flagship's: D2 router rule, fmt v4.1 1 in 250, lr 4e-4, warmup 2000,
# seed 20261130, decay 35763, steps 238419, stop 202656, 1024 rows/step as micro 16 x 64).
# 2026-12-10 run_uh_c.sh = run_uh.sh "run" with two changes:
#   reels = /opt/fd1t/reels_s1_c20261210 (hard-link copy of reels_s1 with the 126 placeholder-cleaned Chinese parts; same files, sizes,
#           CHUNK.json, so rows / document boundaries / data order / resume position are unchanged); validation stays on reels_s1/heldout_v1
#   start = SRC_CK (default /opt/uh/r20340_run/step_0022000.pt), out = /opt/uh/r${S0}_run_c
# Everything else (mix bb01371c, fmt v4.1, D2 router rule, lr schedule, seed, save every 500, val every 250) is unchanged.
# 2026-12-13 21:25 Dubai run_uh_e.sh = run_uh_d.sh for step 29500: mix /opt/uh/mix_29500/MIX_29500.txt (sha16 d416c2ab00e731ed; the 29000 mix without swcode2, kelm as kelm2), out r29500_run_e
# 2026-12-14 Dubai run_uh_f.sh = run_uh_e.sh for step 30500: mix /opt/uh/mix_30500/MIX_30500.txt (sha16 8020603a88494c41; FineWiki en/zh, wiki 0.8, zh_ref 0.3, ref_long 1.2, math_syn 7, math_web 8, small pools capped), out r30500_run_f
#   mix  = /opt/uh/mix_29000/MIX_29000.txt (sha16 18a5c663e81b7923: + swcode2 3%, fwet 0.8%, howto 0.6%, uspto 0.2%, kelm 0.1%, mcq10 0.15%,
#          rshort 0.1%, boolqt 0.005%; wiki 2.0%; code / code_src -1.5 points each; nemohq the rest); new chunks gated on the A40
#   start = SRC_CK (default /opt/uh/r22500_run_c/step_0029500.pt), out = /opt/uh/r${S0}_run_d
# Everything else (reels root, fmt v4.1, D2 router rule, lr schedule, seed, save every 500, val every 250) is unchanged.
set -euo pipefail
MODE=run; TAG=_f
SRC_CK=${SRC_CK:-/opt/uh/r29500_run_e/step_0030500.pt}; S0=$(basename $SRC_CK .pt | sed 's/step_00*//')
R=/opt/fd1t/reels_s1_c20261210
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv \
  VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv TRITON_CACHE_DIR=/opt/cache/triton TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/ds
K=/opt/uh; EXT_ROOT=/opt/extreme_1gpu_20261203; D_CO=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner
OUT=$K/r${S0}_$MODE$TAG; LOG=$K/r${S0}_$MODE$TAG.log
[ -e $OUT ] && { echo "OUT $OUT exists"; exit 2; }
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy"; exit 98; }
[ "$(stat -c %s $SRC_CK)" -gt 92000000000 ] || { echo "bad start ckpt size"; exit 1; }
mkdir -p $OUT; ln -s $SRC_CK $OUT/$(basename $SRC_CK)
MIXF=/opt/uh/mix_30500/MIX_30500.txt; [ "$(sha256sum $MIXF | cut -c1-16)" = 8020603a88494c41 ] || { echo "mix sha mismatch"; exit 1; }
MIX=$(tr -d '\n' < $MIXF)
for c in $(echo "$MIX" | tr ',' '\n' | cut -d= -f1); do [ -f $R/$c/CHUNK.json ] || { echo "missing chunk $c"; exit 1; }; done
[ -f /opt/fd1t/reels_s1/heldout_v1/HELDOUT_V1_REPORT.json ] || { echo "missing heldout_v1"; exit 1; }   # heldout_v1 = jsonl files + report, no CHUNK.json
[ "$(sha256sum /opt/fd1t/fmt_v4_1/rows.u16 | cut -c1-16)" = 5202ef44645ea8fd ] || { echo "fmt rows sha mismatch"; exit 1; }
source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
source /opt/pretrain_next/deps/dg_env.sh
export LD_LIBRARY_PATH=/opt/pretrain_next/deps/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export FA_CLC=1 KF_TE_SKIP_LAST=0 EPIC_QUACK_TILE=1cta_128x256
unset KF_TE_SPEC KF_MICRO KF_MICRO_SCHEDULE EXTREME_TE_SPEC
W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
export PYTHONPATH="$EXT_ROOT/code:$D_CO:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:/opt/pretrain_next/epic15a19_20261129/code:${PYTHONPATH:-}:/opt/pretrain_next/deps/te_overlay"
export TORCHINDUCTOR_CACHE_DIR=$EXT_ROOT/cache/inductor_te TRITON_CACHE_DIR=$EXT_ROOT/cache/triton_te
export CUDA_VISIBLE_DEVICES=0 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KF_CPU_AFFINITY=1 KF_CPU_SETS="0-63"
export KF_ASYNC_CHECKPOINT=0 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
export KF_TE=1 KF_DG_WGRAD=1 KF_TE_FUSE_WGRAD=1 KF_SKIP_FOREIGN_MICROS=0 KF_PIN_DATA=1
export MAX_JOBS=8 TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EPIC_STRICT=0
export EPIC_HEALTH_EVERY=0 KF_STEP_AUDIT=1 KF_LOG_EVERY=10 KF_GUARD=5
export EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768 EPIC_MICRO_PLAN=plain
export KF_FP8_GMM_TUNING_MAP= KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT=
export EPIC15A19_C_TILEMAP=$EXT_ROOT/configs/SELECTED_MAP_C_1GPU.json
export DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=0 FA_DISABLE_2CTA=1
export EXTREME_MOE_V2=1 EXTREME_FUSE_ADD2=1 EXTREME_QK_V2=1 EXTREME_RLIN_V2=1 EXTREME_UNMASKED_SWIGLU=1 EXTREME_DIRECT_QUACK=1 EXTREME_FAST_GNORM=1
export EXTREME_GC_AT_STEP=2 EXTREME_LAZY_PIN=1 EXTREME_FAST_MASKS=1 EXTREME_FAST_DATA=0
export EXTREME_OFFLOAD_MOM=1 EXTREME_OFFLOAD_MOM_COUNT=-1 EXTREME_OFFLOAD_3D_MASTERS=16
export EXTREME_MXFP8_HEAD=0 EXTREME_MUFU_CE=0 EXTREME_FP8_WGRAD=0 EXTREME_FUSE_QGKV=0
export EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR=$OUT/quack_counts; mkdir -p $EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR
export KF_ROUTER_BIAS_MODE=prop KF_ROUTER_BIAS_PROP_LR=1e-3 KF_ROUTER_LR_MULT=0.3
export RBIAS_PRELOAD=$OUT/$(basename $SRC_CK) RBIAS_TRAINER=$D_CO/train_owner_generic_rbias2.py
export RBIAS_TRAINER_SHA=31b2e4f4e4ea523e0f3016837e68adf4c5f0c4e591aec9a5bef28071c07403e9
export FMT_ROWS=/opt/fd1t/fmt_v4_1/rows.u16 FMT_EVERY=250
if [ $MODE = gate ]; then STOP=20010; SAVEARG=--no-save; export KF_VAL_EVERY=0 KF_STRICT_VAL=0
else STOP=202656; SAVEARG="--save-every 500"
  export KF_VAL_EVERY=250 KF_STRICT_VAL=1 KF_VAL_DIR=/opt/fd1t/reels_s1/heldout_v1 KF_VAL_DOCS=150 KF_VAL_TOK=/opt/fd1t/tok/bpe65536_r1.json; fi
[ -n "${OVERRIDES:-}" ] && eval "export $OVERRIDES"   # e.g. OVERRIDES="EXTREME_OFFLOAD_3D_MASTERS=12 KF_CE_CHUNK=65536"
cd /opt/keyframe-v12-20261106
echo "$(date -u +%FT%TZ) start $MODE stop=$STOP" > $LOG
flock /opt/pretrain_next/.gpu_lock /opt/te-venv/bin/python $K/kl_entry.py --out $OUT --reels $R --mix "$MIX" \
  --cfg $EXT_ROOT/configs/full_C_d3072_L26_e80x768k2.json --steps 238419 --stop-step $STOP --micro 16 --accum 64 --lr 4e-4 --emb-lr 3e-4 \
  --router-bias-lr 3e-3 --warmup 2000 --seed 20261130 --decay-steps 35763 --share-gpu --resume $SAVEARG >> $LOG 2>&1
echo "$(date -u +%FT%TZ) rc=$? RUN_DONE $MODE" >> $LOG
