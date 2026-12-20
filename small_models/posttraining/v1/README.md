# Post-training v1 (Note 0.5B, Verse 1B, Canto 3.3B)

A second post-training pipeline for the three small Epode models. Results: [`docs/POSTTRAINING_RESULTS.md`](../../../docs/POSTTRAINING_RESULTS.md) §3;
all metrics: [`results/posttraining_v1/metrics.json`](../../../results/posttraining_v1/metrics.json).

The scripts assume a working directory `/opt/posttrain_v1` with `weights/`, `data/`, `runs/`, `evals/` and an `env.sh`
that sets `PY` (the training environment's Python) and puts `code/` on `PYTHONPATH`; the Python files and `eval_suite.sh`
of this folder go into `code/`, the run scripts are started from `/opt/posttrain_v1`. Training is full-parameter on one GPU:
fp32 master weights, bf16 autocast, fused AdamW, assistant-only loss averaged over supervised tokens, token-budget batches,
`torch.compile(dynamic=True)` and a 0.1× learning rate for the routers. The Hugging Face `modeling_epode.py` reads weights
directly, so LoRA libraries cannot inject into it; this code trains the native weights.

## Files

| Stage | Files |
|---|---|
| Sources and filters | `prep_sources.py` (public datasets at pinned revisions), `filters.py`, `decontam.py` (13-gram / 25-character index over the evaluation sets) |
| Teacher rewrite | `build_teacher_tasks.py`, `teacher_gen.py` (OpenAI-compatible client for a local vLLM server), `teacher_to_raw.py` (maths answers checked against the reference) |
| Mixes and rendering | `build_mix.py`, `render_rows.py`, `chat_render.py` (token-level chat format of each model family), `make_open_prompts.py` |
| Training | `sft_train.py`, `dpo_train.py` (DPO with SFT anchor and replay), `interp.py` (weight interpolation), `overfit_check.py` (five correctness checks) |
| On-policy data | `onpolicy_gen.py` (sample and flag: no stop, looping, too long, wrong), `build_pairs.py`, `build_rft.py`, `if_round.py` (IFEval-checker constraint prompts, pairs and verified answers) |
| Evaluation and selection | `chat_eval.py`, `zh_mc_eval.py`, `eval_suite.sh`, `summarize_evals.py`, `select_best.py`, `judge_pairwise.py` |
| Configurations | `configs/`: data mixes, teacher tasks and one file per training run |
| Run scripts | `scripts/`: the order in which the run was driven (below) |

## Order of the run

1. `scripts/teacher_multi.sh` (teacher server), `scripts/stage1_teacher.sh`, `scripts/stage1_zh.sh`: sources → decontamination index → teacher answers.
2. `scripts/stage2_sft.sh`, `scripts/round1b.sh`: mixes and the SFT learning-rate ablation for Note and Verse.
3. `scripts/family_round23.sh`, `scripts/if_stage.sh`, `scripts/merge_if_pairs.sh`, `scripts/rft_data.sh`: on-policy DPO and maths rejection sampling.
4. `scripts/if_boost_data.sh`, `scripts/family_extra.sh`, `scripts/family_extra2.sh`: verified instruction-following SFT, DPO round 2, interpolation, final pick.
5. `scripts/if2_branch.sh`, `scripts/note_a85.sh`, `scripts/verse_a85.sh`: second instruction-following pass, averaging, the interpolation rerun.
6. `scripts/canto_stage1b.sh`, `scripts/canto_stage2b.sh`, `scripts/canto_ifsft.sh`: Canto from the released Instruct model.
