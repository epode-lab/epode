# Note 0.5B, Verse 1B, Canto 3.3B

The first three models of the family. Model cards: [Note](../docs/MODEL_CARD_Note-0.5B-Instruct.md),
[Verse](../docs/MODEL_CARD_Verse-1B-Instruct.md), [Canto](../docs/MODEL_CARD_Canto-3.3B-Instruct.md).

## [`pretraining/`](pretraining)

One folder for the whole small-model line, files named by the data or model version they belong to (`13` … `28`):

| Files | Role |
|---|---|
| `kf12_model.py`, `kf12_infer.py`, `kf12_reels.py`, `arch17.py`, `attn_*.py`, `moe*.py`, `kf*_cfg.json` | model, KV-cache decoding, data loader, architecture candidates, attention back-ends, configurations |
| `train*.py`, `make_trainer.py`, `kf13_opt.py`, `kf17_opt.py`, `avg_ckpt14.py` | training loop, optimizer, checkpoint averaging |
| `fetch*.py`, `build*.py`, `data19.py`, `exec19.py`, `*.env` | raw data downloads, token reels per data version, verified code-execution data, mixes |
| `decon*.py`, `dedup17.py`, `audit*.py`, `judge*.py`, `junk16.py`, `annotate17.py`, `escorer17.py`, `bias_audit19.py`, `mcq_*.py`, `balance19.py` | decontamination, near-duplicates, audits, teacher-model judging, quality scorers, answer-letter balance |
| `eval*.py`, `lm_eval17.py`, `fmt18.py`, `gen*.py`, `code_ctl_lmeval.py` | evaluation (fast periodic, frontier milestone, Hugging Face baselines), prompt layouts, sample generation, positive controls |
| `hf_export*.py`, `hf_upload15.py` | Hugging Face export |
| `chart_*.py`, `make_report14.py` | the charts in the README and the model cards |
| `tok_*.py` | tokenizer training and study |
| `pt_*.py` | post-training utilities shared with `posttraining/` (filters, judging, RFT, GRPO, merging) |
| `test_*.py` | kernel and loader tests |

## [`posttraining/`](posttraining)

| Folder | Contents |
|---|---|
| [`v1/`](posttraining/v1) | the post-training pipeline of the released Instruct models (documented in its README) |
| [`data2/`](posttraining/data2) | preference and anti-repetition pairs, instruction-following data |
| [`ev2/`](posttraining/ev2) | fixed-protocol greedy generation and scoring for Epode and reference models |
| [`tools/`](posttraining/tools) | packing, tokenizer and inspection helpers |

Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
