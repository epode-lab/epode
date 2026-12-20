# Post-training results

This page collects every post-trained Epode model and every post-training experiment, with links to the code that produced
them. Weights are not public yet (see the [README](../README.md#getting-started)).

| Model | What it is | Card / code |
|---|---|---|
| Note 0.5B Instruct | released chat model | [card](MODEL_CARD_Note-0.5B-Instruct.md) · [code](../small_models/posttraining/) |
| Verse 1B Instruct | released chat model | [card](MODEL_CARD_Verse-1B-Instruct.md) · [code](../small_models/posttraining/) |
| Canto 3.3B Instruct | released chat model | [card](MODEL_CARD_Canto-3.3B-Instruct.md) · [code](../small_models/posttraining/) |
| Saga 7B Instruct | released chat model, English and Chinese | [card](MODEL_CARD_Saga-7B-Instruct.md) · [code](../saga/posttraining/) |
| Saga 7B English chat | English chat and tool-use model built on Saga 7B Instruct | [§2](#2-saga-7b-english-chat) · [code](../saga/posttraining/chat_en/) |
| Post-training v1 | a second post-training pipeline for Note, Verse and Canto (2026-12-19) | [§3](#3-post-training-v1-note-verse-canto) · [code](../small_models/posttraining/v1/) |

## 1. Released Instruct models

The model cards hold the full evaluations. Headline numbers (each card's own harness; IFEval is prompt-level strict):

| | IFEval | GSM8K (chat) | natural stop % | repetition % | MMLU (5-shot) |
|---|---:|---:|---:|---:|---:|
| Note 0.5B Instruct | 47.1 | 6.6 | 99.0 | 0.7 | 32.0 |
| Verse 1B Instruct | 49.0 | 25.5 | 98.3 | 0.3 | 39.5 |
| Canto 3.3B Instruct | 58.4 | 47.8 | 98.3 | 1.0 | 47.1 |
| Saga 7B Instruct | 69.1 | 69.6 | 99.0 | 1.0 | 54.9 |

The same three small Instruct models were measured again with the post-training v1 harness (§3), which is the
reference used there.

## 2. Saga 7B English chat

An English-only chat and tool-use model trained from Saga 7B Instruct with LoRA on public tool-use and
instruction data, programmatic retrieval / memory tasks and teacher conversations, followed by a constraint checker that
keeps only replies that satisfy their instructions. Code: [`saga/posttraining/chat_en/`](../saga/posttraining/chat_en/).

Most of the remaining IFEval loss came from replies that switch into Chinese. A decode-time **language lock**
([`lang_lock.py`](../saga/posttraining/chat_en/lang_lock.py)) suppresses the 7,006 CJK tokens of the vocabulary when the
prompt contains no CJK text and does not mention Chinese or Japanese.

| (greedy, with the language lock) | Saga 7B English chat |
|---|---:|
| IFEval prompt-level strict / loose | 68.21 / 70.98 |
| GSM8K, chat format, all 1,319 problems | 70.73 |
| open chat, looping answers | 7.5 % (6.5 % on a re-run) |
| multi-turn: natural stop / looping | 99.6 % / 1.7 % |
| tool use on held-out tasks (all) | 69.2 |
| memory | 100 |
| HumanEval / MBPP (3-shot) / MMLU (5-shot) | 35.37 / 43.2 / 55.15 |
| RULER, 13-task mean at 4K (base: 81.4) | 84.1 |

Without the lock IFEval is 66.17. Later attempts to improve it did not pass the rule that no metric may drop:

- maths rejection-sampling fine-tuning on the model's own correct answers (easy or hard problems, and 0.5 / 0.7 interpolations):
  none was statistically better on the full GSM8K; the +2.25 seen on a 400-problem subset was noise;
- on-policy maths preference training: GSM8K +1.0 (z = +0.94 on paired problems), IFEval −1.3; adding instruction-following
  preference pairs lowered IFEval further (−2.2).

## 3. Post-training v1 (Note, Verse, Canto)

A second, independent pipeline, run on one NVIDIA B300 in about seven hours, to test whether a cleaner data pipeline and
iterated on-policy training could beat the released Instruct models on every metric.

**Data.** Public instruction, maths and code datasets plus two Chinese sets, streamed at pinned revisions
([`prep_sources.py`](../small_models/posttraining/v1/prep_sources.py) lists them), filtered, deduplicated (exact + MinHash 0.85)
and decontaminated against 21 evaluation sets (13-gram English / 25-character Chinese index). Every answer was rewritten by a
local teacher (Qwen3.6-35B-A3B, FP8, vLLM, thinking off) in a concise style; maths answers were kept only when they matched the
reference. Mixes: 34.5M tokens (115,366 conversations) for Note, 37.6M tokens (120,039) for Verse.

**Steps.** Note and Verse: SFT from the base (learning-rate ablation) → on-policy DPO on the model's own failures (no
stop, looping, too long, wrong) → SFT on 21,712 teacher answers that pass the IFEval checkers on new constraint prompts, plus
the model's own shortest correct maths answers → a second round of on-policy DPO. Canto started from the released Instruct
model. Candidates were ranked by one composite score
([`select_best.py`](../small_models/posttraining/v1/select_best.py)).

**Evaluation** (this harness for all rows): lm-eval 0.4.13 avg8 (0-shot), MMLU / C-Eval / CMMLU (5-shot), IFEval
prompt-level strict; GSM8K and MATH-500 0-shot in chat format scored with math_verify; 300 open prompts (200 English from
AlpacaEval, 100 Chinese) for natural-stop rate, looping rate and mean answer length in tokens. All metrics of all
candidates: [`results/posttraining_v1/metrics.json`](../results/posttraining_v1/metrics.json).

### Note 0.5B

| model | avg8 | MMLU | C-Eval | CMMLU | IFEval | GSM8K chat | MATH-500 | stop % | loop % | length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 59.08 | 35.76 | 28.83 | 30.31 | – | 2.0 | 3.4 | 29.3 | 66.7 | 757 |
| **Instruct (released)** | 59.18 | 32.15 | 26.89 | 29.26 | 46.95 | 8.2 | 5.6 | 100.0 | 0.7 | 95 |
| SFT, lr 5e-5 | 59.07 | 34.97 | 29.64 | 29.49 | 26.99 | 14.8 | 7.0 | 84.7 | 11.3 | 230 |
| + on-policy DPO | 59.04 | – | – | – | 23.66 | 13.6 | 6.2 | 88.3 | 8.3 | 200 |
| + verified IF answers (SFT) | 59.10 | 34.80 | 29.57 | 29.97 | 28.65 | 13.8 | 7.6 | 87.3 | 10.7 | 210 |
| **+ on-policy DPO, round 2 (best candidate)** | 59.11 | 35.04 | 29.49 | 30.05 | 27.54 | 14.1 | 8.0 | 91.3 | 6.7 | 173 |
| DPO-2 interpolated with the base (0.85) | 59.26 | 35.11 | 30.09 | 30.29 | 23.48 | 13.6 | 5.6 | 92.3 | 6.3 | 168 |
| IF SFT, second pass | 59.18 | – | – | – | 31.79 | 13.8 | 6.6 | 88.3 | 8.3 | 203 |
| 0.5 / 0.5 average of DPO-2 and IF SFT-2 | 59.12 | – | – | – | 28.47 | 13.9 | 6.4 | 89.3 | 7.3 | 188 |

### Verse 1B

| model | avg8 | MMLU | C-Eval | CMMLU | IFEval | GSM8K chat | MATH-500 | stop % | loop % | length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 63.26 | 40.89 | 32.69 | 32.81 | – | 2.6 | 2.6 | 9.0 | 82.0 | 958 |
| **Instruct (released)** | 63.62 | 39.40 | 30.83 | 32.06 | 51.76 | 27.1 | 19.6 | 99.7 | 3.0 | 135 |
| SFT, lr 3e-5 | 63.77 | 40.40 | 29.12 | 31.47 | 27.73 | 27.3 | 16.2 | 87.0 | 9.7 | 209 |
| + on-policy DPO | 63.62 | – | – | – | 28.47 | 27.6 | 16.2 | 89.0 | 7.7 | 198 |
| + verified IF answers (SFT) | 63.66 | 40.42 | 28.01 | 31.42 | 35.67 | 26.7 | 14.4 | 89.3 | 8.7 | 202 |
| **+ on-policy DPO, round 2 (best candidate)** | 63.58 | 40.44 | 28.38 | 31.55 | 35.30 | 27.7 | 14.6 | 91.7 | 5.7 | 177 |
| DPO-2 interpolated with the base (0.85) | 63.60 | 40.45 | 29.05 | 31.95 | 32.16 | 27.9 | 15.8 | 89.7 | 6.7 | 198 |
| IF SFT, second pass | 63.44 | – | – | – | 37.71 | 27.8 | 18.4 | 87.7 | 8.7 | 216 |
| 0.5 / 0.5 average of DPO-2 and IF SFT-2 | 63.68 | – | – | – | 35.49 | 27.1 | 15.0 | 90.0 | 6.7 | 194 |

### Canto 3.3B

| model | avg8 | MMLU | C-Eval | CMMLU | IFEval | GSM8K chat | MATH-500 | stop % | loop % | length |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 67.97 | 47.24 | 36.70 | 35.22 | – | 26.1 | 24.6 | 23.3 | 77.3 | 875 |
| **Instruct (released)** | 68.08 | 47.09 | 36.70 | 36.40 | 54.34 | 50.2 | 29.8 | 99.7 | 1.0 | 170 |
| corrective SFT from the released Instruct | 67.91 | – | – | – | 49.35 | 43.4 | 31.6 | 97.3 | 10.7 | 316 |
| on-policy DPO from the released Instruct | 68.16 | – | – | – | 54.71 | 47.7 | 30.2 | 99.7 | 3.3 | 176 |
| **0.5 / 0.5 average of that DPO and the released Instruct (best candidate)** | 68.01 | 47.14 | 36.63 | 36.39 | 55.08 | 49.6 | 30.0 | 100.0 | 1.3 | 174 |
| verified IF answers (SFT) from the released Instruct | 67.95 | 46.72 | 37.37 | 36.12 | 44.55 | 40.0 | 26.2 | 97.3 | 7.3 | 345 |

### Outcome

No candidate beats its released Instruct model on every metric, so the released models stay.

- **Note**: the best candidate gains knowledge and maths over the released model (MMLU +2.9,
  C-Eval +2.6, GSM8K +5.9,
  MATH-500 +2.4) but loses instruction following
  (IFEval -19.4) and stops on its own less often
  (91.3 % against 100.0 %).
- **Verse**: MMLU +1.0 and GSM8K +0.6;
  everything else is lower (IFEval -16.5, MATH-500 -5.0).
- **Canto**: the best candidate ties the released model; every difference is within noise.

What the run showed:

- SFT on teacher answers that pass the IFEval checkers raised IFEval (Note +5, then +3 more; Verse +7). DPO on
  instruction-following pairs of the same kind did not.
- Two rounds of on-policy DPO raised the natural-stop rate to about 91 % and cut looping to about 6 %, still well short of
  the released models (about 100 % and 1 %).
- Interpolating with the base model kept knowledge but cost 3–4 IFEval points; averaging two fine-tunes did not combine
  their strengths.
- For Canto, the teacher's longer answers made replies longer (345 against 170 tokens), lowered GSM8K and raised looping.

Not measured in this run: HumanEval+ / MBPP+, MMLU-Pro, pairwise judging, and reinforcement learning with verifiable rewards.
