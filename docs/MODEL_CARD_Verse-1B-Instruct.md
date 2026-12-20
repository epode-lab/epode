---
license: cc-by-nc-4.0
library_name: transformers
pipeline_tag: text-generation
base_model: epode-ai/Verse-1B-Base
language:
- en
- zh
tags:
- epode
- epode-moe
- mixture-of-experts
- moe
- instruct
- chat
- safetensors
- custom_code
- research
---

# Epode Verse 1B Instruct (Verse-1B-Instruct)

> **Weights are not public yet.** Access requests go through the "weights access" issue form of this repository. Results of later post-training experiments: [`docs/POSTTRAINING_RESULTS.md`](POSTTRAINING_RESULTS.md).

The post-trained chat version of [epode-ai/Verse-1B-Base](https://huggingface.co/epode-ai/Verse-1B-Base): a 1.12B-parameter sparse
mixture-of-experts model with 0.31B parameters active per token. Post-training was supervised fine-tuning, preference optimisation
against repetition, and on-policy preference optimisation with a verifiable instruction-following reward. It answers in English and
Chinese and is tuned to give short, complete answers.

This is a small research model. Its knowledge, maths and code are limited (see the tables), and it can state false things
confidently.

## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "epode-ai/Verse-1B-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "用一句话介绍一下长城。"}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

`trust_remote_code=True` loads `modeling_epode.py` (the same file as the base model). `generation_config.json` stops on both
the end-of-turn token `<|reserved_0|>` (id 9) and the end-of-text token `<|eot|>` (id 0); if you call `generate` with your own
settings, keep `eos_token_id=[0, 9]`, otherwise generation will not stop at the end of the answer. Greedy decoding is what we
evaluated.

### Chat format

```
<|eot|><|system|>
{system}<|reserved_0|>
<|user|>
{user}<|reserved_0|>
<|assistant|>
{assistant}<|reserved_0|>
```

`<|user|>`, `<|assistant|>`, `<|system|>` are ids 4, 5, 6. The bundled `chat_template` produces exactly the token ids used in
training and evaluation (checked on 121 conversations). The system turn is optional; the model was mostly trained without one.

## Evaluation

All rows below were measured with one harness, the same for the base and the instruct model. They are **our own protocols,
not official leaderboard numbers**, and they are not comparable with the base model card, which uses lm-eval-harness 0.4.13
settings.

### Chat and instruction following (greedy, native chat format, model's own stop tokens)

| | Base | **Instruct** |
|---|---:|---:|
| Natural stop (open chat, 300 prompts) | 10.3 | **98.3** |
| Repetition (open chat) | 85.7 | **0.3** |
| Multi-turn constraint keeping (MTC, 240) | 0.4 | **60.0** |
| IFEval (prompt-level strict, 541) | 26.6 | **49.0** |
| Multi-IF (3-turn average, en + zh) | 21.5 | **43.0** |
| GSM8K (0-shot chat, 1,319) | 2.7 | **25.5** |
| MATH-500 | 6.4 | **17.6** |
| HumanEval+ (pass@1) | 3.0 | **22.0** |
| MBPP+ (pass@1, 378) | 13.8 | **35.7** |

"Natural stop" is the share of answers that end with the end-of-turn token instead of running into the length limit;
"Repetition" is the share of answers with looping text.

### Knowledge (log-likelihood, our harness)

| | Base | **Instruct** |
|---|---:|---:|
| avg8 (0-shot: HellaSwag, ARC-C, ARC-E, PIQA, WinoGrande, BoolQ, OBQA, SciQ) | 63.4 | **63.6** |
| MMLU (5-shot) | **40.8** | 39.5 |

### Open-ended chat (local LLM judge)

Judged by Qwen3-30B-A3B-Instruct-2507 (FP8, greedy) running locally. **This is not the official judge of any of these
benchmarks**, so the numbers are only useful for comparing models judged the same way.

| | Previous version | **This version** |
|---|---:|---:|
| MultiChallenge | 22.9 | 25.4 |
| WildBench v2 (score, −100 to 100) | −20.5 | −21.4 |
| AlpacaEval 2 (length-controlled win rate vs GPT-4 reference) | 3.6 | 3.5 |
| Arena-Hard v0.1 (win rate) | 1.6 | 1.6 |
| MT-Bench (1–10) | 4.8 | 5.0 |
| SimpleQA (1,000-question subset): correct / not attempted | 1.1 / 1.9 | 1.1 / 3.1 |
| FollowBench (hard satisfaction rate, en / zh) | 5.0 / 3.1 | 4.8 / 2.5 |
| Repetition in long WildBench answers | 2.2% | 0.8% |

## Training

Starting from Verse-1B-Base:

1. **Chat-token initialisation.** The base model never saw the chat tokens, so the end-of-turn row (id 9) was initialised
   from the end-of-text row and the three role rows from the mean of the "User" / "Assistant" / "System" word vectors.
2. **Supervised fine-tuning, three stages:** general bilingual chat and instructions; then reading, knowledge, logic, maths
   and code with replies distilled from larger open-weight models; then a final stage on the cleanest replies. Replies were
   kept short for this model size.
3. **Preference optimisation, two rounds** (APO-zero): on-policy pairs where the model's own failure (no stop, repetition,
   copying the request, a broken checkable constraint, a wrong multiple-choice answer) is the rejected reply and a verified
   reply is the chosen one.
4. **Anti-repetition round** (APO-zero, β 0.1, LR 5e-6, 2 epochs): the model answered long-form training requests with a
   1,536-token budget; every looping, unfinished or rambling answer became a rejected reply against a clean reply, mixed
   with the earlier failure pairs.

5. **Instruction following with a verifiable reward.** The model sampled 8 answers (temperature 0.8) to each of about
   6,000 new training-pool requests carrying 1–3 constraints phrased like the IFEval registry; an answer is rewarded when
   the official IFEval checker passes, it stops on its own and it does not repeat. Requests with both passing and failing
   answers give one pair; where all 8 failed, a checker-passing reply from a local Qwen3-30B-A3B-Instruct teacher is the
   chosen answer. The released weights come from one run (APO-zero, β 0.1, LR 5e-6, 3 epochs) from the previous release on
   these pairs together with: on-policy maths / code pairs (wrong final answer, broken or truncated code vs a verified
   solution) and 2,145 anti-repetition pairs. Pairs whose request asked for a reply in a given language were left out
   (they made the model switch languages in multi-turn chat), and pairs where the longer answer wins were capped at half
   (otherwise answers kept growing longer).

No benchmark test item was used for training or data selection; training data was checked against a 13-gram index of the
evaluation sets.

## Limitations and license

- Small model: weak factual recall (SimpleQA 1.1% correct; it rarely declines to answer, so it states false things
  confidently), limited maths and code. The instruction-following stage cost MBPP+ 1.6 points
  (37.3 → 35.7) and MATH-500 0.4.
- Not safety-tuned beyond what the chat data contains; it can produce false, biased or unsafe text. Not evaluated for any
  deployment.
- 4,096-token context.
- License: **CC BY-NC 4.0**, the same as the base model (non-commercial use only).
