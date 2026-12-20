---
license: cc-by-nc-4.0
library_name: transformers
pipeline_tag: text-generation
base_model: epode-ai/Note-0.5B-Base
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

# Epode Note 0.5B Instruct (Note-0.5B-Instruct)

> **Weights are not public yet.** Access requests go through the "weights access" issue form of this repository. Results of later post-training experiments: [`docs/POSTTRAINING_RESULTS.md`](POSTTRAINING_RESULTS.md).

The post-trained chat version of [epode-ai/Note-0.5B-Base](https://huggingface.co/epode-ai/Note-0.5B-Base): a 0.49B-parameter
sparse mixture-of-experts model with 0.17B parameters active per token. Post-training was supervised fine-tuning,
preference optimisation against repetition, and on-policy preference optimisation with a verifiable
instruction-following reward (six sampling rounds, then one run on all their pairs). It answers in English and Chinese, gives short answers that stop cleanly, and was tuned
first of all for following explicit format constraints (IFEval).

This is a very small research model: its knowledge, maths, code and instruction following are limited (see the tables), and
it often states false things confidently.

## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "epode-ai/Note-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "用一句话介绍一下长城。"}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=512, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

`trust_remote_code=True` loads `modeling_epode.py` (the same file as the base model). `generation_config.json` stops on both
the end-of-turn token `<|reserved_0|>` (id 9) and the end-of-text token `<|eot|>` (id 0); if you pass your own generation
settings, keep `eos_token_id=[0, 9]`. Greedy decoding is what we evaluated.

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
training and evaluation (checked on 121 conversations). The system turn is optional.

## Evaluation

All rows were measured with one harness for the base and the instruct model. They are **our own protocols, not official
leaderboard numbers**, and they are not comparable with the base model card (lm-eval-harness 0.4.13 settings).

### Chat and instruction following (greedy, native chat format, model's own stop tokens)

| | Base | **Instruct** |
|---|---:|---:|
| Natural stop (open chat, 300 prompts) | 24.0 | **99.0** |
| Repetition (open chat) | 87.0 | **0.7** |
| Multi-turn constraint keeping (MTC, 240) | 6.2 | **35.4** |
| IFEval (prompt-level strict, 541) | 17.9 | **47.1** |
| Multi-IF (3-turn average, en + zh) | 16.5 | **37.4** |
| GSM8K (0-shot chat, 1,319) | 3.1 | **6.6** |
| MATH-500 | 5.6 | **7.4** |
| HumanEval+ (pass@1) | 1.8 | **14.0** |
| MBPP+ (pass@1, 378) | 3.4 | **20.1** |

"Natural stop" is the share of answers that end with the end-of-turn token instead of running into the length limit;
"Repetition" is the share of answers with looping text.

### Knowledge (log-likelihood, our harness)

| | Base | **Instruct** |
|---|---:|---:|
| avg8 (0-shot: HellaSwag, ARC-C, ARC-E, PIQA, WinoGrande, BoolQ, OBQA, SciQ) | 59.0 | **59.2** |
| MMLU (5-shot) | **35.8** | 32.0 |

### Open-ended chat (local LLM judge)

Judged by Qwen3-30B-A3B-Instruct-2507 (FP8, greedy) running locally. **This is not the official judge of any of these
benchmarks**, so the numbers are only useful for comparing models judged the same way.

| | Previous version | **This version** |
|---|---:|---:|
| MultiChallenge | 21.2 | 20.6 |
| WildBench v2 (score, −100 to 100) | −26.5 | −27.8 |
| AlpacaEval 2 (length-controlled win rate vs GPT-4 reference) | 1.6 | 1.4 |
| Arena-Hard v0.1 (win rate) | 0.3 | 0.0 |
| MT-Bench (1–10) | 4.4 | 4.2 |
| SimpleQA (1,000-question subset): correct / not attempted | 0.8 / 5.3 | 1.3 / 4.9 |
| FollowBench (hard satisfaction rate, en / zh) | 4.0 / 1.4 | 2.1 / 0.7 |
| Repetition in long WildBench answers | 2.5% | 0.2% |

The instruction-following stage raised the checkable-constraint benchmarks (IFEval, Multi-IF) but not open-ended chat quality,
which stayed about the same (slightly lower); FollowBench, a different style of constraint benchmark, went down.

## Training

Starting from Note-0.5B-Base:

1. **Chat-token initialisation.** The base model never saw the chat tokens, so the end-of-turn row (id 9) was initialised
   from the end-of-text row and the three role rows from the mean of the "User" / "Assistant" / "System" word vectors.
2. **Supervised fine-tuning, four stages:** general bilingual chat and instructions; reading, knowledge, logic, maths and code
   with replies distilled from larger open-weight models; a stage on the cleanest replies; and a short maths / code repair
   stage. Replies were kept short for this model size.
3. **Preference optimisation** (APO-zero): on-policy pairs where the model's own failure (no stop, repetition, copying the
   request, a broken checkable constraint, a wrong multiple-choice answer) is the rejected reply and a verified reply is the
   chosen one.
4. **Anti-repetition round** (APO-zero, β 0.1, LR 5e-6, 2 epochs): the model answered long-form training requests with a
   1,536-token budget; every looping, unfinished or rambling answer became a rejected reply against a clean reply.
5. **Instruction following with a verifiable reward** (on-policy preference optimisation, APO-zero, β 0.1,
   LR 5e-6, 2 epochs per round). Each round: about 6,000 new requests from the training pool, each with 1–3 constraints
   phrased like the IFEval registry (word / sentence / paragraph counts, keywords, case, punctuation, format, …); the
   model samples 6–8 answers per request (temperature 0.8); an answer is rewarded when the official IFEval checker passes,
   it stops on its own and it does not repeat. A request where some answers pass and some fail gives one pair, with the
   chosen answer picked near the passing answers' median length so that length is not the signal. 1,000 anti-repetition
   pairs are mixed in each round. Rounds 5–6 also weighted constraint types by their failure rate and, for requests where every sample failed, used a reply from a local Qwen3-30B-A3B-Instruct teacher that passes the checker as the chosen answer. In rounds 1–3 five constraint types were never rewarded, and their IFEval accuracy rose
   too (57.4 → 61–62), so the gains are not limited to the rewarded types; rounds 4–6 used all types. Single rounds
   plateaued at IFEval 34–35 (27.0 → 30.7 → 33.5 → 32.2 → 35.1 → 34.4 → 34.4); the released weights come from one more
   run, from round 4, on the union of all six rounds' pairs (about 20,000) for 3 epochs, which reached IFEval 47.1
   (2 epochs: 46.6 with MTC 29.6; the third epoch also brought MTC back to 35.4).

No benchmark test item was used for training or data selection; training data was checked against a 13-gram index of the
evaluation sets.

## Limitations and license

- Very small model: weak factual recall (SimpleQA 1.3% correct, and it rarely declines to answer, so it states false
  things confidently), weak maths and code, MMLU 3.8 below the base model.
- The instruction-following rounds cost some multi-turn behaviour (MTC 41.7 → 35.4 against the version before them) and
  about 2 points of GSM8K.
- Not safety-tuned beyond what the chat data contains; it can produce false, biased or unsafe text. Not evaluated for any
  deployment.
- 4,096-token context.
- License: **CC BY-NC 4.0**, the same as the base model (non-commercial use only).
