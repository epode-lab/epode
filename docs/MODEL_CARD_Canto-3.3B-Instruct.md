---
license: cc-by-nc-4.0
library_name: transformers
pipeline_tag: text-generation
base_model: epode-ai/Canto-3.3B-Base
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

# Epode Canto 3.3B Instruct (Canto-3.3B-Instruct)

> **Weights are not public yet.** Access requests go through the "weights access" issue form of this repository. Results of later post-training experiments: [`docs/POSTTRAINING_RESULTS.md`](POSTTRAINING_RESULTS.md).

The post-trained chat version of [epode-ai/Canto-3.3B-Base](https://huggingface.co/epode-ai/Canto-3.3B-Base): a 3.30B-parameter
sparse mixture-of-experts model with 0.87B parameters active per token. Post-training was supervised fine-tuning, preference
optimisation against repetition, and a round of on-policy preference optimisation with a verifiable instruction-following
reward; the released weights are a 70/30 weight average of that last model and the one before it. It answers in English
and Chinese.

## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "epode-ai/Canto-3.3B-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=1024, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

`trust_remote_code=True` loads `modeling_epode.py` (the same file as the base model). `generation_config.json` stops on both
`<|im_end|>` (id 100265) and `<|endoftext|>` (id 100257); if you pass your own generation settings, keep
`eos_token_id=[100257, 100265]`. Greedy decoding is what we evaluated.

### Chat format

```
<|endoftext|><|im_start|>system
{system}<|im_end|>
<|im_start|>user
{user}<|im_end|>
<|im_start|>assistant
{assistant}<|im_end|>
```

The bundled `chat_template` produces exactly the token ids used in training and evaluation (checked on 121 conversations).

**Tokenizer note.** The model was trained with tiktoken's `cl100k_base`. This repository's `tokenizer.json` fixes the number
splitting of the Hugging Face conversion (`\p{N}{1,3}+` in the pre-tokenizer regex is read by the Rust regex engine as "one
or more groups of up to 3 digits", so numbers of 4+ digits were split differently from cl100k; it is now `\p{N}{1,3}`). With
the fix, `tokenizer.json` matches tiktoken on all 11,794 texts we checked.

## Evaluation

All rows were measured with one harness for the base and the instruct model. They are **our own protocols, not official
leaderboard numbers**, and they are not comparable with the base model card (lm-eval-harness 0.4.13 settings).

### Chat and instruction following (greedy, native chat format, model's own stop tokens)

| | Base | **Instruct** |
|---|---:|---:|
| Natural stop (open chat, 300 prompts) | 25.3 | **98.3** |
| Repetition (open chat) | 68.7 | **1.0** |
| Multi-turn constraint keeping (MTC, 240) | 0.8 | **55.4** |
| IFEval (prompt-level strict, 541) | 19.8 | **58.4** |
| Multi-IF (3-turn average, en + zh) | 20.3 | **48.9** |
| GSM8K (0-shot chat, 1,319) | 40.3 | **47.8** |
| MATH-500 | 30.6 | **31.2** |
| HumanEval+ (pass@1) | 15.9 | **38.4** |
| MBPP+ (pass@1, 378) | 21.2 | **45.8** |

### Knowledge (log-likelihood, our harness)

| | Base | **Instruct** |
|---|---:|---:|
| avg8 (0-shot: HellaSwag, ARC-C, ARC-E, PIQA, WinoGrande, BoolQ, OBQA, SciQ) | 68.0 | **68.2** |
| MMLU (5-shot) | **47.3** | 47.1 |

### Open-ended chat (local LLM judge)

Judged by Qwen3-30B-A3B-Instruct-2507 (FP8, greedy) running locally. **This is not the official judge of any of these
benchmarks**, so the numbers are only useful for comparing models judged the same way.

| | Previous version | **This version** |
|---|---:|---:|
| MultiChallenge | 24.8 | 27.7 |
| WildBench v2 (score, −100 to 100) | −9.4 | −8.2 |
| AlpacaEval 2 (length-controlled win rate vs GPT-4 reference) | 9.0 | 10.8 |
| Arena-Hard v0.1 (win rate) | 3.9 | 5.4 |
| MT-Bench (1–10) | 6.2 | 6.5 |
| SimpleQA (1,000-question subset): correct / not attempted | 1.7 / 2.3 | 1.8 / 3.6 |
| FollowBench (hard satisfaction rate, en / zh) | 12.1 / 6.8 | 10.2 / 5.9 |
| Repetition in long WildBench answers | 2.1% | 0.8% |

## Training

Starting from Canto-3.3B-Base:

1. **Chat-token initialisation.** The base model never trained `<|im_start|>` / `<|im_end|>`; their rows were initialised
   before fine-tuning.
2. **Supervised fine-tuning, three stages:** general bilingual chat and instructions; then reading, knowledge, logic, maths
   and code with replies distilled from larger open-weight models; then a final stage on verified replies.
3. **Preference optimisation** (APO-zero): on-policy pairs where the model's own failure (no stop, repetition, copying the
   request, a broken checkable constraint, a wrong answer) is the rejected reply and a verified reply is the chosen one.
4. **Anti-repetition round** (APO-zero, β 0.1, LR 5e-6, 2 epochs): the model answered 10,000 long-form training requests
   with a 1,536-token budget; every looping, unfinished or rambling answer became a rejected reply against a clean reply, mixed
   with the earlier failure pairs.

5. **Instruction following with a verifiable reward.** The model sampled 6 answers (temperature 0.8) to each of about
   5,000 new training-pool requests carrying 1–3 constraints phrased like the IFEval registry; an answer is rewarded when
   the official IFEval checker passes, it stops on its own and it does not repeat. Requests with both passing and failing
   answers give one pair (answers cut at the length limit were not used as rejected); where all failed, a checker-passing
   reply from a local Qwen3-30B-A3B-Instruct teacher is the chosen answer. One APO-zero round (β 0.1, LR 5e-6, 2 epochs)
   on these pairs plus 1,000 anti-repetition pairs.
6. **Weight averaging.** The released weights are 0.7 × that model + 0.3 × the model from step 4. The average kept the
   instruction-following gain (IFEval 55.1 → 58.4) and the stop rate while giving back part of the maths / code loss.

No benchmark test item was used for training or data selection; training data was checked against a 13-gram index of the
evaluation sets.

## Limitations and license

- Weak factual recall (SimpleQA 1.8% correct; it declines to answer only 3.6% of the time, so it states false things
  confidently).
- The instruction-following stage cost some maths and code: MATH-500 33.2 → 31.2, HumanEval+ 42.1 → 38.4 against the
  previous version (MBPP+ went up, 43.1 → 45.8). On a paired per-item test neither drop is statistically significant
  (MATH-500: 49 problems lost, 39 gained; HumanEval+: 15 lost, 9 gained), but treat them as a possible regression.
- Not safety-tuned beyond what the chat data contains; it can produce false, biased or unsafe text. Not evaluated for any
  deployment.
- 4,096-token context.
- License: **CC BY-NC 4.0**, the same as the base model (non-commercial use only).
