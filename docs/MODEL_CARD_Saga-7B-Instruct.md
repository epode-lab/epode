---
license: cc-by-nc-4.0
library_name: transformers
pipeline_tag: text-generation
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

# Saga 7B Instruct (Saga-7B-Instruct)

> **Weights are not public yet.** Access requests go through the "weights access" issue form of this repository. Results of later post-training experiments: [`docs/POSTTRAINING_RESULTS.md`](POSTTRAINING_RESULTS.md).

The post-trained chat version of Saga 7B (base checkpoint "x24q", not released separately). It is a 6.93B-parameter sparse
mixture-of-experts model with 1.39B parameters active per token: 24 layers, d 2048, 44 routed experts with top-4 routing plus
a shared expert, and the first 2 layers dense.

Post-training:
- three stages of supervised fine-tuning;
- on-policy preference optimisation against failures and repetition;
- three rounds of on-policy preference optimisation with a verifiable instruction-following reward;
- one aggregated run on all rounds' pairs;
- a 70/30 weight average.

It answers in English and Chinese.

## Architecture

![Saga 7B architecture: decoder-only sparse mixture-of-experts Transformer with gated GQA attention, 44 routed experts (top-4) plus a shared expert, and interleaved sliding-window and global attention layers](../assets/saga7b_architecture.png)

Layers 1–2 use a dense SwiGLU feed-forward and layers 3–24 the mixture of experts. Layers 4, 8, 12, 16, 20 and 24 attend over the whole context; the others attend within a 1,024-token window.

## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "epode-ai/Saga-7B-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=1024, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
```

- `trust_remote_code=True` loads `modeling_epode.py`.
- Both `config.json` and `generation_config.json` stop on the end-of-turn token `<|reserved_0|>` (id 9) and the end-of-text
  token `<|eot|>` (id 0). If you pass your own settings, keep `eos_token_id=[0, 9]`.
- Greedy decoding is what we evaluated.
- The weights also run in vLLM through an out-of-tree model plugin (not included here).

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

All numbers come from **our own harnesses, not official leaderboard numbers**. Within each table every model was measured the
same way.

### Main benchmarks (lm-eval 0.4.13 settings)

Settings:
- IFEval: lm-eval with the vLLM backend and the chat template.
- GSM8K: 8-shot CoT, strict match.
- HumanEval and HumanEval+: 0-shot. MBPP and MBPP+: 3-shot.
- Multiple choice is scored by log-likelihood: avg8 0-shot, MMLU and MMLU-Pro 5-shot.
- Chat-mode GSM8K: 0-shot as a chat turn, greedy, answer = the last `\boxed{}` or number.

| | Base | **This model** |
|---|---:|---:|
| IFEval (prompt-level strict) | 20.2 | **69.1** |
| IFEval (instruction-level strict) | 31.5 | **77.7** |
| GSM8K (8-shot CoT) | 65.2 | **71.3** |
| GSM8K (chat mode) | 14.0 | **69.6** |
| HumanEval (pass@1) | 34.8 | **35.4** |
| HumanEval+ (pass@1) | 30.5 | **31.1** |
| MBPP (3-shot, pass@1) | 44.6 | **47.6** |
| MBPP+ (pass@1) | 57.4 | **61.6** |
| avg8 (0-shot: HellaSwag, ARC-C, ARC-E, PIQA, WinoGrande, BoolQ, OBQA, SciQ) | **70.9** | 70.7 |
| MMLU (5-shot) | **55.4** | 54.9 |
| MMLU-Pro (5-shot) | **32.9** | 32.4 |

On IFEval this model loops in 0 of 541 answers (base: 202), and 99.4% of its answers end on their own (base: 60.1%); the rest reach the 1,280-token limit.

### Chat behaviour (greedy, native chat format, model's own stop tokens)

| | Base | **This model** |
|---|---:|---:|
| Natural stop (open chat, 300 prompts) | 37.0 | **99.0** |
| Repetition (open chat) | 49.3 | **1.0** |
| Multi-turn constraint keeping (MTC, 240) | 5.4 | **79.2** |
| Multi-IF (3-turn average, en + zh) | 18.9 | **57.0** |
| IFEval (prompt-level strict; this harness renders the chat format itself) | 22.4 | **70.8** |

"Natural stop" is the share of answers that end with the end-of-turn token instead of running into the length limit.
"Repetition" is the share of answers with looping text. The base model rarely stops on its own in chat format.

## Training

Starting from the Saga 7B base checkpoint:

1. **Chat-token initialisation.** The base model never trained the end-of-turn token: its row had the norm of an unused
   reserved row. That row was initialised from the end-of-text row. The three role rows were set to the mean of the
   "User" / "Assistant" / "System" word vectors.
2. **Supervised fine-tuning, three stages**, 225M supervised tokens in all:
   - general bilingual chat and instructions;
   - reading, knowledge, logic, maths and code, with replies distilled from larger open-weight models;
   - verified replies.
3. **Preference optimisation** (APO-zero, β 0.1, LR 5e-6, 2 epochs).
   - Pairs are on-policy: the model's own failure is the rejected reply and a verified reply is the chosen one. Failures are
     not stopping, copying the request, breaking a checkable constraint, or giving a wrong answer.
   - Anti-repetition pairs from long-form requests are mixed in.
   - This round alone raised IFEval 51.0 → 58.8, mostly by fixing answers that did not stop.
4. **Instruction following with a verifiable reward, three rounds** (APO-zero, β 0.1, LR 5e-6, 2 epochs each).
   - Each round uses about 6,000 new training-pool requests, each carrying 1–3 constraints phrased like the IFEval registry.
   - The model samples 8 answers per request at temperature 0.8 (12 in round 3).
   - An answer is rewarded when the official IFEval checker passes, it stops on its own, and it does not repeat.
   - A request with both passing and failing answers gives one pair. The chosen answer is picked near the passing answers'
     median length.
   - 1,000 anti-repetition pairs are mixed in.
   - Rounds 2–3 weighted constraint types by their failure rate.
5. **Aggregated run.** One run (2 epochs) from the round-3 model.
   - The data is the verifier pairs of all three rounds, about 7,300. For requests where every sample failed, the chosen
     answer is a checker-passing reply from the DeepSeek API (best of 4). This rescued about 2.5 times as many of those
     requests as the local Qwen3-30B-A3B-Instruct teacher used during the rounds.
   - Also mixed in: 1,000 anti-repetition pairs and about 1,100 on-policy maths / code pairs (a wrong final answer or broken
     code, against a verified solution).
   - Pairs whose request asked for a reply in a given language were left out. Pairs where the longer answer wins were capped
     at half.
6. **Weight averaging.** The released weights are 0.7 × the aggregated model + 0.3 × the round-3 model. On the harness
   above, the average kept most of the IFEval gain (66.0 → 69.1) and brought MTC back (76.3 → 79.2). It cost a few maths /
   code problems against the round-3 model: HumanEval −3 problems, MBPP+ −4, chat-mode GSM8K −9.

No benchmark test item was used for training or data selection. Training data was checked against a 13-gram index of the
evaluation sets.

## Distillation into a 2B dense model (experiment, 2026-11-28)

We tested how much of Saga 7B survives compression into a small **dense** model.

**Student.** 24 layers, d_model 2048, with the same attention and 65,536-token tokenizer as Saga (tied embeddings). Every FFN is a dense SwiGLU of width 9,216, for **1.98B parameters** in total. It activates ~2B parameters per token (the MoE activates 1.39B), so it is smaller to store (bf16 ≈ 4 GB, INT4 ≈ 1 GB), not faster to run.

**Initialisation from the MoE.**
- Layers 2-23: every routed-expert neuron is scored by its output energy inside the MoE, Σ(g·h)²·‖W2 column‖². The top 7,168 neurons are kept and combined with the 2,048 shared-expert neurons. The down-projection is then refit by ridge least squares, so that the dense layer reproduces the full MoE output on 0.49M calibration tokens.
- Layers 0-1: the original 6,144 neurons are kept, plus 3,072 new neurons with zero output.
- About 56-70% of the output energy is kept per layer.

**Knowledge distillation.**
- Teachers (frozen): the Saga 7B chat model (Chat v5, the SFT + DPO stage before this release) for text and chat data, and a code-specialised Saga variant (Coder4) for maths and code data.
- Loss: logit KL (T = 1, softcap) plus 0.5 × a per-layer FFN reproduction loss.
- 4,000 steps × 262,144 tokens ≈ **1.05B tokens**, on 1× B300 at ~51K tok/s. NorMuon optimiser, LR 1e-4, embedding LR 2e-5, WSD schedule.

**Results** (same eval harness and settings as the teacher):

| model | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval | HumanEval+ |
|---|---:|---:|---:|---:|---:|---:|
| 2B dense, step 500 | 58.29 | 37.82 | 20.71 | 41.85 | 23.17 | 20.12 |
| 2B dense, step 2000 | 61.33 | 41.20 | 22.88 | 48.90 | 25.61 | 23.17 |
| **2B dense, step 4000 (final)** | **62.28** | **42.10** | **22.00** | **51.71** | **28.66** | **27.44** |
| teacher (Saga 7B Chat v5) | 70.95 | 54.20 | 33.14 | 72.25 | 31.1 | 29.3 |

Validation loss went from 2.32 / 3.21 / 2.10 at step 0 to 1.27 / 2.14 / 1.04 at step 4000 (chat / text / code).

**Findings.**
- Code is mostly retained (HumanEval 28.7 vs 31.1), and avg8 keeps ~88% of the teacher.
- Knowledge and multi-step maths are not retained (MMLU −12.1, MMLU-Pro −11.1, GSM8K −20.5). Going from 6.9B to 2B total parameters caps knowledge capacity, so full retention at 2B is not achievable with ~1B distillation tokens.
- The per-layer reproduction loss stayed at ~0.43 and did not help. Logit KL alone is the better recipe.
- IFEval, MBPP and multi-turn quality were not measured. The 2B checkpoints were not kept, so only these measurements are published.

## Limitations and license

- Against the round-3 model before the last two steps, it answers a few more maths and code problems wrongly (see above). On
  our other chat-format maths / code harness the drop is larger: MATH-500 54.0 → 50.8, MBPP+ 57.7 → 53.4.
- Factual recall was not separately measured for this release. The smaller Epode models rarely decline to answer and state
  false things confidently, and this model may do the same.
- Not safety-tuned beyond what the chat data contains. It can produce false, biased or unsafe text. Not evaluated for any
  deployment.
- 4,096-token context.
- License: **CC BY-NC 4.0** (non-commercial use only), the same as the other Epode releases.
