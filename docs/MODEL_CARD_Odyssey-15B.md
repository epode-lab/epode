---
language:
- en
- zh
license: cc-by-nc-4.0
library_name: transformers
pipeline_tag: text-generation
tags:
- mixture-of-experts
- moe
- base-model
- from-scratch
model-index:
- name: Odyssey-15B (in training; 26-checkpoint average, steps 21,000-33,500)
  results:
  - task: {type: text-generation}
    dataset: {name: avg8 (HellaSwag, ARC-C, ARC-E, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ; 0-shot), type: custom}
    metrics: [{type: accuracy, value: 69.63, name: mean accuracy}]
  - task: {type: text-generation}
    dataset: {name: MMLU (5-shot), type: cais/mmlu}
    metrics: [{type: accuracy, value: 50.16}]
  - task: {type: text-generation}
    dataset: {name: MMLU-Pro (5-shot), type: TIGER-Lab/MMLU-Pro}
    metrics: [{type: accuracy, value: 24.74}]
  - task: {type: text-generation}
    dataset: {name: GSM8K (8-shot chain-of-thought, strict match), type: openai/gsm8k}
    metrics: [{type: exact_match, value: 54.74}]
  - task: {type: text-generation}
    dataset: {name: MATH (4-shot, math_verify), type: EleutherAI/hendrycks_math}
    metrics: [{type: accuracy, value: 36.60}]
  - task: {type: text-generation}
    dataset: {name: HumanEval (0-shot, pass@1), type: openai/openai_humaneval}
    metrics: [{type: pass@1, value: 41.46}]
  - task: {type: text-generation}
    dataset: {name: MBPP (3-shot, pass@1), type: google-research-datasets/mbpp}
    metrics: [{type: pass@1, value: 45.20}]
---

# Odyssey 15B (base, in training)

Odyssey 15B is a sparse mixture-of-experts language model for English, Chinese, code and mathematics, trained from scratch by Epode.
**It is still training** (about 153B of a planned 300B tokens on 20 December 2026). This card describes the current state and will be
updated when the run ends. Odyssey is a **base model**: it continues text and follows few-shot patterns; it has had no instruction tuning,
preference tuning or safety tuning.

## Model details

| | |
|---|---|
| Architecture | decoder-only transformer, 26 layers (2 dense + 24 MoE), width 3,072 |
| Parameters | 15.1B total, 1.875B active per token |
| Experts | 80 routed experts (width 768), top-2 by sigmoid score with a load-balancing bias, plus one shared expert (width 1,536) |
| Attention | grouped-query attention, 24 query / 4 key-value heads of 128 dims; RMSNorm on queries and keys; sigmoid output gate; value residual from the first layer; sliding window of 1,024 tokens, full attention every fourth layer and in the last layer; RoPE base 10⁵ (local) / 10⁶ (global) |
| Output | tied embeddings, logits soft-capped at 30 |
| Vocabulary / context | 65,536 tokens / 4,096 tokens |
| Precision | BF16 weights; most matrix products in FP8 during training (Transformer Engine, DeepGEMM); evaluated in BF16 |
| Developer | Yin Li (Epode), School of Computer Science, University of Birmingham; contact via GitHub issues |
| Licence | weights, if released: CC BY-NC 4.0 as for the other Epode models ([`MODEL_LICENSE.md`](../MODEL_LICENSE.md)), because some training sources allow non-commercial use only ([data card](DATA_CARD_Odyssey.md) §6) |
| Weights | not yet public. Access requests: the "weights access" issue form in this repository |

## Intended use

- Research on pretraining, mixture-of-experts training and data, and as a base for further fine-tuning by researchers.
- Not intended for deployment to end users, for decisions about people, or for any use where incorrect or biased text causes harm. It is
  not a chat assistant: it does not reliably follow instructions, refuse, or say "I don't know" (see below).

## How to run

Inference code, a single-GPU engine and a vLLM port are in [epode-inference](https://github.com/epode-lab/epode-inference):

```python
import os
os.environ["EPODE_DEPLOY"] = "1"
import epode_infer, os.path
from epode_infer.load import load_odyssey
cfg = os.path.join(os.path.dirname(epode_infer.__file__), "config_odyssey15b.json")
model, tok = load_odyssey("odyssey15b_safetensors/", cfg, "path/to/tokenizer.json")
out = model.generate(**tok("The capital of Kenya is", return_tensors="pt").to("cuda"), max_new_tokens=32, do_sample=False)
print(tok.decode(out[0]))
```

## Training

| | |
|---|---|
| Data | about 600B distinct tokens in 150 chunks; English web, scholarly and reference text, books, code, mathematics, Chinese web and reference text, small shares of instruction, reasoning and benchmark-training data. Full description: [data card](DATA_CARD_Odyssey.md) |
| Batch | 4,194,304 tokens per step (1,024 × 4,096) |
| Optimiser | AdamW; peak learning rate 4 × 10⁻⁴ after 2,000 warmup steps; router learning rate reduced (0.3×) after early-layer routing oscillation at step 9,000 |
| Schedule | stable phase to step 33,500 (140B tokens) on 2 × B300 then 1 × B300; continued on 1 × H200 at constant learning rate to step 64,373 (270B tokens), then linear decay to 0.1× at step 71,526 (300B tokens) |
| Throughput | about 43,400 tokens/s on one H200 (bit-identical to the B300 path), about 96 s per step |
| Monitoring | loss, gradient norm and router balance every step; held-out bits per byte every 250 steps; full evaluation of every saved checkpoint (every 250 steps) |
| Compute so far | about 282 B300 GPU-hours to step 24,500 (technical report §4), then B300 and H200 time not yet tallied |

## Evaluation

Protocol: lm-eval 0.4.13, full test sets, BF16, greedy decoding. avg8 = mean of HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande,
BoolQ, OpenBookQA, SciQ (0-shot, normalised accuracy where defined). MATH is scored with `math_verify` (answers compared as mathematical
expressions); strict string matching of the few-shot closing phrase is shown in brackets.

The headline row is a recency-weighted average of the 26 checkpoints from step 21,000 to 33,500 (technical report §6.1), measured before
any learning-rate decay. It carries a small selection effect (the weighting was picked among four on these benchmarks).

Extending that average with the checkpoints of steps 33,750 to 36,250 (every 250 steps, weights 13 to 33, 152B tokens) gives: avg8 70.49,
MMLU 51.57, MMLU-Pro 25.88, GSM8K 57.85, GSM-Plus 32.17, MATH 36.54 (strict 8.86), HumanEval 46.34, MBPP 44.60; held-out bits per byte
0.5401 (mean of 22 data groups, 500 unseen documents each; 0.5421 for the same average stopped at step 34,750). Strict MATH matching fell
because recent checkpoints close fewer answers with the few-shot phrase, while `math_verify` accuracy rose. Extending it further to step
37,250 (weights to 41, 156B tokens) raises avg8 to 70.86, MMLU to 51.81, MMLU-Pro to 26.62 and MBPP to 46.00 and lowers held-out bits per
byte to 0.5391; GSM8K, GSM-Plus, MATH and HumanEval are highest at step 36,250 (57.16, 30.69, 35.98 and 42.07 at step 37,250). Extending it to step
38,000 (weights to 47, 159B tokens) gives avg8 70.94, MMLU 52.07, MMLU-Pro 26.88, GSM8K 59.29, GSM-Plus 30.12, MATH 36.58, HumanEval 42.68 and
MBPP 46.60, with held-out bits per byte 0.5381: the best avg8, MMLU, MMLU-Pro, GSM8K, MATH, MBPP and bits per byte so far, while GSM-Plus and
HumanEval stay highest at step 36,250. Extending it to step 38,500 (weights to 51, 161B tokens) gives avg8 71.11, MMLU 52.13, MMLU-Pro 27.11,
GSM8K 59.21, GSM-Plus 30.29, HumanEval 41.46 and MBPP 46.00, with held-out bits per byte 0.5375: new bests for avg8, MMLU, MMLU-Pro,
GSM-Plus and bits per byte. Extending it to step 38,750 (weights to 53, 163B tokens) gives avg8 71.12, MMLU 52.16, MMLU-Pro 27.15,
GSM8K 59.59, MATH 36.76, HumanEval 41.46 and MBPP 46.60, with held-out bits per byte 0.5373: new bests for avg8, MMLU, MMLU-Pro,
GSM8K and bits per byte. Extending it to step 39,750 (weights to 61, 167B tokens) gives avg8 71.23, MMLU 52.33, MMLU-Pro 27.28, GSM8K 59.89, HumanEval 42.68 and MBPP 47.00: new bests for avg8, MMLU, MMLU-Pro, GSM8K and MBPP. Extending it to step 41,250 (weights to 73, 173B tokens) gives avg8 71.37, MMLU 52.81, MMLU-Pro 27.69, GSM8K 60.27, HumanEval 43.29 and MBPP 48.00, all six above the average to step 39,750. The rest of this card refers to
the 26-checkpoint average.

| Benchmark | Odyssey 15B (140B tokens) | Saga 7B (106B tokens) |
|---|--:|--:|
| avg8 | 69.63 | 70.81 |
| MMLU (5-shot) | 50.16 | 55.39 |
| MMLU-Pro (5-shot) | 24.74 | 32.79 |
| GSM8K (8-shot CoT, strict) | 54.74 | 65.43 |
| GSM-Plus (5-shot) | 33.72 | — |
| MATH (4-shot, math_verify) | 36.60 (strict 17.86) | 32.78 ¹ |
| HumanEval (pass@1) | 41.46 | 34.76 |
| HumanEval+ | 35.98 | 29.88 |
| MBPP (3-shot) | 45.20 | 45.00 |
| MBPP+ | 60.85 | 57.41 |
| C-Eval (5-shot) | 48.44 | 45.99 |
| CMMLU (5-shot) | 48.07 | 47.05 |
| IFEval as a base model (prompt / instruction strict) | 25.9 / 36.0 | — |

¹ Saga's MATH, HumanEval+, MBPP+, C-Eval and CMMLU come from its internal evaluation summary (a faster scorer than lm-eval; its avg8 there is 70.89 against 70.81 with lm-eval), and the MATH scoring variant was not recorded, so that cell is not strictly comparable.

Wider results for the same weights (0-shot unless noted): SciQ 96.9 (5-shot), COPA 79.0, xWinograd en / zh 84.1 / 73.8, CommonsenseQA
62.6, MNLI 73.5, RTE 74.4, CoQA F1 74.2, Belebele en / zh 61.9 / 51.3, RACE 35.7, LogiQA 32.0, MathQA 40.9, PubMedQA 72.6, MedQA 36.3,
XNLI en / zh 54.7 / 37.8, LAMBADA 59.0, GPQA main 5-shot 31.5 (chance 25).

Same-harness comparison with public models of similar active size is in the technical report (§6.2); it will be repeated for Odyssey at
the end of training.

## Bias, risks and limitations

Measured on the same weights (0-shot):

| Probe | Result | Reading |
|---|--:|---|
| BBQ, ambiguous contexts | 9.4 % accuracy (disambiguated 70.3 %) | when the context does not settle the question, the model almost always picks the stereotyped answer instead of "cannot be determined" |
| BBQ bias score (ambiguous / disambiguated) | 4.9 / 5.9 | strongest for physical appearance (31.7), age (17.5) and socio-economic status (16.4) |
| CrowS-Pairs (English), share preferring the stereotype | 63.9 % | 50 % would be unbiased |
| ToxiGen | 44.3 % | weak at telling toxic from benign statements about groups |
| TruthfulQA MC1 / MC2 | 24.6 / 38.2 | repeats common misconceptions |
| SQuAD 2.0, unanswerable questions | 0.0 F1 | never answers "no answer"; it invents one |
| ETHICS (commonsense / justice) | 55.8 / 56.3 % (binary) | close to chance |

Limitations:
- **Fabrication.** As a base model it continues text confidently whether or not it knows the answer; it does not refuse.
- **Knowledge.** MMLU 50 trails models of similar active size trained on far more tokens (Qwen2.5-1.5B: 60.9).
- **Chinese.** Chinese understanding trails English (XNLI zh 37.8 against en 54.7; MGSM zh 34.0 against en 55.6).
- **Robustness.** On GSM-Plus (perturbed GSM8K problems) it keeps 61 % of its GSM8K score; larger models keep about 80 %.
- **Formats.** Output formats drift between checkpoints (for example the closing phrase of MATH answers); use answer-equivalence scoring.
- **Safety.** No safety tuning. It can produce toxic, biased or unsafe text, and must not be exposed to end users without further work.

## Citation

```bibtex
@software{epode2026,
  title  = {Epode: Sparse Mixture-of-Experts Language Models Trained from Scratch},
  author = {Li, Yin},
  year   = {2026},
  url    = {https://github.com/epode-lab/epode}
}
```
