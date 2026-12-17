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
- name: Saga-7B-Base
  results:
  - task: {type: text-generation}
    dataset: {name: avg8 (HellaSwag, ARC-C, ARC-E, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ; 0-shot), type: custom}
    metrics: [{type: accuracy, value: 70.81, name: mean accuracy}]
  - task: {type: text-generation}
    dataset: {name: MMLU (5-shot), type: cais/mmlu}
    metrics: [{type: accuracy, value: 55.39}]
  - task: {type: text-generation}
    dataset: {name: MMLU-Pro (5-shot), type: TIGER-Lab/MMLU-Pro}
    metrics: [{type: accuracy, value: 32.79}]
  - task: {type: text-generation}
    dataset: {name: GSM8K (8-shot chain-of-thought, strict match), type: openai/gsm8k}
    metrics: [{type: exact_match, value: 65.43}]
  - task: {type: text-generation}
    dataset: {name: HumanEval (0-shot, pass@1), type: openai/openai_humaneval}
    metrics: [{type: pass@1, value: 34.76}]
  - task: {type: text-generation}
    dataset: {name: MBPP (3-shot, pass@1), type: google-research-datasets/mbpp}
    metrics: [{type: pass@1, value: 45.00}]
---

# Saga 7B (base)

Saga 7B is the largest completed model of the Epode family: a sparse mixture-of-experts base model for English, Chinese, code and
mathematics, trained from scratch on 106B tokens. It is a **base model** (no instruction, preference or safety tuning).

## Model details

| | |
|---|---|
| Architecture | decoder-only transformer, 24 layers (2 dense + 22 MoE), width 2,048 |
| Parameters | 6.93B total, 1.395B active per token |
| Experts | 44 routed experts (width 1,024), top-4 by sigmoid score, plus one shared expert (width 2,048) |
| Attention | grouped-query attention, 16 query / 4 key-value heads of 128 dims; sliding window of 1,024 tokens with full attention every fourth layer |
| Output | logits soft-capped at 30 |
| Vocabulary / context | 65,536 tokens / 4,096 tokens |
| Released weights | the weight average "x24q" of the final mid-training stage (technical report §4) |
| Developer | Yin Li (Epode), School of Computer Science, University of Birmingham; contact via GitHub issues |
| Licence | weights, if released: CC BY-NC 4.0 ([`MODEL_LICENSE.md`](../MODEL_LICENSE.md)); some training sources allow non-commercial use only |
| Weights | not yet public; access requests through the "weights access" issue form |

## Intended use

Research on efficient pretraining and mixture-of-experts models, and as a base for research fine-tuning. Not for deployment to end users
or for decisions about people.

## Training

| Stage | Tokens |
|---|--:|
| Main run including decay (1,048,576 tokens per step) | 79.16B |
| mid39 (1,500 steps) | 1.57B |
| stable3 continuation (8,000 steps) | 8.39B |
| mid41 to step 24,000 (16,000 steps); released weights = weight average | 16.78B |
| **Total in the released lineage** | **105.89B** |

Compute: about 9.7 × 10²⁰ training FLOPs, about 282 B300 GPU-hours (from step counts and measured step time). Data: knowledge-dense English
web text (FineWeb-Edu, DCLM, Nemotron-CC subsets), reference text, books, code, mathematics and Chinese web and encyclopedic text, with
document-level quality filtering, deduplication and 13-gram decontamination against 120 evaluation sets (technical report §5).

## Evaluation

lm-eval 0.4.13, full test sets, greedy decoding, BF16.

| Model | Training tokens | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval |
|---|--:|--:|--:|--:|--:|--:|
| Qwen2.5-7B | 18T | 73.40 | 74.28 | 43.43 | 78.85 | 57.32 |
| Llama-3.1-8B | about 15T | 73.76 | 65.08 | 32.06 | 54.97 | 34.76 |
| OLMo-2-7B (1124) | 4T | 74.90 | 62.85 | 30.51 | 63.23 | 14.02 |
| **Saga 7B** | **0.106T** | **70.81** | **55.39** | **32.79** | **65.43** | **34.76** |
| OLMoE-1B-7B (MoE, 1.3B active) | about 5.1T | 69.97 | — | 19.27 | 51.33 | — |
| Llama-2-7B | 2T | 69.71 | 45.82 | 18.12 | 13.50 | 13.41 |

All rows were scored with the same runner (technical report §6.2). MBPP (3-shot) is 45.00. Held-out bits per byte: 0.684 on our main
held-out set (code 0.530, English 0.698, maths 0.371, Chinese 1.137), 0.962 on Paloma validation with documents capped at 5,000 bytes.

**Disclosure.** Saga's mid-training contained generated items in BIG-Bench-Hard task formats, so BBH is not reported for Saga. Small shares
of its mixtures contain evaluation-format questions built from the training splits of ARC, SciQ, OpenBookQA, RACE, MedMCQA, GSM8K, MATH
and others, so scores on those benchmarks partly reflect format familiarity (technical report §5.3).

## Bias, risks and limitations

- **Not measured yet:** bias and toxicity probes (BBQ, CrowS-Pairs, ToxiGen) and truthfulness were not run on Saga 7B. The same base-model
  behaviour measured on Odyssey 15B ([model card](MODEL_CARD_Odyssey-15B.md)) should be assumed: stereotyped answers in ambiguous contexts,
  no refusal, confident fabrication.
- Commonsense-heavy benchmarks (HellaSwag especially) trail models trained on trillions of tokens.
- GPQA is near chance (main 0-shot 28.1).
- No safety tuning: it can produce toxic, biased or unsafe text.

## Citation

```bibtex
@software{epode2026,
  title  = {Epode: Sparse Mixture-of-Experts Language Models Trained from Scratch},
  author = {Li, Yin},
  year   = {2026},
  url    = {https://github.com/epode-lab/epode}
}
```
