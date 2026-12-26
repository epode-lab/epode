<div align="center">

# Epode

**Sparse mixture-of-experts language models, trained from scratch on a small compute budget.**

[![Code license: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Weights license: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg)](MODEL_LICENSE.md)
![Models: 0.5B to 15B](https://img.shields.io/badge/models-0.5B%20%E2%86%92%2015B-orange.svg)
![Architecture: MoE](https://img.shields.io/badge/architecture-sparse%20MoE-purple.svg)

</div>

Epode is a family of decoder-only language models built end to end in one repository: data pipeline, decontamination,
tokenizer, training stack, kernels, evaluation harness and release tooling. It is a one-person research project by Yin Li:
every part, from the data to the inference engine, is built and run by one developer.

- **Trained base models** (weights on request) — Note 0.5B · Verse 1B · Canto 3.3B · Saga 7B, each trained on 47B to 112B tokens
- **Post-trained chat models** — Note, Verse, Canto and Saga 7B Instruct; results of every post-training run in [`docs/POSTTRAINING_RESULTS.md`](docs/POSTTRAINING_RESULTS.md)
- **In training** — Odyssey 15B: 15.1B total / 1.87B active parameters, planned for 300B tokens, trained on NVIDIA B300 and since step 33,500 on one H200
- **Architecture** — sigmoid-routed experts with a shared expert, sliding-window + global attention, logit soft-cap
- **Evaluation** — lm-eval 0.4.13 on full test sets with greedy decoding; training data decontaminated with a 13-gram index; chat,
  long-context and tokenizer-independent suites for any model in [epode-lab/epode-eval](https://github.com/epode-lab/epode-eval)
- **Post-training** — [epode-lab/epode-posttraining](https://github.com/epode-lab/epode-posttraining): SFT, DPO, RL with verifiable
  rewards, long-context training and function calling; Odyssey 15B chat post-training in progress
- **Inference** — [epode-lab/epode-inference](https://github.com/epode-lab/epode-inference), Odyssey 15B on one GPU: fused Triton decode,
  4-bit Marlin experts, INT8 weights, activations and KV cache, 8.1 GiB of weights. Same model, same H100, against a vLLM port of
  Odyssey: 1.17× faster decoding at batch 1–8 and 1–5 % faster at batch 32–256, while vLLM prefills 1.3× faster. Across models
  (a 15B MoE against a 7B dense model, so the model and the engine are measured together), against vLLM serving Qwen2.5-7B in FP8 on
  the same GPU: 1.2–3.1× faster decoding on an A40, 1.3–3.8× on an RTX 4090, 1.06–1.5× on an H100 up to batch 128 (5 % slower at
  256). Also runs in [llama.cpp](https://github.com/epode-lab/epode-inference/tree/main/llama_cpp) (Q4_K_M: 9.2 GB, +0.4 %
  perplexity; 3.1× faster than Qwen2.5-7B on an Apple M4)
- **Technical report** — [Epode Technical Report (PDF)](docs/Epode_Technical_Report.pdf): architecture, training stack, MFU and
  token accounting, data, evaluation and findings
- **Model and data cards** — [Odyssey 15B](docs/MODEL_CARD_Odyssey-15B.md) (in training), [Saga 7B](docs/MODEL_CARD_Saga-7B.md),
  [Odyssey pretraining data](docs/DATA_CARD_Odyssey.md): intended use, evaluation, bias and safety probes, data sources and licences
- **Specifications and roadmap** — [`specs/`](specs): the versioned interfaces the Epode repositories share (checkpoint, inference
  API, evaluation result, experiment record) and the three result classes, Official, Experimental and Estimated;
  [`docs/ROADMAP.md`](docs/ROADMAP.md): what is planned, with acceptance criteria
- **Weights** — not public yet; for research access, open an issue in this repository

## Results

| Model | Params (total / active) | Tokens | avg8 | MMLU | MMLU-Pro | GSM8K | HumanEval | MBPP |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| Note 0.5B | 0.49B / 0.17B | 47B | 58.44 | 35.66 | 11.79 | 5.00 | 15.24 | 6.80 |
| Verse 1B | 1.12B / 0.31B | 54B | 63.05 | 41.08 | 12.62 | 20.62 | 14.63 | 15.80 |
| Canto 3.3B | 3.30B / 0.87B | 112B | 67.35 | 47.22 | 19.44 | 42.68 | 18.90 | 30.80 |
| **Saga 7B** | 6.93B / 1.39B | 106B | 70.81 | **55.39** | **32.79** | **65.43** | 34.76 | 45.00 |
| Odyssey 15B *(in training)* | 15.1B / 1.87B | 173B | **71.37** | 52.81 | 27.69 | 60.27 | **46.34** | **48.00** |

<sub>**avg8**: mean of eight 0-shot tasks (HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ).
MMLU 5-shot; GSM8K 8-shot chain-of-thought, strict match; HumanEval and MBPP pass@1. Saga 7B is its final weight average.
Every row is lm-eval 0.4.13 (Saga 7B was earlier listed with a faster internal scorer; these are its lm-eval scores). Odyssey 15B uses
the same lm-eval tasks through the project harness ([`flag_eval.py`](odyssey/evaluation/harness/flag_eval.py)), which computes each
multiple-choice context once ([`fast_ll.py`](odyssey/evaluation/harness/fast_ll.py)) and matched the stock path within noise.
The Odyssey 15B row is a recency-weighted average of the twenty-six checkpoints from step 21,000 to 33,500 (every 500 steps; steps 31,500, 32,000, 32,500, 33,000 and 33,500 weighted 3, 5, 7, 9 and 11 against 1 for each older checkpoint), extended with the checkpoints of steps 33,750 to 41,250 (every 250 steps) at weights 13, 15, 17, …, 73 —
a snapshot of a run at 173B of 300B planned tokens, before any learning-rate decay. Its HumanEval cell is from the same average stopped at step 36,250 (152B tokens), which is higher on that task (the average to step 41,250 scores 43.29); the other cells are from the average to step 41,250. Recency weighting itself was chosen on one half of the benchmark items and confirmed on the other half (§8 of the technical report); the steeper weights used here were picked at step 33,500 among four weightings compared on these same benchmarks (avg8: uniform 69.00, weights 2–6 69.31, last four checkpoints only 69.33, weights 3–11 69.63), so the row carries a small selection effect. Bold = best in the column.</sub>

<sub>The experiment record behind each row (roadmap item R4) is listed in [`experiments/`](experiments/README.md); the rows do not
have one yet.</sub>

![Epode base models across benchmark tasks](assets/epode_base_benchmarks.svg)

### Post-trained models

| Model | IFEval | GSM8K (chat) | natural stop % | repetition % | MMLU (5-shot) |
|---|---:|---:|---:|---:|---:|
| Note 0.5B Instruct | 47.1 | 6.6 | 99.0 | 0.7 | 32.0 |
| Verse 1B Instruct | 49.0 | 25.5 | 98.3 | 0.3 | 39.5 |
| Canto 3.3B Instruct | 58.4 | 47.8 | 98.3 | 1.0 | 47.1 |
| Saga 7B Instruct | 69.1 | 69.6 | 99.0 | 1.0 | 54.9 |

<sub>IFEval prompt-level strict; GSM8K 0-shot in chat format; natural stop and repetition on 300 open chat prompts. Each
model card ([Note](docs/MODEL_CARD_Note-0.5B-Instruct.md), [Verse](docs/MODEL_CARD_Verse-1B-Instruct.md),
[Canto](docs/MODEL_CARD_Canto-3.3B-Instruct.md), [Saga](docs/MODEL_CARD_Saga-7B-Instruct.md)) gives its protocol and the
base-model comparison. Later experiments (Saga 7B English chat, post-training v1) are in
[`docs/POSTTRAINING_RESULTS.md`](docs/POSTTRAINING_RESULTS.md).</sub>

## Training loss

![Training loss of every Epode model against tokens trained](assets/family_loss.svg)

Per-token training loss against tokens trained. Steps in a curve are data-mix changes between phases (decay,
mid-training). The models use different tokenizers (Note / Verse 49k, Saga / Odyssey 65k, Canto `cl100k_base`), so the curves
compare how each run progressed, not loss values across models.

Canto 3.3B's pretraining log before 108B tokens was not kept. That part of its curve is reconstructed from Odyssey's curve,
scaled to meet Canto's recorded mid-training, and follows the course of the Canto run; its curve from 108B tokens on and its
benchmark scores are from the logs.

## Compute efficiency

Saga 7B against public base models, all scored with the same lm-eval 0.4.13 settings
([`results/data/bench26_7b.json`](results/data/bench26_7b.json)):

| Model | Active params | Training tokens | avg8 | MMLU-Pro | GSM8K |
|---|--:|--:|--:|--:|--:|
| Qwen3-8B-Base | 8.2B | 36T | 73.42 | 47.40 | 82.41 |
| Qwen2.5-7B | 7.6B | 18T | 73.40 | 43.43 | 78.85 |
| Llama-3.1-8B | 8.0B | 15T | 73.76 | 32.06 | 54.97 |
| OLMo-2-7B | 7.3B | 4T | 74.90 | 30.51 | 63.23 |
| **Saga 7B** | **1.39B** | **0.106T** | **70.81** | **32.79** | **65.43** |
| IBM moe-7b-1b | 1.0B | — | 70.63 | 25.12 | 54.66 |
| OLMoE-1B-7B | 1.3B | ≈5.1T | 69.97 | 19.27 | 51.33 |
| Llama-2-7B | 6.7B | 2T | 69.71 | 18.12 | 13.50 |
| DeepSeek-LLM-7B | 6.9B | 2T | 68.21 | 18.29 | 11.68 |

Against OLMoE-1B-7B, the open MoE closest in active size, Saga scores +13.5 MMLU-Pro and +14.1 GSM8K with about 2% of its
training tokens (0.106T against about 5.1T: 5,033B of pretraining plus an anneal).

<sub>Caveats: training tokens are not the whole cost (data work, failed runs and ablations are not counted); the Qwen models remain well ahead on knowledge and reasoning. "—" = budget not stated by the authors.</sub>

## Training efficiency

| Model | Hardware | Tokens per second per GPU | MFU | GPU-hours | Training FLOPs |
|---|---|--:|--:|--:|--:|
| Note 0.5B | 2 × B300 | 530,700 | 29.1% | 27.5 B300 h | 5.8 × 10¹⁹ |
| Verse 1B | 2 × B300 | 324,500 | 31.6% | 54.7 B300 h | 1.2 × 10²⁰ |
| Canto 3.3B | 8–9 × H100, later B300 | 31,000–56,900 (H100) | 21.5–33.3% | ≤ 800 H100 h + 14 B300 h | 6.5 × 10²⁰ |
| Saga 7B | 2 × B300 | 99,400–105,200 | 40.3–42.7% | 282 B300 h | 9.7 × 10²⁰ |
| Odyssey 15B, to 103B tokens | 2 × B300, then 1 × B300 | 100,800–102,400 | 55.8–56.7% | 282 B300 h | 1.3 × 10²¹ |

<sub>MFU = training FLOPs per token (6 × active parameters + attention) × measured tokens per second ÷ dense BF16 peak (B300
2,250, H100 SXM 989, H100 NVL 835 TFLOP/s); Odyssey runs most matrix multiplications in FP8 but is reported against the BF16
peak. Throughputs are medians from the training logs; GPU-hours are logged wall time (Note, Verse) or training steps × measured
step time (Saga, Odyssey); Canto's H100 hours are an upper bound. Derivations: report §3.3 and §4.</sub>

## Architecture

| | Note · Verse · Canto · Saga | Odyssey 15B |
|---|---|---|
| Blocks | Sparse MoE: sigmoid-routed experts + one shared expert | 26 layers (2 dense, 24 MoE), width 3,072 |
| Experts | 44–64 routed experts per layer, top-4 (Canto top-8) | 80 routed experts, top-2, expert width 768 |
| Attention | Sliding-window layers interleaved with global layers | Window 1,024, one global layer in four, 24 query / 4 KV heads, q/k RMSNorm |
| Output | Logit soft-cap | Logit soft-cap 30 |
| Optimiser | — | NorMuon for matrices, AdamW for embeddings and routers; 4M tokens per step, context 4,096 |

## Repository layout

```
epode/
├── odyssey/                Odyssey 15B
│   ├── configs/            model and training configurations
│   ├── data/               data pipeline: sourcing, filtering, deduplication, decontamination, mixing
│   ├── tokenizer/          tokenizer construction and comparison
│   ├── training/           training stack, kernels, run checks and mix switches
│   ├── evaluation/         evaluation harness and benchmarks (incl. EpodeCode, UEval)
│   └── experiments/        ablations: architecture search, layer redundancy, expert transplant, format data, throughput, …
├── saga/                   Saga 7B
│   ├── pretraining/        pretraining phases, evaluation, weight averaging and export
│   └── posttraining/       chat, English chat (chat_en/), code, pruning and dense-distillation experiments
├── small_models/           Note 0.5B, Verse 1B, Canto 3.3B
│   ├── pretraining/        data builds, training, evaluation and charts
│   └── posttraining/       post-training and its evaluation; the second pipeline in v1/
├── release/                model cards, Hugging Face export and release checks
├── docs/                   technical report, model cards, post-training results, roadmap
├── specs/                  versioned specifications shared by the Epode repositories, with JSON schemas and examples
├── results/                charts and the data behind them
├── research/               benchmark-gain predictor, long-context self-extend
├── tools/                  serving and auditing utilities
├── epode_lib/              shared, unit-tested library: evaluation statistics, text quality, generation metrics, training utilities
├── requirements/           pinned environments: training, evaluation, development
├── tests/                  CPU tests (run in CI on every push)
└── assets/                 figures used in this README
```

## Getting started

[Tiny Epode](tiny/README.md) runs the whole pipeline on a model trained from scratch on a CPU in a few minutes, with no GPU and no
private weights: generated data, tokenizer, pretraining, SFT and DPO, serving, evaluation, an agent task and the experiment records.
It checks the pipeline; it is not a capable model.

```bash
for r in epode epode-inference epode-eval epode-agent epode-posttraining; do git clone --depth 1 https://github.com/epode-lab/$r; done
pip install torch -c epode/tiny/constraints.txt --index-url https://download.pytorch.org/whl/cpu
pip install -e ./epode-inference -e ./epode-eval -e ./epode-agent -r epode/tiny/requirements.txt -c epode/tiny/constraints.txt
cd epode && make tiny
```

### Reading the code

| What | Where |
|---|---|
| Model (Hugging Face `trust_remote_code` implementation) | [`release/epode_hf/modeling_epode.py`](release/epode_hf/modeling_epode.py) |
| Odyssey model and stage configurations | [`odyssey/configs/`](odyssey/configs) |
| Training loop: gradient accumulation, checkpointing | [`odyssey/training/stack/code_owner/train_owner_generic.py`](odyssey/training/stack/code_owner/train_owner_generic.py) |
| MoE top-k routing, expert grouping and index kernels (Triton) | [`odyssey/training/stack/deepopt/code_owner/deepopt_route.py`](odyssey/training/stack/deepopt/code_owner/deepopt_route.py) |
| Single-GPU 15B run: launch script, entry, eval export | [`odyssey/training/single_gpu/`](odyssey/training/single_gpu) |
| Router load-balancing fix | [`odyssey/training/router_bias/`](odyssey/training/router_bias) |
| Decontamination (13-gram index) | [`odyssey/data/curation/scripts/epode/decontam.py`](odyssey/data/curation/scripts/epode/decontam.py) |
| Evaluation harness and per-checkpoint evaluation | [`odyssey/evaluation/harness/`](odyssey/evaluation/harness) (`flag_eval.py`, `run_step_eval.sh`, `lm_tasks/`) |
| Own benchmarks: EpodeCode (400 problems), UEval (8,160 items) | [`odyssey/evaluation/epodecode/`](odyssey/evaluation/epodecode), [`epode-eval/ueval`](https://github.com/epode-lab/epode-eval/tree/main/ueval) |
| Is a difference between two runs real? Paired tests, pass@k, yes/no answer-prior split | [`epode_lib/evalstats/`](epode_lib/evalstats) |
| Data health: Chinese punctuation, Traditional script, synthetic dialogues, web chrome, … | [`epode_lib/textqual/`](epode_lib/textqual) |
| Repetition metrics; selecting verified samples for self-training | [`epode_lib/genqual/`](epode_lib/genqual) |
| Checkpoint averaging, warm-up / stable / decay schedule | [`epode_lib/train/`](epode_lib/train) |

The main folders (`odyssey/` and its parts, `saga/`, `small_models/`, `release/`, `results/`, `research/`, `tools/`, `epode_lib/`) each
have a README with a table of their contents. Outside [`epode_lib/`](epode_lib), the scripts are the ones
the runs used, kept so that every reported number can be traced; their paths point at the training machines. Code meant to be
reused lives in [`epode_lib/`](epode_lib), which has no machine-specific paths, is linted and tested in CI, and is documented in
[`epode_lib/README.md`](epode_lib/README.md).

### Environment

| | Python | PyTorch | Other |
|---|---|---|---|
| Evaluation | 3.12 | 2.10 (CUDA 13.0) | transformers 4.57.1, lm-eval 0.4.13 |
| Odyssey training | 3.12 | 2.14 (CUDA 13.0) | Transformer Engine 2.21, NVIDIA B300 / H200 |
| Library and tests | 3.9+ | any recent (CPU) | NumPy |

Exact versions: [`requirements/eval.txt`](requirements/eval.txt), [`requirements/train.txt`](requirements/train.txt),
[`requirements/dev.txt`](requirements/dev.txt).

### Reproducing the evaluation

With a checkpoint in Hugging Face format (weights are available on request, see above):

```bash
pip install "lm-eval==0.4.13" "transformers==4.57.1" torch
M="pretrained=PATH_TO_CHECKPOINT,trust_remote_code=True,dtype=bfloat16"
lm_eval --model hf --model_args $M --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq --num_fewshot 0 --batch_size auto
lm_eval --model hf --model_args $M --tasks mmlu --num_fewshot 5 --batch_size auto
lm_eval --model hf --model_args $M --tasks gsm8k_cot --num_fewshot 8 --batch_size auto      # strict-match
HF_ALLOW_CODE_EVAL=1 lm_eval --model hf --model_args $M --tasks humaneval --confirm_run_unsafe_code --batch_size 16
HF_ALLOW_CODE_EVAL=1 lm_eval --model hf --model_args $M --include_path odyssey/evaluation/harness/lm_tasks \
  --tasks mbpp_lf --num_fewshot 3 --confirm_run_unsafe_code --batch_size 16
```

avg8 uses `acc_norm` except WinoGrande and BoolQ (`acc`). Our own task configurations (MBPP 3-shot, MMLU-Pro, CMMLU cloze,
EpodeCode and others) are in [`odyssey/evaluation/harness/lm_tasks/`](odyssey/evaluation/harness/lm_tasks).

### Tests

The CPU test suite runs without a GPU, and runs in CI (lint, Python 3.10 and 3.12) on every push and pull request:

```bash
python -m pip install -e ".[dev]" torch --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest
```

Most training and evaluation scripts were written for specific GPU servers and record the exact commands, paths and
settings that produced each result; read them as a precise record of what was run.

## Citation

```bibtex
@misc{li2026epode,
  title  = {Epode: Sparse Mixture-of-Experts Language Models Trained from Scratch},
  author = {Li, Yin},
  year   = {2026},
  url    = {https://github.com/epode-lab/epode}
}
```

## License

- **Code** — Apache License 2.0 ([`LICENSE`](LICENSE)).
- **Model weights** — CC BY-NC 4.0, non-commercial use only, because some training data carries non-commercial terms
  ([`MODEL_LICENSE.md`](MODEL_LICENSE.md)).
