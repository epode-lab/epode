# Odyssey 15B

Sparse mixture-of-experts model, 15.1B total and 1.87B active parameters, trained from scratch (in training: 167B of 300B planned
tokens). Model card: [`docs/MODEL_CARD_Odyssey-15B.md`](../docs/MODEL_CARD_Odyssey-15B.md); data card:
[`docs/DATA_CARD_Odyssey.md`](../docs/DATA_CARD_Odyssey.md).

| Folder | Contents |
|---|---|
| [`configs/`](configs) | model shape and stage configurations (stable 4K, mid-training 8K, anneal 16K), training recipe, Hugging Face config templates |
| [`tokenizer/`](tokenizer) | construction and comparison of the 65,536-token byte-level BPE |
| [`data/`](data) | the data pipeline: sourcing, normalisation, filtering, deduplication, decontamination, mixing, and per-source builders |
| [`training/`](training) | training stack and kernels, run checks, mix switches, the router load-balancing fix, attention scaling for long context |
| [`evaluation/`](evaluation) | per-checkpoint evaluation harness, checkpoint averaging, EpodeCode, GPQA tasks, NLU and validation suites |
| [`experiments/`](experiments) | ablations and studies that informed the run |
| [`inference/`](inference) | pointer to the inference engine ([epode-lab/epode-inference](https://github.com/epode-lab/epode-inference)) |

Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
