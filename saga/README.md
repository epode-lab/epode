# Saga 7B

Sparse mixture-of-experts model, 6.93B total and 1.39B active parameters. Model cards:
[`docs/MODEL_CARD_Saga-7B.md`](../docs/MODEL_CARD_Saga-7B.md), [`docs/MODEL_CARD_Saga-7B-Instruct.md`](../docs/MODEL_CARD_Saga-7B-Instruct.md).

| Folder | Contents |
|---|---|
| [`pretraining/`](pretraining) | proxy configurations and architecture tests, data additions per phase (`data40`–`data42`), mid-training mixes (`mid39`, `mid40`, `mid41`), the stable continuation (`stable3`), chat-token slice (`chat/`), decontamination control (`abl42/`), full evaluation and item analysis of a checkpoint, weight averaging (`merge/`) |
| [`posttraining/`](posttraining) | chat SFT and preference training (`chat/`), the English chat model (`chat_en/`), code (`coder/`), progressive pruning (`prune/`), distillation into a dense 2B model (`dense2b/`) |

Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
