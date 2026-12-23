# Odyssey data

| Folder | Contents |
|---|---|
| [`pipeline/`](pipeline) | the main pipeline: normalised shards, document filters, MinHash and exact deduplication, 13-gram decontamination, LLM-judge audits, quality scoring, synthetic-data checks, token reels and mixes |
| [`curation/`](curation) | sample-based quality scoring and the decontamination index ([`scripts/epode/decontam.py`](curation/scripts/epode/decontam.py)) |
| [`mix_audit/`](mix_audit) | audits of a training mix: decoded samples from every group, topic classification, reweighting |
| [`encyclopedia/`](encyclopedia), [`knowledge/`](knowledge), [`humanities/`](humanities) | reference and knowledge sources: pilots, audits and registration |
| [`instruct/`](instruct) | instruction and dialogue sources rendered as plain text for pretraining |
| [`math/`](math) | the mathematics batch |
| [`news_books/`](news_books) | news and books top-up (CC-News, public-domain books, Simplified-Chinese conversion) |
| [`synthetic/`](synthetic) | candidate synthetic sets: samples, scoring against sources already in training, decontamination checks |
| [`sources_300b.py`](sources_300b.py) | licence registry of the sources added for the 300B-token continuation |

Every source, licence and mix share is listed in the data card, [`docs/DATA_CARD_Odyssey.md`](../../docs/DATA_CARD_Odyssey.md). Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
