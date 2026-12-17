# Data card: Odyssey 15B pretraining data

Status: 17 December 2026, during training (step about 34,000 of 71,526). Numbers come from the chunk manifests (`CHUNK.json`) and the mix
files used by the trainer; nothing is estimated unless marked. This card follows the structure of *Datasheets for Datasets* (Gebru et al.)
and the data items of the Model Openness Framework.

## 1. Summary

| | |
|---|---|
| Model | Odyssey 15B (sparse MoE, 15.1B total / 1.9B active parameters), base model |
| Tokenizer | BPE with regex pre-tokenisation, 65,536 tokens |
| Tokens per step | 4,194,304 (1,024 sequences × 4,096 tokens) |
| Trained so far | about 143B tokens (step 34,060, 17 Dec 2026) |
| Planned | 300B tokens (step 71,526): constant learning rate to 270B, linear decay over the last 30B |
| Current mix | v1.5b, 149 chunks in 41 groups, used from step 34,250 |
| Distinct tokens in the current mix's chunks | about 600B (large web groups are sampled at well under one pass; small, high-value groups are repeated) |
| Languages | English about 69 % of the mix (including most mathematics), Chinese about 16 %, source code about 15 % |
| Data not released | the processed training data is not redistributed. Sources are listed below so that the corpus can be rebuilt from them |

## 2. Composition (mix v1.5; v1.5b used from step 34,250 is the same without the 0.20 % KELM chunk, whose share went to nemohq)

Share = fraction of training tokens drawn from the group. Tokens = size of the group's chunks after filtering (one pass).

| Group | Share | Tokens | Main sources |
|---|--:|--:|---|
| sci | 13.00 % | 37.4B | peS2o scholarly text 31.2B, FinePDFs-Edu (English, top 35 %) 2.6B, arXiv 2.6B |
| nemohq | 11.81 % | 154.0B | Nemotron-CC v1 high-quality 134.8B, v2.1 15.6B, v2 3.5B |
| math_web | 10.60 % | 39.1B | Nemotron-CC-Math 4+ 28.3B, OpenWebMath 5.1B, FineMath 4+ / 3+ 8.2B |
| zh | 10.00 % | 133.6B | CCI4.0 Chinese 56.8B, Ultra-FineWeb Chinese 32.7B, CCI3-HQ 24.7B, IndustryCorpus2 Chinese 8.7B, SkyPile 6.9B |
| code_src | 9.10 % | 41.3B (filtered) | The Stack v2 (educational subset) 42.5B, StarCoder data 10.0B |
| fwedu4 | 7.03 % | 18.5B | FineWeb-Edu, score ≥ 4 |
| books | 5.70 % | 7.9B | digitised library books from a library collection, used under the provider's access terms and not redistributed |
| en_ref | 5.50 % | 9.2B | FineWiki English 6.8B, USPTO patents 1.2B, Wikidata facts as text (KELM, concatenated) 0.34B, smaller reference sets |
| zh_ref | 5.00 % | 8.8B | FinePDFs Chinese 4.1B, Chinese reference text 3.6B, FineWiki / Wikipedia Chinese 1.8B |
| code | 4.50 % | 72.4B | Nemotron-CC code pages 72.4B, small competitive-programming sets |
| se | 4.00 % | 12.3B | StackExchange |
| math_syn | 3.50 % | 34.4B | model-written maths: Nemotron-CC-Math MIND rewrites 32.5B, Nemotron maths textbooks 21.4B, Swallow-Math v2 9.3B |
| ref_long | 1.60 % | 3.7B | Project Gutenberg 3.0B, open-access books (DOAB, Pressbooks, LibreTexts) 0.7B |
| wiki | 1.50 % | 3.7B | English Wikipedia |
| code_syn | 1.50 % | 8.6B | model-written code: Nemotron code concepts 6.6B, Swallow-Code v2 2.0B |
| chat | 0.90 % | 2.0B | open instruction and conversation sets (SmolTalk, Tülu 3 subsets, UltraChat, OpenCoder instructions, Chinese instruction sets) |
| zh_edited | 0.90 % | 0.8B | People's Daily articles 1978–2025, Chinese school textbooks |
| web_misc | 0.50 % | 4.1B | IndustryCorpus2 English |
| fmt_follow, ifcons | 1.00 % | 2.6B | our own formatting and instruction-consistency documents |
| en_textbook | 0.50 % | 0.2B | LibreTexts textbook chapters |
| dclm | 0.30 % | 3.1B | DCLM-Baseline high-quality slice |
| concise_reason | 0.30 % | 1.0B | short worked solutions |
| reason | 0.29 % | 0.2B | program-generated, program-verified reasoning exercises (our own generator; held-out seeds excluded) |
| bench_train | 0.19 % | 0.08B | training splits of evaluated benchmarks, see §5 |
| en_longread | 0.16 % | 0.1B | GAO/CRS reports with summaries, Encyclopaedia Britannica 1911 |
| reading | 0.13 % | 0.1B | HotpotQA, MuSiQue, SQuAD 2.0, CMRC 2018, C3 (training splits) |
| news | 0.12 % | 0.3B | CC-News |
| smaller groups | 0.40 % | 0.9B | human-written maths (MathNet, AoPS, NaturalProofs, MATH train solutions), algorithms (Codeforces with editorials, LeetCode explanations, OI Wiki, TheAlgorithms), classical Chinese, AQuA-RAT, NLI and paraphrase training sets, ECQA and e-SNLI explanations, StrategyQA, verified model solutions (§4) |

Earlier phases (steps 0–33,500) used the mixes described in the technical report (§5.1); the main changes since are the 300B mix
(v1.0, 16 Dec) and four additions: v1.3 (reading, logic, semantics, classical Chinese), v1.4 (verified model solutions), v1.5 (all benchmark
training splits in several answer formats, ECQA and e-SNLI explanations, textbook share 0.25 → 0.5 %), v1.5b (KELM text removed).

## 3. Collection and processing

- **Origin.** Public datasets downloaded from their official hosts; no web crawling of our own; no private or purchased data.
- **Quality filtering.** Document-level classifiers and scores published with the sources (FineWeb-Edu, DCLM, Nemotron-CC quality buckets),
  a calibrated version of the Gopher repetition rules, and targeted removal of junk families (unit converters, gambling and hosting spam,
  spun text, navigation chrome). In December 2026 the maths and code chunks were filtered again per document (6–7 % of maths removed:
  lesson-plan shells, quiz-page chrome; code: stub, generated and licence-only files, data dumps), and the model-written maths chunks were
  rebuilt without their synthetic dialogue templates.
- **Deduplication.** Exact and paragraph-level deduplication within and across chunks.
- **Chinese text.** Punctuation repaired (half-width to full-width next to CJK characters) in all Chinese chunks; word-segmented sources
  are re-joined.
- **Decontamination.** Every curated chunk is scanned against a 13-gram index of the test material of 120 evaluation sets; a document
  sharing one 13-gram (or a run of 25 CJK characters) with an evaluated item is dropped. Program-generated data is produced by our own
  generators and is not scanned.
- **Held-out data.** Frozen held-out sets per group (bits-per-byte monitoring) are excluded from training.
- **Sampling.** Each chunk is read in a fixed hashed order; read positions are carried across restarts, so no document is repeated within a
  pass and a restart does not reshuffle.

## 4. Generated and synthetic data

| Kind | Groups | How it was made | Checks |
|---|---|---|---|
| Model-written text from the sources' publishers | math_syn, code_syn, part of nemohq | written by the publishers' models (Nemotron, Qwen, gpt-oss and others per the source cards) | sampled and read; dialogue templates removed |
| Our formatting documents | fmt_follow, ifcons | templates over public text | 19 % of one chunk removed in Dec 2026 (copy tasks with half-width Chinese punctuation) |
| Program-generated reasoning | reason | our own generators (algebra, ordering, state tracking, code tracing, truth tables, syllogisms, conditions), answers computed by the program | held-out generator seeds excluded |
| Verified model solutions | rl_verified | the model's own sampled solutions to training problems (MATH, GSM8K, MBPP, our function tasks), kept only when the answer matches the reference or the hidden tests pass; 1–4 per problem, shortest first | 13-gram decontamination dropped 251 documents (rewrites of MATH test problems) |

A candidate source was rejected on 17 Dec 2026 after reading samples: the KELM generated corpus (Wikidata triples verbalised by T5) in its
raw form contained facts absent from the triples, broken characters and unnatural sentences. An earlier, concatenated KELM build (0.34B
tokens, 0.20 % of mix v1.5) had passed the quality gate in December; a re-audit the same day found the same failure modes (broken
characters in 4 of 14 sampled documents, wrong facts, contradictory values for one entity, "X is a human being"), so it is removed
from step 34,250 (mix v1.5b); before that it was trained at 0.1–0.2 % of tokens from step 29,500.

## 5. Benchmark training splits (disclosure)

The mix contains the **training** splits (never the evaluated splits) of benchmarks we report. Scores on these benchmarks are therefore
**not zero-shot** for checkpoints trained on them, and partly reflect familiarity with the format.

- From step 33,500 (mix v1.3): ARC-Easy/Challenge, OpenBookQA, SciQ, PIQA, HellaSwag, WinoGrande, BoolQ, CommonsenseQA, COPA, WSC, WiC, RTE,
  CoLA, ANLI, SWAG, RACE, SQuAD 2.0, DROP, CoQA, TriviaQA, Natural Questions, LogiQA, LogiQA 2.0, MuTual, MedQA, MedMCQA, HeadQA,
  PubMedQA, MathQA, MNLI (sample), MATH (training solutions), GSM8K and MBPP (verified model solutions to the training problems).
- From step 34,250 (mix v1.5), additionally: GSM8K human-written solutions, MBPP, SST-2, MRPC, QNLI, QQP, CB, MultiRC, ETHICS, WebQuestions,
  XStoryCloze (English and Chinese), XNLI Chinese, PAWS-X Chinese; and all of the above rewritten in several answer formats
  (the evaluation's own prompt for about 30 %, otherwise lettered options, option lists, "The answer is …", Q/A, Chinese scaffolds, and for
  a minority of tasks a short human-written rationale before or after the answer).
- Training documents that share text with an evaluated split were removed (8.7 % of the v1.5 benchmark documents).
- Before step 33,500 the mixes contained a smaller debiased question pool built from training splits (technical report §5.3).

Benchmarks without a training split (MMLU, MMLU-Pro, C-Eval, CMMLU, GPQA, HumanEval, TruthfulQA, IFEval, GSM-Plus) are zero-shot in this
sense, subject to the usual caveat that web text may contain paraphrases of public test items.

## 6. Licences

The model is not released for commercial use; several sources allow research use only or carry their own access terms. Licence families
of the 67 web-scale sources in our registry (`epode_lib.provenance`):

| Family | Sources | Examples |
|---|--:|---|
| Public domain | 1 | Project Gutenberg |
| Permissive (Apache-2.0, MIT) | 12 | Ultra-FineWeb, Swallow-Math/Code v2, NuminaMath |
| Attribution (ODC-By, CC-BY) | 26 | FineWeb-Edu, DCLM, FineMath, FinePDFs, TxT360 subsets, Nemotron textbooks |
| Share-alike (CC-BY-SA) | 4 | Wikipedia (en, zh), StackExchange |
| Per item | 4 | peS2o, arXiv, The Stack v2, Tülu 3 |
| Custom terms or access agreements | 17 | Nemotron-CC family (NVIDIA data agreements), CCI3/CCI4 and IndustryCorpus2 (BAAI user agreements), SkyPile (Skywork licence), StarCoder data (The Stack terms) |
| Not yet resolved | 3 | DOAB, Pressbooks, LibreTexts from Common Pile (CC variants not recorded per item) |

The sources added for the 300B continuation have their own registry, `odyssey/data/sources_300b.py` (checked the same way; 19 of its 39
entries are flagged: licence not yet confirmed, site or provider terms, or research use only). In short: the library-book collection
(custom access terms, not redistributable), People's Daily and Chinese school textbooks (licence unclear;
to be removed before any commercial release), ECQA (licence not stated by the authors; CDLA-Sharing-1.0 per its Hugging Face mirror),
e-SNLI (MIT), KELM (CC BY-SA 2.0), benchmark training splits (each under its dataset licence: CC-BY / CC-BY-SA / MIT / Apache for most;
LogiQA 2.0 CC BY-NC-SA). Open items: the Nemotron-CC v1 terms are marked "to confirm"; model-written sources may also carry the terms of
the model that wrote them.

## 7. Known issues

- Chinese web text still contains some WeChat boilerplate (about 0.5 % of Chinese documents) and form shells in reference text (4–5 % in two
  chunks); scheduled for removal before the annealing phase.
- Some PDF-derived text is garbled, and some web code pages keep forum chrome.
- The Nemotron-CC buckets contain a small amount of NSFW text that the source filters did not remove.
- English dominates: Chinese is 16 % of the mix; the base model's Chinese understanding trails its English (technical report §6, model card).
- The data reflects the biases of web text, books and the sources' own filters; we measured bias on the model, not on the data
  (model card, "Bias, risks and limitations").

## 8. Maintenance

Every mix change is recorded with its file hash, the step at which it took effect, and the chunks added or removed. Chunks are never
edited in place after they enter a mix; replacements get new names. Questions and removal requests: open an issue in this repository.
