"""Licence registry for the sources added for Odyssey's 300B-token continuation (December 2026): curated reference and reasoning
sets, benchmark training splits, human-written explanations and their earlier companions. Read, never executed, by
``python -m epode_lib.provenance odyssey/data/sources_300b.py``; the web-scale sources are in pipeline/code/sources.py.

Licences are copied from the source pages where they were stated; anything not verified is marked "to confirm" so that the
checker reports it. "chunk" names the training chunk that carries the source."""

S = {
    # reference, books, long reads
    "library_books": dict(repo="institutional library book collection (not redistributed)", chunk="books_c*", lang="en",
                          license="custom access terms of the provider (not redistributable)"),
    "libretexts_chapter": dict(repo="princeton-nlp/TextbookChapters", chunk="entb_c000", lang="en", license="CC (LibreTexts per-book licences; to confirm)"),
    "govreport": dict(repo="ccdv/govreport-summarization", chunk="enlr_c000", lang="en", license="public domain (US government works)"),
    "eb1911": dict(repo="Encyclopaedia Britannica 1911 (Wikisource transcription)", chunk="enlr_c000", lang="en", license="public domain"),
    "peoples_daily": dict(repo="People's Daily articles 1978-2025", chunk="zhed_c000", lang="zh",
                          license="unclear (to confirm); remove before any commercial release"),
    "zh_textbooks": dict(repo="Chinese school textbooks", chunk="zhed_c000", lang="zh", license="unclear (to confirm); remove before any commercial release"),
    "kelm2": dict(repo="google-research-datasets/KELM-corpus (concatenated per entity)", chunk="kelm2_c000", lang="en", license="cc-by-sa-2.0",
                  note="model-written (T5) verbalisation of Wikidata; re-audit 2026-12-17 found invented facts and broken characters; removed from mix v1.5b (step 34,250)"),
    # mathematics and algorithms, human-written
    "mathnet": dict(repo="MathNet olympiad problems with official solutions", chunk="mathh_c000", lang="en", license="cc-by-4.0"),
    "naturalproofs": dict(repo="wellecks/naturalproofs", chunk="mathh_c000", lang="en", license="mixed per source (ProofWiki CC BY-SA; to confirm)"),
    "aops_filtered": dict(repo="AoPS forum solutions (filtered)", chunk="mathh_c000", lang="en", license="site terms (to confirm)"),
    "math_train_solutions": dict(repo="EleutherAI/hendrycks_math (train)", chunk="matht_c000", lang="en", license="mit"),
    "aqua_rat": dict(repo="deepmind/aqua_rat", chunk="mathmc_c000", lang="en", license="apache-2.0"),
    "codeforces_editorials": dict(repo="Codeforces problems with accepted solutions and editorials (before 2023-05)", chunk="algo_c000", lang="en",
                                  license="site terms, per item (to confirm)"),
    "leetcode_explained": dict(repo="LeetCode problems with explanations (before 2023-05)", chunk="algo_c000", lang="en", license="site terms, per item (to confirm)"),
    "thealgorithms": dict(repo="TheAlgorithms/Python, TheAlgorithms/C-Plus-Plus", chunk="algo_c000", lang="code", license="mit"),
    "oi_wiki": dict(repo="OI-wiki/OI-wiki", chunk="algo_c000", lang="zh", license="cc-by-sa-4.0"),
    "cp_algorithms": dict(repo="cp-algorithms/cp-algorithms", chunk="algo_c000", lang="en", license="cc-by-sa-4.0"),
    # reading, logic, semantics (training splits)
    "squad2_train": dict(repo="rajpurkar/squad_v2", chunk="rcu_c000", lang="en", license="cc-by-sa-4.0"),
    "cmrc2018_train": dict(repo="hfl/cmrc2018", chunk="rcu_c000", lang="zh", license="cc-by-sa-4.0"),
    "c3_train": dict(repo="dataset-org/c3", chunk="rcu_c000", lang="zh", license="research use (to confirm)"),
    "musique_train": dict(repo="StonyBrookNLP/musique", chunk="rcu_c000", lang="en", license="cc-by-4.0"),
    "quartz_train": dict(repo="allenai/quartz", chunk="rcu_c000", lang="en", license="cc-by-4.0"),
    "folio_train": dict(repo="yale-nlp/FOLIO", chunk="logic_c000", lang="en", license="cc-by-sa-4.0"),
    "proofwriter_train": dict(repo="allenai ProofWriter (open-world)", chunk="logic_c000", lang="en", license="cc-by-4.0"),
    "logiqa2_train": dict(repo="csitfun/LogiQA2.0", chunk="logic_c000", lang="en+zh", license="cc-by-nc-sa-4.0"),
    "lsat_ar_train": dict(repo="AR-LSAT", chunk="logic_c000", lang="en", license="research use (to confirm)"),
    "qasc_train": dict(repo="allenai/qasc", chunk="logic_c000", lang="en", license="cc-by-4.0"),
    "mnli_train_sample": dict(repo="nyu-mll/multi_nli", chunk="sem_c000", lang="en", license="mixed (OANC and CC licences per genre; to confirm)"),
    "paws_train": dict(repo="google-research-datasets/paws", chunk="sem_c000", lang="en", license="other (Google; see dataset page; to confirm)"),
    "ocnli_train": dict(repo="CLUEbenchmark/OCNLI", chunk="sem_c000", lang="zh", license="research use (to confirm)"),
    "chid_train": dict(repo="CLUEbenchmark ChID", chunk="sem_c000", lang="zh", license="research use (to confirm)"),
    "commonsenseqa_train": dict(repo="tau/commonsense_qa", chunk="sem_c000", lang="en", license="mit"),
    "strategyqa": dict(repo="allenai StrategyQA", chunk="rsnh_c000", lang="en", license="mit (to confirm)"),
    "classical_modern": dict(repo="NiuTrans/Classical-Modern", chunk="zhcl_c000", lang="zh", license="mit"),
    # explanations
    "ecqa": dict(repo="dair-iitd/ECQA-Dataset (via tasksource/ecqa)", chunk="expl_c000", lang="en",
                 license="not stated by the authors; CDLA-Sharing-1.0 per the mirror (to confirm); research use only"),
    "esnli": dict(repo="OanaMariaCamburu/e-SNLI", chunk="expl_c000", lang="en", license="mit"),
    # benchmark training splits and generated data
    "benchmark_train_splits": dict(repo="training splits of reported benchmarks (see the data card, section 5)", chunk="bt_c002", lang="en+zh",
                                   license="per dataset: CC BY / CC BY-SA / MIT / Apache for most; LogiQA 2.0 CC BY-NC-SA (per item)"),
    "rg_reasoning": dict(repo="own program generator (reason_gen)", chunk="rgv4_c000", lang="en+zh", license="apache-2.0 (own work)", synthetic=True),
    "rl_verified": dict(repo="the model's own verified solutions to training problems", chunk="rlv_c000, rlv_c001", lang="en", license="apache-2.0 (own work)",
                        synthetic=True),
}
