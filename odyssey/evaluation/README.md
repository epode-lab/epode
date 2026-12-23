# Odyssey evaluation

| Folder | Contents |
|---|---|
| [`harness/`](harness) | per-checkpoint evaluation ([`flag_eval.py`](harness/flag_eval.py), [`run_step_eval.sh`](harness/run_step_eval.sh)), lm-eval task files ([`lm_tasks/`](harness/lm_tasks)), checkpoint averaging ([`avg_ckpts.py`](harness/avg_ckpts.py)), step comparisons, router diagnostics, comparison-model runs |
| [`epodecode/`](epodecode) | EpodeCode: 400 code-generation problems with tests, their decontamination and the lm-eval task |
| [`gpqa/`](gpqa) | local GPQA Diamond / Main and SuperGPQA tasks for base models |
| [`nlu_bench/`](nlu_bench) | NLU and reading tasks (CLUE, DROP, Paloma slices), validation suite and the benchmark-gain predictor's inputs |
| [`suite_builder/`](suite_builder) | builds the internal BPB tasks and the 1,000-prompt completion set from held-out documents |

The model-agnostic benchmarks (chat suite, long context, fresh-text BPB, UEval, RealBench) live in
[epode-lab/epode-eval](https://github.com/epode-lab/epode-eval). Scripts here are the ones the runs used. Paths point at the training machines' work folders, so treat them as a precise record of what was done and edit the paths before running anything.
