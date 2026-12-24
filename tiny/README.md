# Tiny Epode

Tiny Epode runs the whole Epode pipeline on a model small enough to train from scratch on a laptop CPU in a few minutes. It takes
data, tokenizer, pretraining, post-training, serving, evaluation and an agent all the way to the experiment records. It needs no GPU,
no download of model weights and no private data.

**What it is: a check of the pipeline, not a capable model.** It has under a million parameters and trains for a few minutes on
generated text. It learns a few facts by heart and little else, and its scores are not comparable with any published model. What it
shows:

- that the five repositories fit together: each one reads what the one before it wrote;
- that every file the pipeline writes follows the [specifications](../specs/README.md);
- that a run can be repeated exactly.

The same run is part of CI (the integration workflow in [epode-lab/.github](https://github.com/epode-lab/.github)). There it runs
twice, and the two runs must be identical.

## Quick start

Python 3.10 to 3.12. Clone the five repositories next to each other and install the CPU build of PyTorch and the packages. The
versions are fixed by [`constraints.txt`](constraints.txt), the set CI checks with:

<!-- quickstart:install -->
```bash
for r in epode epode-inference epode-eval epode-agent epode-posttraining; do git clone --depth 1 https://github.com/epode-lab/$r; done
python -m venv .venv && . .venv/bin/activate
pip install torch -c epode/tiny/constraints.txt --index-url https://download.pytorch.org/whl/cpu
pip install -e ./epode-inference -e ./epode-eval -e ./epode-agent -r epode/tiny/requirements.txt -c epode/tiny/constraints.txt
```

Then run the pipeline (about four minutes on a recent laptop, seven on a CI runner):

<!-- quickstart:run -->
```bash
cd epode && make tiny
```

It prints one line per stage and ends with `all steps passed`. Everything it writes is in `tiny_run/`.

### Use the model yourself

Serve the chat checkpoint. The configuration and tokenizer are read from the checkpoint folder:

<!-- quickstart:serve -->
```bash
python -m epode_infer.server --ckpt tiny_run/checkpoints/tiny-epode-chat --cpu --chat-format epode --name tiny-epode --port 8000 &
```

Ask it something through the OpenAI-compatible API:

<!-- quickstart:ask -->
```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "tiny-epode", "messages": [{"role": "user", "content": "What is the capital of France?"}], "max_tokens": 24}'
```

Evaluate it on the held-out capital questions with `epode-eval`. The `qa` task reads any JSONL file of `{"question", "answer"}`
rows:

<!-- quickstart:eval -->
```bash
epode-eval --openai http://127.0.0.1:8000/v1 --model tiny-epode --tasks qa --qa tiny_run/data/eval_capitals.jsonl --out tiny_run/eval_qa
```

Give it an agent task with `epode-agent`, using only the calculator and the short system prompt it was trained with:

<!-- quickstart:agent -->
```bash
epode-agent --url http://127.0.0.1:8000/v1 --model tiny-epode --tools calculator --steps 4 \
  --system "You can use a calculator. Use it for arithmetic, then give the answer." "What is 23*47?"
```

Stop the server with `kill %1` when you are done.

## What each stage does

| Stage | Repository | What happens | Written to `tiny_run/` |
|---|---|---|---|
| 1 data | epode | [`corpus.py`](corpus.py) generates the corpus from a seed: capital cities, sums and products written out, templated stories, chat and calculator conversations, preference pairs, and evaluation items held out of training. Licence CC0-1.0 | `data/*.jsonl` |
| 2 tokenizer | epode | byte-level BPE (1,024 tokens) trained on that corpus, with the Epode control tokens at the Epode ids, so the Epode chat layout applies unchanged | `tokenizer.json` |
| 3 pretrain | epode, epode-inference | the Epode model class (a dense layer, then layers of routed experts with a shared expert, sliding-window and global attention, tied embedding) from random weights. The chat control tokens are trained here too. The checkpoint is written as safetensors with its [manifest](../specs/checkpoint.md) and verified. Held-out bits per byte | `checkpoints/tiny-epode-base/` |
| 4 post-train | epode-posttraining | SFT with its SFT trainer (`pt_sft.train`), then DPO with its DPO trainer (`pt_dpo.train`), then GRPO with its RL code: four sampled answers per training sum, reward 1 for the right number, group-normalised advantages (`pt_rl.advantages`) and the policy update (`pt_rl.policy_update`). Rows are rendered by its chat renderer (`ody_chat.OdyRenderer`); the step is plain PyTorch (`pt_reference.ReferenceEngine`) instead of the GPU engine | `sft/`, `dpo/`, `grpo/`, `checkpoints/tiny-epode-chat/` |
| 5 serve | epode-inference | the chat checkpoint behind the OpenAI-compatible server (Epode chat format, tool calling). The server's prompt must equal the training renderer's, token for token | (in memory) |
| 6 evaluate | epode-eval | capitals asked in a wording not used in training, sums held out of all training data, and calculator calls on new expressions scored by the BFCL rules. Per-item outcomes, an [`epode.eval.result/1`](../specs/evaluation-result.md) report that names the served weights by the SHA-256 the server lists on `/v1/models` | `eval/scores.json`, `eval/samples.jsonl` |
| 7 agent | epode-agent | five tasks that need a calculator call, through the same server | `eval/agent.json` |
| 8 records | epode | three [experiment records](../specs/experiment-record.md) (pretraining, post-training, evaluation). Every report, manifest and record is checked against the JSON schemas in [`specs/schemas/`](../specs/schemas). The scores are compared with [`expected.json`](expected.json) | `experiments/*.json`, `summary.json` |

The settings (model size, steps, learning rates) are in [`config.json`](config.json).

## Repeating a run

Everything is seeded. Tokenizer training runs on one thread, deterministic PyTorch algorithms are switched on, and the number of
CPU threads is fixed by the configuration. Two runs with the same library versions on the same kind of machine produce identical
data, tokenizer, checkpoint weights (by SHA-256) and scores:

```bash
python tiny/run.py --work tiny_run_a && python tiny/run.py --work tiny_run_b && python tiny/compare.py tiny_run_a tiny_run_b
```

On another CPU type or with other library versions the weights can differ in their last bits. For that case
[`expected.json`](expected.json) gives each score with a tolerance, and `make tiny` fails when a score falls outside it.

## Scores

Each run writes its scores to `summary.json`. The reference values and tolerances are in [`expected.json`](expected.json), with
the environment they were measured in. The scores are [Experimental](../specs/result-classes.md): the items are generated, the
model is not meant to be used, and there is nothing to compare it with. On the reference run in CI, it answers 40 % of the capital
questions asked in new words. It writes a correct calculator call for all 20 new expressions and answers all 5 agent tasks
correctly. On held-out sums it scores 17.5 %: a model this small does not learn addition in a few minutes.
