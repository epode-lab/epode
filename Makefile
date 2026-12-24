# make tiny          Tiny Epode: the whole pipeline on a tiny model trained from scratch on CPU (data, tokenizer, pretraining, SFT and
#                    DPO, serving, evaluation, agent, experiment records; a few minutes). A pipeline check, not a capable model; see
#                    tiny/README.md. Needs epode-inference, epode-eval and epode-agent installed (or checked out next to this repository)
#                    and epode-posttraining checked out next to it.
# make tiny-repeat   two runs of Tiny Epode, which must give identical data, weights and scores
# make smoke         the same as make tiny (the name of the earlier, smaller check)
# make test          the CPU tests of this repository
PYTHON ?= python

.PHONY: tiny tiny-repeat smoke test
tiny:
	$(PYTHON) tiny/run.py --work tiny_run

tiny-repeat:
	$(PYTHON) tiny/run.py --work tiny_run_a && $(PYTHON) tiny/run.py --work tiny_run_b && $(PYTHON) tiny/compare.py tiny_run_a tiny_run_b

smoke: tiny

test:
	$(PYTHON) -m pytest
