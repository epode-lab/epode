# make smoke   the whole Epode stack on a tiny model on CPU: train, convert and verify the checkpoint, serve it, evaluate two tasks,
#              run one agent task, check the written files against specs/ (about a minute). Needs epode-inference, epode-eval and
#              epode-agent installed, or checked out next to this repository.
# make test    the CPU tests of this repository.
PYTHON ?= python

.PHONY: smoke test
smoke:
	$(PYTHON) tools/smoke/smoke.py

test:
	$(PYTHON) -m pytest
