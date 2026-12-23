# Threat model: what Epode code may run, and with which rights

The evaluation and agent code runs text that a model wrote, code that ships with a model, and loader scripts of datasets. This
page says what each part executes, with which rights, what is enforced, and how to run it safely. Each default below is checked by
a test in the repository named.

## What runs, and with which rights

| Where | What runs | Rights | Enforced | Default | Checked by |
|---|---|---|---|---|---|
| `epode-eval` HumanEval, MBPP, LiveCodeBench | programs the model wrote | the user's account | a fresh `python -I` in a temporary folder and its own process group; environment holds only `PATH`; hard limits on CPU time, memory (Linux) and written file size; the group is killed at the time limit | on (these tasks exist to run code) | `epode-eval` `tests/test_scoring.py` |
| `epode-eval` HF backend | code shipped with a model (`trust_remote_code`) | the user's account | off unless `--trust-remote-code`; a Hub model id also needs `--revision` with a full commit hash | off | `epode-eval` `tests/test_backends.py` |
| `epode-eval` LogiQA, LiveCodeBench loaders | dataset loader scripts | the user's account | pinned to a commit hash in the source | pinned | source review |
| `epode-agent` `python`, `run_command` | code and commands the model chose | the user's account | a fresh process started in the workspace, a time limit, an environment without API keys; off unless `exec` is allowed | off | `epode-agent` `tests/test_tools.py`, `tests/test_agent.py` |
| `epode-agent` file tools | reads and writes the model chose | inside the workspace | every path, symbolic links included, resolved inside the workspace; writes journaled and undoable; writes off unless `write` is allowed | read only | `epode-agent` `tests/test_tools.py` |
| `epode-agent` `fetch_url` | requests to addresses the model chose | the machine's network | http(s) only; optional host allow-list; off unless `net` is allowed | off | `epode-agent` `tests/test_tools.py` |
| `epode-inference` checkpoint loading | pickles in `.pt` files | the user's account | weights-only loading; a full unpickling only with `trust_pickle=True` / `--trust-pickle` | weights only | `epode-inference` `tests/test_checkpoint.py` |
| `epode-inference` server | requests from whoever can reach the port | the server process | listens on 127.0.0.1 unless told otherwise; request fields validated; no traceback in responses | 127.0.0.1 | `epode-inference` `tests/test_server.py` |

## What is not protected

- **None of the code runners is a sandbox.** A program the model wrote, and every `exec` tool call, can read and write any file
  the user can, start programs, and use the network. The limits above stop runaway processes and keep secrets out of the
  environment; they do not stop a program that is written to do harm.
- The agent's path checks cover its file tools only, not what a shell command does.
- The server has no authentication of its own.

## Running safely

1. **Models you trust, on your own machine:** the defaults are enough.
2. **A model you do not trust, or code tasks from an untrusted source:** run the evaluation in a throw-away container or VM with
   no credentials, nothing of value mounted and, where possible, no network (`docker run --network none ...`).
3. **An agent on untrusted input** (documents, web pages, issues written by others): give it only the workspace, leave `exec`
   and `net` off, or run it in a container with only the workspace mounted.
4. **A server reachable by others:** put your own access control in front; do not bind to `0.0.0.0` on a shared network.

Container runners for generated code and for the agent's `exec` tools are on the [roadmap](../docs/ROADMAP.md) (R8, U6).

## Reporting a problem

Use GitHub's private vulnerability reporting in the repository concerned
([security policy](https://github.com/epode-lab/.github/blob/main/SECURITY.md)).
