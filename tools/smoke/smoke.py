#!/usr/bin/env python3
"""The whole Epode stack on a tiny model, on CPU, in about a minute (make smoke):

  1. train   a 4-layer Epode model (the inference model class: dense + routed experts, sliding-window and global attention)
             from random weights on a few chat conversations, and save a training checkpoint {"model": ..., "step": ...}
  2. convert the checkpoint with `python -m epode_infer.checkpoint convert` (safetensors + epode.checkpoint/1 manifest) and
             `verify` it
  3. serve   the converted weights with the epode-inference server (OpenAI-compatible, tool calling)
  4. eval    two tasks through the epode-eval server backend (an answer task and a function-calling task scored by the BFCL
             rules); the run must be complete
  5. agent   one epode-agent task that needs a calculator call, through the same server
  6. specs   the evaluation report and the checkpoint manifest against the JSON schemas in specs/ (if jsonschema is installed)

Needs torch, transformers (< 5), tokenizers, safetensors and the packages epode_infer, epode_eval and epode_agent (installed, or
their checkouts next to this repository). Exit status 0 when every step passes. It checks that the parts fit together, not what
a model can do: the tiny model learns its few answers by heart.

    python tools/smoke/smoke.py [--work DIR] [--keep]
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE)); SIBLINGS = os.path.dirname(REPO)
for name in ("epode-inference", "epode-eval", "epode-agent"):               # checkouts next to this one, if the packages are not installed
    p = os.path.join(SIBLINGS, name)
    if os.path.isdir(p) and p not in sys.path: sys.path.append(p)

WORDS = ["<pad>", "<eos>", "<|system|>", "<|user|>", "<|assistant|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
         "<tools>", "</tools>", '{"name":', '"calculator",', '"arguments":', '{"expression":', '"6*7"}}', "42", "The", "answer", "is", "What",
         "6*7?", "Paris", "capital", "of", "France?", "Name", "the"]
LAYOUT = {"system": "<|system|> {content} ", "user": "<|user|> {content} ", "assistant": "<|assistant|> {content} ",
          "generation_prompt": "<|assistant|>", "stop": ["<|user|>"]}
CALL = '<tool_call> {"name": "calculator", "arguments": {"expression": "6*7"}} </tool_call>'
CONFIG = dict(vocab=96, d=64, n_layer=4, n_head=4, n_kv=2, head_dim=16, n_dense=1, dense_ff=128, n_exp=8, top_k=2, exp_ff=32, shared_ff=32,
              seq=1024, window=8, global_every=2)


def step(name):
    print(f"[smoke] {name}", flush=True); return time.time()


def done(t0, what):
    print(f"[smoke]   ok: {what} ({time.time() - t0:.1f} s)", flush=True)


def tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    words = WORDS + [f"w{i}" for i in range(CONFIG["vocab"] - len(WORDS))]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>")); t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    t.decoder = decoders.WordPiece(prefix="##")
    return PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>")


def model(seed=0):
    import torch
    from epode_infer.modeling_epode import EpodeConfig, EpodeForCausalLM
    c = {k: v for k, v in CONFIG.items() if k not in ("vocab", "top_k")}
    torch.manual_seed(seed)
    m = EpodeForCausalLM(EpodeConfig(vocab_size=CONFIG["vocab"], moe_top_k=CONFIG["top_k"], eos_token_id=1, pad_token_id=0, bos_token_id=0, **c))
    with torch.no_grad():                    # a small, stable start for a model this size (matrices N(0, 0.08), gains 1, balancing biases 0)
        for _, w in m.named_parameters():
            w.normal_(0, 0.08) if w.dim() >= 2 else w.fill_(1.0)
        for name, b in m.named_buffers():
            if name.endswith("ffn.bias"): b.zero_()
    return m.eval()


def conversations(tools):
    """(prompt, reply) pairs the tiny model is trained on: what the evaluation and the agent will ask, rendered by the server's own code."""
    from epode_agent import SYSTEM
    from epode_infer.server import render_chat
    tok = tokenizer()
    ask = [{"role": "user", "content": "Name the capital of France?"}]
    agent1 = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "What is 6*7?"}]
    agent2 = agent1 + [{"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": "calculator",
                                                                                                                         "arguments": '{"expression": "6*7"}'}}]},
                       {"role": "tool", "tool_call_id": "c", "content": "42"}]
    calc = [{"role": "user", "content": "What is 6*7?"}]
    return [(render_chat(ask, tok, LAYOUT)[0], "Paris"), (render_chat(calc, tok, LAYOUT, tools)[0], CALL),
            (render_chat(agent1, tok, LAYOUT, tools)[0], CALL), (render_chat(agent2, tok, LAYOUT, tools)[0], "The answer is 42")], ask, calc


def train(m, pairs, steps=600):
    import torch
    tok = tokenizer(); data = [(tok(p)["input_ids"], tok(r)["input_ids"] + [1]) for p, r in pairs]
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3); m.train(); loss = None
    for s in range(1, steps + 1):
        loss = 0.0
        for p, t in data:
            logits = m(input_ids=torch.tensor([p + t])).logits[0]
            loss = loss + torch.nn.functional.cross_entropy(logits[len(p) - 1:-1], torch.tensor(t))
        opt.zero_grad(); loss.backward(); opt.step()
        if loss.item() < 0.01: break
    m.eval()
    if not loss.item() < 0.05: raise RuntimeError(f"the tiny model did not learn its replies (loss {loss.item():.4f})")
    return s, loss.item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None); ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    work = a.work or tempfile.mkdtemp(prefix="epode_smoke_"); os.makedirs(work, exist_ok=True); t_all = time.time()
    try:
        import torch
        from epode_agent import Agent, ChatClient, Toolbox, calculator
        from epode_eval import bfcl, run as eval_run
        from epode_eval.backends import OpenAIBackend
        from epode_eval.tasks import Task
        from epode_infer.checkpoint import inference_weights, load_state_dict, verify
        from epode_infer.server import serve
        toolbox = Toolbox([calculator]); tools = toolbox.schemas()

        t0 = step("1 train a tiny Epode model on CPU")
        pairs, ask, calc = conversations(tools)
        m = model(); n, loss = train(m, pairs)
        ck = os.path.join(work, "train_step.pt"); torch.save({"model": m.state_dict(), "step": n}, ck)
        cfg = os.path.join(work, "config.json"); json.dump(CONFIG, open(cfg, "w"))
        done(t0, f"{n} steps, final loss {loss:.4f}, {sum(p.numel() for p in m.parameters()):,} parameters")

        t0 = step("2 convert the checkpoint and verify its manifest")
        out = os.path.join(work, "checkpoint")
        r = subprocess.run([sys.executable, "-m", "epode_infer.checkpoint", "convert", ck, out, "--config", cfg, "--step", str(n)],
                           capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
        assert r.returncode == 0, r.stderr[-2000:]
        problems = verify(out); assert problems == [], problems
        done(t0, r.stdout.strip().splitlines()[-1])

        t0 = step("3 serve the converted weights")
        served = model(seed=1); sd = inference_weights(load_state_dict(out))
        missing, unexpected = served.load_state_dict(sd, strict=False)
        assert set(missing) <= {"head.weight"} and not unexpected, (missing, unexpected)
        served.eval()
        httpd = serve(served, tokenizer(), port=0, model_name="epode-smoke", chat_template=LAYOUT)
        threading.Thread(target=httpd.serve_forever, daemon=True).start(); url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
        done(t0, "OpenAI-compatible server on a local port")

        t0 = step("4 evaluate two tasks through the epode-eval server backend")

        class Capital(Task):
            name = "capital"; max_new = 8
            def load(self, n, full): return [dict(messages=ask, gold="Paris")]
            def score(self, replies): mk = [t.strip() == it["gold"] for it, t in zip(self.items, replies)]; return {"capital": 100.0 * sum(mk) / len(mk)}, mk

        class Calc(Task):
            name = "calc_call"; max_new = 24
            def load(self, n, full): return [dict(messages=calc, tools=tools, gold=[{"calculator": {"expression": ["6*7"]}}], meta=dict(cat="simple", id="c0"))]
            def tools(self): return [it["tools"] for it in self.items]
            def score(self, replies, tool_calls=None): return bfcl.score(self.items, replies, tool_calls)
        reg = {"capital": Capital, "calc_call": Calc}
        rep = eval_run.evaluate(OpenAIBackend(url, "epode-smoke", retries=0), ["capital", "calc_call"], os.path.join(work, "eval"), registry=reg,
                                backend_info=dict(kind="openai"))
        assert rep["status"] == "complete", json.dumps(rep["tasks"], indent=1)
        assert rep["tasks"]["capital"]["outcomes"]["correct"] == 1, rep["tasks"]["capital"]
        done(t0, f"report {rep['schema']}, status {rep['status']}, outcomes {rep['outcomes']}")

        t0 = step("5 one agent task through the same server")
        res = Agent(ChatClient(url, "epode-smoke", profile="native", max_tokens=24, retries=0), toolbox, max_steps=4).run("What is 6*7?")
        assert res.stopped == "answer" and res.calls == 1 and "42" in res.answer, (res.stopped, res.calls, res.answer, res.error)
        done(t0, f"answer {res.answer!r} after {res.calls} tool call")
        httpd.shutdown(); httpd.server_close()

        t0 = step("6 written files against the specifications")
        try:
            import jsonschema
        except ImportError:
            print("[smoke]   skipped: jsonschema is not installed", flush=True)
        else:
            specs = os.path.join(REPO, "specs", "schemas")
            for schema, doc in (("eval-result-1.schema.json", os.path.join(work, "eval", "scores.json")),
                                ("checkpoint-manifest-1.schema.json", os.path.join(out, "epode_checkpoint.json"))):
                errs = [e.message for e in jsonschema.Draft202012Validator(json.load(open(os.path.join(specs, schema)))).iter_errors(json.load(open(doc)))]
                assert errs == [], (schema, errs)
            done(t0, "evaluation report and checkpoint manifest follow their schemas")
    except Exception as e:
        print(f"[smoke] FAILED: {type(e).__name__}: {e}", flush=True)
        return 1
    finally:
        if not a.keep and not a.work: shutil.rmtree(work, ignore_errors=True)
    print(f"[smoke] all steps passed in {time.time() - t_all:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
