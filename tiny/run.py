#!/usr/bin/env python3
"""Tiny Epode: the whole Epode pipeline on a model small enough to train from scratch on a CPU in a few minutes (make tiny).

It is a check that the five repositories fit together and that a run can be repeated exactly. It is not a capable model: about a
million parameters, trained for a few minutes on generated text; it learns its facts by heart and little else.

  1  data       generate the corpus (tiny/corpus.py: capital-city facts, arithmetic, templated stories, chat and calculator rows; CC0)
  2  tokenizer  train a byte-level BPE on it, with the Epode control tokens at the Epode ids (<|eot|> 0, <|user|> 4, <|assistant|> 5,
                <|system|> 6, <|reserved_0|> 9 = end of an assistant turn), so the Epode chat renderer and server format apply as they are
  3  pretrain   the Epode model class (dense layer, routed experts with a shared expert, sliding-window and global attention, tied
                head) from random weights; writes safetensors + epode.checkpoint/1 manifest (epode_infer.checkpoint) and verifies it;
                bits per byte on held-out generated documents
  4  posttrain  supervised fine-tuning with the epode-posttraining SFT trainer (pt_sft.train), preference training with its DPO
                trainer (pt_dpo.train) and GRPO with its RL code (pt_rl.advantages, pt_rl.policy_update) on sampled answers to training
                sums, all on the plain-PyTorch engine (pt_reference.ReferenceEngine), with rows rendered by its chat renderer
                (ody_chat.OdyRenderer); writes the chat checkpoint with its manifest
  5  serve      the chat checkpoint with the epode-inference server (OpenAI-compatible, Epode chat format, tool calling); the server's
                prompt must be token-identical to the training renderer's
  6  evaluate   epode-eval through its server backend: capitals asked in a new wording, held-out sums, calculator calls scored by the
                BFCL rules; writes an epode.eval.result/1 report (scores.json + samples.jsonl) that names the served weights by their
                SHA-256 (read from the server's /v1/models)
  7  agent      epode-agent tasks that need a calculator call, through the same server
  8  records    three epode.experiment/1 records (pretraining, post-training, evaluation); every written file is checked against the
                JSON schemas in specs/; the scores are compared with tiny/expected.json

Everything is seeded; with the same versions of the libraries and the same number of threads two runs give the same weights (SHA-256 of
the checkpoint files) and the same scores. `python tiny/compare.py RUN_A RUN_B` checks that.

    python tiny/run.py [--work DIR] [--config tiny/config.json] [--threads N] [--no-expected]

Needs: torch (CPU is enough), transformers (< 5), tokenizers, safetensors, jsonschema, and the packages epode_infer, epode_eval and
epode_agent (installed, or their checkouts next to this one), plus a checkout of epode-posttraining next to this one (its trainers
are scripts, not a package) or its path in EPODE_POSTTRAINING.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SIBLINGS = os.path.dirname(REPO)
for name in ("epode-inference", "epode-eval", "epode-agent"):                # checkouts next to this one, if not installed
    p = os.path.join(SIBLINGS, name)
    if os.path.isdir(p) and p not in sys.path:
        sys.path.append(p)
POST = os.environ.get("EPODE_POSTTRAINING") or os.path.join(SIBLINGS, "epode-posttraining")
sys.path[:0] = [os.path.join(POST, "odyssey", "posttrain", "engine"), os.path.join(POST, "odyssey", "posttrain", "data"), HERE]
HEADLINE = {"tiny_capitals": "tiny_capitals", "tiny_sums": "tiny_sums", "tiny_calls": "bfcl_simple"}     # task -> its headline metric
SPECIALS = ["<|eot|>", "<|pad|>", "<|reserved_1|>", "<|reserved_2|>", "<|user|>", "<|assistant|>", "<|system|>", "<|reserved_3|>",
            "<|reserved_4|>", "<|reserved_0|>"]


def log(msg):
    print(f"[tiny] {msg}", flush=True)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def deterministic(seed, threads):
    import numpy as np
    import torch
    os.environ["RAYON_NUM_THREADS"] = "1"                                    # tokenizer training
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads); torch.use_deterministic_algorithms(True)


# ---------------------------------------------------------------- tokenizer and model
def train_tokenizer(texts, vocab_size, path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=False)
    tok.train_from_iterator(texts, trainer=tr)
    for i, s in enumerate(SPECIALS):
        assert tok.token_to_id(s) == i, (s, tok.token_to_id(s))
    tok.save(path)
    return tok


def hf_tokenizer(path):
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(tokenizer_file=path, eos_token="<|reserved_0|>", pad_token="<|pad|>", bos_token="<|eot|>")


def model_config(cfg, vocab):
    return dict(vocab_size=vocab, eos_token_id=9, pad_token_id=1, bos_token_id=0, **cfg["model"])


def new_model(mcfg, seed):
    import torch
    from epode_infer.modeling_epode import EpodeConfig, EpodeForCausalLM
    torch.manual_seed(seed)
    m = EpodeForCausalLM(EpodeConfig(**mcfg))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():                    # matrices N(0, 0.02 * sqrt(64 / d)), gains 1, balancing biases 0 (some weights start empty)
        std = 0.02 * math.sqrt(64 / mcfg["d"]) * 2
        for _, w in m.named_parameters():
            w.copy_(torch.randn(w.shape, generator=g) * std) if w.dim() >= 2 else w.fill_(1.0)
        for n, b in m.named_buffers():
            if n.endswith("ffn.bias"):
                b.zero_()
    return m


def save_checkpoint(m, out, mcfg, step, tok_path):
    from epode_infer.checkpoint import inference_weights, save_safetensors, verify, write_manifest
    sd = inference_weights(m.state_dict())
    files = save_safetensors(sd, out)
    man = write_manifest(out, files, sd, config=mcfg, step=step)
    shutil.copy(tok_path, os.path.join(out, "tokenizer.json"))
    problems = verify(out)
    assert problems == [], problems
    return man


def load_checkpoint(path, mcfg, seed):
    from epode_infer.checkpoint import inference_weights, load_state_dict
    m = new_model(mcfg, seed)
    missing, unexpected = m.load_state_dict(inference_weights(load_state_dict(path)), strict=False)
    assert set(missing) <= {"head.weight"} and not unexpected, (missing, unexpected)
    return m.eval()


# ---------------------------------------------------------------- pretraining
def pretrain_rows(data, R, seq, seed):
    """Documents as token ids ([<|eot|>] + text, or a whole conversation in the chat layout), shuffled and packed into rows of seq + 1."""
    docs = [[0] + R.enc(d) for d in data["docs"]]
    docs += [R.render_tools(m, t)[0] for m, t in data["pretrain_chats"]]
    random.Random(seed).shuffle(docs)
    flat = [t for d in docs for t in d]
    n = len(flat) // (seq + 1)
    return [flat[i * (seq + 1):(i + 1) * (seq + 1)] for i in range(n)], len(flat)


def pretrain(m, rows, cfg, seed, out):
    import torch
    p = cfg["pretrain"]; rng = random.Random(seed)
    decay = [w for n, w in m.named_parameters() if w.dim() >= 2 and "emb" not in n]
    rest = [w for n, w in m.named_parameters() if not (w.dim() >= 2 and "emb" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": p["weight_decay"]}, {"params": rest, "weight_decay": 0.0}], lr=p["lr"],
                            betas=(0.9, 0.95))
    m.train(); order = []; logf = open(os.path.join(out, "pretrain_log.jsonl"), "w"); first = last = None
    for s in range(p["steps"]):
        if len(order) < p["batch"]:
            nxt = list(range(len(rows))); rng.shuffle(nxt); order += nxt
        idx, order = order[:p["batch"]], order[p["batch"]:]
        x = torch.tensor([rows[i] for i in idx])
        lr = p["lr"] * ((s + 1) / p["warmup"] if s < p["warmup"] else
                        p["min_lr_ratio"] + (1 - p["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * (s - p["warmup"]) / max(1, p["steps"] - p["warmup"]))))
        for g in opt.param_groups:
            g["lr"] = lr
        logits = m(x[:, :-1]).logits
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), p["clip"])); opt.step()
        v = float(loss.detach())
        if not math.isfinite(v):
            raise RuntimeError(f"pretraining loss is not finite at step {s + 1}")
        first = v if first is None else first; last = v
        if (s + 1) % 25 == 0 or s == 0 or s + 1 == p["steps"]:
            logf.write(json.dumps(dict(step=s + 1, loss=round(v, 5), lr=lr, gnorm=round(gn, 4))) + "\n")
    logf.close(); m.eval()
    return dict(steps=p["steps"], tokens=p["steps"] * p["batch"] * p["seq"], first_loss=round(first, 4), final_loss=round(last, 4))


def bits_per_byte(m, R, docs, seq):
    import torch
    nll = 0.0; nbytes = 0
    with torch.no_grad():
        for d in docs:
            ids = ([0] + R.enc(d))[:seq + 1]
            x = torch.tensor([ids])
            lg = m(x[:, :-1]).logits.float()
            nll += float(torch.nn.functional.cross_entropy(lg[0], x[0, 1:], reduction="sum"))
            nbytes += len(R.tok.decode(ids[1:]).encode("utf-8"))
    return nll / math.log(2) / nbytes


# ---------------------------------------------------------------- post-training
def answer_of(text):
    """The number a reply gives as its result ("3 plus 4 is 7." -> "7"), or None."""
    import re
    m = re.findall(r"\bis (-?\d+)\b", text)
    return m[-1] if m else None


def grpo(m, data, cfg, R, work, seed):
    """GRPO on the training sums with the epode-posttraining RL code: k sampled answers per question (seeded), reward 1 for the right
    number in a reply that stopped, group-normalised advantages (pt_rl.advantages) and the policy update (pt_rl.policy_update: no step
    without a finished backward pass and a finite loss and gradient), on the plain-PyTorch engine."""
    import numpy as np
    import pt_rl
    import torch
    from pt_opt import CompactAdamW
    from pt_reference import ReferenceEngine
    g = cfg["grpo"]; rng = random.Random(seed + 7); k = g["k"]; stops = [9, 0, 4]
    eng = ReferenceEngine(m, train=tuple(g["groups"].split(",")))
    opt = CompactAdamW(m, lr=g["lr"], betas=(0.9, 0.95), named=eng.named)
    os.makedirs(os.path.join(work, "grpo"), exist_ok=True)
    logf = open(os.path.join(work, "grpo", "log.jsonl"), "w")

    def rec(**kw):
        logf.write(json.dumps(kw) + "\n")
    hist = []
    for rd in range(1, g["rounds"] + 1):
        rows = rng.sample(data["rl"], g["prompts"])
        P = [R.prompt([{"role": "user", "content": r["question"]}]) for r in rows]
        outs = []
        m.eval()
        with torch.no_grad():
            for i, p in enumerate(P):
                torch.manual_seed(seed * 100003 + rd * 1009 + i)
                x = torch.tensor([p] * k)
                o = m.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, temperature=g["temperature"], top_k=0, top_p=1.0,
                               max_new_tokens=g["max_new"], eos_token_id=stops, pad_token_id=1)[:, len(p):].tolist()
                for ids in o:
                    cut = next((j for j, t in enumerate(ids) if t in stops), None)
                    outs.append((ids[:cut] if cut is not None else ids, cut is not None))
        texts = [R.reply_text(ids) for ids, _ in outs]
        rw = [1.0 if st and answer_of(t) == rows[n // k]["answer"] else 0.0 for n, (t, (_, st)) in enumerate(zip(texts, outs))]
        adv, used = pt_rl.advantages(rw, k, "grpo", g["adv_clip"], g["neg_scale"], 0, texts)
        seqs = []
        for n, a in enumerate(adv):
            if a == 0.0:
                continue
            ids = list(outs[n][0]) + ([9] if outs[n][1] else [])
            if len(ids) < 2:
                continue
            seqs.append((np.asarray(P[n // k] + ids, dtype=np.int64), len(P[n // k]), a / len(ids)))
        stat = dict(event="round", round=rd, ok_rate=round(sum(rw) / len(rw), 4), signal=used, train_rows=len(seqs))
        if seqs and used:
            m.train()
            loss, gn, _ = pt_rl.policy_update(dict(micro_tokens=g["micro_tokens"], clip=g["clip"], seed=seed, anchor=None), eng, opt, seqs, used,
                                              g["lr"], rd, rec, "cpu")
            stat.update(loss=round(loss, 5), gnorm=round(gn, 4))
        rec(**stat); hist.append(stat)
    logf.close(); eng.zero_grads(); m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return dict(rounds=g["rounds"], prompts=g["prompts"], k=k, updates=sum("loss" in h for h in hist), ok_rate_first=hist[0]["ok_rate"],
                ok_rate_last=hist[-1]["ok_rate"])


def posttrain(m, data, cfg, R, work, seed):
    import pt_dpo
    import pt_sft
    from pt_reference import ReferenceEngine
    rows = os.path.join(work, "data", "sft_rows.jsonl")
    with open(rows, "w") as f:
        for msgs, tools in data["sft"]:
            ids, mask = R.render_tools(msgs, tools)
            f.write(json.dumps({"ids": ids, "mask": mask}) + "\n")
    pairs = os.path.join(work, "data", "dpo_pairs.jsonl")
    with open(pairs, "w") as f:
        for p in data["dpo"]:
            f.write(json.dumps(p) + "\n")
    m.train()
    sft_cfg = dict(cfg["sft"], train=rows, out=os.path.join(work, "sft"), seed=seed)
    eng = ReferenceEngine(m, train=tuple(sft_cfg["groups"].split(",")))
    eng, sft = pt_sft.train(sft_cfg, m, eng=eng, log=lambda *a: None)
    dpo_cfg = dict(cfg["dpo"], pairs=pairs, out=os.path.join(work, "dpo"), seed=seed)
    eng, dpo = pt_dpo.train(dpo_cfg, m, ReferenceEngine(m, train=tuple(dpo_cfg["groups"].split(","))), R)
    rl = grpo(m, data, cfg, R, work, seed) if cfg.get("grpo") else None
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    sft_log = [json.loads(line) for line in open(os.path.join(work, "sft", "log.jsonl"))]
    sft_losses = [r["loss"] for r in sft_log if r["event"] == "step"]
    return dict(sft=dict(rows=len(data["sft"]), steps=sft["steps"], supervised_tokens=sft["supervised_tokens"], first_loss=sft_losses[0],
                         final_loss=sft_losses[-1]),
                dpo=dict(pairs=len(data["dpo"]), steps=dpo["steps"], improved=round(dpo["improved"], 4), final_loss=round(dpo["final_ema"], 5)),
                **({"grpo": rl} if rl else {}))


# ---------------------------------------------------------------- evaluation and agent
def tasks(ev, tools, cfg):
    from epode_eval import bfcl
    from epode_eval.tasks import Task

    def answer_task(name, items, max_new):
        class T(Task):
            def load(self, n, full):
                return [dict(messages=[{"role": "user", "content": it["question"]}], gold=it["answer"], meta=dict(id=it["id"])) for it in items]

            def score(self, replies):
                mk = [it["gold"] in t for it, t in zip(self.items, replies)]
                return {name: 100.0 * sum(mk) / len(mk)}, mk
        T.name, T.max_new, T.official = name, max_new, False        # generated items: Experimental, never Official
        return T

    class Calls(Task):
        name, max_new, official = "tiny_calls", cfg["eval"]["max_new_calls"], False

        def load(self, n, full):
            return [dict(messages=[{"role": "user", "content": it["question"]}], tools=tools,
                         gold=[{"calculator": {"expression": [it["expression"]]}}], meta=dict(cat="simple", id=it["id"])) for it in ev["calls"]]

        def tools(self):
            return [it["tools"] for it in self.items]

        def score(self, replies, tool_calls=None):
            return bfcl.score(self.items, replies, tool_calls)
    return {"tiny_capitals": answer_task("tiny_capitals", ev["capitals"], cfg["eval"]["max_new_capitals"]),
            "tiny_sums": answer_task("tiny_sums", ev["sums"], cfg["eval"]["max_new_sums"]), "tiny_calls": Calls}


def run_agent(url, ev, cfg):
    from corpus import CALC_SYSTEM
    from epode_agent import Agent, ChatClient, Toolbox, calculator
    out = []
    for it in ev["agent"]:
        client = ChatClient(url, "tiny-epode", profile="native", max_tokens=cfg["eval"]["agent_max_tokens"], retries=0)
        r = Agent(client, Toolbox([calculator]), system=CALC_SYSTEM, max_steps=cfg["eval"]["agent_max_steps"]).run(it["question"])
        out.append(dict(id=it["id"], stopped=r.stopped, calls=r.calls, answer=r.answer, correct=it["answer"] in (r.answer or ""),
                        error=r.error or None))
    return out


# ---------------------------------------------------------------- records
def git_commit(path):
    try:
        r = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:
        return None


def components():
    import epode_agent
    import epode_eval
    import epode_infer
    out = {"epode-lab/epode": git_commit(REPO), "epode-lab/epode-posttraining": git_commit(POST)}
    for repo, mod in (("epode-lab/epode-inference", epode_infer), ("epode-lab/epode-eval", epode_eval), ("epode-lab/epode-agent", epode_agent)):
        out[repo] = git_commit(os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__)))) or f"version {mod.__version__}"
    return out


def environment(threads):
    import tokenizers
    import torch
    import transformers
    return dict(gpu="none (CPU)", precision="fp32", framework=f"torch {torch.__version__}, transformers {transformers.__version__}, "
                f"tokenizers {tokenizers.__version__}", cpu_threads=threads, machine=platform.machine(), python=platform.python_version())


def check_schemas(pairs):
    import jsonschema
    for schema, doc in pairs:
        s = json.load(open(os.path.join(REPO, "specs", "schemas", schema)))
        errs = [e.message for e in jsonschema.Draft202012Validator(s).iter_errors(json.load(open(doc)))]
        assert errs == [], (schema, doc, errs)


def check_expected(results, path):
    exp = json.load(open(path)); bad = []
    for k, e in exp["metrics"].items():
        v = results.get(k)
        if v is None or abs(v - e["value"]) > e["tolerance"]:
            bad.append(f"{k}: {v} (expected {e['value']} +/- {e['tolerance']})")
    return bad


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="tiny_run", help="output folder (default ./tiny_run; emptied first)")
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: the config's; part of what makes two runs identical)")
    ap.add_argument("--no-expected", action="store_true", help="do not compare the scores with tiny/expected.json")
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config)); seed = cfg["seed"]; threads = a.threads or cfg["threads"]; work = os.path.abspath(a.work)
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(os.path.join(work, "data")); t_all = time.time(); started = now()
    deterministic(seed, threads)
    import torch
    import corpus
    from ody_chat import OdyRenderer

    t0 = time.time(); log("1 data: generate the corpus")
    data = corpus.build(seed=seed, **{k: v for k, v in cfg["corpus"].items() if k != "n_heldout_docs"})
    files = corpus.write(data, os.path.join(work, "data"))
    with open(os.path.join(work, "data", "eval_capitals.jsonl"), "w") as f:     # the same items for `epode-eval --tasks qa --qa ...`
        for it in data["eval"]["capitals"]:
            f.write(json.dumps(dict(id=it["id"], question=it["question"], answer=it["answer"])) + "\n")
    held = corpus.build(seed=seed + 1000, **{k: v for k, v in cfg["corpus"].items() if k != "n_heldout_docs"})["docs"]
    held = [d for d in held if d not in set(data["docs"])][-cfg["corpus"]["n_heldout_docs"]:]
    data_desc = [dict(name=f"tiny_{k}", rows=n, sha256=sha256(p), licence="CC0-1.0 (generated by tiny/corpus.py)") for k, (p, n) in files.items()]
    log(f"  ok: {', '.join(f'{k} {n} rows' for k, (p, n) in files.items())} ({time.time() - t0:.1f} s)")

    t0 = time.time(); log("2 tokenizer: byte-level BPE with the Epode control tokens")
    tok_path = os.path.join(work, "tokenizer.json")
    texts = data["docs"] + [json.dumps(m, ensure_ascii=False) for m, _ in data["sft"]] + [corpus.CALC_SYSTEM, json.dumps(data["tools"])]
    train_tokenizer(texts, cfg["tokenizer"]["vocab_size"], tok_path)
    R = OdyRenderer(tok_path); vocab = R.tok.get_vocab_size()
    log(f"  ok: {vocab} tokens ({time.time() - t0:.1f} s)")

    t0 = time.time(); log("3 pretrain from random weights; checkpoint with its manifest")
    mcfg = model_config(cfg, vocab)
    rows, n_tok = pretrain_rows(data, R, cfg["pretrain"]["seq"], seed)
    m = new_model(mcfg, seed)
    n_params = sum(p.numel() for p in m.parameters())
    pre = pretrain(m, rows, cfg, seed, work)
    base_dir = os.path.join(work, "checkpoints", "tiny-epode-base")
    base_man = save_checkpoint(m, base_dir, mcfg, pre["steps"], tok_path)
    bpb = bits_per_byte(m, R, held, cfg["pretrain"]["seq"])
    pre_end = now()
    log(f"  ok: {n_params:,} parameters, {pre['steps']} steps on {pre['tokens']:,} tokens (corpus {n_tok:,}), loss {pre['first_loss']} -> "
        f"{pre['final_loss']}, held-out {bpb:.3f} bits per byte ({time.time() - t0:.1f} s)")

    t0 = time.time(); log("4 post-train: SFT, DPO and GRPO with the epode-posttraining trainers")
    post = posttrain(m, data, cfg, R, work, seed)
    chat_dir = os.path.join(work, "checkpoints", "tiny-epode-chat")
    chat_man = save_checkpoint(m, chat_dir, mcfg, pre["steps"] + post["sft"]["steps"] + post["dpo"]["steps"] + (post.get("grpo") or {}).get("updates", 0),
                               tok_path)
    post_end = now()
    gr = post.get("grpo")
    log(f"  ok: SFT {post['sft']['steps']} steps, loss {post['sft']['first_loss']} -> {post['sft']['final_loss']}; DPO {post['dpo']['steps']} "
        f"steps, {100 * post['dpo']['improved']:.0f}% of pairs preferred"
        + (f"; GRPO {gr['rounds']} rounds ({gr['updates']} updates), right answers {100 * gr['ok_rate_first']:.0f}% -> {100 * gr['ok_rate_last']:.0f}%" if gr else "")
        + f" ({time.time() - t0:.1f} s)")

    t0 = time.time(); log("5 serve the chat checkpoint (Epode chat format, tool calling)")
    from epode_infer.server import EPODE_CHAT, EPODE_STOP_IDS, render_chat, serve
    served = load_checkpoint(chat_dir, mcfg, seed + 1)
    htok = hf_tokenizer(os.path.join(chat_dir, "tokenizer.json"))
    probe = [{"role": "system", "content": corpus.CALC_SYSTEM}, {"role": "user", "content": "What is 12*34?"}]
    server_ids = htok(render_chat(probe, htok, EPODE_CHAT, data["tools"])[0], add_special_tokens=False)["input_ids"]
    # The server's generation prompt (like compat/chat_template.jinja) ends with the newline that the trained model writes first;
    # the training renderer leaves it to the model. "\n" is a token of its own, so everything else must match token for token.
    assert server_ids == R.prompt_tools(probe, data["tools"]) + R.enc("\n"), "the server's prompt differs from the training renderer's"
    httpd = serve(served, htok, port=0, model_name="tiny-epode", chat_template=EPODE_CHAT, stop_token_ids=EPODE_STOP_IDS, max_batch=1,
                  checkpoint={"schema": chat_man["schema"], "sha256": [w["sha256"] for w in chat_man["weights"]]})   # verified when saved
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    log(f"  ok: server on a local port; its prompt matches the training renderer token for token ({time.time() - t0:.1f} s)")
    try:
        t0 = time.time(); log("6 evaluate with epode-eval (server backend)")
        from epode_eval import run as eval_run
        from epode_eval.backends import OpenAIBackend
        eval_dir = os.path.join(work, "eval")
        be = OpenAIBackend(url, "tiny-epode", retries=0, concurrency=1)
        rep = eval_run.evaluate(be, list(tasks(data["eval"], data["tools"], cfg)), eval_dir, registry=tasks(data["eval"], data["tools"], cfg),
                                backend_info=dict(kind="openai", server="epode-inference", weights=be.served_weights()))
        assert rep["fingerprint"]["identity"] == {"weights": [w["sha256"] for w in chat_man["weights"]]}, "the report does not name the served weights"
        assert rep["status"] == "complete", json.dumps(rep["tasks"], indent=1)
        scores = {k: rep["tasks"][k]["metrics"][m] for k, m in HEADLINE.items()}
        log(f"  ok: {rep['schema']} report, status {rep['status']}, {json.dumps(scores)} ({time.time() - t0:.1f} s)")

        t0 = time.time(); log("7 agent tasks with epode-agent")
        agent = run_agent(url, data["eval"], cfg)
        json.dump(agent, open(os.path.join(work, "eval", "agent.json"), "w"), indent=1)
        assert all(r["error"] is None for r in agent), agent
        agent_acc = 100.0 * sum(r["correct"] for r in agent) / len(agent)
        log(f"  ok: {sum(r['correct'] for r in agent)}/{len(agent)} answered correctly, {sum(r['calls'] for r in agent)} calculator calls "
            f"({time.time() - t0:.1f} s)")
    finally:
        httpd.shutdown(); httpd.server_close()

    t0 = time.time(); log("8 experiment records, schemas, expected scores")
    comp = components(); env = environment(threads); entry = "tiny/run.py"
    code = dict(repository="epode-lab/epode", commit=comp["epode-lab/epode"] or "unknown", entry=entry, components=comp)
    ck = lambda name, man, d: dict(name=name, step=(man.get("source") or {}).get("step"), parameters=man["parameters"],  # noqa: E731
                                   sha256=[w["sha256"] for w in man["weights"]], manifest=os.path.relpath(os.path.join(d, "epode_checkpoint.json"), work))
    note = "Tiny Epode: a check of the pipeline, not a capable model. Generated data; results are not comparable with any published model."
    results = dict(heldout_bpb=round(bpb, 4), **{k: round(v, 2) for k, v in scores.items()}, tiny_agent=round(agent_acc, 2))
    recs = {
        "tiny-epode-pretrain": dict(kind="pretraining", title="Tiny Epode: pretraining from random weights on CPU", started=started, finished=pre_end,
                                    inputs=dict(data=[d for d in data_desc if d["name"] in ("tiny_pretrain_text", "tiny_pretrain_chat")],
                                                config="tiny/config.json"),
                                    outputs=dict(checkpoint=ck("tiny-epode-base", base_man, base_dir), training=pre,
                                                 results=[dict(metric="heldout_bpb", value=results["heldout_bpb"], n=len(held), class_="experimental")])),
        "tiny-epode-posttrain": dict(kind="posttraining", title="Tiny Epode: SFT, DPO and GRPO with the epode-posttraining trainers", started=pre_end,
                                     finished=post_end, inputs=dict(checkpoint=dict(name="tiny-epode-base", step=pre["steps"], tokens=pre["tokens"]),
                                                                    data=[d for d in data_desc if d["name"] in ("tiny_sft", "tiny_dpo", "tiny_rl")], config="tiny/config.json"),
                                     outputs=dict(checkpoint=ck("tiny-epode-chat", chat_man, chat_dir), training=post)),
        "tiny-epode-eval": dict(kind="evaluation", title="Tiny Epode: evaluation and agent tasks through the inference server", started=post_end,
                                finished=now(), inputs=dict(checkpoint=dict(name="tiny-epode-chat", step=(chat_man.get("source") or {}).get("step")),
                                                            data=[d for d in data_desc if d["name"] == "tiny_eval"], config="tiny/config.json"),
                                outputs=dict(results=[dict(metric=k, value=round(v, 2), n=rep["tasks"][k]["n"], class_="experimental", report="eval/scores.json")
                                                      for k, v in scores.items()]
                                             + [dict(metric="tiny_agent", value=results["tiny_agent"], n=len(agent), class_="experimental",
                                                     report="eval/agent.json")])),
    }
    os.makedirs(os.path.join(work, "experiments"))
    for rid, r in recs.items():
        for res in r["outputs"].get("results", []):
            res["class"] = res.pop("class_")
        doc = dict(schema="epode.experiment/1", id=rid, kind=r["kind"], title=r["title"], started=r["started"], finished=r["finished"],
                   status="finished", code=code, inputs=r["inputs"], environment=env, outputs=r["outputs"], notes=note)
        json.dump(doc, open(os.path.join(work, "experiments", rid + ".json"), "w"), indent=1)
    check_schemas([("eval-result-1.schema.json", os.path.join(eval_dir, "scores.json")),
                   ("checkpoint-manifest-1.schema.json", os.path.join(base_dir, "epode_checkpoint.json")),
                   ("checkpoint-manifest-1.schema.json", os.path.join(chat_dir, "epode_checkpoint.json"))]
                  + [("experiment-1.schema.json", os.path.join(work, "experiments", rid + ".json")) for rid in recs])
    summary = dict(results=results, weights={"tiny-epode-base": base_man["weights"][0]["sha256"], "tiny-epode-chat": chat_man["weights"][0]["sha256"]},
                   data={d["name"]: d["sha256"] for d in data_desc}, tokenizer=sha256(tok_path), threads=threads, environment=env,
                   seconds=round(time.time() - t_all, 1))
    json.dump(summary, open(os.path.join(work, "summary.json"), "w"), indent=1)
    log(f"  ok: 3 experiment records and every report and manifest follow their schemas ({time.time() - t0:.1f} s)")
    log(f"  results: {json.dumps(results)}")
    if not a.no_expected:
        bad = check_expected(results, os.path.join(HERE, "expected.json"))
        if bad:
            log("FAILED: scores outside the tolerance of tiny/expected.json: " + "; ".join(bad))
            return 1
        log("  scores within the tolerance of tiny/expected.json")
    log(f"all steps passed in {time.time() - t_all:.1f} s; output in {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
