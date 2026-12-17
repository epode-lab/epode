#!/usr/bin/env python3
"""flag_eval.py.
lm-eval 0.4.13 on one exported flagship checkpoint (export_eval_ckpt.py), through the HF port of the Epode model (modeling_epode.py,
pure PyTorch + Triton, runs on Ampere), loaded like lm_eval17.build_direct (bf16 weights; norms / router / value-residual lambdas and
the MoE balancing biases in fp32) but without importing the training stack. Tokenizer = the training tokenizer with <|eot|> as BOS
(every training document starts after <|eot|>). Generation tasks are greedy; code tasks execute the model's programs.
usage: flag_eval.py CKPT CFG_JSON OUT_JSON TASKS NUM_FEWSHOT [BATCH]        (one GPU per process: set CUDA_VISIBLE_DEVICES)
v2: FE_SAMPLES=<json file {task: [doc indices]}> evaluates one shard of a task (lm-eval `samples`),
so one task can be split over several GPUs; FE_MAXBS caps 'auto' batches (default 32); the output also keeps lm-eval's n-samples per task
(needed to merge shards) and the peak GPU memory.
FE_FASTLL=1 scores loglikelihood requests with fast_ll.FastHFLM (each multiple-choice context once, options on its cached keys/values)."""
import json, os, sys, time, torch
ck, cfgp, out, tasks, nfs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(","), int(sys.argv[5])
BS = sys.argv[6] if len(sys.argv) > 6 else "auto"          # "auto": lm-eval probes the longest request (max 32)
BS = BS if BS == "auto" else int(BS)
sys.path.insert(0, os.environ.get("EPODE_MODEL_DIR", "/opt/flag_eval/model"))   # 12-04: model_np2 = np2 port (Triton fast paths at d=3072)
from modeling_epode import EpodeConfig, EpodeForCausalLM


def build(ck, cfgp):
    cfg = json.load(open(cfgp))
    sd = torch.load(ck, map_location="cpu", mmap=True, weights_only=False)["model"]
    sd = {k.replace("emb.base.", "emb."): v for k, v in sd.items() if not k.endswith(".load") and k != "head.weight" and not k.startswith("mtp_")}
    old = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            hf = EpodeForCausalLM(EpodeConfig(vocab_size=cfg["vocab"], moe_top_k=cfg["top_k"],
                                              **{k: v for k, v in cfg.items() if k not in ("vocab", "aux_alpha", "top_k")}))
    finally:
        torch.set_default_dtype(old)
    for n, p in hf.named_parameters():
        if p.dim() < 2 or n.endswith("router"): p.data = p.data.float()
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != "head.weight"]
    if missing or unexpected:
        raise SystemExit(f"checkpoint does not match the HF port: missing {missing[:6]} unexpected {unexpected[:6]}")
    for n, b in hf.named_buffers():
        if n.endswith("ffn.bias") and n in sd: b.data = sd[n].float().cuda()
    return hf.eval()


from transformers import PreTrainedTokenizerFast
# 12-14: per-unit request cache (FE_REQ_CACHE=1, default on): lm-eval builds every few-shot request on one CPU core (~90 s per
# MMLU-Pro unit while the GPU idles). The built requests do not depend on the checkpoint, so each unit (task + shard + few-shot)
# keeps its own cache directory, keyed by the unit name; the lm-eval key alone ignores the shard, so units never share one.
if os.environ.get("FE_REQ_CACHE", "1") == "1":
    os.environ["LM_HARNESS_CACHE_PATH"] = os.path.join("/opt/flag_eval/req_cache", os.path.basename(out)[:-5])
    os.makedirs(os.environ["LM_HARNESS_CACHE_PATH"], exist_ok=True)
import lm_eval
from lm_eval.tasks import TaskManager
from lm_eval.models.huggingface import HFLM
t0 = time.time()
tok = PreTrainedTokenizerFast(tokenizer_file="/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json", bos_token="<|eot|>", eos_token="<|eot|>", pad_token="<|eot|>")
model = build(ck, cfgp); print(f"LOADED {ck} in {time.time()-t0:.0f} s, {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)
MAXBS = int(os.environ.get("FE_MAXBS", "32"))
if os.environ.get("FE_FASTLL") == "1":            # 12-03: prefix-sharing loglikelihood (fast_ll.py); generation unchanged
    sys.path.insert(0, "/opt/flag_eval"); from fast_ll import FastHFLM as HFLM
lm = HFLM(pretrained=model, tokenizer=tok, batch_size=BS, max_batch_size=MAXBS, max_length=4096, add_bos_token=True)
inc = os.environ.get("FE_INCLUDE"); lim = float(os.environ["FE_LIMIT"]) if os.environ.get("FE_LIMIT") else None
smp = json.load(open(os.environ["FE_SAMPLES"])) if os.environ.get("FE_SAMPLES") else None
res = lm_eval.simple_evaluate(model=lm, tasks=tasks, num_fewshot=nfs, batch_size=BS, max_batch_size=MAXBS, bootstrap_iters=0, limit=lim, samples=smp, cache_requests=os.environ.get("FE_REQ_CACHE", "1") == "1",
                              confirm_run_unsafe_code=True, log_samples=os.environ.get("FE_LOG_SAMPLES") == "1" or os.environ.get("FE_ITEMS") == "1",   # opt-in per-item outputs
                              task_manager=TaskManager(include_path=inc) if inc else None)
peak = round(torch.cuda.max_memory_allocated() / 2**30, 1)
json.dump(dict(ckpt=ck, num_fewshot=nfs, results=res["results"], n_samples=res.get("n-samples"), samples=os.environ.get("FE_SAMPLES"),
               batch=str(BS), seconds=round(time.time() - t0), peak_gib=peak), open(out, "w"), indent=1, default=str)
if os.environ.get("FE_LOG_SAMPLES") == "1":   # 12-09: per-item outputs next to the result (only when asked; large for big tasks)
    json.dump(res.get("samples"), open(out[:-5] + ".items.json", "w"), indent=1, default=str, ensure_ascii=False)
if os.environ.get("FE_ITEMS") == "1":         # 12-17: compact per-item scores for paired comparisons (epode_lib.evalstats)
    import gzip
    with gzip.open(out[:-5] + ".items.jsonl.gz", "wt", encoding="utf-8") as fi:
        for t_, rows in (res.get("samples") or {}).items():
            for r_ in rows:
                sc = {m: float(r_[m]) for m in r_.get("metrics", []) if isinstance(r_.get(m), (int, float, bool))}
                fi.write(json.dumps(dict(task=t_, doc_id=r_.get("doc_id"), doc_hash=r_.get("doc_hash"), scores=sc)) + "\n")
for t, r in res["results"].items():
    print("FLAGEVAL", t, json.dumps({k: round(v * 100, 2) for k, v in r.items() if isinstance(v, float) and "stderr" not in k}), flush=True)
print("FLAGEVAL_DONE", round(time.time() - t0), "s peak", peak, "GiB", flush=True)
