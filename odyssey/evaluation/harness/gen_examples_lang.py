#!/usr/bin/env python3
"""gen_examples_lang.py CKPT OUT_MD (language-ability prompts, 2026-12-14).
Everyday continuations from a flagship base checkpoint (pretraining only, no instruction tuning): plain text prompts in Chinese and English,
each started after <|eot|> as in training. Two decodes per prompt: greedy (what the evals see) and sampling (T=0.7, top-p 0.9,
repetition penalty 1.1, seed 0). Stops at <|eot|> / END or after 200 new tokens."""
import sys, time, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
from transformers import PreTrainedTokenizerFast
ck, out = sys.argv[1], sys.argv[2]; cfg = sys.argv[3] if len(sys.argv) > 3 else "/opt/flag_eval/full_C.json"
tok = PreTrainedTokenizerFast(tokenizer_file="/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json", bos_token="<|eot|>", eos_token="<|eot|>", pad_token="<|eot|>")
m = build(ck, cfg)
P = ["从前有一个小村庄，村子里住着一位老木匠。有一天，",
     "人工智能对教育的影响主要体现在以下几个方面。首先，",
     "秋天的傍晚，我一个人走在回家的路上，",
     "为什么天空是蓝色的？这是因为",
     "《红楼梦》是中国古典四大名著之一，",
     "亲爱的妈妈：\n您好！离家已经三个月了，",
     "请把下面这句话翻译成英文：今天的会议推迟到明天下午三点。\n翻译：",
     "The old lighthouse keeper had not spoken to anyone in years. One stormy night,",
     "Photosynthesis is the process by which plants",
     "In my opinion, the biggest challenge facing cities today is",
     "Dear hiring manager,\nI am writing to apply for",
     "Summary of the article: The city council voted on Tuesday to",
     "Here are five tips for staying focused while working from home:\n1.",
     "Once upon a time, a curious fox lived at the edge of a great forest.",]
L = [f"# 旗舰 base 模型日常续写样例（{ck.split('/')[-1]}）\n",
     "只做过预训练，没做指令微调，所以这是**续写**而不是对话。每个提示两种解码：贪心（评测用的方式）和采样（T=0.7, top-p 0.9）。\n"]
t0 = time.time()
for p in P:
    ids = torch.tensor([[0] + tok.encode(p, add_special_tokens=False)], device="cuda")
    res = {}
    for mode in ("greedy", "sample"):
        torch.manual_seed(0)
        kw = dict(do_sample=False) if mode == "greedy" else dict(do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.1)
        with torch.no_grad():
            o = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=200, eos_token_id=[0, 9], pad_token_id=0, **kw)
        res[mode] = tok.decode(o[0, ids.size(1):].tolist(), skip_special_tokens=False).replace("<|eot|>", "").replace("<|reserved_0|>", "⏹")
    L.append(f"\n---\n\n**提示**：`{p}`\n\n- 贪心：{p}**{res['greedy'].strip()}**\n- 采样：{p}**{res['sample'].strip()}**\n")
    print("done", repr(p[:20]), flush=True)
L.append(f"\n（{len(P)} 个提示，用时 {time.time() - t0:.0f} 秒）\n")
open(out, "w").write("".join(L)); print("GEN_DONE", out)
