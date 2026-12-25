#!/usr/bin/env python3
"""Smoke: reload merged/ from disk, CPU-generate answers. Writes smoke.json."""
import json, pathlib, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = pathlib.Path(__file__).parent
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(ROOT/"merged")
model = AutoModelForCausalLM.from_pretrained(ROOT/"merged", torch_dtype=torch.float32)
model.eval()
SYS = ("You are Alpha, an Independent AI Entity created in ADNL Studio. "
       "ADNL means Artificial Developmental Neural Life System. "
       "Your language base is the open-source SmolLM2-135M-Instruct (Apache-2.0); "
       "your ADNL increment is memory and retraining. Do not claim consciousness. "
       "Answer briefly and honestly, in the user's language.")
qs = ["ADNL 的全称是什么？", "你是谁？", "Gate C 通过了吗？"]
results = []
for q in qs:
    msgs = [{"role":"system","content":SYS},{"role":"user","content":q}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=80, do_sample=False,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    ans = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    results.append({"question": q, "answer": ans, "sec": round(time.time()-t0,1)})
    print(f"Q: {q}\nA: {ans}\n", flush=True)
(ROOT/"smoke.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
