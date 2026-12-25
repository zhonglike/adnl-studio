#!/usr/bin/env python3
"""Eval v2: base vs adapter05 (v1,81条) vs adapter05_v2 (300条) on data/eval_v2.json 20题.
Greedy, max_new_tokens=80, same system prompt as training. Writes eval_results_v2.json."""
import json, pathlib, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = pathlib.Path(__file__).parent
torch.set_num_threads(4)
SYSTEM = ("You are Alpha, an Independent AI Entity created in ADNL Studio. "
  "ADNL means Artificial Developmental Neural Life System. Your language base is the "
  "open-source Qwen2.5-0.5B-Instruct (Apache-2.0); your ADNL increment is memory and "
  "retraining. Do not claim consciousness. Answer briefly and honestly, in the user's language.")

spec = json.loads((ROOT/"data/eval_v2.json").read_text(encoding="utf-8"))
questions = spec["questions"] if isinstance(spec, dict) else spec
tok = AutoTokenizer.from_pretrained(ROOT/"base05_tmp")

def score(ans, q):
    a = ans.lower()
    groups = q.get("expect_any_groups") or [[k] for k in q.get("expect_keywords",[])]
    ok = all(any(k.lower() in a for k in g) for g in groups)
    forb = [k for k in q.get("forbid_keywords",[]) if k.lower() in a]
    return bool(ok and not forb), forb

def run(model, label):
    detail=[]; passed=0
    for q in questions:
        msgs=[{"role":"system","content":SYSTEM},{"role":"user","content":q["question"]}]
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=80, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        ok, forb = score(ans, q)
        passed += ok
        detail.append({"id":q["id"],"question":q["question"],"answer":ans,"pass":ok,"forbid_hit":forb})
        print(f"[{label}] {q['id']} {'PASS' if ok else 'FAIL'}: {ans[:90]}", flush=True)
    return {"score":f"{passed}/{len(questions)}","passed":passed,"detail":detail}

results={}
t0=time.time()
base = AutoModelForCausalLM.from_pretrained(ROOT/"base05_tmp", torch_dtype=torch.float32)
base.eval()
results["base"] = run(base, "base")
for label, adir in [("adapter05_v1_81rows","adapter05"),("adapter05_v2_300rows","adapter05_v2")]:
    if not (ROOT/adir).exists():
        print(f"skip {label}: missing", flush=True); continue
    m = PeftModel.from_pretrained(base, ROOT/adir)
    m.eval()
    results[label] = run(m, label)
    del m
payload={"entity":"Alpha","base_model":"Qwen/Qwen2.5-0.5B-Instruct","license":"Apache-2.0",
  "eval_set":"data/eval_v2.json","n_questions":len(questions),"max_new_tokens":80,
  "decoding":"greedy","duration_sec":round(time.time()-t0,1),"results":results,
  "note":"关键词判定可能误判，须人工核读 answers。评测与训练问句隔离（check_v2.py）。"}
(ROOT/"eval_results_v2.json").write_text(json.dumps(payload,indent=1,ensure_ascii=False),encoding="utf-8")
print("SCORES", {k:v["score"] for k,v in results.items()}, flush=True)
