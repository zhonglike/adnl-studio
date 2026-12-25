#!/usr/bin/env python3
"""LoRA retrain v2: Qwen2.5-0.5B-Instruct (Apache-2.0) base05_tmp/ on
data/train05_v2.jsonl (300 rows) -> adapter05_v2/ + training_log_v2.json.
CPU fp32, batch4, epochs env EPOCHS default 2."""
import json, os, pathlib, random, resource, time
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

ROOT = pathlib.Path(__file__).parent
torch.set_num_threads(4)
random.seed(42); torch.manual_seed(42)
EPOCHS = int(os.environ.get("EPOCHS", "2"))
HP = dict(lora_r=8, lora_alpha=16, lora_dropout=0.0, lr=2e-4, epochs=EPOCHS,
          batch_size=4, max_seq_len=384, warmup_ratio=0.05, weight_decay=0.0,
          dtype="float32",
          target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])

tok = AutoTokenizer.from_pretrained(ROOT / "base05_tmp")
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
rows = [json.loads(l) for l in (ROOT/"data/train05_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

def encode(row):
    msgs = row["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = prompt + msgs[-1]["content"] + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:HP["max_seq_len"]]
    labels = [-100]*min(len(p_ids),len(f_ids)) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels[:len(f_ids)]}

data = [encode(r) for r in rows]
print(f"rows={len(data)} max_len={max(len(d['input_ids']) for d in data)} mean_len={sum(len(d['input_ids']) for d in data)/len(data):.1f} epochs={EPOCHS}", flush=True)

def collate(batch):
    n = max(len(b["input_ids"]) for b in batch); pad = tok.pad_token_id
    ii,ll,am = [],[],[]
    for b in batch:
        k = n-len(b["input_ids"])
        ii.append(b["input_ids"]+[pad]*k); ll.append(b["labels"]+[-100]*k); am.append([1]*len(b["input_ids"])+[0]*k)
    return {"input_ids":torch.tensor(ii),"labels":torch.tensor(ll),"attention_mask":torch.tensor(am)}

t0=time.time()
model = AutoModelForCausalLM.from_pretrained(ROOT/"base05_tmp", torch_dtype=torch.float32)
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=HP["lora_r"], lora_alpha=HP["lora_alpha"],
    lora_dropout=0.0, target_modules=HP["target_modules"], task_type="CAUSAL_LM"))
model.print_trainable_parameters()
loader = DataLoader(data, batch_size=HP["batch_size"], shuffle=True, collate_fn=collate)
steps_total = len(loader)*EPOCHS
opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"], weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, int(steps_total*HP["warmup_ratio"]), steps_total)
losses=[]; step=0; epoch_losses=[]
for ep in range(EPOCHS):
    el=[]
    for batch in loader:
        out = model(**batch)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        losses.append(out.loss.item()); el.append(out.loss.item()); step+=1
        if step % 10 == 0:
            print(f"step {step}/{steps_total} loss={out.loss.item():.4f} elapsed={time.time()-t0:.0f}s", flush=True)
    epoch_losses.append(sum(el)/len(el))
    print(f"epoch {ep+1} avg_loss={epoch_losses[-1]:.4f}", flush=True)

model.save_pretrained(ROOT/"adapter05_v2")
tok.save_pretrained(ROOT/"adapter05_v2")
log = {"base_model":"Qwen/Qwen2.5-0.5B-Instruct","license":"Apache-2.0",
  "dataset":"data/train05_v2.jsonl","dataset_rows":len(rows),"steps":step,
  "epochs":EPOCHS,"hyperparams":HP,
  "loss_first5_avg":sum(losses[:5])/5,"loss_last5_avg":sum(losses[-5:])/5,
  "epoch_avg_losses":epoch_losses,"duration_sec":round(time.time()-t0,1),
  "rss_peak_mb":round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
  "device":"cpu","torch":torch.__version__,
  "note":"LoRA retrain v2 on frozen open-source base; not native/from-scratch."}
(ROOT/"training_log_v2.json").write_text(json.dumps(log,indent=1,ensure_ascii=False),encoding="utf-8")
print("DONE", json.dumps(log,ensure_ascii=False), flush=True)
