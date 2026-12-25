#!/usr/bin/env python3
"""LoRA retrain SmolLM2-135M-Instruct on ADNL data (CPU), save adapter + merged."""
import json, math, pathlib, random, time
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

ROOT = pathlib.Path(__file__).parent
torch.set_num_threads(4); torch.set_num_interop_threads(2)
random.seed(42); torch.manual_seed(42)
HP = dict(lora_r=8, lora_alpha=16, lora_dropout=0.0, lr=2e-4, epochs=6,
          batch_size=4, max_seq_len=512, warmup_ratio=0.05, weight_decay=0.0,
          target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])

tok = AutoTokenizer.from_pretrained(ROOT/"base")
rows = [json.loads(l) for l in (ROOT/"data/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

def encode(row):
    msgs = row["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full = prompt + msgs[-1]["content"] + "<|im_end|>\n"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:HP["max_seq_len"]]
    labels = [-100]*min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels[:len(f_ids)]}

data = [encode(r) for r in rows]
print(f"rows={len(data)} max_len={max(len(d['input_ids']) for d in data)} "
      f"mean_len={sum(len(d['input_ids']) for d in data)/len(data):.1f}", flush=True)

def collate(batch):
    n = max(len(b["input_ids"]) for b in batch); pad = tok.pad_token_id
    ii, ll, am = [], [], []
    for b in batch:
        k = n - len(b["input_ids"])
        ii.append(b["input_ids"] + [pad]*k); ll.append(b["labels"] + [-100]*k); am.append([1]*len(b["input_ids"]) + [0]*k)
    return {"input_ids": torch.tensor(ii), "labels": torch.tensor(ll), "attention_mask": torch.tensor(am)}

model = AutoModelForCausalLM.from_pretrained(ROOT/"base", torch_dtype=torch.float32)
model.config.use_cache = False
cfg = LoraConfig(r=HP["lora_r"], lora_alpha=HP["lora_alpha"], lora_dropout=HP["lora_dropout"],
                 target_modules=HP["target_modules"], task_type="CAUSAL_LM", bias="none")
model = get_peft_model(model, cfg); model.print_trainable_parameters()
opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                        lr=HP["lr"], weight_decay=HP["weight_decay"])
steps_per_epoch = math.ceil(len(data)/HP["batch_size"]); total = steps_per_epoch*HP["epochs"]
sched = get_cosine_schedule_with_warmup(opt, int(total*HP["warmup_ratio"]), total)

t0 = time.time(); step = 0; epoch_losses = []; first_losses = []; last_losses = []
model.train()
for ep in range(HP["epochs"]):
    random.shuffle(data)
    dl = DataLoader(data, batch_size=HP["batch_size"], shuffle=False, collate_fn=collate)
    tot, cnt = 0.0, 0
    for batch in dl:
        out = model(**batch); loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1; tot += loss.item(); cnt += 1
        if step <= 5: first_losses.append(loss.item())
        last_losses = (last_losses + [loss.item()])[-5:]
        if step % 10 == 0 or step == 1:
            print(f"step {step}/{total} epoch {ep+1} loss {loss.item():.4f} "
                  f"elapsed {time.time()-t0:.0f}s", flush=True)
    epoch_losses.append(tot/cnt)
    print(f"epoch {ep+1}/{HP['epochs']} avg_loss {tot/cnt:.4f}", flush=True)
dur = time.time()-t0

model.save_pretrained(ROOT/"adapter"); tok.save_pretrained(ROOT/"adapter")
print("adapter saved, merging...", flush=True)
merged = model.merge_and_unload()
merged.config.use_cache = True
merged = merged.to(torch.bfloat16)
merged.save_pretrained(ROOT/"merged", safe_serialization=True); tok.save_pretrained(ROOT/"merged")
log = {"base_model": "HuggingFaceTB/SmolLM2-135M-Instruct", "license": "Apache-2.0",
       "dataset_rows": len(rows), "steps": step, "epochs": HP["epochs"],
       "hyperparams": HP, "loss_first5_avg": sum(first_losses)/len(first_losses),
       "loss_last5_avg": sum(last_losses)/len(last_losses),
       "epoch_avg_losses": epoch_losses, "duration_sec": round(dur,1),
       "device": "cpu", "torch": torch.__version__}
(ROOT/"training_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(log, ensure_ascii=False, indent=2))
