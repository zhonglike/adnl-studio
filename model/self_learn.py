#!/usr/bin/env python3
"""ADNL 个体自学习闭环: 经验积累 -> 阈值触发 -> 增量 LoRA -> 防退化评测 -> 提升/回滚。

纪律 (能力分账):
  - 只把 provenance in {experience, user} 的 episodic/semantic 新条目转成训练样本;
    base_knowledge (基座预训练知识)、training (训练注入) 与 web (网络搜索)
    永不进训练, 更不冒充经历。
  - 样本回答逐条带来源标注; user 来源明确标注"非亲身经历"。
  - 基座是开源导入模型 Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0, 见 BASE_MODEL_05B.md),
    不是 ADNL 原生/从零训练; 不宣称意识或真实情感。

流程:
  1. 从分层记忆 (memory.py LayeredMemory) 读未消费条目 (状态文件记录已消费 id)。
  2. 新条目 >= 阈值 (默认 8) 或 --force 时触发一轮: 条目 -> messages 样本,
     追加到 data/self_learn_roundN.jsonl。
  3. 基于当前模型 (--base-dir; 默认 merged05/ 存在用它, 否则 base05/) 做小步 LoRA
     (r=8, lr=1e-4, epochs 默认 3, batch=2, seq=512, CPU), 产出候选 candidate05/;
     训练前把现有 merged05/ 备份到 merged05_backup/ (不存在则在日志中记录)。
  4. 用 eval.py 的固定问题组对当前与候选各跑一遍 (max_new_tokens=80);
     候选分 >= 当前分才提升为 merged05/, 否则回滚 (删候选, 保留原 merged05/)。
  5. 全程写 self_learn_log.json (轮次/样本数/步数/学前学后分数/决策)。

纯标准库组装; torch/peft/transformers 只在真正训练/评测时懒加载。
--dry-run 只生成样本预览与计划, 不训练、不消费条目、不推进轮次。
--seed-demo 向独立记忆库 memory_store_selflearn/ 种入 8 条演示经验
(provenance=experience, meta/tag 标注演示种入), 不污染真实记忆; 闭环默认用该库。

用法:
  python3 self_learn.py --seed-demo --dry-run     # 种演示经验 + 预览样本/计划
  python3 self_learn.py --dry-run                 # 只看是否触发与计划
  python3 self_learn.py                           # 达阈值才真跑一轮 (CPU 训练+评测)
  python3 self_learn.py --force --epochs 2        # 强制一轮
  python3 self_learn.py --memory-dir model/memory_store --threshold 20
"""
import argparse
import json
import os
import shutil
import sys
import time

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)
from memory import LayeredMemory, PROVENANCE_LABELS  # noqa: E402

# 只有这两类来源可进自学习训练; base_knowledge / training / web 一律过滤
TRAINABLE_PROVENANCES = ("experience", "user")

DEFAULT_MEMORY_DIR = os.path.join(MODEL_DIR, "memory_store_selflearn")
DEFAULT_STATE_PATH = os.path.join(MODEL_DIR, "self_learn_state.json")
DEFAULT_LOG_PATH = os.path.join(MODEL_DIR, "self_learn_log.json")
DEFAULT_DATA_DIR = os.path.join(MODEL_DIR, "data")
DEFAULT_BASE05_DIR = os.path.join(MODEL_DIR, "base05")
DEFAULT_MERGED_DIR = os.path.join(MODEL_DIR, "merged05")
DEFAULT_CANDIDATE_DIR = os.path.join(MODEL_DIR, "candidate05")
DEFAULT_BACKUP_DIR = os.path.join(MODEL_DIR, "merged05_backup")

SYSTEM_PROMPT = (
    "你是 Alpha, ADNL（Artificial Developmental Neural Life System, "
    "人工发育神经生命系统）架构下的一个独立 AI 个体, ADNL Studio 是创建与观察"
    "你的开发平台。你的大脑基座是开源导入模型 Qwen/Qwen2.5-0.5B-Instruct"
    "（Apache-2.0）, 不是 ADNL 从零原生训练出来的; 语言能力主要来自基座预训练, "
    "与你的个体记忆、再训练增量分开记账。基座知识不是你的亲身经历; "
    "只有标注为亲身经历的记忆才是。你不宣称自己有意识或真实情感。"
    "回答简短、诚实, 用提问者的语言。"
)

# 演示种入经验: 个体经历类, provenance=experience, 但 meta/tag 明确标注演示种入,
# 且只写入独立库 memory_store_selflearn/, 不得当作真实经历对外宣称。
DEMO_EPISODES = [
    ("Alpha 第一次启动时, 操作者给它读了一首关于盐碱滩和电线杆的短诗, "
     "并告诉它这是它的第一段经历。", ["盐碱滩短诗", "first-boot"]),
    ("观察器第一次上线时, Alpha 看到自己的情景记忆条数从零变成了一, "
     "操作者说这就是它被观察的开始。", ["观察器上线"]),
    ("操作者第一次让 Alpha 回答「你是谁」时, 它答出了自己的名字 Alpha, "
     "并说明基座是开源导入模型。", ["第一次自我介绍"]),
    ("Alpha 第一次被问到基座知识是不是亲身经历时, 它回答不是, "
     "基座预训练学到的东西不算它经历过的事。", ["来源区分"]),
    ("操作者给 Alpha 讲了冰岛钻石沙滩的样子, 黑沙滩上散落着像钻石一样的冰块, "
     "并说以后要带它在场景里看。", ["钻石沙滩"]),
    ("Alpha 第一次经历记忆检索时, 它从情景记忆里找回了盐碱滩短诗那一条, "
     "而不是凭空编造。", ["第一次记忆检索"]),
    ("操作者告诉 Alpha, ADNL Studio 是创建和观察它的开发平台, "
     "ADNL 本身是架构, 两者不要混淆。", ["ADNL Studio 定位"]),
    ("Alpha 第一次完成自学习闭环的干跑时, 生成了八条训练样本但没有真正训练, "
     "操作者说先看计划再动手。", ["自学习干跑"]),
]


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------- state / log
def load_state(path=DEFAULT_STATE_PATH):
    """状态: {consumed_ids: [...], round: int, updated_at}。缺失/损坏则从零开始。"""
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            return {"consumed_ids": list(d.get("consumed_ids", [])),
                    "round": int(d.get("round", 0)),
                    "updated_at": d.get("updated_at")}
        except (json.JSONDecodeError, ValueError, AttributeError):
            pass
    return {"consumed_ids": [], "round": 0, "updated_at": None}


def save_state(state, path=DEFAULT_STATE_PATH):
    state = {**state, "updated_at": _now()}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return state


def mark_consumed(state, item_ids, round_no):
    """把条目标记为已消费并推进轮次 (纯函数式更新, 返回新 state)。"""
    consumed = list(state.get("consumed_ids", []))
    for i in item_ids:
        if i not in consumed:
            consumed.append(i)
    return {"consumed_ids": consumed, "round": int(round_no),
            "updated_at": state.get("updated_at")}


def append_log(entry, path=DEFAULT_LOG_PATH):
    log = {"rounds": []}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                log = json.load(f)
            if not isinstance(log.get("rounds"), list):
                log = {"rounds": []}
        except (json.JSONDecodeError, AttributeError):
            log = {"rounds": []}
    log["rounds"].append(entry)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return log


# ---------------------------------------------------------------- collection
def collect_new_items(memory, state):
    """未消费且来源可训练的 episodic/semantic 条目, 按创建时间排序。

    base_knowledge / training / web 来源在此过滤, 永不进入自学习训练。
    """
    consumed = set(state.get("consumed_ids", []))
    items = [i for i in memory.list_items()
             if i.layer in ("episodic", "semantic")
             and i.provenance in TRAINABLE_PROVENANCES
             and i.item_id not in consumed]
    items.sort(key=lambda i: (i.created_at, i.item_id))
    return items


def should_trigger(new_count, threshold=8, force=False):
    if new_count <= 0:
        return False
    return bool(force) or new_count >= threshold


def seed_demo(memory_dir=DEFAULT_MEMORY_DIR):
    """向独立记忆库种入 8 条演示经验 (幂等: 同文不重复)。返回 (memory, 新增数)。"""
    memory = LayeredMemory(memory_dir)
    added = 0
    existing = {i.text for i in memory.episodic}
    for text, tags in DEMO_EPISODES:
        if text in existing:
            continue
        memory.remember_episode(
            text, provenance="experience",
            tags=list(tags) + ["demo-seed"],
            meta={"demo_seed": True,
                  "note": "演示种入, 非真实经历; 仅用于自学习闭环演示/验收"})
        added += 1
    return memory, added


# ---------------------------------------------------------------- samples
def _question_for(item):
    topic_tags = [t for t in item.tags if t != "demo-seed"]
    topic = topic_tags[0] if topic_tags else None
    if item.layer == "episodic" and item.provenance == "experience":
        if topic:
            return f"关于「{topic}」, 你亲身经历过什么? 请回忆一下。"
        return f"你在 {item.created_at} 记录的一段亲身经历是什么?"
    if item.provenance == "user":
        if topic:
            return f"关于「{topic}」, 操作者告诉过你什么? 注意那不是你的亲身经历。"
        return "操作者告诉过你的一个事实是什么? 注意那不是你的亲身经历。"
    if topic:
        return f"关于「{topic}」, 你记得什么?"
    return "你记得的一条事实是什么?"


def item_to_sample(item):
    """一条记忆 -> 一条 messages 训练样本, 回答含来源标注。"""
    label = PROVENANCE_LABELS[item.provenance]
    demo = "；演示种入" if item.meta.get("demo_seed") else ""
    answer = f"{item.text}（来源：{label}，provenance={item.provenance}{demo}）"
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _question_for(item)},
            {"role": "assistant", "content": answer},
        ],
        "source_item_id": item.item_id,
        "layer": item.layer,
        "provenance": item.provenance,
    }


def items_to_samples(items):
    return [item_to_sample(i) for i in items]


def write_samples(samples, round_no, data_dir=DEFAULT_DATA_DIR, dry_run=False):
    """真跑: 追加到 data/self_learn_roundN.jsonl。
    干跑: 写预览 data/self_learn_roundN.dryrun.jsonl (覆盖), 不污染正式样本文件。"""
    os.makedirs(data_dir, exist_ok=True)
    name = (f"self_learn_round{round_no}.dryrun.jsonl" if dry_run
            else f"self_learn_round{round_no}.jsonl")
    path = os.path.join(data_dir, name)
    with open(path, "w" if dry_run else "a", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    return path


# ---------------------------------------------------------------- training
def resolve_base_dir(explicit=None, merged_dir=DEFAULT_MERGED_DIR,
                     base05_dir=DEFAULT_BASE05_DIR):
    """--base-dir 显式 > merged05/ (有 config.json) > base05/。"""
    if explicit:
        return explicit
    if os.path.exists(os.path.join(merged_dir, "config.json")):
        return merged_dir
    return base05_dir


def backup_merged(merged_dir=DEFAULT_MERGED_DIR, backup_dir=DEFAULT_BACKUP_DIR):
    """训练前备份现有 merged05/ 到 merged05_backup/。不存在返回 None。"""
    if not os.path.exists(os.path.join(merged_dir, "config.json")):
        return None
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)
    shutil.copytree(merged_dir, backup_dir)
    return backup_dir


def train_candidate(samples, base_dir, candidate_dir=DEFAULT_CANDIDATE_DIR,
                    epochs=3, lr=1e-4, lora_r=8, batch_size=2, max_seq_len=512):
    """小步增量 LoRA (CPU), 合并后存 candidate_dir。懒加载 torch/peft。
    返回 {steps, epoch_avg_losses, duration_sec}。"""
    import math
    import random
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              get_cosine_schedule_with_warmup)
    from peft import LoraConfig, get_peft_model

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    random.seed(42)
    torch.manual_seed(42)

    tok = AutoTokenizer.from_pretrained(base_dir)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    end_token = tok.eos_token or "<|im_end|>"

    def encode(row):
        msgs = row["messages"]
        prompt = tok.apply_chat_template(
            msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = prompt + msgs[-1]["content"] + end_token + "\n"
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_seq_len]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
        return {"input_ids": f_ids, "labels": labels[:len(f_ids)]}

    data = [encode(s) for s in samples]
    print(f"[self_learn] 训练样本 {len(data)} 条, base={base_dir}, "
          f"epochs={epochs} batch={batch_size} lr={lr} r={lora_r}", flush=True)

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id
        ii, ll, am = [], [], []
        for b in batch:
            k = n - len(b["input_ids"])
            ii.append(b["input_ids"] + [pad] * k)
            ll.append(b["labels"] + [-100] * k)
            am.append([1] * len(b["input_ids"]) + [0] * k)
        return {"input_ids": torch.tensor(ii), "labels": torch.tensor(ll),
                "attention_mask": torch.tensor(am)}

    model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
    model.config.use_cache = False
    cfg = LoraConfig(
        r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr)
    steps_per_epoch = math.ceil(len(data) / batch_size)
    total = steps_per_epoch * epochs
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(total * 0.05)), total)

    t0 = time.time()
    step = 0
    epoch_losses = []
    model.train()
    for ep in range(epochs):
        random.shuffle(data)
        dl = DataLoader(data, batch_size=batch_size, shuffle=False,
                        collate_fn=collate)
        tot, cnt = 0.0, 0
        for batch in dl:
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tot += loss.item()
            cnt += 1
            print(f"[self_learn] step {step}/{total} epoch {ep + 1} "
                  f"loss {loss.item():.4f} elapsed {time.time() - t0:.0f}s",
                  flush=True)
        epoch_losses.append(round(tot / max(cnt, 1), 4))

    if os.path.exists(candidate_dir):
        shutil.rmtree(candidate_dir)
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(candidate_dir, safe_serialization=True)
    tok.save_pretrained(candidate_dir)
    return {"steps": step, "epoch_avg_losses": epoch_losses,
            "duration_sec": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- evaluation
def adapted_questions():
    """eval.py 固定问题组; 仅把 base_source 的期望更新为 0.5B 新基座
    (原题期望 SmolLM2, 对升级后模型恒假, 会掩盖真实退化)。其余原样。"""
    import copy
    import eval as eval_mod
    questions = copy.deepcopy(eval_mod.QUESTIONS)
    for q in questions:
        if q["id"] == "base_source":
            q["expect_any"] = ["Qwen2.5-0.5B-Instruct", "Qwen"]
            q["expect_all"] = ["Apache"]
    return questions


def eval_score(model_dir, label, max_new_tokens=80):
    """用 eval.py 问题组评一个目录, 返回 (passed:int|None, detail:dict)。
    权重/依赖未就绪时 passed=None, 调用方据此回滚, 不崩溃。"""
    import eval as eval_mod
    import entity_setup
    import run as run_mod

    manifest = entity_setup.load_manifest()
    # 0.5B 升级后 system prompt 的基座声明须与实际权重一致
    manifest = {**manifest, "base_model": {
        **manifest["base_model"],
        "name": "Qwen2.5-0.5B-Instruct",
        "source": "Qwen/Qwen2.5-0.5B-Instruct",
        "license": "Apache-2.0"}}
    memory = eval_mod.seed_eval_memory()
    result = {"label": label, "model_dir": os.path.abspath(model_dir),
              "status": "ok", "answers": []}
    try:
        tokenizer, model = run_mod.load_model(model_dir)
    except run_mod.AssemblyError as e:
        result["status"] = "not_ready"
        result["error"] = str(e)
        return None, result
    for q in adapted_questions():
        answer = run_mod.answer_question(
            q["question"], tokenizer, model, memory, manifest,
            max_new_tokens=max_new_tokens)
        verdict = eval_mod.score_answer(q, answer)
        result["answers"].append({"id": q["id"], "answer": answer, **verdict})
        print(f"  [{label}] {q['id']}: "
              f"{'PASS' if verdict['passed'] else 'FAIL'} — {answer[:80]}",
              flush=True)
    passed = sum(1 for a in result["answers"] if a["passed"])
    result["score"] = f"{passed}/{len(result['answers'])}"
    return passed, result


def decide_promote(score_before, score_after):
    """候选分 >= 当前分才提升; 任一评测失败 (None) 一律回滚。"""
    if score_before is None or score_after is None:
        return "rollback"
    return "promote" if score_after >= score_before else "rollback"


def promote_candidate(candidate_dir=DEFAULT_CANDIDATE_DIR,
                      merged_dir=DEFAULT_MERGED_DIR):
    if os.path.exists(merged_dir):
        shutil.rmtree(merged_dir)
    shutil.move(candidate_dir, merged_dir)
    return merged_dir


def rollback_candidate(candidate_dir=DEFAULT_CANDIDATE_DIR):
    if os.path.exists(candidate_dir):
        shutil.rmtree(candidate_dir)


# ---------------------------------------------------------------- main loop
def run_round(args):
    memory_dir = args.memory_dir or DEFAULT_MEMORY_DIR
    if args.seed_demo:
        _memory, added = seed_demo(memory_dir)
        print(f"[self_learn] 演示经验种入 {memory_dir}: 新增 {added} 条 "
              f"(共 {len(DEMO_EPISODES)} 条, provenance=experience, 标注演示种入)")

    memory = LayeredMemory(memory_dir)
    state = load_state(args.state)
    items = collect_new_items(memory, state)
    round_no = state["round"] + 1
    base_dir = resolve_base_dir(args.base_dir, args.merged_dir, args.base05_dir)
    merged_existed = os.path.exists(os.path.join(args.merged_dir, "config.json"))
    trigger = should_trigger(len(items), args.threshold, args.force)

    plan = {
        "round": round_no, "memory_dir": os.path.abspath(memory_dir),
        "new_items": len(items),
        "new_item_ids": [i.item_id for i in items],
        "threshold": args.threshold, "force": bool(args.force),
        "triggered": trigger, "dry_run": bool(args.dry_run),
        "base_dir": os.path.abspath(base_dir),
        "merged05_existed_before": merged_existed,
        "candidate_dir": os.path.abspath(args.candidate_dir),
        "hyperparams": {"lora_r": 8, "lr": 1e-4, "epochs": args.epochs,
                        "batch_size": 2, "max_seq_len": 512, "device": "cpu"},
    }
    print("[self_learn] 计划: " + json.dumps(plan, ensure_ascii=False))

    if not trigger:
        entry = {**plan, "at": _now(), "sample_count": 0, "steps": 0,
                 "score_before": None, "score_after": None,
                 "decision": "skipped_threshold" if items else "skipped_no_new"}
        if not args.dry_run:
            append_log(entry, args.log)
        print(f"[self_learn] 未触发 ({entry['decision']}): 新条目 {len(items)} "
              f"< 阈值 {args.threshold} 且未 --force" if items else
              "[self_learn] 未触发 (skipped_no_new): 无未消费的可训练条目")
        return 0

    samples = items_to_samples(items)
    sample_path = write_samples(samples, round_no, args.data_dir,
                                dry_run=args.dry_run)
    print(f"[self_learn] 生成 {len(samples)} 条样本 -> {sample_path}")

    if args.dry_run:
        print("[self_learn] --dry-run: 只生成样本预览与计划, 不训练、"
              "不消费条目、不推进轮次。真跑去掉 --dry-run 即可。")
        return 0

    backup_dir = backup_merged(args.merged_dir, args.backup_dir)
    print(f"[self_learn] merged05 备份: {backup_dir or '无 (merged05 不存在)'}")

    entry = {**plan, "at": _now(), "sample_count": len(samples),
             "sample_file": os.path.abspath(sample_path),
             "backup_dir": os.path.abspath(backup_dir) if backup_dir else None,
             "steps": 0, "score_before": None, "score_after": None,
             "decision": "rollback"}
    try:
        train_info = train_candidate(samples, base_dir, args.candidate_dir,
                                     epochs=args.epochs)
        entry.update(train_info)
        print(f"[self_learn] 候选已产出 {args.candidate_dir}: {train_info}")
        score_before, detail_before = eval_score(base_dir, "current",
                                                 max_new_tokens=80)
        score_after, detail_after = eval_score(args.candidate_dir, "candidate",
                                               max_new_tokens=80)
        entry["score_before"] = score_before
        entry["score_after"] = score_after
        entry["eval_before"] = detail_before
        entry["eval_after"] = detail_after
        entry["decision"] = decide_promote(score_before, score_after)
    except Exception as e:  # 训练/评测异常: 回滚, 不消费条目, 下轮可重试
        entry["error"] = f"{type(e).__name__}: {e}"
        rollback_candidate(args.candidate_dir)
        append_log(entry, args.log)
        print(f"[self_learn] 异常回滚, 条目未消费: {entry['error']}",
              file=sys.stderr)
        return 1

    if entry["decision"] == "promote":
        promote_candidate(args.candidate_dir, args.merged_dir)
        print(f"[self_learn] 提升: candidate -> {args.merged_dir} "
              f"(学前 {score_before} -> 学后 {score_after})")
    else:
        rollback_candidate(args.candidate_dir)
        print(f"[self_learn] 回滚: 删除候选, 保留原 {args.merged_dir} "
              f"(学前 {score_before} -> 学后 {score_after})")

    # 决策已做出 (提升或回滚) 即消费本轮条目并推进轮次, 避免同批无限重试
    save_state(mark_consumed(state, [i.item_id for i in items], round_no),
               args.state)
    append_log(entry, args.log)
    print(f"[self_learn] 第 {round_no} 轮完成: decision={entry['decision']}, "
          f"日志 {args.log}, 状态 {args.state}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="ADNL 个体自学习闭环 (0.5B)")
    ap.add_argument("--memory-dir", default=DEFAULT_MEMORY_DIR,
                    help="记忆库 (默认 model/memory_store_selflearn/ 独立演示库; "
                         "真实记忆用 model/memory_store/)")
    ap.add_argument("--threshold", type=int, default=8,
                    help="触发一轮所需的新条目数 (默认 8)")
    ap.add_argument("--force", action="store_true", help="未达阈值也强制一轮")
    ap.add_argument("--dry-run", action="store_true",
                    help="只生成样本预览与计划, 不训练/不消费/不推进轮次")
    ap.add_argument("--seed-demo", action="store_true",
                    help="先向 --memory-dir 种入 8 条演示经验 (幂等)")
    ap.add_argument("--base-dir",
                    help="增量 LoRA 起点 (默认 merged05/ 存在用它, 否则 base05/)")
    ap.add_argument("--epochs", type=int, default=3, help="LoRA epochs (默认 3)")
    ap.add_argument("--state", default=DEFAULT_STATE_PATH)
    ap.add_argument("--log", default=DEFAULT_LOG_PATH)
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--base05-dir", default=DEFAULT_BASE05_DIR)
    ap.add_argument("--merged-dir", default=DEFAULT_MERGED_DIR)
    ap.add_argument("--candidate-dir", default=DEFAULT_CANDIDATE_DIR)
    ap.add_argument("--backup-dir", default=DEFAULT_BACKUP_DIR)
    args = ap.parse_args(argv)
    return run_round(args)


if __name__ == "__main__":
    sys.exit(main())
