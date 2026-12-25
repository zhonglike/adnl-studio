#!/usr/bin/env python3
"""self_learn.py 无权重验收: 阈值触发 / 样本格式 / 来源过滤 / 状态推进 / dry-run。

纯标准库, 不加载 torch/权重, 全部在临时目录跑, 不碰真实记忆与状态文件。
运行: python3 test_self_learn.py   (或 .venv/bin/python test_self_learn.py)
"""
import json
import os
import sys
import tempfile

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)
import self_learn as sl  # noqa: E402
from memory import LayeredMemory  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def test_threshold():
    check("threshold: 7<8 不触发", not sl.should_trigger(7, 8, False))
    check("threshold: 8>=8 触发", sl.should_trigger(8, 8, False))
    check("threshold: --force 触发", sl.should_trigger(1, 8, True))
    check("threshold: 0 条 force 也不触发", not sl.should_trigger(0, 8, True))
    check("threshold: 自定义阈值", sl.should_trigger(3, 3, False)
          and not sl.should_trigger(2, 3, False))


def test_source_filter_and_samples(tmp):
    mem = LayeredMemory(os.path.join(tmp, "mem"))
    mem.remember_episode("Alpha 看到了盐碱滩上的电线杆。", provenance="experience",
                         tags=["盐碱滩"])
    mem.add_fact("操作者住在示例城市一带。", provenance="user", tags=["住处"])
    mem.add_fact("水的沸点在标准大气压下是 100 摄氏度。", provenance="base_knowledge")
    mem.remember_episode("训练注入的假经历不应进训练。", provenance="training")
    state = {"consumed_ids": [], "round": 0}
    items = sl.collect_new_items(mem, state)
    provs = sorted(i.provenance for i in items)
    check("source filter: 只留 experience/user", provs == ["experience", "user"],
          str(provs))
    check("source filter: base_knowledge 被过滤",
          all("沸点" not in i.text for i in items))

    samples = sl.items_to_samples(items)
    check("samples: 条数与条目一致", len(samples) == 2)
    for s in samples:
        roles = [m["role"] for m in s["messages"]]
        check(f"samples: messages 格式 ({s['provenance']})",
              roles == ["system", "user", "assistant"], str(roles))
        check(f"samples: 回答含来源标注 ({s['provenance']})",
              f"provenance={s['provenance']}" in s["messages"][2]["content"])
        check(f"samples: system 声明开源基座非原生 ({s['provenance']})",
              "Qwen/Qwen2.5-0.5B-Instruct" in s["messages"][0]["content"]
              and "不是 ADNL 从零原生训练" in s["messages"][0]["content"])
    exp = next(s for s in samples if s["provenance"] == "experience")
    usr = next(s for s in samples if s["provenance"] == "user")
    check("samples: 经历题问亲身经历", "亲身经历" in exp["messages"][1]["content"]
          and "盐碱滩" in exp["messages"][2]["content"])
    check("samples: user 题标注非亲身经历",
          "不是你的亲身经历" in usr["messages"][1]["content"]
          and "非亲身经历" in usr["messages"][2]["content"])

    path = sl.write_samples(samples, 1, os.path.join(tmp, "data"))
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    check("samples: jsonl 落盘可读", len(rows) == 2
          and os.path.basename(path) == "self_learn_round1.jsonl")
    sl.write_samples(samples, 1, os.path.join(tmp, "data"))  # 追加语义
    rows = [l for l in open(path, encoding="utf-8") if l.strip()]
    check("samples: 真跑文件为追加", len(rows) == 4)
    return mem, items


def test_state_advance(tmp, items):
    state_path = os.path.join(tmp, "state.json")
    state = sl.load_state(state_path)
    check("state: 初始 round=0 无消费", state["round"] == 0
          and state["consumed_ids"] == [])
    state = sl.mark_consumed(state, [i.item_id for i in items], 1)
    sl.save_state(state, state_path)
    reloaded = sl.load_state(state_path)
    check("state: 推进到 round=1 且记录 id", reloaded["round"] == 1
          and set(reloaded["consumed_ids"]) == {i.item_id for i in items})
    # 已消费条目不再被收集
    mem = LayeredMemory(os.path.join(tmp, "mem"))
    check("state: 已消费条目不重复收集",
          sl.collect_new_items(mem, reloaded) == [])


def test_seed_demo_and_dry_run(tmp):
    mem_dir = os.path.join(tmp, "memory_store_selflearn")
    _mem, added = sl.seed_demo(mem_dir)
    check("seed-demo: 种入 8 条", added == 8, f"added={added}")
    _mem, added2 = sl.seed_demo(mem_dir)
    check("seed-demo: 幂等不重复", added2 == 0)
    mem = LayeredMemory(mem_dir)
    check("seed-demo: 全为 experience 且标注演示种入",
          len(mem.episodic) == 8
          and all(i.provenance == "experience" and i.meta.get("demo_seed")
                  and "demo-seed" in i.tags for i in mem.episodic))
    check("seed-demo: 含盐碱滩短诗与观察器上线",
          any("盐碱滩" in i.text for i in mem.episodic)
          and any("观察器" in i.text for i in mem.episodic))

    state_path = os.path.join(tmp, "dry_state.json")
    log_path = os.path.join(tmp, "dry_log.json")
    data_dir = os.path.join(tmp, "dry_data")
    rc = sl.main(["--seed-demo", "--dry-run", "--memory-dir", mem_dir,
                  "--state", state_path, "--log", log_path,
                  "--data-dir", data_dir])
    check("dry-run: 返回 0", rc == 0)
    preview = os.path.join(data_dir, "self_learn_round1.dryrun.jsonl")
    rows = [json.loads(l) for l in open(preview, encoding="utf-8") if l.strip()]
    check("dry-run: 生成 8 条样本预览", len(rows) == 8)
    check("dry-run: 样本回答标注演示种入",
          all("演示种入" in r["messages"][2]["content"] for r in rows))
    check("dry-run: 不写正式样本文件",
          not os.path.exists(os.path.join(data_dir, "self_learn_round1.jsonl")))
    check("dry-run: 不消费/不推进状态", not os.path.exists(state_path))
    check("dry-run: 不写轮次日志", not os.path.exists(log_path))

    # 未达阈值干跑: 不生成样本
    small_dir = os.path.join(tmp, "small_mem")
    m = LayeredMemory(small_dir)
    m.remember_episode("只有一条经历。", provenance="experience")
    rc = sl.main(["--dry-run", "--memory-dir", small_dir,
                  "--state", os.path.join(tmp, "s2.json"),
                  "--log", os.path.join(tmp, "l2.json"),
                  "--data-dir", os.path.join(tmp, "d2")])
    check("dry-run: 未达阈值不生成样本", rc == 0
          and not os.path.exists(os.path.join(tmp, "d2")))


def test_decide_and_dirs(tmp):
    check("decide: 候选>=当前 promote", sl.decide_promote(5, 5) == "promote"
          and sl.decide_promote(5, 6) == "promote")
    check("decide: 候选<当前 rollback", sl.decide_promote(6, 5) == "rollback")
    check("decide: 评测失败 rollback", sl.decide_promote(None, 8) == "rollback"
          and sl.decide_promote(5, None) == "rollback")

    merged = os.path.join(tmp, "merged05")
    base05 = os.path.join(tmp, "base05")
    os.makedirs(base05)
    open(os.path.join(base05, "config.json"), "w").write("{}")
    check("base-dir: merged05 不存在用 base05",
          sl.resolve_base_dir(None, merged, base05) == base05)
    check("backup: merged05 不存在返回 None",
          sl.backup_merged(merged, os.path.join(tmp, "bak")) is None)
    os.makedirs(merged)
    open(os.path.join(merged, "config.json"), "w").write("{}")
    check("base-dir: merged05 存在优先用它",
          sl.resolve_base_dir(None, merged, base05) == merged)
    check("base-dir: 显式指定优先",
          sl.resolve_base_dir("/x/y", merged, base05) == "/x/y")
    bak = sl.backup_merged(merged, os.path.join(tmp, "bak"))
    check("backup: 备份含 config.json",
          bak is not None and os.path.exists(os.path.join(bak, "config.json")))

    cand = os.path.join(tmp, "candidate05")
    os.makedirs(cand)
    open(os.path.join(cand, "config.json"), "w").write("{}")
    sl.rollback_candidate(cand)
    check("rollback: 候选被删除且 merged 保留",
          not os.path.exists(cand) and os.path.exists(merged))
    os.makedirs(cand)
    open(os.path.join(cand, "config.json"), "w").write('{"v":2}')
    sl.promote_candidate(cand, merged)
    check("promote: 候选成为 merged05",
          not os.path.exists(cand)
          and open(os.path.join(merged, "config.json")).read() == '{"v":2}')


def main():
    with tempfile.TemporaryDirectory(prefix="self_learn_test_") as tmp:
        test_threshold()
        _mem, items = test_source_filter_and_samples(tmp)
        test_state_advance(tmp, items)
        test_seed_demo_and_dry_run(tmp)
        test_decide_and_dirs(tmp)
    total_note = f"{len(FAILURES)} failed" if FAILURES else "all passed"
    print(f"\ntest_self_learn: {total_note}"
          + (f" {FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
