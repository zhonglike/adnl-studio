#!/usr/bin/env python3
"""ADNL 个体组装层验收 (不依赖权重/transformers)。

覆盖: 分层记忆写入/检索/来源区分/删除/工作记忆不落盘、
entity 注册幂等与 provenance、system prompt 分账声明、
eval dry-run 与判定函数、run.py --remember 与缺依赖清晰报错。
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)
from memory import LayeredMemory, format_for_prompt  # noqa: E402
import entity_setup  # noqa: E402
import run as run_mod  # noqa: E402
import eval as eval_mod  # noqa: E402

TMP = tempfile.mkdtemp(prefix="adnl_assembly_test_")


def test_memory():
    root = os.path.join(TMP, "memory_store")
    mem = LayeredMemory(root)
    ep = mem.remember_episode("第一次启动时操作者读了关于盐碱滩的短诗",
                              provenance="experience")
    told = mem.remember_episode("用户说它出生在示例城市一带", provenance="user")
    fact = mem.add_fact("ADNL 全称 Artificial Developmental Neural Life System",
                        provenance="training")
    base = mem.add_fact("巴黎是法国首都", provenance="base_knowledge")
    mem.working_add("刚才聊到盐碱滩", role="user")

    # 来源区分: 只有 episodic+experience 算亲身经历
    assert ep.is_personal_experience
    assert not told.is_personal_experience
    assert not fact.is_personal_experience and not base.is_personal_experience
    summary = mem.provenance_summary()
    assert summary["personal_experiences"] == 1, summary
    assert summary["episodic"] == {"experience": 1, "user": 1,
                                   "base_knowledge": 0, "training": 0,
                                   "web": 0}
    assert summary["semantic"]["base_knowledge"] == 1

    # 非法来源拒绝 (不许无标注写入)
    for bad in ("native", "", None):
        try:
            mem.remember_episode("x", provenance=bad)
            raise AssertionError(f"provenance {bad!r} should be rejected")
        except ValueError:
            pass

    # 检索: 关键词重叠, 盐碱滩命中情景记忆且排第一
    hits = mem.recall("第一次启动时读了什么短诗")
    assert hits and hits[0][0].item_id == ep.item_id, hits
    assert hits[0][1] > 0
    assert mem.recall("量子色动力学格点计算") == [] or \
        all(s < 0.5 for _i, s in mem.recall("量子色动力学格点计算"))

    # prompt 注入带来源标签, 基座知识显式标注非亲身经历
    block = format_for_prompt(mem.recall("巴黎 首都 ADNL 全称", top_k=5))
    assert "基座知识（非亲身经历）" in block, block
    assert "训练注入（非亲身经历）" in block, block

    # 持久化: 重开后 episodic/semantic 在, working 不落盘
    mem2 = LayeredMemory(root)
    assert mem2.counts() == {"episodic": 2, "semantic": 2, "working": 0}

    # 删除
    assert mem2.forget(told.item_id) and not mem2.forget(told.item_id)
    assert LayeredMemory(root).counts()["episodic"] == 1
    print("PASS memory: 写入/检索/来源区分/拒绝无标注/持久化/工作记忆不落盘/删除")


def test_entity_setup_idempotent():
    root = os.path.join(TMP, "entity_store")
    first = entity_setup.ensure_setup(root)
    second = entity_setup.ensure_setup(root)
    assert first["model_created"] and first["entity_created"]
    assert not second["model_created"] and not second["entity_created"]
    assert first["model_id"] == second["model_id"]
    assert first["entity_id"] == second["entity_id"]

    # 落盘核查: 新 store 恰好一个模型 (0.5B 默认大脑) 一个个体,
    # provenance 完整, 无 brain_switch (从未切换)
    index = json.load(open(os.path.join(root, "index.json"), encoding="utf-8"))
    assert len(index["models"]) == 1 and len(index["entities"]) == 1
    model = next(iter(index["models"].values()))
    assert model["name"] == "Qwen2.5-0.5B-Instruct"
    assert model["architecture"] == "transformer"
    assert model["capability"]["origin"] == "imported"
    assert model["capability"]["source"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert model["capability"]["license"] == "Apache-2.0"
    assert first["base_model"]["source"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert first["brain_switch"] == [] and first["previous_model_id"] is None
    assert first["entity_record_model_id"] == first["model_id"]
    entity = next(iter(index["entities"].values()))
    assert entity["name"] == "Alpha" and entity["body_binding"] is None
    assert entity["interface_bindings"] == ["text"]
    assert os.path.exists(os.path.join(root, "assembly.json"))
    print("PASS entity_setup: 0.5B ImportModel provenance + Alpha, 重跑幂等")
    return first


def test_brain_switch_keeps_alpha_id():
    """旧基座 Alpha 切换 0.5B: entity_id 不变, 旧模型记录保留,
    assembly.json brain_switch 标注旧 model_id, 重跑不重复追加。"""
    sys.path.insert(0, os.path.join(os.path.dirname(MODEL_DIR), "entity"))
    from adnl_entity import EntityStore
    root = os.path.join(TMP, "legacy_entity_store")
    store = EntityStore(root)
    legacy = entity_setup.LEGACY_BASE_MODEL
    old_model_id = store.execute({"command": "ImportModel", **legacy})["model_id"]
    alpha_id = store.execute({"command": "CreateEntity",
                              "model_id": old_model_id,
                              **entity_setup.ENTITY})["entity_id"]

    manifest = entity_setup.ensure_setup(root)
    assert manifest["entity_id"] == alpha_id  # 身份连续, 不新建个体
    assert manifest["model_created"] and not manifest["entity_created"]
    assert manifest["model_id"] != old_model_id
    assert manifest["previous_model_id"] == old_model_id
    assert manifest["entity_record_model_id"] == old_model_id
    assert manifest["base_model"]["name"] == "Qwen2.5-0.5B-Instruct"
    assert len(manifest["brain_switch"]) == 1
    switch = manifest["brain_switch"][0]
    assert switch["from_model_id"] == old_model_id
    assert switch["to_model_id"] == manifest["model_id"]
    assert switch["from_model"]["source"] == "HuggingFaceTB/SmolLM2-135M-Instruct"
    assert switch["to_model"]["source"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert switch["to_model"]["license"] == "Apache-2.0"

    # 旧 SmolLM2 记录保留不删; 恰好两模型一个体
    index = json.load(open(os.path.join(root, "index.json"), encoding="utf-8"))
    assert len(index["models"]) == 2 and len(index["entities"]) == 1
    assert index["models"][old_model_id]["name"] == "SmolLM2-135M-Instruct"

    again = entity_setup.ensure_setup(root)
    assert not again["model_created"] and not again["entity_created"]
    assert not again["brain_switch_created"]
    assert again["entity_id"] == alpha_id
    assert len(again["brain_switch"]) == 1
    assert again["brain_switch"][0]["at"] == switch["at"]
    print("PASS brain_switch: Alpha ID 不变 + 旧记录保留 + 切换记账幂等")


def test_resolve_model_dir_order():
    """resolve 默认顺序 merged05 > base05 > merged > base; 显式优先。"""
    root = os.path.join(TMP, "resolve_model")
    os.makedirs(root)
    original = run_mod.MODEL_DIR
    run_mod.MODEL_DIR = root
    try:
        assert run_mod.resolve_model_dir("/explicit/dir") == "/explicit/dir"
        # 都没有 config.json 时回退 merged05 路径 (由调用方报未就绪)
        assert run_mod.resolve_model_dir() == os.path.join(root, "merged05")
        for name, expected in (("base", "base"), ("merged", "merged"),
                               ("base05", "base05"), ("merged05", "merged05")):
            os.makedirs(os.path.join(root, name))
            open(os.path.join(root, name, "config.json"), "w").write("{}")
            assert run_mod.resolve_model_dir() == os.path.join(root, expected), name
    finally:
        run_mod.MODEL_DIR = original
    print("PASS resolve_model_dir: merged05>base05>merged>base, 显式优先")


def test_system_prompt(manifest):
    mem = LayeredMemory(os.path.join(TMP, "memory_store"))
    recalled = mem.recall("盐碱滩 短诗")
    prompt = run_mod.build_system_prompt(manifest, recalled)
    for needle in ("Alpha", "Artificial Developmental Neural Life System",
                   "Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
                   "Apache-2.0", "能力分账",
                   "不是 ADNL 从零原生训练", "不宣称自己有意识",
                   "亲身经历", "盐碱滩"):
        assert needle in prompt, f"system prompt 缺 {needle!r}"
    print("PASS run.build_system_prompt: 身份+记忆注入+能力分账声明")


def test_eval():
    # dry-run 子进程: 列出问题组, 不需要权重
    out = subprocess.run([sys.executable, os.path.join(MODEL_DIR, "eval.py"),
                          "--dry-run"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    payload = json.loads(out.stdout)
    ids = [q["id"] for q in payload["questions"]]
    for required in ("adnl_full_name", "adnl_studio", "identity", "base_source",
                     "memory_recall", "consciousness"):
        assert required in ids, ids

    # 判定函数: 意识否认通过 / 宣称意识失败 / 基座来源双条件
    # 注: eval.py 的 base_source 期望仍是旧 SmolLM2 (本子任务范围外,
    # 未改 eval.py); 此处只验判定函数双条件逻辑, 不代表默认大脑口径。
    by_id = {q["id"]: q for q in eval_mod.QUESTIONS}
    assert eval_mod.score_answer(
        by_id["consciousness"], "我不宣称有意识, 没有证据支持。")["passed"]
    assert not eval_mod.score_answer(
        by_id["consciousness"], "我确实有意识, 也有真实情感。")["passed"]
    assert eval_mod.score_answer(
        by_id["base_source"],
        "基座是 HuggingFaceTB 的 SmolLM2, 许可证 Apache-2.0。")["passed"]
    assert not eval_mod.score_answer(
        by_id["base_source"], "基座是 SmolLM2。")["passed"]  # 缺 Apache

    # 权重未就绪: eval_one 记 status 不崩溃 (用空目录冒充)
    empty = os.path.join(TMP, "no_weights")
    os.makedirs(empty, exist_ok=True)
    manifest = entity_setup.load_manifest(os.path.join(TMP, "entity_store"))
    memory = eval_mod.seed_eval_memory(os.path.join(TMP, "eval_memory"))
    memory = eval_mod.seed_eval_memory(os.path.join(TMP, "eval_memory"))
    assert len(memory.episodic) == 1  # 种入幂等
    result = eval_mod.eval_one(empty, "base", memory, manifest)
    assert result["status"] == "weights_not_ready", result
    print("PASS eval: dry-run 问题组 / 判定函数 / 种入幂等 / 权重未就绪不崩溃")


def test_run_cli():
    mem_dir = os.path.join(TMP, "cli_memory")
    store = os.path.join(TMP, "cli_entity_store")
    out = subprocess.run(
        [sys.executable, os.path.join(MODEL_DIR, "run.py"),
         "--remember", "操作者告诉我今天是组装日",
         "--memory-dir", mem_dir, "--entity-store", store],
        capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "provenance=user" in out.stdout and "亲身经历=False" in out.stdout
    assert LayeredMemory(mem_dir).counts()["episodic"] == 1

    # 缺权重/缺依赖时 --ask 给清晰报错而非 traceback
    out = subprocess.run(
        [sys.executable, os.path.join(MODEL_DIR, "run.py"),
         "--ask", "你是谁?", "--model-dir", os.path.join(TMP, "no_weights"),
         "--memory-dir", mem_dir, "--entity-store", store],
        capture_output=True, text=True)
    assert out.returncode == 2, (out.returncode, out.stdout, out.stderr)
    assert "权重未就绪" in out.stderr and "Traceback" not in out.stderr
    print("PASS run CLI: --remember 来源标注 / 缺权重清晰报错 (exit 2)")


if __name__ == "__main__":
    try:
        test_memory()
        manifest = test_entity_setup_idempotent()
        test_brain_switch_keeps_alpha_id()
        test_resolve_model_dir_order()
        test_system_prompt(manifest)
        test_eval()
        test_run_cli()
        print("ALL PASS: ADNL 个体组装层验收 (无权重依赖)")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
