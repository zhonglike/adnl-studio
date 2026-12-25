#!/usr/bin/env python3
"""ADNL 个体组装: 注册导入基座 + 创建/延续个体 Alpha (路线 A)。

默认大脑 (2026-12-18 切换): Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0,
provenance 见 model/BASE_MODEL_05B.md)。旧基座 SmolLM2-135M-Instruct
(见 LEGACY_BASE_MODEL / model/BASE_MODEL.md) 的注册记录保留不删,
与新基座分开记账。

用 entity/ 原型 EntityStore 的命令接口:
  ImportModel  Qwen2.5-0.5B-Instruct (transformer, 开源导入, 强制 provenance)
  CreateEntity Alpha (non_embodied, interfaces=["text"])  # 仅首次

大脑切换与身份连续: EntityStore 没有改绑 entity.model_id 的命令
(模型绑定经命令接口不可变), 因此切换时不新建个体、不改 Alpha 的
entity_id, 只登记新模型, 并在 assembly.json 标注 brain_switch 历史
(含旧 model_id)。entity 记录里的 model_id 是创建时绑定 (历史事实),
assembly.json 的 model_id 是当前默认大脑指针, 两者不一致时以
assembly.json 为准且必须显式标注, 不得假装记录已改绑。

持久化到 model/entity_store/, 并写 assembly.json 清单供 run.py/eval.py 读取。
可重跑幂等: 同名同源模型 / 同名个体已存在则复用, brain_switch 不重复追加。

诚实标注: 基座是开源导入模型, 不是 ADNL 原生/从零训练;
ADNL 增量 = 个体身份 + 分层记忆 + 后续再训练, 能力分开记账。
"""
import json
import os
import sys
import time

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
ENTITY_DIR = os.path.join(os.path.dirname(MODEL_DIR), "entity")
sys.path.insert(0, ENTITY_DIR)
from adnl_entity import EntityStore  # noqa: E402

DEFAULT_STORE = os.path.join(MODEL_DIR, "entity_store")

BASE_MODEL = {
    "name": "Qwen2.5-0.5B-Instruct",
    "architecture": "transformer",
    "source": "Qwen/Qwen2.5-0.5B-Instruct",
    "license": "Apache-2.0",
    "artifact": "model/base05/ (本地权重; model/merged05/ 为 ADNL 再训练合并版)",
    "brain_config": {
        "family": "Qwen2.5",
        "size": "0.5B",
        "variant": "Instruct",
        "params": "0.49B (非嵌入 0.36B)",
        "context_length": 32768,
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "source_url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct",
        "provenance_doc": "model/BASE_MODEL_05B.md",
        "runtime": "CPU, transformers (懒加载)",
        "memory_system": "model/memory.py 分层记忆 (episodic/semantic/working)",
    },
    "capability": {
        "route": "A (导入已有模型继续研发)",
        "base_capability": "语言理解/生成来自基座预训练与指令微调, 属基座能力",
        "adnl_increment": "个体身份 + 分层记忆 + 后续再训练, 单独记账",
        "native": False,
    },
}

# 旧默认大脑 (2026-12-18 前): 仅作历史/provenance 记录保留, 不再作为
# 默认注册; 已有 store 中的注册记录不删。新 store 不主动注册旧基座。
LEGACY_BASE_MODEL = {
    "name": "SmolLM2-135M-Instruct",
    "architecture": "transformer",
    "source": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "license": "Apache-2.0",
    "artifact": "model/base/ (本地权重; model/merged/ 为 ADNL 再训练合并版)",
    "provenance_doc": "model/BASE_MODEL.md",
}

ENTITY = {
    "name": "Alpha",
    "mode": "non_embodied",
    "interfaces": ["text"],
    "origin": "created",
    "source": "adnl-studio model/entity_setup.py",
}


def _model_brief(model):
    """store 中 Model 记录 -> brain_switch 用的简要 provenance。"""
    if model is None:
        return None
    return {
        "model_id": model.model_id,
        "name": model.name,
        "source": model.capability.get("source"),
        "license": model.capability.get("license"),
        "origin": model.capability.get("origin"),
    }


def _read_existing_manifest(store_root):
    path = os.path.join(store_root, "assembly.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def ensure_setup(store_root=None):
    """注册 0.5B 基座 + 创建/延续 Alpha, 幂等。返回清单 dict。

    已有 Alpha (旧基座绑定) 时保持 entity_id 不变, 登记新模型并在
    assembly.json 的 brain_switch 中追加一条切换记录 (含旧 model_id);
    重跑不重复追加。旧基座的模型记录保留不删。
    """
    store_root = store_root or DEFAULT_STORE
    existing = _read_existing_manifest(store_root)
    brain_switch = list(existing.get("brain_switch") or [])
    store = EntityStore(store_root)

    model_id, model_created = None, False
    for m in store.models.values():
        if (m.name == BASE_MODEL["name"]
                and m.capability.get("source") == BASE_MODEL["source"]):
            model_id = m.model_id
            break
    if model_id is None:
        result = store.execute({"command": "ImportModel", **BASE_MODEL})
        model_id, model_created = result["model_id"], True

    # 找已有 Alpha: 优先 assembly.json 记录的 entity_id, 其次已绑新
    # 基座的, 再次最早创建的同名个体。都没有才新建 (绑新基座)。
    alphas = [e for e in store.entities.values() if e.name == ENTITY["name"]]
    entity = None
    for candidate_id in (existing.get("entity_id"),):
        entity = next((e for e in alphas if e.entity_id == candidate_id), None)
        if entity is not None:
            break
    if entity is None:
        entity = next((e for e in alphas if e.model_id == model_id), None)
    if entity is None and alphas:
        entity = sorted(alphas, key=lambda e: (e.created_at, e.entity_id))[0]

    entity_created = False
    if entity is None:
        result = store.execute({"command": "CreateEntity",
                                "model_id": model_id, **ENTITY})
        entity = store.entities[result["entity_id"]]
        entity_created = True
    entity_id = entity.entity_id

    # 大脑切换记账: entity 记录绑定 != 当前默认大脑, 且该 (from,to)
    # 尚未记录时追加一条。entity_id 不变 = 身份连续。
    brain_switch_created = False
    if entity.model_id != model_id:
        already = any(
            s.get("entity_id") == entity_id
            and s.get("from_model_id") == entity.model_id
            and s.get("to_model_id") == model_id
            for s in brain_switch)
        if not already:
            brain_switch.append({
                "entity_id": entity_id,
                "from_model_id": entity.model_id,
                "to_model_id": model_id,
                "from_model": _model_brief(store.models.get(entity.model_id)),
                "to_model": _model_brief(store.models.get(model_id)),
                "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "reason": "Alpha 默认大脑切换 0.5B "
                          "(Qwen/Qwen2.5-0.5B-Instruct, Apache-2.0)",
                "identity_continuity": "entity_id 不变; EntityStore 无改绑"
                                       "命令, entity 记录 model_id 为创建时"
                                       "绑定, assembly.json model_id 为当前"
                                       "默认大脑指针",
            })
            brain_switch_created = True

    previous_model_id = brain_switch[-1]["from_model_id"] if brain_switch else None
    manifest = {
        "model_id": model_id,
        "entity_id": entity_id,
        "entity_name": ENTITY["name"],
        "mode": ENTITY["mode"],
        "interfaces": ENTITY["interfaces"],
        "base_model": {
            "name": BASE_MODEL["name"],
            "architecture": BASE_MODEL["architecture"],
            "source": BASE_MODEL["source"],
            "license": BASE_MODEL["license"],
            "origin": "imported",
            "native": False,
            "provenance_doc": BASE_MODEL["brain_config"]["provenance_doc"],
            "revision": BASE_MODEL["brain_config"]["revision"],
        },
        "previous_model_id": previous_model_id,
        "brain_switch": brain_switch,
        "entity_record_model_id": entity.model_id,
        "store_root": os.path.abspath(store_root),
    }
    with open(os.path.join(store_root, "assembly.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    return {**manifest, "model_created": model_created,
            "entity_created": entity_created,
            "brain_switch_created": brain_switch_created}


def load_manifest(store_root=None):
    """读 assembly.json; 不存在则先 ensure_setup()。"""
    store_root = store_root or DEFAULT_STORE
    path = os.path.join(store_root, "assembly.json")
    if not os.path.exists(path):
        return ensure_setup(store_root)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    print(json.dumps(ensure_setup(), indent=1, ensure_ascii=False))
