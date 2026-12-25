#!/usr/bin/env python3
"""ADNL 分层记忆系统 (Layered Memory) — 纯标准库实现。

三层:
  episodic  情景记忆: 事件/经历, 带时间戳与来源 (provenance)
  semantic  语义记忆: 事实条目, 带来源
  working   工作记忆: 会话内上下文, 不落盘 (进程结束即消失)

来源 (provenance) 五分, 这是能力分账的核心纪律:
  experience      个体亲身经历 (实际发生并被记录的事件)
  user            用户/操作者告知 (别人说的, 不是亲身经历)
  base_knowledge  基座模型预训练知识 (导入能力, 不是亲身经历)
  training        训练/微调注入 (再训练增量, 不是亲身经历)
  web             网络搜索结果 (外部来源, meta 存 url + 抓取时间;
                  不是亲身经历/基座知识, 默认不进自学习训练)

基座知识与训练注入永远不记为亲身经历: 写入时强制标注来源,
注入 prompt 时逐条带来源标签, 模型被要求据此区分。

持久化: episodic/semantic 以 JSON 存于 memory_store/ (默认 model/memory_store/),
原子写 (tmp + os.replace)。检索: 关键词重叠打分, 无外部依赖
(英文按词、CJK 按单字+双字组切分)。
"""
import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict

PROVENANCES = ("experience", "user", "base_knowledge", "training", "web")
LAYERS = ("episodic", "semantic", "working")

# prompt 注入时的人类可读来源标签; 非亲身经历必须显式标注
PROVENANCE_LABELS = {
    "experience": "亲身经历",
    "user": "用户告知（非亲身经历）",
    "base_knowledge": "基座知识（非亲身经历）",
    "training": "训练注入（非亲身经历）",
    "web": "网络搜索（非亲身经历）",
}

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STORE = os.path.join(MODEL_DIR, "memory_store")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


_CJK = re.compile(r"[一-鿿]")
_WORD = re.compile(r"[a-z0-9][a-z0-9_.\-]*")


def tokenize(text):
    """英文/数字按词, CJK 按单字 + 相邻双字组。返回 set。"""
    text = (text or "").lower()
    tokens = set(_WORD.findall(text))
    cjk = _CJK.findall(text)
    tokens.update(cjk)
    tokens.update(a + b for a, b in zip(cjk, cjk[1:]))
    return tokens


def overlap_score(query_tokens, item_tokens):
    """关键词重叠打分: 查询词被条目覆盖的比例, 0..1。"""
    if not query_tokens or not item_tokens:
        return 0.0
    return len(query_tokens & item_tokens) / len(query_tokens)


@dataclass
class MemoryItem:
    item_id: str
    layer: str            # episodic | semantic | working
    text: str
    provenance: str       # experience | user | base_knowledge | training | web
    created_at: str
    tags: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def is_personal_experience(self):
        """只有情景层 + experience 来源才算亲身经历。"""
        return self.layer == "episodic" and self.provenance == "experience"

    def to_dict(self, score=None):
        d = asdict(self)
        d["is_personal_experience"] = self.is_personal_experience
        if score is not None:
            d["score"] = round(score, 4)
        return d


class LayeredMemory:
    """分层记忆。root 为持久化目录 (episodic.json / semantic.json)。"""

    def __init__(self, root=None):
        self.root = root or DEFAULT_STORE
        os.makedirs(self.root, exist_ok=True)
        self._lock = threading.Lock()
        self.episodic = self._load("episodic")
        self.semantic = self._load("semantic")
        self.working = []  # 会话内, 不落盘

    # ---------- persistence ----------
    def _path(self, layer):
        return os.path.join(self.root, f"{layer}.json")

    def _load(self, layer):
        p = self._path(layer)
        if not os.path.exists(p):
            return []
        with open(p, encoding="utf-8") as f:
            return [MemoryItem(**d) for d in json.load(f)]

    def _save(self, layer):
        items = getattr(self, layer)
        tmp = self._path(layer) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump([asdict(i) for i in items], f, indent=1, ensure_ascii=False)
        os.replace(tmp, self._path(layer))

    # ---------- validation ----------
    @staticmethod
    def _check(text, provenance):
        if not text or not str(text).strip():
            raise ValueError("memory text must not be empty")
        if provenance not in PROVENANCES:
            raise ValueError(
                f"provenance must be one of {PROVENANCES}, got {provenance!r}; "
                "来源必须标注, 基座知识/训练注入不得冒充亲身经历")

    # ---------- write API ----------
    def remember_episode(self, text, provenance="experience", tags=None, meta=None):
        """写入情景记忆。provenance 默认 experience; 用户转述应传 'user'。"""
        self._check(text, provenance)
        item = MemoryItem(_id("ep"), "episodic", str(text).strip(), provenance,
                          _now(), list(tags or []), dict(meta or {}))
        with self._lock:
            self.episodic.append(item)
            self._save("episodic")
        return item

    def add_fact(self, text, provenance="user", tags=None, meta=None):
        """写入语义记忆 (事实条目)。基座知识用 provenance='base_knowledge'。"""
        self._check(text, provenance)
        item = MemoryItem(_id("sem"), "semantic", str(text).strip(), provenance,
                          _now(), list(tags or []), dict(meta or {}))
        with self._lock:
            self.semantic.append(item)
            self._save("semantic")
        return item

    def working_add(self, text, role="user"):
        """写入工作记忆 (会话内)。role: user|assistant|system|note。"""
        if not text or not str(text).strip():
            raise ValueError("working memory text must not be empty")
        item = MemoryItem(_id("wm"), "working", str(text).strip(), "experience",
                          _now(), [], {"role": role})
        self.working.append(item)
        return item

    def clear_working(self):
        self.working = []

    # ---------- read API ----------
    def _layer_items(self, layer):
        return {"episodic": self.episodic, "semantic": self.semantic,
                "working": self.working}[layer]

    def list_items(self, layer=None, provenance=None):
        layers = [layer] if layer else list(LAYERS)
        out = []
        for lay in layers:
            for item in self._layer_items(lay):
                if provenance and item.provenance != provenance:
                    continue
                out.append(item)
        return out

    def recall(self, query, layers=("episodic", "semantic"), top_k=5, min_score=0.0):
        """关键词重叠检索。返回 [(item, score), ...] 按分数降序、时间倒序。"""
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scored = []
        for lay in layers:
            for item in self._layer_items(lay):
                hay = tokenize(item.text + " " + " ".join(item.tags))
                s = overlap_score(q_tokens, hay)
                if s > min_score:
                    scored.append((item, s))
        scored.sort(key=lambda p: (p[1], p[0].created_at), reverse=True)
        return scored[:top_k]

    def forget(self, item_id):
        """按 id 删除一条记忆 (任意层)。返回是否删到。"""
        with self._lock:
            for lay in ("episodic", "semantic"):
                items = self._layer_items(lay)
                kept = [i for i in items if i.item_id != item_id]
                if len(kept) != len(items):
                    setattr(self, lay, kept)
                    self._save(lay)
                    return True
            kept = [i for i in self.working if i.item_id != item_id]
            if len(kept) != len(self.working):
                self.working = kept
                return True
        return False

    # ---------- accounting ----------
    def counts(self):
        return {lay: len(self._layer_items(lay)) for lay in LAYERS}

    def provenance_summary(self):
        """能力/来源分账: 各层按来源计数, 亲身经历单独列出。"""
        summary = {}
        for lay in LAYERS:
            per = {p: 0 for p in PROVENANCES}
            for item in self._layer_items(lay):
                per[item.provenance] = per.get(item.provenance, 0) + 1
            summary[lay] = per
        summary["personal_experiences"] = sum(
            1 for i in self.episodic if i.is_personal_experience)
        return summary


def format_for_prompt(recalled):
    """把 recall() 结果格式化为 prompt 注入文本, 逐条带来源标签。

    recalled: [(MemoryItem, score), ...]。空则返回空串。
    """
    if not recalled:
        return ""
    lines = ["[检索到的记忆 — 注意区分来源, 只有标注“亲身经历”的才是你实际经历过的事]"]
    for item, _score in recalled:
        label = PROVENANCE_LABELS.get(item.provenance, item.provenance)
        layer_cn = {"episodic": "情景", "semantic": "语义", "working": "工作"}[item.layer]
        line = f"- ({layer_cn}·{label}·{item.created_at}) {item.text}"
        if item.provenance == "web" and item.meta.get("url"):
            line += f" 来源URL: {item.meta['url']}"
            if item.meta.get("fetched_at"):
                line += f"（抓取时间 {item.meta['fetched_at']}）"
        lines.append(line)
    return "\n".join(lines)
