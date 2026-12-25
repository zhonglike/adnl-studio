"""ADNL 原生模型：身份 / 情景记忆 / 睡眠巩固模块。

纯 numpy + 标准库。设计约束（规模口径：100k 神经元，
感官 20k / 隐藏记忆 60k / 运动 10k / 调制 10k）：

* 情景向量维度完全可配（构造时给定或首条写入时推断），不假设小维度；
  向量以 float32 存储，单条写入 / 新颖度计算均为 O(D)。
* 新颖度在写入时相对「已有情景质心」在线计算（余弦距离），
  避免回放采样时做 O(N^2 * D) 的两两比较；需要精确两两新颖度时
  可显式调用 :meth:`EpisodicMemory.recompute_novelty`（分块计算）。
* 回放批次只堆叠被采样的 B 条向量（B x D），供父代理核心做权重更新。
* 大维度序列化请用 npz；json 仅适合小维度 / 调试（会展开全部浮点数）。

来源标注（provenance）：每条情景必须标注 source ∈
{"experience", "teacher", "replay"}，区分个体自身经验、教师示范与
睡眠回放再注入，来源计数在 stats() 中分开记账，不冒充原生经验。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

__all__ = [
    "SOURCES",
    "Episode",
    "EpisodicMemory",
    "Consolidation",
    "Consolidator",
    "IdentityState",
    "behavior_continuity",
]

SOURCES = ("experience", "teacher", "replay")


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------

def _as_pattern(vec: Any, name: str) -> np.ndarray:
    """转成一维 float32 副本并校验有限性。"""
    arr = np.array(vec, dtype=np.float32, copy=True)
    if arr.ndim != 1:
        raise ValueError(f"{name} 必须是一维向量，收到 shape={arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} 不能为空向量")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 含有 NaN/Inf")
    return arr


def _atomic_write_bytes(path: str, write_fn) -> None:
    """先写同目录临时文件再 os.replace，避免半写文件被当成有效存档。"""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            write_fn(fh)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


# --------------------------------------------------------------------------
# 情景记忆
# --------------------------------------------------------------------------

@dataclass
class Episode:
    """一条情景片段。向量为 float32 一维数组（维度可配，如感官 20k）。"""

    episode_id: int
    tick: int
    sensory_pattern: np.ndarray
    motor_pattern: np.ndarray
    reward: float
    context_id: Any  # str 或 int，原样保留
    source: str = "experience"
    novelty: float = 1.0  # 写入时相对已有质心的余弦距离，归一到 [0, 1]

    def to_dict(self, copy: bool = True) -> dict:
        return {
            "episode_id": self.episode_id,
            "tick": self.tick,
            "sensory_pattern": self.sensory_pattern.copy() if copy else self.sensory_pattern,
            "motor_pattern": self.motor_pattern.copy() if copy else self.motor_pattern,
            "reward": self.reward,
            "context_id": self.context_id,
            "source": self.source,
            "novelty": self.novelty,
        }


class EpisodicMemory:
    """有容量上限的情景记忆。

    Parameters
    ----------
    capacity:
        最多保留的情景条数（>=1）。满时按 ``eviction`` 淘汰一条再写入。
    sensory_dim, motor_dim:
        向量维度；为 None 时由首条写入推断，之后强制一致。
        100k 规模下典型 sensory_dim=20000、motor_dim=10000。
    eviction:
        ``"fifo"``（默认，淘汰最旧）或 ``"salience"``
        （淘汰 |reward| + novelty 最低者）。
    """

    def __init__(
        self,
        capacity: int = 10000,
        sensory_dim: Optional[int] = None,
        motor_dim: Optional[int] = None,
        eviction: str = "fifo",
    ) -> None:
        if int(capacity) < 1:
            raise ValueError("capacity 必须 >= 1")
        if eviction not in ("fifo", "salience"):
            raise ValueError(f"未知 eviction 策略: {eviction!r}")
        for name, dim in (("sensory_dim", sensory_dim), ("motor_dim", motor_dim)):
            if dim is not None and int(dim) < 1:
                raise ValueError(f"{name} 必须 >= 1")
        self.capacity = int(capacity)
        self.sensory_dim = int(sensory_dim) if sensory_dim is not None else None
        self.motor_dim = int(motor_dim) if motor_dim is not None else None
        self.eviction = eviction
        self._episodes: list[Episode] = []
        self._next_id = 0
        self._evicted_count = 0
        # 感官向量运行和（float64 累加保精度），用于 O(D) 在线新颖度。
        self._sensory_sum: Optional[np.ndarray] = (
            np.zeros(self.sensory_dim, dtype=np.float64)
            if self.sensory_dim is not None
            else None
        )

    # -- 基本容器接口 ------------------------------------------------------

    def __len__(self) -> int:
        return len(self._episodes)

    def __iter__(self):
        return iter(self.all())

    def __getitem__(self, index: int) -> dict:
        return self._episodes[index].to_dict()

    @property
    def evicted_count(self) -> int:
        return self._evicted_count

    def all(self) -> list[dict]:
        """全部情景（按写入顺序，向量为副本）。"""
        return [ep.to_dict() for ep in self._episodes]

    def get(self, index: int) -> dict:
        """按位置取（0 为最旧，支持负索引）。"""
        return self._episodes[index].to_dict()

    def get_by_id(self, episode_id: int) -> dict:
        for ep in self._episodes:
            if ep.episode_id == episode_id:
                return ep.to_dict()
        raise KeyError(f"episode_id 不存在（可能已被淘汰）: {episode_id}")

    def clear(self) -> None:
        self._episodes.clear()
        if self._sensory_sum is not None:
            self._sensory_sum[:] = 0.0

    def stats(self) -> dict:
        by_source = {s: 0 for s in SOURCES}
        for ep in self._episodes:
            by_source[ep.source] += 1
        rewards = [ep.reward for ep in self._episodes]
        return {
            "size": len(self._episodes),
            "capacity": self.capacity,
            "sensory_dim": self.sensory_dim,
            "motor_dim": self.motor_dim,
            "eviction": self.eviction,
            "evicted_count": self._evicted_count,
            "next_id": self._next_id,
            "by_source": by_source,
            "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
            "mean_novelty": (
                float(np.mean([ep.novelty for ep in self._episodes]))
                if self._episodes else 0.0
            ),
        }

    # -- 写入 --------------------------------------------------------------

    def _online_novelty(self, sensory: np.ndarray) -> float:
        """相对已有情景质心的余弦距离，归一到 [0, 1]；首条为 1.0。"""
        if not self._episodes or self._sensory_sum is None:
            return 1.0
        centroid = self._sensory_sum / len(self._episodes)
        if float(np.linalg.norm(sensory)) == 0.0:
            return 0.0
        if float(np.linalg.norm(centroid)) == 0.0:
            return 1.0
        cos = _cosine(sensory, centroid)
        return float(min(1.0, max(0.0, (1.0 - cos) / 2.0)))

    def _evict_one(self) -> None:
        if self.eviction == "fifo":
            idx = 0
        else:  # salience：淘汰 |reward| + novelty 最低者（并列取最旧）
            idx = min(
                range(len(self._episodes)),
                key=lambda i: abs(self._episodes[i].reward) + self._episodes[i].novelty,
            )
        evicted = self._episodes.pop(idx)
        if self._sensory_sum is not None:
            self._sensory_sum -= evicted.sensory_pattern.astype(np.float64)
        self._evicted_count += 1

    def add(
        self,
        tick: int,
        sensory_pattern: Any,
        motor_pattern: Any,
        reward: float,
        context_id: Any,
        source: str = "experience",
        novelty: Optional[float] = None,
    ) -> int:
        """写入一条情景，返回单调递增的 episode_id（淘汰后不复用）。

        ``novelty`` 为 None 时在线计算；显式传入时须在 [0, 1]。
        """
        if source not in SOURCES:
            raise ValueError(f"source 必须是 {SOURCES} 之一，收到 {source!r}")
        if not isinstance(context_id, (str, int)) or isinstance(context_id, bool):
            raise ValueError("context_id 必须是 str 或 int")
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError("reward 必须是有限数")
        tick = int(tick)
        if tick < 0:
            raise ValueError("tick 必须 >= 0")

        sensory = _as_pattern(sensory_pattern, "sensory_pattern")
        motor = _as_pattern(motor_pattern, "motor_pattern")
        if self.sensory_dim is None:
            self.sensory_dim = int(sensory.size)
            self._sensory_sum = np.zeros(self.sensory_dim, dtype=np.float64)
        elif sensory.size != self.sensory_dim:
            raise ValueError(
                f"sensory_pattern 维度 {sensory.size} != sensory_dim {self.sensory_dim}"
            )
        if self.motor_dim is None:
            self.motor_dim = int(motor.size)
        elif motor.size != self.motor_dim:
            raise ValueError(
                f"motor_pattern 维度 {motor.size} != motor_dim {self.motor_dim}"
            )

        if novelty is None:
            novelty_val = self._online_novelty(sensory)
        else:
            novelty_val = float(novelty)
            if not (0.0 <= novelty_val <= 1.0):
                raise ValueError("novelty 必须在 [0, 1]")

        while len(self._episodes) >= self.capacity:
            self._evict_one()

        ep = Episode(
            episode_id=self._next_id,
            tick=tick,
            sensory_pattern=sensory,
            motor_pattern=motor,
            reward=reward,
            context_id=context_id,
            source=source,
            novelty=novelty_val,
        )
        self._next_id += 1
        self._episodes.append(ep)
        assert self._sensory_sum is not None
        self._sensory_sum += sensory.astype(np.float64)
        return ep.episode_id

    # -- 检索 / 新颖度重算 ---------------------------------------------------

    def _sensory_matrix(self) -> np.ndarray:
        """堆叠感官矩阵 (N, D) float32（瞬态，不缓存，避免大维度双份内存）。"""
        if not self._episodes:
            dim = self.sensory_dim or 0
            return np.zeros((0, dim), dtype=np.float32)
        return np.stack([ep.sensory_pattern for ep in self._episodes])

    def nearest(self, sensory_pattern: Any, k: int = 5) -> list[dict]:
        """按余弦相似度取最接近的 k 条，附 ``similarity`` 字段，降序。"""
        if not self._episodes:
            return []
        query = _as_pattern(sensory_pattern, "sensory_pattern")
        if self.sensory_dim is not None and query.size != self.sensory_dim:
            raise ValueError(
                f"查询维度 {query.size} != sensory_dim {self.sensory_dim}"
            )
        mat = self._sensory_matrix()
        norms = np.linalg.norm(mat, axis=1)
        qnorm = float(np.linalg.norm(query))
        if qnorm == 0.0:
            sims = np.zeros(len(self._episodes), dtype=np.float64)
        else:
            denom = np.where(norms == 0.0, 1.0, norms) * qnorm
            sims = (mat @ query).astype(np.float64) / denom
            sims = np.where(norms == 0.0, 0.0, sims)
        k = max(0, min(int(k), len(self._episodes)))
        order = np.argsort(-sims)[:k]
        out = []
        for i in order:
            d = self._episodes[int(i)].to_dict()
            d["similarity"] = float(sims[int(i)])
            out.append(d)
        return out

    def recompute_novelty(self, mode: str = "centroid", chunk: int = 256) -> None:
        """重算全部情景的新颖度。

        ``centroid``：相对全体质心（O(N*D)，与在线口径接近）；
        ``nearest``：1 - 与最近邻的余弦相似度（精确，分块 O(N^2*D)，
        大维度 + 大容量时慎用）。
        """
        n = len(self._episodes)
        if n == 0:
            return
        if mode == "centroid":
            centroid = self._sensory_sum / n  # type: ignore[operator]
            for ep in self._episodes:
                if float(np.linalg.norm(ep.sensory_pattern)) == 0.0:
                    ep.novelty = 0.0
                elif float(np.linalg.norm(centroid)) == 0.0:
                    ep.novelty = 1.0
                else:
                    cos = _cosine(ep.sensory_pattern, centroid)
                    ep.novelty = float(min(1.0, max(0.0, (1.0 - cos) / 2.0)))
        elif mode == "nearest":
            if n == 1:
                self._episodes[0].novelty = 1.0
                return
            mat = self._sensory_matrix().astype(np.float64)
            norms = np.linalg.norm(mat, axis=1)
            unit = mat / np.where(norms == 0.0, 1.0, norms)[:, None]
            unit[norms == 0.0] = 0.0
            for start in range(0, n, max(1, int(chunk))):
                block = unit[start:start + chunk] @ unit.T  # (b, N)
                for j in range(block.shape[0]):
                    block[j, start + j] = -np.inf  # 排除自身
                best = np.max(block, axis=1)
                for j in range(block.shape[0]):
                    cos = float(best[j])
                    self._episodes[start + j].novelty = float(
                        min(1.0, max(0.0, (1.0 - cos) / 2.0))
                    )
        else:
            raise ValueError(f"未知 mode: {mode!r}（centroid / nearest）")

    # -- 序列化 --------------------------------------------------------------

    def _meta(self) -> dict:
        return {
            "format": "adnl-episodic-memory/v1",
            "capacity": self.capacity,
            "sensory_dim": self.sensory_dim,
            "motor_dim": self.motor_dim,
            "eviction": self.eviction,
            "next_id": self._next_id,
            "evicted_count": self._evicted_count,
            "episode_ids": [ep.episode_id for ep in self._episodes],
            "ticks": [ep.tick for ep in self._episodes],
            "rewards": [ep.reward for ep in self._episodes],
            "context_ids": [ep.context_id for ep in self._episodes],
            "sources": [ep.source for ep in self._episodes],
            "novelties": [ep.novelty for ep in self._episodes],
        }

    @classmethod
    def _from_parts(cls, meta: dict, sensory: np.ndarray, motor: np.ndarray) -> "EpisodicMemory":
        mem = cls(
            capacity=meta["capacity"],
            sensory_dim=meta.get("sensory_dim"),
            motor_dim=meta.get("motor_dim"),
            eviction=meta.get("eviction", "fifo"),
        )
        mem._next_id = int(meta.get("next_id", 0))
        mem._evicted_count = int(meta.get("evicted_count", 0))
        for i in range(len(meta["episode_ids"])):
            ep = Episode(
                episode_id=int(meta["episode_ids"][i]),
                tick=int(meta["ticks"][i]),
                sensory_pattern=np.array(sensory[i], dtype=np.float32, copy=True),
                motor_pattern=np.array(motor[i], dtype=np.float32, copy=True),
                reward=float(meta["rewards"][i]),
                context_id=meta["context_ids"][i],
                source=str(meta["sources"][i]),
                novelty=float(meta["novelties"][i]),
            )
            if ep.source not in SOURCES:
                raise ValueError(f"存档中 source 非法: {ep.source!r}")
            mem._episodes.append(ep)
            if mem._sensory_sum is not None:
                mem._sensory_sum += ep.sensory_pattern.astype(np.float64)
        return mem

    def save_npz(self, path: str, compressed: bool = False) -> None:
        """保存为 npz（大维度推荐）。compressed=True 体积小但 20k 维时较慢。"""
        meta_json = json.dumps(self._meta(), ensure_ascii=False)
        sensory = self._sensory_matrix()
        motor = (
            np.stack([ep.motor_pattern for ep in self._episodes])
            if self._episodes
            else np.zeros((0, self.motor_dim or 0), dtype=np.float32)
        )
        save = np.savez_compressed if compressed else np.savez

        def _write(fh):
            save(fh, sensory=sensory, motor=motor, meta=np.array(meta_json))

        _atomic_write_bytes(path, _write)

    @classmethod
    def load_npz(cls, path: str) -> "EpisodicMemory":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            sensory = np.array(data["sensory"], dtype=np.float32)
            motor = np.array(data["motor"], dtype=np.float32)
        return cls._from_parts(meta, sensory, motor)

    def save_json(self, path: str) -> None:
        """保存为 json（展开全部浮点数，仅适合小维度 / 调试）。"""
        payload = self._meta()
        payload["sensory_patterns"] = [ep.sensory_pattern.tolist() for ep in self._episodes]
        payload["motor_patterns"] = [ep.motor_pattern.tolist() for ep in self._episodes]
        text = json.dumps(payload, ensure_ascii=False)
        _atomic_write_bytes(path, lambda fh: fh.write(text.encode("utf-8")))

    @classmethod
    def load_json(cls, path: str) -> "EpisodicMemory":
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        sensory = np.array(payload.pop("sensory_patterns"), dtype=np.float32)
        motor = np.array(payload.pop("motor_patterns"), dtype=np.float32)
        if sensory.ndim == 1:  # 空记忆时为 []
            sensory = sensory.reshape(0, payload.get("sensory_dim") or 0)
        if motor.ndim == 1:
            motor = motor.reshape(0, payload.get("motor_dim") or 0)
        return cls._from_parts(payload, sensory, motor)


# --------------------------------------------------------------------------
# 睡眠巩固（回放采样）
# --------------------------------------------------------------------------

class Consolidation:
    """睡眠回放：按 reward 幅度与新颖度加权采样情景，生成回放批次。

    优先级 score = reward_weight * |reward|/max|reward|
                 + novelty_weight * novelty
    采样概率 p ∝ (epsilon + score) ** (1/temperature)。
    用 |reward| 是因为强负奖励（厌恶经验）同样值得巩固；
    只想回放正奖励时把负奖励情景的 reward 在写入前自行处理，
    或调高 novelty_weight 相对权重。

    本类只负责采样与记账，不做权重更新——批次交给父代理核心。
    """

    def __init__(
        self,
        memory: EpisodicMemory,
        reward_weight: float = 1.0,
        novelty_weight: float = 1.0,
        temperature: float = 1.0,
        epsilon: float = 1e-3,
        seed: Optional[int] = None,
    ) -> None:
        if reward_weight < 0 or novelty_weight < 0:
            raise ValueError("reward_weight / novelty_weight 不能为负")
        if reward_weight == 0 and novelty_weight == 0:
            raise ValueError("reward_weight 与 novelty_weight 不能同时为 0")
        if temperature <= 0:
            raise ValueError("temperature 必须 > 0")
        if epsilon < 0:
            raise ValueError("epsilon 不能为负")
        self.memory = memory
        self.reward_weight = float(reward_weight)
        self.novelty_weight = float(novelty_weight)
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)
        self._rng = np.random.default_rng(seed)
        self.consolidation_count = 0
        self.total_replayed = 0

    def priority_scores(self) -> np.ndarray:
        """每条情景的优先级分数（顺序与 memory.all() 一致）。"""
        eps = self.memory._episodes
        if not eps:
            return np.zeros(0, dtype=np.float64)
        rewards = np.abs(np.array([ep.reward for ep in eps], dtype=np.float64))
        novelties = np.array([ep.novelty for ep in eps], dtype=np.float64)
        max_r = float(rewards.max())
        norm_reward = rewards / max_r if max_r > 0 else np.zeros_like(rewards)
        return self.reward_weight * norm_reward + self.novelty_weight * novelties

    def sampling_probabilities(self) -> np.ndarray:
        scores = self.priority_scores()
        if scores.size == 0:
            return scores
        weights = (self.epsilon + scores) ** (1.0 / self.temperature)
        total = float(weights.sum())
        if total <= 0:  # epsilon=0 且全部分数为 0 时退化为均匀
            return np.full(scores.shape, 1.0 / scores.size)
        return weights / total

    def _draw_indices(self, batch_size: int, replace: bool,
                      rng: Optional[np.random.Generator]) -> np.ndarray:
        n = len(self.memory)
        if n == 0:
            raise ValueError("情景记忆为空，无法回放采样")
        if int(batch_size) < 1:
            raise ValueError("batch_size 必须 >= 1")
        gen = rng if rng is not None else self._rng
        size = int(batch_size) if replace else min(int(batch_size), n)
        probs = self.sampling_probabilities()
        return gen.choice(n, size=size, replace=replace, p=probs)

    def sample(self, batch_size: int, replace: bool = False,
               rng: Optional[np.random.Generator] = None) -> list[dict]:
        """采样情景 dict 列表（向量为副本）。不计入巩固次数。"""
        idx = self._draw_indices(batch_size, replace, rng)
        return [self.memory._episodes[int(i)].to_dict() for i in idx]

    def replay_batch(self, batch_size: int, replace: bool = False,
                     rng: Optional[np.random.Generator] = None) -> dict:
        """生成供权重更新的回放批次（堆叠数组）。不计入巩固次数。

        返回 dict：
            sensory (B, sensory_dim) float32 / motor (B, motor_dim) float32
            rewards (B,) float64 / ticks (B,) int64 / novelties (B,) float64
            priorities (B,) / sampling_probabilities (B,)
            episode_ids / context_ids / sources（list，保留原始来源标注）
            batch_source="replay"
        """
        idx = self._draw_indices(batch_size, replace, rng)
        chosen = [self.memory._episodes[int(i)] for i in idx]
        probs = self.sampling_probabilities()
        scores = self.priority_scores()
        return {
            "sensory": np.stack([ep.sensory_pattern for ep in chosen]),
            "motor": np.stack([ep.motor_pattern for ep in chosen]),
            "rewards": np.array([ep.reward for ep in chosen], dtype=np.float64),
            "ticks": np.array([ep.tick for ep in chosen], dtype=np.int64),
            "novelties": np.array([ep.novelty for ep in chosen], dtype=np.float64),
            "priorities": scores[idx],
            "sampling_probabilities": probs[idx],
            "episode_ids": [ep.episode_id for ep in chosen],
            "context_ids": [ep.context_id for ep in chosen],
            "sources": [ep.source for ep in chosen],
            "batch_source": "replay",
        }

    def consolidate(self, batch_size: int, n_batches: int = 1,
                    replace: bool = False,
                    rng: Optional[np.random.Generator] = None):
        """执行一次（或 n_batches 次）睡眠巩固并记账。

        n_batches=1 返回单个批次 dict；>1 返回批次 list。
        consolidation_count 按批次数累加，total_replayed 按条数累加。
        """
        if int(n_batches) < 1:
            raise ValueError("n_batches 必须 >= 1")
        batches = []
        for _ in range(int(n_batches)):
            batch = self.replay_batch(batch_size, replace=replace, rng=rng)
            batch["consolidation_index"] = self.consolidation_count
            self.consolidation_count += 1
            self.total_replayed += len(batch["episode_ids"])
            batches.append(batch)
        return batches[0] if len(batches) == 1 else batches

    # 睡眠回放的别名，语义相同。
    sleep_replay = consolidate

    def stats(self) -> dict:
        return {
            "consolidation_count": self.consolidation_count,
            "total_replayed": self.total_replayed,
            "memory_size": len(self.memory),
            "reward_weight": self.reward_weight,
            "novelty_weight": self.novelty_weight,
            "temperature": self.temperature,
        }


Consolidator = Consolidation


# --------------------------------------------------------------------------
# 个体身份状态
# --------------------------------------------------------------------------

class IdentityState:
    """个体身份状态：entity_id、发育阶段、偏好向量、累计经验计数。

    偏好向量维度可配；``preference_names`` 给每维命名，例如
    ["target_left", "target_right", "left_hand", "right_hand"]，
    此时 :attr:`handedness` 给出右手-左手偏好差。
    偏好由经验 EMA 在线更新：正奖励朝经验向量移动，负奖励远离，
    步长 alpha * min(|reward|, 1)。
    """

    DEFAULT_STAGES = ("infant", "juvenile", "adolescent", "adult")

    def __init__(
        self,
        entity_id: str,
        developmental_stage: str = "infant",
        preference_dim: int = 8,
        preference_vector: Optional[Sequence[float]] = None,
        preference_names: Optional[Sequence[str]] = None,
        experience_count: int = 0,
        ema_alpha: float = 0.05,
        stage_order: Optional[Sequence[str]] = None,
    ) -> None:
        if not str(entity_id):
            raise ValueError("entity_id 不能为空")
        if not (0.0 < float(ema_alpha) <= 1.0):
            raise ValueError("ema_alpha 必须在 (0, 1]")
        if preference_vector is not None:
            pref = np.array(preference_vector, dtype=np.float64, copy=True)
            if pref.ndim != 1 or pref.size == 0:
                raise ValueError("preference_vector 必须是非空一维向量")
            if not np.all(np.isfinite(pref)):
                raise ValueError("preference_vector 含有 NaN/Inf")
        else:
            if int(preference_dim) < 1:
                raise ValueError("preference_dim 必须 >= 1")
            pref = np.zeros(int(preference_dim), dtype=np.float64)
        if preference_names is not None and len(preference_names) != pref.size:
            raise ValueError("preference_names 长度必须等于偏好向量维度")

        self.entity_id = str(entity_id)
        self.developmental_stage = str(developmental_stage)
        self.preference_vector = pref
        self.preference_names = (
            [str(n) for n in preference_names] if preference_names is not None else None
        )
        self.experience_count = int(experience_count)
        self.source_counts = {s: 0 for s in SOURCES}
        self.consolidation_count = 0
        self.total_reward = 0.0
        self.ema_alpha = float(ema_alpha)
        self.stage_order = tuple(stage_order) if stage_order else self.DEFAULT_STAGES

    # -- 偏好与经验 ----------------------------------------------------------

    @property
    def preference_dim(self) -> int:
        return int(self.preference_vector.size)

    @property
    def handedness(self) -> Optional[float]:
        """右手-左手偏好差（需 preference_names 含 left_hand/right_hand）。"""
        if not self.preference_names:
            return None
        names = self.preference_names
        if "left_hand" in names and "right_hand" in names:
            return float(
                self.preference_vector[names.index("right_hand")]
                - self.preference_vector[names.index("left_hand")]
            )
        return None

    def preference_summary(self) -> dict:
        names = self.preference_names or [f"pref_{i}" for i in range(self.preference_dim)]
        return {n: float(v) for n, v in zip(names, self.preference_vector)}

    def update_preference(self, target: Sequence[float], reward: float = 1.0,
                          alpha: Optional[float] = None) -> np.ndarray:
        """EMA 更新偏好并返回更新后的偏好向量（副本）。不增加经验计数。"""
        tgt = np.array(target, dtype=np.float64)
        if tgt.shape != self.preference_vector.shape:
            raise ValueError(
                f"target 维度 {tgt.shape} != 偏好维度 {self.preference_vector.shape}"
            )
        if not np.all(np.isfinite(tgt)):
            raise ValueError("target 含有 NaN/Inf")
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError("reward 必须是有限数")
        a = self.ema_alpha if alpha is None else float(alpha)
        if not (0.0 < a <= 1.0):
            raise ValueError("alpha 必须在 (0, 1]")
        step = a * min(abs(reward), 1.0)
        if reward > 0:
            self.preference_vector += step * (tgt - self.preference_vector)
        elif reward < 0:
            self.preference_vector -= step * (tgt - self.preference_vector)
        # reward == 0：偏好不变
        return self.preference_vector.copy()

    def record_experience(
        self,
        preference_target: Optional[Sequence[float]] = None,
        reward: float = 0.0,
        source: str = "experience",
        count: int = 1,
        alpha: Optional[float] = None,
    ) -> None:
        """记录经验：计数（总量 + 来源分账）、累计奖励，并可选 EMA 更新偏好。"""
        if source not in SOURCES:
            raise ValueError(f"source 必须是 {SOURCES} 之一，收到 {source!r}")
        if int(count) < 1:
            raise ValueError("count 必须 >= 1")
        if preference_target is not None:
            self.update_preference(preference_target, reward=reward, alpha=alpha)
        self.experience_count += int(count)
        self.source_counts[source] += int(count)
        self.total_reward += float(reward) * int(count)

    # observe 是 record_experience 的简短别名。
    observe = record_experience

    def record_consolidation(self, n: int = 1) -> None:
        if int(n) < 1:
            raise ValueError("n 必须 >= 1")
        self.consolidation_count += int(n)

    # -- 发育阶段 ------------------------------------------------------------

    def set_stage(self, stage: str) -> None:
        self.developmental_stage = str(stage)

    def advance_stage(self, stage: Optional[str] = None) -> str:
        """推进到下一发育阶段（或显式指定 stage），返回新阶段。"""
        if stage is not None:
            self.developmental_stage = str(stage)
            return self.developmental_stage
        if self.developmental_stage not in self.stage_order:
            raise ValueError(
                f"当前阶段 {self.developmental_stage!r} 不在 stage_order 中，"
                "请显式传入 stage"
            )
        idx = self.stage_order.index(self.developmental_stage)
        if idx + 1 >= len(self.stage_order):
            raise ValueError("已是 stage_order 的最后阶段")
        self.developmental_stage = self.stage_order[idx + 1]
        return self.developmental_stage

    def update_stage_by_experience(self, thresholds: dict) -> str:
        """按经验计数阈值定阶段：thresholds={阶段: 最低经验数}，取满足的最高者。"""
        eligible = [s for s, t in thresholds.items() if self.experience_count >= t]
        if eligible:
            self.developmental_stage = max(eligible, key=lambda s: thresholds[s])
        return self.developmental_stage

    # -- 持久化 + hash ---------------------------------------------------------

    def to_dict(self) -> dict:
        # -0.0 归一为 0.0，保证 hash 与序列化口径稳定。
        pref = [0.0 if v == 0.0 else float(v) for v in self.preference_vector]
        return {
            "format": "adnl-identity/v1",
            "entity_id": self.entity_id,
            "developmental_stage": self.developmental_stage,
            "preference_vector": pref,
            "preference_names": self.preference_names,
            "experience_count": self.experience_count,
            "source_counts": dict(self.source_counts),
            "consolidation_count": self.consolidation_count,
            "total_reward": 0.0 if self.total_reward == 0.0 else float(self.total_reward),
            "ema_alpha": self.ema_alpha,
            "stage_order": list(self.stage_order),
        }

    def state_hash(self) -> str:
        """规范化状态的 sha256（不含 hash 字段本身）。"""
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict, verify_hash: bool = True) -> "IdentityState":
        stored_hash = data.get("state_hash")
        obj = cls(
            entity_id=data["entity_id"],
            developmental_stage=data["developmental_stage"],
            preference_vector=data["preference_vector"],
            preference_names=data.get("preference_names"),
            experience_count=data.get("experience_count", 0),
            ema_alpha=data.get("ema_alpha", 0.05),
            stage_order=data.get("stage_order"),
        )
        obj.source_counts = {s: int(data.get("source_counts", {}).get(s, 0)) for s in SOURCES}
        obj.consolidation_count = int(data.get("consolidation_count", 0))
        obj.total_reward = float(data.get("total_reward", 0.0))
        if verify_hash and stored_hash is not None and obj.state_hash() != stored_hash:
            raise ValueError("身份状态 hash 校验失败：存档可能被篡改或损坏")
        return obj

    def save(self, path: str) -> str:
        """保存为 json（附 state_hash），返回 hash。"""
        payload = self.to_dict()
        payload["state_hash"] = self.state_hash()
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        _atomic_write_bytes(path, lambda fh: fh.write(text.encode("utf-8")))
        return payload["state_hash"]

    @classmethod
    def load(cls, path: str, verify_hash: bool = True) -> "IdentityState":
        """从 json 加载并（默认）校验 hash，重启后状态与保存前一致。"""
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data, verify_hash=verify_hash)


# --------------------------------------------------------------------------
# 行为连续性
# --------------------------------------------------------------------------

def _pick(metrics: dict, names: Sequence[str]) -> Optional[Any]:
    for name in names:
        if name in metrics and metrics[name] is not None:
            return metrics[name]
    return None


def behavior_continuity(before: dict, after: dict,
                        weights: Optional[dict] = None) -> dict:
    """比较两组行为指标，算保持率并返回结构化报告。

    指标（before/after 同口径，至少提供一项）：
        success_rate（0~1，越高越好）
        mean_distance / avg_distance / average_distance（>=0，越小越好）
        preference_vector（一维向量，两组维度须一致）

    保持率定义（均截断到 [0, 1]，raw_ratio 保留未截断比值）：
        成功率：after / before（before=0 时 after=0 记 1，否则记 1）
        距离：before / after（after=0 记 1；before=0 且 after>0 记 0）
        偏好：max(0, 余弦相似度)（两组皆零向量记 1，一组零记 0）
    overall 为各可用分量按 weights（默认成功率 .4 / 距离 .3 / 偏好 .3）
    重归一后的加权平均；verdict 分档见返回的 thresholds。
    """
    w = {"success_rate": 0.4, "mean_distance": 0.3, "preference": 0.3}
    if weights:
        for key, val in weights.items():
            if key not in w:
                raise ValueError(f"未知权重键: {key!r}")
            if float(val) < 0:
                raise ValueError("权重不能为负")
            w[key] = float(val)

    components: dict[str, dict] = {}

    b_succ = _pick(before, ("success_rate",))
    a_succ = _pick(after, ("success_rate",))
    if (b_succ is None) != (a_succ is None):
        raise ValueError("success_rate 须在 before/after 中同时提供")
    if b_succ is not None:
        b_succ, a_succ = float(b_succ), float(a_succ)
        for v in (b_succ, a_succ):
            if not (0.0 <= v <= 1.0):
                raise ValueError("success_rate 必须在 [0, 1]")
        raw = (a_succ / b_succ) if b_succ > 0 else (1.0 if a_succ == 0 else float("inf"))
        components["success_rate"] = {
            "before": b_succ, "after": a_succ, "delta": a_succ - b_succ,
            "raw_ratio": raw, "retention": float(min(1.0, max(0.0, raw))),
        }

    dist_names = ("mean_distance", "avg_distance", "average_distance")
    b_dist = _pick(before, dist_names)
    a_dist = _pick(after, dist_names)
    if (b_dist is None) != (a_dist is None):
        raise ValueError("mean_distance 须在 before/after 中同时提供")
    if b_dist is not None:
        b_dist, a_dist = float(b_dist), float(a_dist)
        for v in (b_dist, a_dist):
            if v < 0 or not math.isfinite(v):
                raise ValueError("mean_distance 必须是非负有限数")
        if a_dist == 0.0:
            raw = 1.0
        elif b_dist == 0.0:
            raw = 0.0
        else:
            raw = b_dist / a_dist
        components["mean_distance"] = {
            "before": b_dist, "after": a_dist, "delta": a_dist - b_dist,
            "raw_ratio": raw, "retention": float(min(1.0, max(0.0, raw))),
        }

    b_pref = _pick(before, ("preference_vector", "preference"))
    a_pref = _pick(after, ("preference_vector", "preference"))
    if (b_pref is None) != (a_pref is None):
        raise ValueError("preference_vector 须在 before/after 中同时提供")
    if b_pref is not None:
        b_arr = np.array(b_pref, dtype=np.float64)
        a_arr = np.array(a_pref, dtype=np.float64)
        if b_arr.ndim != 1 or a_arr.ndim != 1 or b_arr.shape != a_arr.shape:
            raise ValueError("preference_vector 须为同维度一维向量")
        if not (np.all(np.isfinite(b_arr)) and np.all(np.isfinite(a_arr))):
            raise ValueError("preference_vector 含有 NaN/Inf")
        nb, na = float(np.linalg.norm(b_arr)), float(np.linalg.norm(a_arr))
        if nb == 0.0 and na == 0.0:
            cos, retention = 1.0, 1.0
        elif nb == 0.0 or na == 0.0:
            cos, retention = 0.0, 0.0
        else:
            cos = float(np.dot(b_arr, a_arr) / (nb * na))
            retention = float(min(1.0, max(0.0, cos)))
        components["preference"] = {
            "cosine_similarity": cos,
            "l2_distance": float(np.linalg.norm(a_arr - b_arr)),
            "retention": retention,
        }

    if not components:
        raise ValueError("before/after 至少须提供一组可比指标")

    total_w = sum(w[k] for k in components)
    if total_w <= 0:
        raise ValueError("可用分量的权重和必须 > 0")
    overall = sum(w[k] * components[k]["retention"] for k in components) / total_w

    if overall >= 0.9:
        verdict = "preserved"
    elif overall >= 0.75:
        verdict = "mostly_preserved"
    elif overall >= 0.5:
        verdict = "partial"
    else:
        verdict = "disrupted"

    return {
        "overall_continuity": float(overall),
        "verdict": verdict,
        "is_continuous": bool(overall >= 0.75),
        "components": components,
        "weights_used": {k: w[k] / total_w for k in components},
        "thresholds": {"preserved": 0.9, "mostly_preserved": 0.75, "partial": 0.5},
    }
