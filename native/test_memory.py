"""native/memory.py 测试：存取、容量淘汰、回放采样、身份持久化、
偏好更新方向、行为连续性。运行：
    ~/workspace/adnl-studio/.venv/bin/python native/test_memory.py
"""

import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from memory import (  # noqa: E402
    Consolidation,
    EpisodicMemory,
    IdentityState,
    behavior_continuity,
)


def _vec(dim, seed):
    return np.random.default_rng(seed).standard_normal(dim).astype(np.float32)


class TestEpisodicMemory(unittest.TestCase):
    def test_store_and_retrieve(self):
        mem = EpisodicMemory(capacity=10, sensory_dim=8, motor_dim=4)
        eid = mem.add(tick=3, sensory_pattern=_vec(8, 1), motor_pattern=_vec(4, 2),
                      reward=0.7, context_id="ctx-a", source="experience")
        mem.add(4, _vec(8, 3), _vec(4, 4), -0.2, 42, source="teacher")
        self.assertEqual(len(mem), 2)
        ep = mem.get_by_id(eid)
        self.assertEqual(ep["tick"], 3)
        self.assertEqual(ep["context_id"], "ctx-a")
        self.assertEqual(ep["source"], "experience")
        self.assertAlmostEqual(ep["reward"], 0.7)
        self.assertEqual(ep["sensory_pattern"].shape, (8,))
        self.assertEqual(ep["sensory_pattern"].dtype, np.float32)
        self.assertEqual(mem.get(1)["context_id"], 42)  # int context_id 原样保留
        self.assertEqual(mem.stats()["by_source"],
                         {"experience": 1, "teacher": 1, "replay": 0})
        # 返回的是副本，改它不污染记忆
        ep["sensory_pattern"][:] = 0
        self.assertFalse(np.all(mem.get_by_id(eid)["sensory_pattern"] == 0))

    def test_dim_inference_and_validation(self):
        mem = EpisodicMemory(capacity=5)  # 维度由首条推断
        mem.add(0, _vec(6, 1), _vec(3, 2), 0.0, "c")
        self.assertEqual((mem.sensory_dim, mem.motor_dim), (6, 3))
        with self.assertRaises(ValueError):  # 维度不一致
            mem.add(1, _vec(7, 1), _vec(3, 2), 0.0, "c")
        with self.assertRaises(ValueError):  # 来源非法
            mem.add(1, _vec(6, 1), _vec(3, 2), 0.0, "c", source="dream")
        with self.assertRaises(ValueError):  # NaN
            mem.add(1, np.full(6, np.nan, dtype=np.float32), _vec(3, 2), 0.0, "c")
        with self.assertRaises(ValueError):  # 二维向量
            mem.add(1, np.zeros((2, 3), dtype=np.float32), _vec(3, 2), 0.0, "c")

    def test_capacity_fifo_eviction(self):
        mem = EpisodicMemory(capacity=3, sensory_dim=4, motor_dim=2)
        ids = [mem.add(t, _vec(4, t), _vec(2, t), 0.1 * t, "c") for t in range(5)]
        self.assertEqual(len(mem), 3)
        self.assertEqual(mem.evicted_count, 2)
        self.assertEqual([e["episode_id"] for e in mem.all()], ids[2:])
        with self.assertRaises(KeyError):
            mem.get_by_id(ids[0])

    def test_capacity_salience_eviction(self):
        mem = EpisodicMemory(capacity=2, sensory_dim=4, motor_dim=2,
                             eviction="salience")
        mem.add(0, _vec(4, 1), _vec(2, 1), 0.0, "c", novelty=0.0)   # 低显著性
        keep = mem.add(1, _vec(4, 2), _vec(2, 2), 5.0, "c", novelty=1.0)
        mem.add(2, _vec(4, 3), _vec(2, 3), 1.0, "c", novelty=0.5)
        remaining = [e["episode_id"] for e in mem.all()]
        self.assertIn(keep, remaining)
        self.assertNotIn(0, remaining)

    def test_large_dims_configurable(self):
        # 100k 规模口径：感官 20k / 运动 10k，接口不假设小维度
        mem = EpisodicMemory(capacity=4, sensory_dim=20000, motor_dim=10000)
        mem.add(0, _vec(20000, 1), _vec(10000, 2), 1.0, "big")
        mem.add(1, _vec(20000, 3), _vec(10000, 4), 0.0, "big")
        batch = Consolidation(mem, seed=0).replay_batch(2)
        self.assertEqual(batch["sensory"].shape, (2, 20000))
        self.assertEqual(batch["motor"].shape, (2, 10000))
        self.assertEqual(batch["sensory"].dtype, np.float32)

    def test_npz_and_json_roundtrip(self):
        mem = EpisodicMemory(capacity=10, sensory_dim=8, motor_dim=4)
        for t in range(4):
            mem.add(t, _vec(8, t), _vec(4, t + 10), 0.25 * t - 0.5,
                    f"ctx-{t}" if t % 2 else t,
                    source=("experience", "teacher", "replay", "experience")[t])
        with tempfile.TemporaryDirectory() as tmp:
            npz = os.path.join(tmp, "mem.npz")
            mem.save_npz(npz)
            loaded = EpisodicMemory.load_npz(npz)
            js = os.path.join(tmp, "mem.json")
            mem.save_json(js)
            loaded_json = EpisodicMemory.load_json(js)
        for other in (loaded, loaded_json):
            self.assertEqual(len(other), 4)
            self.assertEqual(other.capacity, 10)
            for a, b in zip(mem.all(), other.all()):
                self.assertEqual(a["episode_id"], b["episode_id"])
                self.assertEqual(a["context_id"], b["context_id"])
                self.assertEqual(a["source"], b["source"])
                np.testing.assert_array_equal(a["sensory_pattern"], b["sensory_pattern"])
                np.testing.assert_array_equal(a["motor_pattern"], b["motor_pattern"])
                self.assertAlmostEqual(a["novelty"], b["novelty"])
            # 加载后 id 不复用
            new_id = other.add(99, _vec(8, 99), _vec(4, 99), 0.0, "c")
            self.assertEqual(new_id, 4)

    def test_empty_roundtrip(self):
        mem = EpisodicMemory(capacity=5, sensory_dim=8, motor_dim=4)
        with tempfile.TemporaryDirectory() as tmp:
            npz = os.path.join(tmp, "empty.npz")
            mem.save_npz(npz)
            self.assertEqual(len(EpisodicMemory.load_npz(npz)), 0)
            js = os.path.join(tmp, "empty.json")
            mem.save_json(js)
            self.assertEqual(len(EpisodicMemory.load_json(js)), 0)

    def test_nearest(self):
        mem = EpisodicMemory(capacity=10, sensory_dim=4, motor_dim=2)
        target = np.array([1, 0, 0, 0], dtype=np.float32)
        mem.add(0, target, _vec(2, 1), 0.0, "a")
        mem.add(1, np.array([0, 1, 0, 0], dtype=np.float32), _vec(2, 2), 0.0, "b")
        hits = mem.nearest(target, k=2)
        self.assertEqual(hits[0]["context_id"], "a")
        self.assertAlmostEqual(hits[0]["similarity"], 1.0, places=6)
        self.assertAlmostEqual(hits[1]["similarity"], 0.0, places=6)


class TestConsolidation(unittest.TestCase):
    def _memory(self):
        mem = EpisodicMemory(capacity=100, sensory_dim=8, motor_dim=4)
        # 一条高奖励+高新颖，其余低奖励+低新颖
        mem.add(0, _vec(8, 1), _vec(4, 1), 10.0, "hot", novelty=1.0)
        for t in range(1, 21):
            mem.add(t, _vec(8, t + 1), _vec(4, t + 1), 0.01, "cold", novelty=0.0)
        return mem

    def test_priority_and_probabilities(self):
        cons = Consolidation(self._memory(), seed=0)
        scores = cons.priority_scores()
        probs = cons.sampling_probabilities()
        self.assertEqual(scores.shape, (21,))
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(probs[0], 0.4)  # 远高于均匀的 1/21
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=9)

    def test_replay_sampling_favors_reward_and_novelty(self):
        cons = Consolidation(self._memory(), seed=42)
        draws = cons.sample(400, replace=True)
        hot = sum(1 for d in draws if d["context_id"] == "hot")
        self.assertGreater(hot, 120)  # 期望约 400*0.49，远超均匀的 ~19

    def test_consolidate_batch_and_count(self):
        cons = Consolidation(self._memory(), seed=7)
        batch = cons.consolidate(8)
        self.assertEqual(batch["sensory"].shape, (8, 8))
        self.assertEqual(batch["motor"].shape, (8, 4))
        self.assertEqual(batch["rewards"].shape, (8,))
        self.assertEqual(len(batch["episode_ids"]), 8)
        self.assertEqual(batch["batch_source"], "replay")
        self.assertEqual(batch["consolidation_index"], 0)
        self.assertEqual(cons.consolidation_count, 1)
        self.assertEqual(cons.total_replayed, 8)
        batches = cons.sleep_replay(4, n_batches=3)
        self.assertEqual(len(batches), 3)
        self.assertEqual(cons.consolidation_count, 4)
        self.assertEqual(cons.total_replayed, 8 + 12)
        self.assertEqual(cons.stats()["consolidation_count"], 4)

    def test_sample_without_replacement_caps_at_size(self):
        mem = EpisodicMemory(capacity=10, sensory_dim=4, motor_dim=2)
        for t in range(3):
            mem.add(t, _vec(4, t), _vec(2, t), 1.0, "c")
        draws = Consolidation(mem, seed=0).sample(10, replace=False)
        self.assertEqual(len(draws), 3)
        self.assertEqual(len({d["episode_id"] for d in draws}), 3)

    def test_empty_memory_raises(self):
        cons = Consolidation(EpisodicMemory(capacity=5, sensory_dim=4, motor_dim=2))
        with self.assertRaises(ValueError):
            cons.consolidate(4)


class TestIdentityState(unittest.TestCase):
    def _identity(self):
        return IdentityState(
            entity_id="adnl-entity-001",
            developmental_stage="infant",
            preference_names=["target_left", "target_right", "left_hand", "right_hand"],
            preference_vector=[0.0, 0.0, 0.0, 0.0],
            ema_alpha=0.1,
        )

    def test_preference_ema_direction(self):
        ident = self._identity()
        target = np.array([0.0, 1.0, 0.0, 1.0])  # 右侧目标 + 右手
        before = np.linalg.norm(ident.preference_vector - target)
        for _ in range(30):
            ident.record_experience(preference_target=target, reward=1.0)
        after = np.linalg.norm(ident.preference_vector - target)
        self.assertLess(after, before)
        self.assertGreater(ident.preference_vector[1], 0.9)   # target_right 上升
        self.assertGreater(ident.handedness, 0.9)             # 形成右手偏好
        self.assertEqual(ident.experience_count, 30)
        self.assertEqual(ident.source_counts["experience"], 30)

    def test_negative_reward_moves_away(self):
        ident = self._identity()
        target = np.array([1.0, 0.0, 1.0, 0.0])
        ident.update_preference(target, reward=-1.0)
        self.assertLess(ident.preference_vector[0], 0.0)
        self.assertGreater(ident.handedness, 0.0)  # 远离左手目标 -> 右-左差为正
        # 零奖励不改变偏好
        snapshot = ident.preference_vector.copy()
        ident.update_preference(target, reward=0.0)
        np.testing.assert_array_equal(ident.preference_vector, snapshot)

    def test_stage_advance(self):
        ident = self._identity()
        self.assertEqual(ident.advance_stage(), "juvenile")
        ident.update_stage_by_experience({"juvenile": 10, "adolescent": 100})
        self.assertEqual(ident.developmental_stage, "juvenile")  # 经验不足不跳级
        for _ in range(100):
            ident.record_experience(reward=0.5)
        ident.update_stage_by_experience({"juvenile": 10, "adolescent": 100})
        self.assertEqual(ident.developmental_stage, "adolescent")

    def test_persistence_hash_consistent(self):
        ident = self._identity()
        for _ in range(15):
            ident.record_experience(preference_target=[0, 1, 0, 1], reward=0.8)
        ident.record_experience(reward=1.0, source="teacher")
        ident.record_consolidation(3)
        ident.advance_stage()
        hash_before = ident.state_hash()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "identity.json")
            saved_hash = ident.save(path)
            self.assertEqual(saved_hash, hash_before)
            loaded = IdentityState.load(path)  # 模拟重启
            # 篡改存档应被 hash 校验拦截
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            data["experience_count"] += 1
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            with self.assertRaises(ValueError):
                IdentityState.load(path)
        self.assertEqual(loaded.state_hash(), hash_before)
        self.assertEqual(loaded.entity_id, "adnl-entity-001")
        self.assertEqual(loaded.developmental_stage, "juvenile")
        self.assertEqual(loaded.experience_count, ident.experience_count)
        self.assertEqual(loaded.source_counts, ident.source_counts)
        self.assertEqual(loaded.consolidation_count, 3)
        np.testing.assert_array_equal(loaded.preference_vector, ident.preference_vector)


class TestBehaviorContinuity(unittest.TestCase):
    def test_identical_is_fully_preserved(self):
        metrics = {"success_rate": 0.8, "mean_distance": 0.25,
                   "preference_vector": [0.1, 0.9, 0.2, 0.8]}
        report = behavior_continuity(metrics, dict(metrics))
        self.assertAlmostEqual(report["overall_continuity"], 1.0)
        self.assertEqual(report["verdict"], "preserved")
        self.assertTrue(report["is_continuous"])
        for comp in report["components"].values():
            self.assertAlmostEqual(comp["retention"], 1.0)

    def test_degradation_computed(self):
        before = {"success_rate": 0.8, "mean_distance": 0.2,
                  "preference_vector": [1.0, 0.0]}
        after = {"success_rate": 0.4, "avg_distance": 0.4,  # 别名可用
                 "preference_vector": [0.0, 1.0]}
        report = behavior_continuity(before, after)
        comps = report["components"]
        self.assertAlmostEqual(comps["success_rate"]["retention"], 0.5)
        self.assertAlmostEqual(comps["success_rate"]["delta"], -0.4)
        self.assertAlmostEqual(comps["mean_distance"]["retention"], 0.5)
        self.assertAlmostEqual(comps["preference"]["cosine_similarity"], 0.0)
        self.assertAlmostEqual(comps["preference"]["retention"], 0.0)
        # 0.4*0.5 + 0.3*0.5 + 0.3*0 = 0.35
        self.assertAlmostEqual(report["overall_continuity"], 0.35)
        self.assertEqual(report["verdict"], "disrupted")
        self.assertFalse(report["is_continuous"])

    def test_improvement_capped_and_partial_metrics(self):
        before = {"success_rate": 0.5}
        after = {"success_rate": 0.75}
        report = behavior_continuity(before, after)
        self.assertAlmostEqual(
            report["components"]["success_rate"]["raw_ratio"], 1.5)
        self.assertAlmostEqual(report["overall_continuity"], 1.0)  # 截断且权重重归一
        self.assertAlmostEqual(report["weights_used"]["success_rate"], 1.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            behavior_continuity({}, {})
        with self.assertRaises(ValueError):
            behavior_continuity({"success_rate": 1.5}, {"success_rate": 0.5})
        with self.assertRaises(ValueError):
            behavior_continuity({"preference_vector": [1, 0]},
                                {"preference_vector": [1, 0, 0]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
