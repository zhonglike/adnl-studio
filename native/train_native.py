#!/usr/bin/env python3
"""ADNL native individual v1 training + acceptance (100k neurons, from scratch).

MuJoCo two-joint arm (phase0 world) + NativeBrain. Developmental teacher
(IK+PD, logged scaffolding, DAgger fade) -> autonomous eval -> reward
self-learning -> sleep consolidation replay -> growth (+10k hidden) continuity
-> full-checkpoint shutdown/restart memory retention -> organ-swap (motor gain
change) continuity. Frozen control brain same protocol, no plasticity.
Neural tick every 4 physics steps (8ms). Speed vs realtime measured.
"""
import json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain, N_TOTAL  # noqa: E402
from memory import EpisodicMemory, Consolidation, IdentityState, behavior_continuity  # noqa: E402
import mujoco  # noqa: E402
from adnl_phase0 import World, ik  # noqa: E402

STEPS = 700          # physics steps/episode (1.4s sim)
EVERY = 4            # physics steps per neural tick
GAIN = 3.0


def run_episodes(brain, world, episodes, seed, mode, alpha=0.0, gain=GAIN,
                 learn=True, mem=None, ident=None, sensory=True):
    rng = np.random.default_rng(seed)
    finals, successes = [], 0
    hid_rates = []
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        qdes = ik(target, world.data.qpos.copy())
        brain.reset_state()
        prev_dist = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        torque = np.zeros(2)
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy()
                err = target - tip
                q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                vals = [err[0] / 0.5, err[1] / 0.5, q[0] / 2.6, q[1] / 2.6,
                        qv[0] / 3, qv[1] / 3, target[0] / 0.6, target[1] / 0.6]
                if not sensory:
                    vals = [0] * 8
                guide = np.clip((qdes - q) * 6.0 - qv * 0.55, -3, 3)
                mod_drive = 0.25 if mode == "guide" else 0.0
                sens = brain.encode(vals) if sensory else np.zeros(brain.n_sens, np.float32)
                step_info = brain.step(sens, mod_drive=mod_drive)
                hid_rates.append(step_info["hid_rate"])
                own = brain.torque(gain=gain) - qv * 0.35
                if mode == "guide":
                    torque = alpha * guide + (1 - alpha) * own
                    if learn and brain.plastic:
                        s = guide / 3.0
                        teacher = np.clip([0.35 + s[0], 0.35 - s[0],
                                           0.35 + s[1], 0.35 - s[1]], 0, 1)
                        if (t // EVERY) % 5 == 0:
                            brain.learn_teacher(teacher, lr=0.03)
                            # sensory Hebbian OFF by default (design S4.2 experimental;
                            # 2026-12-19 run: W_sh mean +0.388, hidden saturated ~30%/tick)
                elif mode == "selflearn":
                    torque = own
                    dist = float(np.linalg.norm(err))
                    reward = float(np.clip((prev_dist - dist) * 40, -1, 1))
                    prev_dist = dist
                    if learn and brain.plastic and (t // EVERY) % 5 == 0:
                        brain.learn_reward(reward, lr=0.006)  # sensory Hebbian off, see guide
                else:
                    torque = own
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
        final = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        finals.append(final); successes += int(final < 0.08)
        if mem is not None:
            reward = float(np.clip((0.304 - final) * 3, -1, 1))
            mem.add(brain.tick, np.array(vals, np.float32),
                    brain.motor_rate.copy(), reward, context_id=f"ep{ep}",
                    source="teacher" if mode == "guide" else "experience")
            if ident is not None:
                ident.record_experience(
                    preference_target=[1 if target[0] < 0 else 0,
                                       1 if target[0] >= 0 else 0, 0, 1],
                    reward=reward, source="experience")
    return {"mean_final_dist_m": round(float(np.mean(finals)), 4),
            "median_final_dist_m": round(float(np.median(finals)), 4),
            "successes": successes, "episodes": episodes,
            "success_rate": round(successes / episodes, 3),
            "mean_hid_rate_per_tick": round(float(np.mean(hid_rates)) if hid_rates else 0.0, 4),
            "motor_rate": [round(float(x), 4) for x in brain.motor_rate]}


def main():
    t_start = time.time()
    world = World()
    out = {"model": "ADNL native individual v1", "origin": "native from scratch, no external base",
           "neurons_start": N_TOTAL, "protocol": {}}
    brain = NativeBrain(seed=0)
    out["synapses_start"] = brain.n_synapses
    mem = EpisodicMemory(capacity=2000, sensory_dim=8, motor_dim=4, eviction="salience")
    ident = IdentityState(entity_id="adnl-native-alpha", developmental_stage="infant",
                          preference_names=["target_left", "target_right", "left_hand", "right_hand"],
                          preference_vector=[0, 0, 0, 0], ema_alpha=0.05)
    # frozen control baseline (no plasticity, short guide exposure)
    frozen = NativeBrain(seed=0, plastic=False)
    out["frozen_pre"] = run_episodes(frozen, world, 20, 555, "auto", learn=False)
    del frozen
    print("frozen_pre", out["frozen_pre"], flush=True)
    out["pre"] = run_episodes(brain, world, 20, 555, "auto", learn=False)
    print("pre", out["pre"], flush=True)
    # developmental guide, DAgger alpha 1 -> 0.1 in 4 blocks of 30
    for i, alpha in enumerate([1.0, 0.7, 0.4, 0.1]):
        r = run_episodes(brain, world, 30, 100 + i, "guide", alpha=alpha, mem=mem, ident=ident)
        print(f"guide block{i} alpha={alpha}", r, flush=True)
    out["post_guide"] = run_episodes(brain, world, 20, 555, "auto", learn=False)
    print("post_guide", out["post_guide"], flush=True)
    # sleep consolidation replay
    cons = Consolidation(mem, seed=0)
    batch = cons.consolidate(batch_size=32)
    sens_pats = [brain.encode(v) for v in batch["sensory"]]
    n_replay = brain.replay_consolidate(sens_pats, batch["motor"], batch["rewards"])
    out["consolidation"] = {"episodes_stored": len(mem), "replayed": n_replay,
                            "consolidation_count": cons.consolidation_count}
    out["post_consolidation"] = run_episodes(brain, world, 20, 555, "auto", learn=False)
    print("post_consolidation", out["post_consolidation"], flush=True)
    # autonomous reward self-learning
    run_episodes(brain, world, 40, 200, "selflearn", mem=mem, ident=ident)
    out["post_selflearn"] = run_episodes(brain, world, 20, 555, "auto", learn=False)
    print("post_selflearn", out["post_selflearn"], flush=True)
    out["blind"] = run_episodes(brain, world, 20, 555, "auto", learn=False, sensory=False)
    print("blind", out["blind"], flush=True)
    # growth +10k hidden, continuity
    before = out["post_selflearn"]
    out["growth"] = brain.grow(10000)
    out["post_growth"] = run_episodes(brain, world, 20, 555, "auto", learn=False)
    out["growth_continuity"] = behavior_continuity(
        {"success_rate": before["success_rate"], "mean_distance": before["mean_final_dist_m"],
         "preference_vector": ident.preference_vector.tolist()},
        {"success_rate": out["post_growth"]["success_rate"],
         "mean_distance": out["post_growth"]["mean_final_dist_m"],
         "preference_vector": ident.preference_vector.tolist()})
    print("post_growth", out["post_growth"], out["growth_continuity"]["verdict"], flush=True)
    # full checkpoint shutdown -> restart (sleep/wake), memory+identity retention
    ckpt = os.path.join(HERE, "checkpoint_full.npz")
    brain.save_full(ckpt)
    ident.save(os.path.join(HERE, "identity.json"))
    mem.save_npz(os.path.join(HERE, "episodic_memory.npz"))
    out["checkpoint_mb"] = round(os.path.getsize(ckpt) / 1e6, 1)
    tick_before, pref_before = brain.tick, ident.preference_vector.tolist()
    del brain
    brain2 = NativeBrain.load_full(ckpt)
    ident2 = IdentityState.load(os.path.join(HERE, "identity.json"))
    mem2 = EpisodicMemory.load_npz(os.path.join(HERE, "episodic_memory.npz"))
    out["restart"] = {"tick_before": tick_before, "tick_after": brain2.tick,
                      "n_hid_after": brain2.n_hid, "growth_history": brain2.growth_history,
                      "identity_hash_match": ident2.state_hash() == ident.state_hash(),
                      "preference_preserved": ident2.preference_vector.tolist() == pref_before,
                      "episodes_preserved": len(mem2) == len(mem)}
    out["post_restart"] = run_episodes(brain2, world, 20, 555, "auto", learn=False)
    out["restart_continuity"] = behavior_continuity(
        {"success_rate": out["post_growth"]["success_rate"],
         "mean_distance": out["post_growth"]["mean_final_dist_m"],
         "preference_vector": pref_before},
        {"success_rate": out["post_restart"]["success_rate"],
         "mean_distance": out["post_restart"]["mean_final_dist_m"],
         "preference_vector": ident2.preference_vector.tolist()})
    print("post_restart", out["post_restart"], out["restart"], flush=True)
    # organ swap: motor gain x1.6 (new body), continuity
    out["organ_swap_gain1.6"] = run_episodes(brain2, world, 20, 555, "auto",
                                             learn=False, gain=GAIN * 1.6)
    out["organ_swap_continuity"] = behavior_continuity(
        {"success_rate": out["post_restart"]["success_rate"],
         "mean_distance": out["post_restart"]["mean_final_dist_m"]},
        {"success_rate": out["organ_swap_gain1.6"]["success_rate"],
         "mean_distance": out["organ_swap_gain1.6"]["mean_final_dist_m"]})
    print("organ_swap", out["organ_swap_gain1.6"], flush=True)
    wall = time.time() - t_start
    sim_s = (20 * 8 + 120 + 40) * STEPS * 0.002
    out["wall_s"] = round(wall, 1)
    out["sim_s_approx"] = round(sim_s, 1)
    out["speed_x_realtime_approx"] = round(sim_s / wall, 3)
    out["identity"] = {"entity_id": ident.entity_id, "stage": ident.developmental_stage,
                       "preference_vector": [round(float(x), 4) for x in ident.preference_vector],
                       "experience_count": ident.experience_count}
    out["neurons_end"] = brain2.n_sens + brain2.n_hid + brain2.n_motor + brain2.n_mod
    out["synapses_end"] = brain2.n_synapses
    with open(os.path.join(HERE, "native_v1_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
