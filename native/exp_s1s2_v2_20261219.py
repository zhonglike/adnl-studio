#!/usr/bin/env python3
"""S1/S2 mechanism fix test (2026-12-19 night, docs/native-model-v1.md S12).

Diagnosis of previous S1/S2 failure (dev_curriculum_20261219.json):
 1. Babbling was driven by EXTERNAL torque noise (OU std ~1.2) while the
    brain's own torque was ~0.1-0.2: joint coverage 64/64 was noise, not
    brain; the noise is not represented in the brain (no efference copy),
    so no credit assignment to motor patterns is possible.
 2. learn_reward dev = motor_rate-0.35 is common-mode (all groups ~0.33):
    antagonistic groups receive same-sign updates, no directional credit.
 3. Reward update magnitude ~500x smaller than teacher delta
    (lr 0.001 vs 0.05, dev ~0.02 vs err ~0.3, elig ~0.03 both).

Arms (fresh native seed7 each, 100k neurons, no external base, gain x2.5):
 A old:      external noise, uncentered dev, lr 0.001/0.0015 (replication)
 B centered: external noise, centered dev, lr 0.03 (credit+scale fix only)
 C v2:       centered dev + lr 0.03 + babbling bias INSIDE brain
             (antagonistic motor_bias OU, std ~0.012, no external torque
             noise) + slow motor homeostasis thr_m_rate 0.002
S1 40ep (no visual target) -> S2 40ep curiosity -> eval 777 + blind777.
No replay in this mechanism test (isolate S1/S2; replay returns in full
curriculum). Shorter than previous 60/60 run: within-experiment paired
comparison is the evidence, previous run is reference only.
"""
import gc, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN, STEPS, EVERY
import mujoco
from adnl_phase0 import World

GAIN_X = 2.5
OUT = os.path.join(HERE, "s1s2_v2_20261219.json")

def babble(brain, world, episodes, seed, arm, curiosity=False):
    rng = np.random.default_rng(seed); finals = []; mins = []
    cover = set(); group_rates = []; hid = []; rew_abs = []
    own_torque_abs = []; ext_torque_abs = []
    w0 = brain.W_mh.data.copy()
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data); brain.reset_state()
        prev = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        dmin = prev; torque = np.zeros(2); noise = np.zeros(2)
        bias = np.zeros(2); visited = set(); rew_ema = 0.0
        ns = 1.2 * (0.5 if curiosity else 1.0)
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy(); err = target - tip
                q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                vals = [err[0]/0.5, err[1]/0.5, q[0]/2.6, q[1]/2.6, qv[0]/3, qv[1]/3,
                        target[0]/0.6, target[1]/0.6]
                if not curiosity:
                    vals[0] = vals[1] = vals[6] = vals[7] = 0.0
                if arm == "C_v2":
                    bias = 0.92 * bias + rng.normal(0, 0.0047, 2)  # OU std ~0.012
                    mb = np.array([bias[0], -bias[0], bias[1], -bias[1]], np.float32)
                    info = brain.step(brain.encode(vals), motor_bias=mb, thr_m_rate=0.002)
                    noise = np.zeros(2)
                else:
                    info = brain.step(brain.encode(vals))
                    noise = 0.92 * noise + rng.normal(0, ns, 2) * 0.4
                hid.append(info["hid_rate"]); group_rates.append(brain.motor_rate.copy())
                own = brain.torque(gain=GAIN * GAIN_X)
                own_torque_abs.append(float(np.abs(own).mean()))
                ext_torque_abs.append(float(np.abs(noise).mean()))
                torque = own - qv * 0.35 + noise
                cover.add((int(np.clip((q[0]+1.5)/3*8, 0, 7)),
                           int(np.clip((q[1]+1.5)/3*8, 0, 7))))
                dist = float(np.linalg.norm(err))
                if curiosity:
                    cell = (int(np.clip((tip[0]+0.6)/1.2*10, 0, 9)),
                            int(np.clip((tip[1]+0.6)/1.2*10, 0, 9)))
                    nov = 0.5 if cell not in visited else 0.0; visited.add(cell)
                    reward = float(np.clip((prev - dist) * 20, -1, 1)) * 0.5 + nov
                else:
                    reward = float(np.clip(np.abs(qv).mean(), 0, 1)) - 0.3
                prev = dist; rew_ema = 0.98 * rew_ema + 0.02 * reward
                if (t // EVERY) % 5 == 0:
                    r = reward - rew_ema; rew_abs.append(abs(r))
                    if arm == "A_old":
                        brain.learn_reward(r, lr=0.001 if not curiosity else 0.0015,
                                           decay=0.0001)
                    else:
                        brain.learn_reward(r, lr=0.03, decay=0.0001, centered=True)
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
            if t % 20 == 0:
                dmin = min(dmin, float(np.linalg.norm(
                    world.data.site_xpos[world.tip][:2] - target)))
        final = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        finals.append(final); mins.append(dmin)
    gr = np.array(group_rates)
    dw = brain.W_mh.data - w0
    return {"mean_final": round(float(np.mean(finals)), 4),
            "mean_min_dist": round(float(np.mean(mins)), 4),
            "succ": int(sum(f < 0.08 for f in finals)), "n": episodes,
            "joint_coverage_cells_of_64": len(cover),
            "motor_group_rate_mean": [round(float(x), 3) for x in gr.mean(axis=0)],
            "motor_inst_std_across_groups": round(float(gr.std(axis=1).mean()), 4),
            "own_torque_abs_mean": round(float(np.mean(own_torque_abs)), 3),
            "ext_noise_abs_mean": round(float(np.mean(ext_torque_abs)), 3),
            "reward_abs_mean": round(float(np.mean(rew_abs)), 4),
            "dW_mh_l2": round(float(np.linalg.norm(dw)), 4),
            "dW_mh_absmean": float(np.abs(dw).mean()),
            "hid_rate": round(float(np.mean(hid)), 4)}

def main():
    world = World(); t0 = time.time()
    out = {"experiment": "S1/S2 mechanism fix, paired arms, fresh seed7 each",
           "origin": "native from scratch, no external base", "neurons": 100000,
           "gain_x": GAIN_X, "episodes_per_stage": 40, "replay": "none (mechanism test)"}
    for arm in ("A_old", "B_centered", "C_v2"):
        brain = NativeBrain(seed=7); res = {}
        for name, fn in [
            ("s1", lambda: babble(brain, world, 40, 700, arm)),
            ("post_s1_777", lambda: run(brain, world, 20, 777, gain=GAIN*GAIN_X, learn=False)),
            ("s2", lambda: babble(brain, world, 40, 800, arm, curiosity=True)),
            ("post_s2_777", lambda: run(brain, world, 20, 777, gain=GAIN*GAIN_X, learn=False)),
            ("post_s2_blind777", lambda: run(brain, world, 20, 777, gain=GAIN*GAIN_X,
                                             learn=False, sensory=False)),
        ]:
            res[name] = fn()
            print(arm, name, {k: v for k, v in res[name].items() if k != "finals"},
                  "wall", round(time.time() - t0, 1), flush=True)
            out[arm] = res; out["wall_s"] = round(time.time() - t0, 1)
            json.dump(out, open(OUT, "w"), indent=1)
        if arm == "C_v2":
            p = os.path.join(HERE, "checkpoint_s1s2v2_20261219.npz")
            brain.save_full(p)
            out["checkpoint_C"] = "checkpoint_s1s2v2_20261219.npz"
            out["checkpoint_C_mb"] = round(os.path.getsize(p) / 1e6, 1)
            out["checkpoint_C_tick"] = int(brain.tick)
        del brain; gc.collect()
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open(OUT, "w"), indent=1)
    print("DONE", out["wall_s"], flush=True)

if __name__ == "__main__":
    main()
