#!/usr/bin/env python3
"""S2 v3 hold experiment (2026-12-19 night). Fork all arms from
checkpoint_s1s2v2_20261219.npz (C_v2 individual: approaches, min 0.083,
but final 0.394 at gain x2.5 - cannot brake/hold).
Arms (40ep S2 curiosity, seed 900, centered dev):
 ctrl_v2:     exact v2 continuation (gain x2.5 train, lr 0.03, bias const)
 hold_v3:     + hold reward (near+slow bonus, near+fast penalty),
              bias OU amp decay 1->0.4, lr anneal 0.03->0.01, gain x2.5
 hold_gain05: same as hold_v3 but training torque gain x0.5 (adapted gain)
Eval on NEW seeds 1111/2222 (777 was used for gain probe = tuning suspect):
 pre 1111 at gain x0.5/x2.5; per arm post 1111 x0.5/x2.5, post 2222 x0.5,
 blind 1111 x0.5. Keep checkpoint of best arm by post1111 x0.5 mean
(selection noted, not a confirmation). Native from scratch, no base."""
import gc, json, math, os, shutil, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN, STEPS, EVERY
import mujoco
from adnl_phase0 import World

CK = os.path.join(HERE, "checkpoint_s1s2v2_20261219.npz")
OUT = os.path.join(HERE, "s2v3_hold_20261219.json")

def s2(brain, world, episodes, seed, gain_x, hold=False, decay=False):
    rng = np.random.default_rng(seed); finals = []; mins = []
    hid = []; own_abs = []; hold_abs = []
    w0 = brain.W_mh.data.copy()
    for ep in range(episodes):
        frac = ep / max(episodes - 1, 1)
        bias_scale = (1.0 - 0.6 * frac) if decay else 1.0
        lr = (0.03 - 0.02 * frac) if decay else 0.03
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data); brain.reset_state()
        prev = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        dmin = prev; torque = np.zeros(2); bias = np.zeros(2)
        visited = set(); rew_ema = 0.0
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy(); err = target - tip
                q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                vals = [err[0]/0.5, err[1]/0.5, q[0]/2.6, q[1]/2.6, qv[0]/3, qv[1]/3,
                        target[0]/0.6, target[1]/0.6]
                bias = 0.92 * bias + rng.normal(0, 0.0047 * bias_scale, 2)
                mb = np.array([bias[0], -bias[0], bias[1], -bias[1]], np.float32)
                info = brain.step(brain.encode(vals), motor_bias=mb, thr_m_rate=0.002)
                hid.append(info["hid_rate"])
                own = brain.torque(gain=GAIN * gain_x)
                own_abs.append(float(np.abs(own).mean()))
                torque = own - qv * 0.35
                dist = float(np.linalg.norm(err))
                cell = (int(np.clip((tip[0]+0.6)/1.2*10, 0, 9)),
                        int(np.clip((tip[1]+0.6)/1.2*10, 0, 9)))
                nov = 0.5 if cell not in visited else 0.0; visited.add(cell)
                reward = float(np.clip((prev - dist) * 20, -1, 1)) * 0.5 + nov
                if hold:
                    near = float(np.clip(1 - dist / 0.15, 0, 1))
                    spd = float(np.abs(qv).mean())
                    h = 0.5 * near * float(np.clip(1 - spd / 1.5, 0, 1)) \
                        - 0.3 * float(np.clip(1 - dist / 0.2, 0, 1)) * float(np.clip(spd / 2, 0, 1))
                    hold_abs.append(abs(h)); reward += h
                prev = dist; rew_ema = 0.98 * rew_ema + 0.02 * reward
                if (t // EVERY) % 5 == 0:
                    brain.learn_reward(reward - rew_ema, lr=lr, decay=0.0001, centered=True)
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
            if t % 20 == 0:
                dmin = min(dmin, float(np.linalg.norm(
                    world.data.site_xpos[world.tip][:2] - target)))
        finals.append(float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target)))
        mins.append(dmin)
    return {"mean_final": round(float(np.mean(finals)), 4),
            "mean_min_dist": round(float(np.mean(mins)), 4),
            "succ": int(sum(f < 0.08 for f in finals)), "n": episodes,
            "own_torque_abs_mean": round(float(np.mean(own_abs)), 3),
            "hold_term_abs_mean": round(float(np.mean(hold_abs)), 4) if hold_abs else 0.0,
            "dW_mh_l2": round(float(np.linalg.norm(brain.W_mh.data - w0)), 4),
            "hid_rate": round(float(np.mean(hid)), 4)}

def main():
    world = World(); t0 = time.time()
    out = {"experiment": "S2 v3 hold, fork from checkpoint_s1s2v2, 40ep/arm seed900",
           "origin": "native from scratch, no external base", "neurons": 100000,
           "eval_seeds_new": [1111, 2222]}
    b = NativeBrain.load_full(CK)
    for gx in (0.5, 2.5):
        out[f"pre1111_gain{gx}"] = run(b, world, 20, 1111, gain=GAIN*gx, learn=False)
        print("pre", gx, {k: v for k, v in out[f"pre1111_gain{gx}"].items() if k != "finals"},
              round(time.time()-t0, 1), flush=True)
    del b; gc.collect()
    best = (None, 1e9)
    arms = [("ctrl_v2", dict(gain_x=2.5)),
            ("hold_v3", dict(gain_x=2.5, hold=True, decay=True)),
            ("hold_gain05", dict(gain_x=0.5, hold=True, decay=True))]
    for name, kw in arms:
        b = NativeBrain.load_full(CK); res = {}
        res["s2"] = s2(b, world, 40, 900, **kw)
        print(name, "s2", res["s2"], round(time.time()-t0, 1), flush=True)
        for label, fn in [
            ("post1111_gain0.5", lambda: run(b, world, 20, 1111, gain=GAIN*0.5, learn=False)),
            ("post1111_gain2.5", lambda: run(b, world, 20, 1111, gain=GAIN*2.5, learn=False)),
            ("post2222_gain0.5", lambda: run(b, world, 20, 2222, gain=GAIN*0.5, learn=False)),
            ("blind1111_gain0.5", lambda: run(b, world, 20, 1111, gain=GAIN*0.5,
                                              learn=False, sensory=False)),
        ]:
            res[label] = fn()
            print(name, label, {k: v for k, v in res[label].items() if k != "finals"},
                  round(time.time()-t0, 1), flush=True)
        tmp = os.path.join(HERE, f"_tmp_{name}.npz"); b.save_full(tmp)
        res["tick"] = int(b.tick)
        if res["post1111_gain0.5"]["mean"] < best[1]:
            best = (name, res["post1111_gain0.5"]["mean"])
        out[name] = res; out["wall_s"] = round(time.time()-t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
        del b; gc.collect()
    keep = os.path.join(HERE, "checkpoint_s2v3_20261219.npz")
    shutil.move(os.path.join(HERE, f"_tmp_{best[0]}.npz"), keep)
    for name, _ in arms:
        p = os.path.join(HERE, f"_tmp_{name}.npz")
        if os.path.exists(p):
            os.remove(p)
    out["kept_checkpoint"] = "checkpoint_s2v3_20261219.npz"
    out["kept_arm"] = best[0]
    out["kept_mb"] = round(os.path.getsize(keep)/1e6, 1)
    out["selection_note"] = "best by post1111 gain0.5 mean; selection, not confirmation"
    out["wall_s"] = round(time.time()-t0, 1)
    json.dump(out, open(OUT, "w"), indent=1)
    print("DONE best", best, out["wall_s"], flush=True)

if __name__ == "__main__":
    main()
