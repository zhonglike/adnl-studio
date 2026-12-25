#!/usr/bin/env python3
"""S1/S2 anti-saturation v3 mechanism test (2026-12-20, docs S12).

Problem (repl_seed8/9): C_v2 babbling saturates on some inits.
 seed7 S1: motor std 0.174, own torque 2.46, dW_l2 39.4, cover 31
 seed8 S1: motor std 0.549, own torque 5.25, dW_l2 119.7, cover 41->S2 17
 seed9 S1: motor std 0.475, own torque 4.68, dW_l2 56.6, cover 35->S2 16
Loop: velocity reward + centered dev: dominant group rate up -> dev up
-> update up -> W_mh rows up -> rate/torque saturate (ctrl clip +-3),
coverage collapses in S2, S2 min_dist does not improve, history
advantage A-B shrinks -0.0389 -> -0.0119 -> +0.0034 (n=3).

Phase 1 (this script, S1 only, 40ep seed700, fresh seed8/seed9):
 F1 devcap:   dev_cap=0.2 only (lr0.03, thr_m_rate0.002, bias as v2)
 F2 +homeo:   F1 + thr_m_rate 0.008 (stronger motor homeostasis,
              still slower than eval/S3 default 0.02)
 F3 +trust:   F2 + delta_cap=0.02/update + adaptive bias
              (bias scale = clip(0.9/max motor_rate, 0.2, 1))
Old C_v2 numbers above are the control (same protocol/seeds, repl JSON).
Pre-declared mechanism gate per seed: motor_inst_std in [0.08,0.32],
own_torque_abs_mean <= 3.5, coverage >= 25, dW_l2 <= 50, hid_rate in
[0.02,0.05]. Winner = simplest arm passing both seeds; then phase 2
(full S1+S2+ctrl v3 -> S3 on seed9 vs existing B_direct_seed9) is a
separate script. No S3 / no G1 claim from phase 1.
Native from scratch, no external base. Resumable: skips done arms.
"""
import gc, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import GAIN, STEPS, EVERY
import mujoco
from adnl_phase0 import World

OUT = os.path.join(HERE, "s1s2_v3_20261220.json")
ARMS = {
    "F1_devcap": dict(dev_cap=0.2, thr_m_rate=0.002, delta_cap=None, adaptive_bias=False),
    "F2_homeo": dict(dev_cap=0.2, thr_m_rate=0.008, delta_cap=None, adaptive_bias=False),
    "F3_trust": dict(dev_cap=0.2, thr_m_rate=0.008, delta_cap=0.02, adaptive_bias=True),
}
OLD = {
    "seed8": {"motor_inst_std_across_groups": 0.5485, "own_torque_abs_mean": 5.254,
              "joint_coverage_cells_of_64": 41, "dW_mh_l2": 119.6667, "mean_min_dist": 0.2367},
    "seed9": {"motor_inst_std_across_groups": 0.4748, "own_torque_abs_mean": 4.678,
              "joint_coverage_cells_of_64": 35, "dW_mh_l2": 56.5531, "mean_min_dist": 0.2092},
    "seed7_ref": {"motor_inst_std_across_groups": 0.1735, "own_torque_abs_mean": 2.455,
                  "joint_coverage_cells_of_64": 31, "dW_mh_l2": 39.393, "mean_min_dist": 0.2372},
}

def babble_v3(brain, world, episodes, seed, curiosity=False, gain_x=2.5,
              dev_cap=0.2, thr_m_rate=0.008, delta_cap=None, adaptive_bias=False):
    """C_v2 babble (exp_s1s2_v2) + v3 anti-saturation knobs. Same target/
    reward/bias-OU protocol; defaults here are F2, callers pass arm cfg."""
    rng = np.random.default_rng(seed); finals = []; mins = []
    cover = set(); group_rates = []; hid = []; rew_abs = []
    own_abs = []; clip_frac = []; bias_scales = []
    w0 = brain.W_mh.data.copy()
    for ep in range(episodes):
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
                if not curiosity:
                    vals[0] = vals[1] = vals[6] = vals[7] = 0.0
                bias = 0.92 * bias + rng.normal(0, 0.0047, 2)
                bs = 1.0
                if adaptive_bias:
                    bs = float(np.clip(0.9 / max(float(brain.motor_rate.max()), 1e-6), 0.2, 1.0))
                bias_scales.append(bs)
                mb = np.array([bias[0], -bias[0], bias[1], -bias[1]], np.float32) * bs
                info = brain.step(brain.encode(vals), motor_bias=mb, thr_m_rate=thr_m_rate)
                hid.append(info["hid_rate"]); group_rates.append(brain.motor_rate.copy())
                own = brain.torque(gain=GAIN * gain_x)
                own_abs.append(float(np.abs(own).mean()))
                clip_frac.append(float((np.abs(own - qv * 0.35) > 3).mean()))
                torque = own - qv * 0.35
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
                    brain.learn_reward(r, lr=0.03, decay=0.0001, centered=True,
                                       dev_cap=dev_cap, delta_cap=delta_cap)
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
            if t % 20 == 0:
                dmin = min(dmin, float(np.linalg.norm(
                    world.data.site_xpos[world.tip][:2] - target)))
        finals.append(float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target)))
        mins.append(dmin)
    gr = np.array(group_rates); dw = brain.W_mh.data - w0
    return {"mean_final": round(float(np.mean(finals)), 4),
            "mean_min_dist": round(float(np.mean(mins)), 4),
            "succ": int(sum(f < 0.08 for f in finals)), "n": episodes,
            "joint_coverage_cells_of_64": len(cover),
            "motor_group_rate_mean": [round(float(x), 3) for x in gr.mean(axis=0)],
            "motor_group_rate_max_mean": round(float(gr.max(axis=1).mean()), 3),
            "motor_inst_std_across_groups": round(float(gr.std(axis=1).mean()), 4),
            "own_torque_abs_mean": round(float(np.mean(own_abs)), 3),
            "torque_clip_frac": round(float(np.mean(clip_frac)), 3),
            "bias_scale_mean": round(float(np.mean(bias_scales)), 3),
            "reward_abs_mean": round(float(np.mean(rew_abs)), 4),
            "dW_mh_l2": round(float(np.linalg.norm(dw)), 4),
            "thr_m_mean": round(float(brain.thr_m.mean()), 3),
            "hid_rate": round(float(np.mean(hid)), 4)}

def gate(r):
    return {"std_ok": bool(0.08 <= r["motor_inst_std_across_groups"] <= 0.32),
            "torque_ok": bool(r["own_torque_abs_mean"] <= 3.5),
            "cover_ok": bool(r["joint_coverage_cells_of_64"] >= 25),
            "dW_ok": bool(r["dW_mh_l2"] <= 50),
            "hid_ok": bool(0.02 <= r["hid_rate"] <= 0.05)}

def main():
    world = World(); t0 = time.time()
    out = {}
    if os.path.exists(OUT):
        out = json.load(open(OUT))
    out.update({"experiment": "S1 anti-saturation v3, phase1 S1-only 40ep seed700",
                "origin": "native from scratch, no external base", "neurons": 100000,
                "arms": {k: {kk: vv for kk, vv in v.items()} for k, v in ARMS.items()},
                "old_C_v2_control": OLD,
                "gate": "std[0.08,0.32] torque<=3.5 cover>=25 dW_l2<=50 hid[0.02,0.05] both seeds"})
    def dump():
        out["wall_s_last_run"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    only = os.environ.get("ONLY", "")  # e.g. F1_devcap:8
    for arm, cfg in ARMS.items():
        for init_seed in (8, 9):
            key = f"{arm}_seed{init_seed}"
            if only and only != f"{arm}:{init_seed}":
                continue
            if key in out and "gate" in out[key]:
                print("skip", key, flush=True); continue
            brain = NativeBrain(seed=init_seed)
            r = babble_v3(brain, world, 40, 700, curiosity=False, **cfg)
            r["gate"] = gate(r); r["gate_pass"] = bool(all(r["gate"].values()))
            out[key] = r; dump()
            print(key, r, "wall", out["wall_s_last_run"], flush=True)
            del brain; gc.collect()
    # winner: simplest arm passing both seeds
    for arm in ARMS:
        ks = [f"{arm}_seed{s}" for s in (8, 9)]
        if all(k in out for k in ks):
            out.setdefault("arm_pass_both", {})[arm] = bool(
                all(out[k]["gate_pass"] for k in ks))
    winners = [a for a in ARMS if out.get("arm_pass_both", {}).get(a)]
    out["winner_simplest_passing"] = winners[0] if winners else None
    dump(); print("DONE winner", out["winner_simplest_passing"],
                  out.get("arm_pass_both"), out["wall_s_last_run"], flush=True)

if __name__ == "__main__":
    main()
