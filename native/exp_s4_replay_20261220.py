#!/usr/bin/env python3
"""S4 sleep-consolidation replay three arms (2026-12-20, docs/native-model-v1.md
S12 stage 4 + S4.4/G4 discipline, descriptive single-individual version).

Fork point: checkpoint_s3_s2v3_20261219.npz (seed7 lineage, S1v2+S2v2/v3+S3,
gain x0.5 adapted). Native from scratch, no external base.

Episodic traces (built this round, none was carried with the checkpoint):
40 autonomous episodes, standard target domain, train seed 2000, gain x0.5,
learn=False (homeostasis thr updates still occur, as in all evals). Every
5th neural tick records vals8 (sensory summary) + motor group rates;
per-episode final distance sets pattern reward weight pre-declared:
final<0.08 -> 1.0, <0.15 -> 0.5, else 0.1. Traces saved to
episodic_s4_20261220.npz (provenance: real autonomous episodes).

Arms (each fresh load_full of same checkpoint; pre measured on a separate
fork so eval mutation does not contaminate arms):
  replay: replay_consolidate(encode(vals8), motor, reward, lr=0.005)
  sham:   same sensory patterns/rewards/steps, motor patterns permuted
          (rng seed 42) -- same update magnitude, broken pairing
  none:   no replay, immediate post eval
Primary endpoint (pre-declared): pooled post mean final distance on NEW
eval seeds 5555/6666 at gain x0.5. Secondary: success <0.08, mean_min,
blind5555. Replay checkpoint saved after replay, before post evals
(evals mutate thr_m); retention/adoption decided from results and noted
in STATUS (selection, not confirmation). Single individual: no G4 claim
(G4 also needs buffer-clear retention + paired seeds)."""
import gc, hashlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN, STEPS, EVERY
from adnl_phase0 import World
import mujoco

CK_IN = os.path.join(HERE, "checkpoint_s3_s2v3_20261219.npz")
CK_OUT = os.path.join(HERE, "checkpoint_s4_replay_20261220.npz")
EP_OUT = os.path.join(HERE, "episodic_s4_20261220.npz")
OUT = os.path.join(HERE, "s4_replay_20261220.json")
GX = 0.5

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def collect(brain, world, episodes=40, seed=2000, gain=GAIN * GX):
    """Autonomous episodes recording episodic traces (mirrors run() auto)."""
    rng = np.random.default_rng(seed)
    vals_all, motor_all, rew_all, finals = [], [], [], []
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        brain.reset_state()
        torque = np.zeros(2); ep_vals, ep_motor = [], []
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy()
                err = target - tip
                q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                vals = [err[0]/0.5, err[1]/0.5, q[0]/2.6, q[1]/2.6,
                        qv[0]/3, qv[1]/3, target[0]/0.6, target[1]/0.6]
                sens = brain.encode(vals)
                brain.step(sens, mod_drive=0.0)
                torque = brain.torque(gain=gain) - qv * 0.35
                if (t // EVERY) % 5 == 0:
                    ep_vals.append(vals)
                    ep_motor.append(brain.motor_rate.copy())
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
        final = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        finals.append(final)
        w = 1.0 if final < 0.08 else (0.5 if final < 0.15 else 0.1)
        vals_all.extend(ep_vals); motor_all.extend(ep_motor)
        rew_all.extend([w] * len(ep_vals))
    return (np.array(vals_all, np.float32), np.array(motor_all, np.float32),
            np.array(rew_all, np.float32), finals)

def main():
    world = World(); t0 = time.time()
    out = {"experiment": "S4 replay vs sham vs none, gain x0.5",
           "origin": "native from scratch, no external base", "neurons": 100000,
           "gain_x": GX, "gain": GAIN * GX, "replay_lr": 0.005,
           "primary_endpoint": "pooled post mean final, seeds 5555/6666, gain x0.5",
           "input_checkpoint": os.path.basename(CK_IN), "input_sha256": sha(CK_IN)}
    def dump():
        out["wall_s"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    def stage(container, label, fn):
        container[label] = fn(); dump()
        print(label, {k: v for k, v in container[label].items() if k != "finals"},
              "wall", out["wall_s"], flush=True)

    # 1) build episodic traces on a fork
    b = NativeBrain.load_full(CK_IN)
    vals, motors, rewards, finals = collect(b, world)
    del b; gc.collect()
    np.savez_compressed(EP_OUT, vals8=vals, motor=motors, reward=rewards,
                        ep_finals=np.array(finals, np.float32),
                        provenance=np.array(["real autonomous eps seed2000 gain0.5"]))
    out["episodic"] = {"patterns": int(len(vals)), "episodes": len(finals),
                       "collect_mean_final": round(float(np.mean(finals)), 4),
                       "collect_succ": int(sum(f < 0.08 for f in finals)),
                       "reward_weights": {str(w): int((rewards == w).sum())
                                          for w in (1.0, 0.5, 0.1)},
                       "file": os.path.basename(EP_OUT),
                       "mb": round(os.path.getsize(EP_OUT) / 1e6, 3)}
    dump(); print("episodic", out["episodic"], "wall", out["wall_s"], flush=True)

    # 2) pre reference on separate fork, new seeds
    pre = {}; out["pre_ref"] = pre
    b = NativeBrain.load_full(CK_IN)
    stage(pre, "pre5555", lambda: run(b, world, 20, 5555, gain=GAIN*GX, learn=False))
    stage(pre, "pre6666", lambda: run(b, world, 20, 6666, gain=GAIN*GX, learn=False))
    f = pre["pre5555"]["finals"] + pre["pre6666"]["finals"]
    pre["primary_pooled_mean"] = round(sum(f) / len(f), 4)
    pre["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
    del b; gc.collect(); dump()
    print("PRE", pre["primary_pooled_mean"], pre["primary_pooled_succ"], "/40", flush=True)

    # 3) three arms, each fresh fork
    perm = np.random.default_rng(42).permutation(len(vals))
    for name in ("replay", "sham", "none"):
        res = {}; out[name] = res
        b = NativeBrain.load_full(CK_IN)
        if name != "none":
            sens = [b.encode(v) for v in vals]
            mot = motors if name == "replay" else motors[perm]
            n = b.replay_consolidate(sens, list(mot), list(rewards), lr=0.005)
            res["replayed_patterns"] = int(n); res["tick_after"] = int(b.tick)
            del sens
            dump(); print(name, "replayed", n, "wall", round(time.time()-t0, 1), flush=True)
        if name == "replay":
            b.save_full(CK_OUT)
            res["saved_checkpoint"] = os.path.basename(CK_OUT)
            res["saved_mb"] = round(os.path.getsize(CK_OUT) / 1e6, 1)
            res["saved_sha256"] = sha(CK_OUT); dump()
            print(name, "saved", res["saved_mb"], res["saved_sha256"][:12], flush=True)
        stage(res, "post5555", lambda b=b: run(b, world, 20, 5555, gain=GAIN*GX, learn=False))
        stage(res, "post6666", lambda b=b: run(b, world, 20, 6666, gain=GAIN*GX, learn=False))
        stage(res, "blind5555", lambda b=b: run(b, world, 20, 5555, gain=GAIN*GX,
                                                learn=False, sensory=False))
        f = res["post5555"]["finals"] + res["post6666"]["finals"]
        res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
        dump(); print(name, "PRIMARY", res["primary_pooled_mean"],
                      res["primary_pooled_succ"], "/40", flush=True)
        del b; gc.collect()

    out["comparison"] = {
        "pre_mean": pre["primary_pooled_mean"],
        "replay_mean": out["replay"]["primary_pooled_mean"],
        "sham_mean": out["sham"]["primary_pooled_mean"],
        "none_mean": out["none"]["primary_pooled_mean"],
        "replay_minus_sham": round(out["replay"]["primary_pooled_mean"]
                                   - out["sham"]["primary_pooled_mean"], 4),
        "replay_minus_none": round(out["replay"]["primary_pooled_mean"]
                                   - out["none"]["primary_pooled_mean"], 4),
        "succ": {k: out[k]["primary_pooled_succ"] for k in ("replay", "sham", "none")},
        "note": "single individual, descriptive; negative favours replay; no G4 claim"}
    dump(); print("DONE", out["comparison"], out["wall_s"], flush=True)

if __name__ == "__main__":
    main()
