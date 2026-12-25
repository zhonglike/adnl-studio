#!/usr/bin/env python3
"""G3 online self-learning arms (2026-12-20, docs/native-model-v1.md S4.3/G3
discipline, descriptive single-individual version).

Fork point: checkpoint_s3_s2v3_20261219.npz (seed7 lineage S1v2+S2+S3,
gain x0.5 adapted). Native from scratch, no external base. S4 replay gave
no consolidation gain (s4b), mainline still at this checkpoint.

Protocol (pre-declared): 60 autonomous episodes, standard target domain,
train seed 7000 (same target sequence all arms), gain x0.5, no teacher,
no motor bias. Reward r=clip((prev_dist-dist)*40,-1,1) per neural tick,
EMA baseline (0.98/0.02) subtracted, learn_reward centered=True,
decay=0.0001, update every 5th tick.
Arms (each fresh load_full):
  frozen:   same 60 eps, learn=False (thr homeostasis still updates, as evals)
  sham01:   lr=0.01, reward computed vs independent dummy target (rng 4242,
            same domain) -- matched magnitude, uncorrelated with progress
  self003:  lr=0.003, true reward
  self01:   lr=0.01, true reward (sham matched to this dose)
Primary endpoint: pooled post mean final distance, NEW eval seeds
7777/8888, gain x0.5. Secondary: success<0.08, old-set 3333 (forgetting
probe, was S3 primary), blind7777.
Adoption rule (pre-declared): a self arm is adopted only if its primary
mean beats BOTH frozen and sham01; if both qualify take lower primary.
Self-arm checkpoints saved right after training (before eval mutation);
non-adopted ones deleted, adopted renamed checkpoint_g3_20261220.npz
(selection, not confirmation). Single individual: no G3 claim (needs
paired seeds)."""
import gc, hashlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN, STEPS, EVERY
from adnl_phase0 import World
import mujoco

CK_IN = os.path.join(HERE, "checkpoint_s3_s2v3_20261219.npz")
CK_ADOPT = os.path.join(HERE, "checkpoint_g3_20261220.npz")
OUT = os.path.join(HERE, "g3_selflearn_20261220.json")
GX = 0.5

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def train(brain, world, episodes=60, seed=7000, lr=None, sham=False):
    rng = np.random.default_rng(seed)
    rng_dummy = np.random.default_rng(4242)
    finals, mins, hid, rew_abs = [], [], [], []
    w0 = brain.W_mh.data.copy()
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        dang, drad = rng_dummy.uniform(-1.1, 1.1), rng_dummy.uniform(0.34, 0.5)
        dummy = np.array([drad * math.cos(dang), drad * math.sin(dang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        brain.reset_state()
        ref = dummy if sham else target
        prev = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - ref))
        dmin = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        torque = np.zeros(2); rew_ema = 0.0
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy()
                err = target - tip
                q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                vals = [err[0]/0.5, err[1]/0.5, q[0]/2.6, q[1]/2.6,
                        qv[0]/3, qv[1]/3, target[0]/0.6, target[1]/0.6]
                info = brain.step(brain.encode(vals), mod_drive=0.0)
                hid.append(info["hid_rate"])
                torque = brain.torque(gain=GAIN * GX) - qv * 0.35
                dist_ref = float(np.linalg.norm(tip - ref))
                reward = float(np.clip((prev - dist_ref) * 40, -1, 1))
                prev = dist_ref
                rew_ema = 0.98 * rew_ema + 0.02 * reward
                rew_abs.append(abs(reward - rew_ema))
                if lr is not None and (t // EVERY) % 5 == 0:
                    brain.learn_reward(reward - rew_ema, lr=lr,
                                       decay=0.0001, centered=True)
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
            if t % 20 == 0:
                dmin = min(dmin, float(np.linalg.norm(
                    world.data.site_xpos[world.tip][:2] - target)))
        finals.append(float(np.linalg.norm(
            world.data.site_xpos[world.tip][:2] - target)))
        mins.append(dmin)
    return {"train_mean_final": round(float(np.mean(finals)), 4),
            "train_mean_first20": round(float(np.mean(finals[:20])), 4),
            "train_mean_last20": round(float(np.mean(finals[-20:])), 4),
            "train_succ": int(sum(f < 0.08 for f in finals)), "n": episodes,
            "mean_min_dist": round(float(np.mean(mins)), 4),
            "reward_abs_mean": round(float(np.mean(rew_abs)), 4),
            "dW_mh_l2": round(float(np.linalg.norm(brain.W_mh.data - w0)), 4),
            "W_mh_std": round(float(brain.W_mh.data.std()), 5),
            "hid_rate": round(float(np.mean(hid)), 4)}

def main():
    world = World(); t0 = time.time()
    out = {"experiment": "G3 self-learn frozen/sham/self003/self01, gain x0.5",
           "origin": "native from scratch, no external base", "neurons": 100000,
           "gain_x": GX, "train_eps": 60, "train_seed": 7000,
           "primary_endpoint": "pooled post mean final, NEW seeds 7777/8888, gain x0.5",
           "adoption_rule": "self arm adopted iff primary beats frozen AND sham01",
           "input_checkpoint": os.path.basename(CK_IN), "input_sha256": sha(CK_IN)}
    def dump():
        out["wall_s"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    def stage(container, label, fn):
        container[label] = fn(); dump()
        print(label, {k: v for k, v in container[label].items() if k != "finals"},
              "wall", out["wall_s"], flush=True)

    # pre reference on separate fork, new seeds + old set
    pre = {}; out["pre_ref"] = pre
    b = NativeBrain.load_full(CK_IN)
    for s in (7777, 8888, 3333):
        stage(pre, f"pre{s}", lambda s=s: run(b, world, 20, s, gain=GAIN*GX, learn=False))
    f = pre["pre7777"]["finals"] + pre["pre8888"]["finals"]
    pre["primary_pooled_mean"] = round(sum(f) / len(f), 4)
    pre["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
    del b; gc.collect(); dump()
    print("PRE", pre["primary_pooled_mean"], pre["primary_pooled_succ"], "/40", flush=True)

    arms = [("frozen", dict(lr=None)), ("sham01", dict(lr=0.01, sham=True)),
            ("self003", dict(lr=0.003)), ("self01", dict(lr=0.01))]
    tmp_ck = {}
    for name, kw in arms:
        res = {}; out[name] = res
        b = NativeBrain.load_full(CK_IN)
        stage(res, "train", lambda b=b, kw=kw: train(b, world, **kw))
        if name.startswith("self"):
            p = os.path.join(HERE, f"checkpoint_g3tmp_{name}_20261220.npz")
            b.save_full(p); tmp_ck[name] = p
            res["tmp_checkpoint_mb"] = round(os.path.getsize(p) / 1e6, 1)
            dump(); print(name, "saved tmp", flush=True)
        for s in (7777, 8888, 3333):
            stage(res, f"post{s}", lambda b=b, s=s: run(b, world, 20, s,
                                                        gain=GAIN*GX, learn=False))
        stage(res, "blind7777", lambda b=b: run(b, world, 20, 7777, gain=GAIN*GX,
                                                learn=False, sensory=False))
        f = res["post7777"]["finals"] + res["post8888"]["finals"]
        res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
        dump(); print(name, "PRIMARY", res["primary_pooled_mean"],
                      res["primary_pooled_succ"], "/40", flush=True)
        del b; gc.collect()

    ctrl = max(out["frozen"]["primary_pooled_mean"], out["sham01"]["primary_pooled_mean"])
    cands = [n for n in ("self003", "self01")
             if out[n]["primary_pooled_mean"] < ctrl]
    adopted = min(cands, key=lambda n: out[n]["primary_pooled_mean"]) if cands else None
    for name, p in tmp_ck.items():
        if name == adopted:
            os.replace(p, CK_ADOPT)
            out[name]["adopted_checkpoint"] = os.path.basename(CK_ADOPT)
            out[name]["adopted_sha256"] = sha(CK_ADOPT)
        else:
            os.remove(p)
            out[name]["tmp_checkpoint_deleted"] = True
    out["comparison"] = {
        "pre_mean": pre["primary_pooled_mean"],
        **{f"{n}_mean": out[n]["primary_pooled_mean"]
           for n in ("frozen", "sham01", "self003", "self01")},
        "succ": {n: out[n]["primary_pooled_succ"]
                 for n in ("frozen", "sham01", "self003", "self01")},
        "old3333": {n: out[n]["post3333"]["mean"]
                    for n in ("frozen", "sham01", "self003", "self01")},
        "adopted": adopted,
        "note": "single individual, descriptive; negative diff favours self; no G3 claim"}
    dump(); print("DONE", out["comparison"], out["wall_s"], flush=True)

if __name__ == "__main__":
    main()
