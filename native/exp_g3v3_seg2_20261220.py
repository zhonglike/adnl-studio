#!/usr/bin/env python3
"""G3 v3 segment 2: second decay=0 self-learning segment (2026-12-20).

Fork: checkpoint_g3v2_20261220.npz (adopted self003_d0 from G3 v2;
seed7 lineage S1v2+S2+S3+60 self-learn eps). Native from scratch.
Question (STATUS next step): does the small decay=0 self-learning gain
accumulate or saturate in a second segment?
Protocol (pre-declared): 60 autonomous episodes, NEW train seed 8000,
gain x0.5, no teacher/bias, reward/EMA/centered/decay=0/cap 0.05 same
as G3 v2. Arms: frozen / sham003 (dummy rng 4243) / self003.
Primary endpoint: pooled post mean final, NEW eval seeds 12121/13131.
Secondary: success<0.08, old-set 9999 forgetting probe, blind12121.
Adoption rule (pre-declared, same as v2): self003 adopted iff primary
< frozen AND < sham003 AND old9999 <= frozen old9999 + 0.02; adopted
checkpoint renamed checkpoint_g3v3_20261220.npz (selection, not
confirmation). Single individual: no G3 claim. Resumable via OUT json.
"""
import gc, hashlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN, STEPS, EVERY
from adnl_phase0 import World
import mujoco

CK_IN = os.path.join(HERE, "checkpoint_g3v2_20261220.npz")
CK_ADOPT = os.path.join(HERE, "checkpoint_g3v3_20261220.npz")
OUT = os.path.join(HERE, "g3v3_seg2_20261220.json")
GX = 0.5
CAP = 0.05

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def train(brain, world, episodes=60, seed=8000, lr=None, sham=False):
    rng = np.random.default_rng(seed)
    rng_dummy = np.random.default_rng(4243)
    finals, mins, hid, rew_abs = [], [], [], []
    delta_norms, capped = [], 0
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
                    w_before = brain.W_mh.data.copy()
                    brain.learn_reward(reward - rew_ema, lr=lr,
                                       decay=0.0, centered=True)
                    delta = brain.W_mh.data - w_before
                    dn = float(np.linalg.norm(delta))
                    delta_norms.append(dn)
                    if dn > CAP:
                        brain.W_mh.data = (w_before + delta * (CAP / dn)).astype(np.float32)
                        capped += 1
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
            "delta_norm_mean": round(float(np.mean(delta_norms)), 5) if delta_norms else None,
            "delta_norm_max": round(float(np.max(delta_norms)), 5) if delta_norms else None,
            "capped_updates": capped, "n_updates": len(delta_norms),
            "hid_rate": round(float(np.mean(hid)), 4)}

def main():
    world = World(); t0 = time.time()
    if os.path.exists(OUT):
        out = json.load(open(OUT))
        out.setdefault("recovery", []).append("resumed " + time.strftime("%Y-%m-%dT%H:%M:%S"))
    else:
        out = {"experiment": "G3 v3 seg2 decay=0 frozen/sham003/self003, gain x0.5, delta cap 0.05",
               "origin": "native from scratch, no external base", "neurons": 100000,
               "gain_x": GX, "train_eps": 60, "train_seed": 8000, "decay": 0.0,
               "delta_cap": CAP,
               "primary_endpoint": "pooled post mean final, NEW seeds 12121/13131, gain x0.5",
               "adoption_rule": "self003 adopted iff primary < frozen AND < sham003 AND old9999 <= frozen_old9999+0.02",
               "input_checkpoint": os.path.basename(CK_IN), "input_sha256": sha(CK_IN)}
    def dump():
        out["wall_s_last_run"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    def stage(container, label, fn):
        if label in container:
            print("skip", label, flush=True); return
        container[label] = fn(); dump()
        print(label, {k: v for k, v in container[label].items() if k != "finals"},
              flush=True)

    pre = out.setdefault("pre_ref", {})
    if "primary_pooled_mean" not in pre:
        b = NativeBrain.load_full(CK_IN)
        for s in (12121, 13131, 9999):
            stage(pre, f"pre{s}", lambda s=s: run(b, world, 20, s, gain=GAIN*GX, learn=False))
        f = pre["pre12121"]["finals"] + pre["pre13131"]["finals"]
        pre["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        pre["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
        del b; gc.collect(); dump()
    print("PRE", pre["primary_pooled_mean"], pre["primary_pooled_succ"], "/40", flush=True)

    arms = [("frozen", dict(lr=None)), ("sham003", dict(lr=0.003, sham=True)),
            ("self003", dict(lr=0.003))]
    for name, kw in arms:
        res = out.setdefault(name, {})
        if "primary_pooled_mean" in res:
            print("skip arm", name, res["primary_pooled_mean"], flush=True)
            continue
        tmp = os.path.join(HERE, f"checkpoint_g3v3tmp_{name}_20261220.npz")
        if "train" in res and name.startswith("self") and os.path.exists(tmp):
            b = NativeBrain.load_full(tmp)
            print(name, "eval from saved tmp checkpoint", flush=True)
        else:
            if "train" in res:
                # training done before but weights not saved (frozen/sham) or
                # tmp lost: deterministic retrain, keep original train stats
                print(name, "deterministic retrain for eval weights", flush=True)
            b = NativeBrain.load_full(CK_IN)
            tr = train(b, world, **kw)
            if "train" in res:
                assert tr == res["train"], (name, tr, res["train"])
            else:
                res["train"] = tr; dump()
                print(name, "train", tr, flush=True)
            if name.startswith("self"):
                b.save_full(tmp)
                res["tmp_checkpoint_mb"] = round(os.path.getsize(tmp) / 1e6, 1)
                dump(); print(name, "saved tmp", flush=True)
        for s in (12121, 13131, 9999):
            stage(res, f"post{s}", lambda b=b, s=s: run(b, world, 20, s,
                                                        gain=GAIN*GX, learn=False))
        stage(res, "blind12121", lambda b=b: run(b, world, 20, 12121, gain=GAIN*GX,
                                                learn=False, sensory=False))
        f = res["post12121"]["finals"] + res["post13131"]["finals"]
        res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
        dump(); print(name, "PRIMARY", res["primary_pooled_mean"],
                      res["primary_pooled_succ"], "/40", flush=True)
        del b; gc.collect()

    if "comparison" not in out:
        ctrl = min(out["frozen"]["primary_pooled_mean"],
                   out["sham003"]["primary_pooled_mean"])
        cands = [n for n in ("self003",)
                 if out[n]["primary_pooled_mean"] < ctrl
                 and out[n]["post9999"]["mean"] <= out["frozen"]["post9999"]["mean"] + 0.02]
        adopted = min(cands, key=lambda n: out[n]["primary_pooled_mean"]) if cands else None
        for name in ("self003",):
            p = os.path.join(HERE, f"checkpoint_g3v3tmp_{name}_20261220.npz")
            if name == adopted:
                os.replace(p, CK_ADOPT)
                out[name]["adopted_checkpoint"] = os.path.basename(CK_ADOPT)
                out[name]["adopted_sha256"] = sha(CK_ADOPT)
            elif os.path.exists(p):
                os.remove(p)
                out[name]["tmp_checkpoint_deleted"] = True
        out["comparison"] = {
            "pre_mean": pre["primary_pooled_mean"],
            **{f"{n}_mean": out[n]["primary_pooled_mean"]
               for n in ("frozen", "sham003", "self003")},
            "succ": {n: out[n]["primary_pooled_succ"]
                     for n in ("frozen", "sham003", "self003")},
            "old9999": {n: out[n]["post9999"]["mean"]
                        for n in ("frozen", "sham003", "self003")},
            "blind12121": {n: out[n]["blind12121"]["mean"]
                          for n in ("frozen", "sham003", "self003")},
            "adopted": adopted,
            "note": "single individual, descriptive; lower is better; no G3 claim"}
        dump()
    print("DONE", out["comparison"], flush=True)

if __name__ == "__main__":
    main()
