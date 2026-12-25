#!/usr/bin/env python3
"""G3 v2: decay=0 self-learning arms (2026-12-20).

Previous G3 (g3_selflearn_20261220.json): all learning arms degraded vs
frozen; dW_mh_l2 ~8.4-9.1 almost independent of lr (0.003 vs 0.01),
W_mh std 0.0377->~0.031, consistent with decay=0.0001 x 2100 updates
cumulative shrinkage (~19%) dominating the reward signal (same lesson
as S4 replay decay). STATUS next step: decay=0 + lower lr + update-norm
cap, retest G3.

Fork: checkpoint_s3_s2v3_20261219.npz (seed7 lineage S1v2+S2+S3, gain
x0.5). Native from scratch, no external base.
Protocol (pre-declared before running): 60 autonomous episodes, standard
target domain, train seed 7000 (same sequence as G3 v1 for decay-effect
comparability), gain x0.5, no teacher, no motor bias. Reward
r=clip((prev_dist-dist)*40,-1,1) per neural tick, EMA baseline
0.98/0.02 subtracted, learn_reward centered=True, decay=0, update every
5th tick, per-update delta L2 cap 0.05 (rescale toward pre-update
weights if exceeded; uncapped delta norms + capped fraction recorded).
Arms (each fresh load_full):
  frozen:      lr=None
  sham003_d0:  lr=0.003, reward vs independent dummy target (rng 4242)
  self003_d0:  lr=0.003, true reward (dose-matched to sham)
  self001_d0:  lr=0.001, true reward (lower dose; sham not dose-matched)
Primary endpoint: pooled post mean final distance, NEW eval seeds
9999/10101, gain x0.5. Secondary: success<0.08, old-set 3333 forgetting
probe, blind9999.
Adoption rule (pre-declared): a self arm is adopted only if primary mean
< frozen AND < sham003_d0 (i.e. < min of the two) AND old3333 mean
<= frozen old3333 + 0.02; if both qualify take lower primary.
Self-arm checkpoints saved right after training (before eval mutation);
non-adopted deleted, adopted renamed checkpoint_g3v2_20261220.npz
(selection, not confirmation). Single individual: no G3 claim.
Resumable: completed stages in OUT json are skipped on rerun (tmp
checkpoint of a finished-training self arm is reused for eval only if
present; if training stage done but tmp missing and eval incomplete,
that arm retrains deterministically)."""
import gc, hashlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN, STEPS, EVERY
from adnl_phase0 import World
import mujoco

CK_IN = os.path.join(HERE, "checkpoint_s3_s2v3_20261219.npz")
CK_ADOPT = os.path.join(HERE, "checkpoint_g3v2_20261220.npz")
OUT = os.path.join(HERE, "g3v2_decay0_20261220.json")
GX = 0.5
CAP = 0.05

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
        out = {"experiment": "G3 v2 decay=0 frozen/sham003/self003/self001, gain x0.5, delta cap 0.05",
               "origin": "native from scratch, no external base", "neurons": 100000,
               "gain_x": GX, "train_eps": 60, "train_seed": 7000, "decay": 0.0,
               "delta_cap": CAP,
               "primary_endpoint": "pooled post mean final, NEW seeds 9999/10101, gain x0.5",
               "adoption_rule": "self adopted iff primary < frozen AND < sham003_d0 AND old3333 <= frozen_old3333+0.02",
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
        for s in (9999, 10101, 3333):
            stage(pre, f"pre{s}", lambda s=s: run(b, world, 20, s, gain=GAIN*GX, learn=False))
        f = pre["pre9999"]["finals"] + pre["pre10101"]["finals"]
        pre["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        pre["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
        del b; gc.collect(); dump()
    print("PRE", pre["primary_pooled_mean"], pre["primary_pooled_succ"], "/40", flush=True)

    arms = [("frozen", dict(lr=None)), ("sham003_d0", dict(lr=0.003, sham=True)),
            ("self003_d0", dict(lr=0.003)), ("self001_d0", dict(lr=0.001))]
    for name, kw in arms:
        res = out.setdefault(name, {})
        if "primary_pooled_mean" in res:
            print("skip arm", name, res["primary_pooled_mean"], flush=True)
            continue
        tmp = os.path.join(HERE, f"checkpoint_g3v2tmp_{name}_20261220.npz")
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
        for s in (9999, 10101, 3333):
            stage(res, f"post{s}", lambda b=b, s=s: run(b, world, 20, s,
                                                        gain=GAIN*GX, learn=False))
        stage(res, "blind9999", lambda b=b: run(b, world, 20, 9999, gain=GAIN*GX,
                                                learn=False, sensory=False))
        f = res["post9999"]["finals"] + res["post10101"]["finals"]
        res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
        dump(); print(name, "PRIMARY", res["primary_pooled_mean"],
                      res["primary_pooled_succ"], "/40", flush=True)
        del b; gc.collect()

    if "comparison" not in out:
        ctrl = min(out["frozen"]["primary_pooled_mean"],
                   out["sham003_d0"]["primary_pooled_mean"])
        cands = [n for n in ("self003_d0", "self001_d0")
                 if out[n]["primary_pooled_mean"] < ctrl
                 and out[n]["post3333"]["mean"] <= out["frozen"]["post3333"]["mean"] + 0.02]
        adopted = min(cands, key=lambda n: out[n]["primary_pooled_mean"]) if cands else None
        for name in ("self003_d0", "self001_d0"):
            p = os.path.join(HERE, f"checkpoint_g3v2tmp_{name}_20261220.npz")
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
               for n in ("frozen", "sham003_d0", "self003_d0", "self001_d0")},
            "succ": {n: out[n]["primary_pooled_succ"]
                     for n in ("frozen", "sham003_d0", "self003_d0", "self001_d0")},
            "old3333": {n: out[n]["post3333"]["mean"]
                        for n in ("frozen", "sham003_d0", "self003_d0", "self001_d0")},
            "blind9999": {n: out[n]["blind9999"]["mean"]
                          for n in ("frozen", "sham003_d0", "self003_d0", "self001_d0")},
            "adopted": adopted,
            "note": "single individual, descriptive; lower is better; no G3 claim"}
        dump()
    print("DONE", out["comparison"], flush=True)

if __name__ == "__main__":
    main()
