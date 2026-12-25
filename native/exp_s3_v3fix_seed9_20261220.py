#!/usr/bin/env python3
"""S3 after anti-saturation S1/S2 v3, seed9 (2026-12-20).
F1 arm: load checkpoint_s2v3fix_seed9_20261220.npz (saved BEFORE
post20202 eval in phase2, tick 24500).
F3 arm: deterministic rerun fresh seed9 -> pre17171 -> S1/S2/ctrl
F3_trust (same seeds 700/800/900), stage stats checked against
s1s2_v3_phase2_20261220.json; no post20202 exposure (matches F1
checkpoint point).
Both then identical S3 as repl_seed9 B_direct: gain x0.5,
alpha [0.3,0.15,0.05,0]x30ep seeds 1000-1003, wide, teacher scaled,
lr 0.05/0.03, decay 0.0002.
Primary (pre-declared): pooled post mean final on 18181/19191 gain
x0.5 (reserved, not used in phase2 arm selection). Reference
B_direct_seed9 = 0.1505m 11/40, A_history_old = 0.1539m 11/40.
Winner by primary pooled mean (final-distance-inclusive selection,
not confirmation) checkpoint kept; loser temp deleted.
Native from scratch, no external base. Resumable per arm."""
import gc, hashlib, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from exp_s1s2_v3_20261220 import babble_v3, ARMS
from adnl_phase0 import World

OUT = os.path.join(HERE, "s3_v3fix_seed9_20261220.json")
KEEP = os.path.join(HERE, "checkpoint_s3_v3fix_seed9_20261220.npz")
GX = 0.5

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def main():
    world = World(); t0 = time.time()
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    phase2 = json.load(open(os.path.join(HERE, "s1s2_v3_phase2_20261220.json")))
    out.update({"experiment": "S3 after S1/S2 v3 anti-saturation, seed9 F1 vs F3 vs B_direct",
                "origin": "native from scratch, no external base", "neurons": 100000,
                "init_seed": 9, "gain_x": GX,
                "primary_endpoint": "pooled post mean final, seeds 18181/19191, gain x0.5 (reserved)",
                "references": {"B_direct_seed9": {"primary_mean": 0.1505, "succ": "11/40"},
                               "A_history_old_seed9": {"primary_mean": 0.1539, "succ": "11/40"},
                               "phase2_post20202": {a: phase2[a]["post20202_gain0.5"] for a in ("F1_devcap", "F3_trust")}}})
    def dump():
        out["wall_s_last_run"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    def s3_and_eval(name, brain, res):
        def stage(label, fn):
            res[label] = fn(); dump()
            print(name, label, {k: v for k, v in res[label].items() if k != "finals"},
                  "wall", out["wall_s_last_run"], flush=True)
        for i, a in enumerate([0.3, 0.15, 0.05, 0.0]):
            stage(f"s3_{i}_a{a}", lambda a=a, i=i: run(
                brain, world, 30, 1000 + i, "guide", alpha=a, gain=GAIN*GX,
                wide=True, teacher_mode="scaled",
                lr_teacher=0.05 if a > 0 else 0.03, decay_t=0.0002))
        tmp = os.path.join(HERE, f"_tmp_s3v3_{name}.npz"); brain.save_full(tmp)
        res["tick_after_s3"] = int(brain.tick); res["tmp_sha256"] = sha(tmp); dump()
        stage("post18181_gain0.5", lambda: run(brain, world, 20, 18181, gain=GAIN*GX, learn=False))
        stage("post19191_gain0.5", lambda: run(brain, world, 20, 19191, gain=GAIN*GX, learn=False))
        stage("blind18181_gain0.5", lambda: run(brain, world, 20, 18181, gain=GAIN*GX,
                                                learn=False, sensory=False))
        f = res["post18181_gain0.5"]["finals"] + res["post19191_gain0.5"]["finals"]
        res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f)); res["primary_n"] = len(f)
        res["vs_B_direct"] = round(res["primary_pooled_mean"] - 0.1505, 4)
        dump(); print(name, "PRIMARY", res["primary_pooled_mean"],
                      res["primary_pooled_succ"], "/40 vsB", res["vs_B_direct"], flush=True)

    if "F1_devcap" not in out or "primary_pooled_mean" not in out.get("F1_devcap", {}):
        brain = NativeBrain.load_full(os.path.join(HERE, "checkpoint_s2v3fix_seed9_20261220.npz"))
        res = {"start": "checkpoint_s2v3fix_seed9_20261220.npz", "tick_start": int(brain.tick)}
        out["F1_devcap"] = res; dump()
        s3_and_eval("F1_devcap", brain, res); del brain; gc.collect()
    else:
        print("skip F1", flush=True)

    if "F3_trust" not in out or "primary_pooled_mean" not in out.get("F3_trust", {}):
        cfg = ARMS["F3_trust"]; brain = NativeBrain(seed=9); res = {}; out["F3_trust"] = res
        def stage(label, fn):
            res[label] = fn(); dump()
            print("F3_trust", label, {k: v for k, v in res[label].items() if k != "finals"},
                  "wall", out["wall_s_last_run"], flush=True)
        stage("pre17171_gain0.5", lambda: run(brain, world, 20, 17171, gain=GAIN*GX, learn=False))
        stage("s1_babble40", lambda: babble_v3(brain, world, 40, 700, **cfg))
        stage("s2_curiosity40", lambda: babble_v3(brain, world, 40, 800, curiosity=True, **cfg))
        stage("s2_ctrl40", lambda: babble_v3(brain, world, 40, 900, curiosity=True, **cfg))
        ref = phase2["F3_trust"]
        res["rerun_check_vs_phase2"] = {
            k: {"rerun": res[k]["mean_min_dist"], "phase2": ref[k]["mean_min_dist"],
                "match": res[k]["mean_min_dist"] == ref[k]["mean_min_dist"]}
            for k in ("s1_babble40", "s2_curiosity40", "s2_ctrl40")}
        res["tick_start_s3"] = int(brain.tick); dump()
        print("F3 rerun check", res["rerun_check_vs_phase2"], flush=True)
        s3_and_eval("F3_trust", brain, res); del brain; gc.collect()
    else:
        print("skip F3", flush=True)

    arms = [a for a in ("F1_devcap", "F3_trust") if "primary_pooled_mean" in out.get(a, {})]
    if len(arms) == 2 and "winner" not in out:
        winner = min(arms, key=lambda a: out[a]["primary_pooled_mean"])
        out["winner"] = winner
        out["winner_basis"] = "primary pooled mean final 18181/19191 (selection, not confirmation)"
        out["comparison"] = {a: {"primary_mean": out[a]["primary_pooled_mean"],
                                 "succ": out[a]["primary_pooled_succ"],
                                 "vs_B_direct_0.1505": out[a]["vs_B_direct"]} for a in arms}
        src = os.path.join(HERE, f"_tmp_s3v3_{winner}.npz")
        if os.path.exists(src):
            shutil.move(src, KEEP)
            out["kept_checkpoint"] = os.path.basename(KEEP)
            out["kept_mb"] = round(os.path.getsize(KEEP) / 1e6, 1)
            out["kept_sha256"] = sha(KEEP)
            # load check
            b = NativeBrain.load_full(KEEP); out["kept_tick"] = int(b.tick); del b
        for a in arms:
            p = os.path.join(HERE, f"_tmp_s3v3_{a}.npz")
            if os.path.exists(p): os.remove(p)
        dump()
    print("DONE", out.get("comparison"), out["wall_s_last_run"], flush=True)

if __name__ == "__main__":
    main()
