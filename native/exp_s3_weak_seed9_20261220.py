#!/usr/bin/env python3
"""Weak-dose S3 sample-efficiency, seed9 (2026-12-20).
Question: strong S3 (alpha .3/.15/.05/0 x30) saturated both arms at
~0.004-0.02m guided finals and erased history differences. Does F3
anti-saturation S1/S2 history show under weak S3 dose?
Arms (both fresh seed9, same pre17171 exposure, gain x0.5):
 A F3_history: pre17171 -> S1 40 (700) -> S2 40 (800) -> ctrl 40 (900)
   F3_trust cfg, rerun-checked vs s1s2_v3_phase2; then weak S3.
 B direct: pre17171 -> weak S3 only.
Weak S3: alpha [0.15,0.05,0] x15ep, seeds 1000/1001/1002, wide,
teacher scaled, lr .05/.03, decay .0002 (same as strong but dose).
Primary pre-declared: pooled post mean final, NEW seeds 21212/22222,
gain x0.5. Also blind21212. No checkpoint kept (deterministic rerun);
temp deleted. Native from scratch, no external base. Resumable per arm."""
import gc, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from exp_s1s2_v3_20261220 import babble_v3, ARMS
from adnl_phase0 import World

OUT = os.path.join(HERE, "s3_weak_seed9_20261220.json"); GX = 0.5

def main():
    world = World(); t0 = time.time()
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    phase2 = json.load(open(os.path.join(HERE, "s1s2_v3_phase2_20261220.json")))
    out.update({"experiment": "weak-dose S3: F3 history vs direct, seed9",
                "origin": "native from scratch, no external base", "neurons": 100000,
                "init_seed": 9, "gain_x": GX,
                "weak_s3": "alpha [0.15,0.05,0]x15ep seeds 1000-1002 wide scaled lr.05/.03 decay.0002",
                "primary_endpoint": "pooled post mean final, NEW seeds 21212/22222, gain x0.5",
                "strong_dose_reference": {"F3_primary_18181_19191": 0.1515,
                                          "B_direct_primary_18181_19191": 0.1505}})
    def dump():
        out["wall_s_last_run"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    def arm(name, history):
        if "primary_pooled_mean" in out.get(name, {}):
            print("skip", name, flush=True); return
        brain = NativeBrain(seed=9); res = {}; out[name] = res
        def stage(label, fn):
            res[label] = fn(); dump()
            print(name, label, {k: v for k, v in res[label].items() if k != "finals"},
                  "wall", out["wall_s_last_run"], flush=True)
        stage("pre17171_gain0.5", lambda: run(brain, world, 20, 17171, gain=GAIN*GX, learn=False))
        if history:
            cfg = ARMS["F3_trust"]
            stage("s1_babble40", lambda: babble_v3(brain, world, 40, 700, **cfg))
            stage("s2_curiosity40", lambda: babble_v3(brain, world, 40, 800, curiosity=True, **cfg))
            stage("s2_ctrl40", lambda: babble_v3(brain, world, 40, 900, curiosity=True, **cfg))
            ref = phase2["F3_trust"]
            res["rerun_check_vs_phase2"] = {
                k: {"rerun": res[k]["mean_min_dist"], "phase2": ref[k]["mean_min_dist"],
                    "match": res[k]["mean_min_dist"] == ref[k]["mean_min_dist"]}
                for k in ("s1_babble40", "s2_curiosity40", "s2_ctrl40")}
            dump(); print(name, "rerun", res["rerun_check_vs_phase2"], flush=True)
        for i, a in enumerate([0.15, 0.05, 0.0]):
            stage(f"s3weak_{i}_a{a}", lambda a=a, i=i: run(
                brain, world, 15, 1000 + i, "guide", alpha=a, gain=GAIN*GX,
                wide=True, teacher_mode="scaled",
                lr_teacher=0.05 if a > 0 else 0.03, decay_t=0.0002))
        res["tick_after_s3"] = int(brain.tick); dump()
        stage("post21212_gain0.5", lambda: run(brain, world, 20, 21212, gain=GAIN*GX, learn=False))
        stage("post22222_gain0.5", lambda: run(brain, world, 20, 22222, gain=GAIN*GX, learn=False))
        stage("blind21212_gain0.5", lambda: run(brain, world, 20, 21212, gain=GAIN*GX,
                                                learn=False, sensory=False))
        f = res["post21212_gain0.5"]["finals"] + res["post22222_gain0.5"]["finals"]
        res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f)); res["primary_n"] = len(f)
        dump(); print(name, "PRIMARY", res["primary_pooled_mean"],
                      res["primary_pooled_succ"], "/40", flush=True)
        del brain; gc.collect()
    arm("A_F3_history_weak", True)
    arm("B_direct_weak", False)
    a, b = out["A_F3_history_weak"], out["B_direct_weak"]
    if "primary_pooled_mean" in a and "primary_pooled_mean" in b:
        out["comparison"] = {
            "A_primary": a["primary_pooled_mean"], "A_succ": a["primary_pooled_succ"],
            "B_primary": b["primary_pooled_mean"], "B_succ": b["primary_pooled_succ"],
            "A_minus_B": round(a["primary_pooled_mean"] - b["primary_pooled_mean"], 4),
            "note": "single init seed, descriptive only; no checkpoint kept (deterministic rerun)"}
        dump()
    print("DONE", out.get("comparison"), out["wall_s_last_run"], flush=True)

if __name__ == "__main__":
    main()
