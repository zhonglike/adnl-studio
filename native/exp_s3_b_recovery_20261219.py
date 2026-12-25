#!/usr/bin/env python3
"""Recovery: runtime restart killed exp_s3_from_s2v3 during B_direct
post4444 eval. A_history complete + checkpoint saved; B brain was not
saved (by design, deterministic from seed7). Re-run B arm with identical
protocol, assert pre/S3/post3333 finals match the partial JSON exactly,
then complete remaining evals and merge. If mismatch, abort without
merging (report discrepancy)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from adnl_phase0 import World

OUT = os.path.join(HERE, "s3_from_s2v3_20261219.json")
GX = 0.5

def main():
    world = World(); t0 = time.time()
    out = json.load(open(OUT)); old = out["B_direct"]
    assert "primary_pooled_mean" not in old and "post3333_gain0.5" in old
    brain = NativeBrain(seed=7); res = {}
    def stage(label, fn):
        res[label] = fn()
        print("B_recovery", label, {k: v for k, v in res[label].items() if k != "finals"},
              "wall", round(time.time() - t0, 1), flush=True)
    stage("pre3333_gain0.5", lambda: run(brain, world, 20, 3333, gain=GAIN*GX, learn=False))
    for i, a in enumerate([0.3, 0.15, 0.05, 0.0]):
        stage(f"s3_{i}_a{a}", lambda a=a, i=i: run(
            brain, world, 30, 1000 + i, "guide", alpha=a, gain=GAIN*GX,
            wide=True, teacher_mode="scaled",
            lr_teacher=0.05 if a > 0 else 0.03, decay_t=0.0002))
    res["tick_after_s3"] = int(brain.tick)
    stage("post3333_gain0.5", lambda: run(brain, world, 20, 3333, gain=GAIN*GX, learn=False))
    for label in ["pre3333_gain0.5", "s3_0_a0.3", "s3_1_a0.15", "s3_2_a0.05",
                  "s3_3_a0.0", "post3333_gain0.5"]:
        if res[label]["finals"] != old[label]["finals"]:
            print("MISMATCH", label, res[label]["mean"], old[label]["mean"], flush=True)
            json.dump({"mismatch": label, "new": res[label], "old": old[label]},
                      open(os.path.join(HERE, "s3_b_recovery_mismatch.json"), "w"), indent=1)
            sys.exit(2)
    assert res["tick_after_s3"] == old["tick_after_s3"], (res["tick_after_s3"], old["tick_after_s3"])
    print("B_recovery determinism verified: finals identical through post3333", flush=True)
    stage("post4444_gain0.5", lambda: run(brain, world, 20, 4444, gain=GAIN*GX, learn=False))
    stage("blind3333_gain0.5", lambda: run(brain, world, 20, 3333, gain=GAIN*GX,
                                           learn=False, sensory=False))
    stage("post3333_gain1.0_diag", lambda: run(brain, world, 20, 3333, gain=GAIN*1.0, learn=False))
    stage("post3333_gain2.5_diag", lambda: run(brain, world, 20, 3333, gain=GAIN*2.5, learn=False))
    f = res["post3333_gain0.5"]["finals"] + res["post4444_gain0.5"]["finals"]
    res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
    res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f)); res["primary_n"] = len(f)
    out["B_direct"] = res
    out["recovery"] = {"reason": "runtime restart killed B post4444 eval",
                       "method": "deterministic seed7 rerun of B only",
                       "determinism_verified_through": "post3333_gain0.5 finals identical",
                       "recovery_wall_s": round(time.time() - t0, 1)}
    out["comparison"] = {
        "A_primary_mean": out["A_history"]["primary_pooled_mean"],
        "B_primary_mean": res["primary_pooled_mean"],
        "A_minus_B_mean": round(out["A_history"]["primary_pooled_mean"]
                                - res["primary_pooled_mean"], 4),
        "A_succ": out["A_history"]["primary_pooled_succ"],
        "B_succ": res["primary_pooled_succ"],
        "note": "single seed/individual, descriptive; negative A-B favours history"}
    out["wall_s_total_incl_recovery"] = round(out.get("wall_s", 0) + time.time() - t0, 1)
    json.dump(out, open(OUT, "w"), indent=1)
    print("DONE", out["comparison"], flush=True)

if __name__ == "__main__":
    main()
