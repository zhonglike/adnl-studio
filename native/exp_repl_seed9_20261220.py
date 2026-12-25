#!/usr/bin/env python3
"""Replication n=3: S1/S2 history vs direct S3, NEW init seed 9
(2026-12-20, docs/native-model-v1.md S12; seed7 result in
s3_from_s2v3_20261219.json: A 0.1073m 18/40 vs B 0.1462m 9/40).

Arm A history: fresh NativeBrain(seed=9) -> S1 babbling C_v2 40ep
(seed700) -> S2 curiosity C_v2 40ep (seed800) -> S2 ctrl continuation
40ep (seed900, gain x2.5, exact ctrl_v2 of exp_s2v3) -> S3 imitation.
Arm B direct: fresh NativeBrain(seed=9), no S1/S2, identical S3.
S3 (both): gain x0.5, alpha [0.3,0.15,0.05,0] x30ep, train seeds
1000-1003, wide, teacher scaled, lr 0.05/0.03, decay 0.0002.
Training target seeds identical to seed7 lineage; only init seed differs.
Declared difference vs seed7 pipeline: no intermediate eval exposures
(seed7 had post_s1/post_s2/pre1111 evals mutating thr_m homeostasis);
this is the clean training-only protocol for both arms.
Primary endpoint (pre-declared): pooled post mean final on NEW eval
seeds 18181/19191 at gain x0.5. Secondary: success<0.08, min_dist,
blind18181, still18181 (A only, same target set), pre17171 descriptive.
No checkpoint kept (deterministic from seed9+this script; storage
discipline). n=3 total after this, descriptive, no G1 claim.
Native from scratch, no external base. ARM env: A|B|both (resume aid).
"""
import gc, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from exp_s1s2_v2_20261219 import babble
from exp_s2v3_hold_20261219 import s2 as s2_ctrl
from adnl_phase0 import World

OUT = os.path.join(HERE, "repl_seed9_20261220.json")
GX = 0.5
INIT_SEED = 9

def main():
    world = World(); t0 = time.time()
    out = {}
    if os.path.exists(OUT):
        out = json.load(open(OUT))
    out.update({"experiment": "replication seed9: S1/S2 history vs direct S3",
                "origin": "native from scratch, no external base",
                "neurons": 100000, "init_seed": INIT_SEED, "gain_x": GX,
                "primary_endpoint": "pooled post mean final, seeds 18181/19191, gain x0.5",
                "seed8_reference": {"A_primary_mean": 0.1286, "A_succ": "13/40", "B_primary_mean": 0.1405, "B_succ": "10/40", "A_minus_B": -0.0119},
                "seed7_reference": {"A_primary_mean": 0.1073, "A_succ": "18/40",
                                     "B_primary_mean": 0.1462, "B_succ": "9/40",
                                     "note": "different eval seeds + intermediate eval exposures; directional comparison only"}})
    def dump():
        out["wall_s_last_run"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    def arm(name, history):
        brain = NativeBrain(seed=INIT_SEED); res = {}; out[name] = res
        def stage(label, fn):
            res[label] = fn(); dump()
            print(name, label, {k: v for k, v in res[label].items() if k != "finals"},
                  "wall", out["wall_s_last_run"], flush=True)
        stage("pre17171_gain0.5", lambda: run(brain, world, 20, 17171, gain=GAIN*GX, learn=False))
        if history:
            stage("s1_babble40", lambda: babble(brain, world, 40, 700, "C_v2"))
            stage("s2_curiosity40", lambda: babble(brain, world, 40, 800, "C_v2", curiosity=True))
            stage("s2_ctrl40", lambda: s2_ctrl(brain, world, 40, 900, gain_x=2.5))
        for i, a in enumerate([0.3, 0.15, 0.05, 0.0]):
            stage(f"s3_{i}_a{a}", lambda a=a, i=i: run(
                brain, world, 30, 1000 + i, "guide", alpha=a, gain=GAIN*GX,
                wide=True, teacher_mode="scaled",
                lr_teacher=0.05 if a > 0 else 0.03, decay_t=0.0002))
        res["tick_after_s3"] = int(brain.tick); dump()
        stage("post18181_gain0.5", lambda: run(brain, world, 20, 18181, gain=GAIN*GX, learn=False))
        stage("post19191_gain0.5", lambda: run(brain, world, 20, 19191, gain=GAIN*GX, learn=False))
        stage("blind18181_gain0.5", lambda: run(brain, world, 20, 18181, gain=GAIN*GX,
                                                learn=False, sensory=False))
        if history:
            stage("still18181_gain0", lambda: run(brain, world, 20, 18181, gain=0.0, learn=False))
        f = res["post18181_gain0.5"]["finals"] + res["post19191_gain0.5"]["finals"]
        res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f)); res["primary_n"] = len(f)
        dump(); print(name, "PRIMARY", res["primary_pooled_mean"],
                      res["primary_pooled_succ"], "/", len(f), flush=True)
        del brain; gc.collect()
    which = os.environ.get("ARM", "both")
    if which in ("A", "both"):
        arm("A_history_seed9", True)
    if which in ("B", "both"):
        arm("B_direct_seed9", False)
    if "A_history_seed9" in out and "B_direct_seed9" in out and \
       "primary_pooled_mean" in out["A_history_seed9"] and \
       "primary_pooled_mean" in out["B_direct_seed9"]:
        A, B = out["A_history_seed9"], out["B_direct_seed9"]
        out["comparison"] = {
            "A_primary_mean": A["primary_pooled_mean"], "B_primary_mean": B["primary_pooled_mean"],
            "A_minus_B_mean": round(A["primary_pooled_mean"] - B["primary_pooled_mean"], 4),
            "A_succ": A["primary_pooled_succ"], "B_succ": B["primary_pooled_succ"],
            "note": "n=3 individuals total (seed7+seed8+seed9), descriptive; negative A-B favours history; no G1 claim"}
        dump(); print("DONE", out["comparison"], out["wall_s_last_run"], flush=True)

if __name__ == "__main__":
    main()
