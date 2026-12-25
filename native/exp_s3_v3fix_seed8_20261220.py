#!/usr/bin/env python3
"""S3 after anti-saturation S1/S2 v3 F3 history, seed8 (2026-12-20).
Next step pre-declared in STATUS after seed9 weak-dose null: seed8 old
history showed A-B=-0.0119m (repl_seed8); test whether F3 anti-saturation
history amplifies it under strong-dose S3.
Protocol matched to repl_seed8 A/B: fresh NativeBrain(seed=8) ->
pre14141 eval exposure -> S1 babble_v3 F3 40ep seed700 -> S2 curiosity
F3 40ep seed800 -> S2 ctrl F3 40ep seed900 (babble_v3 curiosity, as
seed9 F3 arm; declared difference vs old A ctrl which used s2_ctrl
gain x2.5) -> S3 alpha [0.3,0.15,0.05,0]x30ep seeds 1000-1003, wide,
teacher scaled, lr 0.05/0.03, decay 0.0002, gain x0.5.
S1 stage stats checked vs s1s2_v3_20261220.json F3_trust_seed8
(note: phase1 had no pre14141 exposure, so exact match not expected;
reported as descriptive check only).
Primary (pre-declared): pooled post mean final seeds 15151/16161 gain
x0.5, same as repl_seed8 (reused eval set, not used to select F3).
References: A_history_old 0.1286m 13/40, B_direct 0.1405m 10/40.
No checkpoint kept unless primary beats B_direct (then keep for
lineage, selection not confirmation); else temp deleted, deterministic
repro from seed8+script. Native from scratch, no external base."""
import gc, hashlib, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from exp_s1s2_v3_20261220 import babble_v3, ARMS
from adnl_phase0 import World

OUT = os.path.join(HERE, "s3_v3fix_seed8_20261220.json")
KEEP = os.path.join(HERE, "checkpoint_s3_v3fix_seed8_20261220.npz")
GX = 0.5

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

def main():
    world = World(); t0 = time.time()
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if "primary_pooled_mean" in out.get("F3_trust_seed8", {}):
        print("already done", out["F3_trust_seed8"]["primary_pooled_mean"], flush=True); return
    phase1 = json.load(open(os.path.join(HERE, "s1s2_v3_20261220.json")))
    out.update({"experiment": "S3 strong-dose after F3 anti-saturation S1/S2 history, seed8",
                "origin": "native from scratch, no external base", "neurons": 100000,
                "init_seed": 8, "gain_x": GX,
                "primary_endpoint": "pooled post mean final, seeds 15151/16161, gain x0.5 (same as repl_seed8)",
                "references": {"A_history_old_seed8": {"primary_mean": 0.1286, "succ": "13/40"},
                               "B_direct_seed8": {"primary_mean": 0.1405, "succ": "10/40"},
                               "seed9_F3_strong_primary_18181_19191": 0.1515,
                               "seed9_B_direct_primary_18181_19191": 0.1505}})
    def dump():
        out["wall_s_last_run"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    cfg = ARMS["F3_trust"]; brain = NativeBrain(seed=8); res = {}
    partial = out.get("F3_trust_seed8", {})
    if partial:
        out["recovery"] = {"run1_killed": "SIGTERM during s3_2 (VM restart, uptime 2min)",
                           "run1_partial_stages": {k: {kk: v.get(kk) for kk in
                               ("mean", "mean_final", "mean_min_dist") if kk in v}
                               for k, v in partial.items() if isinstance(v, dict)},
                           "run2": "deterministic rerun from scratch, stage stats to be checked vs run1"}
    out["F3_trust_seed8"] = res; dump()
    def stage(label, fn):
        res[label] = fn(); dump()
        print(label, {k: v for k, v in res[label].items() if k != "finals"},
              "wall", out["wall_s_last_run"], flush=True)
    stage("pre14141_gain0.5", lambda: run(brain, world, 20, 14141, gain=GAIN*GX, learn=False))
    stage("s1_babble40", lambda: babble_v3(brain, world, 40, 700, **cfg))
    ref = phase1["F3_trust_seed8"]
    res["s1_check_vs_phase1_no_pre_exposure"] = {
        k: {"this": res["s1_babble40"].get(k), "phase1": ref.get(k)}
        for k in ("mean_min_dist", "joint_coverage_cells_of_64",
                  "motor_inst_std_across_groups", "own_torque_abs_mean", "dW_mh_l2")}
    dump(); print("s1 check", res["s1_check_vs_phase1_no_pre_exposure"], flush=True)
    stage("s2_curiosity40", lambda: babble_v3(brain, world, 40, 800, curiosity=True, **cfg))
    stage("s2_ctrl40", lambda: babble_v3(brain, world, 40, 900, curiosity=True, **cfg))
    res["tick_start_s3"] = int(brain.tick); dump()
    for i, a in enumerate([0.3, 0.15, 0.05, 0.0]):
        stage(f"s3_{i}_a{a}", lambda a=a, i=i: run(
            brain, world, 30, 1000 + i, "guide", alpha=a, gain=GAIN*GX,
            wide=True, teacher_mode="scaled",
            lr_teacher=0.05 if a > 0 else 0.03, decay_t=0.0002))
    tmp = os.path.join(HERE, "_tmp_s3v3_seed8.npz"); brain.save_full(tmp)
    res["tick_after_s3"] = int(brain.tick); res["tmp_sha256"] = sha(tmp); dump()
    stage("post15151_gain0.5", lambda: run(brain, world, 20, 15151, gain=GAIN*GX, learn=False))
    stage("post16161_gain0.5", lambda: run(brain, world, 20, 16161, gain=GAIN*GX, learn=False))
    stage("blind15151_gain0.5", lambda: run(brain, world, 20, 15151, gain=GAIN*GX,
                                            learn=False, sensory=False))
    stage("still15151_gain0", lambda: run(brain, world, 20, 15151, gain=0.0, learn=False))
    f = res["post15151_gain0.5"]["finals"] + res["post16161_gain0.5"]["finals"]
    res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
    res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f)); res["primary_n"] = len(f)
    res["vs_B_direct_0.1405"] = round(res["primary_pooled_mean"] - 0.1405, 4)
    res["vs_A_history_old_0.1286"] = round(res["primary_pooled_mean"] - 0.1286, 4)
    dump()
    print("PRIMARY", res["primary_pooled_mean"], res["primary_pooled_succ"],
          "/40 vsB", res["vs_B_direct_0.1405"], "vsAold", res["vs_A_history_old_0.1286"], flush=True)
    if res["primary_pooled_mean"] < 0.1405:
        shutil.move(tmp, KEEP)
        out["kept_checkpoint"] = os.path.basename(KEEP)
        out["kept_mb"] = round(os.path.getsize(KEEP) / 1e6, 1)
        out["kept_sha256"] = sha(KEEP)
        b = NativeBrain.load_full(KEEP); out["kept_tick"] = int(b.tick); del b
        out["kept_basis"] = "primary beats B_direct seed8 (selection, not confirmation)"
    else:
        os.remove(tmp)
        out["kept_checkpoint"] = None
        out["kept_basis"] = "primary did not beat B_direct; temp deleted, deterministic repro"
    dump(); del brain; gc.collect()
    print("DONE", out["wall_s_last_run"], flush=True)

if __name__ == "__main__":
    main()
