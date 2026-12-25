#!/usr/bin/env python3
"""S3 imitation from S1/S2-v2+v3 history vs direct-imitation ablation
(2026-12-19 night, docs/native-model-v1.md S12 stage 3).

Arm A history: checkpoint_s2v3_20261219.npz (ctrl_v2 arm; seed7 lineage,
S1 babbling v2 + S2 curiosity v2 40ep + S2 ctrl continuation 40ep),
then S3 imitation at adapted gain x0.5 (GAIN*0.5=1.5).
Arm B direct: fresh NativeBrain(seed=7) (same init seed as A lineage),
no S1/S2, identical S3 protocol/gain. B is deterministic from seed,
so no checkpoint kept for B (storage discipline); A checkpoint saved
immediately after S3 training, before evals (evals mutate thr_m).

S3 protocol (both arms identical): alpha [0.3,0.15,0.05,0.0] x 30ep,
train seeds 1000-1003, wide target domain, teacher scaled
s=guide/(2*gain), lr_teacher 0.05 (0.03 at alpha0), decay 0.0002.
Note inherited run() protocol: guide mode uses mod_drive=0.25 and
teacher learning continues at alpha=0 stage; eval auto mode mod_drive=0,
learn=False. Guide-stage finals are NOT autonomous performance.

Primary endpoint (pre-declared here): pooled post mean final distance
on NEW eval seeds 3333/4444 at gain x0.5 (1111/2222 were used to select
checkpoint_s2v3, so they are not primary). Secondary: success <0.08,
mean_min_dist, blind3333, still3333. Gain x1.0/x2.5 post3333 are
diagnostic only (same seed as primary; tuning-suspect, no adoption
without new-seed validation). Single individual/seed: descriptive only,
no G1 claim. Native from scratch, no external base. No episodic buffer
was carried with checkpoint_s2v3, so no replay/S4 in this round."""
import gc, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from adnl_phase0 import World

CK_IN = os.path.join(HERE, "checkpoint_s2v3_20261219.npz")
CK_OUT = os.path.join(HERE, "checkpoint_s3_s2v3_20261219.npz")
OUT = os.path.join(HERE, "s3_from_s2v3_20261219.json")
GX = 0.5

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    world = World(); t0 = time.time()
    out = {"experiment": "S3 from s2v3 history vs direct S3 ablation, gain x0.5",
           "origin": "native from scratch, no external base", "neurons": 100000,
           "gain_x": GX, "gain": GAIN * GX,
           "primary_endpoint": "pooled post mean final, seeds 3333/4444, gain x0.5",
           "input_checkpoint": "checkpoint_s2v3_20261219.npz",
           "input_sha256": sha(CK_IN)}
    def dump():
        out["wall_s"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    def arm(name, brain, save=None):
        res = {}; out[name] = res
        def stage(label, fn):
            res[label] = fn(); dump()
            print(name, label, {k: v for k, v in res[label].items() if k != "finals"},
                  "wall", out["wall_s"], flush=True)
        stage("pre3333_gain0.5", lambda: run(brain, world, 20, 3333, gain=GAIN*GX, learn=False))
        for i, a in enumerate([0.3, 0.15, 0.05, 0.0]):
            stage(f"s3_{i}_a{a}", lambda a=a, i=i: run(
                brain, world, 30, 1000 + i, "guide", alpha=a, gain=GAIN*GX,
                wide=True, teacher_mode="scaled",
                lr_teacher=0.05 if a > 0 else 0.03, decay_t=0.0002))
        res["tick_after_s3"] = int(brain.tick)
        if save:
            brain.save_full(save)
            res["saved_checkpoint"] = os.path.basename(save)
            res["saved_mb"] = round(os.path.getsize(save) / 1e6, 1)
            res["saved_sha256"] = sha(save); dump()
            print(name, "saved", res["saved_checkpoint"], res["saved_mb"],
                  res["saved_sha256"][:12], flush=True)
        stage("post3333_gain0.5", lambda: run(brain, world, 20, 3333, gain=GAIN*GX, learn=False))
        stage("post4444_gain0.5", lambda: run(brain, world, 20, 4444, gain=GAIN*GX, learn=False))
        stage("blind3333_gain0.5", lambda: run(brain, world, 20, 3333, gain=GAIN*GX,
                                               learn=False, sensory=False))
        if name == "A_history":
            stage("still3333_gain0", lambda: run(brain, world, 20, 3333, gain=0.0, learn=False))
        stage("post3333_gain1.0_diag", lambda: run(brain, world, 20, 3333, gain=GAIN*1.0, learn=False))
        stage("post3333_gain2.5_diag", lambda: run(brain, world, 20, 3333, gain=GAIN*2.5, learn=False))
        f = res["post3333_gain0.5"]["finals"] + res["post4444_gain0.5"]["finals"]
        res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f)); res["primary_n"] = len(f)
        dump(); print(name, "PRIMARY", res["primary_pooled_mean"],
                      res["primary_pooled_succ"], "/", len(f), flush=True)
        return res
    b = NativeBrain.load_full(CK_IN)
    out["A_input_tick"] = int(b.tick); dump()
    arm("A_history", b, save=CK_OUT); del b; gc.collect()
    b = NativeBrain(seed=7)
    arm("B_direct", b, save=None); del b; gc.collect()
    out["comparison"] = {
        "A_primary_mean": out["A_history"]["primary_pooled_mean"],
        "B_primary_mean": out["B_direct"]["primary_pooled_mean"],
        "A_minus_B_mean": round(out["A_history"]["primary_pooled_mean"]
                                - out["B_direct"]["primary_pooled_mean"], 4),
        "A_succ": out["A_history"]["primary_pooled_succ"],
        "B_succ": out["B_direct"]["primary_pooled_succ"],
        "note": "single seed/individual, descriptive; negative A-B favours history"}
    dump(); print("DONE", out["comparison"], out["wall_s"], flush=True)

if __name__ == "__main__":
    main()
