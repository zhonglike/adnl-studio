#!/usr/bin/env python3
"""S4b: corrected replay after S4 root-cause (2026-12-20).

S4 first run: replay 0.3082 / sham 0.3352 / none 0.1041 (seeds 5555/6666).
Root cause measured: replay_consolidate called learn_teacher with default
decay=0.001 per call; 1400 patterns x 6 steps = 8400 calls wiped W_mh
(std 0.0377 -> 0.0068, absmean 0.0303 -> 0.0050).
Fix here (exploratory, seeds 5555/6666 already seen in S4 -- confirmation
needs new seeds): decay=0.0, lr=0.001 (was 0.005), same episodic traces
(episodic_s4_20261220.npz), same fork checkpoint_s3_s2v3, same sham
permutation seed 42. Arms: replay_fixed, sham_fixed. Compared against S4
none/pre 0.1041 (17/40) on identical seeds/fork (deterministic reuse).
Replay checkpoint saved before post evals; retained only if not degraded
vs none, else deleted and noted in STATUS."""
import gc, hashlib, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from adnl_phase0 import World

CK_IN = os.path.join(HERE, "checkpoint_s3_s2v3_20261219.npz")
CK_OUT = os.path.join(HERE, "checkpoint_s4b_replay_20261220.npz")
OUT = os.path.join(HERE, "s4b_replay_fixed_20261220.json")
GX = 0.5

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    world = World(); t0 = time.time()
    z = np.load(os.path.join(HERE, "episodic_s4_20261220.npz"))
    vals, motors, rewards = z["vals8"], z["motor"], z["reward"]
    out = {"experiment": "S4b corrected replay decay0 lr0.001 vs sham_fixed",
           "origin": "native from scratch, no external base",
           "exploratory": "seeds 5555/6666 seen in S4; confirmation needs new seeds",
           "s4_reference": {"pre_none_mean": 0.1041, "succ": 17,
                            "replay_broken_mean": 0.3082, "sham_broken_mean": 0.3352},
           "input_checkpoint": os.path.basename(CK_IN), "input_sha256": sha(CK_IN)}
    def dump():
        out["wall_s"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    perm = np.random.default_rng(42).permutation(len(vals))
    for name in ("replay_fixed", "sham_fixed"):
        res = {}; out[name] = res
        b = NativeBrain.load_full(CK_IN)
        w0 = float(b.W_mh.data.std())
        sens = [b.encode(v) for v in vals]
        mot = motors if name == "replay_fixed" else motors[perm]
        n = b.replay_consolidate(sens, list(mot), list(rewards), lr=0.001, decay=0.0)
        del sens
        res["replayed_patterns"] = int(n)
        res["W_mh_std_before"] = round(w0, 5)
        res["W_mh_std_after"] = round(float(b.W_mh.data.std()), 5)
        res["tick_after"] = int(b.tick); dump()
        print(name, "replayed", n, "W_mh_std", res["W_mh_std_before"],
              "->", res["W_mh_std_after"], "wall", round(time.time()-t0, 1), flush=True)
        if name == "replay_fixed":
            b.save_full(CK_OUT)
            res["saved_checkpoint"] = os.path.basename(CK_OUT)
            res["saved_mb"] = round(os.path.getsize(CK_OUT) / 1e6, 1)
            res["saved_sha256"] = sha(CK_OUT); dump()
        for label, seed in (("post5555", 5555), ("post6666", 6666)):
            res[label] = run(b, world, 20, seed, gain=GAIN*GX, learn=False); dump()
            print(name, label, {k: v for k, v in res[label].items() if k != "finals"},
                  "wall", out["wall_s"], flush=True)
        f = res["post5555"]["finals"] + res["post6666"]["finals"]
        res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
        res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
        dump(); print(name, "PRIMARY", res["primary_pooled_mean"],
                      res["primary_pooled_succ"], "/40", flush=True)
        del b; gc.collect()
    out["comparison"] = {
        "none_mean_s4": 0.1041,
        "replay_fixed_mean": out["replay_fixed"]["primary_pooled_mean"],
        "sham_fixed_mean": out["sham_fixed"]["primary_pooled_mean"],
        "replay_fixed_minus_none": round(out["replay_fixed"]["primary_pooled_mean"] - 0.1041, 4),
        "replay_fixed_minus_sham": round(out["replay_fixed"]["primary_pooled_mean"]
                                         - out["sham_fixed"]["primary_pooled_mean"], 4),
        "note": "exploratory fix check on seen seeds; no G4 claim"}
    dump(); print("DONE", out["comparison"], out["wall_s"], flush=True)

if __name__ == "__main__":
    main()
