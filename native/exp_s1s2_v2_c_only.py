#!/usr/bin/env python3
"""Complete arm C_v2 of exp_s1s2_v2_20261219 after VM restart killed the
3-arm process during C post_s1 eval (A/B complete, C s1 in JSON).
Fresh seed7, identical protocol; s1 numbers must reproduce the killed
run's C s1 (determinism check). Merges into s1s2_v2_20261219.json,
checkpoints after each stage."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from exp_s1s2_v2_20261219 import babble, GAIN_X, OUT
from adnl_phase0 import World

def main():
    world = World(); t0 = time.time()
    out = json.load(open(OUT))
    prev_s1 = out.get("C_v2", {}).get("s1")
    brain = NativeBrain(seed=7); res = {}
    ck = os.path.join(HERE, "checkpoint_s1s2v2_20261219.npz")
    for name, fn in [
        ("s1", lambda: babble(brain, world, 40, 700, "C_v2")),
        ("post_s1_777", lambda: run(brain, world, 20, 777, gain=GAIN*GAIN_X, learn=False)),
        ("s2", lambda: babble(brain, world, 40, 800, "C_v2", curiosity=True)),
        ("post_s2_777", lambda: run(brain, world, 20, 777, gain=GAIN*GAIN_X, learn=False)),
        ("post_s2_blind777", lambda: run(brain, world, 20, 777, gain=GAIN*GAIN_X,
                                         learn=False, sensory=False)),
    ]:
        res[name] = fn()
        print("C_v2", name, {k: v for k, v in res[name].items() if k != "finals"},
              "wall", round(time.time() - t0, 1), flush=True)
        if name == "s1" and prev_s1:
            keys = ["mean_final", "mean_min_dist", "joint_coverage_cells_of_64",
                    "motor_inst_std_across_groups", "dW_mh_l2"]
            res["s1_reproduces_killed_run"] = all(res["s1"][k] == prev_s1[k] for k in keys)
            print("s1 reproduces killed run:", res["s1_reproduces_killed_run"], flush=True)
        brain.save_full(ck)
        out["C_v2"] = res
        out["checkpoint_C"] = "checkpoint_s1s2v2_20261219.npz"
        out["checkpoint_C_mb"] = round(os.path.getsize(ck) / 1e6, 1)
        out["checkpoint_C_tick"] = int(brain.tick)
        out["note"] = ("3-arm process killed by VM restart during C post_s1; "
                       "C rerun alone fresh seed7 identical protocol")
        json.dump(out, open(OUT, "w"), indent=1)
    print("DONE", round(time.time() - t0, 1), flush=True)

if __name__ == "__main__":
    main()
