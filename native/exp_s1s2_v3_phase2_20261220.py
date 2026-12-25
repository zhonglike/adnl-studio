#!/usr/bin/env python3
"""S1/S2 v3 phase2 (2026-12-20): F1 vs F3 full S1+S2+ctrl on seed9
(the init where history advantage vanished, A-B=+0.0034).
Phase1 (s1s2_v3_20261220.json, S1 only seed8/9): all arms passed the
pre-declared saturation gate; F1 simplest (dev_cap0.2: std~0.15,
torque~2.1, dW~21-22, cover28-30), F3 strongest exploration
(+thr_m0.008+delta_cap0.02, adaptive bias never triggered scale=1.0:
std~0.106, torque~1.44, dW~5, cover64/64 both seeds, min_dist better).
Phase2 per arm, fresh seed9, same training target seeds as repl_seed9:
 pre17171 eval (matches repl exposure) -> S1 40 seed700 -> S2 curiosity
 40 seed800 -> S2 ctrl 40 seed900 (all v3 knobs, gain x2.5) ->
 post20202 gain0.5 + blind20202 (NEW eval seed; 18181/19191 reserved
 for post-S3 primary, not used for arm selection).
S2 gate (descriptive): post mean_min_dist < blind mean_min_dist - 0.03
(visual pathway participates) and coverage does not collapse in S2b.
Keep winner checkpoint (by post20202 mean_min_dist, selection noted)
as checkpoint_s2v3fix_seed9_20261220.npz for next-round S3 vs existing
B_direct_seed9 (primary 18181/19191). Loser temp checkpoint deleted.
Native from scratch, no external base. Resumable per arm."""
import gc, json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from exp_s1s2_v3_20261220 import babble_v3, ARMS
from adnl_phase0 import World

OUT = os.path.join(HERE, "s1s2_v3_phase2_20261220.json")
KEEP = os.path.join(HERE, "checkpoint_s2v3fix_seed9_20261220.npz")

def main():
    world = World(); t0 = time.time()
    out = {}
    if os.path.exists(OUT):
        out = json.load(open(OUT))
    out.update({"experiment": "S1/S2 v3 phase2 F1 vs F3, fresh seed9, S1+S2+ctrl",
                "origin": "native from scratch, no external base", "neurons": 100000,
                "init_seed": 9, "eval_seed_new": 20202,
                "old_seed9_ref": {"s1_std": 0.4748, "s1_torque": 4.678, "s1_cover": 35,
                                  "s2_cover": 16, "s2_min": 0.2104, "s2ctrl_min": 0.2265}})
    def dump():
        out["wall_s_last_run"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    for arm in ("F1_devcap", "F3_trust"):
        if arm in out and "post20202_gain0.5" in out[arm]:
            print("skip", arm, flush=True); continue
        cfg = ARMS[arm]; brain = NativeBrain(seed=9); res = {}; out[arm] = res
        def stage(label, fn):
            res[label] = fn(); dump()
            print(arm, label, {k: v for k, v in res[label].items() if k != "finals"},
                  "wall", out["wall_s_last_run"], flush=True)
        stage("pre17171_gain0.5", lambda: run(brain, world, 20, 17171, gain=GAIN*0.5, learn=False))
        stage("s1_babble40", lambda: babble_v3(brain, world, 40, 700, **cfg))
        stage("s2_curiosity40", lambda: babble_v3(brain, world, 40, 800, curiosity=True, **cfg))
        stage("s2_ctrl40", lambda: babble_v3(brain, world, 40, 900, curiosity=True, **cfg))
        tmp = os.path.join(HERE, f"_tmp_v3_{arm}.npz"); brain.save_full(tmp)
        res["tick_after_s2"] = int(brain.tick); dump()
        stage("post20202_gain0.5", lambda: run(brain, world, 20, 20202, gain=GAIN*0.5, learn=False))
        stage("blind20202_gain0.5", lambda: run(brain, world, 20, 20202, gain=GAIN*0.5,
                                                learn=False, sensory=False))
        res["s2_gate"] = {
            "visual_min_gap": round(res["blind20202_gain0.5"]["mean_min_dist"]
                                    - res["post20202_gain0.5"]["mean_min_dist"], 4),
            "visual_ok": bool(res["post20202_gain0.5"]["mean_min_dist"]
                              < res["blind20202_gain0.5"]["mean_min_dist"] - 0.03),
            "cover_s2b": res["s2_ctrl40"]["joint_coverage_cells_of_64"]}
        dump(); del brain; gc.collect()
    arms = [a for a in ("F1_devcap", "F3_trust") if a in out and "post20202_gain0.5" in out[a]]
    if len(arms) == 2 and "winner" not in out:
        winner = min(arms, key=lambda a: out[a]["post20202_gain0.5"]["mean_min_dist"])
        out["winner"] = winner
        out["winner_basis"] = "post20202 mean_min_dist (selection, not confirmation)"
        src = os.path.join(HERE, f"_tmp_v3_{winner}.npz")
        if os.path.exists(src):
            shutil.move(src, KEEP)
            out["kept_checkpoint"] = os.path.basename(KEEP)
            out["kept_mb"] = round(os.path.getsize(KEEP) / 1e6, 1)
        for a in arms:
            p = os.path.join(HERE, f"_tmp_v3_{a}.npz")
            if os.path.exists(p):
                os.remove(p)
        dump()
    print("DONE winner", out.get("winner"), out["wall_s_last_run"], flush=True)

if __name__ == "__main__":
    main()
