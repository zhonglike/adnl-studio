#!/usr/bin/env python3
"""Clone validation before enabling FM distillation on main individual.

Main-chat decision 2026-12-22: agree to add FM distillation segment, first
clone main individual's current state and verify (reach stops declining /
improves AND memory probe does not degrade), only then enable on main.

Clone = main_checkpoint_a.npz (round35, cum 762 eps) + FM from
main_individual_aux.npz. Main files are read-only here; nothing is saved
back to main checkpoint/aux/state (sha verified outside).

Protocol = v22 distill exactly: cap0.75, 120 paired train eps seed51515,
mod_drive=0.1 during distill, planner removed at eval61616 (40 eps),
byproduct reach31337 (20 eps). Arms: baseline (fresh loads), distill_plan
(learn), exposure_no_learn (same planner torque, no learn).
Memory probe: legacy probe (obj0/2/4, rng4242, FM frozen) fresh-load
baseline vs post-arm (measured first post-arm); common fixed-pair probe
(1044 pairs) on frozen FM (FM never updates in distill, so identical by
construction -- recorded, not counted as evidence).
PREDECLARED GATE for enabling on main: plan eval61616 mean < baseline
eval AND plan reach31337 mean < baseline reach AND plan legacy probe
<= baseline legacy * 1.05. Exposure reported for attribution.
Incremental dump; RESUME=1 skips completed cells.
"""
import gc, json, math, os, sys, time
os.environ.setdefault("SEED", "34")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import mujoco
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from exp_round2_20261219 import run, STEPS, EVERY
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_mainclone_distill_r36_20261222.json")
CK = os.path.join(HERE, "main_checkpoint_a.npz")


def distill_clone(name, fm, world, objects, learn, episodes=120,
                  seed=51515, cap=0.75):
    brain = NativeBrain.load_full(CK)
    prep = E.prep_fm(fm)
    w0 = brain.W_mh.data.copy()
    rng = np.random.default_rng(seed)
    finals, mins, ds, succ = [], [], [], 0
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        brain.reset_state()
        dmin = 9.9; torque = np.zeros(2); tick = 0
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy()
                err = target - tip
                dmin = min(dmin, float(np.linalg.norm(err)))
                q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                vals = [err[0] / 0.5, err[1] / 0.5, q[0] / 2.6, q[1] / 2.6,
                        qv[0] / 3, qv[1] / 3, target[0] / 0.6, target[1] / 0.6]
                brain.step(brain.encode(vals), mod_drive=0.1)
                own = brain.torque(gain=E.GAIN_EFF) - qv * E.DAMP
                d, g, corner = E.plan_delta_v12(
                    prep, vals, np.asarray(brain.motor_rate, float),
                    E.GAIN_EFF, cap)
                ds.append(float(np.linalg.norm(d)))
                torque = own + d
                if learn and tick % 5 == 0:
                    sv = torque / (2 * E.GAIN_EFF)
                    teacher = np.clip([0.35 + sv[0], 0.35 - sv[0],
                                       0.35 + sv[1], 0.35 - sv[1]], 0, 1)
                    brain.learn_teacher(teacher, lr=0.05, decay=0.0)
                tick += 1
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
        final = float(np.linalg.norm(
            world.data.site_xpos[world.tip][:2] - target))
        finals.append(final); mins.append(dmin); succ += int(final < 0.08)
        if (ep + 1) % 30 == 0:
            print(name, "ep", ep + 1, "/", episodes, "mean_final_sofar",
                  round(float(np.mean(finals)), 4), flush=True)
    res = {"learn": learn, "train_episodes": episodes, "train_seed": seed,
           "cap_per_axis": cap, "mod_drive": 0.1,
           "train_mean_final": round(float(np.mean(finals)), 4),
           "train_succ": succ,
           "train_mean_min_dist": round(float(np.mean(mins)), 4),
           "mean_plan_delta_norm": round(float(np.mean(ds)), 4),
           "dW_mh_l2": round(float(np.linalg.norm(brain.W_mh.data - w0)), 4),
           "legacy_probe_after": E.probe(brain, world, fm, objects),
           "eval61616_brain_alone": E.eval_brain_alone(brain, world),
           "byproduct_reach_31337": run(brain, world, 20, 31337,
                                        gain=E.GAIN_EFF, learn=False)}
    print("CLONE", name, "train", res["train_mean_final"], succ,
          "legacy", res["legacy_probe_after"],
          "eval61616", res["eval61616_brain_alone"]["mean"],
          res["eval61616_brain_alone"]["succ"], "/40 reach",
          res["byproduct_reach_31337"]["mean"],
          res["byproduct_reach_31337"]["succ"], "/20 dW",
          res["dW_mh_l2"], flush=True)
    del brain; gc.collect()
    return res


def main():
    t0 = time.time()
    world = World()
    objects = M.objects_now()
    _, fm = M.load_aux()
    fm.fm.err_clip = 0.02
    out = {}
    if os.environ.get("RESUME") == "1" and os.path.exists(OUT):
        out = json.load(open(OUT))
        print("RESUME keys", sorted(out.keys()), flush=True)
    out.setdefault("experiment",
                   "main-clone FM distill validation r36 (main-chat "
                   "decision 2026-12-22); clone of round35 main state, "
                   "main not advanced")
    out.setdefault("predeclared_gate",
                   "plan eval61616 < baseline eval AND plan reach31337 "
                   "< baseline reach AND plan legacy probe <= baseline "
                   "legacy*1.05")
    def dump():
        with open(OUT, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    if "common_probe_frozen_fm" not in out:
        E.COMMON_PAIRS = E.gen_common_pairs(world)
        out["common_probe_frozen_fm"] = E.common_probe(fm)
        dump()
        print("COMMON frozen FM", out["common_probe_frozen_fm"]["mean"],
              flush=True)
    if "baseline" not in out:
        b = NativeBrain.load_full(CK)
        legacy = E.probe(b, world, fm, objects); del b; gc.collect()
        b = NativeBrain.load_full(CK)
        ev = E.eval_brain_alone(b, world); del b; gc.collect()
        b = NativeBrain.load_full(CK)
        reach = run(b, world, 20, 31337, gain=E.GAIN_EFF, learn=False)
        del b; gc.collect()
        out["baseline"] = {"legacy_probe": legacy,
                           "eval61616_brain_alone": ev,
                           "byproduct_reach_31337": reach}
        dump()
        print("BASELINE legacy", legacy, "eval61616", ev["mean"],
              ev["succ"], "/40 reach", reach["mean"], reach["succ"],
              "/20", flush=True)
    for name, learn in (("distill_plan", True),
                        ("exposure_no_learn", False)):
        if name not in out:
            out[name] = distill_clone(name, fm, world, objects, learn)
            dump()
    base, plan = out["baseline"], out["distill_plan"]
    out["gate"] = {
        "eval_improves": bool(plan["eval61616_brain_alone"]["mean"]
                              < base["eval61616_brain_alone"]["mean"]),
        "reach_improves": bool(plan["byproduct_reach_31337"]["mean"]
                               < base["byproduct_reach_31337"]["mean"]),
        "legacy_not_degrade_5pct": bool(
            plan["legacy_probe_after"] <= base["legacy_probe"] * 1.05),
    }
    out["gate"]["pass"] = bool(all(out["gate"].values()))
    out["paired_plan_vs_baseline_eval"] = E.paired_stats(
        plan["eval61616_brain_alone"]["finals"],
        base["eval61616_brain_alone"]["finals"])
    if "exposure_no_learn" in out:
        out["paired_plan_vs_exposure_eval"] = E.paired_stats(
            plan["eval61616_brain_alone"]["finals"],
            out["exposure_no_learn"]["eval61616_brain_alone"]["finals"])
    out["wall_s"] = round(time.time() - t0, 1)
    dump()
    print("GATE", out["gate"], "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
