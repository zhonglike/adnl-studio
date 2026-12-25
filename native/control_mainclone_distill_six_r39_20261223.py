#!/usr/bin/env python3
"""Six-dose interleaved FM-distill clone retest (r39).

Main-chat clarification 2026-12-23 after r38 (12-dose: eval 0.3735 1/40,
reach 0.2853 1/20, retained 80.0% of r36, legacy current-FM 0.699544
+6.5% > gate 0.6898, gate False): may reduce one more step to about
6 dose on clone; still over gate -> pause distill, back to curiosity
mainline; no further reduction, gate unchanged.
Single variable here: dose 12 -> 6 distill eps (3 blocks x
(2 distill + 2 curiosity), preserving r38 block count / planner
re-prep cadence), lr unchanged 0.05, cap0.75, mod_drive0.1,
same seed51515 sequence prefix and paired curiosity rng as r37/r38.
Clone of round35 main state, main files read-only, main not advanced.
Baseline/gate identical to r36/r37/r38.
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

OUT = os.path.join(HERE, "control_mainclone_distill_six_r39_20261223.json")
CK = os.path.join(HERE, "main_checkpoint_a.npz")
BASE = {"legacy_probe": 0.656981, "eval61616_mean": 0.7382,
        "eval61616_succ": 0, "reach31337_mean": 0.6655,
        "reach31337_succ": 0, "common_probe_mean": 1.405104,
        "source": "r36 fresh-load baseline, same checkpoint sha c1a1d6ab"}
BLOCKS, PER = 3, 2  # 6 distill + 6 curiosity (half of r38 12)


def distill_episode(brain, prep, world, rng, learn, cap=0.75):
    mujoco.mj_resetData(world.model, world.data)
    ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
    target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
    world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
    world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
    mujoco.mj_forward(world.model, world.data)
    brain.reset_state()
    dmin = 9.9; torque = np.zeros(2); tick = 0; ds = []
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
    return final, dmin, float(np.mean(ds))


def arm(name, learn, world, objects):
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux()
    fm.fm.err_clip = 0.02
    cur.set_objects(objects)
    w0 = brain.W_mh.data.copy()
    rng_d = np.random.default_rng(51515)      # r36 sequence, first 25
    rng_c = np.random.default_rng(20261237)   # paired curiosity rng
    d_finals, d_mins, d_norms, c_eps = [], [], [], []
    visits_before = cur.visits.tolist()
    for blk in range(BLOCKS):
        prep = E.prep_fm(fm)
        for _ in range(PER):
            f, mn, dn = distill_episode(brain, prep, world, rng_d, learn)
            d_finals.append(f); d_mins.append(mn); d_norms.append(dn)
        for _ in range(PER):
            obj = cur.choose(mode="curiosity")
            st = E.explore_episode(brain, world, fm, cur, obj,
                                   objects[obj], rng_c, mode="curiosity")
            cur.observe_episode(obj, st["mean_pred_err"])
            st.pop("tip_cells", None); st.pop("joint_cells", None)
            c_eps.append(st)
        print(name, "block", blk + 1, "/", BLOCKS,
              "distill_mean_final", round(float(np.mean(d_finals)), 4),
              "cur_err_mean",
              round(float(np.mean([e["mean_pred_err"] for e in c_eps])), 4),
              flush=True)
    _, fm_base = M.load_aux()
    fm_base.fm.err_clip = 0.02
    res = {"learn": learn, "distill_episodes": BLOCKS * PER,
           "curiosity_episodes": BLOCKS * PER, "teacher_dose": 0,
           "distill_train_mean_final": round(float(np.mean(d_finals)), 4),
           "distill_train_succ": int(sum(f < 0.08 for f in d_finals)),
           "distill_train_mean_min_dist": round(float(np.mean(d_mins)), 4),
           "mean_plan_delta_norm": round(float(np.mean(d_norms)), 4),
           "dW_mh_l2": round(float(np.linalg.norm(brain.W_mh.data - w0)), 4),
           "curiosity_objects": [e["obj"] for e in c_eps],
           "curiosity_pred_err_mean": round(
               float(np.mean([e["mean_pred_err"] for e in c_eps])), 6),
           "curiosity_min_dist_mean": round(
               float(np.mean([e["min_dist"] for e in c_eps])), 4),
           "visits_before": visits_before,
           "visits_after": cur.visits.tolist(),
           "novelty_after": [round(float(x), 4) for x in cur.novelty()],
           "legacy_probe_after_current_fm": E.probe(brain, world, fm, objects),
           "legacy_probe_after_baseline_fm": E.probe(
               brain, world, fm_base, objects),
           "eval61616_brain_alone": E.eval_brain_alone(brain, world),
           "byproduct_reach_31337": run(brain, world, 20, 31337,
                                        gain=E.GAIN_EFF, learn=False),
           "common_probe_after": E.common_probe(fm),
           "fm_diagnostics": fm.diagnostics()}
    print("ARM", name, "legacy_cur", res["legacy_probe_after_current_fm"],
          "legacy_base", res["legacy_probe_after_baseline_fm"],
          "eval", res["eval61616_brain_alone"]["mean"],
          res["eval61616_brain_alone"]["succ"], "/40 reach",
          res["byproduct_reach_31337"]["mean"],
          res["byproduct_reach_31337"]["succ"], "/20 common",
          res["common_probe_after"]["mean"], "dW", res["dW_mh_l2"],
          flush=True)
    del brain; gc.collect()
    return res


def main():
    t0 = time.time()
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {}
    if os.environ.get("RESUME") == "1" and os.path.exists(OUT):
        out = json.load(open(OUT))
        print("RESUME keys", sorted(out.keys()), flush=True)
    out.setdefault("experiment",
                   "main-clone six-dose interleaved FM distill r39 "
                   "(main-chat clarification 2026-12-23: one more reduction to ~6 dose, gate unchanged, no further reduction; dose 12->6, lr unchanged); clone of round35 main "
                   "state, main not advanced, teacher 0")
    out.setdefault("predeclared_gate",
                   "distill6 eval61616 < baseline 0.7382 AND reach31337 "
                   "< baseline 0.6655 AND legacy(current FM) <= "
                   "baseline legacy 0.656981*1.05")
    out.setdefault("baseline_r36", BASE)
    def dump():
        with open(OUT, "w") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    dump()
    for name, learn in (("distill6_interleave", True),
                        ("exposure6_interleave", False)):
        if name not in out:
            out[name] = arm(name, learn, world, objects)
            dump()
    d = out["distill6_interleave"]
    out["gate"] = {
        "eval_improves": bool(d["eval61616_brain_alone"]["mean"]
                              < BASE["eval61616_mean"]),
        "reach_improves": bool(d["byproduct_reach_31337"]["mean"]
                               < BASE["reach31337_mean"]),
        "legacy_not_degrade_5pct": bool(
            d["legacy_probe_after_current_fm"] <= BASE["legacy_probe"] * 1.05),
    }
    out["gate"]["pass"] = bool(all(out["gate"].values()))
    out["retained_eval_improvement_vs_r38_12dose"] = round((BASE["eval61616_mean"] - d["eval61616_brain_alone"]["mean"]) / (BASE["eval61616_mean"] - 0.3735), 4)
    out["retained_eval_improvement_vs_r37_25dose"] = round((BASE["eval61616_mean"] - d["eval61616_brain_alone"]["mean"]) / (BASE["eval61616_mean"] - 0.3579), 4)
    out["retained_eval_improvement_vs_r36_120dose"] = round(
        (BASE["eval61616_mean"] - d["eval61616_brain_alone"]["mean"])
        / (BASE["eval61616_mean"] - 0.2822), 4)
    out["wall_s"] = round(time.time() - t0, 1)
    dump()
    print("GATE", out["gate"], "retained",
          out["retained_eval_improvement_vs_r36_120dose"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
