"""ADNL control round r125 (overall): balanced-exposure obj0
protection / low-selected drift diagnosis, clone only.

Context: clone r120 then main r121-r124 (script 111-114, cum
2383, teacher 43). r124 selection obj1x13/obj0x5/obj3x1/obj2x1,
obj4/obj5 zero; common probe mean 1.314384->1.245797, obj0
2.154892->2.053108 (still far highest), obj3 -0.199423 (1 sel),
obj4 -0.121819 (0 sel), obj1 mean -0.021338 but median
1.615223->1.678076 (13 sel, mean/median diverge). r124 STATUS
predeclared r125 clone (main segment of 4 full, 80/20 split).
Questions: (1) does balanced exposure protect obj0 subitem vs
obj1-concentrated exposure (reproduce r120 direction)? (2) are
obj3/obj4 large falls under low/zero selection global FM-update
drift (all arms fall) or exposure-linked? (3) obj1 mean/median
divergence under high selection. Diagnose only; no mechanism
change (anti-concentration closure, replay 50%, err_clip=0.02,
distillation paused all stand).
Arms (clone main_checkpoint_b+aux after main script round 114,
20 eps/arm, teacher 0, paired rng 2026122725, SEED=34 common 1044):
 natural     status quo curiosity choice (FM learns, brain plastic)
 fixed_obj1  obj1 x20 fixed sequence (current concentration dose)
 balanced    0,1,2,3,4,5 rotation (counts 4,4,3,3,3,3)
Fixed arms append choice_log manually, observe_episode as usual;
curiosity rng only drives natural choice. Trajectory rng paired
at arm start; differing sequences diverge trajectories (n=1).
Snapshot: legacy4242, common probe + distribution diagnostics.
Reach seed31337 x20 learn=False after each arm.
Predeclared descriptive criteria (n=1 clone, one paired rng):
 - concentration: natural max count >=16 EXTREME, 11-15 PARTIAL,
   <=10 DIVERSIFIES (winner reported).
 - obj0 protection: balanced obj0 delta <= fixed_obj1-0.05
   BALANCED_PROTECTS_OBJ0; balanced >= fixed_obj1+0.05
   BALANCED_WORSE_OBJ0; else NO_CLEAR_BALANCED_ADVANTAGE.
   Natural obj0 delta >+0.03 RISE, <-0.03 FALLS, else FLAT.
 - obj3/obj4 drift: both obj3 and obj4 delta <-0.03 in ALL arms
   GLOBAL_DRIFT_LIKE; both <-0.03 only in balanced
   EXPOSURE_LINKED_LIKE; else MIXED.
 - obj1 divergence reported per arm (mean vs median delta signs).
Main NOT advanced/reset; a/b/state/aux sha verified before/after.
"""
import gc, hashlib, json, os, sys, time
os.environ.setdefault("SEED", "34")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from curiosity import Curiosity
from exp_round2_20261219 import run
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_balanced_obj0_r125_20261225.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122725
ARMS = ("natural", "fixed_obj1", "balanced")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def legacy_probe_by_obj(brain, world, fm, objects, seed=4242):
    rng = np.random.default_rng(seed)
    cur = Curiosity(seed=1)
    out = {}
    for obj in (0, 2, 4):
        st = E.explore_episode(brain, world, fm, cur, obj, objects[obj],
                               rng, mode="random", learn_fm=False)
        out[str(obj)] = round(float(st["mean_pred_err"]), 6)
    out["mean"] = round(float(np.mean(list(out.values()))), 6)
    return out


def reservoir_err(fm):
    if not fm.res_feat:
        return None
    e = [fm.error_only(f, d) for f, d in zip(fm.res_feat, fm.res_delta)]
    return {"mean": round(float(np.mean(e)), 6),
            "median": round(float(np.median(e)), 6), "n": len(e)}


def dist_stats(errs):
    e = np.sort(np.asarray(errs, float))
    n = len(e); k10 = int(0.10 * n)
    top = lambda frac: float(e[int(np.ceil((1 - frac) * n)):].sum()
                             / e.sum()) if e.sum() > 0 else 0.0
    return {"n": n, "mean": round(float(e.mean()), 6),
            "median": round(float(np.median(e)), 6),
            "p90": round(float(np.percentile(e, 90)), 6),
            "p99": round(float(np.percentile(e, 99)), 6),
            "max": round(float(e.max()), 6),
            "trimmed10_mean": round(float(e[k10:n - k10].mean()), 6),
            "top1pct_share": round(top(0.01), 6),
            "top5pct_share": round(top(0.05), 6)}


def common_dist(fm):
    per = {o: [fm.error_only(f, d) for oo, f, d in E.COMMON_PAIRS
               if oo == o] for o in range(6)}
    return {"all": dist_stats([e for v in per.values() for e in v]),
            "obj01": dist_stats(per[0] + per[1]),
            "by_object": {str(o): dist_stats(per[o]) for o in range(6)}}


def snapshot(brain, world, fm, objects):
    return {"legacy_probe_4242": legacy_probe_by_obj(brain, world, fm, objects),
            "common_probe": E.common_probe(fm),
            "common_dist": common_dist(fm),
            "reservoir_err": reservoir_err(fm)}


FIXED_SEQ = {"fixed_obj1": [1] * EPISODES,
             "balanced": [i % 6 for i in range(EPISODES)]}


def choose_fixed(cur, name, i):
    obj = FIXED_SEQ[name][i]
    cur.choice_log.append(obj)
    return obj


def arm_run(name, world, objects):
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux(); cur.set_objects(objects)
    assert getattr(fm.fm, "err_clip", None) == 0.02
    res = {"teacher_dose": 0, "paired_rng": PAIRED_RNG,
           "visits_before": cur.visits.tolist(),
           "novelty_before": [round(float(x), 4) for x in cur.novelty()],
           "scores_before": [round(float(x), 4) for x in cur.scores()],
           "fm_counts_before": {"n_seen": fm.n_seen, "n_online": fm.n_online,
                                "n_replay": fm.n_replay,
                                "n_updates": fm.fm.n_updates},
           "before": snapshot(brain, world, fm, objects)}
    del brain, cur, fm; gc.collect()
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux(); cur.set_objects(objects)
    assert getattr(fm.fm, "err_clip", None) == 0.02
    rng = np.random.default_rng(PAIRED_RNG)
    tip_all, joint_all, eps = set(), set(), []
    counts = np.zeros(6, int)
    for i in range(EPISODES):
        obj = cur.choose(mode="curiosity") if name == "natural" \
            else choose_fixed(cur, name, i)
        counts[obj] += 1
        st = E.explore_episode(brain, world, fm, cur, obj, objects[obj],
                               rng, mode="curiosity", learn_fm=True)
        cur.observe_episode(obj, st["mean_pred_err"])
        tip_all |= st.pop("tip_cells"); joint_all |= st.pop("joint_cells")
        eps.append({"obj": int(obj),
                    "mean_pred_err": round(float(st["mean_pred_err"]), 6),
                    "min_dist": st["min_dist"], "final_dist": st["final_dist"]})
        print(f"{name} ep{i+1}/20 obj{obj} err{st['mean_pred_err']:.4f}",
              flush=True)
    errs = [e["mean_pred_err"] for e in eps]
    res.update({
        "episodes": eps,
        "sequence": [e["obj"] for e in eps],
        "object_counts": [int(c) for c in counts],
        "pred_err_mean": round(float(np.mean(errs)), 6),
        "pred_err_median": round(float(np.median(errs)), 6),
        "pred_err_first5": round(float(np.mean(errs[:5])), 6),
        "pred_err_last5": round(float(np.mean(errs[-5:])), 6),
        "explore_min_dist_mean": round(float(np.mean(
            [e["min_dist"] for e in eps])), 4),
        "explore_min_dist_median": round(float(np.median(
            [e["min_dist"] for e in eps])), 4),
        "final_dist_mean": round(float(np.mean(
            [e["final_dist"] for e in eps])), 4),
        "final_dist_median": round(float(np.median(
            [e["final_dist"] for e in eps])), 4),
        "tip_coverage": round(len(tip_all) / 100.0, 3),
        "joint_coverage": round(len(joint_all) / 64.0, 3),
        "visits_after": cur.visits.tolist(),
        "novelty_after": [round(float(x), 4) for x in cur.novelty()],
        "scores_after": [round(float(x), 4) for x in cur.scores()],
        "fm_counts_after": {"n_seen": fm.n_seen, "n_online": fm.n_online,
                            "n_replay": fm.n_replay,
                            "n_updates": fm.fm.n_updates},
        "fm_diagnostics": fm.diagnostics(),
        "after": snapshot(brain, world, fm, objects),
        "byproduct_reach_31337": run(brain, world, 20, 31337,
                                     gain=E.GAIN_EFF, learn=False),
    })
    del brain, cur, fm; gc.collect()
    return res


def main():
    t0 = time.time()
    state = json.load(open(STATE))
    assert state["checkpoint"] == "main_checkpoint_b.npz"
    assert state["cumulative_curiosity_episodes"] == 2383
    assert state["cumulative_teacher_dose"] == 43
    assert len(state["rounds"]) == 114
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone r125 balanced-exposure obj0 "
                         "protection / low-selected drift: natural vs "
                         "fixed_obj1 vs balanced, paired rng 2026122725, "
                         "SEED=34 common pairs",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "round": 125,
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_b.npz + main_individual_aux.npz",
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    out["arms"] = {n: arm_run(n, world, objects) for n in ARMS}

    def d_obj(a, o):
        return round(a["after"]["common_probe"]["by_object"][str(o)]["mean"]
                     - a["before"]["common_probe"]["by_object"][str(o)]["mean"], 6)

    def d_common(a):
        return round(a["after"]["common_probe"]["mean"]
                     - a["before"]["common_probe"]["mean"], 6)

    def d_legacy(a):
        return round(a["after"]["legacy_probe_4242"]["mean"]
                     - a["before"]["legacy_probe_4242"]["mean"], 6)

    deltas = {k: {"delta_common": d_common(v),
                  "delta_common_by_object": {str(o): d_obj(v, o)
                                             for o in range(6)},
                  "delta_legacy4242": d_legacy(v),
                  "object_counts": v["object_counts"],
                  "reach_mean": v["byproduct_reach_31337"]["mean"],
                  "reach_median": v["byproduct_reach_31337"]["median"],
                  "reach_succ": v["byproduct_reach_31337"]["succ"]}
              for k, v in out["arms"].items()}
    nat = out["arms"]["natural"]

    def d_obj01(a):
        return round((d_obj(a, 0) + d_obj(a, 1)) / 2, 6)

    d_nat, d_fix, d_bal = (d_obj(nat, 0),
                           d_obj(out["arms"]["fixed_obj1"], 0),
                           d_obj(out["arms"]["balanced"], 0))
    d_nat01, d_fix01, d_bal01 = (d_obj01(nat),
                                 d_obj01(out["arms"]["fixed_obj1"]),
                                 d_obj01(out["arms"]["balanced"]))
    d_mean = d_common(nat)
    d_med = round(nat["after"]["common_probe"]["median"]
                  - nat["before"]["common_probe"]["median"], 6)
    d_obj0_med = round(
        nat["after"]["common_probe"]["by_object"]["0"]["median"]
        - nat["before"]["common_probe"]["by_object"]["0"]["median"], 6)
    d_trim = round(nat["after"]["common_dist"]["by_object"]["0"]["trimmed10_mean"]
                   - nat["before"]["common_dist"]["by_object"]["0"]["trimmed10_mean"], 6)
    if d_nat > 0.03:
        rise = "RISE"
    elif d_nat < -0.03:
        rise = "FALLS"
    else:
        rise = "FLAT"
    if abs(d_nat) <= 0.05:
        breadth = "NOT_APPLICABLE"
    elif (d_trim > 0) == (d_nat > 0) and abs(d_trim) < 0.5 * abs(d_nat):
        breadth = "FEW_PAIR_DRIVEN"
    elif abs(d_trim) >= 0.5 * abs(d_nat):
        breadth = "BROAD"
    else:
        breadth = "PARTIAL"
    if d_bal <= d_fix - 0.05:
        interference = "BALANCED_PROTECTS_OBJ0"
    elif d_bal >= d_fix + 0.05:
        interference = "BALANCED_WORSE_OBJ0"
    else:
        interference = "NO_CLEAR_BALANCED_ADVANTAGE"
    def d_obj_med(a, o):
        return round(a["after"]["common_probe"]["by_object"][str(o)]["median"]
                     - a["before"]["common_probe"]["by_object"][str(o)]["median"], 6)
    obj34 = {k: {"obj3": d_obj(v, 3), "obj4": d_obj(v, 4),
                 "obj1_mean": d_obj(v, 1), "obj1_median": d_obj_med(v, 1),
                 "obj0_median": d_obj_med(v, 0)}
             for k, v in out["arms"].items()}
    if all(v["obj3"] < -0.03 and v["obj4"] < -0.03 for v in obj34.values()):
        drift = "GLOBAL_DRIFT_LIKE"
    elif (obj34["balanced"]["obj3"] < -0.03 and obj34["balanced"]["obj4"] < -0.03
          and not (obj34["fixed_obj1"]["obj3"] < -0.03 and obj34["fixed_obj1"]["obj4"] < -0.03)
          and not (obj34["natural"]["obj3"] < -0.03 and obj34["natural"]["obj4"] < -0.03)):
        drift = "EXPOSURE_LINKED_LIKE"
    else:
        drift = "MIXED"
    nat_max = max(nat["object_counts"])
    nat_winner = int(nat["object_counts"].index(nat_max))
    concentration = ("EXTREME" if nat_max >= 16
                     else "PARTIAL" if nat_max >= 11 else "DIVERSIFIES")
    divergence = {k: bool((d_legacy(v) > 0) != (d_common(v) > 0))
                  for k, v in out["arms"].items()}
    out["predeclared_diagnostic"] = {
        "deltas": deltas,
        "delta_obj0_natural": d_nat,
        "delta_obj0_fixed_obj1": d_fix,
        "delta_obj0_balanced": d_bal,
        "delta_obj01_natural": d_nat01,
        "delta_obj01_fixed_obj1": d_fix01,
        "delta_obj01_balanced": d_bal01,
        "delta_common_mean_natural": d_mean,
        "delta_common_median_natural": d_med,
        "delta_obj0_median_natural": d_obj0_med,
        "delta_obj0_trimmed10_natural": d_trim,
        "rise_verdict": rise,
        "breadth_verdict": breadth,
        "interference_verdict": interference,
        "obj34_drift_verdict": drift,
        "obj34_obj1_deltas": obj34,
        "natural_max_count": nat_max,
        "natural_winner": nat_winner,
        "concentration_verdict": concentration,
        "legacy_common_divergence": divergence,
        "note": "n=1 clone, single paired rng; descriptive, not "
                "confirmatory. Common probe is a fixed pair set scored "
                "by FM only (r100 fm_frozen delta=0), so deltas are "
                "FM-update-mediated; probe-set variance is zero, "
                "trajectory rng variance remains. No mechanism change "
                "follows: main selection, replay ratio and "
                "err_clip=0.02 unchanged, distillation stays paused."}
    out["sha_after"] = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                        "state": sha(STATE), "aux": sha(M.AUX)}
    out["main_untouched"] = out["sha_before"] == out["sha_after"]
    out["wall_s"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for n, a in out["arms"].items():
        print(n, "counts", a["object_counts"], "seq", a["sequence"],
              "legacy", a["before"]["legacy_probe_4242"]["mean"], "->",
              a["after"]["legacy_probe_4242"]["mean"],
              "common", a["before"]["common_probe"]["mean"], "->",
              a["after"]["common_probe"]["mean"],
              "obj0", a["before"]["common_probe"]["by_object"]["0"]["mean"],
              "->", a["after"]["common_probe"]["by_object"]["0"]["mean"],
              "obj1", a["before"]["common_probe"]["by_object"]["1"]["mean"],
              "->", a["after"]["common_probe"]["by_object"]["1"]["mean"],
              "trim10", a["before"]["common_dist"]["all"]["trimmed10_mean"],
              "->", a["after"]["common_dist"]["all"]["trimmed10_mean"],
              "top5share", a["before"]["common_dist"]["all"]["top5pct_share"],
              "->", a["after"]["common_dist"]["all"]["top5pct_share"],
              "reach31337", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["median"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("VERDICT", rise, breadth, interference, drift, concentration,
          "d_obj0 nat/fix/bal", d_nat, d_fix, d_bal,
          "d_obj01 nat/fix/bal", d_nat01, d_fix01, d_bal01,
          "d_obj0_median", d_obj0_med,
          "d_mean/med/trim", d_mean, d_med, d_trim,
          "divergence", divergence,
          "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
