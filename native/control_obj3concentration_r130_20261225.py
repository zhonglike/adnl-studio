"""ADNL control round r130 (overall): obj3 extreme concentration
source / balanced-vs-natural exposure, clone only.

Context: clone r125 then main r126-r129 (script 115-118, cum
2463, teacher 43). Main selection obj3 x18/x18/x19/x18 in
r126-r129; r129 common probe 1.164151->1.060046 with drop almost
all from unselected obj0 (-0.3543) / low-selected obj1 (-0.2007)
while high-frequency obj3 rose +0.0101; reach seed31337 0/20 two
rounds running, mean worsening 0.3843->0.4146. r129 STATUS
predeclared r130 clone (main segment of 4 full, 80/20 split).
Questions: (1) does natural choice stay obj3-extreme from the
current checkpoint? (2) do unselected/low-selected subitems
(obj0/obj4/obj5 focus) fall in all arms (global FM-update drift)
or only under balanced exposure (exposure-linked), and does
balanced protect them vs fixed_obj3 dose? (3) reach31337 after
balanced vs natural/fixed_obj3 (descriptive, n=1).
Diagnose only; no mechanism change (anti-concentration closure
stands, no forced balancing of main, replay 50%, err_clip=0.02,
distillation paused).
Arms (clone main_checkpoint_b+aux after main script round 118,
20 eps/arm, teacher 0, paired rng 2026122730, SEED=34 common 1044):
 natural     status quo curiosity choice (FM learns, brain plastic)
 fixed_obj3  obj3 x20 fixed sequence (current concentration dose)
 balanced    0,1,2,3,4,5 rotation (counts 4,4,3,3,3,3)
Predeclared descriptive criteria (n=1 clone, one paired rng):
 - concentration: natural max count >=16 EXTREME, 11-15 PARTIAL,
   <=10 DIVERSIFIES (winner reported).
 - obj045 protection: balanced mean delta(obj0,obj4,obj5)
   <= fixed_obj3-0.05 BALANCED_PROTECTS_OBJ045;
   >= fixed_obj3+0.05 BALANCED_WORSE_OBJ045;
   else NO_CLEAR_BALANCED_ADVANTAGE.
 - drift: obj0,obj4,obj5 all delta <-0.03 in ALL arms
   GLOBAL_DRIFT_LIKE; all <-0.03 only in balanced
   EXPOSURE_LINKED_LIKE; else MIXED.
 - reach: balanced succ >= natural+2 and mean <= natural-0.03
   BALANCED_REACH_BETTER; balanced succ <= natural-2 and
   mean >= natural+0.03 BALANCED_REACH_WORSE; else
   NO_CLEAR_REACH_DIFFERENCE (single seed31337, descriptive).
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

OUT = os.path.join(HERE, "control_obj3concentration_r130_20261225.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122730
ARMS = ("natural", "fixed_obj3", "balanced")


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


FIXED_SEQ = {"fixed_obj3": [3] * EPISODES,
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
    assert state["cumulative_curiosity_episodes"] == 2463
    assert state["cumulative_teacher_dose"] == 43
    assert len(state["rounds"]) == 118
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone r130 obj3 concentration / "
                         "balanced-vs-natural exposure: natural vs "
                         "fixed_obj3 vs balanced, paired rng 2026122730, "
                         "SEED=34 common pairs",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "round": 130,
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
    fix = out["arms"]["fixed_obj3"]
    bal = out["arms"]["balanced"]

    def d_obj045(a):
        return round(sum(d_obj(a, o) for o in (0, 4, 5)) / 3, 6)

    def d_obj_med(a, o):
        return round(a["after"]["common_probe"]["by_object"][str(o)]["median"]
                     - a["before"]["common_probe"]["by_object"][str(o)]["median"], 6)

    d_nat045, d_fix045, d_bal045 = d_obj045(nat), d_obj045(fix), d_obj045(bal)
    if d_bal045 <= d_fix045 - 0.05:
        protection = "BALANCED_PROTECTS_OBJ045"
    elif d_bal045 >= d_fix045 + 0.05:
        protection = "BALANCED_WORSE_OBJ045"
    else:
        protection = "NO_CLEAR_BALANCED_ADVANTAGE"
    focus = {k: {f"obj{o}": d_obj(v, o) for o in (0, 3, 4, 5)}
             for k, v in out["arms"].items()}
    for k, v in out["arms"].items():
        focus[k]["obj3_median"] = d_obj_med(v, 3)
        focus[k]["obj0_median"] = d_obj_med(v, 0)

    def all_fall(d):
        return all(d[f"obj{o}"] < -0.03 for o in (0, 4, 5))

    if all(all_fall(d) for d in focus.values()):
        drift = "GLOBAL_DRIFT_LIKE"
    elif all_fall(focus["balanced"]) and not all_fall(focus["fixed_obj3"]) \
            and not all_fall(focus["natural"]):
        drift = "EXPOSURE_LINKED_LIKE"
    else:
        drift = "MIXED"
    nat_max = max(nat["object_counts"])
    nat_winner = int(nat["object_counts"].index(nat_max))
    concentration = ("EXTREME" if nat_max >= 16
                     else "PARTIAL" if nat_max >= 11 else "DIVERSIFIES")
    divergence = {k: bool((d_legacy(v) > 0) != (d_common(v) > 0))
                  for k, v in out["arms"].items()}
    r_nat = nat["byproduct_reach_31337"]
    r_bal = bal["byproduct_reach_31337"]
    if r_bal["succ"] >= r_nat["succ"] + 2 and r_bal["mean"] <= r_nat["mean"] - 0.03:
        reach_verdict = "BALANCED_REACH_BETTER"
    elif r_bal["succ"] <= r_nat["succ"] - 2 and r_bal["mean"] >= r_nat["mean"] + 0.03:
        reach_verdict = "BALANCED_REACH_WORSE"
    else:
        reach_verdict = "NO_CLEAR_REACH_DIFFERENCE"
    out["predeclared_diagnostic"] = {
        "deltas": deltas,
        "delta_obj045_natural": d_nat045,
        "delta_obj045_fixed_obj3": d_fix045,
        "delta_obj045_balanced": d_bal045,
        "delta_obj3_natural": d_obj(nat, 3),
        "delta_obj3_fixed_obj3": d_obj(fix, 3),
        "delta_obj3_balanced": d_obj(bal, 3),
        "focus_deltas": focus,
        "protection_verdict": protection,
        "drift_verdict": drift,
        "reach_verdict": reach_verdict,
        "natural_max_count": nat_max,
        "natural_winner": nat_winner,
        "concentration_verdict": concentration,
        "legacy_common_divergence": divergence,
        "note": "n=1 clone, single paired rng; descriptive, not "
                "confirmatory. Common probe is a fixed pair set scored "
                "by FM only (r100 fm_frozen delta=0), so deltas are "
                "FM-update-mediated; probe-set variance is zero, "
                "trajectory rng variance remains. Reach is single "
                "seed31337 after each arm. No mechanism change "
                "follows: main selection, replay ratio and "
                "err_clip=0.02 unchanged, distillation stays paused, "
                "anti-concentration closure stands."}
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
              "obj3", a["before"]["common_probe"]["by_object"]["3"]["mean"],
              "->", a["after"]["common_probe"]["by_object"]["3"]["mean"],
              "trim10", a["before"]["common_dist"]["all"]["trimmed10_mean"],
              "->", a["after"]["common_dist"]["all"]["trimmed10_mean"],
              "top5share", a["before"]["common_dist"]["all"]["top5pct_share"],
              "->", a["after"]["common_dist"]["all"]["top5pct_share"],
              "reach31337", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["median"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("VERDICT", protection, drift, reach_verdict, concentration,
          "winner", nat_winner, nat_max,
          "d_obj045 nat/fix/bal", d_nat045, d_fix045, d_bal045,
          "d_obj3 nat/fix/bal", d_obj(nat, 3), d_obj(fix, 3), d_obj(bal, 3),
          "focus", focus,
          "divergence", divergence,
          "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
