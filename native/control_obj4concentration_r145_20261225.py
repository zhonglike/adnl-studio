"""ADNL control round r145 (overall): obj4 concentration cost /
self-loosening + common-probe obj3 long tail, clone only.

Context: clone r140 then main r141-r144 (script 127-130, cum
2709, teacher 49). Selection concentrated on obj4: r141 19/20,
r142 19/20, r143 19/20, r144 18/20 (scores_after obj4 0.0607
vs next obj3 0.0413, novelty obj4 lowest 0.2170, obj3 highest
0.2237 yet 1/20); reach31337 0,3,2,1 /20; common probe
1.380982->1.491342->1.501974->1.505300, obj3 subitem 2.151448
still highest (long tail), obj4 1.881841. 80/20 split: main
segment of 4 full, r145 is clone.
Questions: (1) does natural choice self-loosen from obj4 or
stay extreme / rotate winner? (2) concentration cost: common-
probe delta natural vs balanced vs avoid_obj4 (rotation over
other five, includes obj3 x4)? (3) obj3 long-tail delta per arm
(does obj3 exposure in balanced/avoid arms reduce obj3 subitem
vs natural)? (4) reach31337 per arm?
Diagnose only; no mechanism change (anti-concentration closure
stands, no forced balancing of main, replay 50%, err_clip=0.02,
distillation paused).
Arms (clone main_checkpoint_b+aux after main script round 130,
20 eps/arm, teacher 0, paired rng 2026122545, SEED=34 common 1044):
 natural     status quo curiosity choice (FM learns, brain plastic)
 avoid_obj4  0,1,2,3,5 rotation x4 (counts 4,4,4,4,0,4)
 balanced    0,1,2,3,4,5 rotation (counts 4,4,3,3,3,3)
Predeclared descriptive criteria (n=1 clone, one paired rng):
 - self-loosening: natural obj4 count <=10 LOOSENS,
   11-15 PARTIAL_LOOSENING, >=16 STAYS_EXTREME.
 - concentration cost (probe): delta_common(natural) -
   delta_common(balanced) >= +0.02 CONCENTRATION_COST_PROBE;
   <= -0.02 NATURAL_PROBE_BETTER; else NO_CLEAR_PROBE_DIFFERENCE.
   Same rule natural vs avoid_obj4 reported separately.
 - obj3 tail: delta_obj3(balanced)-delta_obj3(natural) <= -0.05
   OBJ3_EXPOSURE_HELPS; >= +0.05 OBJ3_EXPOSURE_WORSE; else
   NO_CLEAR_OBJ3_DIFFERENCE. Same for avoid_obj4 separately.
 - probe shape per arm: common mean delta >+0.05 and trimmed10
   delta within +-0.02 TAIL_DRIVEN_WORSENING; both >+0.05
   BROAD_WORSENING; both <-0.02 BROAD_IMPROVEMENT; else
   MIXED_FLAT. Overall = common label if all arms agree else
   ARMS_DIVERGE.
 - reach balanced vs natural: succ>=nat+2 and mean<=nat-0.03
   BALANCED_REACH_BETTER; succ<=nat-2 and mean>=nat+0.03
   BALANCED_REACH_WORSE; else NO_CLEAR_REACH_DIFFERENCE.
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

OUT = os.path.join(HERE, "control_obj4concentration_r145_20261225.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122545
ARMS = ("natural", "avoid_obj4", "balanced")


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


FIXED_SEQ = {"avoid_obj4": [0, 1, 2, 3, 5] * 4,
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
    assert state["cumulative_curiosity_episodes"] == 2709
    assert state["cumulative_teacher_dose"] == 49
    assert len(state["rounds"]) == 130
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone r145 obj4 concentration cost + obj3 long tail: natural vs avoid_obj4 vs balanced, paired rng 2026122545, SEED=34 common pairs",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "round": 145,
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_b.npz + main_individual_aux.npz",
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    partial_path = OUT.replace(".json", "_partial.json")
    done = {}
    if os.path.exists(partial_path):
        try:
            prev = json.load(open(partial_path))
            if prev.get("sha_before") == sha_before:
                done = prev.get("arms", {})
                print("resuming arms", list(done), flush=True)
        except Exception as e:
            print("partial unreadable, rerun all", e, flush=True)
    out["arms"] = dict(done)
    for n in ARMS:
        if n in out["arms"]:
            continue
        out["arms"][n] = arm_run(n, world, objects)
        with open(partial_path, "w") as f:
            json.dump({"sha_before": sha_before, "arms": out["arms"]}, f,
                      ensure_ascii=False)
        print("partial saved", n, flush=True)
    out["arms"] = {n: out["arms"][n] for n in ARMS}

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
    fix = out["arms"]["avoid_obj4"]
    bal = out["arms"]["balanced"]

    def d_trim(a):
        return round(a["after"]["common_dist"]["all"]["trimmed10_mean"]
                     - a["before"]["common_dist"]["all"]["trimmed10_mean"], 6)

    def d_med(a):
        return round(a["after"]["common_probe"]["median"]
                     - a["before"]["common_probe"]["median"], 6)

    def probe_shape(a):
        dm, dt = d_common(a), d_trim(a)
        if dm > 0.05 and abs(dt) <= 0.02:
            return "TAIL_DRIVEN_WORSENING"
        if dm > 0.05 and dt > 0.05:
            return "BROAD_WORSENING"
        if dm < -0.02 and dt < -0.02:
            return "BROAD_IMPROVEMENT"
        return "MIXED_FLAT"

    shapes = {k: probe_shape(v) for k, v in out["arms"].items()}
    probe_overall = (list(shapes.values())[0]
                     if len(set(shapes.values())) == 1 else "ARMS_DIVERGE")
    focus = {k: {f"obj{o}": d_obj(v, o) for o in range(6)}
             for k, v in out["arms"].items()}
    nat_max = max(nat["object_counts"])
    nat_winner = int(nat["object_counts"].index(nat_max))
    obj4_count = nat["object_counts"][4]
    concentration = ("STAYS_EXTREME" if obj4_count >= 16
                     else "PARTIAL_LOOSENING" if obj4_count >= 11
                     else "LOOSENS")
    divergence = {k: bool((d_legacy(v) > 0) != (d_common(v) > 0))
                  for k, v in out["arms"].items()}
    r_nat = nat["byproduct_reach_31337"]
    r_bal = bal["byproduct_reach_31337"]
    r_fix = fix["byproduct_reach_31337"]
    def cost_verdict(other):
        d = round(d_common(nat) - d_common(other), 6)
        if d >= 0.02:
            return "CONCENTRATION_COST_PROBE", d
        if d <= -0.02:
            return "NATURAL_PROBE_BETTER", d
        return "NO_CLEAR_PROBE_DIFFERENCE", d
    cost_bal, cost_bal_d = cost_verdict(bal)
    cost_avoid, cost_avoid_d = cost_verdict(fix)
    reach_persistence = cost_bal
    if r_bal["succ"] >= r_nat["succ"] + 2 and r_bal["mean"] <= r_nat["mean"] - 0.03:
        reach_verdict = "BALANCED_REACH_BETTER"
    elif r_bal["succ"] <= r_nat["succ"] - 2 and r_bal["mean"] >= r_nat["mean"] + 0.03:
        reach_verdict = "BALANCED_REACH_WORSE"
    else:
        reach_verdict = "NO_CLEAR_REACH_DIFFERENCE"
    def obj3_verdict(other):
        d = round(d_obj(other, 3) - d_obj(nat, 3), 6)
        if d <= -0.05:
            return "OBJ3_EXPOSURE_HELPS", d
        if d >= 0.05:
            return "OBJ3_EXPOSURE_WORSE", d
        return "NO_CLEAR_OBJ3_DIFFERENCE", d
    obj3_bal, obj3_bal_d = obj3_verdict(bal)
    obj3_avoid, obj3_avoid_d = obj3_verdict(fix)
    out["predeclared_diagnostic"] = {
        "deltas": deltas,
        "delta_common_trimmed10": {k: d_trim(v) for k, v in out["arms"].items()},
        "delta_common_median": {k: d_med(v) for k, v in out["arms"].items()},
        "probe_shape_by_arm": shapes,
        "probe_shape_overall": probe_overall,
        "focus_deltas": focus,
        "concentration_cost_vs_balanced": cost_bal,
        "concentration_cost_vs_balanced_delta": cost_bal_d,
        "concentration_cost_vs_avoid_obj4": cost_avoid,
        "concentration_cost_vs_avoid_obj4_delta": cost_avoid_d,
        "natural_obj4_count": obj4_count,
        "reach_verdict": reach_verdict,
        "obj3_tail_vs_balanced": obj3_bal,
        "obj3_tail_vs_balanced_delta": obj3_bal_d,
        "obj3_tail_vs_avoid_obj4": obj3_avoid,
        "obj3_tail_vs_avoid_obj4_delta": obj3_avoid_d,
        "reach_avoid_obj4": {"mean": r_fix["mean"], "median": r_fix["median"],
                             "succ": r_fix["succ"]},
        "natural_max_count": nat_max,
        "natural_winner": nat_winner,
        "concentration_verdict": concentration,
        "legacy_common_divergence": divergence,
        "note": "n=1 clone, single paired rng; descriptive, not "
                "confirmatory. Common probe is a fixed pair set scored "
                "by FM only, so deltas are FM-update-mediated; "
                "trajectory rng variance remains. Reach is single "
                "seed31337 after each arm; r144 baseline reach "
                "0.2640m/0.2218m 1/20, common 1.505300, obj4 18/20, obj3 subitem 2.151448. "
                "No mechanism change "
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
    print("VERDICT", probe_overall, shapes, reach_persistence,
          reach_verdict, concentration, "winner", nat_winner, nat_max,
          "focus", focus, "divergence", divergence,
          "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
