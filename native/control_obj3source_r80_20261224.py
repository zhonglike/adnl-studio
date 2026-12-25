"""ADNL control round r80 (overall numbering): obj3 starvation source, clone only.

Context: main r79 (script round 78) chose obj4 x20/20; obj3 has not
been chosen since cum_ep 1354 (~290 episodes ago) despite the highest
novelty (0.2616), and its common-probe subitem rose 0.9594 -> 1.2984
in that round while the other five objects fell. Questions:
 (a) is obj3's probe deterioration exposure starvation -- would forced
     obj3 exposure repair its subitem, and at what global cost?
 (b) is obj3 avoided only because obj4 crowds it out, or is its own
     score too low even with obj4 removed?

Arms (clone of main_checkpoint_b + aux after main script round 78,
20 eps/arm, teacher 0, err_clip=0.02, distillation paused, replay 50%
unchanged, paired explore rng 2026122480, SEED=34 so common pairs
match the main rounds' 1044-pair set; fresh load per arm, probe
snapshot then reload so probe homeostasis does not leak into the arm):
 natural:       status-quo curiosity choose (eps=0.1)
 forced_obj3:   obj3 every episode (experimenter-forced exposure)
 obj4_excluded: curiosity choose with obj4 removed from the menu
                (eps=0.1 random among the other five, else argmax)

Predeclared descriptive criteria (n=1 clone, one paired rng):
 - exposure repair: forced_obj3 delta(common obj3 subitem) at least
   0.10 below natural's AND forced delta(common overall) no more
   than 0.05 above natural's -> EXPOSURE_REPAIR_LOW_COST.
   If obj3 subitem improves >=0.10 but overall cost >0.05 ->
   EXPOSURE_REPAIR_HIGH_COST. If subitem improvement <0.10 ->
   NOT_SIMPLE_EXPOSURE.
 - crowding: obj4_excluded chooses obj3 >=3/20 -> CROWDING_PLAUSIBLE;
   1-2/20 -> WEAK; 0/20 -> SCORE_AVOIDANCE (obj3's own score loses
   even without obj4).
No mechanism change follows from any verdict this round: selection,
replay ratio and err_clip=0.02 unchanged in the main individual.
Main individual NOT advanced/reset; sha verified before/after.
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

OUT = os.path.join(HERE, "control_obj3source_r80_20261224.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122480
ARMS = ("natural", "forced_obj3", "obj4_excluded")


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


def snapshot(brain, world, fm, objects):
    return {"legacy_probe_4242": legacy_probe_by_obj(brain, world, fm, objects),
            "common_probe": E.common_probe(fm),
            "reservoir_err": reservoir_err(fm)}


def choose_arm(name, cur):
    scores = [round(float(x), 6) for x in cur.scores()]
    if name == "natural":
        obj = cur.choose(mode="curiosity")
        kind = "status_quo_choose"
    elif name == "forced_obj3":
        obj = 3
        kind = "forced_obj3"
    elif name == "obj4_excluded":
        menu = [0, 1, 2, 3, 5]
        if cur.rng.random() < 0.1:
            obj = int(menu[int(cur.rng.integers(len(menu)))])
            kind = "obj4_excluded_eps_random"
        else:
            obj = int(menu[int(np.argmax([scores[i] for i in menu]))])
            kind = "obj4_excluded_argmax"
        cur.choice_log.append(obj)
    else:
        raise ValueError(name)
    return obj, {"kind": kind, "base_scores": scores,
                 "argmax_base": int(np.argmax(scores))}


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
        obj, choice = choose_arm(name, cur)
        counts[obj] += 1
        st = E.explore_episode(brain, world, fm, cur, obj, objects[obj],
                               rng, mode="curiosity", learn_fm=True)
        cur.observe_episode(obj, st["mean_pred_err"])
        tip_all |= st.pop("tip_cells"); joint_all |= st.pop("joint_cells")
        eps.append({"obj": int(obj), "choice": choice,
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
    assert state["cumulative_curiosity_episodes"] == 1644
    assert state["cumulative_teacher_dose"] == 24
    assert len(state["rounds"]) == 78
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone r80 obj3-source: natural vs "
                         "forced_obj3 vs obj4_excluded, paired rng "
                         "2026122480, SEED=34 common pairs",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "round": 80,
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_b.npz + main_individual_aux.npz",
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    out["arms"] = {n: arm_run(n, world, objects) for n in ARMS}

    def d_common(a):
        return round(a["after"]["common_probe"]["mean"]
                     - a["before"]["common_probe"]["mean"], 6)

    def d_obj(a, o):
        return round(a["after"]["common_probe"]["by_object"][str(o)]["mean"]
                     - a["before"]["common_probe"]["by_object"][str(o)]["mean"], 6)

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
    nat, forced, excl = (out["arms"]["natural"], out["arms"]["forced_obj3"],
                         out["arms"]["obj4_excluded"])
    obj3_gain = round(d_obj(nat, 3) - d_obj(forced, 3), 6)
    global_cost = round(d_common(forced) - d_common(nat), 6)
    if obj3_gain >= 0.10 and global_cost <= 0.05:
        exposure = "EXPOSURE_REPAIR_LOW_COST"
    elif obj3_gain >= 0.10:
        exposure = "EXPOSURE_REPAIR_HIGH_COST"
    else:
        exposure = "NOT_SIMPLE_EXPOSURE"
    excl_obj3 = excl["object_counts"][3]
    crowding = ("CROWDING_PLAUSIBLE" if excl_obj3 >= 3 else
                "WEAK" if excl_obj3 >= 1 else "SCORE_AVOIDANCE")
    out["predeclared_diagnostic"] = {
        "deltas": deltas, "obj3_subitem_gain_forced_vs_natural": obj3_gain,
        "global_cost_forced_vs_natural": global_cost,
        "exposure_verdict": exposure,
        "obj4_excluded_obj3_count": excl_obj3,
        "crowding_verdict": crowding,
        "note": "n=1 clone, single paired rng; descriptive, not "
                "confirmatory. No mechanism change follows: main "
                "selection, replay ratio and err_clip=0.02 unchanged, "
                "distillation stays paused."}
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
              "obj3sub", a["before"]["common_probe"]["by_object"]["3"]["mean"],
              "->", a["after"]["common_probe"]["by_object"]["3"]["mean"],
              "reach", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("VERDICT", exposure, crowding, "obj3_gain", obj3_gain,
          "global_cost", global_cost,
          "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
