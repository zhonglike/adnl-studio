"""ADNL control round r85 (overall numbering): obj3 concentration, clone only.

Context: main r84 (script round 82) chose obj3 x20/20 (r82 obj3x6 ->
r83 obj3x15 -> r84 obj3x20); obj3 common-probe subitem fell 3 rounds
(1.5606->1.0305) while obj0/obj1 subitems rose to 1.1270/1.0979 and
byproduct reach was 0/20 twice (mean 0.2279 -> 0.3129m). Anti-
concentration mechanisms were closed at r68 (gates not all passed,
natural selection kept); this round only diagnoses, it does not
re-enable any lever. Questions:
 (a) does obj3 concentration self-release under status-quo choice?
 (b) does single-object concentration carry a measurable cost vs
     balanced exposure (common probe, obj0/obj1 subitems, reach),
     and does balanced exposure retain obj3 repair?
 (c) if obj3 is removed, does concentration transfer to one winner
     or diversify?

Arms (clone of main_checkpoint_b + aux after main script round 82,
20 eps/arm, teacher 0, err_clip=0.02, distillation paused, replay 50%
unchanged, paired explore rng 2026122485, SEED=34 common 1044 pairs;
fresh load per arm, probe snapshot then reload):
 natural:           status-quo curiosity choose (eps=0.1)
 obj3_excluded:     curiosity choose with obj3 removed from menu
 balanced_roundrobin: forced sequence 0,1,2,3,4,5 repeating
                    (counts 4,4,3,3,3,3; experimenter-forced)

Predeclared descriptive criteria (n=1 clone, one paired rng):
 - self-release: natural obj3 count <=10 SELF_RELEASING;
   11-15 PARTIAL; >=16 PERSISTENT.
 - concentration cost: SUPPORTED only if balanced delta(common)
   <= natural delta(common)-0.05 AND (balanced reach mean <=
   natural reach mean-0.03 OR balanced reach succ >= natural+1);
   if exactly one of the two holds PARTIAL; else NOT_SUPPORTED.
 - obj3 retention under balanced: balanced delta(obj3 subitem)
   <= natural delta(obj3 subitem)+0.05 -> RETAINED else NOT_RETAINED.
 - transfer: obj3_excluded max count >=16 TRANSFERS_TO_WINNER;
   <=10 DIVERSIFIES; else PARTIAL.
No mechanism change follows from any verdict this round (r68 closure
stands; any reopening is a main-chat decision): main selection,
replay ratio and err_clip=0.02 unchanged, distillation paused.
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

OUT = os.path.join(HERE, "control_obj3concentration_r85_20261224.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122485
ARMS = ("natural", "obj3_excluded", "balanced_roundrobin")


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


def choose_arm(name, cur, ep_idx=0):
    scores = [round(float(x), 6) for x in cur.scores()]
    if name == "natural":
        obj = cur.choose(mode="curiosity")
        kind = "status_quo_choose"
    elif name == "balanced_roundrobin":
        obj = ep_idx % 6
        kind = "forced_roundrobin"
        cur.choice_log.append(obj)
    elif name == "obj3_excluded":
        menu = [0, 1, 2, 4, 5]
        if cur.rng.random() < 0.1:
            obj = int(menu[int(cur.rng.integers(len(menu)))])
            kind = "obj3_excluded_eps_random"
        else:
            obj = int(menu[int(np.argmax([scores[i] for i in menu]))])
            kind = "obj3_excluded_argmax"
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
        obj, choice = choose_arm(name, cur, i)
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
    assert state["cumulative_curiosity_episodes"] == 1726
    assert state["cumulative_teacher_dose"] == 26
    assert len(state["rounds"]) == 82
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone r85 obj3-concentration: natural vs "
                         "obj3_excluded vs balanced_roundrobin, paired rng "
                         "2026122485, SEED=34 common pairs",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "round": 85,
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
    nat, excl, bal = (out["arms"]["natural"], out["arms"]["obj3_excluded"],
                      out["arms"]["balanced_roundrobin"])
    nat_obj3 = nat["object_counts"][3]
    self_release = ("SELF_RELEASING" if nat_obj3 <= 10 else
                    "PARTIAL" if nat_obj3 <= 15 else "PERSISTENT")
    common_gain = round(d_common(nat) - d_common(bal), 6)
    reach_gain = round(nat["byproduct_reach_31337"]["mean"]
                       - bal["byproduct_reach_31337"]["mean"], 6)
    succ_gain = (bal["byproduct_reach_31337"]["succ"]
                 - nat["byproduct_reach_31337"]["succ"])
    probe_cost = common_gain >= 0.05
    reach_cost = reach_gain >= 0.03 or succ_gain >= 1
    cost = ("SUPPORTED" if probe_cost and reach_cost else
            "PARTIAL" if probe_cost or reach_cost else "NOT_SUPPORTED")
    obj3_retention_gap = round(d_obj(bal, 3) - d_obj(nat, 3), 6)
    retention = "RETAINED" if obj3_retention_gap <= 0.05 else "NOT_RETAINED"
    excl_max = max(excl["object_counts"])
    transfer = ("TRANSFERS_TO_WINNER" if excl_max >= 16 else
                "DIVERSIFIES" if excl_max <= 10 else "PARTIAL")
    out["predeclared_diagnostic"] = {
        "deltas": deltas,
        "natural_obj3_count": nat_obj3,
        "self_release_verdict": self_release,
        "balanced_common_gain_vs_natural": common_gain,
        "balanced_reach_mean_gain_vs_natural": reach_gain,
        "balanced_reach_succ_gain_vs_natural": succ_gain,
        "concentration_cost_verdict": cost,
        "obj3_retention_gap_balanced_minus_natural": obj3_retention_gap,
        "obj3_retention_verdict": retention,
        "obj3_excluded_max_count": excl_max,
        "transfer_verdict": transfer,
        "note": "n=1 clone, single paired rng; descriptive, not "
                "confirmatory. No mechanism change follows (r68 anti-"
                "concentration closure stands; reopening is a main-chat "
                "decision): main selection, replay ratio and "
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
              "obj3sub", a["before"]["common_probe"]["by_object"]["3"]["mean"],
              "->", a["after"]["common_probe"]["by_object"]["3"]["mean"],
              "reach", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("VERDICT", self_release, cost, retention, transfer,
          "nat_obj3", nat_obj3, "common_gain", common_gain,
          "reach_gain", reach_gain, "succ_gain", succ_gain,
          "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
