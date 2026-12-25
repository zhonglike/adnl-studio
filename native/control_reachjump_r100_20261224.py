"""ADNL control round r100 (overall): reach 0->6 jump + winner rotation, clone only.

Context: clone r95 then main r96-r99 (script 91-94): winner rotated
obj5x20/obj5x20 -> obj2x15 -> obj1x14; reach seed31337 1,1,0,6 /20
(r99 mean 0.2135 median 0.1656). r99 STATUS predeclared this clone to
ask whether the jump/rotation is FM-learning-linked, brain motor
style/plasticity-linked, or probe-seed variance. Diagnose only;
anti-concentration r68 closure stands, no mechanism change follows.
Arms (clone main_checkpoint_b+aux after main script round 94,
20 eps/arm, teacher 0, err_clip=0.02, distillation paused, replay
50% where FM learns, paired rng 2026122500, SEED=34 common 1044):
 natural      status quo (FM learns, brain plastic, curiosity choose)
 fm_frozen    learn_fm=False (brain plastic; choice/LP from frozen-FM
              errors; FM counts must not move)
 brain_frozen brain.plastic=False (FM learns; reward plasticity off)
Reach eval seeds 31337/31338/31339 x20, learn=False, before (throwaway
load) and after each arm; 31337 is the historical series seed.
Predeclared descriptive criteria (n=1 clone, one paired rng):
 - probe variance at r99-end state: baseline succ range across 3 seeds
   >=4 or mean-dist range >=0.08 -> VARIANCE_HIGH; succ range <=1 and
   mean range <=0.03 -> VARIANCE_LOW; else VARIANCE_MID.
 - FM link: natural vs fm_frozen on 3-seed mean succ/20 and mean dist:
   succ >= frozen+2 AND dist <= frozen-0.03 -> FM_LINKED; |succ diff|
   <=1 AND |dist diff| <=0.03 -> FM_NOT_NEEDED; else PARTIAL.
 - brain link: same thresholds natural vs brain_frozen ->
   BRAIN_LINKED / BRAIN_NOT_NEEDED / PARTIAL.
 - winner: natural max count >=16 PERSISTENT_WINNER (identity vs r99
   obj1 reported), 11-15 PARTIAL, <=10 DIVERSIFIES. If fm_frozen winner
   same object and count within +-3 of natural, rotation read as not
   FM-driven (descriptive).
 - legacy/common divergence per arm: signs of delta differ.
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

OUT = os.path.join(HERE, "control_reachjump_r100_20261224.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122500
ARMS = ("natural", "fm_frozen", "brain_frozen")
REACH_SEEDS = (31337, 31338, 31339)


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
    obj = cur.choose(mode="curiosity")
    return obj, {"kind": "status_quo_choose", "base_scores": scores,
                 "argmax_base": int(np.argmax(scores))}


def reach_multiseed(brain, world):
    out = {str(sd): run(brain, world, 20, sd, gain=E.GAIN_EFF,
                        learn=False) for sd in REACH_SEEDS}
    out["succ_mean"] = round(float(np.mean(
        [out[str(sd)]["succ"] for sd in REACH_SEEDS])), 4)
    out["mean_of_means"] = round(float(np.mean(
        [out[str(sd)]["mean"] for sd in REACH_SEEDS])), 4)
    out["median_of_medians"] = round(float(np.median(
        [out[str(sd)]["median"] for sd in REACH_SEEDS])), 4)
    return out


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
           "before": snapshot(brain, world, fm, objects),
           "reach_before": reach_multiseed(brain, world)}
    del brain, cur, fm; gc.collect()
    brain = NativeBrain.load_full(CK)
    if name == "brain_frozen":
        brain.plastic = False
    cur, fm = M.load_aux(); cur.set_objects(objects)
    assert getattr(fm.fm, "err_clip", None) == 0.02
    rng = np.random.default_rng(PAIRED_RNG)
    tip_all, joint_all, eps = set(), set(), []
    counts = np.zeros(6, int)
    for i in range(EPISODES):
        obj, choice = choose_arm(name, cur, i)
        counts[obj] += 1
        st = E.explore_episode(brain, world, fm, cur, obj, objects[obj],
                               rng, mode="curiosity", learn_fm=(name != "fm_frozen"))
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
        "byproduct_reach_31337": None,  # filled from reach_after below
        "reach_after": reach_multiseed(brain, world),
    })
    res["byproduct_reach_31337"] = res["reach_after"]["31337"]
    del brain, cur, fm; gc.collect()
    return res


def main():
    t0 = time.time()
    state = json.load(open(STATE))
    assert state["checkpoint"] == "main_checkpoint_b.npz"
    assert state["cumulative_curiosity_episodes"] == 1974
    assert state["cumulative_teacher_dose"] == 34
    assert len(state["rounds"]) == 94
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone r100 reach-jump: natural vs "
                         "fm_frozen vs brain_frozen, reach seeds "
                         "31337/31338/31339, paired rng 2026122500, "
                         "SEED=34 common pairs",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "round": 100,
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
    nat, fmf, brf = (out["arms"]["natural"], out["arms"]["fm_frozen"],
                     out["arms"]["brain_frozen"])
    base = nat["reach_before"]
    base_succ = [base[str(sd)]["succ"] for sd in REACH_SEEDS]
    base_means = [base[str(sd)]["mean"] for sd in REACH_SEEDS]
    succ_range = max(base_succ) - min(base_succ)
    mean_range = round(max(base_means) - min(base_means), 4)
    variance = ("VARIANCE_HIGH" if succ_range >= 4 or mean_range >= 0.08
                else "VARIANCE_LOW" if succ_range <= 1 and mean_range <= 0.03
                else "VARIANCE_MID")

    def link(frozen, linked, not_needed):
        ds = round(nat["reach_after"]["succ_mean"]
                   - frozen["reach_after"]["succ_mean"], 4)
        dd = round(frozen["reach_after"]["mean_of_means"]
                   - nat["reach_after"]["mean_of_means"], 4)
        v = (linked if ds >= 2 and dd >= 0.03
             else not_needed if abs(ds) <= 1 and abs(dd) <= 0.03
             else "PARTIAL")
        return v, ds, dd

    fm_verdict, fm_ds, fm_dd = link(fmf, "FM_LINKED", "FM_NOT_NEEDED")
    br_verdict, br_ds, br_dd = link(brf, "BRAIN_LINKED",
                                    "BRAIN_NOT_NEEDED")
    nat_max = max(nat["object_counts"])
    nat_winner = int(max(range(6), key=lambda i: nat["object_counts"][i]))
    winner = ("PERSISTENT_WINNER" if nat_max >= 16
              else "PARTIAL" if nat_max >= 11 else "DIVERSIFIES")
    fmf_winner = int(max(range(6), key=lambda i: fmf["object_counts"][i]))
    rotation_fm = ("NOT_FM_DRIVEN" if fmf_winner == nat_winner and
                   abs(max(fmf["object_counts"]) - nat_max) <= 3
                   else "FM_SENSITIVE_OR_UNCLEAR")
    divergence = {k: bool((d_legacy(v) > 0) != (d_common(v) > 0))
                  for k, v in out["arms"].items()}
    out["predeclared_diagnostic"] = {
        "deltas": deltas,
        "baseline_reach_succ_by_seed": base_succ,
        "baseline_reach_mean_by_seed": base_means,
        "baseline_succ_range": succ_range,
        "baseline_mean_range": mean_range,
        "probe_variance_verdict": variance,
        "fm_verdict": fm_verdict,
        "fm_succ_mean_gain_natural_minus_frozen": fm_ds,
        "fm_dist_gain_frozen_minus_natural": fm_dd,
        "brain_verdict": br_verdict,
        "brain_succ_mean_gain_natural_minus_frozen": br_ds,
        "brain_dist_gain_frozen_minus_natural": br_dd,
        "natural_winner": nat_winner,
        "natural_winner_count": nat_max,
        "winner_verdict": winner,
        "fm_frozen_winner": fmf_winner,
        "rotation_fm_read": rotation_fm,
        "legacy_common_divergence": divergence,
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
              "reach31337", a["reach_before"]["31337"]["mean"],
              a["reach_before"]["31337"]["succ"], "->",
              a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["succ"], "/20",
              "reach3seed_succ_mean", a["reach_before"]["succ_mean"],
              "->", a["reach_after"]["succ_mean"],
              "mean_of_means", a["reach_before"]["mean_of_means"],
              "->", a["reach_after"]["mean_of_means"], flush=True)
    print("VERDICT", variance, fm_verdict, br_verdict, winner,
          "nat_winner", nat_winner, nat_max,
          "rotation_fm", rotation_fm,
          "base_succ", base_succ, "base_means", base_means,
          "fm_ds_dd", fm_ds, fm_dd, "br_ds_dd", br_ds, br_dd,
          "divergence", divergence,
          "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
