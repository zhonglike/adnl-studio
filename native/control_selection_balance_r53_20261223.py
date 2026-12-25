#!/usr/bin/env python3
"""ADNL control round (~20%): selection concentration vs balanced exposure r53.

After main round 52 (cum 1106 curiosity eps, teacher dose 6, alpha sequence
exhausted at 0.0). Recent main rounds show LP-driven object concentration
(obj5 x19, obj1 x20, obj3 x15 in rounds 48/50/52) with narrow coverage and
byproduct reach success unstable (2/20 round 51, 0/20 round 52). STATUS
round-52 entry directed next round to the ~20% clone control. This clones
main_checkpoint_b.npz + aux WITHOUT advancing/resetting the main individual
(sha verified before/after) and asks whether concentration is functional:

  arm natural  : 20 eps, object chosen each episode by cur.choose()
                 (LP + novelty score, eps=0.1), as in main rounds
  arm balanced : 20 eps, fixed round-robin 0,1,2,3,4,5,... (each obj 3-4x)
Both arms: paired explore rng seed, FM learns (err_clip=0.02), teacher 0,
intrinsic reward mode="curiosity" in both (only object selection differs).

Measurements per arm, before/after: legacy probe (per-object, seed4242),
common fixed-pair probe (6 objs, 1044 pairs, FM-only), reservoir error,
episode pred err / coverage / novelty / scores, byproduct reach 31337 20eps.
Baseline also: legacy probe across 5 rng seeds (variance reference).

Predeclared reading:
- balanced common-probe-after lower AND reach mean not worse than natural
  -> concentration costs generalisation; feed back: next control tests a
     diversity floor in selection; do NOT change main curriculum yet.
- natural better on both common probe and reach
  -> concentration is functional at this stage; keep main protocol.
- mixed / within probe variance -> no curriculum change; keep monitoring.
Single clone, single paired rng: any conclusion is provisional.
No literacy teaching (gate not met), no teacher, reach/curiosity claims
unchanged unless data say otherwise.
"""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "53")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from curiosity import Curiosity
from exp_round2_20261219 import run
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_selection_balance_r53_20261223.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
STATE = os.path.join(HERE, "main_individual_state.json")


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


def snapshot(brain, world, fm, objects, multi_seed=False):
    snap = {"legacy_probe_4242": legacy_probe_by_obj(brain, world, fm, objects),
            "common_probe": E.common_probe(fm),
            "reservoir_err": reservoir_err(fm)}
    if multi_seed:
        vals = []
        for s in (4242, 4243, 4244, 4245, 4246):
            b = NativeBrain.load_full(CK)
            vals.append(legacy_probe_by_obj(b, world, fm, objects, seed=s)["mean"])
            del b
        snap["legacy_probe_multiseed_freshbrain"] = {
            "seeds": [4242, 4243, 4244, 4245, 4246], "means": vals,
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals)), 6)}
    return snap


def arm(name, selection, world, objects):
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux()
    cur.set_objects(objects)
    assert getattr(fm.fm, 'err_clip', None) == 0.02, getattr(fm.fm, 'err_clip', None)
    res = {"selection": selection, "teacher_dose": 0,
           "visits_before": cur.visits.tolist(),
           "novelty_before": [round(float(x), 4) for x in cur.novelty()],
           "scores_before": [round(float(x), 4) for x in cur.scores()],
           "before": snapshot(brain, world, fm, objects)}
    # fresh brain/cur/fm again so probe homeostasis does not leak into arm
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux()
    cur.set_objects(objects)
    rng = np.random.default_rng(2026122353)
    balanced_seq = [i % 6 for i in range(20)]
    tip_all, joint_all, eps = set(), set(), []
    for i in range(20):
        obj = cur.choose(mode="curiosity") if selection == "natural" \
            else balanced_seq[i]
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
    counts = [int(sum(1 for e in eps if e["obj"] == o)) for o in range(6)]
    res.update({
        "episodes": eps,
        "object_counts": counts,
        "pred_err_mean": round(float(np.mean(errs)), 6),
        "pred_err_first5": round(float(np.mean(errs[:5])), 6),
        "pred_err_last5": round(float(np.mean(errs[-5:])), 6),
        "explore_min_dist_mean": round(float(np.mean(
            [e["min_dist"] for e in eps])), 4),
        "tip_coverage": round(len(tip_all) / 100.0, 3),
        "joint_coverage": round(len(joint_all) / 64.0, 3),
        "visits_after": cur.visits.tolist(),
        "novelty_after": [round(float(x), 4) for x in cur.novelty()],
        "scores_after": [round(float(x), 4) for x in cur.scores()],
        "fm_diagnostics": fm.diagnostics(),
        "after": snapshot(brain, world, fm, objects),
        "byproduct_reach_31337": run(brain, world, 20, 31337,
                                     gain=E.GAIN_EFF, learn=False),
    })
    return res


def main():
    t0 = time.time()
    state = json.load(open(STATE))
    assert state["checkpoint"] == "main_checkpoint_b.npz"
    assert state["cumulative_curiosity_episodes"] == 1106
    assert state["cumulative_teacher_dose"] == 6
    assert len(state["rounds"]) == 52
    sha_before = {"checkpoint_a": sha(os.path.join(HERE, "main_checkpoint_a.npz")),
                  "checkpoint_b": sha(CK), "state": sha(STATE),
                  "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone selection concentration vs balanced",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_b.npz + main_individual_aux.npz",
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    brain = NativeBrain.load_full(CK)
    _, fm = M.load_aux()
    out["baseline"] = snapshot(brain, world, fm, objects, multi_seed=True)
    del brain, fm
    out["arms"] = {
        "natural": arm("natural", "natural", world, objects),
        "balanced": arm("balanced", "balanced", world, objects),
    }
    out["sha_after"] = {"checkpoint_a": sha(os.path.join(HERE, "main_checkpoint_a.npz")),
                        "checkpoint_b": sha(CK), "state": sha(STATE),
                        "aux": sha(M.AUX)}
    out["main_untouched"] = out["sha_before"] == out["sha_after"]
    out["wall_s"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for n, a in out["arms"].items():
        print(n, "counts", a["object_counts"],
              "legacy", a["before"]["legacy_probe_4242"]["mean"], "->",
              a["after"]["legacy_probe_4242"]["mean"],
              "common", a["before"]["common_probe"]["mean"], "->",
              a["after"]["common_probe"]["mean"],
              "reservoir", a["before"]["reservoir_err"]["mean"], "->",
              a["after"]["reservoir_err"]["mean"],
              "ep_err", a["pred_err_mean"],
              "cov", a["tip_coverage"], a["joint_coverage"],
              "reach", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("baseline multiseed", out["baseline"]
          ["legacy_probe_multiseed_freshbrain"], "main_untouched",
          out["main_untouched"], "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
