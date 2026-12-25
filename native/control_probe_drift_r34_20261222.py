#!/usr/bin/env python3
"""ADNL control round (the ~20%): clone probe-drift diagnosis, 2026-12-22.

Main individual cum 742 curiosity eps, teacher 2, after main round 34.
Round 34 anomaly: common fixed-pair probe rose 1.184685->1.516478
(+0.332, median 0.9156->1.2087, all six objects up, err_clip=0.02 active
since round 26), triggering the
predeclared >0.3 single-round jump control; STATUS directed this clone control before deciding
whether to continue main rounds. This control clones the main checkpoint
(main_checkpoint_b.npz + aux) WITHOUT advancing/resetting the main
individual (state/checkpoint files untouched, sha verified before/after)
and asks which component drifts:

  arm learn_fm : 20 curiosity eps, fixed object sequence = main round-24
                 sequence, paired rng; FM learns with err_clip=0.02 (as in main rounds)
  arm frozen_fm: identical eps/rng/brain learning, FM frozen
                 (learn_fm=False); isolates FM update vs brain drift

Measurements per arm, before/after: legacy probe (per-object), legacy
probe across 5 rng seeds (variance), common fixed-pair probe (6 objs,
1044 pairs, FM-only), reservoir-transition error (own distribution),
episode pred err / coverage / novelty / teacher dose (0 by design),
byproduct reach seed31337 20 eps.

Predeclared reading:
- probe/common worsens only in learn_fm  -> FM drift/forgetting on own
  distribution; feed back: monitor common probe in main rounds, consider
  replay-mix change as next control (do not change main curriculum yet).
- worsens in both arms                   -> brain movement-style drift
  changes probe transitions; legacy probe not a pure FM metric.
- worsens in neither                     -> round-34 rise likely
  single-episode probe variance / in-life state; keep main protocol,
  report multi-seed probe in future main rounds.
No literacy teaching (gate not met), no teacher, curiosity/reach claims
unchanged unless data say otherwise.
"""
import hashlib, json, os, sys, time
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

OUT = os.path.join(HERE, "control_probe_drift_r34_20261222.json")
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


def arm(name, learn_fm, world, objects, seq):
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux()
    cur.set_objects(objects)
    assert getattr(fm.fm, 'err_clip', None) == 0.02, getattr(fm.fm,'err_clip',None)
    res = {"learn_fm": learn_fm, "teacher_dose": 0,
           "visits_before": cur.visits.tolist(),
           "novelty_before": [round(float(x), 4) for x in cur.novelty()],
           "before": snapshot(brain, world, fm, objects)}
    # fresh brain again so probe homeostasis does not leak into training arm
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux()
    cur.set_objects(objects)
    rng = np.random.default_rng(2026123434)
    tip_all, joint_all, eps = set(), set(), []
    for i, obj in enumerate(seq):
        st = E.explore_episode(brain, world, fm, cur, obj, objects[obj],
                               rng, mode="curiosity", learn_fm=learn_fm)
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
    assert state["cumulative_curiosity_episodes"] == 742
    assert state["cumulative_teacher_dose"] == 2
    assert len(state["rounds"]) == 34
    sha_before = {"checkpoint": sha(CK), "state": sha(STATE),
                  "aux": sha(M.AUX)}
    assert sha_before["checkpoint"] == state["checkpoint_sha256"]
    seq = [e["obj"] for e in state["rounds"][-1]["episodes"]]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone probe-drift diagnosis",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_b.npz + main_individual_aux.npz",
           "object_sequence_round34": seq,
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    # baseline multi-seed probe variance on untouched clone FM
    brain = NativeBrain.load_full(CK)
    _, fm = M.load_aux()
    out["baseline"] = snapshot(brain, world, fm, objects, multi_seed=True)
    del brain, fm
    out["arms"] = {
        "learn_fm": arm("learn_fm", True, world, objects, seq),
        "frozen_fm": arm("frozen_fm", False, world, objects, seq),
    }
    out["sha_after"] = {"checkpoint": sha(CK), "state": sha(STATE),
                        "aux": sha(M.AUX)}
    out["main_untouched"] = out["sha_before"] == out["sha_after"]
    out["wall_s"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for n, a in out["arms"].items():
        print(n, "legacy", a["before"]["legacy_probe_4242"]["mean"], "->",
              a["after"]["legacy_probe_4242"]["mean"],
              "common", a["before"]["common_probe"]["mean"], "->",
              a["after"]["common_probe"]["mean"],
              "reservoir", a["before"]["reservoir_err"]["mean"], "->",
              a["after"]["reservoir_err"]["mean"],
              "ep_err", a["pred_err_mean"],
              "reach", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("baseline multiseed", out["baseline"]
          ["legacy_probe_multiseed_freshbrain"], "main_untouched",
          out["main_untouched"], "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
