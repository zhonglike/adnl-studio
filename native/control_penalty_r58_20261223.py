#!/usr/bin/env python3
"""ADNL control round (~20%) r58: selection-concentration penalty clone test.

After main round 57 (cum 1207 curiosity eps, teacher dose 7). Main rounds
53-57 followed control r53; selection re-concentrated (r57 obj2 x18/20) and
common probe rose 0.888->1.033. STATUS r57 directed: clone-test a selection
concentration penalty / balanced curriculum causal effect on common probe,
without touching the main individual (sha verified before/after).

Arms (clone of main_checkpoint_a.npz + aux, 20 eps each, paired explore rng,
FM learns err_clip=0.02, teacher 0, intrinsic reward mode="curiosity"):
  natural_argmax : obj = argmax(cur.scores()) each episode (deterministic;
                   main rounds add eps=0.1 in choose(), removed here in BOTH
                   arms so only the penalty differs)
  penalty        : obj = argmax(cur.scores() - 0.01 * arm_counts_so_far)
                   (0.01/pick within-arm concentration penalty; score scale
                   ~0.05-0.11, so ~5 picks costs ~0.05)

Predeclared reading:
- penalty common-probe-after lower than natural AND reach mean not worse
  -> penalty is a candidate diversity floor for main curriculum decision
     (main-chat/owner routing; do NOT auto-change main protocol on n=1)
- natural better on both common probe and reach -> keep main protocol
- mixed -> no curriculum change; keep monitoring
Single clone, single paired rng: provisional. No literacy (gate not met),
no teacher, curiosity/reach claims unchanged unless data say otherwise.
"""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "58")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from curiosity import Curiosity
from exp_round2_20261219 import run
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_penalty_r58_20261223.json")
CK = os.path.join(HERE, "main_checkpoint_a.npz")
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
    rng = np.random.default_rng(2026122358)
    arm_counts = np.zeros(6, int)
    tip_all, joint_all, eps = set(), set(), []
    for i in range(20):
        if selection == "natural":
            obj = int(np.argmax(cur.scores()))
        else:
            obj = int(np.argmax(cur.scores() - 0.01 * arm_counts))
        arm_counts[obj] += 1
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
    assert state["checkpoint"] == "main_checkpoint_a.npz"
    assert state["cumulative_curiosity_episodes"] == 1207
    assert state["cumulative_teacher_dose"] == 7
    assert len(state["rounds"]) == 57
    sha_before = {"checkpoint_a": sha(os.path.join(HERE, "main_checkpoint_a.npz")),
                  "checkpoint_b": sha(CK), "state": sha(STATE),
                  "aux": sha(M.AUX)}
    assert sha_before["checkpoint_a"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone selection concentration penalty 0.01/pick vs natural argmax",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_a.npz + main_individual_aux.npz",
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    brain = NativeBrain.load_full(CK)
    _, fm = M.load_aux()
    out["baseline"] = snapshot(brain, world, fm, objects, multi_seed=True)
    del brain, fm
    out["arms"] = {
        "natural": arm("natural", "natural", world, objects),
        "penalty": arm("penalty", "penalty", world, objects),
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
