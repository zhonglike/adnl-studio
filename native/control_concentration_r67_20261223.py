"""ADNL control round r67: does obj0 concentration accelerate forgetting?

Predeclared 2026-12-23 19:42 CST round (STATUS r66 next step: main ran
r62-r66 five rounds, ~20% clone control on probe->reach conversion /
forgetting side). r66: selection obj0x17+obj5x2+obj1x1, common probe
1.032852->1.141751 (all six objects up), reach 0.4254m 1/20 (r65 6/20
not replicated). Question: is concentrated exposure alone sufficient to
raise common-probe error on unexposed objects and worsen reach, vs
balanced exposure from the same clone?

Arms (clone of main_checkpoint_b + aux, 20 eps/arm, teacher 0,
err_clip=0.02, FM replay 50% unchanged, distillation paused,
paired explore rng 2026122367, fresh load per arm):
 concentrated: forced r66 curiosity sequence [0,1,0,0,0,0,0,0,0,0,5,
               0,0,0,0,0,5,0,0,0] (teacher ep excluded)
 balanced:     forced rotation [5,2,3,4,0,1] x3 + [5,2]
               (counts obj5/obj2 x4, others x3; starts at least-visited)
Predeclared gates (concentration-harm supported iff ALL):
 1 balanced common_probe mean-after < concentrated
 2 balanced common mean-after on concentrated-unexposed {2,3,4}
   < concentrated same set
 3 balanced legacy_probe_4242 mean-after <= concentrated
 4 balanced reach mean-after <= concentrated reach mean + 0.02
All pass -> anti-concentration is a candidate for main-chat decision,
NOT auto-applied to main curriculum. Any fail -> concentration alone
does not explain r66 probe rise / reach fall; keep curriculum.
Main individual NOT advanced/reset; sha verified before/after.
n=1 clone, single paired rng: descriptive, not confirmatory.
"""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "67")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from curiosity import Curiosity
from exp_round2_20261219 import run
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_concentration_r67_20261223.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122367
SEQS = {
    "concentrated_r66seq": [0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
                            5, 0, 0, 0, 0, 0, 5, 0, 0, 0],
    "balanced_rotation": [5, 2, 3, 4, 0, 1] * 3 + [5, 2],
}
UNEXPOSED = (2, 3, 4)  # never chosen in concentrated arm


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


def subset_mean(common, objs):
    return round(float(np.mean(
        [common["by_object"][str(o)]["mean"] for o in objs])), 6)


def snapshot(brain, world, fm, objects):
    cp = E.common_probe(fm)
    return {"legacy_probe_4242": legacy_probe_by_obj(brain, world, fm, objects),
            "common_probe": cp,
            "common_unexposed_234_mean": subset_mean(cp, UNEXPOSED),
            "common_exposed_015_mean": subset_mean(cp, (0, 1, 5)),
            "reservoir_err": reservoir_err(fm)}


def arm(name, seq, world, objects):
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux()
    cur.set_objects(objects)
    assert getattr(fm.fm, "err_clip", None) == 0.02
    res = {"sequence": seq, "teacher_dose": 0, "paired_rng": PAIRED_RNG,
           "visits_before": cur.visits.tolist(),
           "novelty_before": [round(float(x), 4) for x in cur.novelty()],
           "scores_before": [round(float(x), 4) for x in cur.scores()],
           "fm_counts_before": {"n_seen": fm.n_seen, "n_online": fm.n_online,
                                "n_replay": fm.n_replay},
           "before": snapshot(brain, world, fm, objects)}
    # fresh brain/cur/fm again so probe homeostasis does not leak into arm
    del brain, cur, fm
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux()
    cur.set_objects(objects)
    assert getattr(fm.fm, "err_clip", None) == 0.02
    rng = np.random.default_rng(PAIRED_RNG)
    tip_all, joint_all, eps = set(), set(), []
    for i, obj in enumerate(seq):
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
        "object_counts": [int(sum(1 for e in eps if e["obj"] == o))
                          for o in range(6)],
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
        "fm_counts_after": {"n_seen": fm.n_seen, "n_online": fm.n_online,
                            "n_replay": fm.n_replay},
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
    assert state["cumulative_curiosity_episodes"] == 1395
    assert state["cumulative_teacher_dose"] == 15
    assert len(state["rounds"]) == 66
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone concentration (r66 forced seq) vs "
                         "balanced rotation, paired rng 2026122367",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_b.npz + main_individual_aux.npz",
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    brain = NativeBrain.load_full(CK)
    _, fm = M.load_aux()
    out["baseline"] = snapshot(brain, world, fm, objects)
    del brain, fm
    out["arms"] = {n: arm(n, s, world, objects) for n, s in SEQS.items()}
    conc = out["arms"]["concentrated_r66seq"]
    bal = out["arms"]["balanced_rotation"]
    out["predeclared_gate"] = {
        "balanced_common_lt_concentrated":
            bal["after"]["common_probe"]["mean"]
            < conc["after"]["common_probe"]["mean"],
        "balanced_unexposed234_lt_concentrated":
            bal["after"]["common_unexposed_234_mean"]
            < conc["after"]["common_unexposed_234_mean"],
        "balanced_legacy_le_concentrated":
            bal["after"]["legacy_probe_4242"]["mean"]
            <= conc["after"]["legacy_probe_4242"]["mean"],
        "balanced_reach_not_worse_by_gt_002":
            bal["byproduct_reach_31337"]["mean"]
            <= conc["byproduct_reach_31337"]["mean"] + 0.02,
    }
    out["predeclared_gate"]["all"] = all(out["predeclared_gate"].values())
    out["sha_after"] = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                        "state": sha(STATE), "aux": sha(M.AUX)}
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
              "unexp234", a["before"]["common_unexposed_234_mean"], "->",
              a["after"]["common_unexposed_234_mean"],
              "reach", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("gate", out["predeclared_gate"],
          "main_untouched", out["main_untouched"],
          "wall_s", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
