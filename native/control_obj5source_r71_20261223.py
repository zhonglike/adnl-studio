"""ADNL control round r71: obj5 concentration source check, clone only.

STATUS after main r70: r69 chose obj5 19/20, r70 obj5 13/20 (+obj4 5);
common-probe obj5 subitem rose 0.779406 -> 1.030751 during r70 and
byproduct reach fell to 0.4798m 0/20. Question: are concentrated obj5
exposure, obj5-probe rise and reach-zero the same source?

Arms (clone of main_checkpoint_b + aux, 20 eps/arm, teacher 0,
err_clip=0.02, FM replay unchanged, distillation paused,
paired explore rng 2026122371; curiosity choice rng loaded from aux,
identical at each arm start; fresh load per arm, probe snapshot then
reload so probe homeostasis does not leak into the arm):
 natural:       status-quo cur.choose(mode="curiosity")
 forced_obj5:   obj5 every episode (diagnostic dose arm only;
                NOT a proposed selection mechanism)
 obj5_excluded: obj5 excluded from argmax and epsilon draw; rest is
                the individual's own scores (diagnostic only;
                anti-concentration stays closed, not reopened)

Predeclared diagnostic criteria (descriptive, n=1 clone, one paired rng):
 exposure-source SUPPORTED iff forced_obj5 delta(common obj5 mean)
   > natural delta AND > obj5_excluded delta, AND forced reach mean
   > both other arms' reach means (worse), succ <= both.
 NOT SUPPORTED iff forced delta(common obj5) <= obj5_excluded delta
   AND forced reach mean <= obj5_excluded reach mean.
 Otherwise MIXED / inconclusive.
Main individual NOT advanced/reset; sha verified before/after.
"""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "71")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from curiosity import Curiosity
from exp_round2_20261219 import run
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_obj5source_r71_20261223.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122371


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


def choose_excluded(cur):
    base = cur.scores()
    adj = base.copy(); adj[5] = -np.inf
    allowed = [0, 1, 2, 3, 4]
    eps_draw = float(cur.rng.random())
    if eps_draw < 0.1:
        obj = int(allowed[int(cur.rng.integers(len(allowed)))])
        kind = "epsilon"
    else:
        obj = int(np.argmax(adj)); kind = "argmax"
    cur.choice_log.append(obj)
    return obj, {"kind": kind, "eps_draw": round(eps_draw, 6),
                 "base_scores": [round(float(x), 6) for x in base],
                 "argmax_adjusted": int(np.argmax(adj))}


def arm_run(name, world, objects):
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux(); cur.set_objects(objects)
    assert getattr(fm.fm, "err_clip", None) == 0.02
    res = {"teacher_dose": 0, "paired_rng": PAIRED_RNG,
           "visits_before": cur.visits.tolist(),
           "novelty_before": [round(float(x), 4) for x in cur.novelty()],
           "scores_before": [round(float(x), 4) for x in cur.scores()],
           "fm_counts_before": {"n_seen": fm.n_seen, "n_online": fm.n_online,
                                "n_replay": fm.n_replay},
           "before": snapshot(brain, world, fm, objects)}
    del brain, cur, fm
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux(); cur.set_objects(objects)
    assert getattr(fm.fm, "err_clip", None) == 0.02
    rng = np.random.default_rng(PAIRED_RNG)
    tip_all, joint_all, eps = set(), set(), []
    counts = np.zeros(6, int)
    for i in range(EPISODES):
        if name == "natural":
            base = cur.scores()
            obj = cur.choose(mode="curiosity")
            clog = {"kind": "status_quo_choose",
                    "base_scores": [round(float(x), 6) for x in base],
                    "argmax_base": int(np.argmax(base))}
        elif name == "forced_obj5":
            base = cur.scores(); obj = 5
            cur.choice_log.append(obj)
            clog = {"kind": "forced_diagnostic",
                    "base_scores": [round(float(x), 6) for x in base],
                    "argmax_base": int(np.argmax(base))}
        else:
            obj, clog = choose_excluded(cur)
        counts[obj] += 1
        st = E.explore_episode(brain, world, fm, cur, obj, objects[obj],
                               rng, mode="curiosity", learn_fm=True)
        cur.observe_episode(obj, st["mean_pred_err"])
        tip_all |= st.pop("tip_cells"); joint_all |= st.pop("joint_cells")
        eps.append({"obj": int(obj), "choice": clog,
                    "mean_pred_err": round(float(st["mean_pred_err"]), 6),
                    "min_dist": st["min_dist"], "final_dist": st["final_dist"]})
        print(f"{name} ep{i+1}/20 obj{obj} err{st['mean_pred_err']:.4f}",
              flush=True)
    errs = [e["mean_pred_err"] for e in eps]
    res.update({
        "episodes": eps,
        "sequence": [e["obj"] for e in eps],
        "object_counts": [int(c) for c in counts],
        "distinct_objects": int(sum(1 for c in counts if c > 0)),
        "max_count": int(counts.max()),
        "epsilon_picks": int(sum(1 for e in eps
                                 if e["choice"].get("kind") == "epsilon")),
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
    assert state["cumulative_curiosity_episodes"] == 1478
    assert state["cumulative_teacher_dose"] == 18
    assert len(state["rounds"]) == 70
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone r71 obj5-source: natural vs "
                         "forced_obj5 vs obj5_excluded, paired rng 2026122371",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "round": 71,
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_b.npz + main_individual_aux.npz",
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    out["arms"] = {n: arm_run(n, world, objects)
                   for n in ("natural", "forced_obj5", "obj5_excluded")}
    def d_obj5(a):
        return round(a["after"]["common_probe"]["by_object"]["5"]["mean"]
                     - a["before"]["common_probe"]["by_object"]["5"]["mean"], 6)
    def d_common(a):
        return round(a["after"]["common_probe"]["mean"]
                     - a["before"]["common_probe"]["mean"], 6)
    nat, forced, excl = (out["arms"][k] for k in
                         ("natural", "forced_obj5", "obj5_excluded"))
    deltas = {k: {"delta_common_obj5": d_obj5(v), "delta_common": d_common(v),
                  "reach_mean": v["byproduct_reach_31337"]["mean"],
                  "reach_median": v["byproduct_reach_31337"]["median"],
                  "reach_succ": v["byproduct_reach_31337"]["succ"]}
              for k, v in out["arms"].items()}
    supported = bool(d_obj5(forced) > d_obj5(nat)
                     and d_obj5(forced) > d_obj5(excl)
                     and forced["byproduct_reach_31337"]["mean"]
                     > nat["byproduct_reach_31337"]["mean"]
                     and forced["byproduct_reach_31337"]["mean"]
                     > excl["byproduct_reach_31337"]["mean"]
                     and forced["byproduct_reach_31337"]["succ"]
                     <= nat["byproduct_reach_31337"]["succ"]
                     and forced["byproduct_reach_31337"]["succ"]
                     <= excl["byproduct_reach_31337"]["succ"])
    not_supported = bool(d_obj5(forced) <= d_obj5(excl)
                         and forced["byproduct_reach_31337"]["mean"]
                         <= excl["byproduct_reach_31337"]["mean"])
    out["predeclared_diagnostic"] = {
        "deltas": deltas,
        "verdict": ("SUPPORTED" if supported else
                    "NOT_SUPPORTED" if not_supported else "MIXED"),
        "note": "n=1 clone, single paired rng; descriptive, not confirmatory. "
                "Forced/excluded arms are diagnostics only; anti-concentration "
                "and replay-ratio stay closed, main selection unchanged."}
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
              "obj5", a["before"]["common_probe"]["by_object"]["5"]["mean"],
              "->", a["after"]["common_probe"]["by_object"]["5"]["mean"],
              "reach", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["median"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("diagnostic", json.dumps(out["predeclared_diagnostic"]),
          "main_untouched", out["main_untouched"],
          "wall_s", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
