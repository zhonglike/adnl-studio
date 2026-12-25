"""ADNL control round r68: anti-concentration mechanisms, clone only.

Main-chat ruling 2026-12-23 (after r67): verify score-penalty / share-cap
on clones with a changed rng; gates = original four + selection still
individual-driven and not collapsed + reach not worse. All pass -> enable
on main; fail -> close anti-concentration, keep natural selection.

Arms (clone of main_checkpoint_b + aux, 20 eps/arm, teacher 0,
err_clip=0.02, FM replay 50% unchanged, distillation paused,
paired explore rng 2026122368 -- changed from r67's 2026122367;
curiosity choice rng loaded from aux, identical at each arm start;
fresh load per arm, probe snapshot then reload so probe homeostasis
does not leak into the arm):
 natural:       status-quo cur.choose(mode="curiosity")
                (base scores, epsilon=0.1)
 score_penalty: adjusted = base - 0.08 * round_share_so_far
                (round_share = count_this_round / episodes_done, 0 at
                start); epsilon=0.1 random among all objects
 share_cap:     cap 8 picks/object/20-ep round; capped objects excluded
                from argmax and from epsilon draw; else base scores
Choice in anti arms is still the individual's own (adjusted) scores --
no forced rotation, no experimenter sequence.

Predeclared gates per anti arm vs natural (ALL must pass):
 1 common_probe mean-after < natural
 2 common mean-after on r66-unexposed {2,3,4} < natural same set
 3 legacy_probe_4242 mean-after <= natural
 4 reach mean-after <= natural reach mean + 0.02   (original gate)
 5 selection individual-driven, not collapsed: >=4 distinct objects,
   max count <=10/20, and every non-epsilon pick is argmax of the
   arm's adjusted scores (verified from the choice log)
 6 reach not worse (stricter, per ruling): reach mean <= natural mean
   AND reach succ >= natural succ
Decision: a mechanism passing all gates is enabled on the main
individual from the next main round; if neither passes,
anti-concentration is closed and natural selection retained.
Main individual NOT advanced/reset this round; sha verified before/after.
n=1 clone, single paired rng: descriptive, not confirmatory.
"""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "68")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from curiosity import Curiosity
from exp_round2_20261219 import run
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_anticoncentration_r68_20261223.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122368
PENALTY_K = 0.08
CAP = 8
UNEXPOSED = (2, 3, 4)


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


def choose_arm(cur, arm, counts, done):
    """Return (obj, log). Mirrors Curiosity.choose rng draw pattern."""
    base = cur.scores()
    if arm == "score_penalty":
        share = counts / done if done else np.zeros(6)
        adj = base - PENALTY_K * share
        allowed = list(range(6))
    elif arm == "share_cap":
        adj = base.copy()
        allowed = [o for o in range(6) if counts[o] < CAP]
        for o in range(6):
            if o not in allowed:
                adj[o] = -np.inf
    else:
        adj = base.copy()
        allowed = list(range(6))
    eps_draw = float(cur.rng.random())
    if eps_draw < 0.1:
        obj = int(allowed[int(cur.rng.integers(len(allowed)))]) \
            if arm == "share_cap" else int(cur.rng.integers(6))
        kind = "epsilon"
    else:
        obj = int(np.argmax(adj))
        kind = "argmax"
    cur.choice_log.append(obj)
    log = {"kind": kind, "eps_draw": round(eps_draw, 6),
           "base_scores": [round(float(x), 6) for x in base],
           "adjusted_scores": [None if not np.isfinite(x)
                               else round(float(x), 6) for x in adj],
           "allowed": allowed,
           "argmax_adjusted": int(np.argmax(adj))}
    return obj, log


def arm_run(name, world, objects):
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux()
    cur.set_objects(objects)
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
    cur, fm = M.load_aux()
    cur.set_objects(objects)
    assert getattr(fm.fm, "err_clip", None) == 0.02
    rng = np.random.default_rng(PAIRED_RNG)
    tip_all, joint_all, eps = set(), set(), []
    counts = np.zeros(6, int)
    for i in range(EPISODES):
        if name == "natural":
            # status quo exactly; log scores for gate-5 style audit
            base = cur.scores()
            obj = cur.choose(mode="curiosity")
            clog = {"kind": "status_quo_choose",
                    "base_scores": [round(float(x), 6) for x in base],
                    "argmax_base": int(np.argmax(base))}
        else:
            obj, clog = choose_arm(cur, name, counts, i)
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


def gates(anti, nat):
    non_eps_argmax = all(
        e["obj"] == e["choice"]["argmax_adjusted"]
        for e in anti["episodes"] if e["choice"]["kind"] == "argmax")
    g = {
        "1_common_lt_natural":
            anti["after"]["common_probe"]["mean"]
            < nat["after"]["common_probe"]["mean"],
        "2_unexposed234_lt_natural":
            anti["after"]["common_unexposed_234_mean"]
            < nat["after"]["common_unexposed_234_mean"],
        "3_legacy_le_natural":
            anti["after"]["legacy_probe_4242"]["mean"]
            <= nat["after"]["legacy_probe_4242"]["mean"],
        "4_reach_not_worse_by_gt_002":
            anti["byproduct_reach_31337"]["mean"]
            <= nat["byproduct_reach_31337"]["mean"] + 0.02,
        "5_selection_individual_not_collapsed":
            bool(anti["distinct_objects"] >= 4
                 and anti["max_count"] <= 10 and non_eps_argmax),
        "5_detail": {"distinct": anti["distinct_objects"],
                     "max_count": anti["max_count"],
                     "non_epsilon_argmax_verified": bool(non_eps_argmax),
                     "epsilon_picks": anti["epsilon_picks"]},
        "6_reach_not_worse":
            bool(anti["byproduct_reach_31337"]["mean"]
                 <= nat["byproduct_reach_31337"]["mean"]
                 and anti["byproduct_reach_31337"]["succ"]
                 >= nat["byproduct_reach_31337"]["succ"]),
    }
    g["all"] = all(v for k, v in g.items() if k != "5_detail")
    return g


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
    out = {"experiment": "control clone anti-concentration: natural vs "
                         "score_penalty(k=0.08 round share) vs "
                         "share_cap(8/20), paired rng 2026122368",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_b.npz + main_individual_aux.npz",
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    out["arms"] = {n: arm_run(n, world, objects)
                   for n in ("natural", "score_penalty", "share_cap")}
    nat = out["arms"]["natural"]
    out["predeclared_gates"] = {
        n: gates(out["arms"][n], nat)
        for n in ("score_penalty", "share_cap")}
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
              "unexp234", a["before"]["common_unexposed_234_mean"], "->",
              a["after"]["common_unexposed_234_mean"],
              "reach", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["median"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("gates", json.dumps(out["predeclared_gates"]),
          "main_untouched", out["main_untouched"],
          "wall_s", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
