"""ADNL control round r150 (overall): curiosity satiation A/B +
env-v2 minimal generalisation probe, clone only.

Context: main r146-r149 (script 131-134, cum 2791, teacher 51)
after clone r145. Selection winner rotated obj4->obj2->obj1/2,
still whole-segment concentration; reach31337 1,2,4,2 /20.
Owner 2026-12-25 asked how to make the main individual smarter;
plan docs/intelligence-upgrade-plan-20261225.md: clone-first,
curiosity satiation (same-object consecutive picks yield less)
A/B with predeclared gates, env v2 minimal task family.
This round implements ONLY the satiation choice-score change on
clones + a novel-position (wide) reach generalisation probe.
Moving-target / occlusion-memory tasks are NOT implemented here
(no fake claim); they remain next env-v2 step.

Arms (clone main_checkpoint_b+aux after main script round 134,
20 eps/arm, teacher 0, paired episode rng 2026122550,
SEED=34 common 1044 pairs):
 natural    status quo curiosity choice
 satiation  score' = score - 0.03 * (count of obj in last 5
            choices); eps=0.1 random draw identical mechanism
 random     uniform choice (diversity ceiling reference)
Predeclared gates (n=1 clone, one paired rng, descriptive):
 - entropy: H(satiation) >= H(natural)+0.3 and max share
   satiation <= 12/20  -> SATIATION_LOOSENS; max>=16 ->
   SATIATION_FAILS_TO_LOOSEN; else SATIATION_PARTIAL.
 - probe cost: delta_common(satiation)-delta_common(natural)
   <= +0.02 -> NO_PROBE_COST; >= +0.05 -> PROBE_COST; else
   PROBE_AMBIGUOUS. Same vs random reported.
 - reach31337 + wide777001 (novel positions): satiation succ
   sum >= natural sum and mean sum <= natural+0.03 ->
   NO_REACH_COST; succ sum <= natural-3 -> REACH_COST; else
   REACH_AMBIGUOUS.
 - overall migration candidate ONLY if SATIATION_LOOSENS and
   NO_PROBE_COST and not REACH_COST; even then needs a second
   paired rng / fresh clone replication before touching main.
Main NOT advanced/reset; a/b/state/aux sha verified before/after.
err_clip=0.02, replay 50%, distillation paused, teacher 0.
"""
import gc, hashlib, json, math, os, sys, time
os.environ.setdefault("SEED", "34")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
import main_individual as M
import control_obj4concentration_r145_20261225 as C145
from core import NativeBrain
from exp_round2_20261219 import run
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_satiation_r150_20261225.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122550
ARMS = ("natural", "satiation", "random")
SATIATION_PENALTY = 0.03
SATIATION_WINDOW = 5


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def choose_satiation(cur, history):
    if cur.rng.random() < 0.1:
        obj = int(cur.rng.integers(cur.n_obj))
    else:
        s = cur.scores().astype(float).copy()
        recent = history[-SATIATION_WINDOW:]
        for o in range(cur.n_obj):
            s[o] -= SATIATION_PENALTY * recent.count(o)
        obj = int(np.argmax(s))
    cur.choice_log.append(obj)
    return obj


def entropy(counts):
    p = np.asarray(counts, float)
    p = p[p > 0] / p.sum()
    return round(float(-(p * np.log(p)).sum()), 4)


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
           "before": C145.snapshot(brain, world, fm, objects),
           "reach_wide_before": run(brain, world, 20, 777001,
                                    gain=E.GAIN_EFF, learn=False, wide=True)}
    del brain, cur, fm; gc.collect()
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux(); cur.set_objects(objects)
    assert getattr(fm.fm, "err_clip", None) == 0.02
    rng = np.random.default_rng(PAIRED_RNG)
    tip_all, joint_all, eps, history = set(), set(), [], []
    counts = np.zeros(6, int)
    for i in range(EPISODES):
        if name == "natural":
            obj = cur.choose(mode="curiosity")
        elif name == "satiation":
            obj = choose_satiation(cur, history)
        else:
            obj = cur.choose(mode="random")
        history.append(obj); counts[obj] += 1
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
        "episodes": eps, "sequence": history,
        "object_counts": [int(c) for c in counts],
        "selection_entropy": entropy(counts),
        "max_share_count": int(counts.max()),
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
        "after": C145.snapshot(brain, world, fm, objects),
        "byproduct_reach_31337": run(brain, world, 20, 31337,
                                     gain=E.GAIN_EFF, learn=False),
        "reach_wide_777001": run(brain, world, 20, 777001,
                                 gain=E.GAIN_EFF, learn=False, wide=True),
    })
    del brain, cur, fm; gc.collect()
    return res


def main():
    t0 = time.time()
    state = json.load(open(STATE))
    assert state["checkpoint"] == "main_checkpoint_b.npz"
    assert state["cumulative_curiosity_episodes"] == 2791
    assert state["cumulative_teacher_dose"] == 51
    assert len(state["rounds"]) == 134
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World(); objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone r150 curiosity satiation A/B "
           "(natural vs satiation 0.03xlast5 vs random) + wide "
           "novel-position reach probe, paired rng 2026122550",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"), "round": 150,
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": 2791, "main_teacher_dose": 51,
           "clone_source": "main_checkpoint_b.npz + main_individual_aux.npz",
           "common_pairs": len(E.COMMON_PAIRS), "sha_before": sha_before}
    partial_path = OUT.replace(".json", "_partial.json")
    out["arms"] = {}
    if os.path.exists(partial_path):
        try:
            prev = json.load(open(partial_path))
            if prev.get("sha_before") == sha_before:
                out["arms"] = prev.get("arms", {})
                print("resuming arms", list(out["arms"]), flush=True)
        except Exception as e:
            print("partial unreadable, rerun all", e, flush=True)
    for n in ARMS:
        if n in out["arms"]:
            continue
        out["arms"][n] = arm_run(n, world, objects)
        with open(partial_path, "w") as f:
            json.dump({"sha_before": sha_before, "arms": out["arms"]}, f,
                      ensure_ascii=False)
        print("partial saved", n, flush=True)
    out["arms"] = {n: out["arms"][n] for n in ARMS}

    def d_common(a):
        return round(a["after"]["common_probe"]["mean"]
                     - a["before"]["common_probe"]["mean"], 6)
    nat, sat, rnd = (out["arms"][k] for k in ARMS)
    if (sat["selection_entropy"] >= nat["selection_entropy"] + 0.3
            and sat["max_share_count"] <= 12):
        loosen = "SATIATION_LOOSENS"
    elif sat["max_share_count"] >= 16:
        loosen = "SATIATION_FAILS_TO_LOOSEN"
    else:
        loosen = "SATIATION_PARTIAL"

    def probe_verdict(a, b):
        d = round(d_common(a) - d_common(b), 6)
        return ("NO_PROBE_COST" if d <= 0.02 else
                "PROBE_COST" if d >= 0.05 else "PROBE_AMBIGUOUS"), d
    pv_nat, pv_nat_d = probe_verdict(sat, nat)
    pv_rnd, pv_rnd_d = probe_verdict(sat, rnd)

    def reach_sum(a):
        return (a["byproduct_reach_31337"]["succ"]
                + a["reach_wide_777001"]["succ"],
                round(a["byproduct_reach_31337"]["mean"]
                      + a["reach_wide_777001"]["mean"], 4))
    ss, sm = reach_sum(sat); ns, nm = reach_sum(nat)
    if ss >= ns and sm <= nm + 0.03:
        reach_v = "NO_REACH_COST"
    elif ss <= ns - 3:
        reach_v = "REACH_COST"
    else:
        reach_v = "REACH_AMBIGUOUS"
    candidate = bool(loosen == "SATIATION_LOOSENS"
                     and pv_nat == "NO_PROBE_COST"
                     and reach_v != "REACH_COST")
    out["predeclared_diagnostic"] = {
        "delta_common": {k: d_common(v) for k, v in out["arms"].items()},
        "delta_common_by_object": {
            k: {str(o): round(v["after"]["common_probe"]["by_object"][str(o)]["mean"]
                              - v["before"]["common_probe"]["by_object"][str(o)]["mean"], 6)
                for o in range(6)} for k, v in out["arms"].items()},
        "selection_entropy": {k: v["selection_entropy"]
                              for k, v in out["arms"].items()},
        "max_share_count": {k: v["max_share_count"]
                            for k, v in out["arms"].items()},
        "loosen_verdict": loosen,
        "probe_vs_natural": pv_nat, "probe_vs_natural_delta": pv_nat_d,
        "probe_vs_random": pv_rnd, "probe_vs_random_delta": pv_rnd_d,
        "reach_succ_sum_sat_nat": [ss, ns],
        "reach_mean_sum_sat_nat": [sm, nm],
        "reach_verdict": reach_v,
        "migration_candidate": candidate,
        "note": "n=1 clone, single paired rng; descriptive, not "
                "confirmatory. Even if migration_candidate, requires "
                "second paired rng replication before any main change. "
                "Wide reach = novel positions only; moving/occlusion "
                "tasks not implemented this round. Main selection, "
                "replay 50%, err_clip=0.02 unchanged; distillation "
                "paused; teacher 0 in all arms."}
    out["sha_after"] = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                        "state": sha(STATE), "aux": sha(M.AUX)}
    out["main_untouched"] = out["sha_before"] == out["sha_after"]
    out["wall_s"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for n, a in out["arms"].items():
        print(n, "counts", a["object_counts"], "H", a["selection_entropy"],
              "seq", a["sequence"],
              "common", a["before"]["common_probe"]["mean"], "->",
              a["after"]["common_probe"]["mean"],
              "reach31337", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["median"],
              a["byproduct_reach_31337"]["succ"], "/20",
              "wide777001", a["reach_wide_777001"]["mean"],
              a["reach_wide_777001"]["median"],
              a["reach_wide_777001"]["succ"], "/20",
              "cov", a["tip_coverage"], a["joint_coverage"],
              "err", a["pred_err_mean"], flush=True)
    print("VERDICT", loosen, pv_nat, pv_nat_d, pv_rnd, pv_rnd_d, reach_v,
          "candidate", candidate, "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
