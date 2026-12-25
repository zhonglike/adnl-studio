"""ADNL control round r63: replay75 replication per main-chat ruling 2026-12-23.

r62 (forced r61 sequence, paired rng 2026122362) passed original 3 gates
but legacy probe moved opposite. Ruling: replicate with CHANGED rng and
NATURAL selection (cur.choose(mode="curiosity") each episode, no forced
sequence); gates = original three + legacy subset not worse than 50% arm.
All pass -> main curriculum changes to 75% replay; any fail -> keep 50%,
case closed, no further entanglement.
Original three, definitions kept identical to r62 for replication fidelity:
 common-probe-after 75<50; fixed set objects 0,3,4,5 common mean-after
 75<50 (r62 nonexposed set; natural picks reported, supplementary true
 unchosen-in-both mean also computed); reach mean 75 <= 50+0.02.
Fourth: legacy_probe_4242 mean-after 75 <= 50.
Clone of main_checkpoint_a+aux, 20 eps/arm, teacher 0, err_clip=0.02,
paired explore rng 2026122363 (changed from r62), paired replay-index rng
2026122363, curiosity rng state identical at arm start (fresh load_aux).
Main individual NOT advanced/reset; sha verified before/after.
"""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "63")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from curiosity import Curiosity
from exp_round2_20261219 import run
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_replay_ratio_r63_20261223.json")
CK = os.path.join(HERE, "main_checkpoint_a.npz")
CKB = os.path.join(HERE, "main_checkpoint_b.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122363  # changed from r62 2026122362


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class RatioReplayFM(E.ReplayFM):
    """ReplayFM with configurable online fraction; replay-index rng
    separate from reservoir-insertion rng (paired across arms)."""
    def __init__(self, base, online_mod):
        self.__dict__.update(base.__dict__)
        self.online_mod = online_mod  # online when n_seen % online_mod == 0
        self.replay_rng = np.random.default_rng(PAIRED_RNG)

    def update(self, feat, delta):
        err = self.fm.error_only(feat, delta)
        if self.n_seen % self.online_mod != 0 and self.res_feat:
            i = int(self.replay_rng.integers(len(self.res_feat)))
            self.fm.update(self.res_feat[i], self.res_delta[i])
            self.n_replay += 1
        else:
            self.fm.update(feat, delta); self.n_online += 1
        if len(self.res_feat) < self.cap:
            self.res_feat.append(np.array(feat, float))
            self.res_delta.append(np.array(delta, float))
        else:
            j = int(self.rng.integers(self.n_seen + 1))
            if j < self.cap:
                self.res_feat[j] = np.array(feat, float)
                self.res_delta[j] = np.array(delta, float)
        self.n_seen += 1
        return err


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


def nonexposed(common):
    vals = [common["by_object"][str(o)]["mean"] for o in (0, 3, 4, 5)]
    return round(float(np.mean(vals)), 6)


def snapshot(brain, world, fm, objects, multi_seed=False):
    cp = E.common_probe(fm)
    snap = {"legacy_probe_4242": legacy_probe_by_obj(brain, world, fm, objects),
            "common_probe": cp,
            "common_nonexposed_0345_mean": nonexposed(cp),
            "common_exposed_12_mean": round(float(np.mean(
                [cp["by_object"]["1"]["mean"],
                 cp["by_object"]["2"]["mean"]])), 6),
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


def arm(name, online_mod, world, objects):
    brain = NativeBrain.load_full(CK)
    cur, fm0 = M.load_aux()
    cur.set_objects(objects)
    assert getattr(fm0.fm, 'err_clip', None) == 0.02
    fm = RatioReplayFM(fm0, online_mod)
    res = {"online_mod": online_mod, "teacher_dose": 0,
           "selection": "natural cur.choose(curiosity)", "paired_rng": PAIRED_RNG,
           "visits_before": cur.visits.tolist(),
           "novelty_before": [round(float(x), 4) for x in cur.novelty()],
           "scores_before": [round(float(x), 4) for x in cur.scores()],
           "fm_counts_before": {"n_seen": fm.n_seen, "n_online": fm.n_online,
                                "n_replay": fm.n_replay},
           "before": snapshot(brain, world, fm, objects)}
    # fresh brain/cur/fm again so probe homeostasis does not leak into arm
    brain = NativeBrain.load_full(CK)
    cur, fm0 = M.load_aux()
    cur.set_objects(objects)
    fm = RatioReplayFM(fm0, online_mod)
    rng = np.random.default_rng(PAIRED_RNG)
    tip_all, joint_all, eps = set(), set(), []
    for i in range(EPISODES):
        obj = int(cur.choose(mode="curiosity"))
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
    assert state["checkpoint"] == "main_checkpoint_a.npz"
    assert state["cumulative_curiosity_episodes"] == 1290
    assert state["cumulative_teacher_dose"] == 10
    assert len(state["rounds"]) == 61
    sha_before = {"checkpoint_a": sha(CK), "checkpoint_b": sha(CKB),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_a"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone FM replay ratio 75% vs 50% replication, natural selection, paired rng 2026122363 (r62 was forced sequence rng 2026122362)",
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
        "replay50": arm("replay50", 2, world, objects),
        "replay75": arm("replay75", 4, world, objects),
    }
    a50, a75 = out["arms"]["replay50"], out["arms"]["replay75"]
    out["predeclared_gate"] = {
        "replay75_common_lt_50": a75["after"]["common_probe"]["mean"]
            < a50["after"]["common_probe"]["mean"],
        "replay75_nonexposed_lt_50":
            a75["after"]["common_nonexposed_0345_mean"]
            < a50["after"]["common_nonexposed_0345_mean"],
        "replay75_reach_not_worse_by_gt_002":
            a75["byproduct_reach_31337"]["mean"]
            <= a50["byproduct_reach_31337"]["mean"] + 0.02,
        "replay75_legacy_not_worse_than_50":
            a75["after"]["legacy_probe_4242"]["mean"]
            <= a50["after"]["legacy_probe_4242"]["mean"],
    }
    chosen = {o for a in (a50, a75) for o in range(6) if a["object_counts"][o] > 0}
    unchosen = [o for o in range(6) if o not in chosen]
    out["supplementary"] = {
        "chosen_union": sorted(chosen), "unchosen_both": unchosen,
        "unchosen_common_mean_after": {
            n: (round(float(np.mean([a["after"]["common_probe"]["by_object"][str(o)]["mean"] for o in unchosen])), 6) if unchosen else None)
            for n, a in (("replay50", a50), ("replay75", a75))}}
    out["predeclared_gate"]["all"] = all(out["predeclared_gate"].values())
    out["sha_after"] = {"checkpoint_a": sha(CK), "checkpoint_b": sha(CKB),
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
              "nonexposed", a["before"]["common_nonexposed_0345_mean"], "->",
              a["after"]["common_nonexposed_0345_mean"],
              "exposed12", a["before"]["common_exposed_12_mean"], "->",
              a["after"]["common_exposed_12_mean"],
              "reservoir", a["before"]["reservoir_err"]["mean"], "->",
              a["after"]["reservoir_err"]["mean"],
              "ep_err", a["pred_err_mean"],
              "cov", a["tip_coverage"], a["joint_coverage"],
              "fm_online_replay_delta",
              a["fm_counts_after"]["n_online"] - a["fm_counts_before"]["n_online"],
              a["fm_counts_after"]["n_replay"] - a["fm_counts_before"]["n_replay"],
              "reach", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["median"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("gate", out["predeclared_gate"], "baseline multiseed",
          out["baseline"]["legacy_probe_multiseed_freshbrain"],
          "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
