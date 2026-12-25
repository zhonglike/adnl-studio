"""ADNL control round r75: FM update-source decomposition, clone only.

Context: main r72/r73 common fixed-pair probe rose +0.1428/+0.1057,
then r74 fell -0.3297 in one 20-episode round while legacy4242 rose.
Common probe is FM-only on fixed pairs, so its swing is by construction
FM weight change. Question: which FM update source drives swings of
this size -- online transitions, reservoir replay, or both?
Frozen-FM arm is a sanity/brain-only control (delta-common must be
exactly 0; its legacy/reach movement isolates brain plasticity under
a fixed FM reward signal).

Arms (clone of main_checkpoint_b + aux after main r74, 20 natural
curiosity eps/arm, teacher 0, err_clip=0.02, distillation paused,
paired explore rng 2026122475; curiosity choice rng from aux identical
at each arm start; fresh load per arm, probe snapshot then reload so
probe homeostasis does not leak into the arm):
 status_quo:  ReplayFM as-is (alternating online/replay, 50% replay)
 online_only: every transition updates FM on the current transition;
              reservoir still maintained, never replayed
 replay_only: every transition updates FM on a reservoir sample
              (current transition inserted after, never trained online)
 frozen_fm:   no FM update, no reservoir change

Predeclared descriptive criteria (n=1 clone, one paired rng):
 - sanity: frozen_fm delta(common) == 0 exactly, else protocol broken.
 - if |delta(common) status_quo| < 0.05: swing not reproduced under
   this rng -> INCONCLUSIVE_SOURCE (no source attribution).
 - else component-dominant iff exactly one of online_only/replay_only
   has same sign as status_quo and >=50% of its magnitude while the
   other is opposite sign or <50% -> ONLINE_DOMINANT / REPLAY_DOMINANT.
 - both same sign and >=50% -> SHARED; otherwise MIXED.
No mechanism change follows from any verdict this round: replay ratio
stays closed, err_clip=0.02 maintained, selection untouched.
Main individual NOT advanced/reset; sha verified before/after.
"""
import gc, hashlib, json, os, sys, time
os.environ.setdefault("SEED", "75")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from curiosity import Curiosity
from exp_round2_20261219 import run
from adnl_phase0 import World

OUT = os.path.join(HERE, "control_fm_source_r75_20261224.json")
CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
EPISODES = 20
PAIRED_RNG = 2026122475
ARMS = ("status_quo", "online_only", "replay_only", "frozen_fm")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class ArmFM:
    """Wraps the loaded ReplayFM; only update() routing differs by arm."""

    def __init__(self, base, mode):
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "rng", np.random.default_rng(PAIRED_RNG))

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "base"), k)

    def error_only(self, feat, delta):
        return self.base.fm.error_only(feat, delta)

    def diagnostics(self):
        return self.base.diagnostics()

    def _insert(self, feat, delta):
        b = self.base
        if len(b.res_feat) < b.cap:
            b.res_feat.append(np.array(feat, float))
            b.res_delta.append(np.array(delta, float))
        else:
            j = int(self.rng.integers(b.n_seen + 1))
            if j < b.cap:
                b.res_feat[j] = np.array(feat, float)
                b.res_delta[j] = np.array(delta, float)

    def update(self, feat, delta):
        b = self.base
        if self.mode == "status_quo":
            return b.update(feat, delta)
        err = b.fm.error_only(feat, delta)
        if self.mode == "frozen_fm":
            return err
        if self.mode == "online_only":
            b.fm.update(feat, delta)
            b.n_online += 1
        elif self.mode == "replay_only":
            i = int(self.rng.integers(len(b.res_feat)))
            b.fm.update(b.res_feat[i], b.res_delta[i])
            b.n_replay += 1
        self._insert(feat, delta)
        b.n_seen += 1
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


def snapshot(brain, world, fm, objects):
    return {"legacy_probe_4242": legacy_probe_by_obj(brain, world, fm, objects),
            "common_probe": E.common_probe(fm),
            "reservoir_err": reservoir_err(fm)}


def weight_copies(fm):
    return {k: getattr(fm.fm, k).copy()
            for k in ("W1", "b1", "W2", "b2", "Wlin")}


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
    cur, base_fm = M.load_aux(); cur.set_objects(objects)
    assert getattr(base_fm.fm, "err_clip", None) == 0.02
    w_before = weight_copies(base_fm)
    fm = ArmFM(base_fm, name)
    rng = np.random.default_rng(PAIRED_RNG)
    tip_all, joint_all, eps = set(), set(), []
    counts = np.zeros(6, int)
    for i in range(EPISODES):
        obj = cur.choose(mode="curiosity")
        counts[obj] += 1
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
        "sequence": [e["obj"] for e in eps],
        "object_counts": [int(c) for c in counts],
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
        "fm_counts_after": {"n_seen": base_fm.n_seen,
                            "n_online": base_fm.n_online,
                            "n_replay": base_fm.n_replay,
                            "n_updates": base_fm.fm.n_updates},
        "fm_weight_delta_norms": {
            k: round(float(np.linalg.norm(getattr(base_fm.fm, k) - v)), 6)
            for k, v in w_before.items()},
        "fm_diagnostics": base_fm.diagnostics(),
        "after": snapshot(brain, world, fm, objects),
        "byproduct_reach_31337": run(brain, world, 20, 31337,
                                     gain=E.GAIN_EFF, learn=False),
    })
    del brain, cur, fm, base_fm; gc.collect()
    return res


def main():
    t0 = time.time()
    state = json.load(open(STATE))
    assert state["checkpoint"] == "main_checkpoint_b.npz"
    assert state["cumulative_curiosity_episodes"] == 1561
    assert state["cumulative_teacher_dose"] == 21
    assert len(state["rounds"]) == 74
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone r75 FM update-source: status_quo vs "
                         "online_only vs replay_only vs frozen_fm, "
                         "paired rng 2026122475",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "round": 75,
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

    def d_legacy(a):
        return round(a["after"]["legacy_probe_4242"]["mean"]
                     - a["before"]["legacy_probe_4242"]["mean"], 6)

    deltas = {k: {"delta_common": d_common(v), "delta_legacy4242": d_legacy(v),
                  "reach_mean": v["byproduct_reach_31337"]["mean"],
                  "reach_median": v["byproduct_reach_31337"]["median"],
                  "reach_succ": v["byproduct_reach_31337"]["succ"]}
              for k, v in out["arms"].items()}
    sq = d_common(out["arms"]["status_quo"])
    on = d_common(out["arms"]["online_only"])
    rp = d_common(out["arms"]["replay_only"])
    fr = d_common(out["arms"]["frozen_fm"])
    sanity = (fr == 0.0)
    if not sanity:
        verdict = "PROTOCOL_BROKEN_FROZEN_NONZERO"
    elif abs(sq) < 0.05:
        verdict = "INCONCLUSIVE_SOURCE_SWING_NOT_REPRODUCED"
    else:
        def dom(x, y):
            return (np.sign(x) == np.sign(sq) and abs(x) >= 0.5 * abs(sq)
                    and (np.sign(y) != np.sign(sq) or abs(y) < 0.5 * abs(sq)))
        if dom(on, rp):
            verdict = "ONLINE_DOMINANT"
        elif dom(rp, on):
            verdict = "REPLAY_DOMINANT"
        elif (np.sign(on) == np.sign(sq) and abs(on) >= 0.5 * abs(sq)
              and np.sign(rp) == np.sign(sq) and abs(rp) >= 0.5 * abs(sq)):
            verdict = "SHARED"
        else:
            verdict = "MIXED"
    out["predeclared_diagnostic"] = {
        "deltas": deltas, "frozen_sanity_exact_zero": bool(sanity),
        "verdict": verdict,
        "note": "n=1 clone, single paired rng; descriptive, not confirmatory. "
                "No mechanism change follows: replay ratio stays closed, "
                "err_clip=0.02 maintained, main selection unchanged."}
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
              "reach", a["byproduct_reach_31337"]["mean"],
              a["byproduct_reach_31337"]["succ"], "/20", flush=True)
    print("VERDICT", verdict, "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
