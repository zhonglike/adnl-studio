#!/usr/bin/env python3
"""REPRO RUN 2026-12-22 r26: err_clip hetero-sequence (round24 seq, rng 2026122626) clone repro per main-chat decision; outlier_gate excluded/dropped. Pass = err_clip common delta >=0.15 smaller than status_quo AND ep err not >0.05 worse; only then enable on main next round.

ADNL control round (~20%): FM update-gating clone control, 2026-12-22.

Main individual cum 561 curiosity eps, teacher 1, after main round 25.
Rounds 24 (+0.311) and 25 (+0.489) both jumped the common fixed-pair
probe >0.3 in a single round (1.958037->2.268873->2.758197); the r24
clone check showed learn_fm-only worsening (FM drift/forgetting type,
not r19 self-healing type). STATUS predeclared: advance a NEW FM
update-gating clone control before v22 distillation; main individual
not advanced/reset (checkpoint/state/aux sha verified before/after).
r19 already verified half-lr no benefit and replay75 harmful, so dose /
replay-mix levers are NOT repeated here.

Gating rationale (measured on the post-r25 reservoir, 4096 transitions,
before designing arms): |err_vec| median 0.0016, p90 0.0163, p99
0.0535, max 0.4896; normalized err median 0.669, p90 1.391, p99 12.13.
A heavy tail of outlier transitions may drive FM drift while typical
updates are tiny.

Clone source: main_checkpoint_a.npz + main_individual_aux.npz.
All arms: same round-25 object sequence, paired rng, teacher 0,
brain learning as in main, ReplayFM 50% alternating, FM lr 0.005.
  arm status_quo   : FM as in main (err_clip None, no gate)
  arm err_clip     : inner FM err_clip=0.02 (elementwise gradient clip,
                     ~p92 of reservoir |err_vec|; error metric unclipped)
  arm outlier_gate : skip the FM update entirely (online and replay)
                     when pre-update normalized err > 2.0; reservoir
                     insert and returned err unchanged, gated count kept
Measurements before/after per arm: legacy probe (obj 0/2/4, seed4242),
common fixed-pair probe (6 objs, 1044 pairs, FM-only), reservoir
transition error, episode pred err / coverage / novelty / visits,
byproduct reach seed31337 20 eps. Baseline legacy multi-seed variance.

Predeclared reading:
- a gate arm's common-probe delta is >=0.15 smaller than status_quo
  AND its episode pred err is not >0.05 worse -> that gate is a live
  lever; feed back as candidate curriculum change for a later main
  round, decided then (not applied silently here).
- all arms worsen similarly -> gating at these levels does not fix
  drift; keep main protocol, next control returns to v22 distillation.
- status_quo does not worsen -> round-25 spike not reproduced by
  continuing same sequence from post state (clone-start caveat: cannot
  prove round-25 cause); keep main protocol and per-round monitoring.
No literacy teaching (gate not met), no teacher; curiosity/reach
claims unchanged unless data say otherwise.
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

OUT = os.path.join(HERE, "control_errclip_repro_r26_20261222.json")
CK = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")


class OutlierGateFM(E.ReplayFM):
    """Skip FM update when pre-update normalized err > thresh.

    Reservoir insert, n_seen and returned (pre-update) err match
    ReplayFM exactly; only the weight update is gated, for both the
    online transition and a drawn replay transition.
    """
    def __init__(self, fm, thresh=2.0):
        super().__init__(fm)
        self.thresh = thresh
        self.n_gated = 0
        self.n_gated_online = 0
        self.n_gated_replay = 0

    def update(self, feat, delta):
        err = self.fm.error_only(feat, delta)
        if self.n_seen % 2 == 1 and self.res_feat:
            i = int(self.rng.integers(len(self.res_feat)))
            if self.fm.error_only(self.res_feat[i],
                                  self.res_delta[i]) > self.thresh:
                self.n_gated += 1
                self.n_gated_replay += 1
            else:
                self.fm.update(self.res_feat[i], self.res_delta[i])
                self.n_replay += 1
        else:
            if err > self.thresh:
                self.n_gated += 1
                self.n_gated_online += 1
            else:
                self.fm.update(feat, delta)
                self.n_online += 1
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
    return {"legacy_probe_4242": legacy_probe_by_obj(brain, world, fm,
                                                     objects),
            "common_probe": E.common_probe(fm),
            "reservoir_err": reservoir_err(fm)}


def load_clone(kind):
    cur, fm = M.load_aux()
    if kind == "err_clip":
        fm.fm.err_clip = 0.02
    elif kind == "outlier_gate":
        gated = OutlierGateFM(fm.fm, thresh=2.0)
        gated.res_feat, gated.res_delta = fm.res_feat, fm.res_delta
        gated.n_seen, gated.n_online, gated.n_replay = \
            fm.n_seen, fm.n_online, fm.n_replay
        gated.rng = fm.rng
        fm = gated
    return cur, fm


def arm(name, world, objects, seq, baseline):
    brain = NativeBrain.load_full(CK)
    cur, fm = load_clone(name)
    cur.set_objects(objects)
    res = {"teacher_dose": 0,
           "visits_before": cur.visits.tolist(),
           "novelty_before": [round(float(x), 4) for x in cur.novelty()],
           "before": baseline}
    rng = np.random.default_rng(2026122626)
    tip_all, joint_all, eps = set(), set(), []
    for i, obj in enumerate(seq):
        st = E.explore_episode(brain, world, fm, cur, obj, objects[obj],
                               rng, mode="curiosity", learn_fm=True)
        cur.observe_episode(obj, st["mean_pred_err"])
        tip_all |= st.pop("tip_cells"); joint_all |= st.pop("joint_cells")
        eps.append({"obj": int(obj),
                    "mean_pred_err": round(float(st["mean_pred_err"]), 6),
                    "min_dist": st["min_dist"],
                    "final_dist": st["final_dist"]})
        print(f"{name} ep{i+1}/20 obj{obj} err{st['mean_pred_err']:.4f}",
              flush=True)
    errs = [e["mean_pred_err"] for e in eps]
    diag = fm.diagnostics()
    if name == "outlier_gate":
        diag["gate"] = {"thresh": fm.thresh, "n_gated": fm.n_gated,
                        "n_gated_online": fm.n_gated_online,
                        "n_gated_replay": fm.n_gated_replay}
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
        "fm_diagnostics": diag,
        "after": snapshot(brain, world, fm, objects),
        "byproduct_reach_31337": run(brain, world, 20, 31337,
                                     gain=E.GAIN_EFF, learn=False),
    })
    return res


def main():
    t0 = time.time()
    state = json.load(open(STATE))
    assert state["checkpoint"] == "main_checkpoint_a.npz"
    assert state["cumulative_curiosity_episodes"] == 561
    assert state["cumulative_teacher_dose"] == 1
    assert len(state["rounds"]) == 25
    sha_before = {"checkpoint": sha(CK), "state": sha(STATE),
                  "aux": sha(M.AUX)}
    assert sha_before["checkpoint"] == state["checkpoint_sha256"]
    seq = [e["obj"] for e in state["rounds"][-2]["episodes"]]  # round24 seq, heterogeneous vs r25 gate test
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone FM update-gating",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_a.npz + main_individual_aux.npz",
           "object_sequence_round24_hetero": seq, "episode_rng_seed": 2026122626, "decision": "main chat 2026-12-22: err_clip hetero-sequence clone repro first; enable on main only if pass",
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    brain = NativeBrain.load_full(CK)
    _, fm = M.load_aux()
    baseline = snapshot(brain, world, fm, objects)
    vals = []
    for s in (4242, 4243, 4244, 4245, 4246):
        b = NativeBrain.load_full(CK)
        vals.append(legacy_probe_by_obj(b, world, fm, objects,
                                        seed=s)["mean"])
        del b
    baseline["legacy_probe_multiseed_freshbrain"] = {
        "seeds": [4242, 4243, 4244, 4245, 4246], "means": vals,
        "mean": round(float(np.mean(vals)), 6),
        "std": round(float(np.std(vals)), 6)}
    out["baseline"] = baseline
    del brain, fm
    out["arms"] = {name: arm(name, world, objects, seq, baseline)
                   for name in ("status_quo", "err_clip")}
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
    print("baseline multiseed", baseline["legacy_probe_multiseed_freshbrain"],
          "main_untouched", out["main_untouched"], "wall", out["wall_s"],
          flush=True)


if __name__ == "__main__":
    main()
