#!/usr/bin/env python3
"""ADNL control round (~20%): replay-mix / FM-dose clone control, 2026-12-22.

Main individual cum 441 eps, teacher 1, after main round 19.
Round 19: object sequence obj2 x19 + obj4 x1 (concentrated choice),
common fixed-pair probe rose 1.268530->1.757843 (+0.489, median
0.9676->1.2919, all six objects up), triggering the predeclared >0.3
single-round jump control; STATUS directed replay-mix/FM-dose clone
control before v22 C/distill. Main individual NOT advanced/reset
(checkpoint/state/aux sha verified before/after).

Clone source: main_checkpoint_a.npz + main_individual_aux.npz
(post-round-19 state, common probe 1.757843). All arms: same round-19
object sequence, paired rng, teacher 0, brain learning as in main.
  arm status_quo : ReplayFM as main (50% replay alternating, FM lr 0.005)
  arm half_lr    : same replay mix, FM lr 0.0025
  arm replay75   : 75% replay / 25% online, FM lr 0.005
Measurements before/after: legacy probe (obj 0/2/4, seed4242), common
fixed-pair probe (6 objs, 1044 pairs), reservoir-transition error,
episode pred err / coverage / novelty / visits, byproduct reach
seed31337 20 eps.

Predeclared reading:
- status_quo worsens common probe further and half_lr and/or replay75
  worsens materially less (delta at least 0.15 smaller) -> FM update
  dose / replay mix is a live lever under concentrated choice; feed
  back as candidate curriculum change for a later main round, decided
  then (not applied silently here).
- all arms worsen similarly -> dose/mix at these levels does not fix
  concentrated-sequence drift; keep main protocol, monitor, consider
  choice-diversity mechanism as next control.
- status_quo does not worsen -> round-19 spike not reproduced by
  continuing same sequence from post state (clone-start caveat: cannot
  prove round-19 cause); keep main protocol and per-round monitoring.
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

OUT = os.path.join(HERE, "control_replay_dose_r19_20261222.json")
CK = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")


class Replay75FM(E.ReplayFM):
    """75% replay / 25% online, same total update budget & reservoir."""
    def update(self, feat, delta):
        err = self.fm.error_only(feat, delta)
        if self.n_seen % 4 != 0 and self.res_feat:
            i = int(self.rng.integers(len(self.res_feat)))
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


def arm(name, world, objects, seq, baseline):
    brain = NativeBrain.load_full(CK)
    cur, fm = M.load_aux()
    if name == "half_lr":
        fm.fm.lr = 0.0025
    elif name == "replay75":
        fm2 = Replay75FM(fm.fm, cap=fm.cap)
        fm2.rng = fm.rng
        fm2.res_feat, fm2.res_delta = fm.res_feat, fm.res_delta
        fm2.n_seen, fm2.n_online, fm2.n_replay = fm.n_seen, fm.n_online, fm.n_replay
        fm = fm2
    cur.set_objects(objects)
    res = {"fm_lr": fm.fm.lr, "teacher_dose": 0,
           "visits_before": cur.visits.tolist(),
           "novelty_before": [round(float(x), 4) for x in cur.novelty()],
           "before": baseline}
    rng = np.random.default_rng(2026122419)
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
    sha_before = {"checkpoint": sha(CK), "state": sha(STATE),
                  "aux": sha(M.AUX)}
    assert sha_before["checkpoint"] == state["checkpoint_sha256"]
    seq = [e["obj"] for e in state["rounds"][-1]["episodes"]]
    assert state["rounds"][-1]["round"] == 19
    world = World()
    objects = M.objects_now()
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    out = {"experiment": "control clone replay-mix/FM-dose after round19 probe jump",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "type": "control (clone; main individual not advanced)",
           "main_cum_episodes": state["cumulative_curiosity_episodes"],
           "main_teacher_dose": state["cumulative_teacher_dose"],
           "clone_source": "main_checkpoint_a.npz + main_individual_aux.npz",
           "object_sequence_round19": seq,
           "common_pairs": len(E.COMMON_PAIRS),
           "sha_before": sha_before}
    brain = NativeBrain.load_full(CK)
    _, fm = M.load_aux()
    out["baseline"] = snapshot(brain, world, fm, objects)
    del brain, fm
    print("baseline legacy", out["baseline"]["legacy_probe_4242"]["mean"],
          "common", out["baseline"]["common_probe"]["mean"],
          "reservoir", out["baseline"]["reservoir_err"], flush=True)
    out["arms"] = {}
    for name in ("status_quo", "half_lr", "replay75"):
        out["arms"][name] = arm(name, world, objects, seq, out["baseline"])
        with open(OUT, "w") as f:  # incremental dump
            json.dump(out, f, ensure_ascii=False, indent=1)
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
    print("main_untouched", out["main_untouched"], "wall", out["wall_s"],
          flush=True)


if __name__ == "__main__":
    main()
