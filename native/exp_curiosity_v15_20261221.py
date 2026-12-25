#!/usr/bin/env python3
"""True curiosity v15 (2026-12-21): why did sham distillation win seed27?
Predeclared after v14 seed26 gate pass / seed27 gate FAIL (plan 0.2631
worse than motorperm 0.2363 and untrained 0.2313, all better than fork
0.3693/exposure 0.3618). Hypothesis to test: learn_teacher target is
own+delta, so ANY delta (even sham/untrained) bundles self-reinforcement
toward own torque + generic perturbation; FM-specific content may not be
the active ingredient. Fresh seed28, curiosity phase unchanged v13/v14
(A_replay/B_random/C_sham/D ref, teacher stuck-rule cap6 dose recorded).
Distill fork arms (60 paired train eps seed51515 cap0.75, planner removed
for eval61616 40eps + reach31337 20eps):
 distill_plan        torque own+plan_delta, learn toward own+delta
 distill_motorperm   sham FM delta (motor cols swapped), as v14
 distill_randdir     plan delta rotated by per-tick uniform random angle
                     (norm matched exactly, direction destroyed),
                     torque own+rand, learn toward own+rand
 distill_own_only    torque own+plan_delta (same drive as plan) but
                     learn target = own only (delta not taught)
 distill_plan_fade   plan delta dose linear 1->0 across 60 eps in both
                     applied torque and learn target (scaffold fade)
 exposure_no_learn   plan drive, no learn_teacher
Untrained arm and planning_ref dropped (2 seeds already; compute to new
controls). GATE (predeclared): FM-specific internalisation iff plan
eval61616 mean < motorperm AND < randdir AND < own_only AND < exposure.
Fade vs plan secondary. Single individual/arm descriptive; success would
NOT establish general curiosity or reaching VERIFIED; literacy gate
unchanged (only prep until curiosity stable + internalisation replicated
+ autonomous reach nonzero stable + checkpoint reopen).
Incremental dump; RESUME=1 skips completed cells.
--- v14/v13 header lineage follows ---
True curiosity v13 (2026-12-21): FM episodic replay, predeclared in
v12_audit_20261221.json. Cross-seed audit 19-23: A common probe won
19/20/21, lost 22/23 (+68%/+64%); visit-gap corr -0.15 (allocation
starvation not main cause), recency-gap corr +0.41 pointing at FM
forgetting/interference without replay (curiosity blocks visits,
random interleaves). SINGLE mechanism change vs v12: A_replay arm's
forward model gets episodic replay -- reservoir (cap 4096) of its own
experienced transitions, interleaved updates, SAME total FM update
budget: each experienced transition triggers exactly one FM update,
alternating online (even transition index) / replay of a uniformly
sampled reservoir transition (odd index; online if reservoir empty).
Current transition enters reservoir (standard reservoir sampling)
after the update decision. Pre-update error returned for LP exactly
as fm.update did. Replay RNG separate (seed 90210) so choice/brain
RNG streams are untouched. Arms fresh seed24: A_replay (curiosity+
replay), E_noreplay (curiosity, identical to v12 A), B_random,
C_sham, D imitation ref. Gates: primary common6 probe A_replay <
B_random AND < C_sham; mechanism attribution A_replay < E_noreplay
reported as secondary gate; plus novel rank1, novel share>1/6 and
>sham, max share<=0.35, tip coverage>=random, teacher dose<=6
(calibrated stuck rule, dose recorded, cap 6, alpha fading).
Planning fork from A_replay brain+FM (paired seed41414, 40eps, FM
frozen, no teacher/learning): caps 1.5 (spacing .375) / 0.75
(spacing .375) / 0.5625 (spacing .1875, replaces degenerate v12
dose025), penalty FIXED 0.02*|d/1.5|^2 across caps (v12 audit:
penalty normalised by cap killed all nonzero candidates at cap=
spacing). Controls plan / sham_motorperm (strongest sham, gate) /
sham_untrained / noplan; rowperm dropped (structured reference only
in v12, not a gate). Gate: full-dose plan mean final < motorperm
AND < untrained; dose claim requires same sign at cap0.75.
Planner is external scaffold, NOT brain-internal planning.
Incremental dump; RESUME=1 skips completed cells.

v9: True curiosity v9 (2026-12-20): MEASUREMENT FIX ONLY vs v8, mechanism unchanged (choice/reward/teacher/FM lr0.005 identical). Common-transition probe expanded from objects 0/2/4 to all 6 objects (original ring positions), reported per object plus legacy 0/2/4 subset for continuity. Reason: v8 seed17/18 A lost common probe to random (+8.4%/+27.7%) but random visited probe objects more (38/60 vs 33/60; 32/60 vs 28/60) -- allocation-luck confound. Fresh seed19, no tuning on it. Primary gate: common6 probe mean A < random and A < sham; plus novel rank1, novel share>1/6 and >sham, max share<=0.35, tip coverage>=random, teacher dose<=6.

v4 vs v3: SaturatingCuriosity choice score (LP discounted by
sqrt(1+lp_visits/6), novelty (1+cell_visits)^-0.25, LP err-EMA reset
when an object's perceived cell changes); teacher stuck-check now
requires a nonempty prev10 window (first check after ep19, fixing the
v3 ep9 early mis-trigger). Same seed11/protocol as v3: exploratory
mechanism iteration, NOT confirmatory. Predeclared gates in JSON:
novel share >1/6 and >sham; max visit share <=0.35; probe err after
< v3 A 3.644864; tip coverage >= v3 A 0.32.

v5 vs v4 (only two changes, fresh seed13, not seed11/12 tuning):
  1. PersistentNoveltyCuriosity: LP err-EMA reset moves from
     observe_episode (after first choice of moved object) to
     set_objects perception, before scores/choose. Seed12 obj5 score
     at novel moment was 0.3118 (LP term about -0.173 cancelling
     novelty 0.5), not chosen until ep53; v5 score should carry
     LP=0 for the moved object.
  2. Teacher stuck rule calibrated offline on v4 seed11+seed12
     teacher-check windows (24 checks): unclipped mean LP was
     0.02-1.71 (lp_norm scale inflates as global_err falls, rule
     could never fire); clipped LP mean(clip(LP,-0.2,0.2)) was
     typically 0.05-0.20, near-zero cases (0.009, 0.020) still had
     error falling (err ratio 0.85/0.70). New rule: stuck iff
     mean clipped LP <= 0.02 AND err_last10 >= 0.95*err_prev10
     (error not dropping >5%). No v4 window satisfies both, so no
     misfire on learning individuals; dose 0 then means not stuck
     under a reachable criterion, recorded per check.
Forward model stays linear (nonlinear FM is a separate next step,
not bundled, to keep attribution clean).
Predeclared gates: obj5 score rank 1 at novel moment; novel share
>1/6 and >sham; max visit share <=0.35; tip coverage >= random;
probe err A reported vs random/sham (not gated to win); teacher
dose <=6 and only on calibrated stuck checks.

Owner directive: no imitation-led training, genuine curiosity not faked;
teacher retained but minimal -- only when long stuck / prediction error
not dropping, low-frequency demo, dose cap, recorded, faded out.

Environment: two-joint MuJoCo arm (phase0 World), 6 objects on a ring.
Each exploration episode the individual CHOOSES an object to attend
(sensory vals8 encode that object's relative position); no external
reaching reward, no teacher torque except capped stuck-demos.
At episode 40 object 5 is moved to a novel location (novelty probe:
choice share eps40-59 vs 1/6 baseline).

Arms (fresh native seed11, 100k neurons, no external base, gain x0.5=1.5,
babbling motor_bias OU inside brain, thr_m_rate 0.002, 60 explore eps):
  A curiosity: UCB choice on LP+novelty, intrinsic reward = segment
    learning-progress + 0.05*novelty, three-factor learn_reward
    (centered, dev_cap 0.2, delta_cap 0.02, decay 0, lr 0.03).
  B random: random object choice, intrinsic reward 0 (forward model
    still trained for measurement, never used for choice/reward).
  C sham: choice scores permuted across objects, intrinsic reward sign-
    shuffled (matched magnitude, wrong credit). Same teacher rule.
  D old imitation individual: checkpoint_g3v2 eval-only reference.
Teacher rule (A/B/C identical opportunity): every 10 explore eps, if
mean LP_norm of chosen objects over last 10 <= 0.01 AND mean prediction
error last10 >= previous10, insert ONE demo episode (guide alpha from
[0.3,0.2,0.1,0.05,0.05,0.0] by intervention index, scaled teacher),
cap 6 demos total (10% dose), cooldown 10 eps. Count recorded.

Metrics: tip/joint coverage grids, probe prediction error (fixed objects,
forward model frozen, before/after), novel-object choice share, choice
entropy, byproduct reaching eval (standard run(), seed 31337, 20 eps,
gain x0.5) + exploration min-dist to chosen object.
Single individual per arm: descriptive, no universal claim.
"""
import copy, gc, hashlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from curiosity import ForwardModel, NonlinearForwardModel, StableNonlinearForwardModel, Curiosity, PersistentNoveltyCuriosity, N_OBJ
def make_fm(seed):
    return StableNonlinearForwardModel(seed=seed, lr=0.005)

class ReplayFM:
    """Episodic replay wrapper: same total update budget, split
    online/replay alternating. Delegates weights to inner FM so
    planning/probe code sees identical attributes."""
    def __init__(self, fm, cap=4096, seed=90210):
        self.fm = fm; self.cap = cap
        self.rng = np.random.default_rng(seed)
        self.res_feat = []; self.res_delta = []
        self.n_seen = 0; self.n_online = 0; self.n_replay = 0
    def __getattr__(self, k):
        return getattr(self.__dict__["fm"], k)
    def error_only(self, feat, delta):
        return self.fm.error_only(feat, delta)
    def update(self, feat, delta):
        err = self.fm.error_only(feat, delta)  # pre-update, as fm.update
        if self.n_seen % 2 == 1 and self.res_feat:
            i = int(self.rng.integers(len(self.res_feat)))
            self.fm.update(self.res_feat[i], self.res_delta[i])
            self.n_replay += 1
        else:
            self.fm.update(feat, delta); self.n_online += 1
        # reservoir insert current transition after update decision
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
    def diagnostics(self):
        d = self.fm.diagnostics()
        d.update({"replay": {"cap": self.cap, "n_seen": self.n_seen,
                             "n_online": self.n_online,
                             "n_replay": self.n_replay,
                             "reservoir_size": len(self.res_feat),
                             "total_fm_updates": self.fm.n_updates}})
        return d

from exp_round2_20261219 import run, GAIN, STEPS, EVERY
from adnl_phase0 import World, ik
import mujoco

SEED = int(os.environ.get("SEED", "28"))
OUT = os.path.join(HERE, os.environ.get("OUT", "curiosity_v15_seed28_20261221.json"))
CK_A = os.path.join(HERE, os.environ.get("CK", "checkpoint_curiosity_v14_seed26_20261221.npz"))
GX, GAIN_EFF, DAMP = 0.5, GAIN * 0.5, 0.35
EPISODES, NOVEL_AT = 60, 40
TEACHER_CAP, TEACHER_ALPHAS = 6, [0.3, 0.2, 0.1, 0.05, 0.05, 0.0]
OBJECTS = np.array([[r * math.cos(a), r * math.sin(a)] for a, r in
                    [(-1.2, 0.45), (-0.7, 0.35), (-0.2, 0.5),
                     (0.3, 0.38), (0.8, 0.48), (1.25, 0.4)]])
NOVEL_POS = np.array([0.05, -0.42])  # object 5 moves here at ep40


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def vals_of(world, target):
    tip = world.data.site_xpos[world.tip][:2].copy()
    err = target - tip
    q, qv = world.data.qpos.copy(), world.data.qvel.copy()
    return [err[0] / 0.5, err[1] / 0.5, q[0] / 2.6, q[1] / 2.6,
            qv[0] / 3, qv[1] / 3, target[0] / 0.6, target[1] / 0.6], tip, err, q, qv


def explore_episode(brain, world, fm, cur, obj, target, rng, mode,
                    teacher_alpha=None, learn_fm=True, record=None):
    """One episode attending `obj`. Returns stats dict."""
    mujoco.mj_resetData(world.model, world.data)
    world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
    world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
    mujoco.mj_forward(world.model, world.data)
    qdes = ik(target, world.data.qpos.copy())
    brain.reset_state()
    bias = np.zeros(2); torque = np.zeros(2)
    prev_feat = prev_vals = None
    errs, seg_errs, seg_n = [], [], 0
    prev_seg = None; r_intrinsic = 0.0
    novelty = float(cur.novelty()[obj])
    tip_cells, joint_cells = set(), set()
    dmin = 9.9; tick = 0
    for t in range(STEPS):
        if t % EVERY == 0:
            vals, tip, err, q, qv = vals_of(world, target)
            dmin = min(dmin, float(np.linalg.norm(err)))
            tip_cells.add((int(np.clip((tip[0] + 0.65) / 0.13, 0, 9)),
                           int(np.clip((tip[1] + 0.65) / 0.13, 0, 9))))
            joint_cells.add((int(np.clip((q[0] + 2.6) / 0.65, 0, 7)),
                             int(np.clip((q[1] + 2.6) / 0.65, 0, 7))))
            if prev_feat is not None:
                delta = np.array(vals[:6]) - np.array(prev_vals[:6])
                if record is not None:
                    record.append((prev_feat.copy(), delta.copy()))
                e = fm.update(prev_feat, delta) if learn_fm else \
                    fm.error_only(prev_feat, delta)
                errs.append(e); seg_errs.append(e); seg_n += 1
                if seg_n >= 25:  # segment learning-progress
                    seg = float(np.mean(seg_errs)); seg_errs, seg_n = [], 0
                    if prev_seg is not None:
                        lp_term = float(np.clip((prev_seg - seg) * 2.0, -1, 1))
                        r_intrinsic = float(np.clip(
                            lp_term + 0.05 * novelty, -1, 1))
                        if mode == "sham":
                            r_intrinsic = -r_intrinsic
                        elif mode == "random":
                            r_intrinsic = 0.0
                    prev_seg = seg
            bias = 0.92 * bias + rng.normal(0, 0.0047, 2)
            mb = np.array([bias[0], -bias[0], bias[1], -bias[1]], np.float32)
            brain.step(brain.encode(vals),
                       mod_drive=0.25 if teacher_alpha is not None else 0.0,
                       motor_bias=mb, thr_m_rate=0.002)
            own = brain.torque(gain=GAIN_EFF) - qv * DAMP
            if teacher_alpha is not None:
                guide = np.clip((qdes - q) * 6.0 - qv * 0.55, -3, 3)
                torque = teacher_alpha * guide + (1 - teacher_alpha) * own
                if tick % 5 == 0:
                    s = guide / (2 * GAIN_EFF)
                    teacher = np.clip([0.35 + s[0], 0.35 - s[0],
                                       0.35 + s[1], 0.35 - s[1]], 0, 1)
                    brain.learn_teacher(teacher, lr=0.05, decay=0.0002)
            else:
                torque = own
                if r_intrinsic != 0.0 and tick % 5 == 0:
                    brain.learn_reward(r_intrinsic, lr=0.03, decay=0.0,
                                       centered=True, dev_cap=0.2,
                                       delta_cap=0.02)
            prev_feat = ForwardModel.features(vals, brain.motor_rate)
            prev_vals = vals
            tick += 1
        world.data.ctrl[:] = np.clip(torque, -3, 3)
        mujoco.mj_step(world.model, world.data)
    final = float(np.linalg.norm(
        world.data.site_xpos[world.tip][:2] - target))
    return {"obj": int(obj), "mean_pred_err": float(np.mean(errs)),
            "min_dist": round(dmin, 4), "final_dist": round(final, 4),
            "tip_cells": tip_cells, "joint_cells": joint_cells,
            "teacher_alpha": teacher_alpha}


def probe(brain, world, fm, objects):
    """Fixed-object prediction-error probe, FM frozen, no plasticity."""
    rng = np.random.default_rng(4242)
    cur = Curiosity(seed=1)
    errs = []
    for obj in (0, 2, 4):
        st = explore_episode(brain, world, fm, cur, obj, objects[obj],
                             rng, mode="random", learn_fm=False)
        errs.append(st["mean_pred_err"])
    return round(float(np.mean(errs)), 6)


COMMON_PAIRS = None
def gen_common_pairs(world):
    """Fixed transition set from a fresh brain (same seed), objects 0/2/4.
    Every arm FM is scored on identical pairs: isolates FM quality from
    each arm's own movement style (legacy probe confound)."""
    brain = NativeBrain(seed=SEED)
    fm = make_fm(SEED)
    cur = Curiosity(seed=1)
    rng = np.random.default_rng(4242)
    pairs = []
    for obj in range(6):
        rec = []
        explore_episode(brain, world, fm, cur, obj, OBJECTS[obj], rng,
                        mode="random", learn_fm=False, record=rec)
        pairs.extend((obj, f, d) for f, d in rec)
    del brain; gc.collect()
    return pairs

def common_probe(fm):
    by_obj = {}
    for obj in range(6):
        e = [fm.error_only(f, d) for o, f, d in COMMON_PAIRS if o == obj]
        by_obj[str(obj)] = {"mean": round(float(np.mean(e)), 6),
                            "median": round(float(np.median(e)), 6),
                            "n_pairs": len(e)}
    errs = [fm.error_only(f, d) for o, f, d in COMMON_PAIRS]
    sub = [fm.error_only(f, d) for o, f, d in COMMON_PAIRS if o in (0, 2, 4)]
    return {"mean": round(float(np.mean(errs)), 6),
            "median": round(float(np.median(errs)), 6),
            "n_pairs": len(errs), "by_object": by_obj,
            "legacy_subset_024": {"mean": round(float(np.mean(sub)), 6),
                                  "median": round(float(np.median(sub)), 6),
                                  "n_pairs": len(sub)}}

def arm(name, mode, world, out, dump, save=None, replay=False):
    brain = NativeBrain(seed=SEED)
    fm = ReplayFM(make_fm(SEED)) if replay else make_fm(SEED)
    cur = PersistentNoveltyCuriosity(seed=SEED)
    rng = np.random.default_rng(20261220 + (SEED - 11))
    perm = np.array([3, 5, 0, 4, 1, 2])  # sham score permutation
    objects = OBJECTS.copy()
    res = {"mode": mode, "episodes": [], "teacher_interventions": []}
    out[name] = res
    res["probe_err_before"] = probe(brain, world, fm, objects)
    res["common_probe_before"] = common_probe(fm); dump()
    tip_all, joint_all = set(), set()
    last_teacher_ep = -99
    for ep in range(EPISODES):
        if ep == NOVEL_AT:
            objects[5] = NOVEL_POS
            res["novel_object_at_ep"] = ep
        cur.set_objects(objects)
        if ep == NOVEL_AT:
            res["scores_at_novel"] = [round(float(x),4) for x in cur.scores()]
            res["novelty_at_novel"] = [round(float(x),4) for x in cur.novelty()]
            res["lp_at_novel"] = [round(float(x),4) for x in cur.lp_norm()]
            _sc = cur.scores()
            res["novel_score_rank"] = int(1 + np.sum(_sc > _sc[5]))
        obj = cur.choose(mode=mode, perm=perm)
        st = explore_episode(brain, world, fm, cur, obj, objects[obj],
                             rng, mode=mode)
        cur.observe_episode(obj, st["mean_pred_err"])
        tip_all |= st.pop("tip_cells"); joint_all |= st.pop("joint_cells")
        st["ep"] = ep; st["lp_norm_chosen"] = round(float(cur.lp_norm()[obj]), 4)
        res["episodes"].append(st)
        # teacher-on-stuck check every 10 eps
        if (ep + 1) % 10 == 0 and ep + 1 < EPISODES and ep >= 19:
            eps = res["episodes"]
            last10, prev10 = eps[-10:], eps[-20:-10]
            mean_lp = float(np.mean([e["lp_norm_chosen"] for e in last10]))
            mean_lp_clip = float(np.mean(
                [np.clip(e["lp_norm_chosen"], -0.2, 0.2) for e in last10]))
            err_last = float(np.mean([e["mean_pred_err"] for e in last10]))
            err_prev = float(np.mean([e["mean_pred_err"] for e in prev10])) \
                if prev10 else err_last
            stuck = mean_lp_clip <= 0.02 and err_last >= 0.95 * err_prev
            res.setdefault("teacher_checks", []).append(
                {"after_ep": ep, "mean_lp_last10": round(mean_lp, 4),
                 "mean_lp_clip_last10": round(mean_lp_clip, 4),
                 "err_ratio": round(err_last / err_prev, 4) if err_prev else None,
                 "err_last10": round(err_last, 6),
                 "err_prev10": round(err_prev, 6), "stuck": bool(stuck)})
            if (stuck and len(res["teacher_interventions"]) < TEACHER_CAP
                    and ep - last_teacher_ep >= 10):
                idx = len(res["teacher_interventions"])
                alpha = TEACHER_ALPHAS[idx]
                tobj = cur.choose(mode=mode, perm=perm)
                tst = explore_episode(brain, world, fm, cur, tobj,
                                      objects[tobj], rng, mode=mode,
                                      teacher_alpha=alpha)
                cur.observe_episode(tobj, tst["mean_pred_err"])
                tip_all |= tst.pop("tip_cells"); joint_all |= tst.pop("joint_cells")
                res["teacher_interventions"].append(
                    {"after_ep": ep, "alpha": alpha, "obj": int(tobj),
                     "mean_lp_last10": round(mean_lp, 4),
                     "err_last10": round(err_last, 6),
                     "err_prev10": round(err_prev, 6),
                     "demo_min_dist": tst["min_dist"]})
                last_teacher_ep = ep
                print(name, "TEACHER demo", idx, "alpha", alpha,
                      "after ep", ep, flush=True)
        if (ep + 1) % 20 == 0:
            print(name, "ep", ep + 1, "visits", cur.visits.tolist(),
                  "err", round(st["mean_pred_err"], 5), flush=True)
            dump()
    res["probe_err_after"] = probe(brain, world, fm, objects)
    res["common_probe_after"] = common_probe(fm)
    res["fm_diagnostics"] = fm.diagnostics()
    res["visits"] = cur.visits.tolist()
    choices = [e["obj"] for e in res["episodes"]]
    post_novel = choices[NOVEL_AT:]
    res["novel_choice_share"] = round(
        float(np.mean([c == 5 for c in post_novel])), 3)
    counts = np.bincount(choices, minlength=N_OBJ) / len(choices)
    res["choice_entropy"] = round(float(-np.sum(
        counts[counts > 0] * np.log(counts[counts > 0]))), 3)
    res["tip_coverage"] = round(len(tip_all) / 100.0, 3)
    res["joint_coverage"] = round(len(joint_all) / 64.0, 3)
    errs = [e["mean_pred_err"] for e in res["episodes"]]
    res["pred_err_first10"] = round(float(np.mean(errs[:10])), 6)
    res["pred_err_last10"] = round(float(np.mean(errs[-10:])), 6)
    res["explore_min_dist_mean"] = round(float(np.mean(
        [e["min_dist"] for e in res["episodes"]])), 4)
    res["teacher_dose"] = len(res["teacher_interventions"])
    res["max_visit_share"] = round(float(max(counts)), 3)
    res["lp_resets"] = cur.lp_resets
    res["familiarisation_weights"] = getattr(cur, "familiarisation_weights", [])
    res["eff_cell_visits_nonzero"] = {f"{i},{j}": round(float(cur.eff_cell_visits[i,j]),4) for i in range(10) for j in range(10) if cur.eff_cell_visits[i,j]>0} if hasattr(cur,"eff_cell_visits") else {}
    res["final_lp_norm"] = [round(float(x), 4) for x in cur.lp_norm()]
    res["final_scores"] = [round(float(x), 4) for x in cur.scores()]
    if save:
        brain.save_full(save)
        np.savez(os.environ.get("FM_PATH","fm_v15_seed28.npz"), W1=fm.W1, b1=fm.b1, W2=fm.W2,
                 b2=fm.b2, Wlin=fm.Wlin)  # A FM persisted for resume/planning
        res["saved_checkpoint"] = os.path.basename(save)
        res["saved_mb"] = round(os.path.getsize(save) / 1e6, 1)
        res["saved_sha256"] = sha(save)
    res["byproduct_reach_31337"] = run(brain, world, 20, 31337,
                                       gain=GAIN_EFF, learn=False)
    dump()
    print(name, "DONE visits", res["visits"], "tip_cov", res["tip_coverage"],
          "probe", res["probe_err_before"], "->", res["probe_err_after"],
          "common", res["common_probe_before"]["mean"], "->",
          res["common_probe_after"]["mean"],
          "novel_share", res["novel_choice_share"],
          "teacher_dose", res["teacher_dose"],
          "reach", res["byproduct_reach_31337"]["mean"],
          res["byproduct_reach_31337"]["succ"], "/20", flush=True)
    globals()["LAST_FM"] = copy.deepcopy(getattr(fm, "fm", fm))
    del brain; gc.collect()
    return res



PLAN_CANDS = [np.array([a, b]) for a in (-1.5, -0.75, 0.0, 0.75, 1.5)
              for b in (-1.5, -0.75, 0.0, 0.75, 1.5)]
PLAN_H = 15  # imagination rollout ticks (~8ms each)

def plan_delta(fm, vals, motor_rate, gain, scale=1.0):
    """MPC probe: choose extra torque whose FM-imagined rollout most
    reduces sensory error. External scaffold using the individual's own
    FM (conversion probe, NOT brain-internal planning yet). Batched
    over 25 candidates."""
    cands = np.array(PLAN_CANDS, float) * scale      # (25,2), scaffold dose
    dr = np.stack([cands[:,0]/(2*gain), -cands[:,0]/(2*gain),
                   cands[:,1]/(2*gain), -cands[:,1]/(2*gain)], axis=1)
    cand_rate = np.clip(np.asarray(motor_rate, float)[None,:] + dr, 0.0, 2.0)
    v = np.tile(np.array(vals[:6], float), (len(cands), 1))
    tgt = np.tile(np.array(vals[6:], float), (len(cands), 1))
    cost = np.zeros(len(cands))
    for h in range(PLAN_H):
        feat = np.concatenate([v, tgt, cand_rate,
                               np.ones((len(cands),1))], axis=1)
        delta = (np.tanh(feat @ fm.W1.T + fm.b1) @ fm.W2.T + fm.b2
                 + feat @ fm.Wlin.T)
        v = v + delta
        e = np.linalg.norm(v[:, :2] * 0.5, axis=1)
        cost += e if h == PLAN_H - 1 else 0.1 * e / PLAN_H
    cost += 0.02 * np.sum(cands**2, axis=1)
    i = int(np.argmin(cost)); iz = int(np.where(
        (cands[:,0]==0) & (cands[:,1]==0))[0][0])
    return cands[i], float(cost[iz] - cost[i])

def planning_eval(ck_path, fm, world, episodes=40, seed=41414, mode="plan", scale=1.0):
    """Paired reaching eval identical to run() targets/protocol; mode:
    plan (FM imagination) | sham (row-permuted FM) | noplan (brain only).
    FM frozen, no learning, no teacher."""
    brain = NativeBrain.load_full(ck_path)
    rng = np.random.default_rng(seed)
    finals, mins, succ, ds, gains = [], [], 0, [], []
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad*math.cos(ang), rad*math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        brain.reset_state()
        dmin = float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target))
        torque = np.zeros(2)
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy()
                err = target - tip; q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                vals = [err[0]/0.5, err[1]/0.5, q[0]/2.6, q[1]/2.6,
                        qv[0]/3, qv[1]/3, target[0]/0.6, target[1]/0.6]
                brain.step(brain.encode(vals))
                own = brain.torque(gain=GAIN_EFF) - qv * DAMP
                if mode in ("plan", "sham"):
                    d, g = plan_delta(fm, vals, np.asarray(brain.motor_rate, float), GAIN_EFF, scale=scale)
                    ds.append(float(np.linalg.norm(d))); gains.append(g)
                    torque = own + d
                else:
                    torque = own
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
            if t % 20 == 0:
                dmin = min(dmin, float(np.linalg.norm(
                    world.data.site_xpos[world.tip][:2]-target)))
        final = float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target))
        finals.append(final); mins.append(dmin); succ += int(final < 0.08)
    f = np.array(finals)
    del brain; gc.collect()
    return {"mode": mode, "scaffold_scale": scale, "mean": round(float(f.mean()), 4),
            "median": round(float(np.median(f)), 4), "succ": succ,
            "n": episodes, "mean_min_dist": round(float(np.mean(mins)), 4),
            "mean_plan_delta_norm": round(float(np.mean(ds)), 4) if ds else 0.0,
            "mean_predicted_cost_gain": round(float(np.mean(gains)), 6) if gains else 0.0,
            "finals": [round(float(x), 3) for x in finals]}

# ---- v12 matched-search planning (predeclared design, see header) ----
V12_CAPS = [(1.5, "dose100"), (0.75, "dose050"), (0.5625, "dose0375")]
V12_SPACING = {1.5: 0.375, 0.75: 0.375, 0.5625: 0.1875}
V12_GRIDS = {}
for _cap, _tag in V12_CAPS:
    _vals = np.arange(-_cap, _cap + 1e-9, V12_SPACING[_cap])
    V12_GRIDS[_cap] = np.array([[a, b] for a in _vals for b in _vals], float)

def prep_fm(fm):
    return {"W1v_T": fm.W1[:, :6].T.copy(), "W1t_T": fm.W1[:, 6:8].T.copy(),
            "W1m_T": fm.W1[:, 8:12].T.copy(), "W1c": fm.W1[:, 12] + fm.b1,
            "W2_T": fm.W2.T.copy(),
            "Wlinv_T": fm.Wlin[:, :6].T.copy(),
            "Wlint_T": fm.Wlin[:, 6:8].T.copy(),
            "Wlinm_T": fm.Wlin[:, 8:12].T.copy(),
            "Wlinc": fm.Wlin[:, 12] + fm.b2}

def plan_delta_v12(prep, vals, motor_rate, gain, cap):
    """Same MPC cost as v10/v11 (final err + 0.1/15 * sum earlier err)
    but nested constant-spacing grid for `cap` and penalty
    0.02*|d/cap|^2. Algebraically decomposed (target/motor/bias terms
    constant over rollout) for speed; equivalence unit-checked offline
    against the direct formula before the run."""
    cands = V12_GRIDS[cap]
    dr = np.stack([cands[:, 0] / (2 * gain), -cands[:, 0] / (2 * gain),
                   cands[:, 1] / (2 * gain), -cands[:, 1] / (2 * gain)], axis=1)
    cand_rate = np.clip(np.asarray(motor_rate, float)[None, :] + dr, 0.0, 2.0)
    tgt = np.asarray(vals[6:], float)
    hidden_const = tgt @ prep["W1t_T"] + cand_rate @ prep["W1m_T"] + prep["W1c"]
    lin_const = tgt @ prep["Wlint_T"] + cand_rate @ prep["Wlinm_T"] + prep["Wlinc"]
    v = np.tile(np.array(vals[:6], float), (len(cands), 1))
    cost = np.zeros(len(cands))
    for h in range(PLAN_H):
        delta = (np.tanh(v @ prep["W1v_T"] + hidden_const) @ prep["W2_T"]
                 + v @ prep["Wlinv_T"] + lin_const)
        v = v + delta
        e = 0.5 * np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2)
        cost += e if h == PLAN_H - 1 else (0.1 / PLAN_H) * e
    cost += 0.02 * np.sum((cands / 1.5) ** 2, axis=1)  # v13 fixed penalty across caps
    i = int(np.argmin(cost))
    iz = int(np.where((cands[:, 0] == 0) & (cands[:, 1] == 0))[0][0])
    corner = bool(abs(abs(cands[i, 0]) - cap) < 1e-9
                  and abs(abs(cands[i, 1]) - cap) < 1e-9)
    return cands[i], float(cost[iz] - cost[i]), corner

def planning_eval_v12(ck_path, fm, world, episodes=40, seed=41414,
                      mode="plan", cap=1.5):
    brain = NativeBrain.load_full(ck_path)
    prep = prep_fm(fm) if mode != "noplan" else None
    rng = np.random.default_rng(seed)
    finals, mins, lastq, succ, ds, gains, corners = [], [], [], 0, [], [], []
    n_ticks = STEPS // EVERY
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        brain.reset_state()
        dmin = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        torque = np.zeros(2); tick_dists = []
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy()
                err = target - tip
                q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                tick_dists.append(float(np.linalg.norm(err)))
                vals = [err[0] / 0.5, err[1] / 0.5, q[0] / 2.6, q[1] / 2.6,
                        qv[0] / 3, qv[1] / 3, target[0] / 0.6, target[1] / 0.6]
                brain.step(brain.encode(vals))
                own = brain.torque(gain=GAIN_EFF) - qv * DAMP
                if mode != "noplan":
                    d, g, corner = plan_delta_v12(
                        prep, vals, np.asarray(brain.motor_rate, float),
                        GAIN_EFF, cap)
                    ds.append(float(np.linalg.norm(d))); gains.append(g)
                    corners.append(corner)
                    torque = own + d
                else:
                    torque = own
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
            if t % 20 == 0:
                dmin = min(dmin, float(np.linalg.norm(
                    world.data.site_xpos[world.tip][:2] - target)))
        final = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        finals.append(final); mins.append(dmin); succ += int(final < 0.08)
        lastq.append(float(np.mean(tick_dists[3 * n_ticks // 4:])))
    f = np.array(finals)
    del brain; gc.collect()
    return {"mode": mode, "cap_per_axis": cap, "grid_spacing": V12_SPACING[cap],
            "n_candidates": int(len(V12_GRIDS[cap])) if mode != "noplan" else 0,
            "mean": round(float(f.mean()), 4),
            "median": round(float(np.median(f)), 4), "succ": succ,
            "n": episodes, "mean_min_dist": round(float(np.mean(mins)), 4),
            "hold_gap_mean_final_minus_min": round(float(f.mean() - np.mean(mins)), 4),
            "last_quarter_mean_dist": round(float(np.mean(lastq)), 4),
            "mean_plan_delta_norm": round(float(np.mean(ds)), 4) if ds else 0.0,
            "corner_pick_rate": round(float(np.mean(corners)), 4) if corners else 0.0,
            "mean_predicted_cost_gain": round(float(np.mean(gains)), 6) if gains else 0.0,
            "finals": [round(float(x), 3) for x in finals],
            "last_quarter_per_episode": [round(x, 3) for x in lastq]}

# ---- v14 FM self-distillation internalisation ----
def eval_brain_alone(brain, world, episodes=40, seed=61616):
    rng = np.random.default_rng(seed)
    finals, mins, lastq, succ = [], [], [], 0
    n_ticks = STEPS // EVERY
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        brain.reset_state()
        dmin = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        torque = np.zeros(2); tick_dists = []
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy()
                err = target - tip
                q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                tick_dists.append(float(np.linalg.norm(err)))
                vals = [err[0] / 0.5, err[1] / 0.5, q[0] / 2.6, q[1] / 2.6,
                        qv[0] / 3, qv[1] / 3, target[0] / 0.6, target[1] / 0.6]
                brain.step(brain.encode(vals))
                torque = brain.torque(gain=GAIN_EFF) - qv * DAMP
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
            if t % 20 == 0:
                dmin = min(dmin, float(np.linalg.norm(
                    world.data.site_xpos[world.tip][:2] - target)))
        final = float(np.linalg.norm(world.data.site_xpos[world.tip][:2] - target))
        finals.append(final); mins.append(dmin); succ += int(final < 0.08)
        lastq.append(float(np.mean(tick_dists[3 * n_ticks // 4:])))
    f = np.array(finals)
    return {"mean": round(float(f.mean()), 4),
            "median": round(float(np.median(f)), 4), "succ": succ,
            "n": episodes, "mean_min_dist": round(float(np.mean(mins)), 4),
            "last_quarter_mean_dist": round(float(np.mean(lastq)), 4),
            "finals": [round(float(x), 3) for x in finals],
            "last_quarter_per_episode": [round(x, 3) for x in lastq]}

def distill_arm(name, ck_path, fm, world, learn=True, episodes=60,
                seed=51515, cap=0.75, mode="plan"):
    rand_rng = np.random.default_rng(777001)
    brain = NativeBrain.load_full(ck_path)
    prep = prep_fm(fm)
    w0 = brain.W_mh.data.copy()
    rng = np.random.default_rng(seed)
    finals, mins, ds, succ = [], [], [], 0
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad * math.cos(ang), rad * math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        brain.reset_state()
        dmin = 9.9; torque = np.zeros(2); tick = 0
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy()
                err = target - tip
                dmin = min(dmin, float(np.linalg.norm(err)))
                q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                vals = [err[0] / 0.5, err[1] / 0.5, q[0] / 2.6, q[1] / 2.6,
                        qv[0] / 3, qv[1] / 3, target[0] / 0.6, target[1] / 0.6]
                brain.step(brain.encode(vals), mod_drive=0.25)
                own = brain.torque(gain=GAIN_EFF) - qv * DAMP
                d, g, corner = plan_delta_v12(
                    prep, vals, np.asarray(brain.motor_rate, float),
                    GAIN_EFF, cap)
                dose = 1.0
                if mode == "randdir":
                    th = rand_rng.uniform(0, 2 * math.pi)
                    d = np.array([math.cos(th) * d[0] - math.sin(th) * d[1],
                                  math.sin(th) * d[0] + math.cos(th) * d[1]])
                elif mode == "fade":
                    dose = 1.0 - ep / max(1, episodes - 1)
                    d = d * dose
                ds.append(float(np.linalg.norm(d)))
                torque = own + d
                if learn and tick % 5 == 0:
                    target_torque = own if mode == "own_only" else torque
                    sv = target_torque / (2 * GAIN_EFF)
                    teacher = np.clip([0.35 + sv[0], 0.35 - sv[0],
                                       0.35 + sv[1], 0.35 - sv[1]], 0, 1)
                    brain.learn_teacher(teacher, lr=0.05, decay=0.0)
                tick += 1
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
        final = float(np.linalg.norm(
            world.data.site_xpos[world.tip][:2] - target))
        finals.append(final); mins.append(dmin); succ += int(final < 0.08)
    res = {"mode": mode, "learn": learn, "train_episodes": episodes, "train_seed": seed,
           "cap_per_axis": cap,
           "train_mean_final": round(float(np.mean(finals)), 4),
           "train_succ": succ,
           "train_mean_min_dist": round(float(np.mean(mins)), 4),
           "mean_plan_delta_norm": round(float(np.mean(ds)), 4),
           "dW_mh_l2": round(float(np.linalg.norm(brain.W_mh.data - w0)), 4),
           "W_mh_std_before": round(float(w0.std()), 5),
           "W_mh_std_after": round(float(brain.W_mh.data.std()), 5),
           "eval61616_brain_alone": eval_brain_alone(brain, world),
           "byproduct_reach_31337": run(brain, world, 20, 31337,
                                        gain=GAIN_EFF, learn=False)}
    print("DISTILL", name, "train", res["train_mean_final"], succ,
          "eval61616", res["eval61616_brain_alone"]["mean"],
          res["eval61616_brain_alone"]["succ"], "/40 dW", res["dW_mh_l2"],
          flush=True)
    del brain; gc.collect()
    return res


def paired_stats(a_finals, b_finals):
    a = np.array(a_finals); b = np.array(b_finals); d = a - b
    rng = np.random.default_rng(0)
    boot = [float(np.mean(rng.choice(d, size=len(d), replace=True)))
            for _ in range(2000)]
    return {"mean_diff": round(float(d.mean()), 4),
            "median_diff": round(float(np.median(d)), 4),
            "plan_wins": int((a < b).sum()), "n": int(len(a)),
            "bootstrap_ci95": [round(float(np.percentile(boot, 2.5)), 4),
                               round(float(np.percentile(boot, 97.5)), 4)]}

def main():
    world = World(); t0 = time.time()
    out = {"experiment": "v15 sham-distillation diagnosis "
                         "(predeclared in script header): A_replay curiosity+"
                         "reservoir replay vs B_random vs C_sham, fresh seed28; "
                         "distill fork 60 paired train eps seed51515 cap0.75: "
                         "plan/motorperm/randdir/own_only/plan_fade/exposure; "
                         "planner removed, brain-alone eval61616 40eps",
           "predeclared_gates": {"novel_score_rank_at_move_eq": 1,
                                 "novel_share_gt_baseline_1_6_and_gt_sham": True,
                                 "max_visit_share_le": 0.35,
                                 "tip_coverage_ge_random": True,
                                 "teacher_dose_le": 6,
                                 "common_probe_Areplay_lt_random_and_sham": True,
                                 "distill_gate_plan_lt_motorperm_randdir_ownonly_exposure": True,
                                 "note": f"fresh seed{SEED}, no tuning on this seed; "
                                         "E_noreplay dropped (replay gate 2/2 seed24/25); "
                                         "motorperm = motor input columns [10,11,8,9] "
                                         "joint swap; untrained = fresh FM same init "
                                         "seed; single individual per arm, descriptive"},
           "origin": "native from scratch, no external base; teacher only "
                     "on-stuck capped demos (dose recorded); FM pseudo-teacher "
                     "internal",
           "neurons": 100000, "seed": SEED, "gain_x": GX, "gain": GAIN_EFF,
           "episodes_per_arm": EPISODES, "novel_at_ep": NOVEL_AT,
           "teacher_cap": TEACHER_CAP, "teacher_alphas": TEACHER_ALPHAS}
    resume = os.environ.get("RESUME") == "1" and os.path.exists(OUT)
    if resume:
        prev = json.load(open(OUT))
        out.update(prev)
        out["recovery"] = ("resumed: completed arms/planning cells skipped; "
                           "A rerun deterministically only if its /tmp fork/FM "
                           f"are gone; prior wall_s={prev.get('wall_s')}")
        print("RESUME prior keys", sorted(prev.keys()), flush=True)
    def dump():
        out["wall_s"] = round(time.time() - t0, 1)
        json.dump(out, open(OUT, "w"), indent=1)
    global COMMON_PAIRS
    COMMON_PAIRS = gen_common_pairs(world)
    out["common_probe_pairs"] = len(COMMON_PAIRS)
    print("common pairs", len(COMMON_PAIRS), flush=True); dump()
    only = os.environ.get("ARM")
    def complete(k):
        return isinstance(out.get(k), dict) and "byproduct_reach_31337" in out[k]
    if only in (None, "A") and not (complete("A_replay") and os.path.exists(os.environ.get("FM_PATH","fm_v15_seed28.npz"))):
        arm("A_replay", "curiosity", world, out, dump, save=os.environ.get("FORK_PATH",os.environ.get("FORK_PATH","fork_v15_seed28.npz")), replay=True)  # fork ckpt in /tmp only, not retained
    A_FM = [globals().get("LAST_FM")]
    # v14: E_noreplay dropped (replay mechanism gate passed seed24/25);
    # compute reallocated to FM self-distillation arms below.
    if only in (None, "B") and not complete("B_random"):
        arm("B_random", "random", world, out, dump)
    if only in (None, "C") and not complete("C_sham"):
        arm("C_sham", "sham", world, out, dump)
    if only in (None, "D") and "D_imitation_ref" not in out:
        ck = os.path.join(HERE, "checkpoint_g3v2_20261220.npz")
        b = NativeBrain.load_full(ck)
        out["D_imitation_ref"] = {
            "checkpoint": "checkpoint_g3v2_20261220.npz",
            "byproduct_reach_31337": run(b, world, 20, 31337,
                                         gain=GAIN_EFF, learn=False)}
        del b; gc.collect(); dump()
        print("D DONE", out["D_imitation_ref"]["byproduct_reach_31337"]["mean"],
              out["D_imitation_ref"]["byproduct_reach_31337"]["succ"], "/20",
              flush=True)
    # curiosity gates evaluation (from recorded metrics only)
    if complete("A_replay") and complete("B_random") and complete("C_sham"):
        A, B, C = out["A_replay"], out["B_random"], out["C_sham"]
        out["curiosity_gates_eval"] = {
            "novel_rank1": bool(A.get("novel_score_rank") == 1),
            "novel_share_gt_1_6_and_gt_sham": bool(
                A["novel_choice_share"] > 1 / 6
                and A["novel_choice_share"] > C["novel_choice_share"]),
            "max_visit_share_le_0.35": bool(A["max_visit_share"] <= 0.35),
            "tip_coverage_ge_random": bool(A["tip_coverage"] >= B["tip_coverage"]),
            "teacher_dose_le_6": bool(A["teacher_dose"] <= 6),
            "common_probe_Areplay_lt_random_and_sham": bool(
                A["common_probe_after"]["mean"] < B["common_probe_after"]["mean"]
                and A["common_probe_after"]["mean"] < C["common_probe_after"]["mean"]),
            "mechanism_Areplay_lt_Enoreplay": None}  # v14 E dropped
        dump()
    if only is None:
        # v14 distillation fork + planning reference
        fm_a = A_FM[0]
        if fm_a is None:
            fm_a = make_fm(SEED); z = np.load(os.environ.get("FM_PATH","fm_v15_seed28.npz"))
            fm_a.W1, fm_a.b1, fm_a.W2, fm_a.b2, fm_a.Wlin = \
                z["W1"], z["b1"], z["W2"], z["b2"], z["Wlin"]
        motorperm = copy.deepcopy(fm_a)
        motorperm.W1[:, 8:12] = motorperm.W1[:, [10, 11, 8, 9]]
        motorperm.Wlin[:, 8:12] = motorperm.Wlin[:, [10, 11, 8, 9]]
        df = out.get("distill_fork") if isinstance(out.get("distill_fork"), dict) else {}
        df.setdefault("note", "FM self-distillation from A_replay fork; 60 paired "
                              "train eps seed51515 cap0.75; planner removed for "
                              "eval61616 brain-alone 40eps; gate distill_plan < "
                              "motorperm AND < exposure_no_learn")
        out["distill_fork"] = df
        if "fork_brain_alone_eval61616" not in df:
            b = NativeBrain.load_full(os.environ.get("FORK_PATH","fork_v15_seed28.npz"))
            df["fork_brain_alone_eval61616"] = eval_brain_alone(b, world)
            del b; gc.collect(); dump()
            print("FORK alone", df["fork_brain_alone_eval61616"]["mean"],
                  df["fork_brain_alone_eval61616"]["succ"], "/40", flush=True)
        for name, fm, learn, mode in (("distill_plan", fm_a, True, "plan"),
                                ("distill_motorperm", motorperm, True, "plan"),
                                ("distill_randdir", fm_a, True, "randdir"),
                                ("distill_own_only", fm_a, True, "own_only"),
                                ("distill_plan_fade", fm_a, True, "fade"),
                                ("exposure_no_learn", fm_a, False, "plan")):
            if name not in df:
                df[name] = distill_arm(name, os.environ.get("FORK_PATH","fork_v15_seed28.npz"), fm,
                                       world, learn=learn, mode=mode)
                out["distill_fork"] = df; dump()
        if all(k in df for k in ("distill_plan", "distill_motorperm",
                                 "distill_randdir", "distill_own_only",
                                 "distill_plan_fade", "exposure_no_learn")):
            ev = {k: df[k]["eval61616_brain_alone"] for k in
                  ("distill_plan", "distill_motorperm", "distill_randdir",
                   "distill_own_only", "distill_plan_fade",
                   "exposure_no_learn")}
            for sham in ("distill_motorperm", "distill_randdir",
                         "distill_own_only", "distill_plan_fade",
                         "exposure_no_learn"):
                df[f"paired_plan_minus_{sham}"] = paired_stats(
                    ev["distill_plan"]["finals"], ev[sham]["finals"])
            df["gate_plan_lt_motorperm_randdir_ownonly_exposure"] = bool(
                ev["distill_plan"]["mean"] < ev["distill_motorperm"]["mean"]
                and ev["distill_plan"]["mean"] < ev["distill_randdir"]["mean"]
                and ev["distill_plan"]["mean"] < ev["distill_own_only"]["mean"]
                and ev["distill_plan"]["mean"] < ev["exposure_no_learn"]["mean"])
            df["secondary_fade_lt_plan"] = bool(
                ev["distill_plan_fade"]["mean"] < ev["distill_plan"]["mean"])
            df["secondary_plan_lt_fork_baseline"] = bool(
                ev["distill_plan"]["mean"]
                < df["fork_brain_alone_eval61616"]["mean"])
            out["distill_fork"] = df; dump()
            print("DISTILL GATE", df["gate_plan_lt_motorperm_randdir_ownonly_exposure"],
                  {k: (v["mean"], v["succ"]) for k, v in ev.items()},
                  "fork", df["fork_brain_alone_eval61616"]["mean"], flush=True)
    dump(); print("ALL DONE wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
