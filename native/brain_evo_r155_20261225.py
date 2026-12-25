#!/usr/bin/env python3
"""r155 brain-region EVOLUTION period (owner correction 2026-12-25 17:01:
now NO teaching, mainly brain-region evolution). All curriculum/preschool/
teacher trials/glyph-card TRAINING paused; curriculum docs retained for
after evolution. Round = cumulative total round 155, gen-3 clone
population, region 1 SENSORY -> 2 MOTOR interface readout collapse
(representation separable 59.1% at r154 but slot mapping collapses).

Method: clone population (10 variants) from main slot-b checkpoint
(read-only source; main adnl-main-individual-1 NOT taught, NOT reset,
NOT saved, memory continuous). Variants mutate STRUCTURE only:
inter-region connection balance/centering/density (W_mh), sensory gain
(W_sh), recurrent density/gain (W_hh), motor threshold structure.
Plasticity parameters not mutated this gen because no learning runs.
Probe stimuli (glyph/referent cards) are MEASUREMENT ONLY: zero
learn_teacher / learn_reward / learn_hebbian calls, no motor bias, no
reward, no teacher signal; weights frozen during probing; thresholds
snapshot-restored per trial (intrinsic homeostasis does not accumulate
across probe trials); state reset between probe trials except the
delay-retention pairs. Fitness = INTERNAL probes only (no correct-slot
accuracy in fitness; choice distribution reported descriptively):
  fitness = 0.25*representation_separability (split-half nearest
            centroid of hidden spike counts, stimulus identity)
          + 0.20*unseen_variant_transfer (centroids from sans trials,
            tested on serif trials)
          + 0.20*choice_entropy_norm (abstain/slot0/1/2, /log4)
          + 0.15*delay_choice_consistency (same stimulus re-presented
            after 30 distractor ticks, same choice fraction)
          + 0.10*predictability (1 - min(persistence_pred_err/0.05,1);
            persistence = predict hid_spk[t] by hid_spk[t-1], MSE)
          + 0.10*fake_suppression (clip(1 - mag_fake/mag_taught,0,1))
Energy (spikes/trial, ticks, wall) and mutation distance from source
reported; energy is a gate constraint, not in composite.
Screen on probe set A (48 taught 16/target half serif + 12 fake +
15 delay pairs), then REPLICATION on fresh probe set B (new jitter/
perm/sensory-noise seeds) for control + screen winner only.
Predeclared gate (selection, NOT migration this round): winner fitness
>= control+0.05 on BOTH sets AND all 3 slots chosen >=10% each on both
AND separability >= control-0.02 both AND delay consistency >=
control-0.10 both AND spikes/trial <= 1.2x control both. Pass ->
candidate for shadow/growth migration next round with pre/post old-
ability + memory-continuity re-verification and rollback slot; fail ->
NOT VERIFIED, no migration, main untouched either way this round.
FM err_clip=0.02 / replay 50% / distillation paused untouched (aux not
loaded). No claim of learning/curiosity/consciousness/emotion.
Imported-base provenance: none; native individual, clone source is
main checkpoint b (see state origin)."""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "34")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import lesson001_r152_20261225 as L
from core import NativeBrain

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

FILES = ("main_checkpoint_a.npz", "main_checkpoint_b.npz",
         "main_individual_aux.npz", "main_individual_state.json")
pre = {f: sha(os.path.join(HERE, f)) for f in FILES}
state = json.load(open(os.path.join(HERE, "main_individual_state.json")))
assert state["checkpoint"] == "main_checkpoint_b.npz"
assert pre["main_checkpoint_b.npz"] == state["checkpoint_sha256"]
print("PRE_SHA", json.dumps(pre), "cum_eps",
      state["cumulative_curiosity_episodes"], "teacher_cum",
      state["cumulative_teacher_dose"], flush=True)

# ---------------- probe sets (measurement only, paired across variants)
def make_probe_set(seed):
    """Return list of dicts with pre-rendered stimulus + sensory seed.
    Identical stimuli/noise for every variant (paired design)."""
    rng = np.random.default_rng(seed)
    L.rng = np.random.default_rng(seed + 1)  # jitter/size inside stimulus()
    rows = []
    specs = []
    for tg in range(3):
        for i in range(16):
            specs.append((tg, i >= 8, None))          # half serif = unseen variant
    for i in range(12):
        specs.append((i % 3, False, int(rng.integers(1 << 30))))  # fake glyphs
    rng.shuffle(specs)
    for tg, serif, fake in specs:
        perm = rng.permutation(3).tolist()
        vis, audio, correct = L.stimulus("glyph2ref", tg, perm, serif, fake)
        rows.append({"target": tg, "serif": bool(serif), "fake": fake is not None,
                     "correct_slot": int(correct), "vis": vis, "audio": audio,
                     "sens_seed": int(rng.integers(1 << 31))})
    delay = []
    for tg in range(3):
        for i in range(5):
            perm = rng.permutation(3).tolist()
            vis, audio, correct = L.stimulus("glyph2ref", tg, perm, False, None)
            delay.append({"target": tg, "serif": False, "fake": False,
                          "correct_slot": int(correct), "vis": vis, "audio": audio,
                          "sens_seed": int(rng.integers(1 << 31)),
                          "sens_seed2": int(rng.integers(1 << 31)),
                          "distractor_seed": int(rng.integers(1 << 31))})
    return rows, delay

SET_A = make_probe_set(20261225155)
SET_B = make_probe_set(20261225999)   # replication, fresh seeds

# ---------------- structural mutations (clones only)
def group_slices(brain):
    indptr = brain.W_mh.indptr; per = brain.n_motor // 4
    return [(indptr[g * per], indptr[(g + 1) * per]) for g in range(4)]

def mut_none(b): return {}
def mut_mh_group_balance(b):
    d = b.W_mh.data; sl = group_slices(b)
    totals = np.array([np.abs(d[a:z]).sum() for a, z in sl])
    scales = totals.mean() / totals
    for (a, z), s in zip(sl, scales): d[a:z] *= np.float32(s)
    return {"group_abs_totals_before": [round(float(x), 1) for x in totals],
            "group_scales": [round(float(x), 4) for x in scales]}
def mut_mh_center(b):
    d = b.W_mh.data; means = []
    for a, z in group_slices(b):
        means.append(float(d[a:z].mean())); d[a:z] -= np.float32(means[-1])
    return {"group_means_removed": [round(x, 6) for x in means]}
def mut_thr_m_reset(b):
    old = [round(float(b.thr_m[g * 2500:(g + 1) * 2500].mean()), 4) for g in range(4)]
    b.thr_m = np.tile(np.linspace(0.7, 1.3, b.n_motor // 4, dtype=np.float32), 4)
    return {"thr_m_group_means_before": old}
def mut_sh_gain(f):
    def m(b): b.W_sh.data *= np.float32(f); return {"W_sh_gain": f}
    return m
def mut_hh_gain(f):
    def m(b): b.W_hh.data *= np.float32(f); return {"W_hh_gain": f}
    return m
def mut_mh_prune30(b):
    d = b.W_mh.data
    thr = np.quantile(np.abs(d), 0.30)
    keep = np.abs(d) > thr
    d[~keep] = 0; d[keep] *= np.float32(1.0 / 0.70)
    return {"pruned_frac": round(float((~keep).mean()), 4),
            "effective_nnz": int(keep.sum())}
def mut_combo(b):
    info = mut_mh_group_balance(b); info.update(mut_hh_gain(0.5)(b)); return info

VARIANTS = [
    ("control_clone", mut_none),
    ("mh_group_balance", mut_mh_group_balance),
    ("mh_center_per_group", mut_mh_center),
    ("thr_m_reset", mut_thr_m_reset),
    ("sh_gain_1.3", mut_sh_gain(1.3)),
    ("sh_gain_0.7", mut_sh_gain(0.7)),
    ("hh_gain_0.5", mut_hh_gain(0.5)),
    ("hh_gain_1.5", mut_hh_gain(1.5)),
    ("mh_prune30_rescale", mut_mh_prune30),
    ("combo_balance_hh0.5", mut_combo),
]

# ---------------- probe measurement (no learning anywhere)
def present(brain, row, sens_seed):
    """10 ticks stimulus, return choice/mag/hid_sum/pred_err/spikes."""
    srng = np.random.default_rng(sens_seed)
    torques, hid_sum, hid_rates = [], np.zeros(brain.n_hid, np.float32), []
    prev_hid, pred_se, pred_n, spk0 = None, 0.0, 0, brain.spikes_total
    for t in range(L.TICKS):
        out = brain.step(L.sens_vector(row["vis"], row["audio"], srng),
                         thr_m_rate=0.0)          # no bias, no teacher
        hid = brain._hid_spk
        if prev_hid is not None:
            pred_se += float(np.mean((hid - prev_hid) ** 2)); pred_n += 1
        prev_hid = hid.copy()
        hid_rates.append(out["hid_rate"]); hid_sum += hid
        if t >= L.TICKS - 5: torques.append(brain.torque().copy())
    tv = np.mean(torques, axis=0); mag = float(np.linalg.norm(tv))
    choice = -1 if mag < L.ABSTAIN else int(np.argmax(L.SLOT_DIR @ (tv / mag)))
    return {"choice": choice, "mag": mag, "hid_sum": hid_sum,
            "hid_rate": float(np.mean(hid_rates)),
            "pred_err": pred_se / max(pred_n, 1),
            "spikes": int(brain.spikes_total - spk0)}

def run_variant(name, mut, probe_set):
    rows, delay_rows = probe_set
    t0 = time.time()
    brain = NativeBrain.load_full(os.path.join(HERE, "main_checkpoint_b.npz"))
    src = {m: getattr(brain, m).data.copy() for m in ("W_sh", "W_hh", "W_mh")}
    mut_info = mut(brain)
    mut_l2 = {m: round(float(np.linalg.norm(getattr(brain, m).data - src[m])), 4)
              for m in src}
    thr_h0, thr_m0 = brain.thr_h.copy(), brain.thr_m.copy()
    tick0 = brain.tick
    results = []
    for row in rows:                      # clean measurement per trial
        brain.reset_state(); brain.thr_h[:] = thr_h0; brain.thr_m[:] = thr_m0
        r = present(brain, row, row["sens_seed"])
        r.update({k: row[k] for k in ("target", "serif", "fake", "correct_slot")})
        results.append(r)
    delay = []
    for row in delay_rows:                # retention: no reset across pair
        brain.reset_state(); brain.thr_h[:] = thr_h0; brain.thr_m[:] = thr_m0
        r1 = present(brain, row, row["sens_seed"])
        drng = np.random.default_rng(row["distractor_seed"])
        for _ in range(30):
            brain.step(brain.encode(drng.uniform(-1, 1, 8)), thr_m_rate=0.0)
        r2 = present(brain, row, row["sens_seed2"])
        cos = float(r1["hid_sum"] @ r2["hid_sum"] /
                    (np.linalg.norm(r1["hid_sum"]) * np.linalg.norm(r2["hid_sum"]) + 1e-9))
        delay.append({"target": row["target"], "choice1": r1["choice"],
                      "choice2": r2["choice"], "same_choice": r1["choice"] == r2["choice"],
                      "hid_cosine": round(cos, 4)})
    ticks = int(brain.tick - tick0); wall = time.time() - t0
    del brain

    taught = [r for r in results if not r["fake"]]
    fake = [r for r in results if r["fake"]]
    # representation separability: stratified split-half nearest centroid
    def centroid_acc(train, test):
        Xtr = np.stack([r["hid_sum"] for r in train]).astype(np.float64)
        Xte = np.stack([r["hid_sum"] for r in test]).astype(np.float64)
        Xtr /= (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-9)
        Xte /= (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-9)
        cents = []
        for tg in range(3):
            sel = [i for i, r in enumerate(train) if r["target"] == tg]
            cents.append(Xtr[sel].mean(axis=0))
        pred = np.argmax(Xte @ np.stack(cents).T, axis=1)
        y = np.array([r["target"] for r in test])
        return float(np.mean(pred == y))
    tr, te = [], []
    for tg in range(3):
        sub = [r for r in taught if r["target"] == tg]
        tr += sub[::2]; te += sub[1::2]
    sep = centroid_acc(tr, te)
    sans = [r for r in taught if not r["serif"]]
    serif = [r for r in taught if r["serif"]]
    transfer = centroid_acc(sans, serif)
    dist = [sum(r["choice"] == s for r in taught) for s in (-1, 0, 1, 2)]
    p = np.array(dist, float) / max(sum(dist), 1)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(4))
    mag_t = float(np.mean([r["mag"] for r in taught]))
    mag_f = float(np.mean([r["mag"] for r in fake]))
    fake_supp = float(np.clip(1.0 - mag_f / max(mag_t, 1e-9), 0, 1))
    pred_err = float(np.mean([r["pred_err"] for r in taught]))
    delay_cons = float(np.mean([d["same_choice"] for d in delay]))
    fitness = (0.25 * sep + 0.20 * transfer + 0.20 * ent + 0.15 * delay_cons
               + 0.10 * (1 - min(pred_err / 0.05, 1.0)) + 0.10 * fake_supp)
    out = {"variant": name, "mutation": mut_info, "mutation_l2": mut_l2,
           "fitness": round(fitness, 4),
           "separability": round(sep, 4), "serif_transfer": round(transfer, 4),
           "choice_entropy_norm": round(ent, 4),
           "choice_dist_abstain012_taught": dist,
           "slot_shares": [round(float(x), 4) for x in p[1:]],
           "delay_choice_consistency": round(delay_cons, 4),
           "delay_hid_cosine_mean": round(float(np.mean([d["hid_cosine"] for d in delay])), 4),
           "pred_err_persistence": round(pred_err, 5),
           "mag_taught_mean": round(mag_t, 4), "mag_fake_mean": round(mag_f, 4),
           "fake_suppression": round(fake_supp, 4),
           "fake_choice_dist": [sum(r["choice"] == s for r in fake) for s in (-1, 0, 1, 2)],
           "hid_rate_mean": round(float(np.mean([r["hid_rate"] for r in taught])), 5),
           "spikes_per_trial": round(float(np.mean([r["spikes"] for r in results])), 1),
           "ticks": ticks, "wall_s": round(wall, 1),
           "descriptive_slot_acc_not_in_fitness": round(
               float(np.mean([r["choice"] == r["correct_slot"] for r in taught])), 4)}
    print(name, json.dumps(out, ensure_ascii=False), flush=True)
    return out

t0 = time.time()
screen = [run_variant(n, m, SET_A) for n, m in VARIANTS]
ctrl_a = screen[0]
winner = max(screen[1:], key=lambda r: r["fitness"])
print("SCREEN_WINNER", winner["variant"], winner["fitness"],
      "control", ctrl_a["fitness"], flush=True)
mut_map = dict(VARIANTS)
rep_ctrl = run_variant("control_clone", mut_map["control_clone"], SET_B)
rep_win = run_variant(winner["variant"], mut_map[winner["variant"]], SET_B)

def gate_one(win, ctrl):
    return bool(win["fitness"] >= ctrl["fitness"] + 0.05
                and all(s >= 0.10 for s in win["slot_shares"])
                and win["separability"] >= ctrl["separability"] - 0.02
                and win["delay_choice_consistency"] >= ctrl["delay_choice_consistency"] - 0.10
                and win["spikes_per_trial"] <= 1.2 * ctrl["spikes_per_trial"])
gate = gate_one(winner, ctrl_a) and gate_one(rep_win, rep_ctrl)
post = {f: sha(os.path.join(HERE, f)) for f in FILES}
main_untouched = post == pre
print("GATE", gate, "winner", winner["variant"],
      "screen", winner["fitness"], "vs", ctrl_a["fitness"],
      "replication", rep_win["fitness"], "vs", rep_ctrl["fitness"],
      "main_untouched", main_untouched, flush=True)
result = {"round_overall": 155, "generation": 3,
          "type": "clone_brain_region_evolution_no_teaching",
          "region": "1_sensory->2_motor_interface",
          "owner_correction": "2026-12-25 17:01 no teaching, brain-region evolution period; curriculum paused/retained",
          "date": time.strftime("%Y-%m-%d %H:%M %Z"),
          "identity_main": state["identity"], "main_untouched": main_untouched,
          "pre_sha": pre, "post_sha": post,
          "cum_curiosity_episodes_unchanged": state["cumulative_curiosity_episodes"],
          "teacher_demo_cum_unchanged": state["cumulative_teacher_dose"],
          "teaching_trials_this_round": 0, "learn_calls_this_round": 0,
          "fitness_formula": "0.25 sep + 0.20 serif_transfer + 0.20 entropy + 0.15 delay_cons + 0.10 predictability + 0.10 fake_suppression; correct-slot acc NOT in fitness",
          "gate_predeclared": "winner fitness>=control+0.05 both sets, all slot shares>=0.10 both, sep>=ctrl-0.02, delay>=ctrl-0.10, spikes<=1.2x ctrl; pass=candidate for next-round shadow/growth migration only, no migration this round",
          "gate_pass": gate, "screen_set_A": screen,
          "replication_set_B": {"control": rep_ctrl, "winner": rep_win},
          "selected": winner["variant"] if gate else None,
          "eliminated": [r["variant"] for r in screen[1:] if r["variant"] != winner["variant"]],
          "wall_s": round(time.time() - t0, 1),
          "notes": "main not taught/reset/saved; FM err_clip=0.02 replay50% distillation paused untouched; no learning/curiosity/consciousness/emotion claim; NOT VERIFIED unless gate passes and migration re-verification later passes"}
with open(os.path.join(HERE, "brain_evo_r155_20261225.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("R155 DONE gate", gate, "wall", result["wall_s"], flush=True)
