#!/usr/bin/env python3
"""r165 brain-region EVOLUTION period (owner 2026-12-25 17:01: no teaching).
Round=cumulative total 165, gen-13 STATE SWITCH, region 1 SENSORY->2 MOTOR.
Follows r164 predeclared next step: candidate main_checkpoint_candidate_
r164_gen12.npz passed exact/untouched/fresh-set-E gate (5 fresh sets total).
Steps: (1) write state backup NEW file + verify sha; (2) modify ONLY state
checkpoint->candidate, checkpoint_sha256->candidate sha, slot->
candidate_r164, add growth_migration_r165 record; identity/cum2812/
teacher52/rounds/lessons/all other fields deep-equal verified; (3) fresh
probe set F (seed 20261225165) same fitness+gate candidate vs slot-b
control + candidate double-load exact + untouched-vs-b + a/b/aux/candidate
sha unchanged + state sha as written. ANY fail -> restore state bytes from
backup (rollback to slot b, candidate kept). All pass -> candidate confirmed
main slot; b retained rollback, a not overwritten. Zero learn calls,
weights frozen in probes. FM err_clip=0.02/replay50%/distillation paused.
No learning/curiosity/consciousness/emotion claim. Provenance: native main
individual slot b copy + winner structure thrx0.4+prune30+thry0.25+xjoint1.5."""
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
        for i in range(24):
            specs.append((tg, i >= 12, None))         # half serif = unseen variant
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
        for i in range(6):
            perm = rng.permutation(3).tolist()
            vis, audio, correct = L.stimulus("glyph2ref", tg, perm, False, None)
            delay.append({"target": tg, "serif": False, "fake": False,
                          "correct_slot": int(correct), "vis": vis, "audio": audio,
                          "sens_seed": int(rng.integers(1 << 31)),
                          "sens_seed2": int(rng.integers(1 << 31)),
                          "distractor_seed": int(rng.integers(1 << 31))})
    return rows, delay

SET_F = make_probe_set(20261225165)   # fresh post-switch set F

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
def mut_mh_prune_frac(frac):
    def m(b):
        d = b.W_mh.data
        thr = np.quantile(np.abs(d), frac)
        keep = np.abs(d) > thr
        d[~keep] = 0; d[keep] *= np.float32(1.0 / (1.0 - frac))
        return {"prune_frac_target": frac, "pruned_frac": round(float((~keep).mean()), 4),
                "effective_nnz": int(keep.sum())}
    return m
def _thr_scale_groups(b, factors):
    per=b.n_motor//4; before=[round(float(b.thr_m[g*per:(g+1)*per].mean()),4) for g in range(4)]
    for g,f in enumerate(factors): b.thr_m[g*per:(g+1)*per]*=np.float32(f)
    after=[round(float(b.thr_m[g*per:(g+1)*per].mean()),4) for g in range(4)]
    return {"thr_m_group_means_before":before,"thr_m_factors":[round(float(f),4) for f in factors],"thr_m_group_means_after":after}
def mut_thr_x_sym(b):
    per=b.n_motor//4; m0=float(b.thr_m[:per].mean()); m1=float(b.thr_m[per:2*per].mean())
    gm=(m0*m1)**0.5; return _thr_scale_groups(b,[gm/m0,gm/m1,1.0,1.0])
def mut_thr_x_dose(dose):
    def m(b):
        per=b.n_motor//4; m0=float(b.thr_m[:per].mean()); m1=float(b.thr_m[per:2*per].mean())
        gm=(m0*m1)**0.5
        info=_thr_scale_groups(b,[(gm/m0)**dose,(gm/m1)**dose,1.0,1.0])
        info["thr_x_dose_log_interp"]=dose
        return info
    return m

def mut_thr_y_dose(dose):
    def m(b):
        per=b.n_motor//4; m2=float(b.thr_m[2*per:3*per].mean()); m3=float(b.thr_m[3*per:4*per].mean())
        gm=(m2*m3)**0.5
        info=_thr_scale_groups(b,[1.0,1.0,(gm/m2)**dose,(gm/m3)**dose])
        info={("thr_y_"+k if k.startswith("thr_m_") else k):v for k,v in info.items()}
        info["thr_y_dose_log_interp"]=dose
        return info
    return m
def mut_mh_group_gain(g,f):
    def m(b):
        a,z=group_slices(b)[g]; b.W_mh.data[a:z]*=np.float32(f)
        return {"W_mh_group_gain":[g,f]}
    return m
def mut_mh_x_joint(f):
    def m(b):
        for g in (0,1):
            a,z=group_slices(b)[g]; b.W_mh.data[a:z]*=np.float32(f)
        return {"W_mh_x_joint_gain_g01":f}
    return m
def mut_mh_x_asym(f0,f1):
    def m(b):
        for g,f in ((0,f0),(1,f1)):
            a,z=group_slices(b)[g]; b.W_mh.data[a:z]*=np.float32(f)
        return {"W_mh_x_asym_gain":[f0,f1]}
    return m
def mut_thr_xy_sym(b):
    per=b.n_motor//4; ms=[float(b.thr_m[g*per:(g+1)*per].mean()) for g in range(4)]
    gm=float(np.exp(np.mean(np.log(ms)))); return _thr_scale_groups(b,[gm/m for m in ms])
def combo(*muts):
    def m(b):
        info={}
        for fn in muts: info.update(fn(b))
        return info
    return m

def _base(thrx,sh,*extra):
    muts=[mut_thr_x_dose(thrx)]
    if sh!=1.0: muts.append(mut_sh_gain(sh))
    muts.append(mut_mh_prune30); muts.extend(extra)
    return combo(*muts)
def _q(thrx,sh,xjoint,prune_frac=0.30,thry=0.25):
    muts=[mut_thr_x_dose(thrx)]
    if sh!=1.0: muts.append(mut_sh_gain(sh))
    muts.append(mut_mh_prune30 if prune_frac==0.30 else mut_mh_prune_frac(prune_frac))
    muts.append(mut_thr_y_dose(thry)); muts.append(mut_mh_x_joint(xjoint))
    return combo(*muts)
WINNER_MUT = _q(0.4,1.0,1.5)  # thrx0.4 + sh1.0(none) + prune30 + thry0.25 + xjoint1.5
CANDIDATE = "main_checkpoint_candidate_r164_gen12.npz"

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
    return {"choice": choice, "mag": mag, "torque": tv, "motor_rate": brain.motor_rate.copy(), "hid_sum": hid_sum,
            "hid_rate": float(np.mean(hid_rates)),
            "pred_err": pred_se / max(pred_n, 1),
            "spikes": int(brain.spikes_total - spk0)}

def run_variant(name, mut, probe_set, load_file="main_checkpoint_b.npz"):
    rows, delay_rows = probe_set
    t0 = time.time()
    brain = NativeBrain.load_full(os.path.join(HERE, load_file))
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
        zero = np.zeros(brain.n_sens, np.float32)
        for _ in range(20):  # washout: decay state carry before re-present
            brain.step(zero, thr_m_rate=0.0)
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
           "torque_mean_taught": [round(float(x),4) for x in np.mean([r["torque"] for r in taught],axis=0)], "motor_group_rate_mean_taught": [round(float(x),4) for x in np.mean([r["motor_rate"] for r in taught],axis=0)], "torque_x_std_taught": round(float(np.std([r["torque"][0] for r in taught])),4),
           "torque_y_std_taught": round(float(np.std([r["torque"][1] for r in taught])),4),
           "torque_x_between_target_var_ratio": round(float(np.var([np.mean([r["torque"][0] for r in taught if r["target"]==tg]) for tg in range(3)]) / max(np.var([r["torque"][0] for r in taught]),1e-12)),4),
           "torque_x_mean_by_target": [round(float(np.mean([r["torque"][0] for r in taught if r["target"]==tg])),4) for tg in range(3)],
           "torque_y_mean_by_target": [round(float(np.mean([r["torque"][1] for r in taught if r["target"]==tg])),4) for tg in range(3)],
           "torque_x_quantiles_taught": [round(float(q),4) for q in np.quantile([r["torque"][0] for r in taught],[0.05,0.25,0.5,0.75,0.95])],
           "frac_x_lt_neg0577y_taught": round(float(np.mean([r["torque"][0] < -0.577*r["torque"][1] for r in taught])),4),
           "frac_x_gt_pos0577y_taught": round(float(np.mean([r["torque"][0] > 0.577*r["torque"][1] for r in taught])),4),
           "descriptive_slot_acc_not_in_fitness": round(
               float(np.mean([r["choice"] == r["correct_slot"] for r in taught])), 4)}
    print(name, json.dumps(out, ensure_ascii=False), flush=True)
    return out

t0 = time.time()
def gate_one(win, ctrl):
    return bool(win["fitness"] >= ctrl["fitness"] + 0.05
                and all(s >= 0.10 for s in win["slot_shares"])
                and win["separability"] >= ctrl["separability"] - 0.02
                and win["delay_choice_consistency"] >= ctrl["delay_choice_consistency"] - 0.10
                and win["spikes_per_trial"] <= 1.2 * ctrl["spikes_per_trial"])
def gate_items(win, ctrl):
    return {"fitness_ge_ctrl_plus_0.05": bool(win["fitness"] >= ctrl["fitness"] + 0.05),
            "fitness_delta": round(win["fitness"]-ctrl["fitness"],4),
            "all_slot_shares_ge_0.10": bool(all(s >= 0.10 for s in win["slot_shares"])),
            "sep_ge_ctrl_minus_0.02": bool(win["separability"] >= ctrl["separability"] - 0.02),
            "delay_ge_ctrl_minus_0.10": bool(win["delay_choice_consistency"] >= ctrl["delay_choice_consistency"] - 0.10),
            "spikes_le_1.2x_ctrl": bool(win["spikes_per_trial"] <= 1.2 * ctrl["spikes_per_trial"]),
            "spikes_ratio": round(win["spikes_per_trial"]/ctrl["spikes_per_trial"],4)}


# ---- gen-13 state switch (r164 predeclared), rollback = backup bytes
import copy, shutil
CAND_SHA_EXPECTED = "c5a70d53eca6950fc4b6e3d729ff2538484d6cec6d092c7d7739940ed6c73897"
BACKUP = "main_individual_state_backup_r165_pre_switch.json"
state_path = os.path.join(HERE, "main_individual_state.json")
backup_path = os.path.join(HERE, BACKUP)
cand_path = os.path.join(HERE, CANDIDATE)
assert not os.path.exists(backup_path), "backup exists, refusing overwrite"
assert sha(cand_path) == CAND_SHA_EXPECTED, "candidate sha mismatch pre-switch"
orig_state_bytes = open(state_path, "rb").read()
orig_state_sha = hashlib.sha256(orig_state_bytes).hexdigest()
assert orig_state_sha == pre["main_individual_state.json"]
# (1) backup new file, verify
with open(backup_path, "xb") as f: f.write(orig_state_bytes)
backup_sha = sha(backup_path)
assert backup_sha == orig_state_sha
print("BACKUP", BACKUP, backup_sha, flush=True)
# (2) modify only checkpoint fields + migration record
new_state = copy.deepcopy(state)
new_state["checkpoint"] = CANDIDATE
new_state["checkpoint_sha256"] = CAND_SHA_EXPECTED
new_state["slot"] = "candidate_r164"
new_state["growth_migration_r165"] = {
    "round_overall": 165, "generation": 13,
    "from_checkpoint": "main_checkpoint_b.npz",
    "from_checkpoint_sha256": pre["main_checkpoint_b.npz"],
    "to_checkpoint": CANDIDATE, "to_checkpoint_sha256": CAND_SHA_EXPECTED,
    "winner_structure": "thrx0.4+sh1.0+prune30+thry0.25+xjoint1.5",
    "basis": "r162 sets A/B + r163 sets C/D + r164 set E fresh-probe gates all pass; exact reload; untouched vs slot b except thr_m/W_mh_data",
    "state_backup": BACKUP, "state_backup_sha256": backup_sha,
    "rollback": "restore state bytes from backup; slot b retained; a slot not overwritten",
    "cum_curiosity_episodes_at_switch": state["cumulative_curiosity_episodes"],
    "teacher_cum_at_switch": state["cumulative_teacher_dose"]}
changed_state_keys = sorted(k for k in set(state) | set(new_state)
                            if state.get(k) != new_state.get(k))
other_fields_equal = all(state[k] == new_state[k] for k in state
                         if k not in ("checkpoint", "checkpoint_sha256", "slot"))
assert changed_state_keys == ["checkpoint", "checkpoint_sha256",
                              "growth_migration_r165", "slot"], changed_state_keys
assert other_fields_equal
tmp_path = state_path + ".tmp_r165"
with open(tmp_path, "w") as f: json.dump(new_state, f, ensure_ascii=False, indent=1)
os.replace(tmp_path, state_path)
switched_state_sha = sha(state_path)
reread = json.load(open(state_path))
state_reread_ok = bool(reread == new_state
                       and reread["checkpoint"] == CANDIDATE
                       and reread["checkpoint_sha256"] == CAND_SHA_EXPECTED
                       and reread["identity"] == "adnl-main-individual-1"
                       and reread["cumulative_curiosity_episodes"] == 2812
                       and reread["cumulative_teacher_dose"] == 52
                       and len(reread["rounds"]) == len(state["rounds"])
                       and reread["lessons"] == state["lessons"])
print("STATE_SWITCHED sha", switched_state_sha, "changed_keys",
      changed_state_keys, "other_fields_equal", other_fields_equal,
      "reread_ok", state_reread_ok, flush=True)

# (3) candidate double-load exact + untouched vs slot b
def snapshot(brain):
    d = {"seed": brain.seed, "tick": brain.tick,
         "spikes_total": brain.spikes_total, "n_hid": brain.n_hid,
         "growth_history": str(brain.growth_history)}
    for a in ("v_h","v_m","v_mod","motor_rate","elig_hid","thr_h","thr_m",
              "ref_h","ref_m","rate_hid","trace_sens"):
        d[a] = getattr(brain, a).copy()
    for name in ("W_sh","W_hh","W_mh","W_hmod","W_modh"):
        m = getattr(brain, name).tocsr()
        d[name+"_data"] = m.data.copy(); d[name+"_indices"] = m.indices.copy()
        d[name+"_indptr"] = m.indptr.copy(); d[name+"_shape"] = tuple(m.shape)
    return d
def snap_equal(x, y):
    out = {}
    for k in x:
        if isinstance(x[k], np.ndarray):
            out[k] = bool(x[k].shape == y[k].shape and np.array_equal(x[k], y[k]))
        else:
            out[k] = bool(x[k] == y[k])
    return out
cand1 = NativeBrain.load_full(cand_path); snap_c1 = snapshot(cand1); del cand1
cand2 = NativeBrain.load_full(cand_path); snap_c2 = snapshot(cand2); del cand2
exact_items = snap_equal(snap_c1, snap_c2); exact_all = all(exact_items.values())
b_brain = NativeBrain.load_full(os.path.join(HERE, "main_checkpoint_b.npz"))
snap_b = snapshot(b_brain); del b_brain
untouched_keys = [k for k in snap_b if k not in ("thr_m", "W_mh_data")]
untouched_items = {k: snap_equal({k: snap_b[k]}, {k: snap_c1[k]})[k]
                   for k in untouched_keys}
untouched_all = all(untouched_items.values())
changed_keys = [k for k in snap_b
                if not snap_equal({k: snap_b[k]}, {k: snap_c1[k]})[k]]
print("EXACT double-load", exact_all, "untouched_vs_b", untouched_all,
      "changed_keys", changed_keys, flush=True)

# (4) fresh probe set F: slot-b control vs candidate (now main slot)
ctrl = run_variant("slot_b_control", mut_none, SET_F)
mig = run_variant("candidate_r164_main_slot", mut_none, SET_F, load_file=CANDIDATE)
gi = gate_items(mig, ctrl); gate_f = gate_one(mig, ctrl)
old_cap = {"serif_transfer_ge_ctrl_minus_0.02": bool(mig["serif_transfer"] >= ctrl["serif_transfer"] - 0.02),
           "serif_transfer_delta": round(mig["serif_transfer"]-ctrl["serif_transfer"],4),
           "separability_delta": round(mig["separability"]-ctrl["separability"],4),
           "delay_delta": round(mig["delay_choice_consistency"]-ctrl["delay_choice_consistency"],4),
           "pred_err_le_ctrl_plus_0.001": bool(mig["pred_err_persistence"] <= ctrl["pred_err_persistence"] + 0.001),
           "pred_err_delta": round(mig["pred_err_persistence"]-ctrl["pred_err_persistence"],5)}
old_cap_pass = bool(old_cap["serif_transfer_ge_ctrl_minus_0.02"]
                    and old_cap["pred_err_le_ctrl_plus_0.001"])
post = {f: sha(os.path.join(HERE, f)) for f in FILES}
cand_sha_post = sha(cand_path)
files_ok = bool(post["main_checkpoint_a.npz"] == pre["main_checkpoint_a.npz"]
                and post["main_checkpoint_b.npz"] == pre["main_checkpoint_b.npz"]
                and post["main_individual_aux.npz"] == pre["main_individual_aux.npz"]
                and post["main_individual_state.json"] == switched_state_sha
                and cand_sha_post == CAND_SHA_EXPECTED)
all_pass = bool(state_reread_ok and other_fields_equal and exact_all
                and untouched_all and changed_keys == ["thr_m", "W_mh_data"]
                and gate_f and old_cap_pass and files_ok)
rolled_back = False
if not all_pass:
    with open(tmp_path, "wb") as f: f.write(orig_state_bytes)
    os.replace(tmp_path, state_path)
    rolled_back = sha(state_path) == orig_state_sha
    post = {f: sha(os.path.join(HERE, f)) for f in FILES}
print("SET F gate", gate_f, "candidate", mig["fitness"], "control", ctrl["fitness"],
      "exact", exact_all, "untouched", untouched_all, "old_cap", old_cap_pass,
      "files_ok", files_ok, "ALL_PASS", all_pass, "rolled_back", rolled_back,
      flush=True)
result = {"round_overall": 165, "generation": 13,
          "type": "brain_region_evolution_state_switch_no_teaching",
          "region": "1_sensory->2_motor_interface",
          "owner_correction": "2026-12-25 17:01 no teaching, brain-region evolution period; curriculum paused/retained",
          "date": time.strftime("%Y-%m-%d %H:%M %Z"),
          "identity_main": state["identity"],
          "pre_sha": pre, "post_sha": post,
          "candidate_file": CANDIDATE, "candidate_sha256": cand_sha_post,
          "state_backup_file": BACKUP, "state_backup_sha256": backup_sha,
          "switched_state_sha256": switched_state_sha,
          "changed_state_keys": changed_state_keys,
          "other_state_fields_deep_equal": other_fields_equal,
          "state_reread_ok": state_reread_ok,
          "cum_curiosity_episodes_unchanged": 2812,
          "teacher_demo_cum_unchanged": 52,
          "teaching_trials_this_round": 0, "learn_calls_this_round": 0,
          "winner_structure": "thrx0.4+sh1.0+prune30+thry0.25+xjoint1.5",
          "exact_double_load_items": exact_items, "exact_double_load_all": exact_all,
          "untouched_vs_slot_b_items": untouched_items,
          "untouched_vs_slot_b_all": untouched_all,
          "changed_keys_vs_slot_b": changed_keys,
          "fitness_formula": "0.25 sep + 0.20 serif_transfer + 0.20 entropy + 0.15 delay_cons + 0.10 predictability + 0.10 fake_suppression; correct-slot acc NOT in fitness",
          "gate_predeclared": "r164 predeclared gen-13: state backup new file+sha; only checkpoint/checkpoint_sha256/slot + migration record change, identity/cum2812/teacher52/rounds/lessons/other fields unchanged; fresh set F same gate candidate vs slot-b control + candidate exact + file sha; any fail restore state bytes from backup (rollback slot b, candidate kept); all pass candidate confirmed main slot, b rollback retained, a not overwritten",
          "probe_set": "F 72 taught (24/class half serif)+12 fake+18 delay pairs (distractor30+washout20+re-present), fresh seed 20261225165; torque/fake/correct-slot diagnostics not in fitness",
          "set_F": {"control": ctrl, "candidate": mig, "gate_items": gi,
                    "gate_pass": gate_f, "old_capability": old_cap,
                    "old_capability_pass": old_cap_pass},
          "files_ok": files_ok, "all_pass": all_pass,
          "state_switch_kept": bool(all_pass), "rolled_back": rolled_back,
          "wall_s": round(time.time() - t0, 1),
          "notes": "main not taught/reset; identity/memory carriers untouched vs slot b except thr_m/W_mh_data; FM err_clip=0.02 replay50% distillation paused untouched (aux not loaded); no learning/curiosity/consciousness/emotion claim; correct-slot acc descriptive not in fitness; fake suppression unresolved item carried"}
with open(os.path.join(HERE, "brain_evo_r165_20261225.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("R165 DONE all_pass", all_pass, "rolled_back", rolled_back,
      "wall", result["wall_s"], flush=True)
