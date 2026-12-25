#!/usr/bin/env python3
"""r164 brain-region EVOLUTION period (owner 2026-12-25 17:01: no teaching).
Round=cumulative total 164, gen-12 GROWTH MIGRATION (candidate file only),
region 1 SENSORY->2 MOTOR. Follows r163 predeclared next step: winner
thrx0.4+sh1.0+prune30+thry0.25+xjoint1.5 passed shadow gate on fresh C/D
(and A/B in r162). Apply winner to COPY of slot b, write ONLY new file
main_checkpoint_candidate_r164_gen12.npz (abort if exists; b rollback
retained, a not overwritten, state/aux NOT modified, no state switch).
Verify exact reload, untouched components vs b exact, fresh probe set E
(seed 20261225164) same fitness+gate migrated-loaded vs pre-migration
control, old capability (sep/transfer/delay/pred_err) not degraded, memory
continuity (a/b/aux/state sha, cum/teacher unchanged). ANY fail -> delete
candidate, main stays slot b. All pass -> candidate kept/registered as
candidate main slot; state switch separate preclaration. Zero learn calls,
weights frozen in probes. FM err_clip=0.02/replay50%/distillation paused.
No learning/curiosity/consciousness/emotion claim. Provenance: native main
individual slot b copy."""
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

SET_E = make_probe_set(20261225164)   # fresh migration-verification set E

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

# ---- growth migration: apply winner to slot-b copy, write NEW file only
cand_path = os.path.join(HERE, CANDIDATE)
assert not os.path.exists(cand_path), "candidate exists, refusing overwrite"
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

src_brain = NativeBrain.load_full(os.path.join(HERE, "main_checkpoint_b.npz"))
snap_before = snapshot(src_brain)
mut_info = WINNER_MUT(src_brain)
snap_after = snapshot(src_brain)
src_brain.save_full(cand_path)
cand_sha = sha(cand_path); cand_bytes = os.path.getsize(cand_path)
reloaded = NativeBrain.load_full(cand_path)
snap_reloaded = snapshot(reloaded)
exact_items = snap_equal(snap_after, snap_reloaded)
exact_all = all(exact_items.values())
untouched_keys = ["seed","tick","spikes_total","n_hid","growth_history",
                  "v_h","v_m","v_mod","motor_rate","elig_hid","thr_h",
                  "ref_h","ref_m","rate_hid","trace_sens",
                  "W_sh_data","W_sh_indices","W_sh_indptr","W_sh_shape",
                  "W_hh_data","W_hh_indices","W_hh_indptr","W_hh_shape",
                  "W_hmod_data","W_hmod_indices","W_hmod_indptr","W_hmod_shape",
                  "W_modh_data","W_modh_indices","W_modh_indptr","W_modh_shape",
                  "W_mh_indices","W_mh_indptr","W_mh_shape"]
untouched_items = {k: snap_equal({k: snap_before[k]}, {k: snap_reloaded[k]})[k]
                   for k in untouched_keys}
untouched_all = all(untouched_items.values())
changed_keys = [k for k in snap_before
                if not snap_equal({k: snap_before[k]}, {k: snap_reloaded[k]})[k]]
print("MIGRATION candidate", CANDIDATE, "sha", cand_sha, "bytes", cand_bytes,
      "exact_all", exact_all, "untouched_all", untouched_all,
      "changed_keys", changed_keys, "mut_info", json.dumps(mut_info), flush=True)
del src_brain, reloaded

# ---- fresh probe set E: pre-migration control (b) vs migrated loaded file
ctrl = run_variant("pre_migration_control_slot_b", mut_none, SET_E)
mig = run_variant("migrated_candidate_loaded_from_file", mut_none, SET_E,
                  load_file=CANDIDATE)
gi = gate_items(mig, ctrl)
gate_e = gate_one(mig, ctrl)
old_cap = {"serif_transfer_ge_ctrl_minus_0.02": bool(mig["serif_transfer"] >= ctrl["serif_transfer"] - 0.02),
           "serif_transfer_delta": round(mig["serif_transfer"]-ctrl["serif_transfer"],4),
           "separability_delta": round(mig["separability"]-ctrl["separability"],4),
           "delay_delta": round(mig["delay_choice_consistency"]-ctrl["delay_choice_consistency"],4),
           "pred_err_le_ctrl_plus_0.001": bool(mig["pred_err_persistence"] <= ctrl["pred_err_persistence"] + 0.001),
           "pred_err_delta": round(mig["pred_err_persistence"]-ctrl["pred_err_persistence"],5)}
old_cap_pass = bool(old_cap["serif_transfer_ge_ctrl_minus_0.02"]
                    and old_cap["pred_err_le_ctrl_plus_0.001"])
post = {f: sha(os.path.join(HERE, f)) for f in FILES}
main_untouched = post == pre
continuity_pass = bool(main_untouched and untouched_all)
all_pass = bool(exact_all and untouched_all and gate_e and old_cap_pass
                and continuity_pass)
discarded = False
if not all_pass:
    os.remove(cand_path); discarded = True
print("SET E gate", gate_e, "migrated", mig["fitness"], "control", ctrl["fitness"],
      "exact", exact_all, "untouched", untouched_all, "old_cap", old_cap_pass,
      "main_untouched", main_untouched, "ALL_PASS", all_pass,
      "candidate_discarded", discarded, flush=True)
result = {"round_overall": 164, "generation": 12,
          "type": "clone_brain_region_evolution_growth_migration_candidate_no_teaching",
          "region": "1_sensory->2_motor_interface",
          "owner_correction": "2026-12-25 17:01 no teaching, brain-region evolution period; curriculum paused/retained",
          "date": time.strftime("%Y-%m-%d %H:%M %Z"),
          "identity_main": state["identity"], "main_untouched": main_untouched,
          "pre_sha": pre, "post_sha": post,
          "cum_curiosity_episodes_unchanged": state["cumulative_curiosity_episodes"],
          "teacher_demo_cum_unchanged": state["cumulative_teacher_dose"],
          "teaching_trials_this_round": 0, "learn_calls_this_round": 0,
          "winner_structure": "thrx0.4+sh1.0+prune30+thry0.25+xjoint1.5",
          "mutation_info": mut_info,
          "candidate_file": CANDIDATE, "candidate_sha256": cand_sha,
          "candidate_bytes": cand_bytes,
          "candidate_kept_as_candidate_main_slot": bool(all_pass),
          "candidate_discarded_on_fail": discarded,
          "state_switch_done": False,
          "exact_load_items": exact_items, "exact_load_all": exact_all,
          "untouched_vs_slot_b_items": untouched_items,
          "untouched_vs_slot_b_all": untouched_all,
          "changed_keys_vs_slot_b": changed_keys,
          "fitness_formula": "0.25 sep + 0.20 serif_transfer + 0.20 entropy + 0.15 delay_cons + 0.10 predictability + 0.10 fake_suppression; correct-slot acc NOT in fitness",
          "gate_predeclared": "r163 predeclared gen-12: new candidate file only (b rollback retained, a not overwritten, state/aux unchanged, no state switch); exact reload; fresh set E same gate vs pre-migration control; old capability/sep/delay not degraded; cum2812/teacher52 + memory continuity unchanged; any fail discard candidate, main stays slot b",
          "probe_set": "E 72 taught (24/class half serif)+12 fake+18 delay pairs (distractor30+washout20+re-present), fresh seed 20261225164; torque/fake/correct-slot diagnostics not in fitness",
          "set_E": {"control": ctrl, "migrated": mig, "gate_items": gi,
                    "gate_pass": gate_e, "old_capability": old_cap,
                    "old_capability_pass": old_cap_pass},
          "all_pass": all_pass,
          "wall_s": round(time.time() - t0, 1),
          "notes": "main not taught/reset; state switch NOT done (separate preclaration required); FM err_clip=0.02 replay50% distillation paused untouched; no learning/curiosity/consciousness/emotion claim; sensory->motor NOT VERIFIED as main-individual capability until state switch + post-switch reverify; correct-slot acc descriptive below chance expected, not claimed"}
with open(os.path.join(HERE, "brain_evo_r164_20261225.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("R164 DONE all_pass", all_pass, "wall", result["wall_s"], flush=True)
