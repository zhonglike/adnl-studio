#!/usr/bin/env python3
"""r170 gen-18 state switch (owner 2026-12-25 17:01: brain-region
evolution, NO teaching; curriculum paused/retained). Predeclared in r169
STATUS: (1) write state backup NEW file + byte verify; (2) modify ONLY
state checkpoint->main_checkpoint_candidate_r169_gen17.npz,
checkpoint_sha256->fe9f2154...89bf, slot->candidate_r169, add
growth_migration_r170 record; identity/cum2812/teacher52/rounds/lessons/
all other fields deep-equal vs backup; (3) fresh probe set M
seed20261225170, same fitness formula and same gate as r166-r169
(candidate_r169 now main slot vs candidate_r164 control) + old-capability
non-degradation (sep>=ctrl-0.02, serif>=ctrl-0.02, delay>=ctrl-0.10,
pred_err<=ctrl+0.001) + candidate double-load exact + only W_modh_data
changed vs candidate_r164 (x7 exact) + a/b/candidate_r164/candidate_r169/
aux sha unchanged. ANY fail -> restore state bytes from backup (rollback
main slot to candidate_r164; b retained, a not overwritten). All pass ->
region 3 value/curiosity closing step done; next region 4 hippocampal-like
episodic memory designed in a later round, still no teaching. Zero learn
calls, weights frozen in probes, thr snapshot-restored per trial. FM
err_clip=0.02/replay50%/distillation paused (aux not loaded). Value/
curiosity NOT VERIFIED; no learning/curiosity/consciousness/emotion
claim. Provenance: native adnl-main-individual-1 candidate_r164 slot +
winner W_modh x7.0, no imports."""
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
         "main_checkpoint_candidate_r164_gen12.npz",
         "main_checkpoint_candidate_r169_gen17.npz",
         "main_individual_aux.npz", "main_individual_state.json")
pre = {f: sha(os.path.join(HERE, f)) for f in FILES}
state = json.load(open(os.path.join(HERE, "main_individual_state.json")))
assert state["checkpoint"] == "main_checkpoint_candidate_r164_gen12.npz"
assert pre[state["checkpoint"]] == state["checkpoint_sha256"]
print("PRE_SHA", json.dumps(pre), "cum_eps",
      state["cumulative_curiosity_episodes"], "teacher_cum",
      state["cumulative_teacher_dose"], flush=True)

def make_probe_set(seed):
    rng = np.random.default_rng(seed)
    L.rng = np.random.default_rng(seed + 1)
    rows, specs = [], []
    for tg in range(3):
        for i in range(24):
            specs.append((tg, i >= 12, None))
    for i in range(12):
        specs.append((i % 3, False, int(rng.integers(1 << 30))))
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
    habit = []
    for tg, fake in ((0, None), (1, None), (2, int(rng.integers(1 << 30))),
                     (0, int(rng.integers(1 << 30)))):
        perm = rng.permutation(3).tolist()
        vis, audio, correct = L.stimulus("glyph2ref", tg, perm, False, fake)
        habit.append({"target": tg, "fake": fake is not None, "vis": vis,
                      "audio": audio,
                      "sens_seeds": [int(rng.integers(1 << 31)) for _ in range(6)]})
    return rows, delay, habit

SETS = {"M": make_probe_set(20261225170)}

def mut_none(b): return {}
def gain(mat, f):
    def m(b):
        getattr(b, mat).data *= np.float32(f); return {mat + "_gain": f}
    return m
def prune30(mat):
    def m(b):
        d = getattr(b, mat).data
        thr = np.quantile(np.abs(d), 0.30); keep = np.abs(d) > thr
        d[~keep] = 0; d[keep] *= np.float32(1.0 / 0.70)
        return {mat + "_prune30_effective_nnz": int(keep.sum())}
    return m
def combo(*muts):
    def m(b):
        info = {}
        for fn in muts: info.update(fn(b))
        return info
    return m

CAND = "main_checkpoint_candidate_r164_gen12.npz"
CANDIDATE = "main_checkpoint_candidate_r169_gen17.npz"
ARMS = [
    ("control_candidate_r164", mut_none, CAND, True),
    ("candidate_r169_main_slot", mut_none, CANDIDATE, True),
]

def present(brain, row, sens_seed):
    srng = np.random.default_rng(sens_seed)
    torques, hid_sum, mod_sum = [], np.zeros(brain.n_hid, np.float32), np.zeros(brain.n_mod, np.float32)
    hid_rates, mod_rates = [], []
    prev_hid, pred_se, pred_n, spk0 = None, 0.0, 0, brain.spikes_total
    for t in range(L.TICKS):
        out = brain.step(L.sens_vector(row["vis"], row["audio"], srng), thr_m_rate=0.0)
        hid = brain._hid_spk
        if prev_hid is not None:
            pred_se += float(np.mean((hid - prev_hid) ** 2)); pred_n += 1
        prev_hid = hid.copy()
        hid_rates.append(out["hid_rate"]); mod_rates.append(out["mod_rate"])
        hid_sum += hid; mod_sum += brain._mod_spk
        if t >= L.TICKS - 5: torques.append(brain.torque().copy())
    tv = np.mean(torques, axis=0); mag = float(np.linalg.norm(tv))
    choice = -1 if mag < L.ABSTAIN else int(np.argmax(L.SLOT_DIR @ (tv / mag)))
    return {"choice": choice, "mag": mag, "torque": tv,
            "motor_rate": brain.motor_rate.copy(), "hid_sum": hid_sum,
            "mod_sum": mod_sum, "mod_spikes": float(mod_sum.sum()),
            "mod_rate": float(np.mean(mod_rates)),
            "hid_rate": float(np.mean(hid_rates)),
            "pred_err": pred_se / max(pred_n, 1),
            "spikes": int(brain.spikes_total - spk0)}

def centroid_acc(train, test, key):
    Xtr = np.stack([r[key] for r in train]).astype(np.float64)
    Xte = np.stack([r[key] for r in test]).astype(np.float64)
    ntr = np.linalg.norm(Xtr, axis=1, keepdims=True); nte = np.linalg.norm(Xte, axis=1, keepdims=True)
    if (ntr < 1e-9).any() or (nte < 1e-9).any(): return 0.0
    Xtr /= ntr; Xte /= nte
    cents = []
    for tg in range(3):
        sel = [i for i, r in enumerate(train) if r["target"] == tg]
        cents.append(Xtr[sel].mean(axis=0))
    pred = np.argmax(Xte @ np.stack(cents).T, axis=1)
    return float(np.mean(pred == np.array([r["target"] for r in test])))

def run_variant(name, mut, load_file, probe_set, set_label):
    rows, delay_rows, habit_rows = probe_set
    t0 = time.time()
    brain = NativeBrain.load_full(os.path.join(HERE, load_file))
    src = {m: getattr(brain, m).data.copy() for m in ("W_hmod", "W_modh")}
    mut_info = mut(brain)
    mut_l2 = {m: round(float(np.linalg.norm(getattr(brain, m).data - src[m])), 4) for m in src}
    thr_h0, thr_m0 = brain.thr_h.copy(), brain.thr_m.copy()
    tick0 = brain.tick
    results = []
    for row in rows:
        brain.reset_state(); brain.thr_h[:] = thr_h0; brain.thr_m[:] = thr_m0
        r = present(brain, row, row["sens_seed"])
        r.update({k: row[k] for k in ("target", "serif", "fake", "correct_slot")})
        results.append(r)
    delay = []
    for row in delay_rows:
        brain.reset_state(); brain.thr_h[:] = thr_h0; brain.thr_m[:] = thr_m0
        r1 = present(brain, row, row["sens_seed"])
        drng = np.random.default_rng(row["distractor_seed"])
        for _ in range(30):
            brain.step(brain.encode(drng.uniform(-1, 1, 8)), thr_m_rate=0.0)
        zero = np.zeros(brain.n_sens, np.float32)
        for _ in range(20):
            brain.step(zero, thr_m_rate=0.0)
        r2 = present(brain, row, row["sens_seed2"])
        cos = float(r1["hid_sum"] @ r2["hid_sum"] /
                    (np.linalg.norm(r1["hid_sum"]) * np.linalg.norm(r2["hid_sum"]) + 1e-9))
        delay.append({"same_choice": r1["choice"] == r2["choice"], "hid_cosine": round(cos, 4)})
    habit = []
    zero = np.zeros(brain.n_sens, np.float32)
    for row in habit_rows:  # repeats without reset: satiation/habituation
        brain.reset_state(); brain.thr_h[:] = thr_h0; brain.thr_m[:] = thr_m0
        reps = []
        for s in row["sens_seeds"]:
            r = present(brain, row, s)
            reps.append({"mod_spikes": r["mod_spikes"], "mag": round(r["mag"], 4),
                         "hid_rate": round(r["hid_rate"], 5)})
            for _ in range(10):
                brain.step(zero, thr_m_rate=0.0)
        habit.append({"target": row["target"], "fake": row["fake"], "reps": reps})
    ticks = int(brain.tick - tick0); wall = time.time() - t0
    del brain

    taught = [r for r in results if not r["fake"]]
    sans = [r for r in taught if not r["serif"]]
    serif = [r for r in taught if r["serif"]]
    fake = [r for r in results if r["fake"]]
    tr, te = [], []
    for tg in range(3):
        sub = [r for r in taught if r["target"] == tg]
        tr += sub[::2]; te += sub[1::2]
    sep = centroid_acc(tr, te, "hid_sum")
    transfer = centroid_acc(sans, serif, "hid_sum")
    mod_sep = centroid_acc(tr, te, "mod_sum")
    dist = [sum(r["choice"] == s for r in taught) for s in (-1, 0, 1, 2)]
    p = np.array(dist, float) / max(sum(dist), 1)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(4))
    delay_cons = float(np.mean([d["same_choice"] for d in delay]))
    mod_taught = float(np.mean([r["mod_spikes"] for r in sans]))
    mod_serif = float(np.mean([r["mod_spikes"] for r in serif]))
    mod_fake = float(np.mean([r["mod_spikes"] for r in fake]))
    novelty_disc = float(np.clip((mod_fake - mod_taught) / (mod_fake + mod_taught + 1e-9), 0, 1)) \
        if (mod_fake + mod_taught) > 0 else 0.0
    sats = []
    for h in habit:
        first, last = h["reps"][0]["mod_spikes"], h["reps"][-1]["mod_spikes"]
        sats.append(float(np.clip(1.0 - last / first, 0, 1)) if first > 0 else 0.0)
    satiation = float(np.mean(sats))
    sats_r2 = [float(np.clip(1.0-h["reps"][-1]["mod_spikes"]/h["reps"][1]["mod_spikes"],0,1)) if h["reps"][1]["mod_spikes"]>0 else 0.0 for h in habit]
    sats_peak = []
    for h in habit:
        vals=[r["mod_spikes"] for r in h["reps"]]; pk=max(vals)
        sats_peak.append(float(np.clip(1.0-vals[-1]/pk,0,1)) if pk>0 else 0.0)
    novelty_serif_signed = float((mod_serif-mod_taught)/(mod_serif+mod_taught+1e-9)) if (mod_serif+mod_taught)>0 else 0.0
    mod_rate_mean = float(np.mean([r["mod_rate"] for r in results]))
    if mod_rate_mean <= 0: mod_band = 0.0
    elif mod_rate_mean < 0.005: mod_band = mod_rate_mean / 0.005
    elif mod_rate_mean <= 0.08: mod_band = 1.0
    else: mod_band = max(0.0, 1.0 - (mod_rate_mean - 0.08) / 0.08)
    fitness = (0.20 * sep + 0.15 * transfer + 0.15 * ent + 0.15 * delay_cons
               + 0.15 * novelty_disc + 0.10 * satiation + 0.10 * mod_band)
    mag_t = float(np.mean([r["mag"] for r in taught]))
    mag_f = float(np.mean([r["mag"] for r in fake]))
    out = {"variant": name, "source_file": load_file, "mutation": mut_info,
           "mutation_l2": mut_l2, "fitness": round(fitness, 4),
           "separability": round(sep, 4), "serif_transfer": round(transfer, 4),
           "mod_pattern_separability_diag": round(mod_sep, 4),
           "choice_entropy_norm": round(ent, 4),
           "choice_dist_abstain012_taught": dist,
           "slot_shares": [round(float(x), 4) for x in p[1:]],
           "delay_choice_consistency": round(delay_cons, 4),
           "delay_hid_cosine_mean": round(float(np.mean([d["hid_cosine"] for d in delay])), 4),
           "pred_err_persistence": round(float(np.mean([r["pred_err"] for r in taught])), 5),
           "mod_spikes_per_trial_taught_sans": round(mod_taught, 2),
           "mod_spikes_per_trial_serif": round(mod_serif, 2),
           "mod_spikes_per_trial_fake": round(mod_fake, 2),
           "novelty_discrimination": round(novelty_disc, 4),
           "satiation_mod": round(satiation, 4),
           "satiation_per_stimulus": [round(s, 4) for s in sats],
           "satiation_rep2_to_rep6_diag": round(float(np.mean(sats_r2)),4),
           "satiation_peak_to_last_diag": round(float(np.mean(sats_peak)),4),
           "novelty_serif_vs_sans_signed_diag": round(novelty_serif_signed,4),
           "habit_mod_spikes_by_rep_mean": [round(float(np.mean([h["reps"][i]["mod_spikes"] for h in habit])), 2) for i in range(6)],
           "habit_mag_by_rep_mean": [round(float(np.mean([h["reps"][i]["mag"] for h in habit])), 4) for i in range(6)],
           "mod_rate_mean": round(mod_rate_mean, 6),
           "mod_band_score": round(mod_band, 4),
           "frac_trials_any_mod_spike": round(float(np.mean([r["mod_spikes"] > 0 for r in results])), 4),
           "mag_taught_mean": round(mag_t, 4), "mag_fake_mean": round(mag_f, 4),
           "fake_suppression_diag": round(float(np.clip(1 - mag_f / max(mag_t, 1e-9), 0, 1)), 4),
           "hid_rate_mean": round(float(np.mean([r["hid_rate"] for r in taught])), 5),
           "spikes_per_trial": round(float(np.mean([r["spikes"] for r in results])), 1),
           "ticks": ticks, "wall_s": round(wall, 1),
           "descriptive_slot_acc_not_in_fitness": round(
               float(np.mean([r["choice"] == r["correct_slot"] for r in taught])), 4)}
    print(set_label+":"+name, json.dumps(out, ensure_ascii=False), flush=True)
    return out


# ---- gen-18 state switch (r169 predeclared), rollback = backup bytes
import copy
CAND_SHA_EXPECTED = "fe9f2154d7035e902a76e5a88e65793c2accb332316c717e20d9a4b412f989bf"
BACKUP = "main_individual_state_backup_r170_pre_switch.json"
state_path = os.path.join(HERE, "main_individual_state.json")
backup_path = os.path.join(HERE, BACKUP)
cand_path = os.path.join(HERE, CANDIDATE)
assert sha(cand_path) == CAND_SHA_EXPECTED, "candidate sha mismatch pre-switch"
assert pre[CANDIDATE] == CAND_SHA_EXPECTED
orig_state_bytes = open(state_path, "rb").read()
orig_state_sha = hashlib.sha256(orig_state_bytes).hexdigest()
assert orig_state_sha == pre["main_individual_state.json"]
if os.path.exists(backup_path):
    # resume safety: backup must be exactly the pre-switch state bytes
    assert open(backup_path, "rb").read() == orig_state_bytes, "backup mismatch, refusing"
    print("BACKUP preexisting exact-match, reusing", BACKUP, flush=True)
else:
    with open(backup_path, "xb") as f: f.write(orig_state_bytes)
backup_sha = sha(backup_path)
assert backup_sha == orig_state_sha
print("BACKUP", BACKUP, backup_sha, flush=True)
new_state = copy.deepcopy(state)
new_state["checkpoint"] = CANDIDATE
new_state["checkpoint_sha256"] = CAND_SHA_EXPECTED
new_state["slot"] = "candidate_r169"
new_state["growth_migration_r170"] = {
    "round_overall": 170, "generation": 18,
    "from_checkpoint": "main_checkpoint_candidate_r164_gen12.npz",
    "from_checkpoint_sha256": pre["main_checkpoint_candidate_r164_gen12.npz"],
    "to_checkpoint": CANDIDATE, "to_checkpoint_sha256": CAND_SHA_EXPECTED,
    "winner_structure": "W_modh x7.0",
    "basis": "r166 set G + r167 sets H/I + r168 sets J/K (x7 secondary 15/15) + r169 set L candidate-file gates all pass; exact double load; only W_modh_data changed vs candidate_r164",
    "state_backup": BACKUP, "state_backup_sha256": backup_sha,
    "rollback": "restore state bytes from backup; main slot back to candidate_r164; b retained; a slot not overwritten",
    "cum_curiosity_episodes_at_switch": state["cumulative_curiosity_episodes"],
    "teacher_cum_at_switch": state["cumulative_teacher_dose"]}
changed_state_keys = sorted(k for k in set(state) | set(new_state)
                            if state.get(k) != new_state.get(k))
other_fields_equal = all(state[k] == new_state[k] for k in state
                         if k not in ("checkpoint", "checkpoint_sha256", "slot"))
assert changed_state_keys == ["checkpoint", "checkpoint_sha256",
                              "growth_migration_r170", "slot"], changed_state_keys
assert other_fields_equal
tmp_path = state_path + ".tmp_r170"
with open(tmp_path, "w") as f: json.dump(new_state, f, ensure_ascii=False, indent=1)
os.replace(tmp_path, state_path)
switched_state_sha = sha(state_path)
reread = json.load(open(state_path))
state_reread_ok = bool(reread == new_state
                       and reread["checkpoint"] == CANDIDATE
                       and reread["checkpoint_sha256"] == CAND_SHA_EXPECTED
                       and reread["slot"] == "candidate_r169"
                       and reread["identity"] == "adnl-main-individual-1"
                       and reread["cumulative_curiosity_episodes"] == 2812
                       and reread["cumulative_teacher_dose"] == 52
                       and len(reread["rounds"]) == len(state["rounds"])
                       and reread["lessons"] == state["lessons"])
print("STATE_SWITCHED sha", switched_state_sha, "changed_keys",
      changed_state_keys, "other_fields_equal", other_fields_equal,
      "reread_ok", state_reread_ok, flush=True)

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

snap_before = snapshot(NativeBrain.load_full(os.path.join(HERE, CAND)))
snap_reloaded = snapshot(NativeBrain.load_full(cand_path))
snap_reloaded2 = snapshot(NativeBrain.load_full(cand_path))
exact_items = snap_equal(snap_reloaded, snap_reloaded2)
exact_all = all(exact_items.values())
double_load_exact = exact_all
changed_keys = [k for k in snap_before
                if not snap_equal({k: snap_before[k]}, {k: snap_reloaded[k]})[k]]
untouched_items = {k: snap_equal({k: snap_before[k]}, {k: snap_reloaded[k]})[k]
                   for k in snap_before if k != "W_modh_data"}
untouched_all = all(untouched_items.values())
only_wmodh_changed = bool(changed_keys == ["W_modh_data"])
wmodh_ratio_ok = bool(np.array_equal(
    snap_reloaded["W_modh_data"],
    (snap_before["W_modh_data"] * np.float32(7.0)).astype(snap_before["W_modh_data"].dtype)))
cand_sha = sha(cand_path); cand_bytes = os.path.getsize(cand_path)
print("CANDIDATE", CANDIDATE, "sha", cand_sha, "bytes", cand_bytes,
      "double_load_exact", double_load_exact,
      "untouched_all", untouched_all, "changed_keys", changed_keys,
      "only_wmodh_changed", only_wmodh_changed, "wmodh_x7_exact", wmodh_ratio_ok,
      flush=True)

t0 = time.time()
done = {}
try:
    for line in open(os.path.join(HERE, "brain_evo_r170_20261225.log")):
        for lab in SETS:
            for name, _m, _f, _s in ARMS:
                key = lab + ":" + name
                if line.startswith(key + " {"):
                    done[key] = json.loads(line[len(key) + 1:])
except FileNotFoundError:
    pass
print("RESUME completed set:arms from log:", sorted(done), flush=True)
sets_out = {}
for lab, probe_set in SETS.items():
    arms = {}
    for name, mut, load_file, selectable in ARMS:
        key = lab + ":" + name
        arms[name] = done[key] if key in done else run_variant(name, mut, load_file, probe_set, lab)
        arms[name]["selectable"] = selectable
    ctrl = arms["control_candidate_r164"]
    def gate_items(a, ctrl=ctrl):
        return {"fitness_ge_ctrl_plus_0.05": bool(a["fitness"] >= ctrl["fitness"] + 0.05),
                "fitness_delta": round(a["fitness"] - ctrl["fitness"], 4),
                "all_slot_shares_ge_0.10": bool(all(s >= 0.10 for s in a["slot_shares"])),
                "sep_ge_ctrl_minus_0.02": bool(a["separability"] >= ctrl["separability"] - 0.02),
                "delay_ge_ctrl_minus_0.10": bool(a["delay_choice_consistency"] >= ctrl["delay_choice_consistency"] - 0.10),
                "spikes_le_1.2x_ctrl": bool(a["spikes_per_trial"] <= 1.2 * ctrl["spikes_per_trial"]),
                "spikes_ratio": round(a["spikes_per_trial"] / ctrl["spikes_per_trial"], 4),
                "mod_rate_in_0.002_0.10": bool(0.002 <= a["mod_rate_mean"] <= 0.10)}
    for name, a in arms.items():
        a["gate_items_vs_control"] = gate_items(a)
        a["gate_pass"] = bool(name != "control_candidate_r164"
                              and all(v for k, v in a["gate_items_vs_control"].items() if isinstance(v, bool)))
    sets_out[lab] = {"arms": arms}
    print("SET", lab, [(a["variant"], a["fitness"], a["gate_pass"]) for a in arms.values()], flush=True)

mig = sets_out["M"]["arms"]["candidate_r169_main_slot"]
ctrl = sets_out["M"]["arms"]["control_candidate_r164"]
old_cap = {"separability_ge_ctrl_minus_0.02": bool(mig["separability"] >= ctrl["separability"] - 0.02),
           "separability_delta": round(mig["separability"] - ctrl["separability"], 4),
           "serif_transfer_ge_ctrl_minus_0.02": bool(mig["serif_transfer"] >= ctrl["serif_transfer"] - 0.02),
           "serif_transfer_delta": round(mig["serif_transfer"] - ctrl["serif_transfer"], 4),
           "delay_ge_ctrl_minus_0.10": bool(mig["delay_choice_consistency"] >= ctrl["delay_choice_consistency"] - 0.10),
           "delay_delta": round(mig["delay_choice_consistency"] - ctrl["delay_choice_consistency"], 4),
           "pred_err_le_ctrl_plus_0.001": bool(mig["pred_err_persistence"] <= ctrl["pred_err_persistence"] + 0.001),
           "pred_err_delta": round(mig["pred_err_persistence"] - ctrl["pred_err_persistence"], 5)}
old_cap_pass = bool(old_cap["separability_ge_ctrl_minus_0.02"]
                    and old_cap["serif_transfer_ge_ctrl_minus_0.02"]
                    and old_cap["delay_ge_ctrl_minus_0.10"]
                    and old_cap["pred_err_le_ctrl_plus_0.001"])
post = {f: sha(os.path.join(HERE, f)) for f in FILES}
files_ok = bool(all(post[f] == pre[f] for f in FILES
                    if f != "main_individual_state.json")
                and post["main_individual_state.json"] == switched_state_sha)
main_untouched = files_ok  # checkpoints/aux untouched; state switched as declared
all_pass = bool(state_reread_ok and other_fields_equal
                and exact_all and double_load_exact and untouched_all
                and only_wmodh_changed and wmodh_ratio_ok
                and mig["gate_pass"] and old_cap_pass and files_ok)
rolled_back = False
if not all_pass:
    with open(tmp_path, "wb") as f: f.write(orig_state_bytes)
    os.replace(tmp_path, state_path)
    rolled_back = sha(state_path) == orig_state_sha
    post = {f: sha(os.path.join(HERE, f)) for f in FILES}
print("SET M gate", mig["gate_pass"], "candidate_r169", mig["fitness"], "control", ctrl["fitness"],
      "old_cap", old_cap_pass, "files_ok", files_ok,
      "ALL_PASS", all_pass, "rolled_back", rolled_back, flush=True)
result = {"round_overall": 170, "generation": 18,
          "type": "brain_region_evolution_value_curiosity_state_switch_no_teaching",
          "region": "3_value_curiosity",
          "owner_correction": "2026-12-25 17:01 no teaching, brain-region evolution period; curriculum paused/retained",
          "date": time.strftime("%Y-%m-%d %H:%M %Z"),
          "identity_main": state["identity"],
          "pre_sha": pre, "post_sha": post, "main_untouched": main_untouched,
          "cum_curiosity_episodes_unchanged": state["cumulative_curiosity_episodes"],
          "teacher_demo_cum_unchanged": state["cumulative_teacher_dose"],
          "teaching_trials_this_round": 0, "learn_calls_this_round": 0,
          "winner_structure": "W_modh x7.0 (r168 secondary 15/15, gate both-pass J/K)",
          "candidate_file": CANDIDATE, "candidate_sha256": cand_sha,
          "candidate_bytes": cand_bytes, "state_backup_file": BACKUP, "state_backup_sha256": backup_sha,
          "state_switch_confirmed": bool(all_pass),
          "rolled_back_on_fail": rolled_back,
          "state_switch_done": bool(all_pass), "switched_state_sha256": switched_state_sha,
          "changed_state_keys": changed_state_keys, "other_state_fields_deep_equal": other_fields_equal, "state_reread_ok": state_reread_ok,
          "exact_load_items": exact_items, "exact_load_all": exact_all,
          "double_load_exact": double_load_exact,
          "untouched_vs_candidate_r164_items": untouched_items,
          "untouched_vs_candidate_r164_all": untouched_all,
          "changed_keys_vs_candidate_r164": changed_keys,
          "only_wmodh_data_changed": only_wmodh_changed,
          "wmodh_x7_exact": wmodh_ratio_ok,
          "fitness_formula": "UNCHANGED from r166: 0.20 sep + 0.15 serif_transfer + 0.15 entropy + 0.15 delay_cons + 0.10 novelty_disc(mod fake vs taught-sans) + 0.10 satiation_mod(repeat6 vs repeat1) + 0.10 mod_band; correct-slot acc NOT in fitness",
          "gate_predeclared": "r169 predeclared gen-18: state backup new file + byte verify; only checkpoint/checkpoint_sha256/slot + growth_migration_r170 change, identity/cum2812/teacher52/rounds/lessons/other fields deep-equal; fresh set M same gate as r166-r169 (fitness>=control+0.05, slot shares each>=0.10, sep>=ctrl-0.02, delay>=ctrl-0.10, spikes<=1.2x ctrl, mod_rate in [0.002,0.10]) + old capability (serif>=ctrl-0.02, pred_err<=ctrl+0.001) + exact double load + only W_modh_data changed x7; any fail restore state bytes from backup (rollback candidate_r164, b retained, a not overwritten)",
          "probe_set": "M seed20261225170, 72 taught (24/class half serif)+12 fake+18 delay pairs (distractor30+washout20+re-present)+4 habituation x6 repeats, paired across arms",
          "set_M": {"control": ctrl, "candidate_r169_main_slot": mig,
                    "old_capability": old_cap, "old_capability_pass": old_cap_pass},
          "all_pass": all_pass,
          "wall_s": round(time.time() - t0, 1),
          "notes": "main individual not taught/reset; state switched candidate_r164 -> candidate_r169 (W_modh x7) only if all_pass, else rolled back from backup; b rollback / a dual-slot untouched; region 3 closing step if pass, next region 4 episodic memory design later round, still no teaching; FM err_clip=0.02 replay50% distillation paused untouched (aux not loaded); value/curiosity NOT VERIFIED (fitness gain mainly mod recruitment band, novelty/satiation diagnostics weak per r166-r168); no learning/curiosity/consciousness/emotion claim; provenance native adnl-main-individual-1 candidate_r164, no imports"}
# fix formula weight typo guard: keep record accurate
result["fitness_formula"] = result["fitness_formula"].replace("0.10 novelty_disc", "0.15 novelty_disc")
with open(os.path.join(HERE, "brain_evo_r170_20261225.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("R170 DONE all_pass", all_pass, "main_slot", CANDIDATE if all_pass else "ROLLED_BACK_TO_candidate_r164",
      "main_untouched", main_untouched, "wall", result["wall_s"], flush=True)
