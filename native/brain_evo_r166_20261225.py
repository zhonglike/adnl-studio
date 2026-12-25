#!/usr/bin/env python3
"""r166 brain-region EVOLUTION period (owner 2026-12-25 17:01: no teaching).
Round=cumulative total 166, gen-14, region 3 VALUE/CURIOSITY design+baseline
+first clone population (r165 predeclared next step).
Inventory finding driving design: in-brain value/curiosity substrate is the
10k modulation population (W_modh hid->mod fixed, W_hmod mod->hid fixed, no
plasticity, no thr_mod homeostasis, v_mod leak 0.92 thr 1.0). LP/novelty/
choice scores live in curiosity.py + FM in aux (external scaffolding, aux
not loaded). With mod_drive=0 (no teacher context) mod pop is SILENT in
probe (mod_rate=0, v_mod max~0.33<1.0, verified pre-round diagnostic);
historically mod_drive=0.25 only as teacher-context drive. So gen-14 axis =
endogenous recruitment of mod pop + feedback shaping, structural mutations
on clones only: W_modh gain (effective threshold), W_hmod gain, W_hmod
prune30 density. Clone source = candidate_r164 main slot; slot b diagnostic
reference (not selectable). Main individual read-only, untouched, no learn
calls, weights frozen in probes, thr snapshot-restored per trial.
Fitness (internal probes only, predeclared):
 0.20 sep + 0.15 serif_transfer + 0.15 choice_entropy + 0.15 delay_cons
 + 0.15 novelty_disc + 0.10 satiation_mod + 0.10 mod_band
 novelty_disc=clip((modspk_fake-modspk_taught_sans)/(sum+eps),0,1)
 satiation_mod=clip(1-modspk_repeat6/modspk_repeat1,0,1), 0 if first=0
 mod_band: 1 if mean mod_rate in [0.005,0.08], linear decay outside, 0 if 0
Selection gate (winner -> shadow fresh-set next round, NO migration):
 fitness>=control+0.05, slot shares each>=0.10, sep>=ctrl-0.02,
 delay>=ctrl-0.10, spikes<=1.2x ctrl, mod_rate in [0.002,0.10].
FM err_clip=0.02/replay50%/distillation paused untouched (aux not loaded).
No learning/curiosity/consciousness/emotion claim. Provenance: native main
individual candidate_r164 slot clones; slot b reference."""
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

SET_G = make_probe_set(20261225166)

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
ARMS = [
    ("control_candidate", mut_none, CAND, True),
    ("slot_b_reference_diag", mut_none, "main_checkpoint_b.npz", False),
    ("modh_x3", gain("W_modh", 3.0), CAND, True),
    ("modh_x5", gain("W_modh", 5.0), CAND, True),
    ("modh_x8", gain("W_modh", 8.0), CAND, True),
    ("modh_x5_hmod_x0p5", combo(gain("W_modh", 5.0), gain("W_hmod", 0.5)), CAND, True),
    ("modh_x5_hmod_x2", combo(gain("W_modh", 5.0), gain("W_hmod", 2.0)), CAND, True),
    ("modh_x5_hmod_prune30", combo(gain("W_modh", 5.0), prune30("W_hmod")), CAND, True),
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

def run_variant(name, mut, load_file):
    rows, delay_rows, habit_rows = SET_G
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
    print(name, json.dumps(out, ensure_ascii=False), flush=True)
    return out

t0 = time.time()
# resume support: first launch SIGTERM after 7/8 arms (wall limit); reuse
# completed arm rows from log verbatim, run only missing arms (no overlap)
done = {}
try:
    for line in open(os.path.join(HERE, "brain_evo_r166_20261225.log")):
        for name, _m, _f, _s in ARMS:
            if line.startswith(name + " {"):
                done[name] = json.loads(line[len(name) + 1:])
except FileNotFoundError:
    pass
print("RESUME completed arms from log:", sorted(done), flush=True)
arms = {}
for name, mut, load_file, selectable in ARMS:
    arms[name] = done[name] if name in done else run_variant(name, mut, load_file)
    arms[name]["selectable"] = selectable

ctrl = arms["control_candidate"]
def gate_items(a):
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
    a["gate_pass"] = bool(a["selectable"] and name != "control_candidate"
                          and all(v for k, v in a["gate_items_vs_control"].items()
                                  if isinstance(v, bool)))
ranked = sorted([a for a in arms.values() if a["selectable"]],
                key=lambda a: -a["fitness"])
winner = ranked[0]["variant"] if ranked and ranked[0]["gate_pass"] else None
post = {f: sha(os.path.join(HERE, f)) for f in FILES}
main_untouched = bool(post == pre)
print("RANKED", [(a["variant"], a["fitness"], a["gate_pass"]) for a in ranked],
      "winner", winner, "main_untouched", main_untouched, flush=True)
result = {"round_overall": 166, "generation": 14,
          "type": "brain_region_evolution_value_curiosity_baseline_population_no_teaching",
          "region": "3_value_curiosity",
          "owner_correction": "2026-12-25 17:01 no teaching, brain-region evolution period; curriculum paused/retained",
          "date": time.strftime("%Y-%m-%d %H:%M %Z"),
          "identity_main": state["identity"],
          "inventory": {
              "in_brain_substrate": "modulation pop 10k; W_modh hid->mod nnz~0.6M fixed, W_hmod mod->hid nnz~0.5M fixed, no plasticity, no thr_mod homeostasis, v_mod leak0.92 thr1.0, mod_drive scalar external teacher-context (0.25 historical, 0 in probe)",
              "external_scaffolding": "curiosity.py LP/novelty/choice scores + FM in aux (aux not loaded); not in brain checkpoint",
              "baseline_diagnosis_pre_round": "mod_drive=0 probe: mod_rate=0.0 all 6 diag stimuli, v_mod max~0.33<1.0 -> mod pop endogenously silent, only teacher-context recruited",
              "mutation_axes": ["W_modh gain x3/x5/x8 (effective threshold / hid->mod density-direction strength)",
                                "W_hmod gain x0.5/x2 at modh_x5 (feedback strength)",
                                "W_hmod prune30+rescale at modh_x5 (connection density)"]},
          "pre_sha": pre, "post_sha": post, "main_untouched": main_untouched,
          "cum_curiosity_episodes_unchanged": state["cumulative_curiosity_episodes"],
          "teacher_demo_cum_unchanged": state["cumulative_teacher_dose"],
          "teaching_trials_this_round": 0, "learn_calls_this_round": 0,
          "fitness_formula": "0.20 sep + 0.15 serif_transfer + 0.15 entropy + 0.15 delay_cons + 0.15 novelty_disc(mod fake vs taught-sans) + 0.10 satiation_mod(repeat6 vs repeat1) + 0.10 mod_band(rate in [0.005,0.08]); correct-slot acc NOT in fitness",
          "gate_predeclared": "fitness>=control+0.05, slot shares each>=0.10, sep>=ctrl-0.02, delay>=ctrl-0.10, spikes<=1.2x ctrl, mod_rate in [0.002,0.10]; winner only to shadow fresh-set next round, no migration this round; slot b diagnostic not selectable",
          "probe_set": "G 72 taught (24/class half serif)+12 fake+18 delay pairs (distractor30+washout20+re-present)+4 habituation stimuli x6 repeats (10tick present+10 washout, no reset between repeats), fresh seed 20261225166, paired across arms",
          "arms": arms, "ranked_selectable": [a["variant"] for a in ranked],
          "winner_for_shadow": winner,
          "wall_s": round(time.time() - t0, 1),
          "interruption_resume": "first launch SIGTERM at 284.7s after 7/8 arms; completed arm rows reused verbatim from log, only missing arm run on resume; main sha unchanged throughout",
          "notes": "main read-only clone source candidate_r164, not taught/reset/migrated; FM err_clip=0.02 replay50% distillation paused untouched (aux not loaded); no learning/curiosity/consciousness/emotion claim; sensory->motor unresolved items carried (fake suppression, correct-slot acc below chance, abstentions)"}
with open(os.path.join(HERE, "brain_evo_r166_20261225.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("R166 DONE winner", winner, "main_untouched", main_untouched,
      "wall", result["wall_s"], flush=True)
