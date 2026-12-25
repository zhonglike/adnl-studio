#!/usr/bin/env python3
"""r171 gen-19 region-4 hippocampal-like episodic memory DESIGN + BASELINE
(owner 2026-12-25 17:01: brain-region evolution, NO teaching; curriculum
paused/retained). Predeclared in r170 STATUS: read core.py state carriers,
inventory mutable axes, predeclare episodic internal probes + fitness/gate,
read-only baseline characterization of candidate_r169 clone (main individual
NOT touched, NO migration); variant arms run NEXT generation (gen-20).

Inventory (core.py, read 2026-12-25): NO dedicated hippocampal population;
hidden 60k is mixed 'hidden-memory'. State carriers: v_h leak0.90/tick,
thr_h homeostasis rate0.03 target5% clip[0.4,2.5], ref_h 2 ticks,
W_hh recurrent FIXED (never plastic in v1), trace_sens decay0.92 (+0.08 in),
elig_hid decay0.96 (+0.04 spk), rate_hid 0.98/0.02 EMA, v_mod leak0.92,
motor_rate EMA0.90. Checkpoint (save_full) persists v_h/v_m/v_mod/motor_rate/
elig_hid/thr_h/thr_m/ref_h/ref_m/rate_hid/trace_sens + all five W matrices.
replay_consolidate() exists but calls learn_teacher -> NOT usable in
evolution probes (teaching); a no-learn reactivation variant is a distinct
dynamical axis, declared below, not structure.

Mutable axes for gen-20 (clone variants, weights frozen in probes):
 S1 W_hh gain x1.5/x2.0, W_hh prune30+rescale [checkpoint-serializable]
 S2 thr_h dose x0.9/x1.1 [serializable]
 D1 elig decay 0.96->0.98/0.99, rate_hid 0.98->0.99, trace_sens 0.92->0.96
    [hardcoded in step(): clone monkeypatch only; migration would need
     parameter persistence design first -- flagged, not silently migrated]
 D2 v_h leak 0.90->0.94 [same hardcoded caveat]
 D3 no-learn replay-like reactivation during washout (re-present own encode
    pattern k ticks, zero learn/reward/teacher) [protocol, not structure;
    must beat S/D arms on specificity to be considered, and cannot migrate
    as checkpoint structure]
Provisional gen-20 fitness (final predeclare in gen-20 script BEFORE variants
run, after this baseline ceiling/floor check): 0.20 rank1_ID@delay150 +
0.20 clip(specificity_margin@150,0,0.30)/0.30 + 0.15 choice_consistency@150
+ 0.15 separability + 0.10 entropy + 0.10 serif_transfer + 0.10 mod_band.
Gate: fitness>=ctrl+0.05, slot shares each>=0.10, sep>=ctrl-0.02,
consistency@150>=ctrl-0.10, spikes<=1.2x ctrl, mod_rate in [0.002,0.10],
pred_err<=ctrl+0.001. Correct-slot acc NOT in fitness.

This round: single read-only clone of candidate_r169 (main slot), fresh probe
set N seed20261225171: (A) anchor 72 taught+12 fake same construction as
r166-r170; (B) episodic delay curve 36 items (12/class sans) delays
0/50(30distr+20wash)/150(100+50)/400(300+100), 9/delay: encode->distractor
(random 8-var patterns refreshed/10 ticks)->washout->re-present (new sens
seed); metrics hid cosine, choice same, specificity margin (own minus best
other encode in delay group), rank1 ID, carrier norms elig/rate/trace/v_h
at encode-end vs after-delay; (C) interference 12 pairs A then B (diff
class) ->50 delay->re-present A: cos to encA vs encB; (D) order diagnostic
8 pairs AB vs AB-repeat vs BA state (rate+elig) cosine; (E) carrier decay
4 items, 200 zero-input ticks, norms every 10 ticks. Zero learn calls,
thr snapshot-restored per trial, reset_state per trial (memory carriers
zeroed by probe protocol -- baseline measures within-trial episodic holding,
NOT cross-session memory; stated plainly). FM err_clip=0.02/replay50%/
distillation paused (aux not loaded). Episodic region NOT VERIFIED; no
learning/curiosity/consciousness/emotion claim. Provenance: native
adnl-main-individual-1 candidate_r169 slot, no imports."""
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
assert state["checkpoint"] == "main_checkpoint_candidate_r169_gen17.npz"
assert pre[state["checkpoint"]] == state["checkpoint_sha256"]
assert state["cumulative_curiosity_episodes"] == 2812
assert state["cumulative_teacher_dose"] == 52
print("PRE_SHA", json.dumps(pre), "cum_eps", 2812, "teacher_cum", 52, flush=True)

SEED = 20261225171
rng = np.random.default_rng(SEED)
L.rng = np.random.default_rng(SEED + 1)

def make_item(tg, serif=False, fake=None):
    perm = rng.permutation(3).tolist()
    vis, audio, correct = L.stimulus("glyph2ref", tg, perm, serif, fake)
    return {"target": tg, "serif": bool(serif), "fake": fake is not None,
            "correct_slot": int(correct), "vis": vis, "audio": audio,
            "sens_seed": int(rng.integers(1 << 31))}

# A anchor (same construction as r166-r170)
specs = [(tg, i >= 12, None) for tg in range(3) for i in range(24)]
specs += [(i % 3, False, int(rng.integers(1 << 30))) for i in range(12)]
rng.shuffle(specs)
anchor = [make_item(tg, serif, fake) for tg, serif, fake in specs]
# B episodic delay curve: 36 items, delays assigned 3/class/delay
DELAYS = [(0, 0, 0), (50, 30, 20), (150, 100, 50), (400, 300, 100)]
epi = []
for tg in range(3):
    for di, (tot, nd, nw) in enumerate(DELAYS):
        for _ in range(3):
            it = make_item(tg)
            it.update({"delay_total": tot, "n_distractor": nd, "n_washout": nw,
                       "sens_seed2": int(rng.integers(1 << 31)),
                       "distractor_seed": int(rng.integers(1 << 31))})
            epi.append(it)
rng.shuffle(epi)
# C interference pairs
interf = []
for i in range(12):
    a_tg, b_tg = i % 3, (i + 1) % 3
    A, B = make_item(a_tg), make_item(b_tg)
    interf.append({"A": A, "B": B, "sens_seed2": int(rng.integers(1 << 31)),
                   "distractor_seed": int(rng.integers(1 << 31))})
# D order pairs
order = []
for i in range(8):
    A, B = make_item(i % 3), make_item((i + 1) % 3)
    order.append({"A": A, "B": B,
                  "seeds": [int(rng.integers(1 << 31)) for _ in range(6)]})
# E carrier decay items
decay_items = [make_item(tg) for tg in (0, 1, 2, 0)]

brain = NativeBrain.load_full(os.path.join(
    HERE, "main_checkpoint_candidate_r169_gen17.npz"))
thr_h0, thr_m0 = brain.thr_h.copy(), brain.thr_m.copy()
tick0, spk0_all = brain.tick, brain.spikes_total
inventory = {
    "n_sens": brain.n_sens, "n_hid": brain.n_hid,
    "n_motor": brain.n_motor, "n_mod": brain.n_mod,
    "n_synapses": int(brain.n_synapses),
    "growth_history": brain.growth_history,
    "checkpoint_tick": int(brain.tick),
    "W_hh_nnz": int(brain.W_hh.nnz),
    "W_hh_data_mean": round(float(brain.W_hh.data.mean()), 6),
    "W_hh_data_std": round(float(brain.W_hh.data.std()), 6),
    "thr_h_mean": round(float(brain.thr_h.mean()), 4),
    "thr_h_std": round(float(brain.thr_h.std()), 4),
    "thr_h_min_max": [round(float(brain.thr_h.min()), 4),
                      round(float(brain.thr_h.max()), 4)],
    "load_norms": {k: round(float(np.linalg.norm(getattr(brain, k))), 4)
                   for k in ("v_h", "elig_hid", "rate_hid", "trace_sens")},
    "carriers_core_py": {
        "v_h_leak_per_tick": 0.90, "thr_h_homeostasis_rate": 0.03,
        "thr_h_target_rate": 0.05, "thr_h_clip": [0.4, 2.5],
        "ref_h_ticks": 2, "W_hh_plastic": False,
        "trace_sens_decay": 0.92, "trace_sens_in": 0.08,
        "elig_hid_decay": 0.96, "elig_hid_in": 0.04,
        "rate_hid_ema": [0.98, 0.02], "v_mod_leak": 0.92,
        "dedicated_hippocampal_population": False},
    "mutable_axes_gen20": [
        "S1 W_hh gain x1.5/x2.0, prune30+rescale [serializable]",
        "S2 thr_h dose x0.9/x1.1 [serializable]",
        "D1 elig/rate/trace decay slower [hardcoded step(); monkeypatch only, migration needs parameter persistence]",
        "D2 v_h leak 0.90->0.94 [hardcoded caveat]",
        "D3 no-learn reactivation in washout [protocol not structure]"],
}
print("INVENTORY", json.dumps(inventory, ensure_ascii=False), flush=True)

def present(row, sens_seed):
    srng = np.random.default_rng(sens_seed)
    torques, hid_sum = [], np.zeros(brain.n_hid, np.float32)
    mod_sum = np.zeros(brain.n_mod, np.float32)
    hid_rates, mod_rates = [], []
    prev_hid, pred_se, pred_n, spk0 = None, 0.0, 0, brain.spikes_total
    for t in range(L.TICKS):
        out = brain.step(L.sens_vector(row["vis"], row["audio"], srng),
                         thr_m_rate=0.0)
        hid = brain._hid_spk
        if prev_hid is not None:
            pred_se += float(np.mean((hid - prev_hid) ** 2)); pred_n += 1
        prev_hid = hid.copy()
        hid_rates.append(out["hid_rate"]); mod_rates.append(out["mod_rate"])
        hid_sum += hid; mod_sum += brain._mod_spk
        if t >= L.TICKS - 5: torques.append(brain.torque().copy())
    tv = np.mean(torques, axis=0); mag = float(np.linalg.norm(tv))
    choice = -1 if mag < L.ABSTAIN else int(np.argmax(L.SLOT_DIR @ (tv / mag)))
    return {"choice": choice, "mag": mag, "hid_sum": hid_sum,
            "mod_sum": mod_sum, "mod_spikes": float(mod_sum.sum()),
            "mod_rate": float(np.mean(mod_rates)),
            "hid_rate": float(np.mean(hid_rates)),
            "pred_err": pred_se / max(pred_n, 1),
            "spikes": int(brain.spikes_total - spk0)}

def carrier_norms():
    return {k: float(np.linalg.norm(getattr(brain, k)))
            for k in ("v_h", "elig_hid", "rate_hid", "trace_sens")}

def reset():
    brain.reset_state(); brain.thr_h[:] = thr_h0; brain.thr_m[:] = thr_m0

def distractor_washout(n_distr, n_wash, dseed):
    drng = np.random.default_rng(dseed)
    pat = None
    for t in range(n_distr):
        if t % 10 == 0:
            pat = brain.encode(drng.uniform(-1, 1, 8))
        brain.step(pat, thr_m_rate=0.0)
    zero = np.zeros(brain.n_sens, np.float32)
    for _ in range(n_wash):
        brain.step(zero, thr_m_rate=0.0)

def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

t0 = time.time()
# ---- A anchor
ares = []
for row in anchor:
    reset(); r = present(row, row["sens_seed"])
    r.update({k: row[k] for k in ("target", "serif", "fake", "correct_slot")})
    ares.append(r)
taught = [r for r in ares if not r["fake"]]
sans = [r for r in taught if not r["serif"]]
serif = [r for r in taught if r["serif"]]
fake = [r for r in ares if r["fake"]]
def centroid_acc(train, test):
    Xtr = np.stack([r["hid_sum"] for r in train]).astype(np.float64)
    Xte = np.stack([r["hid_sum"] for r in test]).astype(np.float64)
    Xtr /= np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-9
    Xte /= np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-9
    cents = np.stack([Xtr[[i for i, r in enumerate(train)
                            if r["target"] == tg]].mean(axis=0)
                      for tg in range(3)])
    pred = np.argmax(Xte @ cents.T, axis=1)
    return float(np.mean(pred == np.array([r["target"] for r in test])))
tr, te = [], []
for tg in range(3):
    sub = [r for r in taught if r["target"] == tg]
    tr += sub[::2]; te += sub[1::2]
dist = [sum(r["choice"] == s for r in taught) for s in (-1, 0, 1, 2)]
p = np.array(dist, float) / sum(dist)
ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(4))
mod_rate = float(np.mean([r["mod_rate"] for r in ares]))
anchor_out = {
    "separability": round(centroid_acc(tr, te), 4),
    "serif_transfer": round(centroid_acc(sans, serif), 4),
    "choice_dist_abstain012_taught": dist,
    "slot_shares": [round(float(x), 4) for x in p[1:]],
    "choice_entropy_norm": round(ent, 4),
    "mod_rate_mean": round(mod_rate, 6),
    "mod_spikes_taught_sans": round(float(np.mean([r["mod_spikes"] for r in sans])), 2),
    "mod_spikes_fake": round(float(np.mean([r["mod_spikes"] for r in fake])), 2),
    "pred_err_persistence": round(float(np.mean([r["pred_err"] for r in taught])), 5),
    "hid_rate_mean": round(float(np.mean([r["hid_rate"] for r in taught])), 5),
    "spikes_per_trial": round(float(np.mean([r["spikes"] for r in ares])), 1),
    "descriptive_slot_acc_not_in_fitness": round(
        float(np.mean([r["choice"] == r["correct_slot"] for r in taught])), 4)}
print("A_anchor", json.dumps(anchor_out), flush=True)

# ---- B episodic delay curve
epi_res = []
for row in epi:
    reset()
    enc = present(row, row["sens_seed"])
    norms_enc = carrier_norms()
    distractor_washout(row["n_distractor"], row["n_washout"],
                       row["distractor_seed"])
    norms_delay = carrier_norms()
    rep = present(row, row["sens_seed2"])
    epi_res.append({"target": row["target"], "delay_total": row["delay_total"],
                    "enc_hid": enc["hid_sum"], "rep_hid": rep["hid_sum"],
                    "enc_choice": enc["choice"], "rep_choice": rep["choice"],
                    "cos_enc_rep": cos(enc["hid_sum"], rep["hid_sum"]),
                    "norms_enc": norms_enc, "norms_after_delay": norms_delay})
delay_out = {}
for tot, _, _ in DELAYS:
    grp = [r for r in epi_res if r["delay_total"] == tot]
    margins, rank1 = [], []
    for i, r in enumerate(grp):
        sims = [cos(r["rep_hid"], g["enc_hid"]) for g in grp]
        own = sims[i]
        best_other = max(s for j, s in enumerate(sims) if j != i)
        margins.append(own - best_other)
        rank1.append(int(np.argmax(sims) == i))
    delay_out[str(tot)] = {
        "n": len(grp),
        "cos_enc_rep_mean": round(float(np.mean([r["cos_enc_rep"] for r in grp])), 4),
        "choice_same_rate": round(float(np.mean(
            [r["enc_choice"] == r["rep_choice"] for r in grp])), 4),
        "specificity_margin_mean": round(float(np.mean(margins)), 4),
        "rank1_id_rate": round(float(np.mean(rank1)), 4),
        "carrier_norm_ratio_after_delay_over_encode": {
            k: round(float(np.mean([r["norms_after_delay"][k] /
                                     max(r["norms_enc"][k], 1e-9)
                                     for r in grp])), 4)
            for k in ("v_h", "elig_hid", "rate_hid", "trace_sens")}}
    print("B_delay", tot, json.dumps(delay_out[str(tot)]), flush=True)

# ---- C interference
c_res = []
for pr in interf:
    reset()
    encA = present(pr["A"], pr["A"]["sens_seed"])
    zero = np.zeros(brain.n_sens, np.float32)
    for _ in range(10): brain.step(zero, thr_m_rate=0.0)
    encB = present(pr["B"], pr["B"]["sens_seed"])
    distractor_washout(30, 20, pr["distractor_seed"])
    repA = present(pr["A"], pr["sens_seed2"])
    c_res.append({"cos_repA_encA": cos(repA["hid_sum"], encA["hid_sum"]),
                  "cos_repA_encB": cos(repA["hid_sum"], encB["hid_sum"]),
                  "choice_same_A": encA["choice"] == repA["choice"]})
interf_out = {
    "n_pairs": len(c_res),
    "cos_repA_encA_mean": round(float(np.mean([r["cos_repA_encA"] for r in c_res])), 4),
    "cos_repA_encB_mean": round(float(np.mean([r["cos_repA_encB"] for r in c_res])), 4),
    "margin_A_over_B_mean": round(float(np.mean(
        [r["cos_repA_encA"] - r["cos_repA_encB"] for r in c_res])), 4),
    "frac_repA_closer_to_A": round(float(np.mean(
        [r["cos_repA_encA"] > r["cos_repA_encB"] for r in c_res])), 4),
    "choice_same_A_rate": round(float(np.mean([r["choice_same_A"] for r in c_res])), 4)}
print("C_interference", json.dumps(interf_out), flush=True)

# ---- D order diagnostic
def seq_state(first, second, s1, s2):
    reset(); present(first, s1)
    zero = np.zeros(brain.n_sens, np.float32)
    for _ in range(10): brain.step(zero, thr_m_rate=0.0)
    present(second, s2)
    return np.concatenate([brain.rate_hid.copy(), brain.elig_hid.copy()])
d_same, d_rev = [], []
for pr in order:
    s = pr["seeds"]
    ab1 = seq_state(pr["A"], pr["B"], s[0], s[1])
    ab2 = seq_state(pr["A"], pr["B"], s[2], s[3])
    ba = seq_state(pr["B"], pr["A"], s[4], s[5])
    d_same.append(cos(ab1, ab2)); d_rev.append(cos(ab1, ba))
order_out = {"n_pairs": len(order),
             "cos_AB_vs_ABrepeat_mean": round(float(np.mean(d_same)), 4),
             "cos_AB_vs_BA_mean": round(float(np.mean(d_rev)), 4),
             "order_sensitivity_mean": round(float(np.mean(
                 np.array(d_same) - np.array(d_rev))), 4)}
print("D_order", json.dumps(order_out), flush=True)

# ---- E carrier decay (zero input)
decay_curves = {k: [] for k in ("v_h", "elig_hid", "rate_hid", "trace_sens",
                                "hid_rate")}
for row in decay_items:
    reset(); present(row, row["sens_seed"])
    zero = np.zeros(brain.n_sens, np.float32)
    pts = {k: [] for k in decay_curves}
    for t in range(200):
        out = brain.step(zero, thr_m_rate=0.0)
        if (t + 1) % 10 == 0:
            n = carrier_norms()
            for k in ("v_h", "elig_hid", "rate_hid", "trace_sens"):
                pts[k].append(n[k])
            pts["hid_rate"].append(out["hid_rate"])
    for k in decay_curves:
        decay_curves[k].append(pts[k])
decay_out = {k: [round(float(x), 4) for x in np.mean(v, axis=0)]
             for k, v in decay_curves.items()}
decay_out["ticks_sampled"] = list(range(10, 201, 10))
print("E_decay", json.dumps(decay_out), flush=True)

ticks = int(brain.tick - tick0)
spikes = int(brain.spikes_total - spk0_all)
del brain
post = {f: sha(os.path.join(HERE, f)) for f in FILES}
main_untouched = bool(post == pre)
result = {
    "round_overall": 171, "generation": 19,
    "type": "brain_region_evolution_episodic_memory_design_baseline_no_teaching",
    "region": "4_hippocampal_like_episodic_memory",
    "owner_correction": "2026-12-25 17:01 no teaching, brain-region evolution period; curriculum paused/retained",
    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
    "identity_main": state["identity"],
    "clone_source": "main_checkpoint_candidate_r169_gen17.npz (main slot, read-only)",
    "pre_sha": pre, "post_sha": post, "main_untouched": main_untouched,
    "cum_curiosity_episodes_unchanged": 2812, "teacher_cum_unchanged": 52,
    "teaching_trials_this_round": 0, "learn_calls_this_round": 0,
    "inventory": inventory,
    "probe_set": "N seed20261225171: A anchor 72 taught+12 fake; B episodic 36 items delays 0/50/150/400 (9 each); C interference 12 pairs; D order 8 pairs; E carrier decay 4 items x200 zero ticks",
    "A_anchor": anchor_out, "B_delay_curve": delay_out,
    "C_interference": interf_out, "D_order_diag": order_out,
    "E_carrier_decay_zero_input": decay_out,
    "ticks_total": ticks, "spikes_total_probe": spikes,
    "wall_s": round(time.time() - t0, 1),
    "provisional_gen20_fitness": "0.20 rank1_ID@150 + 0.20 clip(margin@150,0,0.30)/0.30 + 0.15 choice_consistency@150 + 0.15 sep + 0.10 entropy + 0.10 serif_transfer + 0.10 mod_band; final predeclare in gen-20 script before variants run, after baseline ceiling/floor check",
    "provisional_gen20_gate": "fitness>=ctrl+0.05, slot shares each>=0.10, sep>=ctrl-0.02, consistency@150>=ctrl-0.10, spikes<=1.2x ctrl, mod_rate in [0.002,0.10], pred_err<=ctrl+0.001",
    "notes": "design+baseline round: no variants, no selection, no migration; probe protocol reset_state per trial zeroes carriers, so baseline measures within-trial episodic holding, NOT cross-session/autobiographical memory; replay_consolidate unusable in probes (calls learn_teacher); FM err_clip=0.02 replay50% distillation paused untouched (aux not loaded); episodic region NOT VERIFIED; no learning/curiosity/consciousness/emotion claim; provenance native adnl-main-individual-1 candidate_r169, no imports"}
with open(os.path.join(HERE, "brain_evo_r171_20261225.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("R171 DONE main_untouched", main_untouched, "ticks", ticks,
      "wall", result["wall_s"], flush=True)
