#!/usr/bin/env python3
"""r153 brain-region priority (owner 2026-12-25 16:46: train brain regions
first; body/curriculum are carriers/probes). Region 1: SENSORY.
Clone evolution gen-1, paired two arms from main slot-b checkpoint (read-only,
main untouched, no save, identity/memory of main unchanged):
  control : hidden->motor only (r152 protocol, glyph2ref only)
  hebbian : same + sensory->hidden Hebbian (core learn_hebbian_sensory,
            lr=0.0015) on stimulus ticks during teaching only.
Carrier task: tiandiren glyph->referent (sensory probe, NOT a lesson re-teach,
NOT preschool graduation). Paired rng/specs across arms.
Predeclared migration gate: hebbian final taught acc >= control+0.15 AND
>=0.50 AND fake false-choice <= control+0.10. Else NOT VERIFIED, no migration.
Hidden spike-count nearest-centroid split-half = diagnostic only, not ability.
err_clip/FM/distillation untouched (FM not loaded); curiosity/teacher counts
of main unchanged. No consciousness/emotion claim."""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "34")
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

spec_rng = np.random.default_rng(20261225153)
def specs(per, serif_frac=0.0, fake=False):
    rows = []
    for tg in range(3):
        for i in range(per):
            rows.append(("glyph2ref", tg, (i / per) < serif_frac,
                         int(spec_rng.integers(1 << 30)) if fake else None))
    spec_rng.shuffle(rows); return rows

BASE = specs(10); TEACH = specs(30)
FINAL = specs(15, serif_frac=0.5) + specs(5, fake=True)[:15]
spec_rng.shuffle(FINAL); DELAY = specs(10)

def trial(brain, spec, phase=None, hebb_lr=0.0, collect_hid=False):
    task, target, serif, fake = spec
    perm = L.rng.permutation(3).tolist()
    vis, audio, correct = L.stimulus(task, target, perm, serif, fake)
    srng = np.random.default_rng(int(L.rng.integers(1 << 31)))
    bias = None
    if phase == 0 and correct >= 0:
        c, s = L.SLOT_DIR[correct]
        bias = (0.07 * np.array([c, -c, s, -s])).astype(np.float32)
    torques, hid_sum, hid_rates = [], np.zeros(brain.n_hid, np.float32), []
    for t in range(L.TICKS):
        out = brain.step(L.sens_vector(vis, audio, srng), motor_bias=bias,
                         thr_m_rate=0.002)
        hid_rates.append(out["hid_rate"]); hid_sum += brain._hid_spk
        if phase in (0, 1) and t % 2 == 0:
            brain.learn_teacher(L.teacher_act(correct), lr=0.04, decay=0.0002)
        if phase is not None and hebb_lr > 0:
            brain.learn_hebbian_sensory(lr=hebb_lr)
        if t >= L.TICKS - 5: torques.append(brain.torque().copy())
    for _ in range(L.WASH):
        brain.step(np.zeros(20000, np.float32), thr_m_rate=0.002)
    tv = np.mean(torques, axis=0); mag = float(np.linalg.norm(tv))
    choice = -1 if mag < L.ABSTAIN else int(np.argmax(L.SLOT_DIR @ (tv / mag)))
    ok = choice == correct
    if phase == 2:
        rew = 1.0 if ok else -0.5
        for _ in range(3):
            brain.learn_reward(rew, lr=0.03, decay=0.0, centered=True,
                               dev_cap=0.2, delta_cap=0.02)
    r = {"target": int(target), "correct_slot": int(correct),
         "choice": int(choice), "ok": bool(ok), "fake": fake is not None,
         "mag": round(mag, 4), "hid_rate": round(float(np.mean(hid_rates)), 5),
         "phase": phase}
    if collect_hid: r["_hid"] = hid_sum
    return r

def summ(rows):
    taught = [r for r in rows if not r["fake"]]
    fake = [r for r in rows if r["fake"]]
    d = {"n": len(rows), "taught_n": len(taught),
         "taught_acc": round(float(np.mean([r["ok"] for r in taught])), 4) if taught else None,
         "per_target_acc": [round(float(np.mean([r["ok"] for r in taught if r["target"] == t])), 4)
                            if any(r["target"] == t for r in taught) else None for t in range(3)],
         "choice_dist_abstain012": [sum(r["choice"] == s for r in rows) for s in (-1, 0, 1, 2)],
         "mag_mean": round(float(np.mean([r["mag"] for r in rows])), 4),
         "hid_rate_mean": round(float(np.mean([r["hid_rate"] for r in rows])), 5)}
    if fake:
        d["fake_n"] = len(fake)
        d["fake_false_choice"] = round(float(np.mean([r["choice"] >= 0 for r in fake])), 4)
    return d

def centroid_diag(rows):
    taught = [r for r in rows if not r["fake"] and "_hid" in r]
    X = np.stack([r["_hid"] for r in taught]).astype(np.float64)
    y = np.array([r["target"] for r in taught])
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    tr = np.arange(len(y)) % 2 == 0; te = ~tr
    cents = np.stack([Xn[tr & (y == t)].mean(axis=0) for t in range(3)])
    pred = np.argmax(Xn[te] @ cents.T, axis=1)
    return {"split_half_nearest_centroid_acc": round(float(np.mean(pred == y[te])), 4),
            "n_test": int(te.sum()), "note": "diagnostic only, not ability"}

def run_arm(name, hebb_lr):
    t0 = time.time()
    brain = NativeBrain.load_full(os.path.join(HERE, "main_checkpoint_b.npz"))
    wsh0 = brain.W_sh.data.copy(); wmh0 = brain.W_mh.data.copy()
    L.rng = np.random.default_rng(20261225153)  # paired across arms
    base = [trial(brain, s) for s in BASE]
    teach = []
    for i, s in enumerate(TEACH):
        frac = i / max(len(TEACH) - 1, 1)
        phase = 0 if frac < 0.4 else (1 if frac < 0.8 else 2)
        teach.append(trial(brain, s, phase=phase, hebb_lr=hebb_lr))
    final = [trial(brain, s, collect_hid=True) for s in FINAL]
    for i in range(30):  # distractor, no learn
        brain.step(brain.encode(L.rng.uniform(-1, 1, 8)), thr_m_rate=0.002)
    delay = [trial(brain, s) for s in DELAY]
    out = {"arm": name, "hebb_lr": hebb_lr,
           "baseline": summ(base), "teaching": summ(teach),
           "teaching_by_phase": {str(p): summ([r for r in teach if r["phase"] == p])
                                 for p in (0, 1, 2)},
           "final": summ(final), "short_delay": summ(delay),
           "hidden_diag_final": centroid_diag(final),
           "dW_sh_l2": round(float(np.linalg.norm(brain.W_sh.data - wsh0)), 4),
           "dW_mh_l2": round(float(np.linalg.norm(brain.W_mh.data - wmh0)), 4),
           "W_sh_mean": round(float(brain.W_sh.data.mean()), 6),
           "W_sh_std": round(float(brain.W_sh.data.std()), 6),
           "ticks": int(brain.tick), "spikes_total": int(brain.spikes_total),
           "wall_s": round(time.time() - t0, 1)}
    for r in final: r.pop("_hid", None)
    out["trials"] = {"baseline": base, "teaching": teach,
                     "final": final, "short_delay": delay}
    print(name, json.dumps({k: v for k, v in out.items() if k != "trials"},
                           ensure_ascii=False), flush=True)
    del brain
    return out

t0 = time.time()
arms = [run_arm("control_hidden_motor_only", 0.0),
        run_arm("hebbian_sensory_lr0015", 0.0015)]
c, h = arms[0]["final"], arms[1]["final"]
gate = bool(h["taught_acc"] >= c["taught_acc"] + 0.15 and h["taught_acc"] >= 0.50
            and h["fake_false_choice"] <= c["fake_false_choice"] + 0.10)
post = {f: sha(os.path.join(HERE, f)) for f in FILES}
main_untouched = post == pre
print("GATE", gate, "control_final", c["taught_acc"], "hebb_final",
      h["taught_acc"], "fake", c["fake_false_choice"], h["fake_false_choice"],
      "main_untouched", main_untouched, flush=True)
result = {"round_overall": 153, "type": "clone_brain_region_evolution_gen1",
          "region": "1_sensory", "carrier": "U7/U1-adjacent glyph->referent probe (tiandiren cards); not a lesson, not preschool graduation",
          "date": time.strftime("%Y-%m-%d %H:%M %Z"),
          "identity_main": state["identity"], "main_untouched": main_untouched,
          "pre_sha": pre, "post_sha": post,
          "cum_curiosity_episodes_unchanged": state["cumulative_curiosity_episodes"],
          "teacher_demo_cum_unchanged": state["cumulative_teacher_dose"],
          "clone_teacher_trials_per_arm": len(TEACH),
          "gate_predeclared": "hebb final>=control+0.15 and >=0.50 and fake<=control+0.10",
          "gate_pass": gate, "arms": arms, "wall_s": round(time.time() - t0, 1),
          "notes": "FM/err_clip/distillation untouched; voice organ not used; no consciousness/emotion claim; migration only if gate passes, next round, with rollback slot retained"}
with open(os.path.join(HERE, "brain_sensory_r153_20261225.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("R153 DONE gate", gate, "wall", result["wall_s"], flush=True)
