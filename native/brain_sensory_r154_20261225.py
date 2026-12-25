#!/usr/bin/env python3
"""r154 brain-region priority (owner 2026-12-25 16:46 train brain regions
first; 16:45 sync). Region 1 SENSORY -> 2 MOTOR interface, clone evolution
gen-2, paired two arms from main slot-b checkpoint (read-only, main
untouched, no save). Carrier: tiandiren glyph->referent probe (not a lesson
re-teach, not preschool graduation; U1/U2 humanoid body low priority).
r153 diagnosis: slot0 never chosen at final, abstain never happens, bias
removal collapses. Gen-2 package = predeclared (a)+(b)+(c) combined:
  control : correct-slot forced balanced 1/3 each; old protocol (bias full
            frac<0.4 then abrupt off, teacher frac<0.8, reward after);
            interleaved fake trials exposure-only, no learning on them.
  package : correct-slot slot0-oversampled 50/25/25 (slot0 special);
            long fade bias amp 0.07*(1-frac/0.7) frac<0.7, teacher
            frac<0.85, reward after; interleaved fake trials trained for
            abstain (teacher all-0.35 zero-torque target frac<0.85,
            reward +1 abstain / -0.5 choice after).
Teach 120 taught (40/target) + 40 fake interleaved per arm; baseline 30,
final 45 taught + 15 fake, short-delay 30. Paired rng/specs.
Predeclared gate (STATUS r153 + attribution): package final taught acc
>=0.50 AND all three slots chosen in final AND fake false-choice <=0.50
AND package >= control+0.10. Else NOT VERIFIED, no migration to main.
FM/err_clip=0.02/distillation untouched; main curiosity/teacher counts
unchanged; clone teacher trials counted separately. No consciousness /
emotion claim; voice organ not used."""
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

spec_rng = np.random.default_rng(20261225154)
def specs(per, serif_frac=0.0, fake=False):
    rows = []
    for tg in range(3):
        for i in range(per):
            rows.append(("glyph2ref", tg, (i / per) < serif_frac,
                         int(spec_rng.integers(1 << 30)) if fake else None))
    spec_rng.shuffle(rows); return rows

BASE = specs(10)
TEACH_TAUGHT = specs(40)                      # 120 taught
TEACH_FAKE = specs(14, fake=True)[:40]        # 40 fake, interleaved
FINAL = specs(15, serif_frac=0.5) + specs(5, fake=True)[:15]
spec_rng.shuffle(FINAL); DELAY = specs(10)

# forced correct-slot schedule for teaching (paired order across arms):
# control balanced 40/40/40; package slot0-special 60/30/30.
slot_rng = np.random.default_rng(20261225155)
CTRL_SLOTS = np.array([0, 1, 2] * 40); slot_rng.shuffle(CTRL_SLOTS)
PKG_SLOTS = np.array([0] * 60 + [1] * 30 + [2] * 30); slot_rng.shuffle(PKG_SLOTS)

def perm_for(target, slot, rng):
    others = [t for t in range(3) if t != target]
    if rng.random() < 0.5: others.reverse()
    perm = [None] * 3; perm[slot] = target
    rest = [i for i in range(3) if i != slot]
    perm[rest[0]], perm[rest[1]] = others
    return perm

def trial(brain, spec, arm=None, frac=None, want_slot=None,
          collect_hid=False):
    """arm None=test. arm control/package + frac in [0,1] = teaching."""
    task, target, serif, fake = spec
    if want_slot is not None and fake is None:
        perm = perm_for(target, int(want_slot), L.rng)
    else:
        perm = L.rng.permutation(3).tolist()
    vis, audio, correct = L.stimulus(task, target, perm, serif, fake)
    srng = np.random.default_rng(int(L.rng.integers(1 << 31)))
    bias = None; teach_teacher = False; teach_reward = False
    if arm == "control" and frac is not None:
        if frac < 0.4 and correct >= 0:
            c, s = L.SLOT_DIR[correct]
            bias = (0.07 * np.array([c, -c, s, -s])).astype(np.float32)
        teach_teacher = frac < 0.8 and fake is None
        teach_reward = frac >= 0.8 and fake is None
    elif arm == "package" and frac is not None:
        if frac < 0.7 and correct >= 0:
            c, s = L.SLOT_DIR[correct]
            amp = 0.07 * (1.0 - frac / 0.7)
            bias = (amp * np.array([c, -c, s, -s])).astype(np.float32)
        teach_teacher = frac < 0.85          # incl. fake -> abstain target
        teach_reward = frac >= 0.85          # incl. fake abstain reward
    torques, hid_sum, hid_rates = [], np.zeros(brain.n_hid, np.float32), []
    for t in range(L.TICKS):
        out = brain.step(L.sens_vector(vis, audio, srng), motor_bias=bias,
                         thr_m_rate=0.002)
        hid_rates.append(out["hid_rate"]); hid_sum += brain._hid_spk
        if teach_teacher and t % 2 == 0:
            brain.learn_teacher(L.teacher_act(correct), lr=0.04, decay=0.0002)
        if t >= L.TICKS - 5: torques.append(brain.torque().copy())
    for _ in range(L.WASH):
        brain.step(np.zeros(20000, np.float32), thr_m_rate=0.002)
    tv = np.mean(torques, axis=0); mag = float(np.linalg.norm(tv))
    choice = -1 if mag < L.ABSTAIN else int(np.argmax(L.SLOT_DIR @ (tv / mag)))
    ok = choice == correct
    if teach_reward:
        rew = 1.0 if ok else -0.5
        for _ in range(3):
            brain.learn_reward(rew, lr=0.03, decay=0.0, centered=True,
                               dev_cap=0.2, delta_cap=0.02)
    r = {"target": int(target), "correct_slot": int(correct),
         "choice": int(choice), "ok": bool(ok), "fake": fake is not None,
         "mag": round(mag, 4), "torque": [round(float(x), 4) for x in tv],
         "hid_rate": round(float(np.mean(hid_rates)), 5),
         "frac": None if frac is None else round(float(frac), 3)}
    if collect_hid: r["_hid"] = hid_sum
    return r

def summ(rows):
    taught = [r for r in rows if not r["fake"]]
    fake = [r for r in rows if r["fake"]]
    d = {"n": len(rows), "taught_n": len(taught),
         "taught_acc": round(float(np.mean([r["ok"] for r in taught])), 4) if taught else None,
         "per_target_acc": [round(float(np.mean([r["ok"] for r in taught if r["target"] == t])), 4)
                            if any(r["target"] == t for r in taught) else None for t in range(3)],
         "per_correct_slot_acc": [round(float(np.mean([r["ok"] for r in taught if r["correct_slot"] == s])), 4)
                                  if any(r["correct_slot"] == s for r in taught) else None for s in range(3)],
         "correct_slot_dist": [sum(r["correct_slot"] == s for r in taught) for s in range(3)],
         "choice_dist_abstain012": [sum(r["choice"] == s for r in rows) for s in (-1, 0, 1, 2)],
         "mag_mean": round(float(np.mean([r["mag"] for r in rows])), 4),
         "hid_rate_mean": round(float(np.mean([r["hid_rate"] for r in rows])), 5)}
    if fake:
        d["fake_n"] = len(fake)
        d["fake_false_choice"] = round(float(np.mean([r["choice"] >= 0 for r in fake])), 4)
        d["fake_mag_mean"] = round(float(np.mean([r["mag"] for r in fake])), 4)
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

def run_arm(name, slots):
    t0 = time.time()
    brain = NativeBrain.load_full(os.path.join(HERE, "main_checkpoint_b.npz"))
    wsh0 = brain.W_sh.data.copy(); wmh0 = brain.W_mh.data.copy()
    L.rng = np.random.default_rng(20261225154)  # paired across arms
    base = [trial(brain, s) for s in BASE]
    # interleave: 3 taught, 1 fake, repeat (120 taught + 40 fake)
    seq = []
    for i, s in enumerate(TEACH_TAUGHT):
        seq.append((s, int(slots[i])))
        if (i + 1) % 3 == 0:
            seq.append((TEACH_FAKE[(i + 1) // 3 - 1], None))
    teach = []
    for i, (s, slot) in enumerate(seq):
        frac = i / max(len(seq) - 1, 1)
        teach.append(trial(brain, s, arm=name, frac=frac, want_slot=slot))
    final = [trial(brain, s, collect_hid=True) for s in FINAL]
    for i in range(30):  # distractor, no learn
        brain.step(brain.encode(L.rng.uniform(-1, 1, 8)), thr_m_rate=0.002)
    delay = [trial(brain, s) for s in DELAY]
    quarters = {str(q): summ(teach[q * len(teach) // 4:(q + 1) * len(teach) // 4])
                for q in range(4)}
    out = {"arm": name, "baseline": summ(base), "teaching": summ(teach),
           "teaching_by_quarter": quarters,
           "final": summ(final), "short_delay": summ(delay),
           "hidden_diag_final": centroid_diag(final),
           "dW_sh_l2": round(float(np.linalg.norm(brain.W_sh.data - wsh0)), 4),
           "dW_mh_l2": round(float(np.linalg.norm(brain.W_mh.data - wmh0)), 4),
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
arms = [run_arm("control", CTRL_SLOTS), run_arm("package", PKG_SLOTS)]
c, p = arms[0]["final"], arms[1]["final"]
gate = bool(p["taught_acc"] >= 0.50
            and all(p["choice_dist_abstain012"][1 + s] > 0 for s in range(3))
            and p["fake_false_choice"] <= 0.50
            and p["taught_acc"] >= c["taught_acc"] + 0.10)
post = {f: sha(os.path.join(HERE, f)) for f in FILES}
main_untouched = post == pre
print("GATE", gate, "control_final", c["taught_acc"], "package_final",
      p["taught_acc"], "fake", c["fake_false_choice"],
      p["fake_false_choice"], "pkg_choice_dist",
      p["choice_dist_abstain012"], "main_untouched", main_untouched,
      flush=True)
result = {"round_overall": 154, "type": "clone_brain_region_evolution_gen2",
          "region": "1_sensory->2_motor_interface",
          "carrier": "glyph->referent probe (tiandiren cards); not a lesson, not preschool graduation; U1/U2 humanoid interface low priority",
          "date": time.strftime("%Y-%m-%d %H:%M %Z"),
          "identity_main": state["identity"], "main_untouched": main_untouched,
          "pre_sha": pre, "post_sha": post,
          "cum_curiosity_episodes_unchanged": state["cumulative_curiosity_episodes"],
          "teacher_demo_cum_unchanged": state["cumulative_teacher_dose"],
          "clone_teacher_trials_per_arm": len(TEACH_TAUGHT) + len(TEACH_FAKE),
          "gate_predeclared": "package final>=0.50 and all 3 slots chosen in final and fake_false<=0.50 and package>=control+0.10",
          "gate_pass": gate, "arms": arms, "wall_s": round(time.time() - t0, 1),
          "notes": "FM/err_clip=0.02/distillation untouched; voice organ not used; no consciousness/emotion claim; migration only if gate passes, next round, rollback slot retained"}
with open(os.path.join(HERE, "brain_sensory_r154_20261225.json"), "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("R154 DONE gate", gate, "wall", result["wall_s"], flush=True)
