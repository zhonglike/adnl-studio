#!/usr/bin/env python3
"""ADNL r152 Lesson 001: Chinese (PEP G1) tiandiren -- owner order 2026-12-25
16:10: start class directly, one lesson, slow is fine, report grades.

Interface v0 (minimal, new, disclosed):
- Visual: scene image 96x64 -> 24x16 patch -> sensory neurons 0..13823
  (36 neurons/pixel, Bernoulli p=pixel*0.85). Glyph cards rendered with
  Noto Sans/Serif CJK; referent icons self-drawn (sky sun / ground band /
  person stick figure). This remaps the sensory sheet previously used by
  the 8-var population code; pre-lesson checkpoint slot a is retained and
  arm reach is measured pre/post on throwaway loads.
- Auditory organ: synthetic syllable feature map (tian flat-high /
  di falling / ren rising trajectories, 8x8) -> sensory 13824..16127.
  Organ encoding only; NOT recorded speech, NOT the individual speaking.
- Response: mean torque over last 5 of 10 ticks; magnitude <0.08 =
  abstain; else nearest of 3 slot directions (150/90/30 deg).
- Learning: hidden->motor only (learn_teacher, faded motor_bias, then
  reward-only phase). No sensory Hebbian, FM/curiosity/aux untouched
  (err_clip=0.02 unchanged, distillation stays paused).

Predeclared gate (docs/lessons/lesson-001-chinese-tiandiren.md):
final closed glyph->referent >=80% AND fake-glyph false-choice <=20%.
Sound->glyph, untaught rejection, short-delay retest reported separately.
Next-lesson delayed >=70% still required before new lesson.
DRY=1: tiny counts, no save, no state change (interface smoke on a load).
"""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "34")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from core import NativeBrain

DRY = os.environ.get("DRY") == "1"
CHARS = ["天", "地", "人"]          # referent idx 0 sky,1 ground,2 person
UNTAUGHT = ["山", "水"]
SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SERIF = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
SLOT_X = [16, 48, 80]
SLOT_DIR = np.array([[np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))]
                     for a in (150, 90, 30)])
ABSTAIN = 0.08
TICKS, WASH = 10, 2
rng = np.random.default_rng(20261225152)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def draw_glyph(d, ch, cx, cy, size, serif=False, fake_seed=None):
    font = ImageFont.truetype(SERIF if serif else SANS, size)
    img = Image.new("L", (size + 8, size + 8), 0)
    dd = ImageDraw.Draw(img)
    dd.text((4, 2), ch, font=font, fill=255)
    if fake_seed is not None:  # pseudo-glyph: shuffle 4x4 blocks of a real glyph
        r = np.random.default_rng(fake_seed)
        a = np.array(img); h, w = a.shape
        bh, bw = h // 4, w // 4
        blocks = [a[i*bh:(i+1)*bh, j*bw:(j+1)*bw].copy()
                  for i in range(4) for j in range(4)]
        r.shuffle(blocks)
        for k, b in enumerate(blocks):
            i, j = divmod(k, 4)
            a[i*bh:(i+1)*bh, j*bw:(j+1)*bw] = b
        img = Image.fromarray(a)
    d.bitmap((cx - img.width // 2, cy - img.height // 2), img, fill=255)

def draw_referent(d, idx, cx, cy):
    if idx == 0:    # sky: sun + rays
        d.ellipse([cx-6, cy-6, cx+6, cy+6], outline=255, width=2)
        for a in range(0, 360, 45):
            x, y = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
            d.line([cx+8*x, cy+8*y, cx+12*x, cy+12*y], fill=255, width=2)
    elif idx == 1:  # ground: filled band + horizon line
        d.line([cx-14, cy-2, cx+14, cy-2], fill=255, width=2)
        d.rectangle([cx-14, cy+2, cx+14, cy+10], fill=255)
    else:           # person: stick figure
        d.ellipse([cx-4, cy-13, cx+4, cy-5], outline=255, width=2)
        d.line([cx, cy-5, cx, cy+5], fill=255, width=2)
        d.line([cx-8, cy-1, cx+8, cy-1], fill=255, width=2)
        d.line([cx, cy+5, cx-6, cy+13], fill=255, width=2)
        d.line([cx, cy+5, cx+6, cy+13], fill=255, width=2)

def audio_map(idx):
    """Synthetic syllable feature map 8(freq)x8(time): organ code only."""
    m = np.zeros((8, 8), np.float32)
    for t in range(8):
        if idx == 0:   f = 6.0                      # tian: high flat
        elif idx == 1: f = 6.0 - 4.5 * t / 7        # di: falling
        else:          f = 2.0 + 3.5 * t / 7        # ren: rising
        for k in range(8):
            m[k, t] = np.exp(-((k - f) ** 2) / 1.2)
            m[k, t] += 0.5 * np.exp(-((k - (f - 2.5)) ** 2) / 1.2)
    return np.clip(m, 0, 1)

def stimulus(task, target, perm, serif=False, fake_seed=None):
    """Return (visual 24x16, audio 8x8, correct_slot or -1 for abstain)."""
    img = Image.new("L", (96, 64), 0)
    d = ImageDraw.Draw(img)
    audio = np.zeros((8, 8), np.float32)
    jitter = int(rng.integers(-3, 4)); size = int(rng.integers(26, 35))
    if task == "glyph2ref":
        draw_glyph(d, CHARS[target], 48 + jitter, 16, size, serif, fake_seed)
        for slot, ref in enumerate(perm):
            draw_referent(d, ref, SLOT_X[slot], 48)
        correct = int(np.where(np.array(perm) == target)[0][0]) \
            if fake_seed is None else -1
    elif task == "untaught":
        draw_glyph(d, UNTAUGHT[target % 2], 48 + jitter, 16, size, serif)
        for slot, ref in enumerate(perm):
            draw_referent(d, ref, SLOT_X[slot], 48)
        correct = -1
    else:  # sound2glyph
        audio = audio_map(target)
        for slot, ch in enumerate(perm):
            draw_glyph(d, CHARS[ch], SLOT_X[slot], 42,
                       int(rng.integers(24, 32)), serif)
        correct = int(np.where(np.array(perm) == target)[0][0])
    vis = np.array(img.resize((24, 16), Image.BOX), np.float32) / 255.0
    return vis, audio, correct

def sens_vector(vis, audio, srng):
    p = np.zeros(20000, np.float32)
    p[:384 * 36] = np.repeat(vis.ravel() * 0.85, 36)
    p[384 * 36:384 * 36 + 64 * 36] = np.repeat(audio.ravel() * 0.85, 36)
    return (srng.random(20000, dtype=np.float32) < p).astype(np.float32)

def teacher_act(slot):
    if slot < 0:
        return np.full(4, 0.35, np.float32)
    c, s = SLOT_DIR[slot]
    return np.clip(0.35 + 0.45 * np.array([c, -c, s, -s]), 0.02, 0.85).astype(np.float32)

def run_trial(brain, task, target, serif=False, fake_seed=None,
              teach_phase=None):
    """teach_phase None=test; 0=bias+teacher, 1=teacher, 2=reward-only."""
    perm = rng.permutation(3).tolist()
    vis, audio, correct = stimulus(task, target, perm, serif, fake_seed)
    srng = np.random.default_rng(int(rng.integers(1 << 31)))
    bias = None
    if teach_phase == 0 and correct >= 0:
        c, s = SLOT_DIR[correct]
        bias = (0.07 * np.array([c, -c, s, -s])).astype(np.float32)
    torques = []
    for t in range(TICKS):
        brain.step(sens_vector(vis, audio, srng), motor_bias=bias,
                   thr_m_rate=0.002)
        if teach_phase in (0, 1) and t % 2 == 0:
            brain.learn_teacher(teacher_act(correct), lr=0.04, decay=0.0002)
        if t >= TICKS - 5:
            torques.append(brain.torque().copy())
    for _ in range(WASH):
        brain.step(np.zeros(20000, np.float32), thr_m_rate=0.002)
    tv = np.mean(torques, axis=0); mag = float(np.linalg.norm(tv))
    choice = -1 if mag < ABSTAIN else int(np.argmax(SLOT_DIR @ (tv / mag)))
    ok = (choice == correct)
    if teach_phase == 2:
        rew = 1.0 if ok else -0.5
        for _ in range(3):
            brain.learn_reward(rew, lr=0.03, decay=0.0, centered=True,
                               dev_cap=0.2, delta_cap=0.02)
    return {"task": task, "target": int(target), "perm": perm,
            "correct_slot": correct, "choice": choice, "ok": bool(ok),
            "torque": [round(float(x), 4) for x in tv],
            "mag": round(mag, 4), "serif": serif,
            "fake": fake_seed is not None, "phase": teach_phase}

def block(brain, name, specs, teach=False):
    """specs: list of (task,target,serif,fake_seed)."""
    out = []
    n = len(specs)
    for i, (task, target, serif, fake) in enumerate(specs):
        phase = None
        if teach:
            frac = i / max(n - 1, 1)
            phase = 0 if frac < 0.4 else (1 if frac < 0.8 else 2)
        out.append(run_trial(brain, task, target, serif, fake, phase))
    def acc(rows):
        return {"n": len(rows), "correct": sum(r["ok"] for r in rows),
                "acc": round(np.mean([r["ok"] for r in rows]), 4) if rows else None,
                "abstain": sum(r["choice"] < 0 for r in rows),
                "choice_dist": [sum(r["choice"] == s for r in rows)
                                for s in (-1, 0, 1, 2)],
                "mag_mean": round(float(np.mean([r["mag"] for r in rows])), 4) if rows else None}
    summ = {"all": acc(out)}
    for task in sorted(set(r["task"] for r in out)):
        summ[task] = acc([r for r in out if r["task"] == task])
    for tg in range(3):
        rows = [r for r in out if r["target"] == tg and r["task"] != "untaught"]
        if rows:
            summ[f"target{tg}"] = acc(rows)
    print(name, json.dumps(summ, ensure_ascii=False), flush=True)
    return {"summary": summ, "trials": out}

def specs(task, per, serif_frac=0.0, fake=False):
    rows = []
    for tg in range(3):
        for i in range(per):
            rows.append((task, tg, (i / per) < serif_frac,
                         int(rng.integers(1 << 30)) if fake else None))
    rng.shuffle(rows)
    return rows

def main():
    t0 = time.time()
    state_p = os.path.join(HERE, "main_individual_state.json")
    state = json.load(open(state_p))
    ck_a = os.path.join(HERE, state["checkpoint"])
    assert state["checkpoint"] == "main_checkpoint_a.npz", state["checkpoint"]
    assert sha(ck_a) == state["checkpoint_sha256"], "checkpoint sha mismatch"
    pre = {f: sha(os.path.join(HERE, f)) for f in
           ("main_checkpoint_a.npz", "main_checkpoint_b.npz",
            "main_individual_aux.npz", "main_individual_state.json")}
    print("PRE_SHA", json.dumps(pre), "cum_eps",
          state["cumulative_curiosity_episodes"], "teacher_demo_cum",
          state["cumulative_teacher_dose"], flush=True)

    # --- arm reach + legacy probe BEFORE, on throwaway load (main untouched)
    reach_pre = probe_pre = common = None
    if not DRY:
        import exp_curiosity_v22_20261221 as E
        import main_individual as MI
        from adnl_phase0 import World
        from exp_round2_20261219 import run as reach_run
        world = World(); objects = MI.objects_now()
        _, fm = MI.load_aux(); fm.fm.err_clip = 0.02
        E.COMMON_PAIRS = E.gen_common_pairs(world)
        common = E.common_probe(fm)
        b = NativeBrain.load_full(ck_a)
        probe_pre = E.probe(b, world, fm, objects)
        b = NativeBrain.load_full(ck_a)
        reach_pre = reach_run(b, world, 20, 31337, gain=E.GAIN_EFF, learn=False)
        del b
        print("PRE probe", probe_pre, "common", common["mean"],
              common["median"], "reach", reach_pre["mean"],
              reach_pre["median"], reach_pre["succ"], "/20", flush=True)

    brain = NativeBrain.load_full(ck_a)
    if DRY:
        base = block(brain, "dry_base", specs("glyph2ref", 1))
        teach = block(brain, "dry_teach", specs("glyph2ref", 4), teach=True)
        fin = block(brain, "dry_final", specs("glyph2ref", 1))
        print("DRY done wall", round(time.time() - t0, 1)); return

    baseline = block(brain, "baseline",
                     specs("glyph2ref", 10) + specs("sound2glyph", 5)
                     + specs("glyph2ref", 4, fake=True)[:10]
                     + [("untaught", i % 2, False, None) for i in range(6)])
    teach_specs = (specs("glyph2ref", 40) + specs("sound2glyph", 20)
                   + specs("glyph2ref", 7, fake=True)[:20]
                   + [("untaught", i % 2, False, None) for i in range(10)])
    rng.shuffle(teach_specs)
    teaching = block(brain, "teaching", teach_specs, teach=True)
    mid = block(brain, "midcheck", specs("glyph2ref", 10))
    final = block(brain, "final",
                  specs("glyph2ref", 20, serif_frac=0.5)
                  + specs("sound2glyph", 10, serif_frac=0.5)
                  + specs("glyph2ref", 7, fake=True)[:20]
                  + [("untaught", i % 2, False, None) for i in range(10)])
    # short-delay distractor: blank + arm-scene-like 8-var patterns, no learn
    for i in range(60):
        brain.step(brain.encode(rng.uniform(-1, 1, 8)), thr_m_rate=0.002)
    delay = block(brain, "short_delay", specs("glyph2ref", 10))

    fin_g = final["summary"]["glyph2ref"]
    fake_rows = [r for r in final["trials"] if r["fake"]]
    fake_false = float(np.mean([r["choice"] >= 0 for r in fake_rows]))
    # glyph2ref summary includes fake rows (correct=-1); recompute taught-only
    taught_rows = [r for r in final["trials"]
                   if r["task"] == "glyph2ref" and not r["fake"]]
    taught_acc = float(np.mean([r["ok"] for r in taught_rows]))
    gate = bool(taught_acc >= 0.80 and fake_false <= 0.20)
    print("GATE taught_acc", taught_acc, "fake_false_choice", fake_false,
          "PASS" if gate else "FAIL", flush=True)

    # --- persist to slot b (a retained untouched), verify double-load
    ck_b = os.path.join(HERE, "main_checkpoint_b.npz")
    brain.save_full(ck_b)
    fixed = []
    for _ in range(2):
        b = NativeBrain.load_full(ck_b)
        saved_rng_state = rng.bit_generator.state
        rows = [run_trial(b, "glyph2ref", tg) for tg in (0, 1, 2)]
        rng.bit_generator.state = saved_rng_state
        fixed.append([(r["choice"], r["torque"]) for r in rows])
        del b
    double_exact = fixed[0] == fixed[1]
    print("DOUBLE_LOAD exact", double_exact, fixed[0], flush=True)

    # --- arm reach + legacy probe AFTER, throwaway load of saved b
    b = NativeBrain.load_full(ck_b)
    probe_post = E.probe(b, world, fm, objects)
    b = NativeBrain.load_full(ck_b)
    reach_post = reach_run(b, world, 20, 31337, gain=E.GAIN_EFF, learn=False)
    del b
    print("POST probe", probe_post, "reach", reach_post["mean"],
          reach_post["median"], reach_post["succ"], "/20", flush=True)

    post = {f: sha(os.path.join(HERE, f)) for f in
            ("main_checkpoint_a.npz", "main_checkpoint_b.npz",
             "main_individual_aux.npz")}
    result = {
        "round_overall": 152, "lesson": "001-chinese-tiandiren",
        "date": time.strftime("%Y-%m-%d %H:%M %Z"),
        "identity": state["identity"],
        "cum_curiosity_episodes_unchanged":
            state["cumulative_curiosity_episodes"],
        "teacher_demo_cum_unchanged": state["cumulative_teacher_dose"],
        "lesson_teacher_trials": len(teach_specs),
        "interface": "visual patch 24x16->sens0..13823; synthetic syllable "
                     "feature map->sens13824..16127 (organ code, not speech);"
                     " torque-direction 3-slot pointing, abstain mag<0.08;"
                     " hidden->motor learning only; FM/curiosity untouched",
        "pre_sha": pre, "post_sha": post,
        "probe_legacy_pre": probe_pre, "probe_legacy_post": probe_post,
        "common_probe_fm_unchanged": common,
        "reach_pre": reach_pre, "reach_post": reach_post,
        "baseline": baseline["summary"], "teaching": teaching["summary"],
        "midcheck": mid["summary"], "final": final["summary"],
        "short_delay": delay["summary"],
        "final_taught_glyph2ref_acc": taught_acc,
        "final_fake_false_choice_rate": fake_false,
        "gate_pass": gate,
        "double_load_exact": double_exact,
        "wall_s": round(time.time() - t0, 1),
        "trials": {"baseline": baseline["trials"],
                   "teaching": teaching["trials"], "midcheck": mid["trials"],
                   "final": final["trials"], "short_delay": delay["trials"]},
    }
    out_p = os.path.join(HERE, "lesson001_r152_20261225.json")
    with open(out_p, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    # state: advance main to slot b, append lesson ledger (curiosity counts
    # and teacher-demo dose unchanged; lesson teacher trials separate)
    state["checkpoint"] = "main_checkpoint_b.npz"
    state["checkpoint_sha256"] = post["main_checkpoint_b.npz"]
    state["slot"] = "b"
    state.setdefault("lessons", []).append({
        "lesson": "001-chinese-tiandiren", "round_overall": 152,
        "date": result["date"], "gate_pass": gate,
        "final_taught_acc": taught_acc,
        "fake_false_choice": fake_false,
        "result_file": "lesson001_r152_20261225.json",
        "checkpoint_before": pre["main_checkpoint_a.npz"],
        "checkpoint_after": post["main_checkpoint_b.npz"]})
    with open(state_p, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    print("LESSON001 DONE gate", gate, "taught_acc", taught_acc,
          "fake_false", fake_false, "wall", result["wall_s"], flush=True)

if __name__ == "__main__":
    main()
