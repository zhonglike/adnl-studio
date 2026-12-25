#!/usr/bin/env python3
"""ADNL main individual: one individual, continuous development, no reset.

Owner correction 2026-12-21: ~80% of half-hour rounds develop THIS
individual from its own checkpoint (identity/memory/history continuous,
light probes, no full control arms); ~20% rounds are clone/fresh-seed
control experiments whose conclusions feed back into this curriculum.

Bootstrap (round 1): fork_v21_seed34.npz + fm_v21_seed34.npz -- the A_replay
curiosity individual of v21 seed34 (60 curiosity episodes, teacher dose 0,
checkpoint reopen exact-verified). Curiosity bookkeeping state was not
persisted by the v21 script; visits/eff_cell_visits/familiarisation are
restored exactly from curiosity_v21_seed34_20261221.json, err EMAs are
reconstructed from its per-episode errors (marked approx). From round 1 on,
full state (brain weights + FM + replay reservoir + curiosity state +
developmental history) is persisted every round, a/b checkpoint slots.

Usage: EPISODES=20 .venv/bin/python native/main_individual.py
"""
import hashlib, json, os, sys, time
os.environ.setdefault("SEED", "34")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import exp_curiosity_v22_20261221 as E
from core import NativeBrain
from curiosity import PersistentNoveltyCuriosity
from exp_round2_20261219 import run
from adnl_phase0 import World

STATE = os.path.join(HERE, "main_individual_state.json")
AUX = os.path.join(HERE, "main_individual_aux.npz")
EPISODES = int(os.environ.get("EPISODES", "20"))
TEACHER_ALPHAS = [0.3, 0.2, 0.1, 0.05, 0.05, 0.0]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def objects_now():
    o = E.OBJECTS.copy()
    o[5] = E.NOVEL_POS  # object5 moved at v21 ep40; world stays as perceived
    return o


def bootstrap():
    """Round-1 state from v21 seed34 A_replay individual."""
    d = json.load(open(os.path.join(HERE, "curiosity_v21_seed34_20261221.json")))
    a = d["A_replay"]
    cur = PersistentNoveltyCuriosity(seed=34)
    cur.set_objects(objects_now())
    cur.visits = np.array(a["visits"], int)
    for k, v in a.get("eff_cell_visits_nonzero", {}).items():
        i, j = k.split(",")
        cur.eff_cell_visits[int(i), int(j)] = v
    cur.familiarisation_weights = a.get("familiarisation_weights", [])
    for w in cur.familiarisation_weights:
        cur.cell_visits[w["cell"][0], w["cell"][1]] += 1
    # err EMAs reconstructed from per-episode errors (approx, marked)
    eps = a["episodes"]
    for obj in range(6):
        errs = [e["mean_pred_err"] for e in eps if e["obj"] == obj]
        if errs:
            cur.err_short[obj] = float(np.mean(errs[-3:]))
            cur.err_long[obj] = float(np.mean(errs))
    cur.global_err = float(np.mean([e["mean_pred_err"] for e in eps[-10:]]))
    if hasattr(cur, "lp_visits"):
        cur.lp_visits = cur.visits.copy()
    fm = E.ReplayFM(E.make_fm(34))
    z = np.load(os.path.join(HERE, "fm_v21_seed34.npz"))
    fm.fm.W1, fm.fm.b1, fm.fm.W2, fm.fm.b2, fm.fm.Wlin = \
        z["W1"], z["b1"], z["W2"], z["b2"], z["Wlin"]
    fm.fm.n_updates = a["fm_diagnostics"]["n_updates"]
    fm.n_seen = a["fm_diagnostics"]["replay"]["n_seen"]
    fm.n_online = a["fm_diagnostics"]["replay"]["n_online"]
    fm.n_replay = a["fm_diagnostics"]["replay"]["n_replay"]
    # reservoir contents were not persisted pre-main; starts empty, refills
    state = {
        "identity": "adnl-main-individual-1",
        "origin": "v21 seed34 A_replay curiosity individual "
                  "(fork_v21_seed34.npz + fm_v21_seed34.npz), designated "
                  "main individual 2026-12-21 per owner correction; "
                  "prior fresh-seed runs were mechanism validation",
        "origin_checkpoint_sha256": sha(os.path.join(HERE, "fork_v21_seed34.npz")),
        "neurons": 100000,
        "cumulative_curiosity_episodes": 60,
        "cumulative_teacher_dose": a["teacher_dose"],
        "checkpoint": "fork_v21_seed34.npz",
        "slot": None,
        "rounds": [],
        "bootstrap_approx": "err EMAs reconstructed from v21 per-episode "
                            "errors; FM replay reservoir contents not "
                            "persisted pre-main (refills from round 1)",
        "literacy_gate": "not met (novelty share unstable across seeds, "
                         "autonomous reach success ~0); prep only, no teaching",
    }
    return state, cur, fm


def save_aux(cur, fm):
    arrays = {"fm_W1": fm.fm.W1, "fm_b1": fm.fm.b1, "fm_W2": fm.fm.W2,
              "fm_b2": fm.fm.b2, "fm_Wlin": fm.fm.Wlin,
              "res_feat": np.array(fm.res_feat) if fm.res_feat else np.zeros((0, 13)),
              "res_delta": np.array(fm.res_delta) if fm.res_delta else np.zeros((0, 6))}
    meta = {"fm_n_updates": fm.fm.n_updates, "fm_err_clip": getattr(fm.fm, "err_clip", None), "fm_n_seen": fm.n_seen,
            "fm_n_online": fm.n_online, "fm_n_replay": fm.n_replay,
            "curiosity": {}}
    for k, v in cur.__dict__.items():
        if k == "rng":
            meta["curiosity"][k] = {"bit_generator_state":
                                    v.bit_generator.state}
        elif isinstance(v, np.ndarray):
            arrays[f"cur_{k}"] = v
        elif isinstance(v, (int, float, str, list)) or v is None:
            meta["curiosity"][k] = v
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez(AUX, **arrays)


def load_aux():
    z = np.load(AUX, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    cur = PersistentNoveltyCuriosity(seed=34)
    for k, v in meta["curiosity"].items():
        if k == "rng":
            cur.rng.bit_generator.state = v["bit_generator_state"]
        elif k == "objects":
            cur.objects = np.array(v, float) if v is not None else None
        elif k == "last_perceived_cell":
            cur.last_perceived_cell = [tuple(c) if c is not None else None
                                       for c in v]
        else:
            setattr(cur, k, v)
    for k in list(z.files):
        if k.startswith("cur_"):
            setattr(cur, k[4:], z[k])
    fm = E.ReplayFM(E.make_fm(34))
    fm.fm.W1, fm.fm.b1, fm.fm.W2, fm.fm.b2, fm.fm.Wlin = \
        z["fm_W1"], z["fm_b1"], z["fm_W2"], z["fm_b2"], z["fm_Wlin"]
    fm.fm.n_updates = meta["fm_n_updates"]
    fm.fm.err_clip = meta.get("fm_err_clip")
    fm.n_seen, fm.n_online, fm.n_replay = (meta["fm_n_seen"],
                                           meta["fm_n_online"],
                                           meta["fm_n_replay"])
    fm.res_feat = [r.copy() for r in z["res_feat"]]
    fm.res_delta = [r.copy() for r in z["res_delta"]]
    return cur, fm


def main():
    t0 = time.time()
    world = World()
    objects = objects_now()
    if os.path.exists(STATE) and os.path.exists(AUX):
        state = json.load(open(STATE))
        cur, fm = load_aux()
        ck = os.path.join(HERE, state["checkpoint"])
        assert sha(ck) == state["checkpoint_sha256"], "checkpoint sha mismatch"
    else:
        state, cur, fm = bootstrap()
        ck = os.path.join(HERE, state["checkpoint"])
    brain = NativeBrain.load_full(ck)
    # Curriculum change (main-chat decision 2026-12-22, clone repro passed
    # control_errclip_repro_r26: common delta -0.544 vs status_quo +0.035,
    # ep err 0.762 vs 0.899): FM gradient err_clip=0.02 from main round 26.
    fm.fm.err_clip = 0.02
    # Control-round feedback (2026-12-22): legacy single-seed probe is
    # high-variance; also report FM-only common fixed-pair probe.
    E.COMMON_PAIRS = E.gen_common_pairs(world)
    rnd = len(state["rounds"]) + 1
    rng = np.random.default_rng(20261221 + rnd * 1000)
    cur.set_objects(objects)
    rec = {"round": rnd, "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "type": "main", "episodes_planned": EPISODES,
           "cum_episodes_before": state["cumulative_curiosity_episodes"],
           "teacher_dose_before": state["cumulative_teacher_dose"],
           "visits_before": cur.visits.tolist(),
           "probe_err_before": E.probe(brain, world, fm, objects),
           "common_probe_before": E.common_probe(fm)}
    tip_all, joint_all, eps = set(), set(), []
    teacher_this_round = 0
    for ep in range(EPISODES):
        obj = cur.choose(mode="curiosity")
        st = E.explore_episode(brain, world, fm, cur, obj, objects[obj],
                               rng, mode="curiosity")
        cur.observe_episode(obj, st["mean_pred_err"])
        tip_all |= st.pop("tip_cells"); joint_all |= st.pop("joint_cells")
        st["cum_ep"] = state["cumulative_curiosity_episodes"] + ep + 1
        st["lp_norm_chosen"] = round(float(cur.lp_norm()[obj]), 4)
        eps.append(st)
        print(f"main r{rnd} ep{ep+1}/{EPISODES} obj{obj} "
              f"err{st['mean_pred_err']:.4f} final{st['final_dist']:.3f}",
              flush=True)
        # teacher only if long-stuck: same stuck rule over the individual's
        # cumulative episode history (prev rounds + this round), max 1/round
        hist = [e for r in state["rounds"] for e in r.get("episodes", [])] + eps
        if (ep + 1) % 10 == 0 and ep + 1 < EPISODES and teacher_this_round == 0 \
                and len(hist) >= 20:
            last10, prev10 = hist[-10:], hist[-20:-10]
            mean_lp_clip = float(np.mean(
                [np.clip(e["lp_norm_chosen"], -0.2, 0.2) for e in last10]))
            err_last = float(np.mean([e["mean_pred_err"] for e in last10]))
            err_prev = float(np.mean([e["mean_pred_err"] for e in prev10]))
            stuck = mean_lp_clip <= 0.02 and err_last >= 0.95 * err_prev
            rec.setdefault("teacher_checks", []).append(
                {"after_ep": ep, "mean_lp_clip_last10": round(mean_lp_clip, 4),
                 "err_ratio": round(err_last / err_prev, 4), "stuck": bool(stuck)})
            if stuck:
                alpha = TEACHER_ALPHAS[min(state["cumulative_teacher_dose"],
                                           len(TEACHER_ALPHAS) - 1)]
                tobj = cur.choose(mode="curiosity")
                tst = E.explore_episode(brain, world, fm, cur, tobj,
                                        objects[tobj], rng, mode="curiosity",
                                        teacher_alpha=alpha)
                cur.observe_episode(tobj, tst["mean_pred_err"])
                tip_all |= tst.pop("tip_cells"); joint_all |= tst.pop("joint_cells")
                teacher_this_round += 1
                rec.setdefault("teacher_interventions", []).append(
                    {"after_ep": ep, "alpha": alpha, "obj": int(tobj),
                     "demo_min_dist": tst["min_dist"]})
                print("TEACHER demo alpha", alpha, flush=True)
    rec["episodes"] = eps
    errs = [e["mean_pred_err"] for e in eps]
    rec["pred_err_mean"] = round(float(np.mean(errs)), 6)
    rec["pred_err_first5"] = round(float(np.mean(errs[:5])), 6)
    rec["pred_err_last5"] = round(float(np.mean(errs[-5:])), 6)
    rec["explore_min_dist_mean"] = round(
        float(np.mean([e["min_dist"] for e in eps])), 4)
    rec["tip_coverage_round"] = round(len(tip_all) / 100.0, 3)
    rec["joint_coverage_round"] = round(len(joint_all) / 64.0, 3)
    rec["visits_after"] = cur.visits.tolist()
    rec["novelty_after"] = [round(float(x), 4) for x in cur.novelty()]
    rec["scores_after"] = [round(float(x), 4) for x in cur.scores()]
    rec["teacher_dose_round"] = teacher_this_round
    rec["probe_err_after"] = E.probe(brain, world, fm, objects)
    rec["common_probe_after"] = E.common_probe(fm)
    rec["byproduct_reach_31337"] = run(brain, world, 20, 31337,
                                       gain=E.GAIN_EFF, learn=False)
    rec["fm_diagnostics"] = fm.diagnostics()
    # persist: alternate a/b slot so previous checkpoint survives a bad write
    slot = "b" if state.get("slot") == "a" else "a"
    ck_new = os.path.join(HERE, f"main_checkpoint_{slot}.npz")
    brain.save_full(ck_new)
    save_aux(cur, fm)
    # reopen verification: brain.rng is reseeded on load_full and step()
    # threshold homeostasis mutates state, so in-life probe_err_after is
    # not comparable; two fresh loads must reproduce probe exactly.
    vals = []
    for _ in range(2):
        b = NativeBrain.load_full(ck_new)
        _, fm2 = load_aux()
        vals.append(E.probe(b, world, fm2, objects))
    rec["reopen_double_load_probe_errs"] = vals
    rec["reopen_double_load_exact"] = bool(vals[0] == vals[1])
    # Legacy probe across rng seeds on fresh loads (control feedback);
    # probe brains are throwaway loads, main checkpoint untouched.
    ms = []
    for s in (4242, 4243, 4244, 4245, 4246):
        b = NativeBrain.load_full(ck_new)
        _, fm2 = load_aux()
        rng_p = np.random.default_rng(s)
        cur_p = E.Curiosity(seed=1)
        errs_p = []
        for obj in (0, 2, 4):
            st_p = E.explore_episode(b, world, fm2, cur_p, obj,
                                     objects[obj], rng_p, mode="random",
                                     learn_fm=False)
            errs_p.append(st_p["mean_pred_err"])
        ms.append(round(float(np.mean(errs_p)), 6))
        del b
    rec["legacy_probe_multiseed_freshbrain"] = {
        "seeds": [4242, 4243, 4244, 4245, 4246], "means": ms,
        "mean": round(float(np.mean(ms)), 6),
        "std": round(float(np.std(ms)), 6)}
    state["cumulative_curiosity_episodes"] += EPISODES + teacher_this_round
    state["cumulative_teacher_dose"] += teacher_this_round
    state["checkpoint"] = os.path.basename(ck_new)
    state["checkpoint_sha256"] = sha(ck_new)
    state["slot"] = slot
    rec["cum_episodes_after"] = state["cumulative_curiosity_episodes"]
    rec["checkpoint"] = state["checkpoint"]
    rec["checkpoint_sha256"] = state["checkpoint_sha256"]
    rec["wall_s"] = round(time.time() - t0, 1)
    state["rounds"].append(rec)
    with open(STATE, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    print("MAIN ROUND", rnd, "cum_eps", rec["cum_episodes_after"],
          "probe", rec["probe_err_before"], "->", rec["probe_err_after"],
          "reopen_double_load_exact", rec["reopen_double_load_exact"],
          "reach", rec["byproduct_reach_31337"]["mean"],
          rec["byproduct_reach_31337"]["succ"], "/20",
          "teacher", teacher_this_round, "wall", rec["wall_s"], flush=True)


if __name__ == "__main__":
    main()
