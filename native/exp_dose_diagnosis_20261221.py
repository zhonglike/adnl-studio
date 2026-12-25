"""Offline dose-ladder diagnosis (2026-12-21) for curiosity v10/v11 planning fork.

No simulation: re-analyses recorded finals in curiosity_v10_seed21 /
curiosity_v11_seed22 JSONs plus the planner constants in
exp_curiosity_v11_20261220.py (25 candidates {-1.5,-0.75,0,0.75,1.5}^2
scaled by dose, cost = final err + 0.1*mean err/15... + 0.02|d|^2,
15-tick constant-candidate-rate FM rollout, replan every brain tick,
sham = FM output rows permuted [2,3,4,5,0,1]).

Questions: (1) is the nominal dose manipulation clean (applied delta
norm / grid spacing / penalty scale vs dose)? (2) paired plan-sham
effect size + bootstrap CI per dose; (3) overshoot-vs-hold decomposition
(mean_min_dist vs mean final); (4) predicted-cost-gain calibration.
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def paired(a, b, seed=20261221, nboot=20000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(nboot, len(diff)))
    boots = diff[idx].mean(axis=1)
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "median_diff": round(float(np.median(diff)), 4),
        "plan_wins": int((diff < 0).sum()),
        "n": int(len(diff)),
        "bootstrap_ci95": [round(float(np.percentile(boots, 2.5)), 4),
                           round(float(np.percentile(boots, 97.5)), 4)],
    }


def arm_stats(arm, scale):
    max_norm = math.hypot(1.5, 1.5) * scale
    return {
        "mean_final": arm["mean"], "median_final": arm["median"],
        "succ": arm["succ"], "mean_min_dist": arm["mean_min_dist"],
        "hold_gap_mean_final_minus_min": round(arm["mean"] - arm["mean_min_dist"], 4),
        "mean_delta_norm": arm["mean_plan_delta_norm"],
        "delta_norm_over_max_candidate_norm": round(
            arm["mean_plan_delta_norm"] / max_norm, 3) if max_norm else None,
        "mean_predicted_cost_gain": arm["mean_predicted_cost_gain"],
        "typical_penalty_0.02_norm2": round(0.02 * arm["mean_plan_delta_norm"] ** 2, 5),
    }


def main():
    v10 = json.load(open(os.path.join(HERE, "curiosity_v10_seed21_20261220.json")))
    v11 = json.load(open(os.path.join(HERE, "curiosity_v11_seed22_20261220.json")))
    out = {"experiment": "offline dose-ladder diagnosis of v10/v11 planning fork; "
                         "no new simulation, recorded finals only",
           "planner_constants": {
               "candidates_per_axis": [-1.5, -0.75, 0.0, 0.75, 1.5],
               "dose_scales": [1.0, 0.5, 0.25],
               "grid_spacing_by_dose": {str(s): 0.75 * s for s in (1.0, 0.5, 0.25)},
               "max_candidate_norm_by_dose": {
                   str(s): round(math.hypot(1.5, 1.5) * s, 3) for s in (1.0, 0.5, 0.25)},
               "max_penalty_by_dose": {
                   str(s): round(0.02 * (math.hypot(1.5, 1.5) * s) ** 2, 4)
                   for s in (1.0, 0.5, 0.25)},
               "cost": "final imagined err + sum_{h<14} 0.1*err_h/15 + 0.02|d|^2",
               "rollout": "15 ticks, candidate motor rate held constant, "
                          "cand_rate=clip(motor_rate + [d0,-d0,d1,-d1]/(2*gain),0,2)",
               "sham": "FM output rows permuted [2,3,4,5,0,1]: imagined err-delta "
                       "rows are the FM's joint-position-delta rows (physically "
                       "coupled to joint motion, not a null model)",
           },
           "seeds": {}}
    pf10 = v10["planning_fork"]
    out["seeds"]["seed21_full_dose"] = {
        "plan": arm_stats(pf10["plan"], 1.0), "sham": arm_stats(pf10["sham"], 1.0),
        "noplan": arm_stats(pf10["noplan"], 1.0),
        "paired_plan_minus_sham": paired(pf10["plan"]["finals"], pf10["sham"]["finals"]),
    }
    pf = v11["planning_fork"]
    s22 = {"noplan": arm_stats(pf["noplan"], 1.0), "doses": {}}
    for scale, tag in [(1.0, "dose100"), (0.5, "dose050"), (0.25, "dose025")]:
        s22["doses"][tag] = {
            "scale": scale,
            "plan": arm_stats(pf[f"plan_{tag}"], scale),
            "sham": arm_stats(pf[f"sham_{tag}"], scale),
            "paired_plan_minus_sham": paired(pf[f"plan_{tag}"]["finals"],
                                             pf[f"sham_{tag}"]["finals"]),
        }
    # nominal vs applied dose ratios (seed22)
    for mode in ("plan", "sham"):
        norms = [pf[f"{mode}_{t}"]["mean_plan_delta_norm"]
                 for t in ("dose100", "dose050", "dose025")]
        s22[f"{mode}_applied_norm_ratio_dose025_over_dose100"] = round(norms[2] / norms[0], 3)
    out["seeds"]["seed22_dose_ladder"] = s22
    out["findings"] = [
        "dose manipulation is not clean: nominal 4x cap reduction (1.0->0.25) "
        "reduced applied mean delta norm only ~1.5x (plan) / ~1.8x (sham) "
        "because the planner picks near-corner candidates at low dose "
        "(norm/max 0.34->0.89 plan, 0.40->0.87 sham); simultaneously grid "
        "spacing got 4x finer (0.75->0.1875, search resolution improves as "
        "amplitude drops) and max |d|^2 penalty fell 16x (0.09->0.0056), so "
        "dose confounds amplitude, resolution and regularisation",
        "sham is a structured feedback controller, not a null: output-row "
        "permutation makes imagined err-delta = FM joint-position-delta rows, "
        "physically coupled to joint motion; argmin over 25 candidates with "
        "per-tick replanning on true sensory error gives it strong closed-loop "
        "control (seed22 dose100 mean_min 0.011 vs plan 0.042)",
        "endpoint interacts with overshoot: sham hold gap (final-min) is large "
        "at full dose and shrinks as dose drops, i.e. dose reduction mainly "
        "fixes sham overshoot; plan min~=final (holds) at all doses but its "
        "min worsens monotonically with dose reduction",
        "predicted cost gain is miscalibrated as an effect measure: plan > sham "
        "at every seed22 dose (seed21 sham slightly higher) yet actual paired "
        "final advantage reverses at "
        "dose 0.5/0.25 (seed22)",
        "full-dose paired advantage: seed21 large, seed22 small (see CIs); "
        "half/quarter-dose seed22 paired CIs are the reversal evidence",
    ]
    out["next_experiment_predeclared_design"] = {
        "name": "v12 matched-search planning controls (fresh seed23 curiosity "
                "phase unchanged, then planning fork)",
        "dose_manipulation_fixed": "nested candidate grids with CONSTANT spacing "
            "0.375 and caps 1.5/0.75/0.375 per axis (resolution held fixed, only "
            "amplitude cap varies); penalty 0.02*|d/cap|^2 (regularisation "
            "relative to dose held fixed)",
        "controls": [
            "plan: individual FM",
            "sham_rowperm: current row-permuted FM (structured-controller reference)",
            "sham_untrained: fresh FM, same init distribution/seed family, never "
            "trained (matched search strength, no learned structure)",
            "sham_motorperm: FM with motor-rate input columns permuted (breaks "
            "action->effect mapping, keeps sensory dynamics rows)",
            "noplan: brain only",
        ],
        "endpoints": "paired final dist (primary, as before) + mean_min_dist + "
                     "hold gap + last-quarter mean dist (new, recorded per episode) "
                     "+ applied delta norm + corner-pick rate",
        "gates": "plan < sham_untrained AND plan < sham_motorperm at full dose "
                 "(paired mean); dose claim only if plan advantage vs BOTH shams "
                 "keeps sign at half dose under the fixed-spacing ladder; "
                 "rowperm reported but not a gate (known structured)",
        "note": "design only this round: VM memory/load constrained and v11 fork "
                "checkpoint/FM (in /tmp) no longer exists, so v12 needs a fresh "
                "curiosity phase; do not claim dose/FM conclusions from v11 ladder",
    }
    path = os.path.join(HERE, "dose_diagnosis_20261221.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
