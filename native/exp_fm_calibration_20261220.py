#!/usr/bin/env python3
"""Offline FM stability calibration (2026-12-20, after v7 failure).

Predeclared before running: generate ONE seed16 random-choice stream
(60 eps, obj5 moves at ep40, brain mode=random so no intrinsic reward;
FM only recorded, not learned during generation) + v7 common-transition
pairs (fresh seed16 brain, objects 0/2/4). Replay the identical stream
in order through each variant. Stable := stream last-10ep-block mean
rel err < first block AND common-probe mean after < before.
Selection: among stable NONLINEAR variants, lowest common mean after;
linear lr0.05 is control only. If no nonlinear variant is stable, v8
does not run. Calibration on seen seed16; chosen variant then tested
once on fresh seed17 (exp_curiosity_v8), no further tuning.
"""
import gc, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("SEED", "16")
import exp_curiosity_v7_20261220 as v7
from core import NativeBrain
from curiosity import (ForwardModel, NonlinearForwardModel,
                       StableNonlinearForwardModel, PersistentNoveltyCuriosity)
from adnl_phase0 import World

OUT = os.path.join(HERE, "fm_calibration_20261220.json")


def gen_stream(world):
    brain = NativeBrain(seed=16)
    fm = NonlinearForwardModel(seed=16)
    cur = PersistentNoveltyCuriosity(seed=16)
    rng = np.random.default_rng(20261220 + 5)
    objects = v7.OBJECTS.copy()
    pairs, ep_bounds = [], []
    for ep in range(60):
        if ep == 40:
            objects[5] = v7.NOVEL_POS
        cur.set_objects(objects)
        obj = cur.choose(mode="random")
        start = len(pairs)
        st = v7.explore_episode(brain, world, fm, cur, obj, objects[obj],
                                rng, mode="random", learn_fm=False,
                                record=pairs)
        cur.observe_episode(obj, st["mean_pred_err"])
        ep_bounds.append((start, len(pairs)))
    del brain; gc.collect()
    return pairs, ep_bounds


def replay(make, stream, bounds, common):
    fm = make()
    def common_stats():
        e = [fm.error_only(f, d) for f, d in common]
        return {"mean": round(float(np.mean(e)), 6),
                "median": round(float(np.median(e)), 6)}
    before = common_stats()
    errs = [fm.update(f, d) for f, d in stream]
    blocks = []
    for b in range(6):
        s = bounds[b * 10][0]; e = bounds[b * 10 + 9][1]
        blocks.append(round(float(np.mean(errs[s:e])), 6))
    after = common_stats()
    stable = blocks[-1] < blocks[0] and after["mean"] < before["mean"]
    return {"common_before": before, "common_after": after,
            "stream_block_err": blocks, "stable": bool(stable),
            "diagnostics": fm.diagnostics() if hasattr(fm, "diagnostics")
            else {"n_updates": fm.n_updates}}


def main():
    t0 = time.time(); world = World()
    common = v7.gen_common_pairs(world)
    print("common", len(common), flush=True)
    stream, bounds = gen_stream(world)
    print("stream", len(stream), flush=True)
    variants = {
        "linear_lr005_control": lambda: ForwardModel(seed=16, lr=0.05),
        "nl_lr005_v7repro": lambda: NonlinearForwardModel(seed=16, lr=0.05),
        "nl_lr001": lambda: StableNonlinearForwardModel(seed=16, lr=0.01),
        "nl_lr0005": lambda: StableNonlinearForwardModel(seed=16, lr=0.005),
        "nl_freeze_lr005": lambda: StableNonlinearForwardModel(
            seed=16, lr=0.05, freeze_w1=True),
        "nl_freeze_lr001": lambda: StableNonlinearForwardModel(
            seed=16, lr=0.01, freeze_w1=True),
        "nl_lr001_clip005": lambda: StableNonlinearForwardModel(
            seed=16, lr=0.01, err_clip=0.05),
        "nl_freeze_lr001_clip005": lambda: StableNonlinearForwardModel(
            seed=16, lr=0.01, freeze_w1=True, err_clip=0.05),
    }
    out = {"experiment": "offline FM stability calibration on seed16 "
                         "random stream; selection rule predeclared in "
                         "script docstring",
           "stream_pairs": len(stream), "common_pairs": len(common),
           "variants": {}}
    for name, make in variants.items():
        r = replay(make, stream, bounds, common)
        out["variants"][name] = r
        print(name, "stable", r["stable"], "blocks", r["stream_block_err"],
              "common", r["common_before"]["mean"], "->",
              r["common_after"]["mean"], flush=True)
    stable_nl = {k: v for k, v in out["variants"].items()
                 if k.startswith("nl_") and v["stable"]}
    out["selected"] = (min(stable_nl,
                           key=lambda k: stable_nl[k]["common_after"]["mean"])
                       if stable_nl else None)
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open(OUT, "w"), indent=1)
    print("SELECTED", out["selected"], "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
