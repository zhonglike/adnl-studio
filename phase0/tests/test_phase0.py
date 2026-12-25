#!/usr/bin/env python3
"""Phase 0 validation gates (docs/09): determinism, checkpoint continuation,
plasticity on/off difference, sensory-disconnect collapse. Small/fast config."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from adnl_phase0 import Kernel, World, run_episodes

def small_run(plastic=True, guide=100, blind=True, eval_eps=10):
    w = World(); k = Kernel(seed=0, plastic=plastic, lr=0.01)
    pre = run_episodes(k, w, eval_eps, 99, "auto")
    run_episodes(k, w, guide, 1, "guide")
    post = run_episodes(k, w, eval_eps, 99, "auto")
    blind = run_episodes(k, w, eval_eps, 99, "auto", sensory=False) if blind else post
    return pre, post, blind, k

def test_determinism():
    a = small_run(guide=20, blind=False); b = small_run(guide=20, blind=False)
    assert a[1]["finals"] == b[1]["finals"], (a[1], b[1])
    print("PASS determinism: identical finals", a[1]["finals"][:3], "...")

def test_checkpoint_continuation():
    w = World(); k = Kernel(seed=0, plastic=True, lr=0.02)
    run_episodes(k, w, 15, 1, "guide")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ck.bin")
        assert k.save(path) == 0
        cont_a = run_episodes(k, w, 10, 7, "guide")
        k2 = Kernel(seed=123, plastic=True, lr=0.02)
        assert k2.load(path) == 0
        cont_b = run_episodes(k2, w, 10, 7, "guide")
    assert cont_a["finals"] == cont_b["finals"]
    print("PASS checkpoint continuation: identical finals after restore")

def test_plasticity_difference():
    pre_p, post_p, blind_p, kp = small_run(plastic=True, eval_eps=20)
    pre_f, post_f, blind_f, kf = small_run(plastic=False, eval_eps=20)
    print(f"plastic pre={pre_p['mean_final_dist_m']:.3f} post={post_p['mean_final_dist_m']:.3f} "
          f"blind={blind_p['mean_final_dist_m']:.3f} | frozen pre={pre_f['mean_final_dist_m']:.3f} "
          f"post={post_f['mean_final_dist_m']:.3f}")
    assert post_p["mean_final_dist_m"] < pre_p["mean_final_dist_m"], "no learning improvement"
    assert post_p["mean_final_dist_m"] < post_f["mean_final_dist_m"], "plasticity no better than frozen"
    assert blind_p["finals"] != post_p["finals"], "sensory disconnect did not change behavior"
    print("PASS plasticity difference + sensory-disconnect behavior change")

if __name__ == "__main__":
    test_determinism()
    test_checkpoint_continuation()
    test_plasticity_difference()
    print("ALL PHASE0 TESTS PASS")
