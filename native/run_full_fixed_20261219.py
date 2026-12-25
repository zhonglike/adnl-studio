#!/usr/bin/env python3
"""Fixed-code full protocol (2026-12-19). Writes NEW files only; first-run
checkpoint_full.npz / native_v1_results.json are retained evidence, untouched.
Intermediate guide checkpoint goes to the final checkpoint path (overwritten
at growth stage) so a crash keeps a resumable individual, single copy."""
import json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain, N_TOTAL
from memory import EpisodicMemory, Consolidation, IdentityState, behavior_continuity
from train_native import run_episodes, GAIN, STEPS
from adnl_phase0 import World

CKPT = os.path.join(HERE, "checkpoint_fixed_20261219.npz")
IDENT = os.path.join(HERE, "identity_fixed_20261219.json")
EPIS = os.path.join(HERE, "episodic_fixed_20261219.npz")
RESULTS = os.path.join(HERE, "full_fixed_20261219.json")

def dump(out):
    out["rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=str)

def main():
    t0 = time.time()
    world = World()
    out = {"model": "ADNL native individual v1 (fixed code)", "date": "2026-12-19",
           "origin": "native from scratch, no external base",
           "neurons_start": N_TOTAL, "threads_env": {k: os.environ.get(k) for k in
           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
           "note": "single seed pilot-scale full protocol, not G1 confirmatory (20 seeds)"}
    brain = NativeBrain(seed=0)
    out["synapses_start"] = brain.n_synapses
    mem = EpisodicMemory(capacity=2000, sensory_dim=8, motor_dim=4, eviction="salience")
    ident = IdentityState(entity_id="adnl-native-alpha", developmental_stage="infant",
                          preference_names=["target_left", "target_right", "left_hand", "right_hand"],
                          preference_vector=[0, 0, 0, 0], ema_alpha=0.05)
    def stage(name, fn):
        out[name] = fn(); out["wall_s_so_far"] = round(time.time() - t0, 1)
        print(name, out[name], "wall", out["wall_s_so_far"], flush=True); dump(out)
    frozen = NativeBrain(seed=0, plastic=False)
    stage("frozen_pre", lambda: run_episodes(frozen, world, 20, 555, "auto", learn=False))
    del frozen
    stage("still_damping_only", lambda: run_episodes(brain, world, 20, 555, "auto", learn=False, gain=0.0))
    stage("pre", lambda: run_episodes(brain, world, 20, 555, "auto", learn=False))
    for i, alpha in enumerate([1.0, 0.7, 0.4, 0.1]):
        stage(f"guide_block{i}_alpha{alpha}",
              lambda a=alpha, i=i: run_episodes(brain, world, 30, 100 + i, "guide", alpha=a, mem=mem, ident=ident))
    brain.save_full(CKPT); ident.save(IDENT); mem.save_npz(EPIS)
    out["guide_checkpoint_mb"] = round(os.path.getsize(CKPT) / 1e6, 1); dump(out)
    print("guide checkpoint saved", out["guide_checkpoint_mb"], "MB", flush=True)
    stage("post_guide", lambda: run_episodes(brain, world, 20, 555, "auto", learn=False))
    cons = Consolidation(mem, seed=0)
    batch = cons.consolidate(batch_size=32)
    sens_pats = [brain.encode(v) for v in batch["sensory"]]
    n_replay = brain.replay_consolidate(sens_pats, batch["motor"], batch["rewards"])
    out["consolidation"] = {"episodes_stored": len(mem), "replayed": n_replay,
                            "consolidation_count": cons.consolidation_count}; dump(out)
    stage("post_consolidation", lambda: run_episodes(brain, world, 20, 555, "auto", learn=False))
    stage("selflearn_40", lambda: run_episodes(brain, world, 40, 200, "selflearn", mem=mem, ident=ident))
    stage("post_selflearn", lambda: run_episodes(brain, world, 20, 555, "auto", learn=False))
    stage("blind", lambda: run_episodes(brain, world, 20, 555, "auto", learn=False, sensory=False))
    before = out["post_selflearn"]
    out["growth"] = brain.grow(10000); dump(out)
    stage("post_growth", lambda: run_episodes(brain, world, 20, 555, "auto", learn=False))
    out["growth_continuity"] = behavior_continuity(
        {"success_rate": before["success_rate"], "mean_distance": before["mean_final_dist_m"],
         "preference_vector": ident.preference_vector.tolist()},
        {"success_rate": out["post_growth"]["success_rate"],
         "mean_distance": out["post_growth"]["mean_final_dist_m"],
         "preference_vector": ident.preference_vector.tolist()}); dump(out)
    brain.save_full(CKPT); ident.save(IDENT); mem.save_npz(EPIS)
    out["checkpoint_mb"] = round(os.path.getsize(CKPT) / 1e6, 1)
    tick_before, pref_before = brain.tick, ident.preference_vector.tolist()
    del brain
    brain2 = NativeBrain.load_full(CKPT)
    ident2 = IdentityState.load(IDENT)
    mem2 = EpisodicMemory.load_npz(EPIS)
    out["restart"] = {"tick_before": tick_before, "tick_after": brain2.tick,
                      "n_hid_after": brain2.n_hid, "growth_history": brain2.growth_history,
                      "identity_hash_match": ident2.state_hash() == ident.state_hash(),
                      "preference_preserved": ident2.preference_vector.tolist() == pref_before,
                      "episodes_preserved": len(mem2) == len(mem)}; dump(out)
    stage("post_restart", lambda: run_episodes(brain2, world, 20, 555, "auto", learn=False))
    out["restart_continuity"] = behavior_continuity(
        {"success_rate": out["post_growth"]["success_rate"],
         "mean_distance": out["post_growth"]["mean_final_dist_m"], "preference_vector": pref_before},
        {"success_rate": out["post_restart"]["success_rate"],
         "mean_distance": out["post_restart"]["mean_final_dist_m"],
         "preference_vector": ident2.preference_vector.tolist()}); dump(out)
    stage("organ_swap_gain1.6", lambda: run_episodes(brain2, world, 20, 555, "auto", learn=False, gain=GAIN * 1.6))
    out["organ_swap_continuity"] = behavior_continuity(
        {"success_rate": out["post_restart"]["success_rate"],
         "mean_distance": out["post_restart"]["mean_final_dist_m"]},
        {"success_rate": out["organ_swap_gain1.6"]["success_rate"],
         "mean_distance": out["organ_swap_gain1.6"]["mean_final_dist_m"]})
    wall = time.time() - t0
    sim_s = (20 * 9 + 120 + 40) * STEPS * 0.002
    out["wall_s"] = round(wall, 1); out["sim_s_approx"] = round(sim_s, 1)
    out["speed_x_realtime_approx"] = round(sim_s / wall, 3)
    out["identity"] = {"entity_id": ident.entity_id, "stage": ident.developmental_stage,
                       "preference_vector": [round(float(x), 4) for x in ident.preference_vector],
                       "experience_count": ident.experience_count,
                       "preference_note": "target-side saturation statistic, not behaviour probe"}
    out["neurons_end"] = brain2.n_sens + brain2.n_hid + brain2.n_motor + brain2.n_mod
    out["synapses_end"] = brain2.n_synapses
    out["complete"] = True
    dump(out)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str), flush=True)

if __name__ == "__main__":
    main()
