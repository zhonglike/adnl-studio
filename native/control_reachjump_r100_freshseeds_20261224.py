"""ADNL r100 supplement (post-hoc, declared before this run): fresh-load
reach seed variance at r99-end checkpoint.

Why: main r100 clone reach seeds ran sequentially on one brain;
brain.step() threshold homeostasis mutates thr_h/thr_m every tick even
with learn=False, so 8/10/12 across seeds 31337/38/39 confounds seed
variance with sequential-eval drift, and baseline 31337 (8/20) differs
from r99 in-life reach (6/20) because checkpoint thresholds were saved
after r99's probe+reach. Here each seed gets a fresh load_full of
main_checkpoint_b.npz, no probe before reach, learn=False.
Criteria (descriptive): fresh succ range >=4 or mean range >=0.08 ->
SEED_VARIANCE_HIGH; succ range <=1 and mean range <=0.03 ->
SEED_VARIANCE_LOW; else MID. Main not advanced; sha before/after.
"""
import gc, hashlib, json, os, sys, time
os.environ.setdefault("SEED", "34")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_curiosity_v22_20261221 as E
import main_individual as M
from core import NativeBrain
from exp_round2_20261219 import run
from adnl_phase0 import World

CK = os.path.join(HERE, "main_checkpoint_b.npz")
CKA = os.path.join(HERE, "main_checkpoint_a.npz")
STATE = os.path.join(HERE, "main_individual_state.json")
OUT = os.path.join(HERE, "control_reachjump_r100_freshseeds_20261224.json")
SEEDS = (31337, 31338, 31339)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    t0 = time.time()
    state = json.load(open(STATE))
    assert state["checkpoint"] == "main_checkpoint_b.npz"
    assert state["cumulative_curiosity_episodes"] == 1974
    sha_before = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                  "state": sha(STATE), "aux": sha(M.AUX)}
    assert sha_before["checkpoint_b"] == state["checkpoint_sha256"]
    world = World()
    out = {"experiment": "r100 supplement fresh-load reach seeds",
           "date": time.strftime("%Y-%m-%d %H:%M %Z"),
           "sha_before": sha_before, "reach_fresh": {}}
    for sd in SEEDS:
        brain = NativeBrain.load_full(CK)
        out["reach_fresh"][str(sd)] = run(brain, world, 20, sd,
                                          gain=E.GAIN_EFF, learn=False)
        print(sd, out["reach_fresh"][str(sd)]["mean"],
              out["reach_fresh"][str(sd)]["median"],
              out["reach_fresh"][str(sd)]["succ"], "/20", flush=True)
        del brain; gc.collect()
    succ = [out["reach_fresh"][str(s)]["succ"] for s in SEEDS]
    means = [out["reach_fresh"][str(s)]["mean"] for s in SEEDS]
    sr, mr = max(succ) - min(succ), round(max(means) - min(means), 4)
    out["succ_range"], out["mean_range"] = sr, mr
    out["verdict"] = ("SEED_VARIANCE_HIGH" if sr >= 4 or mr >= 0.08
                      else "SEED_VARIANCE_LOW" if sr <= 1 and mr <= 0.03
                      else "SEED_VARIANCE_MID")
    out["sha_after"] = {"checkpoint_a": sha(CKA), "checkpoint_b": sha(CK),
                        "state": sha(STATE), "aux": sha(M.AUX)}
    out["main_untouched"] = sha_before == out["sha_after"]
    out["wall_s"] = round(time.time() - t0, 1)
    with open(OUT, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("VERDICT", out["verdict"], "succ", succ, "means", means,
          "main_untouched", out["main_untouched"],
          "wall", out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
