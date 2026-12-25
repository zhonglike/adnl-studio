#!/usr/bin/env python3
"""Resume G3 after SIGTERM killed exp_g3_selflearn_20261220.py during
self003 train (pre/frozen/sham01 already in g3_selflearn_20261220.json).
Runs ONE self arm per invocation (argv: self003|self01), same protocol,
merges into the same JSON. After both arms, run with argv=finalize to
apply the pre-declared adoption rule."""
import gc, hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
from exp_round2_20261219 import run, GAIN
from exp_g3_selflearn_20261220 import train, sha, CK_IN, CK_ADOPT, OUT, GX
from adnl_phase0 import World

def main():
    task = sys.argv[1]; t0 = time.time()
    out = json.load(open(OUT))
    out.setdefault("recovery", []).append(
        f"first run SIGTERM during self003 train at wall~954s; resumed per-arm {task}")
    if task == "finalize":
        ctrl = max(out["frozen"]["primary_pooled_mean"],
                   out["sham01"]["primary_pooled_mean"])
        cands = [n for n in ("self003", "self01")
                 if out[n]["primary_pooled_mean"] < ctrl]
        adopted = min(cands, key=lambda n: out[n]["primary_pooled_mean"]) if cands else None
        for name in ("self003", "self01"):
            p = os.path.join(HERE, f"checkpoint_g3tmp_{name}_20261220.npz")
            if name == adopted:
                os.replace(p, CK_ADOPT)
                out[name]["adopted_checkpoint"] = os.path.basename(CK_ADOPT)
                out[name]["adopted_sha256"] = sha(CK_ADOPT)
            elif os.path.exists(p):
                os.remove(p); out[name]["tmp_checkpoint_deleted"] = True
        out["comparison"] = {
            "pre_mean": out["pre_ref"]["primary_pooled_mean"],
            **{f"{n}_mean": out[n]["primary_pooled_mean"]
               for n in ("frozen", "sham01", "self003", "self01")},
            "succ": {n: out[n]["primary_pooled_succ"]
                     for n in ("frozen", "sham01", "self003", "self01")},
            "old3333": {n: out[n]["post3333"]["mean"]
                        for n in ("frozen", "sham01", "self003", "self01")},
            "adopted": adopted,
            "note": "single individual, descriptive; no G3 claim"}
        json.dump(out, open(OUT, "w"), indent=1)
        print("DONE", out["comparison"], flush=True); return
    lr = {"self003": 0.003, "self01": 0.01}[task]
    world = World(); res = {}; out[task] = res
    def dump():
        json.dump(out, open(OUT, "w"), indent=1)
    def stage(label, fn):
        res[label] = fn(); dump()
        print(task, label, {k: v for k, v in res[label].items() if k != "finals"},
              "wall", round(time.time() - t0, 1), flush=True)
    b = NativeBrain.load_full(CK_IN)
    stage("train", lambda: train(b, world, lr=lr))
    p = os.path.join(HERE, f"checkpoint_g3tmp_{task}_20261220.npz")
    b.save_full(p); res["tmp_checkpoint_mb"] = round(os.path.getsize(p) / 1e6, 1); dump()
    print(task, "saved tmp", flush=True)
    for s in (7777, 8888, 3333):
        stage(f"post{s}", lambda s=s: run(b, world, 20, s, gain=GAIN*GX, learn=False))
    stage("blind7777", lambda: run(b, world, 20, 7777, gain=GAIN*GX,
                                   learn=False, sensory=False))
    f = res["post7777"]["finals"] + res["post8888"]["finals"]
    res["primary_pooled_mean"] = round(sum(f) / len(f), 4)
    res["primary_pooled_succ"] = int(sum(x < 0.08 for x in f))
    dump(); print(task, "PRIMARY", res["primary_pooled_mean"],
                  res["primary_pooled_succ"], "/40", flush=True)
    del b; gc.collect()

if __name__ == "__main__":
    main()
