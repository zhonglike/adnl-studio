#!/usr/bin/env python3
"""Gate C confirmatory evaluation (GPT frozen protocol, v0.3 ruling).

20 independent kernel seeds (100..119, never used for tuning/selection),
training seeds distinct per kernel seed, validation seed 123 for checkpoint
selection only, held-out evaluation seed 555 (paired initial conditions
across seeds), final evaluation fully autonomous (no expert assistance).
Frozen-control comparator = same-seed pre-training autonomous performance
(no plasticity => guide exposure cannot change weights).
Thresholds frozen BEFORE running: median improvement >=10% vs static
baseline 0.304m, >=16/20 seeds improve vs static, paired bootstrap 95% CI.
"""
import sys, os, json, ctypes
sys.path.insert(0, './phase0/python')
import numpy as np
from adnl_phase0 import World, Kernel
from formal_v2 import run

STATIC = 0.304

def one_seed(kseed):
    w = World(); k = Kernel(seed=kseed, plastic=True, lr=0.005)
    k.lib.adnl_set_hm_scale.argtypes = [ctypes.c_void_p, ctypes.c_double]
    k.lib.adnl_set_hm_scale(k.h, 1.0)
    pre = run(k, w, 20, 555, 'auto')  # paired held-out conditions, pre = frozen comparator
    best = (9e9, None)
    k.lib.adnl_wim_size.restype = ctypes.c_int
    n = k.lib.adnl_wim_size()
    def get_w():
        buf = np.zeros(n); k.lib.adnl_get_wim(k.h, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))); return buf
    def set_w(buf):
        k.lib.adnl_set_wim(k.h, np.ascontiguousarray(buf).ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    for chunk in range(8):
        frac = chunk/8
        k.set_lr(0.005*(0.3+0.7*(1-frac)))
        a0 = max(1.0-0.9*(chunk*50)/400, 0.1); a1 = max(1.0-0.9*((chunk+1)*50)/400, 0.1)
        run(k, w, 50, 2000+kseed*10+chunk, 'guide', alpha0=a0, alpha1=a1)
        val = run(k, w, 20, 123, 'auto')[:2]
        if val[0] < best[0]:
            best = (val[0], get_w())
    set_w(best[1])
    post = run(k, w, 20, 555, 'auto')  # held-out, no expert
    return {"kernel_seed": kseed, "pre_heldout": pre[:2], "post_heldout": post[:2],
            "pre_finals": pre[2], "post_finals": post[2], "val_best": best[0]}

if __name__ == '__main__':
    seeds = [int(x) for x in os.environ['SEEDS'].split(',')]
    results = []
    for s in seeds:
        r = one_seed(s); results.append(r)
        print(json.dumps({k: r[k] for k in ('kernel_seed','pre_heldout','post_heldout')}), flush=True)
    out = f"./phase0/results/confirmatory_{seeds[0]}_{seeds[-1]}.json"
    json.dump(results, open(out, 'w'), indent=1)
    print("WROTE", out, flush=True)
