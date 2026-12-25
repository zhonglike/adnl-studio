#!/usr/bin/env python3
"""Gate C variance-reduction round: SWA weight averaging + hidden-layer
learning rate boost, multi-seed, held-out test seed 555."""
import sys, os, json, ctypes
sys.path.insert(0, './phase0/python')
import numpy as np
from adnl_phase0 import World, Kernel
from formal_v2 import run

KSEED = int(os.environ.get('KSEED', 0))
HM = float(os.environ.get('HM', 1.0))  # hidden->motor lr factor (was 0.1)

def main():
    w = World(); k = Kernel(seed=KSEED, plastic=True, lr=0.005)
    k.lib.adnl_set_hm_scale.argtypes = [ctypes.c_void_p, ctypes.c_double]
    k.lib.adnl_set_hm_scale(k.h, HM)
    k.lib.adnl_wim_size.restype = ctypes.c_int
    n = k.lib.adnl_wim_size()
    def get_w():
        buf = np.zeros(n); k.lib.adnl_get_wim(k.h, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))); return buf
    def set_w(buf):
        k.lib.adnl_set_wim(k.h, np.ascontiguousarray(buf).ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    out = {'seed': KSEED, 'hm_scale': HM}
    out['pre'] = run(k, w, 20, 99, 'auto')[:2]
    best = (9e9, None, -1); swa = None; swa_n = 0; curve = []
    for chunk in range(8):
        frac = chunk/8
        k.set_lr(0.005*(0.3+0.7*(1-frac)))
        a0 = max(1.0-0.9*(chunk*50)/400, 0.1); a1 = max(1.0-0.9*((chunk+1)*50)/400, 0.1)
        run(k, w, 50, 1000+chunk, 'guide', alpha0=a0, alpha1=a1)
        val = run(k, w, 20, 123, 'auto')[:2]; curve.append(val)
        print(f'seed{KSEED} chunk {chunk} val {val}', flush=True)
        if val[0] < best[0]:
            best = (val[0], get_w(), (chunk+1)*50)
        if chunk >= 2:  # SWA over later chunk-end weights
            wcur = get_w()
            swa = wcur if swa is None else swa + wcur; swa_n += 1
    out['val_curve'] = curve; out['best_eps'] = best[2]
    set_w(best[1])
    out['best_post'] = run(k, w, 20, 99, 'auto')[:2]
    out['best_heldout'] = run(k, w, 20, 555, 'auto')[:2]
    set_w(swa/swa_n)
    out['swa_val'] = run(k, w, 20, 123, 'auto')[:2]
    out['swa_post'] = run(k, w, 20, 99, 'auto')[:2]
    out['swa_gen'] = run(k, w, 20, 7, 'auto')[:2]
    out['swa_heldout'] = run(k, w, 20, 555, 'auto')[:2]
    out['swa_sensory_off'] = run(k, w, 20, 99, 'auto', sensory=False)[:2]
    print(json.dumps(out), flush=True)
    with open(f'./phase0/results/stabilize_seed{KSEED}.json', 'w') as f:
        json.dump(out, f, indent=1)

if __name__ == '__main__':
    main()
