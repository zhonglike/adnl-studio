#!/usr/bin/env python3
"""Phase 0 v0.2 formal run on the C++ kernel (ported enhance_v2 config).

160-input encoding (incl. proprioceptive velocity), DAgger blended guidance
alpha 1->0.1, lr decay, validation checkpoint selection (seed 123),
five controls, determinism + checkpoint-continuation checks.
"""
import sys, math, json, hashlib, os
sys.path.insert(0, './phase0/python')
import numpy as np, mujoco, ctypes
from adnl_phase0 import World, encode, ik, Kernel
from enhance_v2 import encode2

# expose lr setter
_orig_init = Kernel.__init__
def _init(self, seed=0, plastic=True, lr=0.005):
    _orig_init(self, seed, plastic, lr)
    self.lib.adnl_set_lr.argtypes = [ctypes.c_void_p, ctypes.c_double]
Kernel.__init__ = _init
Kernel.set_lr = lambda self, lr: self.lib.adnl_set_lr(self.h, lr)

def run(kernel, world, episodes, seed, mode, gain=1.0, alpha0=1.0, alpha1=0.1, sensory=True, damp=0.35, steps=700):
    rng = np.random.default_rng(seed); finals = []; succ = 0
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad*math.cos(ang), rad*math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        qdes = ik(target, world.data.qpos.copy()); rate = np.zeros(4)
        alpha = alpha0 + (alpha1-alpha0)*(ep/max(episodes-1, 1))
        for t in range(steps):
            err = target - world.data.site_xpos[world.tip][:2]
            teacher = None; guide = np.zeros(2)
            if mode == 'guide':
                guide = np.clip((qdes-world.data.qpos)*6.0 - world.data.qvel*0.55, -3, 3)
                s = guide/3.0
                teacher = np.clip([0.35+s[0], 0.35-s[0], 0.35+s[1], 0.35-s[1]], 0, 1)
            sp = kernel.step(encode2(world.data.qpos.copy(), world.data.qvel.copy(), err, sensory), teacher)
            for g in range(4):
                rate[g] = rate[g]*0.94 + sp[g*16:(g+1)*16].mean()*0.06*22
            torque = np.array([rate[0]-rate[1], rate[2]-rate[3]])*gain - world.data.qvel*damp
            if mode == 'guide':
                torque = alpha*guide + (1-alpha)*torque
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
            if mode == 'guide' and t > 150 and np.linalg.norm(err) < 0.03:
                break
        f = float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target))
        finals.append(round(f, 4)); succ += int(f < 0.08)
    return round(float(np.mean(finals)), 3), succ, finals

def main():
    w = World(); out = {}
    import os as _os; KSEED=int(_os.environ.get('KSEED',0)); k = Kernel(seed=KSEED, plastic=True, lr=0.005)
    out['pre'] = run(k, w, 20, 99, 'auto')[:2]
    best = (9e9, None, -1); curve = []
    ck = f'/tmp/adnl_best_ck_{KSEED}.bin'
    for chunk in range(8):
        frac = chunk/8
        k.set_lr(0.005*(0.3+0.7*(1-frac)))  # lr decay for stabilization
        a0 = max(1.0-0.9*(chunk*50)/400, 0.1); a1 = max(1.0-0.9*((chunk+1)*50)/400, 0.1)
        run(k, w, 50, 1000+chunk, 'guide', alpha0=a0, alpha1=a1)
        val = run(k, w, 20, 123, 'auto')[:2]; curve.append(val)
        print(f'chunk {chunk} eps {(chunk+1)*50} val {val}', flush=True)
        if val[0] < best[0]:
            k.save(ck); best = (val[0], ck, (chunk+1)*50)
    out['val_curve'] = curve; out['best_eps'] = best[2]; out['val_best'] = best[0]
    k.load(ck)
    out['post'] = run(k, w, 20, 99, 'auto')[:2]
    out['gen'] = run(k, w, 20, 7, 'auto')[:2]
    out['heldout'] = run(k, w, 20, 555, 'auto')[:2]  # never used for selection
    out['sensory_off'] = run(k, w, 20, 99, 'auto', sensory=False)[:2]
    out['motor_off'] = run(k, w, 20, 99, 'auto', gain=0.0, damp=0.0)[:2]
    # determinism: reload best, rerun post, compare finals bitwise
    k.load(ck); again = run(k, w, 20, 99, 'auto')
    k.load(ck); again2 = run(k, w, 20, 99, 'auto')
    out['determinism'] = (again[2] == again2[2])
    out['checkpoint_sha256'] = hashlib.sha256(open(ck,'rb').read()).hexdigest()[:16]
    os.system(f'cp {ck} ./phase0/results/checkpoint_v2.bin')
    # frozen control
    fk = Kernel(seed=KSEED, plastic=False, lr=0.005)
    out['frozen_pre'] = run(fk, w, 20, 99, 'auto')[:2]
    run(fk, w, best[2], 1, 'guide', alpha0=1.0, alpha1=0.1)
    out['frozen_post'] = run(fk, w, 20, 99, 'auto')[:2]
    print(json.dumps(out), flush=True)
    with open(f'./phase0/results/formal_v2_cpp_seed{KSEED}.json', 'w') as f:
        json.dump(out, f, indent=1)

if __name__ == '__main__':
    main()
