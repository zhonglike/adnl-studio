#!/usr/bin/env python3
"""Phase 0 learning-signal enhancement prototype (v2).

Changes vs v0.1: DAgger-style blended guidance (autonomous torque mixed with
teacher correction, alpha annealed), eligibility traces, curriculum target
range, optional STDP input->hidden, three-factor reward gate option.
Teacher remains a logged developmental-scaffolding intervention; evaluation
is fully autonomous. Winning config gets ported back to the C++ kernel.
"""
import sys, math, json
sys.path.insert(0, './phase0/python')
import numpy as np, mujoco
from adnl_phase0 import World, encode, ik

class Net:
    def __init__(s, seed=0, plastic=True, lr=0.02, use_hidden=False, stdp=False, three_factor=False):
        rng = np.random.default_rng(seed)
        s.plastic, s.lr, s.use_hidden, s.stdp, s.three_factor = plastic, lr, use_hidden, stdp, three_factor
        s.W_im = rng.normal(0, 0.02, (64, 160))
        s.W_ih = rng.normal(0, 0.3, (256, 160)); s.b_h = rng.normal(0, 0.3, 256)
        s.W_hm = rng.normal(0, 0.02, (64, 256))
        s.reset_state()
    def reset_state(s):
        s.Vh = np.zeros(256); s.Vm = np.zeros(64); s.Ih = np.zeros(256); s.Im = np.zeros(64)
        s.ref_h = np.zeros(256, int); s.ref_m = np.zeros(64, int)
        s.rate_m = np.zeros(64); s.elig = np.zeros(160); s.elig_h = np.zeros(256)
        s.pre_trace = np.zeros(160); s.post_trace = np.zeros(256)
    def step(s, inp, teacher=None, reward=0.0):
        dt = 0.002; decay = math.exp(-dt/0.020); idecay = math.exp(-dt/0.006)
        sp_h = np.zeros(256)
        if s.use_hidden:
            s.Ih = s.Ih*idecay + (s.W_ih @ inp)*0.10 + s.b_h*0.02
            s.Vh = s.Vh*decay + s.Ih*0.12
            s.Vh[s.ref_h > 0] = 0; s.ref_h = np.maximum(s.ref_h-1, 0)
            sp = s.Vh >= 1; s.Vh[sp] = 0; s.ref_h[sp] = 2; sp_h = sp.astype(float)
        s.Im = s.Im*idecay + s.W_im @ inp + (s.W_hm @ sp_h)*0.15
        drive = 0.13 + (np.arange(64) % 16 - 7.5)*0.012
        s.Vm = s.Vm*decay + s.Im*0.40 + drive
        s.Vm[s.ref_m > 0] = 0; s.ref_m = np.maximum(s.ref_m-1, 0)
        sp_m = s.Vm >= 1; s.Vm[sp_m] = 0; s.ref_m[sp_m] = 2
        s.rate_m = s.rate_m*math.exp(-dt/0.050) + sp_m
        s.elig = s.elig*math.exp(-dt/0.080) + inp*(1-math.exp(-dt/0.080))  # normalized: steady state = inp
        s.elig_h = s.elig_h*math.exp(-dt/0.080) + sp_h*(1-math.exp(-dt/0.080))
        if s.plastic and teacher is not None:
            # Signed contrastive delta: desired signed activation per joint vs
            # actual signed rate difference (flexor-extensor), no baseline ambiguity.
            s_des = np.array([teacher[0]-teacher[1], teacher[2]-teacher[3]])/2.0
            rm = s.rate_m.reshape(4,16).mean(1)/5.0
            s_act = np.array([rm[0]-rm[1], rm[2]-rm[3]])
            err_s = s_des - s_act
            gate = np.clip(np.abs(s_des)/0.15, 0, 1)
            delta = np.repeat([err_s[0]*gate[0], -err_s[0]*gate[0], err_s[1]*gate[1], -err_s[1]*gate[1]], 16)
            if s.three_factor:
                delta = delta*(0.5 + reward)  # reward = error reduction sign-ish in [-.5,.5]
            s.W_im = np.clip(s.W_im + s.lr*np.outer(delta, s.elig) - 0.0002*s.W_im, -2, 2)
            if s.use_hidden:
                s.W_hm = np.clip(s.W_hm + s.lr*0.1*np.outer(delta, s.elig_h) - 0.0002*s.W_hm, -2, 2)
            if s.stdp and s.use_hidden:
                # STDP input->hidden: pre trace (rate code) x post spike, minus post trace x pre
                s.pre_trace = s.pre_trace*math.exp(-dt/0.020) + np.maximum(inp, 0)
                s.post_trace = s.post_trace*math.exp(-dt/0.020) + sp_h
                s.W_ih = np.clip(s.W_ih + 0.001*(np.outer(sp_h, s.pre_trace) - np.outer(s.post_trace, np.maximum(inp, 0))*0.5), -2, 2)
        return sp_m

def encode2(q, qvel, err, sensory=True):
    if not sensory:
        return np.zeros(160)
    vals = [err[0]/0.5, err[1]/0.5, q[0]/2.6, q[1]/2.6, np.clip(qvel[0]/3,-1,1), np.clip(qvel[1]/3,-1,1)]
    # 5 channels x32: err x/y, q1, q2 packed as before (128) + qvel pair averaged into 32
    base = encode(q, err, True)
    c = np.linspace(-1, 1, 32); out = np.zeros(160); out[:128] = base
    for i, v in enumerate(vals[4:]):
        pop = np.exp(-((c-v)**2)/(2*0.22**2))
        out[128+i*16:128+(i+1)*16] = (pop[::2]/pop[::2].sum() - 1/16)*8.0
    return out

def run(net, world, episodes, seed, mode, gain=1.0, alpha0=1.0, alpha1=0.0, curriculum=False, sensory=True, steps=700, damp=0.35):
    rng = np.random.default_rng(seed); finals = []; succ = 0
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        frac = ep/max(episodes-1, 1)
        if curriculum and mode == 'guide':
            ang = rng.uniform(-1.1, 1.1)*(0.3+0.7*frac); rad = rng.uniform(0.34, 0.34+0.16*frac)
        else:
            ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad*math.cos(ang), rad*math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        qdes = ik(target, world.data.qpos.copy()); rate = np.zeros(4)
        alpha = alpha0 + (alpha1-alpha0)*frac
        prev_err = np.linalg.norm(target - world.data.site_xpos[world.tip][:2])
        for t in range(steps):
            tip = world.data.site_xpos[world.tip][:2].copy(); err = target-tip
            teacher = None; guide = np.zeros(2)
            if mode == 'guide':
                guide = np.clip((qdes-world.data.qpos)*6.0 - world.data.qvel*0.55, -3, 3)
                s_ = guide/3.0
                teacher = np.clip([0.35+s_[0], 0.35-s_[0], 0.35+s_[1], 0.35-s_[1]], 0, 1)
            reward = float(np.clip((prev_err-np.linalg.norm(err))*50, -0.5, 0.5)); prev_err = np.linalg.norm(err)
            sp = net.step(encode2(world.data.qpos.copy(), world.data.qvel.copy(), err, sensory), teacher, reward)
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
        finals.append(f); succ += int(f < 0.08)
    return round(float(np.mean(finals)), 3), succ

def trial(label, **kw):
    w = World(); net = Net(seed=0, plastic=True, lr=kw.pop('lr', 0.02),
                           use_hidden=kw.pop('use_hidden', False), stdp=kw.pop('stdp', False),
                           three_factor=kw.pop('three_factor', False))
    gain = kw.pop('gain', 1.0); eps = kw.pop('eps', 200)
    pre = run(net, w, 20, 99, 'auto', gain=gain)
    net.reset_state()
    g = run(net, w, eps, 1, 'guide', gain=gain, **kw)
    net.reset_state(); post = run(net, w, 20, 99, 'auto', gain=gain)
    net.reset_state(); gen = run(net, w, 20, 7, 'auto', gain=gain)
    net.reset_state(); abl = run(net, w, 20, 99, 'auto', gain=gain, sensory=False)
    print(json.dumps(dict(label=label, pre=pre, guide=g, post=post, gen=gen, sensory_off=abl)), flush=True)
    return net


def sweep():
    import os
    lr=float(os.environ.get('LR',0.02)); gain=float(os.environ.get('GAIN',1.0))
    eps=int(os.environ.get('EPS',200)); a1=float(os.environ.get('A1',0.1))
    hid=os.environ.get('HID','0')=='1'
    trial(f'lr{lr} g{gain} eps{eps} a1{a1} hid{hid}', lr=lr, gain=gain, eps=eps, alpha0=1.0, alpha1=a1, use_hidden=hid, stdp=hid)


def formal():
    """Formal v0.2 run: periodic validation checkpoint selection + GPT controls."""
    import copy
    w = World(); net = Net(seed=0, plastic=True, lr=0.005)
    out = {}
    out['pre'] = run(net, w, 20, 99, 'auto', gain=1.0); net.reset_state()
    best = (9e9, None, -1)
    for chunk in range(12):  # 12 x 50 = 600 guide episodes max
        a0 = 1.0 - 0.9*(chunk*50)/400 if chunk < 8 else 0.1
        a1 = 1.0 - 0.9*((chunk+1)*50)/400 if chunk < 8 else 0.1
        run(net, w, 50, 1000+chunk, 'guide', gain=1.0, alpha0=max(a0,0.1), alpha1=max(a1,0.1))
        net.reset_state()
        val = run(net, w, 20, 123, 'auto', gain=1.0); net.reset_state()
        print(f'chunk {chunk} eps {(chunk+1)*50} val {val}', flush=True)
        if val[0] < best[0]:
            best = (val[0], copy.deepcopy(net.W_im), (chunk+1)*50)
    net.W_im = best[1]; net.reset_state()
    out['best_eps'] = best[2]; out['val_best'] = best[0]
    out['post'] = run(net, w, 20, 99, 'auto', gain=1.0); net.reset_state()
    out['gen'] = run(net, w, 20, 7, 'auto', gain=1.0); net.reset_state()
    out['sensory_off'] = run(net, w, 20, 99, 'auto', gain=1.0, sensory=False); net.reset_state()
    out['motor_off'] = run(net, w, 20, 99, 'auto', gain=0.0, damp=0.0); net.reset_state()
    # frozen control, same protocol length as best
    fnet = Net(seed=0, plastic=False)
    out['frozen_pre'] = run(fnet, w, 20, 99, 'auto', gain=1.0); fnet.reset_state()
    run(fnet, w, best[2], 1, 'guide', gain=1.0, alpha0=1.0, alpha1=0.1); fnet.reset_state()
    out['frozen_post'] = run(fnet, w, 20, 99, 'auto', gain=1.0)
    print(json.dumps(out), flush=True)
    with open('./phase0/results/enhance_v2_formal.json','w') as f:
        json.dump(out, f, indent=1)

if __name__ == '__main__':
    which = sys.argv[1]
    if which=='sweep': sweep(); sys.exit()
    if which=='formal': formal(); sys.exit()
    if which == 'a':  # DAgger blend only
        trial('dagger', lr=0.02, gain=1.0, eps=200, alpha0=1.0, alpha1=0.1)
    elif which == 'b':  # + curriculum
        trial('dagger+curr', lr=0.02, gain=1.0, eps=200, alpha0=1.0, alpha1=0.1, curriculum=True)
    elif which == 'c':  # + hidden/STDP
        trial('dagger+curr+stdp', lr=0.02, gain=1.0, eps=200, alpha0=1.0, alpha1=0.1, curriculum=True, use_hidden=True, stdp=True)
    elif which == 'd':  # + three-factor
        trial('dagger+curr+3f', lr=0.02, gain=1.0, eps=200, alpha0=1.0, alpha1=0.1, curriculum=True, three_factor=True)
    elif which == 'e':  # higher lr
        trial('dagger+curr lr.05', lr=0.05, gain=1.0, eps=200, alpha0=1.0, alpha1=0.1, curriculum=True)
    elif which == 'f':  # frozen control same protocol
        w = World(); net = Net(seed=0, plastic=False)
        print('frozen pre', run(net, w, 20, 99, 'auto', gain=1.0),
              'guide', run(net, w, 200, 1, 'guide', gain=1.0, alpha0=1.0, alpha1=0.1, curriculum=True))
        net.reset_state(); print('frozen post', run(net, w, 20, 99, 'auto', gain=1.0))

