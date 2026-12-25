#!/usr/bin/env python3
"""Round2 (2026-12-19 evening): gain validation on NEW seeds, selflearn
degradation fix arms, extra-guide arms. Each arm forks fresh from
checkpoint_fixed_20261219.npz (110k, post-growth). Eval targets seed-fixed;
encode RNG differs by consumption - noted. Writes JSON per invocation."""
import json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase0", "python"))
from core import NativeBrain
import mujoco
from adnl_phase0 import World, ik

STEPS, EVERY, GAIN = 700, 4, 3.0
CKPT = os.path.join(HERE, "checkpoint_fixed_20261219.npz")

def run(brain, world, episodes, seed, mode="auto", alpha=0.0, gain=GAIN,
        learn=True, sensory=True, wide=False, lr_teacher=0.03, decay_t=0.001,
        teacher_mode="old", lr_reward=0.006, decay_r=0.001, reward_base=False,
        learn_every=5, damp=0.35):
    rng = np.random.default_rng(seed)
    finals, mins, succ = [], [], 0
    hid = []
    rew_ema = 0.0
    for ep in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        if wide:
            ang, rad = rng.uniform(-1.35, 1.35), rng.uniform(0.22, 0.56)
        else:
            ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad*math.cos(ang), rad*math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3,0.3), rng.uniform(-0.3,0.3)]
        mujoco.mj_forward(world.model, world.data)
        qdes = ik(target, world.data.qpos.copy())
        brain.reset_state()
        prev = float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target))
        dmin = prev; torque = np.zeros(2)
        for t in range(STEPS):
            if t % EVERY == 0:
                tip = world.data.site_xpos[world.tip][:2].copy()
                err = target - tip; q, qv = world.data.qpos.copy(), world.data.qvel.copy()
                vals = [err[0]/0.5, err[1]/0.5, q[0]/2.6, q[1]/2.6, qv[0]/3, qv[1]/3,
                        target[0]/0.6, target[1]/0.6]
                guide = np.clip((qdes-q)*6.0 - qv*0.55, -3, 3)
                sens = brain.encode(vals) if sensory else np.zeros(brain.n_sens, np.float32)
                info = brain.step(sens, mod_drive=0.25 if mode=="guide" else 0.0)
                hid.append(info["hid_rate"])
                own = brain.torque(gain=gain) - qv*damp
                tick = t//EVERY
                if mode == "guide":
                    torque = alpha*guide + (1-alpha)*own
                    if learn and brain.plastic and tick % learn_every == 0:
                        # old: s=guide/3 (diff=2guide/3); scaled: diff=guide/gain
                        s = guide/3.0 if teacher_mode=="old" else guide/(2*gain)
                        teacher = np.clip([0.35+s[0],0.35-s[0],0.35+s[1],0.35-s[1]],0,1)
                        brain.learn_teacher(teacher, lr=lr_teacher, decay=decay_t)
                elif mode == "selflearn":
                    torque = own
                    dist = float(np.linalg.norm(err))
                    reward = float(np.clip((prev-dist)*40,-1,1)); prev = dist
                    if reward_base:
                        rew_ema = 0.98*rew_ema + 0.02*reward
                        reward = reward - rew_ema
                    if learn and brain.plastic and tick % learn_every == 0:
                        brain.learn_reward(reward, lr=lr_reward, decay=decay_r)
                else:
                    torque = own
            world.data.ctrl[:] = np.clip(torque,-3,3)
            mujoco.mj_step(world.model, world.data)
            if t % 20 == 0:
                dmin = min(dmin, float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target)))
        final = float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target))
        finals.append(final); mins.append(dmin); succ += int(final<0.08)
    f = np.array(finals)
    return {"mean": round(float(f.mean()),4), "median": round(float(np.median(f)),4),
            "succ": succ, "n": episodes, "succ_rate": round(succ/episodes,3),
            "mean_min_dist": round(float(np.mean(mins)),4),
            "frac_final_lt_015": round(float((f<0.15).mean()),3),
            "hid_rate": round(float(np.mean(hid)),4),
            "finals": [round(float(x),3) for x in finals]}

def fresh():
    return NativeBrain.load_full(CKPT)

def main():
    task = sys.argv[1]; world = World(); t0=time.time(); out={"task":task}
    def stage(name, fn):
        out[name]=fn(); out["wall_s"]=round(time.time()-t0,1)
        print(name, {k:v for k,v in out[name].items() if k!="finals"}, "wall", out["wall_s"], flush=True)
    if task == "gain":
        for seed in (777, 888):
            for gx in (1.0, 1.6, 2.0, 2.5):
                b=fresh(); stage(f"s{seed}_gain{gx}", lambda b=b,seed=seed,gx=gx:
                    run(b,world,20,seed,gain=GAIN*gx,learn=False)); del b
        b=fresh(); stage("s777_still_gain0", lambda: run(b,world,20,777,gain=0.0,learn=False)); del b
        b=fresh(); stage("s777_blind_gain2", lambda: run(b,world,20,777,gain=GAIN*2,learn=False,sensory=False)); del b
        b=fresh(); stage("s999_diag_gain2", lambda: run(b,world,20,999,gain=GAIN*2,learn=False)); del b
    elif task == "damp":
        for seed in (777,888):
            for dp in (0.35,0.7,1.0,1.4):
                b=fresh(); stage(f"s{seed}_damp{dp}", lambda b=b,seed=seed,dp=dp:
                    run(b,world,20,seed,gain=GAIN*2.5,learn=False,damp=dp)); del b
    elif task.startswith("arm_"):
        gain = GAIN*float(os.environ.get("GAIN_X","2.0"))
        b=fresh()
        stage("pre777", lambda: run(b,world,20,777,gain=gain,learn=False))
        if task=="arm_guide_std":
            for i,a in enumerate([0.4,0.2,0.1,0.05]):
                stage(f"guide{i}_a{a}", lambda a=a,i=i: run(b,world,30,300+i,"guide",alpha=a,gain=gain))
        elif task=="arm_guide_wide":
            for i,a in enumerate([0.4,0.2,0.1,0.05]):
                stage(f"guide{i}_a{a}", lambda a=a,i=i: run(b,world,30,300+i,"guide",alpha=a,gain=gain,wide=True))
        elif task=="arm_guide_scaled":
            for i,a in enumerate([0.4,0.2,0.1,0.05]):
                stage(f"guide{i}_a{a}", lambda a=a,i=i: run(b,world,30,300+i,"guide",alpha=a,gain=gain,
                      teacher_mode="scaled",lr_teacher=0.05,decay_t=0.0002))
        elif task=="arm_guide_long":
            for i,a in enumerate([0.3,0.15,0.05,0.0]):
                stage(f"guide{i}_a{a}", lambda a=a,i=i: run(b,world,60,300+i,"guide",alpha=a,gain=gain,
                      wide=True,lr_teacher=0.02,decay_t=0.0002))
        elif task=="arm_self_old":
            stage("self40", lambda: run(b,world,40,200,"selflearn",gain=gain))
        elif task=="arm_self_low":
            stage("self40", lambda: run(b,world,40,200,"selflearn",gain=gain,
                  lr_reward=0.001,decay_r=0.0001,reward_base=True))
        elif task=="arm_self_low_replay":
            # interleaved: 4x10 selflearn low + guide-replay 10 alpha0.3 (consolidation proxy, logged)
            for i in range(4):
                stage(f"self{i}", lambda i=i: run(b,world,10,200+i,"selflearn",gain=gain,
                      lr_reward=0.001,decay_r=0.0001,reward_base=True))
                stage(f"replay{i}", lambda i=i: run(b,world,10,400+i,"guide",alpha=0.3,gain=gain))
        elif task=="arm_mainline":
            for i,a in enumerate([0.3,0.15,0.05,0.0]):
                stage(f"guide{i}_a{a}", lambda a=a,i=i: run(b,world,60,500+i,"guide",alpha=a,gain=gain,
                      wide=True,teacher_mode="scaled",lr_teacher=0.05 if a>0 else 0.03,decay_t=0.0002))
            stage("self_low40", lambda: run(b,world,40,600,"selflearn",gain=gain,
                  lr_reward=0.001,decay_r=0.0001,reward_base=True))
        elif task=="arm_frozen":
            stage("auto40_nolearn", lambda: run(b,world,40,200,"auto",gain=gain,learn=False))
        stage("post777", lambda: run(b,world,20,777,gain=gain,learn=False))
        stage("post888", lambda: run(b,world,20,888,gain=gain,learn=False))
        stage("post999", lambda: run(b,world,20,999,gain=gain,learn=False))
        stage("post777_blind", lambda: run(b,world,20,777,gain=gain,learn=False,sensory=False))
        stage("post777_still", lambda: run(b,world,20,777,gain=0.0,learn=False))
        if os.environ.get("SAVE"):
            p=os.path.join(HERE, os.environ["SAVE"]); b.save_full(p)
            out["saved"]=os.environ["SAVE"]; out["saved_mb"]=round(os.path.getsize(p)/1e6,1)
    out["wall_s"]=round(time.time()-t0,1)
    fn=os.path.join(HERE, f"round2_{task}.json")
    json.dump(out, open(fn,"w"), indent=1)
    print("WROTE", fn, out["wall_s"])

if __name__=="__main__":
    main()
