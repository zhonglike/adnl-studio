#!/usr/bin/env python3
"""Developmental curriculum (owner 2026-12-19, docs/native-model-v1.md S12):
fresh native individual seed7, 100k neurons, no external base.
S1 babbling (no teacher, proprioceptive novelty) -> replay ->
S2 curiosity reaching attempts (no teacher torque) -> replay ->
S3 imitation (teacher demonstration only, alpha fade) -> replay -> eval.
Gain x2.5 (validated new seeds), damp 0.35, selflearn low-lr form."""
import json, math, os, sys, time
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,"..","phase0","python"))
from core import NativeBrain
from memory import EpisodicMemory, Consolidation
from exp_round2_20261219 import run, GAIN, STEPS, EVERY
import mujoco
from adnl_phase0 import World

GAIN_X=2.5

def babble(brain,world,episodes,seed,mem,noise_std=1.2,curiosity=False):
    rng=np.random.default_rng(seed); finals=[]; mins=[]
    cover=set(); group_rates=[]; hid=[]
    for ep in range(episodes):
        mujoco.mj_resetData(world.model,world.data)
        ang,rad=rng.uniform(-1.1,1.1),rng.uniform(0.34,0.5)
        target=np.array([rad*math.cos(ang),rad*math.sin(ang)])
        world.model.body_pos[world.target_body]=[target[0],target[1],0.05]
        world.data.qpos[:]=[rng.uniform(-0.3,0.3),rng.uniform(-0.3,0.3)]
        mujoco.mj_forward(world.model,world.data); brain.reset_state()
        prev=float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target)); dmin=prev
        torque=np.zeros(2); noise=np.zeros(2); visited=set(); rew_ema=0.0
        ns=noise_std*(0.5 if curiosity else 1.0)
        for t in range(STEPS):
            if t%EVERY==0:
                tip=world.data.site_xpos[world.tip][:2].copy(); err=target-tip
                q,qv=world.data.qpos.copy(),world.data.qvel.copy()
                vals=[err[0]/0.5,err[1]/0.5,q[0]/2.6,q[1]/2.6,qv[0]/3,qv[1]/3,target[0]/0.6,target[1]/0.6]
                if not curiosity: vals[0]=vals[1]=vals[6]=vals[7]=0.0  # no visual target in S1
                info=brain.step(brain.encode(vals)); hid.append(info["hid_rate"])
                group_rates.append(brain.motor_rate.copy())
                noise=0.92*noise+rng.normal(0,ns,2)*0.4
                torque=brain.torque(gain=GAIN*GAIN_X)-qv*0.35+noise
                cover.add((int(np.clip((q[0]+1.5)/3*8,0,7)),int(np.clip((q[1]+1.5)/3*8,0,7))))
                dist=float(np.linalg.norm(err))
                if curiosity:
                    cell=(int(np.clip((tip[0]+0.6)/1.2*10,0,9)),int(np.clip((tip[1]+0.6)/1.2*10,0,9)))
                    nov=0.5 if cell not in visited else 0.0; visited.add(cell)
                    reward=float(np.clip((prev-dist)*20,-1,1))*0.5+nov
                else:
                    reward=float(np.clip(np.abs(qv).mean(),0,1))-0.3
                prev=dist; rew_ema=0.98*rew_ema+0.02*reward
                if (t//EVERY)%5==0:
                    brain.learn_reward(reward-rew_ema,lr=0.001 if not curiosity else 0.0015,decay=0.0001)
            world.data.ctrl[:]=np.clip(torque,-3,3); mujoco.mj_step(world.model,world.data)
            if t%20==0: dmin=min(dmin,float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target)))
        final=float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target))
        finals.append(final); mins.append(dmin)
        mem.add(brain.tick,np.array(vals,np.float32),brain.motor_rate.copy(),
                float(np.clip((0.304-final)*3,-1,1)),context_id=f"ep{ep}",source="experience")
    gr=np.array(group_rates)
    return {"mean_final":round(float(np.mean(finals)),4),"mean_min_dist":round(float(np.mean(mins)),4),
            "succ":int(sum(f<0.08 for f in finals)),"n":episodes,
            "joint_coverage_cells_of_64":len(cover),
            "motor_group_rate_std_across_groups":round(float(gr.mean(axis=0).std()),4),
            "motor_group_rate_mean":[round(float(x),3) for x in gr.mean(axis=0)],
            "hid_rate":round(float(np.mean(hid)),4)}

def replay(brain,mem,seed):
    cons=Consolidation(mem,seed=seed); batch=cons.consolidate(batch_size=32)
    pats=[brain.encode(v) for v in batch["sensory"]]
    return brain.replay_consolidate(pats,batch["motor"],batch["rewards"],lr=0.005)

def main():
    world=World(); t0=time.time(); out={"curriculum":"S12 developmental","seed":7,
        "origin":"native from scratch, no external base","neurons":100000,"gain_x":GAIN_X}
    brain=NativeBrain(seed=7); mem=EpisodicMemory(capacity=2000,sensory_dim=8,motor_dim=4,eviction="salience")
    def stage(name,fn):
        out[name]=fn(); out["wall_s"]=round(time.time()-t0,1)
        print(name,{k:v for k,v in out[name].items() if k!="finals"} if isinstance(out[name],dict) else out[name],
              "wall",out["wall_s"],flush=True)
        json.dump(out,open(os.path.join(HERE,"dev_curriculum_20261219.json"),"w"),indent=1)
    stage("pre777",lambda:run(brain,world,20,777,gain=GAIN*GAIN_X,learn=False))
    stage("s1_babble60",lambda:babble(brain,world,60,700,mem))
    out["s1_replay_n"]=replay(brain,mem,1)
    stage("post_s1_777",lambda:run(brain,world,20,777,gain=GAIN*GAIN_X,learn=False))
    stage("s2_curiosity60",lambda:babble(brain,world,60,800,mem,curiosity=True))
    out["s2_replay_n"]=replay(brain,mem,2)
    stage("post_s2_777",lambda:run(brain,world,20,777,gain=GAIN*GAIN_X,learn=False))
    stage("post_s2_blind777",lambda:run(brain,world,20,777,gain=GAIN*GAIN_X,learn=False,sensory=False))
    for i,a in enumerate([0.3,0.15,0.05,0.0]):
        stage(f"s3_imitation{i}_a{a}",lambda a=a,i=i:run(brain,world,30,900+i,"guide",alpha=a,
              gain=GAIN*GAIN_X,wide=True,teacher_mode="scaled",
              lr_teacher=0.05 if a>0 else 0.03,decay_t=0.0002))
    out["s3_replay_n"]=replay(brain,mem,3)
    for s in (777,888,999):
        stage(f"post_s3_{s}",lambda s=s:run(brain,world,20,s,gain=GAIN*GAIN_X,learn=False))
    stage("post_s3_blind777",lambda:run(brain,world,20,777,gain=GAIN*GAIN_X,learn=False,sensory=False))
    stage("post_s3_still777",lambda:run(brain,world,20,777,gain=0.0,learn=False))
    p=os.path.join(HERE,"checkpoint_dev_20261219.npz"); brain.save_full(p)
    out["checkpoint"]="checkpoint_dev_20261219.npz"; out["checkpoint_mb"]=round(os.path.getsize(p)/1e6,1)
    out["gates"]={
      "s1_coverage_cells":out["s1_babble60"]["joint_coverage_cells_of_64"],
      "s2_min_vs_s1_min":[out["s2_curiosity60"]["mean_min_dist"],out["s1_babble60"]["mean_min_dist"]],
      "s3_mean_777_888_999":[out[f"post_s3_{s}"]["mean"] for s in (777,888,999)],
      "s3_succ_total":sum(out[f"post_s3_{s}"]["succ"] for s in (777,888,999)),
      "blind_vs_sighted_777":[out["post_s3_blind777"]["mean"],out["post_s3_777"]["mean"]],
      "still_777":out["post_s3_still777"]["mean"]}
    out["wall_s"]=round(time.time()-t0,1)
    json.dump(out,open(os.path.join(HERE,"dev_curriculum_20261219.json"),"w"),indent=1)
    print("DONE",out["gates"],out["wall_s"],flush=True)

if __name__=="__main__": main()
