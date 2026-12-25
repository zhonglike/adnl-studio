import json,os,sys,time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,"..","phase0","python"))
from core import NativeBrain
from exp_round2_20261219 import run,GAIN
from adnl_phase0 import World
world=World(); brain=NativeBrain(seed=7); out={}
def stage(n,fn):
 out[n]=fn(); print(n,out[n],flush=True)
stage("pre777",lambda:run(brain,world,20,777,gain=GAIN*2.5,learn=False))
for i,a in enumerate([0.3,0.15,0.05,0.0]):
 stage(f"s3_{i}_a{a}",lambda a=a,i=i:run(brain,world,30,900+i,"guide",alpha=a,gain=GAIN*2.5,wide=True,teacher_mode="scaled",lr_teacher=0.05 if a>0 else 0.03,decay_t=0.0002))
for s in (777,888,999): stage(f"post{s}",lambda s=s:run(brain,world,20,s,gain=GAIN*2.5,learn=False))
stage("blind777",lambda:run(brain,world,20,777,gain=GAIN*2.5,learn=False,sensory=False))
json.dump(out,open(os.path.join(HERE,"ablation_s3only_20261219.json"),"w"),indent=1); print("DONE")
