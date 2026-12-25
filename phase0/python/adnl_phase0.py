#!/usr/bin/env python3
"""ADNL Phase 0: headless minimal sensorimotor closed loop.

MuJoCo two-joint planar arm + proprioceptive/visual-error population encoding
+ C++ LIF kernel (teacher-guided delta-Hebbian plasticity) + reaching task
+ checkpoint / replay / metrics. Teacher guidance is an explicit, logged
developmental-scaffolding intervention; autonomous evaluation runs with the
teacher off. See ../../docs/07-roadmap.md Phase 0 and 09 validation gates.
"""
import argparse, ctypes, hashlib, json, math, os, sys, time
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "..", "build", "libadnl_neural.so")

XML = """
<mujoco model="adnl_arm">
 <compiler angle="radian"/>
 <option gravity="0 0 0" timestep="0.002"/>
 <worldbody>
  <geom name="floor" type="plane" size="1 1 0.1" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0"/>
  <body name="upper" pos="0 0 0.05">
    <joint name="shoulder" type="hinge" axis="0 0 1" range="-2.6 2.6" damping="0.08"/>
    <geom name="upper_geom" type="capsule" fromto="0 0 0 0.3 0 0" size="0.025" mass="0.5"/>
    <body name="fore" pos="0.3 0 0">
      <joint name="elbow" type="hinge" axis="0 0 1" range="-2.6 2.6" damping="0.05"/>
      <geom name="fore_geom" type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.3"/>
      <site name="tip" pos="0.3 0 0" size="0.02"/>
    </body>
  </body>
  <body name="target" pos="0.35 0.25 0.05">
    <geom name="target_geom" type="sphere" size="0.035" rgba="1 0.2 0.2 1" contype="0" conaffinity="0"/>
  </body>
 </worldbody>
 <actuator>
  <motor name="m_shoulder" joint="shoulder" gear="1" ctrlrange="-3 3"/>
  <motor name="m_elbow" joint="elbow" gear="1" ctrlrange="-3 3"/>
 </actuator>
</mujoco>
"""

class Kernel:
    def __init__(self, seed=0, plastic=True, lr=0.02):
        self.lib = ctypes.CDLL(os.path.abspath(LIB))
        lib = self.lib
        lib.adnl_create.restype = ctypes.c_void_p
        lib.adnl_create.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_double]
        lib.adnl_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                  ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)]
        lib.adnl_spikes.restype = ctypes.c_uint64
        lib.adnl_weight_norm.restype = ctypes.c_double
        self.h = lib.adnl_create(seed, 1 if plastic else 0, lr)
        self.out = np.zeros(64, dtype=np.uint8)
    def step(self, inp, teacher=None):
        inp32 = np.ascontiguousarray(inp, dtype=np.float32)
        tptr = None
        if teacher is not None:
            t32 = np.ascontiguousarray(teacher, dtype=np.float32)
            tptr = t32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.lib.adnl_step(self.h, inp32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                           tptr, self.out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        return self.out.copy()
    def save(self, path): return self.lib.adnl_save(self.h, path.encode())
    def load(self, path): return self.lib.adnl_load(self.h, path.encode())
    @property
    def spikes(self): return int(self.lib.adnl_spikes(self.h))
    @property
    def weight_norm(self): return float(self.lib.adnl_weight_norm(self.h))
    def __del__(self):
        if getattr(self, "h", None): self.lib.adnl_destroy(self.h)

def encode(q, err, sensory=True):
    """Population encoding: visual error (ex,ey) + proprioception (q1,q2)."""
    if not sensory:
        return np.zeros(128)
    vals = [err[0]/0.5, err[1]/0.5, q[0]/2.6, q[1]/2.6]
    out = np.zeros(128); c = np.linspace(-1, 1, 32)
    for i, v in enumerate(vals):
        pop = np.exp(-((c-v)**2)/(2*0.22**2))
        out[i*32:(i+1)*32] = (pop/pop.sum() - 1/32)*8.0  # zero-sum population code
    return out

def ik(target, q):
    l1 = l2 = 0.3; x, y = target
    d2 = min(x*x+y*y, (l1+l2)**2*0.999)
    c2 = float(np.clip((d2-l1*l1-l2*l2)/(2*l1*l2), -1, 1))
    sols = []
    for sgn in (1, -1):
        q2 = sgn*math.acos(c2)
        q1 = math.atan2(y, x) - math.atan2(l2*math.sin(q2), l1+l2*math.cos(q2))
        sols.append(np.array([q1, q2]))
    return min(sols, key=lambda s: np.linalg.norm(s-q))

class World:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.tip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip")
        self.target_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")

def run_episodes(kernel, world, episodes, seed, mode, gain=0.5, sensory=True, steps=700):
    """mode: 'guide' (teacher on, logged intervention) or 'auto' (autonomous)."""
    rng = np.random.default_rng(seed)
    finals, successes = [], 0
    for _ in range(episodes):
        mujoco.mj_resetData(world.model, world.data)
        ang, rad = rng.uniform(-1.1, 1.1), rng.uniform(0.34, 0.5)
        target = np.array([rad*math.cos(ang), rad*math.sin(ang)])
        world.model.body_pos[world.target_body] = [target[0], target[1], 0.05]
        world.data.qpos[:] = [rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)]
        mujoco.mj_forward(world.model, world.data)
        qdes = ik(target, world.data.qpos.copy())
        rate = np.zeros(4)
        for _t in range(steps):
            tip = world.data.site_xpos[world.tip][:2].copy()
            err = target - tip
            teacher, guide = None, np.zeros(2)
            if mode == "guide":
                guide = np.clip((qdes-world.data.qpos)*6.0 - world.data.qvel*0.55, -3, 3)
                s = guide/3.0  # signed torque; target activation = baseline +- s
                teacher = np.clip([0.35+s[0], 0.35-s[0], 0.35+s[1], 0.35-s[1]], 0, 1)
            sp = kernel.step(encode(world.data.qpos.copy(), err, sensory), teacher)
            for g in range(4):
                rate[g] = rate[g]*0.94 + sp[g*16:(g+1)*16].mean()*0.06*22
            torque = np.array([rate[0]-rate[1], rate[2]-rate[3]])*gain - world.data.qvel*0.35  # spinal reflex damping
            if mode == "guide":
                torque = guide
            world.data.ctrl[:] = np.clip(torque, -3, 3)
            mujoco.mj_step(world.model, world.data)
        final = float(np.linalg.norm(world.data.site_xpos[world.tip][:2]-target))
        finals.append(final); successes += int(final < 0.08)
    return {"mean_final_dist_m": float(np.mean(finals)), "successes": successes,
            "episodes": episodes, "finals": [round(f, 4) for f in finals]}

def experiment(cfg):
    world = World()
    results = {}
    for label, plastic in [("plastic", True), ("frozen_control", False)]:
        k = Kernel(seed=cfg["seed"], plastic=plastic, lr=cfg["lr"])
        t0 = time.time()
        pre = run_episodes(k, world, cfg["eval_episodes"], cfg["eval_seed"], "auto", cfg["gain"])
        guide = run_episodes(k, world, cfg["guide_episodes"], cfg["train_seed"], "guide", cfg["gain"])
        post = run_episodes(k, world, cfg["eval_episodes"], cfg["eval_seed"], "auto", cfg["gain"])
        blind = run_episodes(k, world, cfg["eval_episodes"], cfg["eval_seed"], "auto",
                             cfg["gain"], sensory=False)
        results[label] = {"pre": pre, "guide": guide, "post": post,
                          "post_sensory_disconnected": blind,
                          "spikes": k.spikes, "weight_norm": k.weight_norm,
                          "wall_s": round(time.time()-t0, 2)}
        if label == "plastic" and cfg.get("checkpoint"):
            os.makedirs(os.path.dirname(cfg["checkpoint"]), exist_ok=True)
            rc = k.save(cfg["checkpoint"])
            results[label]["checkpoint_rc"] = rc
            results[label]["checkpoint_sha256"] = hashlib.sha256(
                open(cfg["checkpoint"], "rb").read()).hexdigest()
    return results

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "..", "experiments", "reach.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    res = experiment(cfg)
    out = {"config": cfg, "results": res,
           "mujoco_version": mujoco.__version__, "numpy_version": np.__version__}
    text = json.dumps(out, indent=2, ensure_ascii=False)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        open(a.out, "w").write(text)
    for label, r in res.items():
        print(f"{label}: pre={r['pre']['mean_final_dist_m']:.3f}m/{r['pre']['successes']} "
              f"guide={r['guide']['mean_final_dist_m']:.3f}m/{r['guide']['successes']} "
              f"post={r['post']['mean_final_dist_m']:.3f}m/{r['post']['successes']} "
              f"blind={r['post_sensory_disconnected']['mean_final_dist_m']:.3f}m "
              f"spikes={r['spikes']} wall={r['wall_s']}s")
    if a.out: print("wrote", a.out)
