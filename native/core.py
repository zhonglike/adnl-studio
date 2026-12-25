#!/usr/bin/env python3
"""ADNL native individual model v1 core — 100k-neuron sparse LIF SNN, from scratch.

Scale (owner-fixed): sensory 20k / hidden-memory 60k / motor 10k / modulation 10k
= 100,000 neurons, ~9.6M sparse synapses. No external base model, no pretrained
weights: connectivity is seeded-random, all capability comes from developmental
teacher guidance (logged scaffolding, faded) + online reward-modulated learning
+ episodic consolidation replay. CPU numpy/scipy CSR; speed vs realtime is
measured and reported by the training script, never assumed realtime.

Plasticity:
  - sensory->hidden: Hebbian (post rate x pre trace), homeostatic decay
  - hidden->motor: teacher delta-Hebbian with eligibility traces (development)
  - hidden->motor: reward three-factor (autonomous self-learning)
  - recurrent / modulation projections: fixed in v1 (stability), documented.
Only plastic matrices are checkpointed (seed regenerates fixed connectivity).
"""
import numpy as np
from scipy import sparse

N_SENS, N_HID, N_MOTOR, N_MOD = 20000, 60000, 10000, 10000
N_TOTAL = N_SENS + N_HID + N_MOTOR + N_MOD
FANOUT = {  # per presynaptic neuron
    "sens_hid": 50,    # 1.0M
    "hid_hid": 100,    # 6.0M
    "hid_motor": 25,   # 1.5M
    "mod_hid": 50,     # 0.5M
    "hid_mod": 10,     # 0.6M
}  # total 9.6M synapses


def _sparse(rng, n_post, n_pre, fanout, w_scale, exc_frac=0.8):
    """CSR (post x pre), each pre connects to `fanout` random posts."""
    post = rng.integers(0, n_post, size=n_pre * fanout, dtype=np.int32)
    pre = np.repeat(np.arange(n_pre, dtype=np.int32), fanout)
    # centred sign: E[sign]=0 (0.8*0.5 + 0.2*(-2.0)=0). The uncentred
    # +1/-1.5 form has mean +0.5 and drove hidden saturation (2026-12-19 diag).
    sign = np.where(rng.random(n_pre * fanout) < exc_frac, 0.5, -2.0).astype(np.float32)
    w = (rng.random(n_pre * fanout, dtype=np.float32) * w_scale * sign).astype(np.float32)
    m = sparse.csr_matrix((w, (post, pre)), shape=(n_post, n_pre))
    m.sum_duplicates()
    return m


def _sparse_nnz(rng, n_post, n_pre, nnz, w_scale, exc_frac=0.8):
    post = rng.integers(0, n_post, size=nnz, dtype=np.int32)
    pre = rng.integers(0, n_pre, size=nnz, dtype=np.int32)
    sign = np.where(rng.random(nnz) < exc_frac, 0.5, -2.0).astype(np.float32)  # centred, E=0
    w = (rng.random(nnz, dtype=np.float32) * w_scale * sign).astype(np.float32)
    m = sparse.csr_matrix((w, (post, pre)), shape=(n_post, n_pre)); m.sum_duplicates(); return m


class NativeBrain:
    def __init__(self, seed=0, plastic=True):
        self.seed = seed
        self.plastic = plastic
        self.n_sens, self.n_hid, self.n_motor, self.n_mod = N_SENS, N_HID, N_MOTOR, N_MOD
        self.growth_history = []
        rng = np.random.default_rng(seed)
        self.W_sh = _sparse(rng, N_HID, N_SENS, FANOUT["sens_hid"], 0.24)
        self.W_hh = _sparse(rng, N_HID, N_HID, FANOUT["hid_hid"], 0.06)
        self.W_mh = _sparse(rng, N_MOTOR, N_HID, FANOUT["hid_motor"], 0.05)
        self.W_hmod = _sparse(rng, N_HID, N_MOD, FANOUT["mod_hid"], 0.03)
        self.W_modh = _sparse(rng, N_MOD, N_HID, FANOUT["hid_mod"], 0.05)
        self.n_synapses = sum(m.nnz for m in
                              (self.W_sh, self.W_hh, self.W_mh, self.W_hmod, self.W_modh))
        # LIF state
        self.v_h = np.zeros(N_HID, np.float32)
        self.v_m = np.zeros(N_MOTOR, np.float32)
        self.v_mod = np.zeros(N_MOD, np.float32)
        self.ref_h = np.zeros(N_HID, np.int8)
        self.ref_m = np.zeros(N_MOTOR, np.int8)
        self.thr_h = np.full(N_HID, 1.0, np.float32)
        self.thr_m = np.tile(np.linspace(0.7, 1.3, N_MOTOR // 4, dtype=np.float32), 4)  # graded within each group
        # traces
        self.trace_sens = np.zeros(N_SENS, np.float32)
        self.elig_hid = np.zeros(N_HID, np.float32)   # hidden eligibility for motor learning
        self.rate_hid = np.zeros(N_HID, np.float32)
        self.motor_rate = np.zeros(4, np.float32)     # per antagonistic group
        self.mod_rate = 0.0
        self.tick = 0
        self.spikes_total = 0
        self.rng = np.random.default_rng(seed + 99991)
        # precomputed index helpers for plastic updates
        self._mh_post_group = (self.W_mh.tocoo().row // (N_MOTOR // 4)).astype(np.int32)
        self._mh_pre = self.W_mh.tocoo().col.astype(np.int32)
        coo_sh = self.W_sh.tocoo()
        self._sh_post, self._sh_pre = coo_sh.row.astype(np.int32), coo_sh.col.astype(np.int32)
        # NOTE: csr data order == coo order after sum_duplicates for our construction
        assert len(self._mh_pre) == self.W_mh.nnz and len(self._sh_pre) == self.W_sh.nnz

    # ------------------------------------------------------------ encoding
    _CENTERS = np.linspace(-1, 1, N_SENS // 8, dtype=np.float32)

    def encode(self, vals8):
        """8 vars -> sensory spike vector (Bernoulli population code, zero-sum-ish)."""
        act = np.empty(N_SENS, np.float32)
        per = N_SENS // 8
        for i, v in enumerate(vals8):
            pop = np.exp(-((self._CENTERS - np.clip(v, -1, 1)) ** 2) / (2 * 0.18 ** 2))
            act[i * per:(i + 1) * per] = pop * 0.55
        return (self.rng.random(N_SENS, dtype=np.float32) < act).astype(np.float32)

    # ------------------------------------------------------------ step
    def step(self, sens_spikes, mod_drive=0.0, motor_bias=None, thr_m_rate=0.02):
        """One neural tick. mod_drive: scalar teacher/reward context drive.
        motor_bias: optional (4,) per-antagonistic-group bias current
        (spontaneous babbling drive inside the brain, 2026-12-19 S1v2);
        thr_m_rate: motor homeostasis rate (default = original 0.02).
        Defaults preserve original behaviour exactly."""
        self.tick += 1
        self.trace_sens *= 0.92
        self.trace_sens += 0.08 * sens_spikes
        hid_spk_prev = getattr(self, "_hid_spk", np.zeros(self.n_hid, np.float32))
        mod_spk_prev = getattr(self, "_mod_spk", np.zeros(self.n_mod, np.float32))
        I_h = (self.W_sh @ sens_spikes + self.W_hh @ hid_spk_prev
               + self.W_hmod @ mod_spk_prev)
        self.v_h = self.v_h * 0.90 + I_h
        spk_h = (self.v_h >= self.thr_h) & (self.ref_h <= 0)
        self.v_h[spk_h] = 0.0
        self.ref_h = np.maximum(self.ref_h - 1, 0)
        self.ref_h[spk_h] = 2
        hid_spk = spk_h.astype(np.float32)
        # homeostasis: target ~5% spikes/tick (~6Hz at 8ms tick)
        self.thr_h = np.clip(self.thr_h + 0.03 * (hid_spk - 0.05), 0.4, 2.5).astype(np.float32)
        # modulation population: driven by context + hidden feedback
        I_mod = self.W_modh @ hid_spk + mod_drive
        self.v_mod = self.v_mod * 0.92 + I_mod
        spk_mod = self.v_mod >= 1.0
        self.v_mod[spk_mod] = 0.0
        mod_spk = spk_mod.astype(np.float32)
        self.mod_rate = 0.95 * self.mod_rate + 0.05 * float(mod_spk.mean())
        # motor: tonic baseline so antagonistic groups have resting rate
        I_m = self.W_mh @ hid_spk + 0.07
        if motor_bias is not None:
            I_m = I_m + np.repeat(np.asarray(motor_bias, np.float32),
                                  self.n_motor // 4)
        self.v_m = self.v_m * 0.90 + I_m
        spk_m = (self.v_m >= self.thr_m) & (self.ref_m <= 0)
        self.v_m[spk_m] = 0.0
        self.ref_m = np.maximum(self.ref_m - 1, 0)
        self.ref_m[spk_m] = 2
        # motor homeostasis: target ~3.5% spikes/tick (motor_rate ~0.35)
        self.thr_m = np.clip(self.thr_m + thr_m_rate * (spk_m.astype(np.float32) - 0.035), 0.3, 2.0).astype(np.float32)
        group_rate = spk_m.reshape(4, self.n_motor // 4).mean(axis=1).astype(np.float32)
        self.motor_rate = 0.90 * self.motor_rate + 0.10 * group_rate * 10.0
        # traces
        self.elig_hid *= 0.96
        self.elig_hid += 0.04 * hid_spk  # normalised: steady state = spike rate
        self.rate_hid = 0.98 * self.rate_hid + 0.02 * hid_spk
        self._hid_spk, self._mod_spk = hid_spk, mod_spk
        self.spikes_total += int(spk_h.sum() + spk_m.sum() + spk_mod.sum())
        return {"hid_rate": float(hid_spk.mean()), "motor_group_rate": group_rate,
                "mod_rate": float(mod_spk.mean())}

    def torque(self, gain=1.0):
        r = self.motor_rate
        return np.array([r[0] - r[1], r[2] - r[3]], np.float32) * gain

    # ------------------------------------------------------------ learning
    def learn_teacher(self, teacher_group_act, lr=0.02, decay=0.001):
        """Delta-Hebbian hidden->motor: push group rates toward teacher activation."""
        if not self.plastic:
            return
        err = (np.asarray(teacher_group_act, np.float32) - self.motor_rate)  # (4,)
        delta = lr * err[self._mh_post_group] * self.elig_hid[self._mh_pre]
        self.W_mh.data = np.clip(self.W_mh.data + delta - decay * self.W_mh.data, -0.6, 0.6)

    def learn_reward(self, reward, lr=0.004, decay=0.001, centered=False,
                     dev_cap=None, delta_cap=None):
        """Three-factor: eligibility x (group rate - baseline) x reward.
        centered=True (2026-12-19 S1/S2 v2): dev = rate - mean(rate), so
        antagonistic groups get opposite-sign credit. The original
        rate-0.35 form is common-mode (all groups ~0.33 in babbling),
        which cannot assign directional credit. Default preserves old.
        dev_cap (2026-12-20 S1/S2 v3): clip |dev| to break the runaway
        loop saturated group -> larger dev -> larger update -> more
        saturation (seed8/9 S1 dW_l2 120/57 vs seed7 39).
        delta_cap: per-update L2 trust region on delta (same v3)."""
        if not self.plastic or reward == 0:
            return
        dev = (self.motor_rate - self.motor_rate.mean()) if centered \
            else (self.motor_rate - 0.35)
        if dev_cap is not None:
            dev = np.clip(dev, -dev_cap, dev_cap)
        delta = lr * reward * dev[self._mh_post_group] * self.elig_hid[self._mh_pre]
        if delta_cap is not None:
            n = float(np.linalg.norm(delta))
            if n > delta_cap:
                delta = delta * (delta_cap / n)
        self.W_mh.data = np.clip(self.W_mh.data + delta - decay * self.W_mh.data, -0.6, 0.6)

    def learn_hebbian_sensory(self, lr=0.0015):
        """STDP-lite sensory->hidden with decay toward 0 (homeostasis)."""
        if not self.plastic:
            return
        delta = lr * (self.rate_hid[self._sh_post] * self.trace_sens[self._sh_pre]
                      - 0.5 * self.W_sh.data)
        new = self.W_sh.data + delta
        # sign-preserving (Dale-like): plasticity may not flip a synapse sign;
        # uncentred Hebbian previously pushed W_sh mean to +0.388 / clip 0.5.
        self.W_sh.data = np.where(self.W_sh.data >= 0,
                                  np.clip(new, 0.0, 0.5),
                                  np.clip(new, -0.5, 0.0)).astype(np.float32)

    def replay_consolidate(self, sensory_patterns, motor_patterns, rewards, lr=0.01,
                           decay=0.001):
        """Sleep replay: re-present episodic sensory patterns, delta-update
        hidden->motor toward the recorded motor group pattern, reward-weighted.
        Patterns are pooled group-level (sensory 8-var summaries are expanded
        by caller into spike vectors; motor pattern = 4 group activations)."""
        if not self.plastic:
            return 0
        n = 0
        for sens, motor_act, rew in zip(sensory_patterns, motor_patterns, rewards):
            for _ in range(6):
                self.step(sens, mod_drive=0.3)
                self.learn_teacher(np.asarray(motor_act, np.float32),
                                   lr=lr * min(abs(float(rew)), 1.0), decay=decay)
                # NOTE 2026-12-20: default decay=0.001/call x 8400 calls wiped
                # W_mh (std 0.0377->0.0068, S4 first run). Callers replaying
                # many patterns must pass decay~0; default kept for compat.
            n += 1
        return n

    # ------------------------------------------------------------ checkpoint
    def save(self, path):
        np.savez_compressed(path, seed=self.seed,
                            W_sh=self.W_sh.data, W_mh=self.W_mh.data,
                            tick=self.tick, spikes_total=self.spikes_total)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        brain = cls(seed=int(z["seed"]))
        assert len(z["W_sh"]) == brain.W_sh.nnz and len(z["W_mh"]) == brain.W_mh.nnz
        brain.W_sh.data = z["W_sh"].astype(np.float32)
        brain.W_mh.data = z["W_mh"].astype(np.float32)
        brain.tick = int(z["tick"]); brain.spikes_total = int(z["spikes_total"])
        return brain


    def _recompute_helpers(self):
        self._mh_post_group = (self.W_mh.tocoo().row // (self.n_motor // 4)).astype(np.int32)
        self._mh_pre = self.W_mh.tocoo().col.astype(np.int32)
        coo_sh = self.W_sh.tocoo()
        self._sh_post, self._sh_pre = coo_sh.row.astype(np.int32), coo_sh.col.astype(np.int32)
        self.n_synapses = sum(m.nnz for m in (self.W_sh, self.W_hh, self.W_mh, self.W_hmod, self.W_modh))

    def grow(self, delta_hid, seed=None):
        """Developmental growth: add hidden neurons wired into the old network.
        Old weights/state are preserved exactly (identity/memory not reset);
        new neurons start with small random incoming/outgoing weights."""
        if delta_hid <= 0:
            return {"grown": 0}
        rng = np.random.default_rng(self.seed + 777 + len(self.growth_history) if seed is None else seed)
        old = self.n_hid; new = old + delta_hid
        # sensory -> hidden: append rows for new neurons
        add_sh = _sparse_nnz(rng, delta_hid, self.n_sens, delta_hid * 17, 0.24)
        self.W_sh = sparse.vstack([self.W_sh, add_sh], format="csr")
        # hidden -> hidden: expand both dims, old block untouched
        add_hh_rows = _sparse_nnz(rng, delta_hid, new, delta_hid * 100, 0.06)
        add_hh_cols = _sparse_nnz(rng, old, delta_hid, delta_hid * 100, 0.06)
        self.W_hh = sparse.vstack([sparse.hstack([self.W_hh, add_hh_cols], format="csr"),
                                   add_hh_rows], format="csr")
        # hidden -> motor / mod: append columns
        self.W_mh = sparse.hstack([self.W_mh, _sparse_nnz(rng, self.n_motor, delta_hid, delta_hid * 25, 0.05)], format="csr")
        self.W_modh = sparse.hstack([self.W_modh, _sparse_nnz(rng, self.n_mod, delta_hid, delta_hid * 10, 0.05)], format="csr")
        # mod -> hidden: append rows
        self.W_hmod = sparse.vstack([self.W_hmod, _sparse_nnz(rng, delta_hid, self.n_mod, delta_hid * 8, 0.03)], format="csr")
        # state expansion (old values preserved)
        def ext(a, fill=0.0):
            return np.concatenate([a, np.full(delta_hid, fill, a.dtype)])
        self.v_h, self.ref_h = ext(self.v_h), ext(self.ref_h)
        self.thr_h = ext(self.thr_h, 1.0)
        self.elig_hid, self.rate_hid = ext(self.elig_hid), ext(self.rate_hid)
        self._hid_spk = ext(getattr(self, "_hid_spk", np.zeros(old, np.float32)))
        self.n_hid = new
        self._recompute_helpers()
        rec = {"tick": self.tick, "delta_hid": int(delta_hid), "n_hid": int(new),
               "n_total": int(self.n_sens + new + self.n_motor + self.n_mod),
               "n_synapses": int(self.n_synapses)}
        self.growth_history.append(rec)
        return rec

    def save_full(self, path):
        """Full checkpoint: all weights + state (shutdown = sleep)."""
        d = {"seed": self.seed, "tick": self.tick, "spikes_total": self.spikes_total,
             "n_hid": self.n_hid, "growth_history": np.array([str(self.growth_history)]),
             "v_h": self.v_h, "v_m": self.v_m, "v_mod": self.v_mod,
             "motor_rate": self.motor_rate, "elig_hid": self.elig_hid,
             "thr_h": self.thr_h, "thr_m": self.thr_m,
             "ref_h": self.ref_h, "ref_m": self.ref_m,
             "rate_hid": self.rate_hid, "trace_sens": self.trace_sens}
        for name in ("W_sh", "W_hh", "W_mh", "W_hmod", "W_modh"):
            m = getattr(self, name).tocsr()
            d[name + "_data"] = m.data; d[name + "_indices"] = m.indices
            d[name + "_indptr"] = m.indptr; d[name + "_shape"] = np.array(m.shape)
        np.savez_compressed(path, **d)

    @classmethod
    def load_full(cls, path):
        import ast
        z = np.load(path, allow_pickle=False)
        brain = cls.__new__(cls)
        brain.seed = int(z["seed"]); brain.plastic = True
        brain.n_sens, brain.n_motor, brain.n_mod = N_SENS, N_MOTOR, N_MOD
        brain.n_hid = int(z["n_hid"])
        brain.growth_history = ast.literal_eval(str(z["growth_history"][0]))
        for name in ("W_sh", "W_hh", "W_mh", "W_hmod", "W_modh"):
            setattr(brain, name, sparse.csr_matrix(
                (z[name + "_data"], z[name + "_indices"], z[name + "_indptr"]),
                shape=tuple(z[name + "_shape"])))
        brain.v_h, brain.v_m, brain.v_mod = z["v_h"], z["v_m"], z["v_mod"]
        # thresholds/refractory persisted in newer checkpoints; old ones fall back
        brain.ref_h = z["ref_h"] if "ref_h" in z else np.zeros(brain.n_hid, np.int8)
        brain.ref_m = z["ref_m"] if "ref_m" in z else np.zeros(brain.n_motor, np.int8)
        brain.thr_h = z["thr_h"] if "thr_h" in z else np.full(brain.n_hid, 1.0, np.float32)
        brain.thr_m = z["thr_m"] if "thr_m" in z else np.tile(np.linspace(0.7, 1.3, brain.n_motor // 4, dtype=np.float32), 4)
        brain.trace_sens, brain.elig_hid = z["trace_sens"], z["elig_hid"]
        brain.rate_hid, brain.motor_rate = z["rate_hid"], z["motor_rate"]
        brain.mod_rate = 0.0; brain.tick = int(z["tick"])
        brain.spikes_total = int(z["spikes_total"])
        brain.rng = np.random.default_rng(brain.seed + 99991)
        brain._hid_spk = np.zeros(brain.n_hid, np.float32)
        brain._mod_spk = np.zeros(brain.n_mod, np.float32)
        brain._recompute_helpers()
        return brain

    def reset_state(self):
        self.v_h[:] = 0; self.v_m[:] = 0; self.v_mod[:] = 0
        self.ref_h[:] = 0; self.ref_m[:] = 0
        self.trace_sens[:] = 0; self.elig_hid[:] = 0; self.rate_hid[:] = 0
        self.motor_rate[:] = 0; self.mod_rate = 0.0
        self._hid_spk = np.zeros(self.n_hid, np.float32)
        self._mod_spk = np.zeros(self.n_mod, np.float32)
