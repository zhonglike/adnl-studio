#!/usr/bin/env python3
"""True-curiosity module for the ADNL native individual (2026-12-20).

Owner directive: no imitation-led training; genuine curiosity, not faked.
Teacher retained only as low-frequency demonstrator when stuck (see exp).

Mechanism (all inside the individual, no external reward, no teacher demo
in the curiosity loop itself):
  - Internal forward model: online linear predictor
        f(sensory vals8, motor group rates = efference copy) -> delta of
        next sensory state (err, q, qv; 6 dims)
    trained by SGD on the individual's own experienced transitions.
  - Prediction error per attended object (EMA, two timescales).
  - Learning progress (LP) per object = long-EMA error - short-EMA error,
    normalised by global error scale. LP > 0 means "I am getting better
    at predicting this", the classic Oudeyer learning-progress signal.
    Raw surprise is NOT rewarded (noisy-TV avoidance).
  - Novelty per object = 1/sqrt(1+visits).
  - Intrinsic reward (three-factor learn_reward input):
        r = clip(segment_LP_term + 0.05 * novelty, -1, 1)
    segment_LP_term from prediction-error drop between consecutive
    25-tick segments within an episode.
  - Active choice: each episode the individual chooses which object to
    attend by UCB-like score = LP_norm[object] + 0.3 * novelty[object],
    epsilon=0.1 random. Choice is the individual's, not the experimenter's.
"""
import numpy as np

N_OBJ = 6


class ForwardModel:
    """Online linear forward model, SGD. Input 13 -> output 6 (delta)."""

    def __init__(self, seed=0, lr=0.05):
        rng = np.random.default_rng(seed)
        self.W = (rng.normal(0, 0.01, (6, 13))).astype(np.float64)
        self.lr = lr
        self.n_updates = 0

    @staticmethod
    def features(vals8, motor_rate4):
        return np.concatenate([np.asarray(vals8, float),
                               np.asarray(motor_rate4, float), [1.0]])

    def predict_delta(self, feat):
        return self.W @ feat

    def update(self, feat, actual_delta):
        """Returns prediction error (MSE over 6 dims) BEFORE the update."""
        pred = self.predict_delta(feat)
        err_vec = actual_delta - pred
        # relative error: raw MSE grows with movement amplitude, which made
        # LP permanently negative in v1 (2026-12-20 first run)
        err = float(np.mean(err_vec ** 2) /
                    (np.mean(actual_delta ** 2) + 1e-6))
        self.W += self.lr * np.outer(err_vec, feat) / 6.0
        self.W *= (1.0 - 1e-5)
        self.n_updates += 1
        return err

    def error_only(self, feat, actual_delta):
        return float(np.mean((actual_delta - self.predict_delta(feat)) ** 2) /
                     (np.mean(actual_delta ** 2) + 1e-6))


class Curiosity:
    """Per-object prediction-error bookkeeping, LP, novelty, choice."""

    def __init__(self, n_obj=N_OBJ, seed=0):
        self.n_obj = n_obj
        self.visits = np.zeros(n_obj, int)
        self.err_short = np.full(n_obj, np.nan)   # EMA alpha 0.3 / episode
        self.err_long = np.full(n_obj, np.nan)    # EMA alpha 0.05 / episode
        self.global_err = None                     # EMA alpha 0.1
        self.rng = np.random.default_rng(seed)
        self.choice_log = []

    def novelty(self):
        return 1.0 / np.sqrt(1.0 + self.visits)

    def lp_norm(self):
        """Learning progress per object, normalised; 0 if unvisited."""
        lp = np.zeros(self.n_obj)
        scale = self.global_err if (self.global_err and self.global_err > 0) else 1.0
        seen = ~np.isnan(self.err_short)
        lp[seen] = (self.err_long[seen] - self.err_short[seen]) / scale
        return lp

    def scores(self):
        return np.clip(self.lp_norm(), -0.2, 0.2) + 0.3 * self.novelty()

    def choose(self, mode="curiosity", perm=None, eps=0.1):
        """mode: curiosity | random | sham (scores permuted across objects)."""
        if mode == "random" or self.rng.random() < eps:
            obj = int(self.rng.integers(self.n_obj))
        else:
            s = self.scores()
            if mode == "sham" and perm is not None:
                s = s[perm]
            obj = int(np.argmax(s))
        self.choice_log.append(obj)
        return obj

    def observe_episode(self, obj, ep_mean_err):
        self.visits[obj] += 1
        if np.isnan(self.err_short[obj]):
            self.err_short[obj] = ep_mean_err
            self.err_long[obj] = ep_mean_err
        else:
            self.err_short[obj] += 0.3 * (ep_mean_err - self.err_short[obj])
            self.err_long[obj] += 0.05 * (ep_mean_err - self.err_long[obj])
        if self.global_err is None:
            self.global_err = ep_mean_err
        else:
            self.global_err += 0.1 * (ep_mean_err - self.global_err)


class StateNoveltyCuriosity(Curiosity):
    """v3 (2026-12-20): novelty over sensory state, not object identity.

    The individual perceives each object's position (vals[6:8] sensory
    channel); novelty of an object = 1/sqrt(1+visits to the 10x10
    workspace cell its perceived position falls in). A moved object
    therefore becomes novel again -- identity-based novelty (v2) could
    not detect the move (novel share 0.05). Choice score adds an
    anti-concentration term -0.3*visit_share (v2 A visited obj0 22/60,
    narrowing forward-model data; probe error fell less than random).
    """
    def __init__(self, n_obj=N_OBJ, seed=0):
        super().__init__(n_obj=n_obj, seed=seed)
        self.cell_visits = np.zeros((10, 10), int)
        self.objects = None

    def set_objects(self, objects):
        self.objects = np.asarray(objects, float)

    @staticmethod
    def _cell(pos):
        return (int(np.clip((pos[0] + 0.65) / 0.13, 0, 9)),
                int(np.clip((pos[1] + 0.65) / 0.13, 0, 9)))

    def novelty(self):
        if self.objects is None:
            return super().novelty()
        return np.array([1.0 / np.sqrt(1.0 + self.cell_visits[self._cell(p)])
                         for p in self.objects])

    def scores(self):
        total = max(1, int(self.visits.sum()))
        return (np.clip(self.lp_norm(), -0.2, 0.2)
                + 0.5 * self.novelty()
                - 0.3 * self.visits / total)

    def observe_episode(self, obj, ep_mean_err):
        super().observe_episode(obj, ep_mean_err)
        if self.objects is not None:
            self.cell_visits[self._cell(self.objects[obj])] += 1


class SaturatingCuriosity(StateNoveltyCuriosity):
    """v4 (2026-12-20): LP saturation / marginal diminishing.

    v3 failure: object0's persistently positive LP (clipped +0.2) acted
    as an attractor (25/60 visits, 13/20 after the novel move), while
    the moved object5 was chosen once, its prediction error spiked,
    identity-keyed LP went negative (clip -0.2) and cancelled the
    novelty bonus -- novel share stayed 0.10 < 1/6 baseline.

    v4 changes (choice score only; intrinsic reward unchanged):
      - LP term discounted by visits: clip(LP,-0.2,0.2)/sqrt(1+visits/6)
        (marginal learning progress is worth less the more it has
        already been harvested from that object).
      - Novelty decays slower: (1+cell_visits)^-0.25 instead of ^-0.5,
        so one visit does not erase most of the bonus.
      - LP statistics are state-keyed, not identity-keyed: when an
        object's perceived workspace cell changes since last observed,
        its err EMAs reset (prediction history of the old location
        says nothing about the new one) and its LP-discount visit
        count resets. Total visits (anti-concentration) do NOT reset.
    Anti-concentration -0.3*share retained from v3.
    """
    def __init__(self, n_obj=N_OBJ, seed=0):
        super().__init__(n_obj=n_obj, seed=seed)
        self.lp_visits = np.zeros(n_obj, int)
        self.last_cell = [None] * n_obj
        self.lp_resets = []

    def novelty(self):
        if self.objects is None:
            return 1.0 / (1.0 + self.visits) ** 0.25
        return np.array([(1.0 + self.cell_visits[self._cell(p)]) ** -0.25
                         for p in self.objects])

    def scores(self):
        total = max(1, int(self.visits.sum()))
        lp_term = (np.clip(self.lp_norm(), -0.2, 0.2)
                   / np.sqrt(1.0 + self.lp_visits / 6.0))
        return lp_term + 0.5 * self.novelty() - 0.3 * self.visits / total

    def observe_episode(self, obj, ep_mean_err):
        # state-keyed LP: perceived cell changed -> old prediction
        # history no longer applies; reset before recording this ep.
        if self.objects is not None:
            cell = self._cell(self.objects[obj])
            if self.last_cell[obj] is not None and cell != self.last_cell[obj]:
                self.err_short[obj] = np.nan
                self.err_long[obj] = np.nan
                self.lp_visits[obj] = 0
                self.lp_resets.append({"obj": int(obj),
                                       "from": self.last_cell[obj],
                                       "to": cell})
            self.last_cell[obj] = cell
        super().observe_episode(obj, ep_mean_err)
        self.lp_visits[obj] += 1


class PerceptualResetCuriosity(SaturatingCuriosity):
    """v5 (2026-12-20): LP reset at perception time, not after choosing.

    v4 seed12 failure: object5 moved at ep40, but its LP err-EMAs only
    reset inside observe_episode -- i.e. after it was first chosen.
    At the novel moment its score (0.3118) still carried old-location
    LP and was not highest; it was not chosen until ep53.
    v5: set_objects() (perception) compares each object's perceived
    workspace cell with the last perceived cell; on change, err EMAs
    and lp_visits reset immediately, before scores()/choose().
    Total visits / cell_visits do not reset (anti-concentration and
    state novelty keep their history). Choice score formula unchanged
    from v4, so the only mechanism change is reset timing.
    """
    def __init__(self, n_obj=N_OBJ, seed=0):
        super().__init__(n_obj=n_obj, seed=seed)
        self.last_perceived_cell = [None] * n_obj

    def set_objects(self, objects):
        super().set_objects(objects)  # StateNoveltyCuriosity.set_objects
        for i, p in enumerate(self.objects):
            cell = self._cell(p)
            prev = self.last_perceived_cell[i]
            if prev is not None and cell != prev:
                self.err_short[i] = np.nan
                self.err_long[i] = np.nan
                self.lp_visits[i] = 0
                self.lp_resets.append({"obj": int(i), "from": prev,
                                       "to": cell,
                                       "when": "perception"})
            self.last_perceived_cell[i] = cell
            self.last_cell[i] = cell  # sync: observe must not re-reset

    def observe_episode(self, obj, ep_mean_err):
        # Bypass SaturatingCuriosity.observe_episode (its observe-time
        # reset is superseded by perception-time reset above).
        StateNoveltyCuriosity.observe_episode(self, obj, ep_mean_err)
        self.lp_visits[obj] += 1
        if self.objects is not None:
            cell = self._cell(self.objects[obj])
            self.last_cell[obj] = cell
            self.last_perceived_cell[obj] = cell


class PersistentNoveltyCuriosity(PerceptualResetCuriosity):
    """v6 (2026-12-20): novelty persistence tied to predictability.

    v5 failure: moved object5 was detected and chosen at ep40/41
    (score rank 1), then LP turned negative (-0.056) and novelty
    decayed by raw visit count, so it was never chosen again;
    novel share 0.10 < 1/6. Mere exposure is not familiarisation:
    a state the individual still cannot predict has not become
    familiar. v6 single change: effective cell visits increment by
    w = clip(global_err_before / ep_mean_err, 0.2, 1.0) instead of 1
    (predictable episode -> full familiarisation; poorly predicted
    episode -> as little as 0.2). Novelty = (1+eff_cell_visits)^-0.25
    as in v4/v5. Raw cell_visits still recorded unchanged; LP,
    scores, teacher rule unchanged. Noisy-TV guard: w is floored at
    0.2 (novelty still decays) and LP term still penalises states
    whose error is rising.
    """
    def __init__(self, n_obj=N_OBJ, seed=0):
        super().__init__(n_obj=n_obj, seed=seed)
        self.eff_cell_visits = np.zeros((10, 10), float)
        self.familiarisation_weights = []

    def novelty(self):
        if self.objects is None:
            return 1.0 / (1.0 + self.visits) ** 0.25
        return np.array([(1.0 + self.eff_cell_visits[self._cell(p)]) ** -0.25
                         for p in self.objects])

    def observe_episode(self, obj, ep_mean_err):
        cell = self._cell(self.objects[obj]) if self.objects is not None else None
        if self.global_err and ep_mean_err > 0:
            w = float(np.clip(self.global_err / ep_mean_err, 0.2, 1.0))
        else:
            w = 1.0
        super().observe_episode(obj, ep_mean_err)
        if cell is not None:
            self.eff_cell_visits[cell] += w
            self.familiarisation_weights.append(
                {"obj": int(obj), "cell": [int(cell[0]), int(cell[1])],
                 "w": round(w, 4), "ep_mean_err": round(float(ep_mean_err), 6)})


class NonlinearForwardModel:
    """v7 (2026-12-20): nonlinear forward model, single variable vs v6.

    v6 (seed14/15): novelty preference replicated across seeds, but probe
    prediction error still lost to random both times (A 1.983 vs B 1.864;
    A 3.026 vs B 2.275) -- under a linear model, random choice's data
    diversity beat curiosity's selection. The arm dynamics the model must
    predict (err/q/qv deltas from sensory state + efference copy) are
    nonlinear (pendulum-like), so a linear predictor has a high error
    floor that selection cannot go below.

    Architecture: 13 -> 64 tanh hidden -> 6 delta, plus a linear skip
    connection (same init scale as the v6 linear model, so capacity is
    a strict superset). Online SGD backprop, same nominal lr=0.05 and
    /6 output-dim scaling and 1e-5 weight decay as ForwardModel.
    W1 ~ N(0,0.3) (feature norm ~2 -> pre-activation std ~0.6, tanh
    unsaturated), W2 ~ N(0,0.001) and Wlin ~ N(0,0.01) (initial
    prediction ~0 like linear; synthetic offline calibration
    2026-12-20: W2 std 0.01 gave initial pred std ~0.04, polluting
    early error, 0.001 did not). Choice system,
    intrinsic reward, teacher rule unchanged from v6.
    """
    def __init__(self, seed=0, lr=0.05, hidden=64):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.3, (hidden, 13))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, 0.001, (6, hidden))
        self.b2 = np.zeros(6)
        self.Wlin = rng.normal(0, 0.01, (6, 13))
        self.lr = lr
        self.hidden = hidden
        self.n_updates = 0
        self._sat_frac = 0.0

    @staticmethod
    def features(vals8, motor_rate4):
        return ForwardModel.features(vals8, motor_rate4)

    def _forward(self, feat):
        h = np.tanh(self.W1 @ feat + self.b1)
        return self.W2 @ h + self.b2 + self.Wlin @ feat, h

    def predict_delta(self, feat):
        return self._forward(feat)[0]

    def update(self, feat, actual_delta):
        pred, h = self._forward(feat)
        err_vec = actual_delta - pred
        err = float(np.mean(err_vec ** 2) /
                    (np.mean(actual_delta ** 2) + 1e-6))
        g = self.lr * err_vec / 6.0
        dh = (self.W2.T @ err_vec) * (1.0 - h ** 2)
        self.W2 += np.outer(g, h)
        self.b2 += g
        self.Wlin += np.outer(g, feat)
        self.W1 += (self.lr / 6.0) * np.outer(dh, feat)
        self.b1 += (self.lr / 6.0) * dh
        for W in (self.W1, self.W2, self.Wlin):
            W *= (1.0 - 1e-5)
        self._sat_frac = float(np.mean(np.abs(h) > 0.95))
        self.n_updates += 1
        return err

    def error_only(self, feat, actual_delta):
        return float(np.mean((actual_delta - self.predict_delta(feat)) ** 2) /
                     (np.mean(actual_delta ** 2) + 1e-6))

    def diagnostics(self):
        return {"hidden": self.hidden, "n_updates": self.n_updates,
                "W1_norm": round(float(np.linalg.norm(self.W1)), 4),
                "W2_norm": round(float(np.linalg.norm(self.W2)), 4),
                "Wlin_norm": round(float(np.linalg.norm(self.Wlin)), 4),
                "last_hidden_sat_frac": round(self._sat_frac, 4)}


class StableNonlinearForwardModel(NonlinearForwardModel):
    """v8 candidate (2026-12-20): stability options for nonlinear FM.

    v7 failure: lr=0.05 full backprop, exploration prediction error
    rose monotonically (A 3.24 -> 10.83 per 10-ep block) in all arms.
    Options (offline-calibrated on seed16 stream before any new seed):
      freeze_w1: random-feature hidden layer, train only W2/b2/Wlin.
      err_clip: elementwise clip of err_vec used for the gradient
        (error metric itself unclipped), bounding single-transition
        updates when delta spikes.
    lr is constructor arg as before.
    """
    def __init__(self, seed=0, lr=0.01, hidden=64, freeze_w1=False,
                 err_clip=None):
        super().__init__(seed=seed, lr=lr, hidden=hidden)
        self.freeze_w1 = freeze_w1
        self.err_clip = err_clip

    def update(self, feat, actual_delta):
        pred, h = self._forward(feat)
        err_vec = actual_delta - pred
        err = float(np.mean(err_vec ** 2) /
                    (np.mean(actual_delta ** 2) + 1e-6))
        gvec = (np.clip(err_vec, -self.err_clip, self.err_clip)
                if self.err_clip else err_vec)
        g = self.lr * gvec / 6.0
        self.W2 += np.outer(g, h)
        self.b2 += g
        self.Wlin += np.outer(g, feat)
        if not self.freeze_w1:
            dh = (self.W2.T @ gvec) * (1.0 - h ** 2)
            self.W1 += (self.lr / 6.0) * np.outer(dh, feat)
            self.b1 += (self.lr / 6.0) * dh
        for W in (self.W1, self.W2, self.Wlin):
            W *= (1.0 - 1e-5)
        self._sat_frac = float(np.mean(np.abs(h) > 0.95))
        self.n_updates += 1
        return err

    def diagnostics(self):
        d = super().diagnostics()
        d.update({"lr": self.lr, "freeze_w1": self.freeze_w1,
                  "err_clip": self.err_clip})
        return d
