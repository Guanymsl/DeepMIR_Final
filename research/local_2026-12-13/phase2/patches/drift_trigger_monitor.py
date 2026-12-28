"""Log-only drift trigger for Temporal DiffusionNFT (proposal for Codex; NOT wired into train.py).

It never changes lambda. It records, per update, whether the leave-one-seed-out-selected rule would
have fired, so real runs collect evidence before anyone lets a trigger act.
Rule (selected in all 10 LOSO folds of results/t1_trigger_cv.json; offline 2560-sample logs):
    d_u   = reference_deviation at update u (zero-based)
    g_u   = mean training reward over seconds 24-29 minus mean over seconds 0-23 (this update's rollouts)
    D_u   = EMA_alpha(d), G_u = EMA_alpha(g), alpha = 0.9, both seeded with the first value
    cond  = D_u > k * mean(d_0..d_{W-1})  and  G_u > G_{W//2} + 0.3,   W = 40, k = 2
    fire  = cond on `persist` (= 25) consecutive updates u >= W; the first firing update is latched.
Offline result (not training evidence): 10/10 held-out A6 seeds fire in [peak-200, peak]; mean |lead-100|
43.6 vs 54.8 for a static knot; 8/16 held-out A3/A6_perm controls also fire, none before update 400.
State is a plain dict, so it checkpoints and resumes exactly with the run.
Usage inside the update loop, after reference_deviation and the rewards r[G,T] are known:
    mon = DriftTrigger() if fresh else DriftTrigger.from_state(state['drift_trigger'])
    row['drift_trigger'] = mon.update(update, row['reference_deviation'], tail_body_gap(r))
    state['drift_trigger'] = mon.state()
"""


def tail_body_gap(r, edge=24):
    """r: nested list or array [G][T] of per-second rewards."""
    rows = [list(map(float, x)) for x in r]
    tail = [v for x in rows for v in x[edge:]]
    body = [v for x in rows for v in x[:edge]]
    return sum(tail) / len(tail) - sum(body) / len(body)


class DriftTrigger:
    def __init__(self, alpha=0.9, warmup=40, k=2.0, gap=0.3, persist=25):
        self.cfg = dict(alpha=alpha, warmup=warmup, k=k, gap=gap, persist=persist)
        self.u = 0
        self.D = self.G = None
        self.dev_sum = 0.0
        self.G_ref = None
        self.run = 0
        self.fired_at = None

    def update(self, u, deviation, gap):
        c = self.cfg
        if u != self.u:
            raise ValueError(f"updates must be consecutive from 0 (got {u}, expected {self.u})")
        d, g, a, W = float(deviation), float(gap), c["alpha"], c["warmup"]
        self.D = d if self.D is None else self.D
        self.G = g if self.G is None else self.G
        self.D = a * self.D + (1 - a) * d
        self.G = a * self.G + (1 - a) * g
        if u < W:
            self.dev_sum += d
        if u == W // 2:
            self.G_ref = self.G
        self.u += 1
        out = {"fire": False, "fired_at": self.fired_at}
        if u >= W:
            cond = self.D > c["k"] * self.dev_sum / W and self.G > self.G_ref + c["gap"]
            self.run = self.run + 1 if cond else 0
            if self.run >= c["persist"] and self.fired_at is None:
                self.fired_at = u
            out = {"fire": self.run >= c["persist"], "fired_at": self.fired_at}
        return out

    def state(self):
        return {"cfg": dict(self.cfg), "u": self.u, "D": self.D, "G": self.G, "dev_sum": self.dev_sum,
                "G_ref": self.G_ref, "run": self.run, "fired_at": self.fired_at}

    @classmethod
    def from_state(cls, s):
        t = cls(**s["cfg"])
        for k in ("u", "D", "G", "dev_sum", "G_ref", "run", "fired_at"):
            setattr(t, k, s[k])
        return t
