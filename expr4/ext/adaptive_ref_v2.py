"""Adaptive Reference V2 controllers (NFT only; PHASE2X_AR2_PREREG.md). Pure python, no torch.

Imported lazily by ext/train_variant.py ONLY when `adaptive_reference.controller` is one of CONTROLLERS, so the legacy
(dual / pi / proportional) code path and its trainer code record never depend on this module.

Both controllers act on log c with the PI law of the extended `pi` controller, plus V2 safeguards motivated by the
waves 25l / 25n trajectories (PHASE2X_AR2_PREREG.md section 2):
  pi_rl      signal = box mean of the last `window` per-round reference deviations (as `pi`);
             u = k_i e + k_p (e - e_prev); |u| <= step_max (rate limit on log c per update); floor `lo` (default 0.1).
  pi_ema_db  signal = EMA (ema_alpha) of the per-round deviation, updated EVERY round (also between held updates);
             e_eff = soft deadband of the relative error: sign(e) max(0, |e| - deadband); same PI law on e_eff
             (the stored previous error is e_eff), same rate limit and floor.
c' = clip(c exp(u), lo, hi). e = (S - delta) / delta, S the signal.
"""
from __future__ import annotations

import math

CONTROLLERS = ("pi_rl", "pi_ema_db")
KEYS = {"pi_rl": ("k_i", "k_p", "step_max"), "pi_ema_db": ("k_i", "k_p", "step_max", "ema_alpha", "deadband")}
OPTIONAL = ("delta", "c0", "lo", "hi", "window", "update_every", "controller")
DEFAULT_LO = 0.1
NFT_DELTA = 0.05


def _pos(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or not float(v) > 0:
        raise ValueError(f"adaptive_reference {what} must be a finite number > 0, got {v!r}")
    return float(v)


def _int(v, what: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"adaptive_reference {what} must be an integer in [{lo}, {hi}], got {v!r}")
    return int(v)


def settings(spec: dict, guard_window: int) -> dict:
    """Resolved mapping of a V2 controller (strict keys, every number finite and > 0, lo <= c0 <= hi, lo < hi)."""
    ctl = spec["controller"]
    allowed = set(KEYS[ctl]) | set(OPTIONAL)
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise ValueError(f"adaptive_reference key(s) {unknown} unknown for controller {ctl}; allowed {sorted(allowed)}")
    missing = [k for k in KEYS[ctl] if k not in spec]
    if missing:
        raise ValueError(f"adaptive_reference controller {ctl} needs {missing}")
    delta = _pos(spec.get("delta", NFT_DELTA), "delta")
    lo = _pos(spec.get("lo", DEFAULT_LO), "lo")
    hi = _pos(spec.get("hi", 10.0), "hi")
    c0 = _pos(spec.get("c0", 1.0), "c0")
    if not lo < hi:
        raise ValueError(f"adaptive_reference needs lo < hi, got lo {lo} hi {hi}")
    if not lo <= c0 <= hi:
        raise ValueError(f"adaptive_reference needs lo <= c0 <= hi, got c0 {c0} in [{lo}, {hi}]")
    a = {"param": "reference_coefficient", "controller": ctl, "init": c0, "lo": lo, "hi": hi, "delta": delta,
         "window": _int(spec.get("window", int(guard_window)), "window", 1, int(guard_window)),
         "update_every": _int(spec.get("update_every", 1), "update_every", 1, 10 ** 9)}
    for k in KEYS[ctl]:
        a[k] = _pos(spec[k], k)
    if ctl == "pi_ema_db":
        if not a["ema_alpha"] <= 1.0:
            raise ValueError(f"adaptive_reference ema_alpha must be in (0, 1], got {a['ema_alpha']}")
    return a


def new_state() -> dict:
    return {"prev_error": None, "updates": 0, "last_update_round": None, "ema_D": None}


def deadband(e: float, band: float) -> float:
    return math.copysign(max(0.0, abs(e) - band), e)


def step(a: dict, c: float, d_round: float, d_box: float, state: dict, r: int) -> tuple[float, dict, dict]:
    """One round of a V2 controller after round r. d_round = this round's reference deviation, d_box = mean of the last
    `window` values (this round included). Returns (c for the next round, new state, {signal, error, error_eff, u})."""
    ema = state.get("ema_D")
    sig = d_box
    if a["controller"] == "pi_ema_db":
        ema = float(d_round) if ema is None else a["ema_alpha"] * float(d_round) + (1.0 - a["ema_alpha"]) * float(ema)
        sig = ema
    e = (sig - a["delta"]) / a["delta"]
    e_eff = deadband(e, a["deadband"]) if a["controller"] == "pi_ema_db" else e
    st = dict(state, ema_D=ema)
    u = 0.0
    nxt = c
    if r % int(a["update_every"]) == 0:
        prev = e_eff if state["prev_error"] is None else state["prev_error"]
        u = a["k_i"] * e_eff + a["k_p"] * (e_eff - prev)
        u = max(-a["step_max"], min(a["step_max"], u))
        try:
            f = math.exp(u)
        except OverflowError:                                   # |u| <= step_max: cannot happen, kept for safety
            f = math.inf
        nxt = float(min(max(c * f, a["lo"]), a["hi"]))
        st.update(prev_error=e_eff, updates=int(state["updates"]) + 1, last_update_round=r)
    return nxt, st, {"signal": sig, "error": e, "error_eff": e_eff, "u": u}


def replay(a: dict, deviations, guard_window: int = 20) -> list[dict]:
    """Open-loop replay of a per-round deviation sequence (offline design / tests only: the deviations do not react
    to c). One dict per round: {round, c_used, D, error, updated, c_next}."""
    c, st, guard, out = float(a["init"]), new_state(), [], []
    w = int(a["window"])
    for r, d in enumerate(deviations, start=1):
        guard = (guard + [float(d)])[-int(guard_window):]
        vals = guard[-w:]
        nxt, st, info = step(a, c, float(d), float(sum(vals) / len(vals)), st, r)
        out.append({"round": r, "c_used": c, "D": info["signal"], "error": info["error"],
                    "updated": r % int(a["update_every"]) == 0, "c_next": nxt})
        c = nxt
    return out
