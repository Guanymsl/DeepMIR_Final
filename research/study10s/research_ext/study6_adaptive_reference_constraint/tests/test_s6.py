"""Study 6 tests (plain python; pytest-compatible names). Run: python tests/test_s6.py"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import s6_lib as L  # noqa: E402

REF_V3 = HERE.parents[4] / "controller_maintenance_2026-12-14/phase13_candidate/reviewed/fairness_ttr_pair_v1/ttr_train.py"


def test_levin_may_matches_numeric():
    for lag in (1, 2, 3, 5, 10, 20):
        assert abs(L.max_stable_K_pure_delay(lag) - L.delay_bound_levin_may(lag)) < 1e-7


def test_adam_momentum_bound():
    """Heavy-ball form of the momentum inner loop on a quadratic: stable iff 0 < K < 2(1+beta1)."""
    for b1 in (0.0, 0.5, 0.9):
        bound = 2 * (1 + b1)
        assert np.abs(L.momentum_quadratic_roots(bound * 0.99, b1)).max() < 1
        assert np.abs(L.momentum_quadratic_roots(bound * 1.01, b1)).max() > 1


def test_window_one_static_bound():
    assert abs(L.max_stable_kb(1, 0.0) - 2.0) < 1e-6


def test_window_bound_decreases():
    v = [L.max_stable_kb(W, 0.0) for W in (1, 5, 10, 20)]
    assert all(a > b for a, b in zip(v, v[1:]))
    # small-gain limit: kb_max ~ 2 sin(pi / (2 (2L+1))) style shrinkage; at least ~1/W scaling
    assert abs(v[2] * 10 - v[3] * 20) < 0.2


def test_integrating_plant_jury_conditions():
    """Pure integral control on an integrating plant is marginal (|z| = 1); PI is stable iff
    0 < bkP < 2, bkI > 0, 2 bkP + bkI < 4."""
    assert abs(np.abs(L.char_roots_integrating_plant(0.1, 0.0)).max() - 1.0) < 1e-9
    rng = np.random.default_rng(0)
    for _ in range(2000):
        bi, bp = rng.uniform(0.001, 3), rng.uniform(0.001, 3)
        stable = np.abs(L.char_roots_integrating_plant(bi, bp)).max() < 1 - 1e-9
        jury = (bp < 2) and (2 * bp + bi < 4)
        margin = min(abs(bp - 2), abs(2 * bp + bi - 4))
        if margin > 1e-3:
            assert stable == jury, (bi, bp)


def test_integrating_loop_simulation_matches_roots():
    for bi, bp in ((0.1, 0.5), (0.3, 0.3), (0.5, 1.9)):
        s = L.simulate_integrating_loop(bi, bp, T=600)
        rho = np.abs(L.char_roots_integrating_plant(bi, bp)).max()
        assert s[-1] < 1e-6 if rho < 0.97 else True


def test_fixed_c_equilibrium_scaling():
    """Constant drift force s and penalty c * kappa * theta^2 / 2: Adam's fixed point theta* = s / (kappa c),
    independent of lr, so D* = theta*^2 scales as c^-2."""
    def run(c, lr):
        th, m, v = 0.0, 0.0, 0.0
        for t in range(1, 200_001):
            g = -1.0 + c * 0.5 * th
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            th -= lr * (m / (1 - 0.9 ** t)) / (math.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        return th
    for c in (1.0, 2.0):
        for lr in (1e-3, 3e-4):
            assert abs(run(c, lr) - 2.0 / c) < 0.02 * (2.0 / c)


def _load_ref():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("ttr_ref_readonly", REF_V3)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v3_replay_matches_reference_controller():
    """s6_lib Ctl('v3') reproduces dual_reference_v3 (controller_step of the reviewed launcher) step by step."""
    if not REF_V3.exists():
        print("  (reference launcher not found; skipped)")
        return
    ref = _load_ref()
    spec = {"name": "dual_reference_v3", "target": 7.7e-4, "k": 1.0, "window": 10, "c_init": 1e-4, "c_min": 1e-4,
            "c_max": 100.0, "c_act": 3.0, "delta": 0.05}
    rng = np.random.default_rng(1)
    for rep in range(20):
        devs = 7.7e-4 * np.exp(np.cumsum(rng.normal(0.02, 0.3, 400)) * 0.1) * np.exp(rng.normal(0, 0.6, 400)) * 0.3
        c, active, hist = spec["c_init"], False, []
        mine = L.Ctl("v3", target=spec["target"], c0=1e-4, c_min=1e-4, c_max=100.0, window=10, c_act=3.0, delta=0.05)
        for d in devs:
            hist.append(float(d))
            _, c, active = ref.controller_step(c, active, hist, spec)
            assert abs(mine.step(d) - c) <= 1e-12 * max(1.0, c)


def test_v2_and_ziegler_formulas():
    v2 = L.Ctl("v2", target=1.0, c0=1.0, c_min=1e-4, c_max=1e4, window=1)
    assert abs(v2.step(1.5) - math.exp(0.2)) < 1e-12           # clipped error +0.2
    z = L.Ctl("ziegler", target=1.0, c0=1.0, c_max=1e4, window=1)
    assert abs(z.step(1.1) - 1.01) < 1e-12                      # beta (1 + 0.1 * 0.1)
    w = L.Ctl("v2", target=1.0, c0=1.0, c_min=1e-4, c_max=1e4, window=2)
    w.step(3.0)
    c_before = w.c
    w.step(0.5)                                                  # D_hat = 1.75 > 1 but latest 0.5 < 1: frozen
    assert w.c == c_before and w.frozen == 1


def test_anti_windup_static_plant_converges():
    """Correction from the independent check: on a static plant with W = 10 and small-signal kb = 2 the plain integral
    law cycles, but v2 / v3 WITH the sign-agreement anti-windup rule converge; a one-update delay restores a cycle."""
    for kind in ("v2", "v3"):
        aw = L.relay_static_plant(kind, True)[-500:]
        no = L.relay_static_plant(kind, False)[-500:]
        d1 = L.relay_static_plant(kind, True, delay=1)[-500:]
        assert np.ptp(aw) < 1e-9 and abs(aw.mean()) < 1e-6
        assert np.ptp(no) > 0.3
        assert np.ptp(d1) > 0.1


def test_windowed_pi_on_integrating_plant():
    """W = 1 agrees with the closed form; W = 10 shrinks the PI region (bkI 0.1, bkP 0.5 becomes unstable) and makes
    pure integral control unstable rather than marginal."""
    assert abs(L.radius_windowed_pi_integrating(0.1, 0.5, 1) - np.abs(L.char_roots_integrating_plant(0.1, 0.5)).max()) < 1e-9
    assert L.radius_windowed_pi_integrating(0.1, 0.5, 10) > 1.0
    assert L.radius_windowed_pi_integrating(0.1, 0.0, 10) > 1.0
    assert L.radius_windowed_pi_integrating(0.01, 0.3, 10) < 1.0


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e))
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
