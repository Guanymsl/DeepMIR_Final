"""Tests for reward_time_weights_v2.py. Run: python test_reward_time_weights_v2.py (CPU only, no pytest).

Prints PASS/FAIL per check (and INFO lines with measured numbers); exits 1 on any failure.
"""
import importlib.util
import os
import statistics
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reward_time_weights_v2 as RT  # noqa: E402  (puts ../vendor and . on sys.path)
import weighted_projection as WP  # noqa: E402
import credit_codex_worktree as V  # noqa: E402

torch.set_default_dtype(torch.float64)
FAILS, PASSES = [], []
GS, TS = (2, 4, 8), (5, 30)
TAIL_SPEC = {"kind": "tail", "edge_seconds": 24, "tail_weight": 0.25}


def check(name, ok, detail=""):
    (PASSES if ok else FAILS).append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def info(msg):
    print(f"INFO  {msg}")


def load_phase2_reward_weights():
    path = HERE.parents[1] / "local_phase2_2026-12-13" / "patches" / "reward_time_weights.py"
    spec = importlib.util.spec_from_file_location("reward_time_weights_phase2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tail_v(T, w=0.25):
    """Phase II tail weights: 1 before the last fifth (24 of 30 s), w after (5 bins: last 1)."""
    v = torch.ones(T)
    v[T - max(1, T // 5):] = w
    return v


def random_v(g, T):
    v = torch.rand(T, generator=g)
    v[0] = 1.
    return v


def random_mask(g, G, T, kind):
    m = torch.ones(G, T, dtype=torch.bool)
    if kind == "lengths":
        n = torch.randint(1, T + 1, (G,), generator=g)
        m = torch.arange(T)[None] < n[:, None]
    elif kind == "holes":
        m = torch.rand(G, T, generator=g) < 0.7
        m[torch.arange(G), torch.randint(0, T, (G,), generator=g)] = True
    elif kind == "missing_tail":
        m[1::2, T - max(1, T // 5):] = False
    elif kind == "missing_head":
        m[1::2, :max(1, T // 10)] = False
    m[:, 0] |= ~m.any(-1)  # every clip keeps a valid bin
    return m


def random_mass(g, G, T, kind):
    if kind == "uniform":
        return None
    if kind == "shared":
        return (0.3 + torch.rand(1, T, generator=g)).expand(G, T)
    return 0.2 + 1.6 * torch.rand(G, T, generator=g)


MASKS = ("full", "lengths", "holes", "missing_tail", "missing_head")
MASSES = ("uniform", "shared", "hetero")


def test_constant_reward_gives_zero_credit():
    worst = {"scaled": 0., "aggregation_only": 0., "local_only": 0.}
    literal = {}
    n, case = 0, 0
    for G in GS:
        for T in TS:
            for mk in MASKS:
                for ms in MASSES:
                    for vk in ("tail", "random"):
                        for c in (-3., 0.7, 12.):
                            case += 1
                            g = torch.Generator().manual_seed(case)
                            mask = random_mask(g, G, T, mk)
                            mass = random_mass(g, G, T, ms)
                            v = tail_v(T) if vk == "tail" else random_v(g, T)
                            r = torch.full((G, T), c)
                            r[~mask] = float("nan")
                            for mode in worst:
                                w, s = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, local_mode=mode)
                                worst[mode] = max(worst[mode], float(s["global_advantage"].abs().max()),
                                                  float(s["local_advantage"].abs().max()),
                                                  float((w - 0.5)[mask].abs().max()))
                            _, s = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, local_mode="scaled_literal")
                            key = (mk, ms, vk)
                            literal[key] = max(literal.get(key, 0.), float(s["local_advantage"].abs().max()))
                            n += 1
    for mode, val in worst.items():
        check(f"constant raw reward -> |a|, |local|, |w-1/2| ~ 0 for every mask/mass ({mode})", val < 1e-8,
              f"{n} cases, max {val:.1e}")
    info("literal l0 = v r / kappa_i - R_i, constant reward, max |local| (tail v): "
         + ", ".join(f"{mk}/{ms} {literal[(mk, ms, 'tail')]:.2e}" for mk in MASKS for ms in MASSES))
    info("literal, random v: " + ", ".join(f"{mk}/{ms} {literal[(mk, ms, 'random')]:.2e}"
                                           for mk in MASKS for ms in MASSES))
    check("literal formula: zero only where kappa_i agree on shared bins (full or missing-tail, uniform mass, tail v), "
          "leaks the reward level otherwise (missing head)",
          literal[("full", "uniform", "tail")] < 1e-8 and literal[("missing_tail", "uniform", "tail")] < 1e-8
          and literal[("missing_head", "uniform", "tail")] > 1e-3)


def test_085_vs_100_case():
    P2 = load_phase2_reward_weights()
    T = 30
    v = tail_v(T)
    for G in (2, 4):
        mask = random_mask(None, G, T, "missing_tail")  # odd rows lack the last 6 s
        r = torch.ones(G, T)
        r_p2 = P2.apply_reward_time_weights(r, TAIL_SPEC)  # Phase II: v_t r_it after aggregation
        w0, s0 = V.credit_weights(r_p2, mask=mask, method="double_centered")
        w1, s1 = RT.credit_weights_time_weighted(r, v, mask=mask)
        info(f"G={G}, raw reward 1 everywhere: Phase II R = {[round(float(x), 4) for x in s0['global_reward']]}, "
             f"a = {[round(float(x), 4) for x in s0['global_advantage']]}, w range "
             f"[{float(w0[mask].min()):.3f}, {float(w0[mask].max()):.3f}]; v2 R = "
             f"{[round(float(x), 4) for x in s1['global_reward']]}, kappa = "
             f"{[round(float(x), 4) for x in s1['kappa']]}")
        check(f"0.85/1.00 case (G={G}): Phase II has spurious advantage, v2 has none",
              abs(float(s0["global_reward"][0]) - 0.85) < 1e-12 and abs(float(s0["global_reward"][1]) - 1.) < 1e-12
              and float(s0["global_advantage"].abs().min()) > 0.9
              and float(s1["global_advantage"].abs().max()) < 1e-8 and float((w1 - .5)[mask].abs().max()) < 1e-8)


def test_full_masks_equal_phase2_up_to_eps():
    worst_exact, n = 0., 0
    for G in GS:
        for T in TS:
            for ms in ("uniform", "shared"):
                for seed in range(20):
                    g = torch.Generator().manual_seed(500 + 100 * G + T + seed + (1000 if ms == "shared" else 0))
                    mass = random_mass(g, G, T, ms)
                    v = tail_v(T) if seed % 2 else random_v(g, T)
                    r = torch.randn(G, T, generator=g) * 10 ** float(-3 * torch.rand(1, generator=g))
                    q = V.normalized_mass(torch.ones(G, T, dtype=torch.bool), mass)
                    kappa = float((q * v).sum(-1)[0])
                    for lam in (0.5, 1., 2.):
                        w0, s0 = V.credit_weights(r * v, mass=mass, method="double_centered", strength=lam)
                        w1, s1 = RT.credit_weights_time_weighted(r, v, mass=mass, strength=lam, eps=1e-4 / kappa)
                        scale = max(1., float(s0["local_advantage"].abs().max()))
                        worst_exact = max(worst_exact, float((w0 - w1).abs().max()),
                                          float((s0["local_advantage"] - s1["local_advantage"]).abs().max()) / scale,
                                          float((s0["global_advantage"] - s1["global_advantage"]).abs().max()))
                        n += 1
    check("full equal-length clips: v2 with eps' = 1e-4/kappa == Phase II patch + vendor double_centered",
          worst_exact < 1e-12, f"{n} cases, max diff {worst_exact:.1e}")
    # the default eps (1e-4 in both) differs only through kappa * 1e-4 vs 1e-4 in the denominator
    v = tail_v(30)
    kappa = float(v.mean())
    for sd in (1., 0.1, 0.01, 0.001):
        diffs, rel = [], []
        for seed in range(200):
            g = torch.Generator().manual_seed(seed)
            r = sd * torch.randn(4, 30, generator=g)
            w0, s0 = V.credit_weights(r * v, method="double_centered")
            w1, s1 = RT.credit_weights_time_weighted(r, v)
            diffs.append(float((w0 - w1).abs().max()))
            std_p2 = float(s0["global_reward"].std(unbiased=False))
            rel.append((1 - kappa) * 1e-4 / (std_p2 + kappa * 1e-4))
        info(f"default eps, per-second reward sd {sd:g} (G=4, T=30, tail v, kappa={kappa}): max|w_v2 - w_PhaseII| "
             f"median {statistics.median(diffs):.1e}, max {max(diffs):.1e}; predicted relative advantage change "
             f"(1-kappa) eps / (std(R') + kappa eps) median {statistics.median(rel):.1e}")
    check("kappa for the 24 s / 0.25 tail = 25.5 / 30", abs(kappa - 25.5 / 30) < 1e-15, f"kappa = {kappa}")


def test_scale_and_shift_invariance():
    worst_scale, worst_shift, lit_shift, n = 0., 0., 0., 0
    eps_scale = {1e-3: 0., 7.: 0., 1e3: 0.}
    for G in GS:
        for T in TS:
            for mk in ("full", "lengths", "holes", "missing_head"):
                for seed in range(8):
                    g = torch.Generator().manual_seed(7000 + 100 * G + 10 * T + seed + 13 * MASKS.index(mk))
                    mask = random_mask(g, G, T, mk)
                    mass = random_mass(g, G, T, "hetero")
                    v = tail_v(T) if seed % 2 else random_v(g, T)
                    r = torch.randn(G, T, generator=g)
                    for mode in ("scaled", "aggregation_only", "local_only"):
                        w0, _ = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, local_mode=mode, eps=0.)
                        wd, _ = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, local_mode=mode)
                        for c in (1e-3, 7., 1e3):
                            w1, _ = RT.credit_weights_time_weighted(c * r, v, mask=mask, mass=mass, local_mode=mode, eps=0.)
                            worst_scale = max(worst_scale, float((w0 - w1).abs().max()))
                            w2, _ = RT.credit_weights_time_weighted(c * r, v, mask=mask, mass=mass, local_mode=mode)
                            eps_scale[c] = max(eps_scale[c], float((wd - w2).abs().max()))
                        for b in (-5., 3.3):
                            w3, _ = RT.credit_weights_time_weighted(r + b, v, mask=mask, mass=mass, local_mode=mode)
                            worst_shift = max(worst_shift, float((wd - w3).abs().max()))
                    w0, _ = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, local_mode="scaled_literal")
                    w3, _ = RT.credit_weights_time_weighted(r + 3.3, v, mask=mask, mass=mass, local_mode="scaled_literal")
                    lit_shift = max(lit_shift, float((w0 - w3).abs().max()))
                    n += 1
    check("scale invariance r -> c r (eps = 0), heterogeneous masks/masses", worst_scale < 1e-12,
          f"{n} groups x 3 modes x 3 scales, max diff {worst_scale:.1e}")
    check("shift invariance r -> r + b (default eps)", worst_shift < 1e-12, f"max diff {worst_shift:.1e}")
    info("with the default eps (unit-sd rewards), max |w(c r) - w(r)| by c: "
         + ", ".join(f"c={c:g} {d:.1e}" for c, d in eps_scale.items()))
    info(f"literal formula is not shift invariant under heterogeneous masks: max |w(r+3.3) - w(r)| = {lit_shift:.2e}")


def test_unit_weights_reduce_to_vendor():
    worst_v, worst_w, n = 0., 0., 0
    for G in GS:
        for T in TS:
            for seed in range(20):
                g = torch.Generator().manual_seed(9000 + 100 * G + T + seed)
                ones = torch.ones(T)
                mass = random_mass(g, G, T, "uniform" if seed % 2 else "shared")
                r = torch.randn(G, T, generator=g)
                w0, s0 = V.credit_weights(r, mass=mass, method="double_centered", strength=1.5)
                for mode in RT.TIME_LOCAL_MODES:
                    w1, s1 = RT.credit_weights_time_weighted(r, ones, mass=mass, strength=1.5, local_mode=mode)
                    worst_v = max(worst_v, float((w0 - w1).abs().max()),
                                  float((s0["local_advantage"] - s1["local_advantage"]).abs().max()))
                mask = random_mask(g, G, T, ("lengths", "holes", "missing_head")[seed % 3])
                hmass = random_mass(g, G, T, "hetero")
                w2, _ = WP.credit_weights_weighted(r, mask=mask, mass=hmass, strength=1.5)
                w3, _ = RT.credit_weights_time_weighted(r, ones, mask=mask, mass=hmass, strength=1.5)
                worst_w = max(worst_w, float((w2 - w3).abs().max()))
                n += 1
    check("v = 1: all modes == vendor credit_weights(double_centered), full masks", worst_v < 1e-12,
          f"{n} groups, max diff {worst_v:.1e}")
    check("v = 1, any masks/masses: == credit_weights_weighted", worst_w < 1e-12, f"max diff {worst_w:.1e}")


def test_aggregation_only_keeps_tail_credit():
    T = 30
    v = tail_v(T)
    tail = v < 1
    worst_dir, worst_row, worst_scaled = 0., 0., 0.
    ratio = {"vendor A6": [], "aggregation_only": [], "scaled": [], "local_only": []}
    for seed in range(200):
        g = torch.Generator().manual_seed(seed)
        r = torch.randn(8, T, generator=g)
        rbar = r.mean(0, keepdim=True)
        _, s0 = V.credit_weights(r, method="double_centered")
        d1 = float(s0["global_reward"].std(unbiased=False)) + 1e-4
        _, sa = RT.credit_weights_time_weighted(r, v, local_mode="aggregation_only")
        _, ss = RT.credit_weights_time_weighted(r, v, local_mode="scaled")
        _, sl = RT.credit_weights_time_weighted(r, v, local_mode="local_only")
        dv, kappa = float(sa["denom"]), float(sa["kappa"][0])
        worst_dir = max(worst_dir, float((sa["local_advantage"] * dv - s0["local_advantage"] * d1).abs().max()))
        dev = sa["combined_credit"] - (r - rbar) / dv          # lambda = 1
        worst_row = max(worst_row, float((dev.amax(-1) - dev.amin(-1)).abs().max()))
        worst_scaled = max(worst_scaled, float((ss["combined_credit"] - v * (r - rbar) / (kappa * dv)).abs().max()))
        a6 = s0["global_advantage"][:, None] + s0["local_advantage"]
        for k, a in (("vendor A6", a6), ("aggregation_only", sa["combined_credit"]), ("scaled", ss["combined_credit"]),
                     ("local_only", sl["combined_credit"])):
            spread = a - a.mean(0, keepdim=True)              # per-bin credit differences within the group
            ratio[k].append(float(spread[:, tail].square().mean().sqrt() / spread[:, ~tail].square().mean().sqrt()))
    check("aggregation_only: local credit direction is v-independent (l * denom == vendor l * denom)",
          worst_dir < 1e-12, f"max {worst_dir:.1e}")
    check("aggregation_only, lambda=1: a_it - (r_it - rbar_t)/s is constant within each clip", worst_row < 1e-12,
          f"max spread {worst_row:.1e}")
    check("scaled, lambda=1: a_it == v_t (r_it - rbar_t) / (kappa s) exactly", worst_scaled < 1e-12,
          f"max {worst_scaled:.1e}")
    info("tail/head RMS of per-bin credit spread a_it - mean_j a_jt at lambda=1 (G=8, T=30, iid rewards, "
         "200 groups), median [min, max]: " + "; ".join(
             f"{k} {statistics.median(x):.3f} [{min(x):.3f}, {max(x):.3f}]" for k, x in ratio.items()))
    check("aggregation_only does not reduce tail credit; scaled does",
          abs(statistics.median(ratio["aggregation_only"]) - statistics.median(ratio["vendor A6"])) < 0.1
          and statistics.median(ratio["scaled"]) < 0.5)


def test_heterogeneous_constraints_and_solvers():
    worst_c, worst_s, box, fb, n, case = 0., 0., [], 0, 0, 0
    for G in GS:
        for T in TS:
            for mk in ("lengths", "holes", "missing_tail", "missing_head"):
                for seed in range(8):
                    case += 1
                    g = torch.Generator().manual_seed(12000 + case)
                    mask = random_mask(g, G, T, mk)
                    mass = random_mass(g, G, T, "hetero")
                    v = tail_v(T) if seed % 2 else random_v(g, T)
                    r = torch.randn(G, 1, generator=g) + 0.5 * torch.randn(G, T, generator=g)
                    w, s = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass)
                    worst_c = max(worst_c, s["local_row_residual"], s["local_column_residual"])
                    wa, _ = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, solver="alternating")
                    worst_s = max(worst_s, float((w - wa).abs().max()))
                    _, sb = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, mapping="box")
                    fb += sb["box_fallback"]
                    if not sb["box_fallback"]:
                        box.append(max(sb["mapped_row_residual"], sb["mapped_column_residual"]))
                    n += 1
    check("heterogeneous masks/masses: local credit meets both constraints", worst_c < 1e-12,
          f"{n} groups, max {worst_c:.1e}")
    check("direct and alternating solvers give the same weights", worst_s < 1e-10, f"max {worst_s:.1e}")
    check("box mapping: converged groups meet constraints after mapping", len(box) > 0 and max(box) <= WP.WBOX_TOL,
          f"{len(box)} converged, {fb} fallbacks, max {max(box):.1e}")


def test_local_only_mode():
    """local_only: vendor R and global advantage (v unused), local credit P(v * P(l0)) only."""
    worst_unit, worst_ag, worst_a3, worst_res, n, case = 0., 0., 0., 0., 0, 0
    for G in GS:
        for T in TS:
            for mk in MASKS:
                for ms in MASSES:
                    for seed in range(3):
                        case += 1
                        g = torch.Generator().manual_seed(20000 + case)
                        mask = random_mask(g, G, T, mk)
                        mass = random_mass(g, G, T, ms)
                        v = tail_v(T) if seed % 2 else random_v(g, T)
                        r = torch.randn(G, 1, generator=g) + torch.randn(G, T, generator=g)
                        r[~mask] = float("nan")
                        _, s0 = V.credit_weights(r, mask=mask, mass=mass, method="double_centered", strength=1.)
                        _, s1 = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, local_mode="local_only")
                        worst_ag = max(worst_ag, float((s0["global_advantage"] - s1["global_advantage"]).abs().max()),
                                       float((s0["global_reward"] - s1["global_reward"]).abs().max()))
                        worst_res = max(worst_res, s1["local_row_residual"], s1["local_column_residual"])
                        w3, _ = V.credit_weights(r, mask=mask, mass=mass, method="standard")
                        wl, _ = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, local_mode="local_only",
                                                                strength=0.)
                        worst_a3 = max(worst_a3, float((w3 - wl).abs().max()))
                        if mk == "full" and ms != "hetero":
                            w0, s0 = V.credit_weights(r, mask=mask, mass=mass, method="double_centered", strength=1.5)
                            w1, s1 = RT.credit_weights_time_weighted(r, torch.ones(T), mask=mask, mass=mass,
                                                                     local_mode="local_only", strength=1.5)
                            worst_unit = max(worst_unit, float((w0 - w1).abs().max()),
                                             float((s0["local_advantage"] - s1["local_advantage"]).abs().max()))
                        n += 1
    check("local_only, v = 1: == vendor double_centered (full masks, shared mass)", worst_unit < 1e-12,
          f"max diff {worst_unit:.1e}")
    check("local_only: R and global advantage == vendor for any v, masks, masses", worst_ag < 1e-12,
          f"{n} groups, max diff {worst_ag:.1e}")
    check("local_only, lambda = 0: == A3 (vendor method='standard')", worst_a3 < 1e-12, f"max diff {worst_a3:.1e}")
    check("local_only: row/column residuals of local credit < 1e-10 (heterogeneous masks/masses)",
          worst_res < 1e-10, f"max {worst_res:.1e}")


def test_input_validation():
    r = torch.randn(3, 5)
    mask = torch.ones(3, 5, dtype=torch.bool)
    mask[0, 3:] = False
    bad = [(torch.tensor([1., 1., 1., 0., 0.]), mask), (torch.ones(4), None), (torch.tensor([1., -1, 1, 1, 1]), None)]
    ok = True
    for v, m in bad[1:]:
        try:
            RT.credit_weights_time_weighted(r, v, mask=m)
            ok = False
        except ValueError:
            pass
    v, m = bad[0]
    m2 = m.clone()
    m2[0, :3] = False
    m2[0, 3] = True  # clip 0 only valid where v = 0 -> kappa_0 = 0
    try:
        RT.credit_weights_time_weighted(r, v, mask=m2)
        ok = False
    except ValueError:
        pass
    check("rejects bad v shape, negative v, and a clip with kappa_i = 0", ok)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(f"--- {name}")
            try:
                fn()
            except Exception as exc:  # report and continue
                check(f"{name} raised {type(exc).__name__}: {exc}", False)
    print(f"\n{len(PASSES)} PASS, {len(FAILS)} FAIL")
    sys.exit(1 if FAILS else 0)
