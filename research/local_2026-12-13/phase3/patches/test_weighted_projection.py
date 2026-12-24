"""Tests for weighted_projection.py. Run: python test_weighted_projection.py (CPU only, no pytest).

Prints PASS/FAIL per check (and INFO lines with measured numbers); exits 1 on any failure.
"""
import importlib.util
import os
import statistics
import sys
import warnings
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import weighted_projection as WP  # noqa: E402  (puts ../vendor on sys.path)
import credit_codex_worktree as V  # noqa: E402

torch.set_default_dtype(torch.float64)
FAILS, PASSES = [], []
GS, TS = (2, 4, 8), (5, 30)


def check(name, ok, detail=""):
    (PASSES if ok else FAILS).append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def info(msg):
    print(f"INFO  {msg}")


def load_pnstable():
    path = HERE.parents[1] / "local_phase2_2026-12-13" / "patches" / "credit_position_shape.py"
    spec = importlib.util.spec_from_file_location("pnstable_phase2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def random_mask(g, G, T, kind):
    if kind == "full":
        return torch.ones(G, T, dtype=torch.bool)
    if kind == "lengths":  # unequal lengths: valid prefix of random length
        n = torch.randint(1, T + 1, (G,), generator=g)
        return torch.arange(T)[None] < n[:, None]
    m = torch.rand(G, T, generator=g) < 0.7  # holes anywhere
    m[torch.arange(G), torch.randint(0, T, (G,), generator=g)] = True
    return m


def random_mass(g, G, T, kind):
    if kind == "uniform":
        return None
    if kind == "shared":
        return (0.3 + torch.rand(1, T, generator=g)).expand(G, T)
    return 0.2 + 1.6 * torch.rand(G, T, generator=g)  # heterogeneous: clip-specific mass


def explicit_double_centering(x, q):
    x = x - x.mean(0, keepdim=True)
    return x - (q * x).sum(-1, keepdim=True)


def test_reduction_to_double_centering():
    worst_p, worst_w, n = 0., 0., 0
    for G in GS:
        for T in TS:
            for seed in range(40):
                g = torch.Generator().manual_seed(1000 * G + 10 * T + seed)
                mass = random_mass(g, G, T, "uniform" if seed % 2 else "shared")
                q = V.normalized_mass(torch.ones(G, T, dtype=torch.bool), mass)
                x = torch.randn(G, T, generator=g)
                worst_p = max(worst_p, float((WP.weighted_projection(x, q) - explicit_double_centering(x, q)).abs().max()))
                r = torch.randn(G, T, generator=g) * (0.01 + torch.rand(1, generator=g))
                for norm in ("global", "position"):
                    for lam in (0.5, 1.0, 3.0):
                        w0, s0 = V.credit_weights(r, mass=mass, method="double_centered", strength=lam,
                                                  normalization=norm)
                        w1, s1 = WP.credit_weights_weighted(r, mass=mass, strength=lam, normalization=norm)
                        worst_w = max(worst_w, float((w0 - w1).abs().max()),
                                      float((s0["local_advantage"] - s1["local_advantage"]).abs().max()))
                        n += 1
    check("equal q: projection == column-centre then row-centre", worst_p < 1e-12, f"max diff {worst_p:.1e}")
    check("equal q: credit_weights_weighted == vendor double_centered (global+position)",
          worst_w < 1e-12, f"{n} cases, max diff {worst_w:.1e}")
    # identical partial mask in every row (q still column-constant on the support)
    worst = 0.
    for seed in range(40):
        g = torch.Generator().manual_seed(seed)
        G, T = (4, 30) if seed % 2 else (8, 5)
        mask = random_mask(g, 1, T, "holes").expand(G, T)
        r = torch.randn(G, T, generator=g)
        r[~mask] = float("nan")
        for norm in ("global", "position"):
            w0, _ = V.credit_weights(r, mask=mask, method="double_centered", normalization=norm)
            w1, _ = WP.credit_weights_weighted(r, mask=mask, normalization=norm)
            worst = max(worst, float((w0 - w1).abs().max()))
    check("identical partial mask in all rows == vendor", worst < 1e-12, f"max diff {worst:.1e}")


def test_position_shape_reduction():
    P2 = load_pnstable()
    worst = 0.
    for G in GS:
        for T in TS:
            for seed in range(20):
                g = torch.Generator().manual_seed(77 + 100 * G + T + 7 * seed)
                mass = random_mass(g, G, T, "uniform" if seed % 2 else "shared")
                r = torch.randn(G, T, generator=g)
                w0, s0 = P2.credit_weights(r, mass=mass, method="double_centered", normalization="position_shape")
                w1, s1 = WP.credit_weights_weighted(r, mass=mass, normalization="position_shape")
                worst = max(worst, float((w0 - w1).abs().max()),
                            float((s0["local_advantage"] - s1["local_advantage"]).abs().max()))
    check("equal q: position_shape == Phase II PNstable", worst < 1e-12, f"max diff {worst:.1e}")


def test_random_direct_vs_alternating():
    worst_c, worst_agree, worst_kkt, worst_idem, worst_opt, n, iters, slow = 0., 0., 0., 0., 0., 0, [], 0
    case = 0
    for G in GS:
        for T in TS:
            for mk in ("full", "lengths", "holes"):
                for mass_kind in ("uniform", "shared", "hetero"):
                    for seed in range(12):
                        case += 1
                        g = torch.Generator().manual_seed(31337 + case)
                        mask = random_mask(g, G, T, mk)
                        q = V.normalized_mass(mask, random_mass(g, G, T, mass_kind))
                        x = torch.randn(G, T, generator=g) * 3
                        lp, mu, nu = WP.weighted_projection(x, q, return_shifts=True)
                        worst_c = max(worst_c, *WP.credit_residuals(lp, q))
                        sup = q > 0
                        worst_kkt = max(worst_kkt, float(torch.where(sup, x - lp - mu[:, None] - nu, 0).abs().max()))
                        worst_idem = max(worst_idem, float((WP.weighted_projection(lp, q) - lp).abs().max()))
                        la, it = WP.weighted_projection_alternating(x, q, tol=1e-14, max_iter=50000)
                        iters.append(it)
                        slow += it == 50000
                        worst_agree = max(worst_agree, float((la - lp).abs().max()))
                        # optimality against random feasible points
                        d0 = float((q * (x - lp).square()).sum())
                        for _ in range(3):
                            y = lp + WP.weighted_projection(torch.randn(G, T, generator=g), q)
                            worst_opt = max(worst_opt, d0 - float((q * (x - y).square()).sum()))
                        n += 1
    check("random masks/masses: direct projection satisfies both constraints", worst_c < 1e-12,
          f"{n} cases, max residual {worst_c:.1e}")
    check("random: KKT form l = l0 - mu_i - nu_t on support", worst_kkt < 1e-12, f"max {worst_kkt:.1e}")
    check("random: projection idempotent", worst_idem < 1e-12, f"max {worst_idem:.1e}")
    check("random: no random feasible point is closer (q-norm)", worst_opt <= 1e-12, f"max gain {worst_opt:.1e}")
    check("random: alternating projections agree with direct solve", worst_agree < 1e-10 and slow == 0,
          f"max diff {worst_agree:.1e}; iterations median {statistics.median(iters):.0f}, max {max(iters)}, "
          f"hit cap {slow}")


def test_codex_counterexample():
    """Full masks, clip-specific temporal mass: vendor double centring / PN / PNstable break the
    column constraint; the weighted projection must keep it < 1e-10."""
    P2 = load_pnstable()
    old = {"double_centered/global": [], "double_centered/position": [], "PNstable": []}
    old_unw = {k: [] for k in old}
    new = {"global": [], "position": [], "position_shape": []}
    rows = []
    for G in GS:
        for T in TS:
            for seed in range(30):
                g = torch.Generator().manual_seed(4242 + 1000 * G + 10 * T + seed)
                mass = random_mass(g, G, T, "hetero")
                r = torch.randn(G, T, generator=g)
                q = V.normalized_mass(torch.ones(G, T, dtype=torch.bool), mass)
                for key, (mod, norm) in {"double_centered/global": (V, "global"),
                                         "double_centered/position": (V, "position"),
                                         "PNstable": (P2, "position_shape")}.items():
                    _, s = mod.credit_weights(r, mass=mass, method="double_centered", normalization=norm)
                    loc = s["local_advantage"].double()
                    old[key].append(WP.credit_residuals(loc, q)[1])
                    old_unw[key].append(float(loc.sum(0).abs().max()))
                    rows.append(WP.credit_residuals(loc, q)[0])
                for norm in new:
                    _, s = WP.credit_weights_weighted(r, mass=mass, normalization=norm)
                    new[norm].append(max(s["local_row_residual"], s["local_column_residual"]))
    for key in old:
        info(f"heterogeneous mass, full masks, {key}: q-weighted column residual max {max(old[key]):.3f} "
             f"median {statistics.median(old[key]):.3f}; unweighted column sum max {max(old_unw[key]):.3f}")
    info(f"  (their q-weighted row residual stays max {max(rows):.1e})")
    check("counterexample reproduces: old centring breaks the column constraint",
          min(max(v) for v in old.values()) > 1e-3)
    for norm, v in new.items():
        check(f"counterexample: weighted {norm} row+column residual < 1e-10", max(v) < 1e-10,
              f"{len(v)} cases, max {max(v):.1e}")
    # realistic heterogeneity: per-clip frame counts give slightly different frame_mass rows
    T = 30
    mass = torch.stack([V.frame_mass(T, f, duration=30.) for f in (750, 751, 757, 763)]).double()
    r = torch.randn(4, T, generator=torch.Generator().manual_seed(5))
    q = V.normalized_mass(torch.ones(4, T, dtype=torch.bool), mass)
    _, s = V.credit_weights(r, mass=mass, method="double_centered")
    _, s1 = WP.credit_weights_weighted(r, mass=mass)
    info(f"frame counts 750/751/757/763 (frame_mass rows differ): vendor q-column residual "
         f"{WP.credit_residuals(s['local_advantage'], q)[1]:.1e}, weighted {s1['local_column_residual']:.1e}, "
         f"max |w diff| {float((V.credit_weights(r, mass=mass, method='double_centered')[0] - WP.credit_weights_weighted(r, mass=mass)[0]).abs().max()):.1e}")
    check("frame-count heterogeneity: weighted column residual < 1e-10", s1["local_column_residual"] < 1e-10)


def test_mask_semantics():
    G, T = 4, 6
    r = torch.randn(G, T, generator=torch.Generator().manual_seed(3))
    mask = torch.ones(G, T, dtype=torch.bool)
    mask[1:, 2] = False      # bin 2: only sample 0 valid
    mask[:, 4] = False       # bin 4: nobody valid
    r[~mask] = float("nan")
    mass = 0.5 + torch.rand(G, T, generator=torch.Generator().manual_seed(4))
    w, s = WP.credit_weights_weighted(r, mask=mask, mass=mass, normalization="position")
    loc = s["local_advantage"]
    check("single valid sample in a bin -> local credit 0 there", abs(float(loc[0, 2])) < 1e-12,
          f"l = {float(loc[0, 2]):.1e}")
    check("bin without valid samples dropped (w = 0, finite everywhere)",
          bool(torch.isfinite(w).all()) and float(w[:, 4].abs().max()) == 0.)
    check("masked case satisfies both constraints",
          max(s["local_row_residual"], s["local_column_residual"]) < 1e-12)
    # disconnected support: two blocks of samples on disjoint bins (gauge per component)
    mask = torch.zeros(4, 6, dtype=torch.bool)
    mask[:2, :3] = True
    mask[2:, 3:] = True
    x = torch.randn(4, 6, generator=torch.Generator().manual_seed(9))
    q = V.normalized_mass(mask)
    lp = WP.weighted_projection(x, q)
    la, _ = WP.weighted_projection_alternating(x, q)
    check("disconnected support: direct == alternating, constraints hold",
          float((lp - la).abs().max()) < 1e-12 and max(WP.credit_residuals(lp, q)) < 1e-12)


def test_feasibility_and_box():
    # group std: |a_i| <= sqrt(G - 1) < L for G <= 26 (one-outlier worst case)
    for G, expect_ok in ((26, True), (27, False)):
        r = torch.zeros(G, 30)
        r[0] += 1.
        _, s = WP.credit_weights_weighted(r, mapping="box")
        amax = float(s["global_advantage"].abs().max())
        check(f"G={G} one-outlier: max|a|={amax:.4f} {'<' if expect_ok else '>='} 5, box "
              f"{'used' if expect_ok else 'falls back'}",
              (amax < 5) == expect_ok and s["box_fallback"] == (not expect_ok))
    r = torch.zeros(27, 30)
    r[0] += 1.
    r += 0.3 * torch.randn(27, 30, generator=torch.Generator().manual_seed(0))
    r[0] += 2.
    _, s = WP.credit_weights_weighted(r, mapping="box", on_infeasible="clip_target")
    check("pooled/large-G target outside box: clip_target converges, row residual = |a| - (1-1e-6)L reported",
          not s["box_fallback"] and abs(s["mapped_row_residual"] - (float(s["global_advantage"].abs().max()) - 5 * (1 - 1e-6))) < 1e-8,
          f"max|a|={float(s['global_advantage'].abs().max()):.3f}, mapped row residual {s['mapped_row_residual']:.3f}")

    # residual after clip mapping, and the box mapping that removes it
    for norm in ("global", "position"):
        for kind in ("iid", "clip_correlated"):
            rr, rc, sat, box_res, fb = [], [], [], [], 0
            for seed in range(100):
                g = torch.Generator().manual_seed(seed)
                G = 4 if seed % 2 else 8
                mask = random_mask(g, G, 30, "lengths" if seed % 3 == 0 else "full")
                mass = random_mass(g, G, 30, "hetero")
                r = torch.randn(G, 30, generator=g)
                if kind == "clip_correlated":
                    r = torch.randn(G, 1, generator=g) + 0.5 * r
                _, s = WP.credit_weights_weighted(r, mask=mask, mass=mass, normalization=norm)
                rr.append(s["mapped_row_residual"])
                rc.append(s["mapped_column_residual"])
                sat.append(float(s["presaturation"]))
                _, sb = WP.credit_weights_weighted(r, mask=mask, mass=mass, normalization=norm, mapping="box")
                fb += sb["box_fallback"]
                if not sb["box_fallback"]:
                    box_res.append(max(sb["mapped_row_residual"], sb["mapped_column_residual"]))
            info(f"clip mapping, {norm}, {kind} rewards, lambda=1 (100 groups, G=4/8, T=30, hetero mass): "
                 f"presaturation median {statistics.median(sat):.3f} max {max(sat):.3f}; "
                 f"row residual median {statistics.median(rr):.2e} max {max(rr):.2e}; "
                 f"column residual median {statistics.median(rc):.2e} max {max(rc):.2e}")
            check(f"box mapping ({norm}, {kind}): converged groups have residual <= 1e-10",
                  len(box_res) > 0 and max(box_res) <= WP.WBOX_TOL,
                  f"{len(box_res)} converged, {fb} fallbacks, max {max(box_res) if box_res else float('nan'):.1e}")
    # no saturation -> clip mapping keeps the constraints exactly
    r = torch.randn(4, 30, generator=torch.Generator().manual_seed(1))
    _, s = WP.credit_weights_weighted(r, mass=random_mass(torch.Generator().manual_seed(2), 4, 30, "hetero"),
                                      strength=0.1)
    check("unsaturated clip mapping: mapped residuals < 1e-12",
          float(s["presaturation"]) == 0 and max(s["mapped_row_residual"], s["mapped_column_residual"]) < 1e-12)


def test_box_matches_vendor_joint():
    worst, n = 0., 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for G in GS:
            for seed in range(20):
                g = torch.Generator().manual_seed(900 + 10 * G + seed)
                T = 30
                m = V.frame_mass(T, 751 + seed, duration=30.).double().expand(G, T)  # shared row mass
                ag = torch.randn(G, generator=g)
                ag = ag - ag.mean()
                ag = 4 * ag / ag.abs().max()  # balanced targets strictly inside the box
                credit = ag[:, None] + 3 * torch.randn(G, T, generator=g)
                C0, i0 = V.joint_projection(credit, ag, m, 5.)
                q = m / m.sum(-1, keepdim=True)
                C1, i1 = WP.weighted_box_projection(credit, ag, q, 5.)
                if C0 is None or C1 is None:
                    continue
                worst = max(worst, float((C0 - C1).abs().max()))
                n += 1
        check("box projection == vendor joint_projection for shared row mass", n > 40 and worst < 1e-8,
              f"{n} groups, max diff {worst:.1e}")
        mass = random_mass(torch.Generator().manual_seed(1), 4, 30, "hetero")
        try:
            V.joint_projection(torch.randn(4, 30), torch.zeros(4), mass, 5.)
            refused = False
        except ValueError:
            refused = True
        check("vendor joint_projection refuses clip-specific mass (why the q-weighted box exists)", refused)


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
