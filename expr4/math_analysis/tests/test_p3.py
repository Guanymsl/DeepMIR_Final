"""Checks of the Phase 3 (eps mechanism) helpers and of the committed-data analysis. Run from the repo root:
python -m pytest expr4/math_analysis/tests/test_p3.py -q"""
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from math_analysis.real import eps_probe as EP  # noqa: E402
from math_analysis.real import adam_sim_measured as AS  # noqa: E402
from math_analysis import p3_eps_mechanism as P3  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "real" / "data"


def test_twoway_additive_and_pure_row():
    g = torch.Generator().manual_seed(0)
    r, c = torch.randn(6, 1, generator=g, dtype=torch.float64), torch.randn(1, 9, generator=g, dtype=torch.float64)
    tw = EP.twoway(r + c)
    assert abs(tw["row"] + tw["col"] - 1) < 1e-12
    tw = EP.twoway(r.expand(6, 9).clone())
    assert abs(tw["row"] - 1) < 1e-12 and abs(tw["col"]) < 1e-12
    assert EP.twoway(torch.ones(3, 4, dtype=torch.float64)) == {"row": None, "col": None}


def test_corr():
    a = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    assert abs(EP.corr(a, 2 * a + 1) - 1) < 1e-12 and abs(EP.corr(a, -a) + 1) < 1e-12
    assert EP.corr(a, torch.ones(4, dtype=torch.float64)) is None


def _acc_of(sv, mh, d):
    acc = EP.new_acc()
    EP.add(acc, sv, mh, d, b=(1 - 0.9) / (1 + 0.9), eps_ref=EP.EPS_REF)
    return acc


def test_accumulators_merge_and_finish():
    g = torch.Generator().manual_seed(1)
    n = 4000
    sv = 10 ** (-9 + 3 * torch.rand(n, generator=g, dtype=torch.float64))  # 1e-9 .. 1e-6, straddles eps
    sv[:5] = 0.0
    mh = torch.randn(n, generator=g, dtype=torch.float64) * sv
    d = torch.randn(n, generator=g, dtype=torch.float64)
    whole = _acc_of(sv, mh, d)
    part = _acc_of(sv[:1500], mh[:1500], d[:1500])
    EP.merge(part, _acc_of(sv[1500:], mh[1500:], d[1500:]))
    for k, v in whole.items():
        if isinstance(v, list):
            assert all(abs(a - b) <= 1e-9 * max(1.0, abs(a)) for a, b in zip(v, part[k]))
        else:
            assert abs(v - part[k]) <= 1e-9 * max(1.0, abs(v))
    f = EP.finish(whole)
    kr = EP.EPS_LIST.index(EP.EPS_REF)
    assert abs(f["u_norm_ratio_to_ref"][kr] - 1) < 1e-12 and abs(f["cos_to_ref"][kr] - 1) < 1e-12
    assert abs(f["drift_cf_ratio"][kr] - 1) < 1e-12
    # direct recomputation of the eps' = 1e-7 update norm ratio and of the eps-limited drift share
    k7 = EP.EPS_LIST.index(1e-7)
    u7, ur = mh / (sv + 1e-7), mh / (sv + EP.EPS_REF)
    assert abs(f["u_norm_ratio_to_ref"][k7] - float(u7.norm() / ur.norm())) < 1e-12
    lt = sv < 10 * EP.EPS_REF
    assert abs(f["drift_share_lt_10eps"] - float((d[lt] ** 2).sum() / (d ** 2).sum())) < 1e-12
    assert f["frac_sqrtv_lt_e"][EP.EPS_LIST.index(0.0)] == 5 / n  # eps' = 0 counts v_hat == 0 coordinates


@pytest.mark.parametrize("b0_zero", [True, False])
def test_factor_gram_equals_frobenius(b0_zero):
    g = torch.Generator().manual_seed(2)
    A, A0 = torch.randn(8, 40, generator=g), torch.randn(8, 40, generator=g)
    B = torch.randn(30, 8, generator=g)
    B0 = torch.zeros(30, 8) if b0_zero else torch.randn(30, 8, generator=g)
    U, V = EP.factors(A, B, A0, B0)
    dW = B.double() @ A.double() - B0.double() @ A0.double()
    assert abs(EP.gram(U, V, U, V) - float((dW ** 2).sum())) < 1e-8 * float((dW ** 2).sum())
    U2, V2 = EP.factors(A0, B + 1, A, B0)
    dW2 = (B + 1).double() @ A0.double() - B0.double() @ A.double()
    assert abs(EP.gram(U, V, U2, V2) - float((dW * dW2).sum())) < 1e-8 * float(dW.norm() * dW2.norm())


def test_ema_weights_and_segment_solve():
    W = AS.ema_weights(0.999)
    assert torch.allclose(W.sum(1), torch.ones(4, dtype=torch.float64), atol=1e-12)
    assert float(W.triu(1).abs().max()) == 0.0
    P = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.25, 0.75, 1.25, 1.75], [2.0, 0.5, 3.0, 1.0]], dtype=torch.float64) * 1e-14
    V = P @ W.T  # expected bias-corrected v_hat at r50..r200
    Ps, clipped = AS.solve_segments(V, W)
    assert clipped == 0 and torch.allclose(Ps, P, rtol=1e-9, atol=0)


def test_ou_factor_inverse():
    for x in (1e-4, 0.05, 0.3, 2.0):
        assert abs(P3.F_inv(P3.F_ou(x)) - x) < 1e-6 * max(1.0, x)
    assert P3.F_ou(0.0) == 1.0


def test_p3_analysis_on_committed_data(tmp_path):
    if not (DATA / "eps_probe_slim.json").exists():
        pytest.skip("committed Phase 3 data missing")
    P3.main(out_dir=tmp_path)  # never overwrite the committed results/ JSON from a test
    r = json.loads((tmp_path / "p3_eps_mechanism.json").read_text(encoding="utf-8"))
    rows = r["T2_unified_model"]["rows"]
    # the measurement path reproduces the pre-registered formal rho (XM_EPS_PREREG.md: .987 / .970 / .977)
    for run, pre in (("ddpo_s42_formal", 0.987), ("ddpo_s43", 0.970), ("ddpo_s44", 0.977)):
        assert abs(rows[run]["rho_U1_L3b"] - pre) < 0.001
    # no XM / REG run is read
    assert not any("XM" in k or "REG" in k for k in rows)
    # U4 is exactly identified on the seed-42 pair
    u4 = r["T2_unified_model"]["U4_adam_normalised_pull"]
    assert u4["h0"] > 0 and u4["h1"] > 0
    assert set(u4["xm_exploratory_forecast_rho_U1"]) == {"42", "43", "44"}
    # fair constant comparators exist for every test set (review H2) and the group-level check covers 16 groups
    for g in u4["summary"].values():
        assert {"mean_abs_ln_err_const_per_beta_s42", "mean_abs_ln_err_const_single_s42"} <= set(g)
    assert u4["group_level_mechanism_check"]["s42"]["n_groups"] == 16
    # the A / B split multiplies back to the pooled ratio: rho_U3 = sum_x share_sim_x * rho_U3_x
    ab = r["T2_unified_model"]["group_extra"]["AB_decomposition_b04"]["42"]
    assert all(v["rho_U3"] > 0 and 0 < v["share_of_measured_d2"] < 1 for v in ab.values())
    # every row of the counterfactual table is 1 at the actual eps
    kr = r["T1_eps_counterfactual"]["eps_list"].index(1e-8)
    for fam in r["T1_eps_counterfactual"]["families"].values():
        assert fam["u_norm_ratio"][kr] == [1.0, 1.0]


def test_dir_dynamics_inner_products_match_dense():
    from math_analysis.real import dir_dynamics as DD
    g = torch.Generator().manual_seed(3)

    def ck():
        return {f"blocks.{i}.{att}.{p}_proj.lora_{ab}.weight": (torch.randn(8, 24, generator=g) if ab == "A" else torch.randn(16, 8, generator=g))
                for i in range(2) for att in ("self_attn", "cross_attn") for p in ("q", "k", "v", "o") for ab in ("A", "B")}
    fa = {r: DD.factors_of(ck()) for r in (50, 100)}
    fb = {r: DD.factors_of(ck()) for r in (50, 100)}
    for fs in (fa, fb):
        fs[0] = {mk: (torch.zeros_like(B), A, p) for mk, (B, A, p) in fs[50].items()}

    def dense(fs, r, incr):
        out = {"vo": [], "qk": []}
        for mk, (B, A, p) in fs[r].items():
            W = B.double() @ A.double()
            if incr:
                B0, A0, _ = fs[r - 50][mk]
                W = W - B0.double() @ A0.double()
            out["vo" if p in ("v", "o") else "qk"].append(W.reshape(-1))
        return {k: torch.cat(v) for k, v in out.items()}
    for incr, fn in ((False, DD.cum), (True, DD.inc)):
        for r in (50, 100):
            got = DD.ip(fn(fa, r), fn(fb, r))
            da, db = dense(fa, r, incr), dense(fb, r, incr)
            for cls in ("vo", "qk"):
                ref = float((da[cls] * db[cls]).sum())
                assert abs(got[cls] - ref) < 1e-8 * max(1.0, float(da[cls].norm() * db[cls].norm()))
            c = DD.cos(fn(fa, r), fn(fa, r))
            assert all(abs(v - 1) < 1e-12 for v in c.values())


def test_dir_dynamics_subspace_overlap():
    from math_analysis.real import dir_dynamics as DD
    g = torch.Generator().manual_seed(4)
    d_out, d_in, r = 512, 256, 8
    B = torch.randn(d_out, r, generator=g)
    A, A0 = torch.randn(r, d_in, generator=g), torch.randn(r, d_in, generator=g)
    same = {50: {"m|v": (B, A, "v")}}
    rot = {50: {"m|v": (B @ torch.randn(r, r, generator=g), A0 + 2 * (A - A0), "v")}}   # same subspaces, other basis
    other = {50: {"m|v": (torch.randn(d_out, r, generator=g), torch.randn(r, d_in, generator=g), "v")}}
    assert abs(DD.sub_overlap(same, rot, 50, None, None)["vo"] - 1) < 1e-9
    assert abs(DD.sub_overlap(same, rot, 50, {"m|v": A0}, {"m|v": A0})["vo"] - 1) < 1e-9
    o = DD.sub_overlap(same, other, 50, None, None)
    assert o["baseline_vo"] == r / d_out and o["vo"] < 5 * r / d_out


def test_calibration_intermittent_noise_and_l3b_unbiased():
    """Review M2 / M3 additions to p3_replay_calibration: intermittent noise has unit variance and the right active
    fraction; the Phase 2 L3b formula is unbiased for stationary white noise at an eps-free scale."""
    from math_analysis import p3_replay_calibration as C
    x = C._noise(1_000_000, torch.Generator().manual_seed(0), ("inter", 0.05))
    assert abs(float((x ** 2).mean()) - 1.0) < 0.03
    assert abs(float((x != 0).double().mean()) - 0.05) < 0.002
    n = 8000
    p, V = C.walk(lambda t: 1e-6, n, 3, want_v=True)
    assert abs(C.l3b_pred_d2(V, n) / float((p ** 2).sum()) - 1.0) < 0.05
