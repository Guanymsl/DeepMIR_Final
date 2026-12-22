"""xm_score.py must apply XM_EPS_PREREG.md exactly as committed in 2fab3da.

1. the prereg file in the tree is byte-identical to the committed blob (git blob SHA-1);
2. every threshold / constant hard-coded in xm_score.py equals the number written in that file;
3. the decision table, the majority rule and the measurement path behave as written (synthetic checkpoints).
Run: python -m pytest expr4/math_analysis/tests/test_xm_score.py -q
"""
import hashlib
import math
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from math_analysis import xm_score as X  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


def _prereg_bytes():
    return (REPO / X.PREREG_PATH).read_bytes()


def _text():
    return _prereg_bytes().decode("utf-8").replace("\r\n", "\n")


def _f(s):
    return float(s.replace(",", ""))


def test_prereg_file_is_the_committed_blob():
    b = _prereg_bytes().replace(b"\r\n", b"\n")      # .gitattributes: text=auto eol=lf (blob is LF)
    assert hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == X.PREREG_BLOB_SHA1


def test_constants_equal_prereg_section1():
    t = _text()
    m = re.search(r"\$d_n=\\sqrt\{c_n\\eta\^2TN\}=([0-9.]+)\$，其中 \$c_n\(200\)=([0-9.]+)\$", t)
    assert m and _f(m.group(1)) == X.D_N and _f(m.group(2)) == X.C_N200
    assert abs(math.sqrt(X.C_N200 * X.LR ** 2 * X.T_UPDATES * X.N_PARAMS) - X.D_N) < 0.005
    m = re.search(r"\\phi_\{MC\}=\(1/1\.01\)\^2=(\.[0-9]+)\$", t)
    assert m and _f(m.group(1)) == X.PHI_MC
    m = re.search(r"`kl_beta` = ([0-9.e-]+)", t)
    assert m and _f(m.group(1)) == X.KL_BETA_XM
    m = re.search(r"η ([0-9.e-]+)，(\d+) 次更新，AdamW \((\.[0-9]+), (\.[0-9]+)\)，eps ([0-9.e-]+)，.*?\$N\$ = ([0-9,]+)", t)
    assert m
    assert (_f(m.group(1)), int(m.group(2)), _f(m.group(3)), _f(m.group(4)), _f(m.group(5)), int(_f(m.group(6)))) == (
        X.LR, X.T_UPDATES, X.BETAS[0], X.BETAS[1], X.EPS, X.N_PARAMS)
    m = re.search(r"s42／s43／s44 = ([0-9.]+)／([0-9.]+)／([0-9.]+)", t)
    assert m and tuple(map(_f, m.groups())) == tuple(X.FORMAL_D[s] for s in X.SEEDS)
    m = re.search(r"\| \$\\Phi\$ \|.*\| (\.[0-9]+)／(\.[0-9]+)／(\.[0-9]+) \|", t)
    assert m and tuple(map(_f, m.groups())) == tuple(X.FORMAL_PHI[s] for s in X.SEEDS)
    m = re.search(r"\| \$\\rho\$ \|.*?\| (\.[0-9]+)／(\.[0-9]+)／(\.[0-9]+)（", t)
    assert m and tuple(map(_f, m.groups())) == tuple(X.FORMAL_RHO[s] for s in X.SEEDS)
    m = re.search(r"\$(\.[0-9]+)\\,E_i\[\\sqrt\{\\phi_i\}\]\$", t)
    assert m and _f(m.group(1)) == X.KAPPA_COEF
    m = re.search(r"\| \$f_\{10\}\$ \|.*\| ([0-9.]+)–([0-9.]+)% \|", t)
    assert m
    assert round(100 * min(X.FORMAL_F10.values()), 1) == _f(m.group(1))
    assert round(100 * max(X.FORMAL_F10.values()), 1) == _f(m.group(2))
    assert "r50、r100、r150、r200 的 $E_i[\\phi_i]$ 平均" in t and X.PHI_ROUNDS == (50, 100, 150, 200)
    assert "P2_XM_ddpo_b903em6_s4x" in t and X.ITEM_FMT.format(seed=42) == "P2_XM_ddpo_b903em6_s42"


def test_thresholds_equal_prereg_sections2_3():
    t = _text()
    m = re.search(r"\(a\)【主要】.*?\\rho_\{XM\}\\in\[(\.[0-9]+),\\,([0-9.]+)\]", t)
    assert m and (_f(m.group(1)), _f(m.group(2))) == (X.RHO_EPS_LO, X.RHO_EPS_HI)
    m = re.search(r"\(b\).*?\\rho_\{XM\}\\in\[(\.[0-9]+),\\,([0-9.]+)\]", t)
    assert m and (_f(m.group(1)), _f(m.group(2))) == (X.RHO_B_LO, X.RHO_B_HI)
    m = re.search(r"\(c\).*?相差 ≤ (\d+)%，則 \$d_\{XM\}\\in\[([0-9.]+),\\,([0-9.]+)\]\$", t)
    assert m and (_f(m.group(1)) / 100, _f(m.group(2)), _f(m.group(3))) == (X.C_PHI_REL, X.C_D_LO, X.C_D_HI)
    m = re.search(r"\\Phi_\{XM\}\\le\\Phi_\{formal\}\+(\.[0-9]+)\$、\$f_\{10,XM\}\\ge f_\{10,formal\}-(\d+)\$ 個百分點，"
                  r"同 seed 的 \$d_\{XM\}\\le([0-9.]+)\\,d_\{formal\}\$", t)
    assert m and (_f(m.group(1)), _f(m.group(2)) / 100, _f(m.group(3))) == (X.D_PHI_SLACK, X.D_F10_SLACK, X.D_D_FACTOR)
    m = re.search(r"\\bar\\kappa_\{XM\}\\in\[(\.[0-9]+),\\,([0-9.]+)\]\\times\\hat\\kappa_\{XM\}", t)
    assert m and (_f(m.group(1)), _f(m.group(2))) == (X.E_KAPPA_LO, X.E_KAPPA_HI)
    m = re.search(r"\$d_\{XM\}\\in\[([0-9.]+),\\,([0-9.]+)\]\$（\$R\\in\[\.93,\\,1\.17\]\$），且 \$\\rho_\{XM\}\\ge([0-9.]+)\$", t)
    assert m and (_f(m.group(1)), _f(m.group(2)), _f(m.group(3))) == (X.D_KL_LO, X.D_KL_HI, X.RHO_KL)
    # section 3 table rows, literally
    rows = re.findall(r"^\| (.+?) \| (.+?) \|$", t.split("## 3.")[1], flags=re.M)
    keys = [r[0] for r in rows]
    assert f"[{str(X.RHO_EPS_LO)[1:]}, {X.RHO_EPS_HI}]" in keys
    assert f"({X.RHO_EPS_HI}, {X.RHO_PARTIAL_HI:.2f}]" in keys
    assert f"({X.RHO_PARTIAL_HI:.2f}, {X.RHO_KL:.2f})" in keys
    assert f"≥ {X.RHO_KL:.2f}，且 $d\\in[{X.D_KL_LO},{X.D_KL_HI}]$" in keys
    assert f"< {str(X.RHO_EPS_LO)[1:]}" in keys
    readings = {r[0]: r[1] for r in rows}
    assert readings[f"[{str(X.RHO_EPS_LO)[1:]}, {X.RHO_EPS_HI}]"] == X.CATS["H_EPS_SUPPORTED"]
    assert readings[f"({X.RHO_EPS_HI}, {X.RHO_PARTIAL_HI:.2f}]"] == X.CATS["PARTIAL"]
    assert readings[f"({X.RHO_PARTIAL_HI:.2f}, {X.RHO_KL:.2f})"] == X.CATS["H_EPS_INSUFFICIENT"]
    assert readings[f"≥ {X.RHO_KL:.2f}，且 $d\\in[{X.D_KL_LO},{X.D_KL_HI}]$"] == X.CATS["H_KL_SUPPORTED"]
    assert readings[f"< {str(X.RHO_EPS_LO)[1:]}"] == X.CATS["EXTRA_NON_BETA_SHRINK"]
    assert "（≥ 2/3 seed）" in t and "若只有 2 個 seed 完成，需 2/2 一致才判定；否則標「待決」" in t


def test_classify_boundaries():
    c = X.classify
    assert c(0.9299, 18) == "EXTRA_NON_BETA_SHRINK" and c(0.93, 18) == "H_EPS_SUPPORTED"
    assert c(1.02, 18) == "H_EPS_SUPPORTED" and c(1.0201, 18) == "PARTIAL" and c(1.10, 18) == "PARTIAL"
    assert c(1.1001, 18) == "H_EPS_INSUFFICIENT" and c(1.1999, 20) == "H_EPS_INSUFFICIENT"
    assert c(1.20, 19.5) == "H_KL_SUPPORTED" and c(1.5, 21.9) == "H_KL_SUPPORTED"
    assert c(1.20, 19.49) == "UNCLASSIFIED" and c(1.6, 22.0) == "UNCLASSIFIED"


def test_majority_rule():
    m = X.majority
    assert m(["H_EPS_SUPPORTED"] * 3)["verdict"] == "H_EPS_SUPPORTED"
    assert m(["H_EPS_SUPPORTED", "H_EPS_SUPPORTED", "PARTIAL"])["verdict"] == "H_EPS_SUPPORTED"
    assert m(["H_EPS_SUPPORTED", "PARTIAL", "H_KL_SUPPORTED"])["verdict"] == "PENDING"
    assert m(["PARTIAL", "PARTIAL"])["verdict"] == "PARTIAL"
    assert m(["PARTIAL", "H_EPS_SUPPORTED"])["verdict"] == "PENDING"
    assert m(["PARTIAL"])["verdict"] == "PENDING" and m([])["verdict"] == "PENDING"


def _fake_run(root, item, n_per=(40, 24), seed=0, beta="0.000903", eps_scale=1e-8):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(seed)
    rd = root / "ext" / item / "run"
    (rd / "checkpoints").mkdir(parents=True)
    (root / "ext" / item / "STATUS.json").write_text('{"state": "PASS"}', encoding="utf-8")
    (rd / "resolved_config.yaml").write_text(f"method: ddpo\nkl_beta: {beta}\n", encoding="utf-8")
    names = ["blk.0.cross_attn.to_k.lora_A.weight", "blk.0.cross_attn.to_k.lora_B.weight"]
    th0 = {k: torch.randn(n, generator=g) * 0.01 for k, n in zip(names, n_per)}
    ref = {}
    for r in (0, 50, 100, 150, 200):
        lora = {k: th0[k] + (r / 200) * torch.randn(th0[k].shape, generator=g) * 0.003 for k in names}
        st = {i: {"step": torch.tensor(float(max(r, 1))),
                  "exp_avg": torch.randn(n, generator=g) * 1e-7,
                  "exp_avg_sq": (torch.rand(n, generator=g) * 3 * eps_scale) ** 2} for i, n in enumerate(n_per)}
        opt = {"state": st, "param_groups": [{"params": [0, 1], "betas": (0.9, 0.999), "eps": 1e-8, "lr": 6e-4,
                                              "weight_decay": 0.01}]}
        p = rd / "checkpoints" / f"round_{r:03d}"
        p.mkdir()
        torch.save({"lora": lora, "optimizer": opt}, p / "state.pt")
        ref[r] = (lora, st)
    return rd, ref, names


def test_measure_run_matches_direct_computation(tmp_path):
    torch = pytest.importorskip("torch")
    rd, ref, names = _fake_run(tmp_path, "P2_XM_ddpo_b903em6_s42")
    m = X.measure_run(rd)
    d = float(torch.cat([(ref[200][0][k].double() - ref[0][0][k].double()) for k in names]).norm())
    assert abs(m["d"] - d) < 1e-12
    phis = []
    for r in (50, 100, 150, 200):
        sv = torch.cat([(s["exp_avg_sq"].double() / (1 - 0.999 ** r)).sqrt() for s in ref[r][1].values()])
        phis.append(float(((sv / (sv + 1e-8)) ** 2).mean()))
    assert abs(m["Phi"] - sum(phis) / 4) < 1e-12
    n = sum(ref[0][0][k].numel() for k in names)
    R = d * d / (1.035 * 6e-4 ** 2 * 200 * n)
    assert abs(m["R"] - R) < 1e-12 and abs(m["rho"] - R / (m["Phi"] / 0.980)) < 1e-12
    st = ref[200][1]
    sv = torch.cat([(s["exp_avg_sq"].double() / (1 - 0.999 ** 200)).sqrt() for s in st.values()])
    mh = torch.cat([s["exp_avg"].double() / (1 - 0.9 ** 200) for s in st.values()])
    assert abs(m["f10"] - float((sv < 1e-7).double().mean())) < 1e-12
    assert abs(m["kappa_measured"] - float((mh / (sv + 1e-8)).abs().mean())) < 1e-12
    assert abs(m["kappa_hat"] - 0.181 * float((sv / (sv + 1e-8)).mean())) < 1e-12
    assert m["kl_beta"] == 9.03e-4
    bad = X.config_checks(m, X.KL_BETA_XM)
    assert len(bad) == 1 and bad[0].startswith("N ")       # toy N differs; everything else matches the prereg


def test_score_pending_and_excludes_mismatched(tmp_path):
    pytest.importorskip("torch")
    _fake_run(tmp_path, "P2_XM_ddpo_b903em6_s42")
    (tmp_path / "ext" / "P2_XM_ddpo_b903em6_s43").mkdir(parents=True)
    (tmp_path / "ext" / "P2_XM_ddpo_b903em6_s43" / "STATUS.json").write_text('{"state": "RUNNING"}', encoding="utf-8")
    res = X.score(tmp_path)
    assert res["seeds"]["42"]["counted"] is False and "N " in res["seeds"]["42"]["why"]
    assert res["seeds"]["43"]["status"] == "RUNNING" and res["seeds"]["44"]["status"] == "ABSENT"
    assert res["verdict"]["verdict"] == "PENDING" and res["verdict"]["final"] is False
    X.write_md(res, tmp_path / "v.md")
    assert "PENDING" in (tmp_path / "v.md").read_text(encoding="utf-8")


def test_secondary_checks():
    m = {"rho": 1.0, "d": 17.0, "Phi": 0.76, "f10": 0.40, "kappa_measured": 0.17, "kappa_hat": 0.16}
    s = X.secondary(42, m)
    assert s["b_rho_in_[.95,1.05]"] and s["c_premise_Phi_within_5pct"] and s["c_d_in_[16.9,18.4]"]
    assert s["d_Phi_le_formal+.02"] and not s["d_f10_ge_formal-2pp"] and s["d_d_le_1.03_formal"]
    assert not s["d_all_hold"] and abs(s["e_kappa_ratio"] - 0.17 / 0.16) < 1e-12
    m2 = dict(m, Phi=0.70)
    assert X.secondary(42, m2)["c_d_in_[16.9,18.4]"] is None
