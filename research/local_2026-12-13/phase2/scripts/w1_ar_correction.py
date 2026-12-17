"""Proposition W1' (correlated noise, with the body-tail cross term found by the independent verification):
f(w) = [S_b + 2wC + w^2 (S_t + 36B)] / (24 + 6w)^2  ->  w* = (S_b - 4C) / (4 (S_t + 36B) - C),
with S_b, S_t, C the body-sum, tail-sum and body-tail cross covariances of an AR(1) noise (coefficient phi).
Also reports w* with s2 corrected for the demeaning bias of residuals (E[var_hat] = s2 (1 - F(24)/24^2)).
Inputs B, s2, phi from results/math_phase2.json (W1). Earlier version omitted C and gave 0.30 (wrong)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
m = json.load(open(ROOT / "results/math_phase2.json", encoding="utf-8"))["W1"]
B, s2, phi = m["B"], m["s2"], m["lag1_autocorr_body"]
idx = np.arange(30)


def parts(s2_, phi_):
    R = phi_ ** np.abs(idx[:, None] - idx[None, :]) * s2_
    return R[:24, :24].sum(), R[24:, 24:].sum(), R[:24, 24:].sum()


def w_star(s2_, phi_, cross=True):
    Sb, St, C = parts(s2_, phi_)
    Q = St + 36 * B
    return (Sb - 4 * C) / (4 * Q - C) if cross else Sb / (4 * Q)


F24 = 24 + 2 * sum((24 - k) * phi ** k for k in range(1, 24))
fac = 1 - F24 / 576
ws = np.linspace(0, 1, 100001)
Sb, St, C = parts(s2, phi)
brute = float(ws[np.argmin((Sb + 2 * ws * C + ws ** 2 * (St + 36 * B)) / (24 + 6 * ws) ** 2)])
out = {"B": B, "s2": s2, "phi": phi, "S_b": Sb, "S_t": St, "C": C,
       "w_iid": s2 / (s2 + 6 * B), "w_ar1_without_cross_term_WRONG": w_star(s2, phi, cross=False),
       "w_ar1": w_star(s2, phi), "w_ar1_bruteforce": brute,
       "demean_factor": fac, "w_ar1_s2_corrected": w_star(s2 / fac, phi),
       "sensitivity_s2_corrected": {str(p): w_star(s2 / fac, p) for p in (0.8, 0.86, 0.9, 0.95)}}
assert abs(out["w_ar1"] - brute) < 1e-4
assert abs(w_star(s2, 0.0) - out["w_iid"]) < 1e-9  # phi = 0 reduces to the iid formula
json.dump(out, open(ROOT / "results/w1_ar.json", "w"), indent=1)
print(json.dumps(out, indent=1))
