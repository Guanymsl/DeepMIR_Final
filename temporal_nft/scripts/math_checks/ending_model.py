"""Why A6's gain sits in the clip end, and what double centering does to reward boundary biases (MATH_V3 sec. 9).

Model (class C): r_ik = q_i + z_i 1[k in E] + mu_k + eps_ik, E = last n_E seconds, q_i ~ N(th_q, tau_q^2) whole-clip,
z_i ~ N(th_E, tau_E^2) the sample's own ending, mu_k a shared profile (e.g. the shared silence deficit), eps RM noise.
Score-function directions (per-second credit owns the actions of its seconds): with a fixed normaliser sigma,
    E g_E(A3) = (1-1/G)(n_E/T)/sigma,   E g_E(A6) = (1-1/G)[n_E/T + lam (1 - n_E/T)]/sigma,
    ratio = 1 + lam (T/n_E - 1)  (=6 for n_E = 5, T = 30, lam = 1);  E g_q is identical (row means equal a_i);
    per-group SNR of A3 for th_E = sqrt((G-1) s_E) with s_E = Var((n_E/T) z) / Var(R)  (end's share of Var R).
mu_k never enters any expectation; with tau_E = 0 no arm has a score-function signal for the ending, and only a
nonzero group-common credit (A4/A5 in NFT) moves it, through the Prop. 9 mechanism.
Data (class E): per-5-second-block covariances of the actual A3 and A6 credits with the block reward, on the
2560-sample training logs (results/math_checks/train_rewards.json, pulled read-only from the cluster).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import G, L, OUT, T, check, dc, save  # noqa: E402

N_END = 5


def credit(r, lam, kind):
    R = r.mean(-1)
    sigma = R.std(-1, keepdims=True) + 1e-4
    a = (R - R.mean(-1, keepdims=True)) / sigma
    if kind == "A3":
        return np.repeat(a[..., None], r.shape[-1], -1)
    x = r - R[..., None]
    x = x - x.mean(-2, keepdims=True)                    # group-centre each second
    return a[..., None] + lam * x / sigma[..., None]


def model_mc(res, n=40000, lam=1., tau_q=.3, tau_E=.5, noise=.4, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(0, tau_q, (n, G))
    z = rng.normal(0, tau_E, (n, G))
    mu = np.zeros(T)
    mu[-N_END:] = -1.4                                  # shared ending deficit (removed by DC)
    r = q[..., None] + mu + noise * rng.standard_normal((n, G, T))
    r[..., -N_END:] += z[..., None]
    R = r.mean(-1)
    sig = np.sqrt(((R - R.mean(-1, keepdims=True)) ** 2).mean() * G / (G - 1))   # fixed (population) sigma
    out = {}
    for kind in ("A3", "A6"):
        Rm = R - R.mean(-1, keepdims=True)
        a = Rm / sig
        c = np.repeat(a[..., None], T, -1) if kind == "A3" else a[..., None] + lam * dc_batch(r) / sig
        gE = (c[..., -N_END:].mean(-1) * z / tau_E ** 2).mean(-1)        # score of th_E
        gq = (c.mean(-1) * q / tau_q ** 2).mean(-1)
        out[kind] = {"E_gE": gE.mean(), "sd_gE": gE.std(), "E_gq": gq.mean()}
    ratio = out["A6"]["E_gE"] / out["A3"]["E_gE"]
    pred = 1 + lam * (T / N_END - 1)
    sE = (N_END / T) ** 2 * tau_E ** 2 / sig ** 2
    snr = out["A3"]["E_gE"] / out["A3"]["sd_gE"]
    out.update(ratio=ratio, ratio_pred=pred, s_E=sE, snr_A3=snr, snr_pred=np.sqrt((G - 1) * sE))
    res["model_mc"] = out
    check(res, "model_A6_over_A3_end_push", abs(ratio / pred - 1) < .05, f"{ratio:.2f} vs {pred:.2f}")
    check(res, "model_global_push_equal", abs(out["A6"]["E_gq"] / out["A3"]["E_gq"] - 1) < .03,
          f"{out['A6']['E_gq'] / out['A3']['E_gq']:.3f}")
    check(res, "model_A3_snr_sqrt_share", abs(snr / out["snr_pred"] - 1) < .1, f"{snr:.3f} vs {out['snr_pred']:.3f}")
    # homogeneous endings: tau_E -> 0 removes the ending signal for every arm (no score variance)
    return out


def dc_batch(r):
    x = r - r.mean(-1, keepdims=True)
    return x - x.mean(-2, keepdims=True)


def blocks(res, lam=1.):
    path = OUT / "train_rewards.json"
    if not path.exists():
        res["blocks"] = "train_rewards.json missing"
        return
    d = json.loads(path.read_text())
    table = {}
    for stage, rows in (("A3_early_u1-160", [np.array(v[:160]) for k, v in d.items() if "_A3_" in k]),
                        ("A3_late_u481-640", [np.array(v[480:]) for k, v in d.items() if "_A3_" in k]),
                        ("A6_late_u481-640", [np.array(v[480:]) for k, v in d.items() if "_A6_" in k])):
        r = np.concatenate(rows).reshape(-1, G, T)
        out = []
        for j in range(T // 5):
            sl = slice(5 * j, 5 * j + 5)
            blk = r[..., sl].mean(-1)
            blk = blk - blk.mean(-1, keepdims=True)
            R = r.mean(-1)
            Rc = R - R.mean(-1, keepdims=True)
            c3 = credit(r, lam, "A3")[..., sl].mean(-1)
            c6 = credit(r, lam, "A6")[..., sl].mean(-1)
            out.append({"block": f"{5 * j}-{5 * j + 4}", "within_sd": float(np.sqrt((blk ** 2).mean() * G / (G - 1))),
                        "share_of_varR": float(((blk / 6) ** 2).mean() / (Rc ** 2).mean()),
                        "corr_R": float((Rc * blk).mean() / np.sqrt((Rc ** 2).mean() * (blk ** 2).mean())),
                        "push_A3": float((c3 * blk).mean()), "push_A6": float((c6 * blk).mean())})
        table[stage] = out
    res["blocks"] = table
    early = table["A3_early_u1-160"]
    end, body = early[-1], early[:-1]
    med = float(np.median([b["within_sd"] for b in body]))
    check(res, "data_end_largest_heterogeneity", end["within_sd"] > 1.8 * med,
          f"end {end['within_sd']:.3f} vs body median {med:.3f}")
    check(res, "data_A6_end_push_dominates", end["push_A6"] > 2 * max(b["push_A6"] for b in body),
          f"A6 push end {end['push_A6']:.3f} vs body max {max(b['push_A6'] for b in body):.3f}; "
          f"A3 end {end['push_A3']:.3f} vs body max {max(b['push_A3'] for b in body):.3f}")
    # post-clip shift of A6_perm on real groups (sec. 7): mean_k clip(c_ik) - a_i and its group sum
    r = np.concatenate([np.array(v) for k, v in d.items() if "_A3_" in k]).reshape(-1, G, T)
    c6 = credit(r, lam, "A6")
    a = c6.mean(-1)
    shift = np.clip(c6, -L, L).mean(-1) - a
    res["perm_post_clip_real"] = {"mean_abs_row_shift": float(np.abs(shift).mean()),
                                  "p99_abs_row_shift": float(np.percentile(np.abs(shift), 99)),
                                  "mean_abs_group_sum": float(np.abs(shift.sum(-1)).mean()),
                                  "frac_groups_any_saturation": float((np.abs(c6) > L).any((1, 2)).mean())}


def boundary_toy(res, n=40000, lam=1., seed=1):
    """RM silence penalty -0.56 per trailing silent second (eval-ext probe) + a pure position bias b_k.
    DC removes b_k and the group-mean silence profile; it keeps -0.56 (s_ik - sbar_k), the sample-specific part,
    so A6 still pushes toward shorter silence. A tail filled with low-level noise (RM penalty ~0.10/s) earns
    almost the same credit as a musical continuation: the credit cannot tell them apart."""
    rng = np.random.default_rng(seed)
    S = rng.integers(0, 4, (n, G))                                     # trailing silent seconds per sample
    fill = rng.random((n, G)) < .5                                     # half fill the tail with -40 dBFS noise
    sil = (np.arange(T)[None, None] >= T - S[..., None]).astype(float)
    pen = np.where(fill[..., None], -.10, -.56) * sil
    b = np.zeros(T)
    b[-2:] = -.06                                                      # window-truncation position bias
    r = .3 * rng.standard_normal((n, G))[..., None] + pen + b + .3 * rng.standard_normal((n, G, T))
    x = dc_batch(r)
    sig = r.mean(-1).std(-1, keepdims=True)[..., None] + 1e-4
    check(res, "boundary_position_bias_removed", np.abs(dc_batch(np.broadcast_to(b, r.shape))).max() < 1e-12)
    endc = (lam * x / sig)[..., -N_END:].mean(-1)
    Sc = S - S.mean(-1, keepdims=True)
    cov_S = (endc * Sc).mean()
    cov_fill = (endc[S > 0] * (fill[S > 0] - .5)).mean()
    res["boundary_toy"] = {"cov_end_credit_silence": cov_S, "cov_end_credit_noise_fill": cov_fill}
    check(res, "boundary_silence_still_pushed", cov_S < -.05, f"cov(end credit, silence length) = {cov_S:.3f}")
    check(res, "boundary_noise_fill_rewarded", cov_fill > .05,
          f"cov(end credit, noise-fill instead of silence | S>0) = {cov_fill:+.3f}")


def run(quick=False):
    res = {}
    model_mc(res, n=8000 if quick else 40000)
    blocks(res)
    boundary_toy(res, n=8000 if quick else 40000)
    return res


if __name__ == "__main__":
    out = run()
    print(save("ending_model", out))
    for k, v in out["checks"].items():
        print(("PASS " if v["ok"] else "FAIL ") + k, v["detail"] if v["detail"] is not None else "")
    print(json.dumps({k: out[k] for k in ("model_mc", "perm_post_clip_real", "boundary_toy")}, indent=1, default=float))
    for st, rows in out["blocks"].items():
        print(st)
        for x in rows:
            print("  ", x)
