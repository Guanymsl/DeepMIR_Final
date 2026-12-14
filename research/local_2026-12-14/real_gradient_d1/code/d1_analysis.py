"""Offline analysis of D1 real-gradient Gram files (d1_gram.pt, one per checkpoint). CPU only, no model.

Every update of a block-constant credit design is a linear combination of the stored vectors
(g_i(w) = g_null,i + sum_b (w_ib - 1/2) d_ib), so inner products of any two designs follow from the Gram matrix:
<sum_a alpha_a v_a, sum_b beta_b v_b> = alpha^T G beta.  Groups (prompts) are the independent unit (n = 6 per file).

Reported per checkpoint (labels: REAL gradients, n = 6 groups -> descriptive, exact sign-flip tests only):
  1. U1' / control-variate test for the A6 local term L = sum_i loc:A6_i (exact component, clip included):
     ||E L||^2 (unbiased U-statistic) with an exact sign-flip p-value for H0: E L = 0; the same for the time-shuffled
     local term; CV-optimal lambda* = -(E<S3,L> - <E S3, E L>) / E||L||^2 for the target E[S3] (the A3 = RM clip-mean
     gradient); relative MSE change at lambda = 1 and lambda*.
  2. Estimator comparison (signal part only; null/reference term excluded): A3, A6, A6_perm, A6 lambda in
     {.25,.5} (linear in lambda: ignores clip changes), pooled-std, shrinkage (kappa = 4), Huber (c = 1.345),
     body-only aggregation (R0-body: A3_body, A6_body).  Metrics: E||X||^2, ||E X||^2_U, SNR = ||EX||^2/E||X-EX||^2,
     and the expected alignment eff(X|T) = <EX, ET>_U / sqrt(E||X||^2 ||ET||^2_U) for targets T = A3 and A3_body,
     plus leave-one-group-out cosines.
  3. Block-wise local multipliers lambda_b* (offline adaptive credit, block approximation of the A6 local credit)
     minimising the MSE around E[S3]; in-sample with group jackknife SEs (descriptive).
  4. RM-side locality along the A3 direction: J^u[k,b] = <(1/G) sum_i (rb_ik - mean_i rb_ik) d_ib, u_-g>, with
     u_-g the leave-one-out mean A3 update; Delta = tr J^u - (1/K) 1^T J^u 1 (RB2's local term) and the ratio
     Delta / ((1/K) 1^T J^u 1).  This measures the whole RM reward (quality + bias), not bias alone.
usage: python d1_analysis.py OUT.json FILE.pt [FILE.pt ...]
"""
import itertools, json, math, sys
import numpy as np

ARMS = ("A3", "A6", "A6_perm")


# ---------------------------------------------------------------------------------------------------- credit weights
def global_weight(R, sigma, clip):
    ag = (R - R.mean()) / (sigma + 1e-4)
    return np.clip(.5 + np.clip(ag, -clip, clip) / (2 * clip), 0, 1), ag


def sec_weights(r, mask, clip, lam, method, sigma=None, huber=None):
    """Per-second NFT weights for one group, as tnft.credit.credit_weights (equal bin mass, normalization global,
    mapping clip).  method: standard | double_centered."""
    q = mask / mask.sum(-1, keepdims=True)
    rr = np.where(mask, r, 0.)
    R = (q * rr).sum(-1)
    sd = R.std() if sigma is None else sigma
    ag = (R - R.mean()) / (sd + 1e-4)
    if huber is not None:
        ag = np.clip(ag, -huber, huber)
    local = np.zeros_like(rr)
    if method == "double_centered":
        local = (rr - R[:, None]) / (sd + 1e-4)
        local = local - (local * mask).sum(0, keepdims=True) / np.maximum(mask.sum(0, keepdims=True), 1)
        local = local - (q * local).sum(-1, keepdims=True)
        local = np.where(mask, local, 0.)
    w = np.clip(.5 + (ag[:, None] + lam * local) / (2 * clip), 0, 1)
    return np.where(mask, w, 0.), R


def block_mean(x, mask, edges):
    num = np.stack([(x * mask)[:, edges[b]:edges[b + 1]].sum(-1) for b in range(len(edges) - 1)], -1)
    den = np.stack([mask[:, edges[b]:edges[b + 1]].sum(-1) for b in range(len(edges) - 1)], -1)
    return num / np.maximum(den, 1)


def r0_body(r, body):
    out = r.copy()
    out[:, body:] = r[:, :body].mean(-1, keepdims=True)
    return out


# ---------------------------------------------------------------------------------------------------- statistics
class Space:
    def __init__(self, data):
        self.G = np.asarray(data["gram"], dtype=np.float64)
        self.N = self.G.shape[0]
        self.idx = {tuple(l): k for k, l in enumerate(data["labels"])}
        self.n = 1 + max(l[0] for l in data["labels"])
        self.gs = 1 + max(l[1] for l in data["labels"])
        self.nb = 1 + max(l[3] for l in data["labels"])

    def comp(self, g, *names, coef=None):
        v = np.zeros(self.N)
        for name in names:
            for i in range(self.gs):
                v[self.idx[(g, i, name, -1)]] += 1. if coef is None else coef
        return v

    def units(self, g, W):
        """sum_i sum_b W[i, b] d_{g,i,b} (pass W = w - 1/2 for a weight design)."""
        v = np.zeros(self.N)
        for i in range(self.gs):
            for b in range(self.nb):
                v[self.idx[(g, i, "unit", b)]] += W[i, b]
        return v

    def ip(self, a, b):
        return float(a @ self.G @ b)


def cross(S, X, Y):
    """Matrix C[g,h] = <X_g, Y_h>."""
    A, B = np.stack(X), np.stack(Y)
    return A @ S.G @ B.T


def ustat(C):
    n = C.shape[0]
    return float((C.sum() - np.trace(C)) / (n * (n - 1)))


def signflip_p(C):
    """Exact sign-flip p-value for H0: E X = 0 (symmetric), statistic sum_{g != h} e_g e_h C_gh (one-sided, > 0)."""
    n = C.shape[0]
    off = C - np.diag(np.diag(C))
    obs = off.sum()
    stats = []
    for signs in itertools.product((1., -1.), repeat=n - 1):
        e = np.array((1.,) + signs)
        stats.append(e @ off @ e)
    stats = np.array(stats)
    return float((stats >= obs - 1e-12 * abs(obs)).mean())


def metrics(S, X, T=None):
    C = cross(S, X, X)
    e2, u = float(np.mean(np.diag(C))), ustat(C)
    out = {"E_norm2": e2, "mean_norm2_U": u, "snr": u / (e2 - u) if e2 > u else float("inf"),
           "mean_zero_signflip_p": signflip_p(C)}
    for name, Y in (T or {}).items():
        CY = cross(S, X, Y)
        CT = cross(S, Y, Y)
        ut = ustat(CT)
        cx = ustat(CY)
        out[f"eff_vs_{name}"] = cx / math.sqrt(e2 * ut) if ut > 0 else float("nan")
        # leave-one-group-out cosine of X_g with the mean of T over the other groups
        n = len(X)
        cos = []
        for g in range(n):
            t = np.mean([Y[h] for h in range(n) if h != g], 0)
            nt = S.ip(t, t)
            cos.append(S.ip(X[g], t) / math.sqrt(C[g, g] * nt) if nt > 0 and C[g, g] > 0 else float("nan"))
        out[f"loo_cos_vs_{name}"] = float(np.nanmean(cos))
    return out


def cv_stats(S, X, L):
    """Control variate X + lam L around the target E X.  MSE(lam) = E||X - EX||^2 + 2 lam E<X - EX, L> + lam^2 E||L||^2.
    Returns [lam*, relMSE change at lam=1, relMSE change at lam*, ||E L||^2 / E||L||^2, corr(X - EX, L)]."""
    CSL, CLL, CSS = cross(S, X, L), cross(S, L, L), cross(S, X, X)
    e_ll = float(np.mean(np.diag(CLL)))
    cov = float(np.mean(np.diag(CSL))) - ustat(CSL)
    mse0 = float(np.mean(np.diag(CSS))) - ustat(CSS)
    star = -cov / e_ll
    return np.array([star, (2 * cov + e_ll) / mse0, (2 * star * cov + star ** 2 * e_ll) / mse0,
                     ustat(CLL) / e_ll, cov / math.sqrt(max(mse0, 1e-300) * e_ll)])


def jackknife(fn, n):
    full = fn(list(range(n)))
    reps = np.array([fn([h for h in range(n) if h != g]) for g in range(n)])
    se = np.sqrt((n - 1) / n * ((reps - reps.mean(0)) ** 2).sum(0))
    return full, se


# ---------------------------------------------------------------------------------------------------- analysis
def analyse(data, body=24, kappa=4., huber=1.345):
    S = Space(data)
    cfg = data.get("config", {})
    clip = float(cfg.get("adv_clip", 5.))
    lam = float(data.get("lambda_local", 1.))
    edges = list(data["block_edges"])
    groups = data["groups"]
    n = S.n
    # --- reproduce the stored arm weights (consistency check of this re-implementation)
    weight_err, sig = [], []
    rs = []
    for g in range(n):
        r = np.asarray(groups[g]["r"], dtype=np.float64)
        m = np.asarray(groups[g]["mask"], dtype=bool)
        rs.append((r, m))
        q = m / m.sum(-1, keepdims=True)
        sig.append(float((q * np.where(m, r, 0)).sum(-1).std()))
        for a, meth in (("A3", "standard"), ("A6", "double_centered")):
            w, _ = sec_weights(r, m, clip, lam, meth)
            ws = np.asarray(groups[g]["wsec"][a], dtype=np.float64)
            weight_err.append(float(np.abs(np.where(m, w - ws, 0)).max()))
    pooled = math.sqrt(np.mean(np.square(sig)))
    designs = {}

    def add(name, f):
        designs[name] = [f(g) for g in range(n)]

    add("A3", lambda g: S.comp(g, "glob"))
    add("A6", lambda g: S.comp(g, "glob", "loc:A6"))
    add("A6_perm", lambda g: S.comp(g, "glob", "loc:A6_perm"))
    add("L", lambda g: S.comp(g, "loc:A6"))
    add("L_perm", lambda g: S.comp(g, "loc:A6_perm"))
    for l in (.25, .5):
        add(f"A6_lam{l}_lin", lambda g, l=l: S.comp(g, "glob") + l * S.comp(g, "loc:A6"))

    def blk(g, **kw):
        r, m = rs[g]
        meth = kw.pop("method", "standard")
        rr = r0_body(r, body) if kw.pop("body", False) else r
        w, _ = sec_weights(rr, m, clip, kw.pop("lam", lam), meth, **kw)
        return S.units(g, block_mean(w, m, edges) - .5)

    add("A3_blk", lambda g: blk(g))
    add("A6_blk", lambda g: blk(g, method="double_centered"))
    add("A3_pool", lambda g: blk(g, sigma=pooled))
    add("A3_shrink", lambda g: blk(g, sigma=math.sqrt((S.gs * sig[g] ** 2 + kappa * pooled ** 2) / (S.gs + kappa))))
    add("A3_huber", lambda g: blk(g, huber=huber))
    add("A3_body", lambda g: blk(g, body=True))
    add("A6_body_blk", lambda g: blk(g, body=True, method="double_centered"))
    # block-approximation errors (A3 exact identity; A6 approximate)
    def relerr(a, b):
        return float(np.mean([math.sqrt(max(S.ip(x - y, x - y), 0) / S.ip(x, x)) for x, y in zip(a, b)
                              if S.ip(x, x) > 0]))
    approx = {"A3_blk_vs_exact": relerr(designs["A3"], designs["A3_blk"]),
              "A6_blk_vs_exact": relerr(designs["A6"], designs["A6_blk"])}
    targets = {"A3": designs["A3"], "A3_body": designs["A3_body"]}
    table = {k: metrics(S, v, targets) for k, v in designs.items()}

    # --- 1. control-variate analysis around the target E[S3]
    cvf, cvse = jackknife(lambda sub: cv_stats(S, [designs["A3"][g] for g in sub], [designs["L"][g] for g in sub]), n)
    cv_out = {k: {"value": float(a), "jackknife_se": float(b)} for k, a, b in zip(
        ("lambda_star", "rel_mse_change_lambda1", "rel_mse_change_lambda_star", "L_mean_share", "corr_S3centered_L"),
        cvf, cvse)}

    # --- 3. block-wise local multipliers
    M = {b: [] for b in range(S.nb)}
    for g in range(n):
        r, m = rs[g]
        w6 = block_mean(sec_weights(r, m, clip, lam, "double_centered")[0], m, edges)
        w3 = block_mean(sec_weights(r, m, clip, lam, "standard")[0], m, edges)
        for b in range(S.nb):
            W = np.zeros_like(w6)
            W[:, b] = w6[:, b] - w3[:, b]
            M[b].append(S.units(g, W))

    def blockfit(sub):
        X = [designs["A3"][g] for g in sub]
        H = np.zeros((S.nb, S.nb))
        h = np.zeros(S.nb)
        for b in range(S.nb):
            Mb = [M[b][g] for g in sub]
            C = cross(S, X, Mb)
            h[b] = float(np.mean(np.diag(C))) - ustat(C)
            for c in range(S.nb):
                H[b, c] = float(np.mean(np.diag(cross(S, Mb, [M[c][g] for g in sub]))))
        ridge = 1e-9 * np.trace(H) / S.nb
        return -np.linalg.solve(H + ridge * np.eye(S.nb), h)
    lb, lbse = jackknife(blockfit, n)

    # --- 4. RM-side locality along the leave-one-out A3 direction
    J = np.zeros((n, S.nb, S.nb))
    for g in range(n):
        r, m = rs[g]
        rb = block_mean(r, m, edges)                       # [G, K]
        u = np.mean([designs["A3"][h] for h in range(n) if h != g], 0)
        unorm = math.sqrt(max(S.ip(u, u), 1e-300))
        for k in range(S.nb):
            dev = rb[:, k] - rb[:, k].mean()
            for b in range(S.nb):
                W = np.zeros((S.gs, S.nb))
                W[:, b] = dev / S.gs
                J[g, k, b] = S.ip(S.units(g, W), u) / unorm
    def loc(sub):
        Jm = J[sub].mean(0)
        K = S.nb
        glob = Jm.sum() / K
        return np.array([np.trace(Jm), glob, np.trace(Jm) - glob, (np.trace(Jm) - glob) / glob if glob != 0 else np.nan,
                         Jm[-1, -1], Jm[-1].sum() - Jm[-1, -1]])
    lf, lse = jackknife(loc, n)
    locality = {k: {"value": float(a), "jackknife_se": float(b)} for k, a, b in zip(
        ("trace", "global_1J1_over_K", "Delta_local", "Delta_over_global", "tail_diag", "tail_offdiag_row"), lf, lse)}
    locality["J_mean"] = J.mean(0).tolist()
    ck = str(data.get("checkpoint", ""))
    return {"checkpoint": ck.replace("\\", "/").rstrip("/").split("/")[-1], "groups": n,   # basename only "group_size": S.gs, "blocks": S.nb,
            "weight_reimplementation_max_abs_err": max(weight_err), "pooled_sigma": pooled,
            "group_sigma": sig, "block_approximation": approx, "estimators": table,
            "control_variate": cv_out, "blockwise_lambda_star": {"value": lb.tolist(), "jackknife_se": lbse.tolist()},
            "rm_locality_along_A3": locality,
            "scope": "REAL gradients at one checkpoint; n = 6 prompt groups; descriptive; exact sign-flip tests"}


def load(path):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    out = {k: d[k] for k in ("labels", "block_edges", "checkpoint", "lambda_local", "config") if k in d}
    out["gram"] = d["gram"].double().numpy()
    out["groups"] = [{"r": g["r"].double().numpy(), "mask": g["mask"].bool().numpy(),
                      "wsec": {a: v.double().numpy() for a, v in g["wsec"].items()}} for g in d["groups"]]
    return out


if __name__ == "__main__":
    res = [analyse(load(p)) for p in sys.argv[2:]]
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, allow_nan=True)
    for r in res:
        cv = r["control_variate"]
        print(r["checkpoint"], "weights err %.1e" % r["weight_reimplementation_max_abs_err"],
              "| L mean-zero p=%.3f" % r["estimators"]["L"]["mean_zero_signflip_p"],
              "| lambda*=%.2f±%.2f" % (cv["lambda_star"]["value"], cv["lambda_star"]["jackknife_se"]),
              "| Delta/global=%.2f" % r["rm_locality_along_A3"]["Delta_over_global"]["value"])
