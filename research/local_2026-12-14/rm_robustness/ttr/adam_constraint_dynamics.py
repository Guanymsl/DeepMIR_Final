"""AdamW x dual-penalty dynamics: recompute the numbers of ADAM_CONSTRAINT_DYNAMICS.md from the private train logs.
Prints aggregates only (no prompt ids, no reward arrays).  usage: python adam_constraint_dynamics.py
Checkpoint statistics (rms m_hat, sqrt(mean v_hat), median sqrt v_hat, rms(m_hat/sqrt v_hat)) are copied from
update_scale/T3_S46_INTERIM.md lines 23-27 (REAL, measured by others from the step-640 checkpoints)."""
import json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent / "private_logs"
RUNS = dict(PDA6="dm_pd_lane1_s46_PDA6", A3="monday_budget2560_A3_s46_lane1",
            A6="monday_budget2560_A6_s46_lane1", DMA6="dm_lr_lane1_s46_DMA6")
B1, B2, EPS_T = 0.9, 0.999, 7.7e-4
CK = {  # T3_S46_INTERIM.md:25-27  (rms_dir, sqrt_mean_vhat, median_sqrt_vhat, rms_mhat)
    "PDA6": (0.091, 2.88e-5, 2.76e-6, 2.41e-6),
    "A3": (0.276, 5.74e-6, 4.06e-7, 1.40e-6),
    "A6": (0.578, 1.84e-5, 1.56e-6, 9.52e-6)}


def load(name):
    rows = [json.loads(l) for l in open(HERE / RUNS[name] / "train_log.jsonl", encoding="utf-8")]
    return [r["gradient_norm"] for r in rows], [r["reference_deviation"] for r in rows]


def vsum(g, t=None):
    """sum_i v_hat_i at step t (exact identity if no clipping): (1-b2) sum b2^(t-s) g_s^2 / (1-b2^t)."""
    t = len(g) if t is None else t
    return sum((1 - B2) * B2 ** (t - s) * g[s - 1] ** 2 for s in range(1, t + 1)) / (1 - B2 ** t)


def m2_noise(g, t=None):
    """||m_hat||^2 if gradients were uncorrelated across steps."""
    t = len(g) if t is None else t
    return sum(((1 - B1) * B1 ** (t - s)) ** 2 * g[s - 1] ** 2 for s in range(1, t + 1)) / (1 - B1 ** t) ** 2


def main():
    G, D = {}, {}
    for k in RUNS:
        G[k], D[k] = load(k)
    print("max gradient_norm (max_grad_norm = 1.0 => clip never active if < 1):",
          {k: round(max(v), 4) for k, v in G.items()})
    V = {k: vsum(g) for k, g in G.items()}
    print("scalar proxy sqrt(sum v_hat) ratio PDA6/A3 = %.3f, PDA6/A6 = %.3f, PDA6/DMA6 = %.3f" % (
        math.sqrt(V["PDA6"] / V["A3"]), math.sqrt(V["PDA6"] / V["A6"]), math.sqrt(V["PDA6"] / V["DMA6"])))
    # identity check: N = sum v_hat / mean v_hat must be the same LoRA size for every run
    for k in CK:
        print("implied parameter count N[%s] = %.4g" % (k, V[k] / CK[k][1] ** 2))
    g = G["PDA6"]; t = 640
    tot = vsum(g)
    part = sum((1 - B2) * B2 ** (t - s) * g[s - 1] ** 2 for s in range(380, 421)) / (1 - B2 ** t)
    part2 = sum((1 - B2) * B2 ** (t - s) * g[s - 1] ** 2 for s in range(288, 484)) / (1 - B2 ** t)
    print("PDA6 share of sum v_hat(640) from updates 380-420: %.3f ; from 288-483 (c > c_min): %.3f" % (part / tot, part2 / tot))
    # closed form: spike energy E = sum_spike (g^2/b^2 - 1), b^2 = baseline power
    base = sum(x * x for x in g[200:287]) / 87          # updates 201-287 (pre-activation)
    late = sum(x * x for x in g[560:640]) / 80
    E = sum(x * x / base - 1 for x in g[379:420])
    A = (1 - B2) * E
    print("baseline g^2 (201-287) %.3g, late g^2 (561-640) %.3g, spike energy E(380-420) = %.0f, A = %.2f" % (base, late, E, A))
    for tt in (420, 480, 640, 1000, 2000, 3000):
        F = 1 + A * B2 ** (tt - 420) / (1 - B2 ** tt)
        print("  closed form t=%d: inflation F = %.2f, step factor F^-1/2 = %.2f" % (tt, F, F ** -0.5))
    for rho in (2.0, 1.5, 1.1):
        # large-t approximation tau = ln(A/(rho^2-1))/(1-b2)
        print("  recovery to sqrt(F) = %.1f: about %d updates after the spike (large-t approx)" % (rho, math.log(A / (rho ** 2 - 1)) / (1 - B2)))
    # effective-step prediction: rms(m/sqrt v) ~ ||m_hat|| / sqrt(sum v_hat)
    for k in CK:
        rms_dir, svm, med, rmsm = CK[k]
        print("%s: aggregate ||m||/sqrt(sum v) = %.3f (checkpoint rms dir %.3f); kappa = ||m||^2 / noise-only = %.2f" % (
            k, rmsm / svm, rms_dir, (rmsm ** 2 * V[k] / svm ** 2) / m2_noise(G[k])))
    print("noise-only floor sqrt((1-b1)/(1+b1)) = %.3f" % math.sqrt((1 - B1) / (1 + B1)))
    for k in G:
        print("late (561-640) rms grad %s = %.4f ; late grad / sqrt(sum v_hat) = %.2f" % (
            k, math.sqrt(sum(x * x for x in G[k][560:640]) / 80), math.sqrt(sum(x * x for x in G[k][560:640]) / 80 / V[k])))
    # c -> gradient: penalty-dominated updates, ratio gradient_norm / (c * sqrt(D))
    dual = [json.loads(l) for l in open(HERE / RUNS["PDA6"] / "dual_reference.jsonl", encoding="utf-8")]
    print("u, c_used, D_u/eps, grad, grad/(c*sqrt(D_u))  (390-420)")
    for r in dual[384:425:3]:
        u = r["update"]; c = r["c_used"]; d = r["D_u"]
        print("  %d %.1f %.2f %.3f %.2f" % (u, c, d / EPS_T, G["PDA6"][u - 1], G["PDA6"][u - 1] / (c * math.sqrt(d))))
    print("final-20 D/eps: PDA6 %.2f A6 %.2f A3 %.2f DMA6 %.2f" % tuple(sum(D[k][-20:]) / 20 / EPS_T for k in ("PDA6", "A6", "A3", "DMA6")))


if __name__ == "__main__":
    main()
