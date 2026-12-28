"""Apply the pre-registered D1-ext A6@2560 rules (../D1X_A6_PREREG.md, including its addendum) to the outputs of the
frozen analysis scripts.  Reads only their JSON outputs; computes no new statistics except the stated comparisons.
usage: python d1x_a6_judge.py CONFIRM.json BSG_SUBSET.json REWARD_COV.json OUT.json
  CONFIRM.json    = d1_analysis.py OUT d1x_gram.pt --groups 6:N
  BSG_SUBSET.json = bsg_subset.py OUT d1x_gram.pt 6
  REWARD_COV.json = reward_cov.py OUT d1x_gram.pt --groups 6:N"""
import json, math, sys

A3_VAR_RATIO, A3_VAR_RATIO_SE = 3.04, 0.41      # registered reference (A3@2560, reward_cov_d1x.json)


def first(x):
    return x[0] if isinstance(x, list) else x


def main(conf_p, bsg_p, cov_p, out_p):
    C, B, V = first(json.load(open(conf_p))), first(json.load(open(bsg_p))), json.load(open(cov_p))
    E = C["estimators"]
    p = {k: E[k]["mean_zero_signflip_p"] for k in ("A3", "A6", "L", "L_perm", "A3_body", "A6_body_blk")}
    snr = {k: E[k]["snr"] for k in ("A3", "A6", "L")}
    n = int(C["groups"])
    confirmatory = n >= 22
    if p["A3"] > 0.05 and p["A6"] > 0.05:
        q1 = "undecidable (A3 and A6 both p > .05 under the standard reward)"
    else:
        q1 = bool(p["A3_body"] > 0.05 and p["A6_body_blk"] > 0.05)
    q2 = bool(p["L"] < 0.05 and p["L_perm"] > 0.05)
    tail_share, tail_se = B["K_diag_share"][-1], B["K_diag_share_jackknife_se"][-1]
    q3 = bool(tail_share - 2 * tail_se > 0.20)
    vr, vr_se = V["summary"]["var_ratio_tail_body"], V["jackknife_se"]["var_ratio_tail_body"]
    gap = A3_VAR_RATIO - vr
    q5 = bool(gap > 2 * math.sqrt(A3_VAR_RATIO_SE ** 2 + vr_se ** 2))
    res = {"label": "REAL gradients, A6@2560 (seed 45), D1-ext confirmation set (groups 6+)",
           "confirmation_groups": n, "confirmatory": confirmatory,
           "note": None if confirmatory else "fewer than 22 confirmation groups: every Q is descriptive only",
           "Q1_remaining_signal_tail_only": {"holds": q1, "p": {k: p[k] for k in ("A3", "A6", "A3_body", "A6_body_blk")}},
           "Q2_U1prime_premise_falsified_again": {"holds": q2, "p_L": p["L"], "p_L_perm": p["L_perm"]},
           "Q3_tail_energy_lever": {"holds": q3, "tail_share": tail_share, "jackknife_se": tail_se, "threshold": 0.20},
           "Q4_descriptive": {"snr": snr, "p": {k: p[k] for k in ("A3", "A6", "L")}},
           "Q5_var_ratio_lower_than_A3": {"holds": q5, "A6": vr, "A6_se": vr_se, "A3_reference": A3_VAR_RATIO,
                                          "A3_se": A3_VAR_RATIO_SE, "gap": gap,
                                          "needed": 2 * math.sqrt(A3_VAR_RATIO_SE ** 2 + vr_se ** 2)},
           "Q6_descriptive": {"corr_tail_body": V["summary"]["corr_tail_body"],
                              "se": V["jackknife_se"]["corr_tail_body"],
                              "corr_tail_tail": V["summary"]["corr_tail_tail"]}}
    json.dump(res, open(out_p, "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v)[:240])


if __name__ == "__main__":
    main(*sys.argv[1:5])
