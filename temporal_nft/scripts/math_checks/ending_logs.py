"""Ending heterogeneity in the training logs (class E; MATH_V3 sec. 9). Read-only, numpy only.

Each train_log.jsonl row has "r": the G x T per-second RM scores of that update's group (training prompts,
not evaluation data). For every window of 80 updates this reports, pooled within groups:
  share_end   = sum Var_i(n_E/T * end_i) / sum Var_i(R_i)       end's share of the whole-clip variance
  corr_R_end  = within-group corr(R_i, end_i)                     what the A3 credit sees of the ending
  corr_dc_end = within-group corr(mean_E DC(r)_i, end_i)          what A6's interaction term sees
  het_end     = mean_g sd_i(end_i - R_i)                          ending heterogeneity relative to own clip
  het_body    = mean_g sd_i(body_i - R_i)
  common_end  = mean_g mean_i(end_i - R_i)                        shared ending profile (removed by DC)
with end_i = mean_{k in last n_E} r_ik, body_i = mean of the rest, R_i = mean_k r_ik.
Usage: python ending_logs.py RESULTS_DIR RUN [RUN ...] > out.json
"""
import json
import sys
from pathlib import Path

import numpy as np

N_END = 5


def group_stats(r, n_end=N_END):
    r = np.asarray(r, float)
    G, T = r.shape
    R = r.mean(1)
    end = r[:, -n_end:].mean(1)
    body = r[:, :-n_end].mean(1)
    dc = r - R[:, None]
    dc = dc - dc.mean(0, keepdims=True)
    dc_end = dc[:, -n_end:].mean(1)
    c = lambda x: x - x.mean()
    return {"varR": c(R).var(), "var_endpart": c(end * n_end / T).var(), "cov_R_end": (c(R) * c(end)).mean(),
            "var_end": c(end).var(), "cov_dc_end": (c(dc_end) * c(end)).mean(), "var_dc_end": c(dc_end).var(),
            "het_end": (end - R).std(), "het_body": (body - R).std(), "common_end": (end - R).mean(),
            "end_mean": end.mean(), "body_mean": body.mean()}


def summarize(rows):
    s = {k: np.array([x[k] for x in rows]) for k in rows[0]}
    out = {"n": len(rows),
           "share_end": s["var_endpart"].sum() / s["varR"].sum(),
           "corr_R_end": s["cov_R_end"].sum() / np.sqrt(s["varR"].sum() * s["var_end"].sum()),
           "corr_dc_end": s["cov_dc_end"].sum() / np.sqrt(s["var_dc_end"].sum() * s["var_end"].sum()),
           "sdR": float(np.sqrt(s["varR"].mean()))}
    for k in ("het_end", "het_body", "common_end", "end_mean", "body_mean"):
        out[k] = float(s[k].mean())
    return out


def analyse(path, window=80):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    stats = [group_stats(x["r"]) for x in rows if x.get("r")]
    return [summarize(stats[i:i + window]) for i in range(0, len(stats), window)]


if __name__ == "__main__":
    base = Path(sys.argv[1])
    print(json.dumps({run: analyse(base / run / "train_log.jsonl") for run in sys.argv[2:]}, default=float))
