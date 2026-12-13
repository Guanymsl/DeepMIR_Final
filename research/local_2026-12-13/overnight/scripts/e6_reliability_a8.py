"""E6: (a) test-retest reliability of the temporal credit signal itself, from Codex's chunk-offset
re-scoring (real RM, offsets 0/2/3/7/8 s); (b) A8 joint-projection feasibility boundaries on real
reward groups (adv_clip, group size, masks). CPU only.
"""
import json
import time
import warnings
from collections import defaultdict

import numpy as np
import torch

import credit_ref as C
from common import B, RES, write

torch.set_num_threads(2)
warnings.filterwarnings("ignore", category=RuntimeWarning)
OFFS = B / "codex_independent_audit/local_audio_checks_2026-12-12/intact_offset_pairs.jsonl"
ROLL = B / "codex_independent_audit/advanced_2026-12-12/cluster_development_and_rollouts.json"


def dc(x):  # double-centre a G x T matrix
    return x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + x.mean()


def reliability():
    by = defaultdict(dict)
    for line in OFFS.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        by[(x["seed"], x["example_id"])][x["label"]] = np.array(x["scores"])  # 5 offsets x 30
    out = {}
    for seed in ("s42_30s", "s45_30s"):
        D0, Do, G0, Go, raw0, rawo = [], [], [], [], [], []
        for (s, ex), arms in by.items():
            if s != seed or len(arms) != 4:
                continue
            X = np.stack([arms[k] for k in sorted(arms)])  # 4 arms x 5 offsets x 30
            d = np.stack([dc(X[:, o]) for o in range(5)], 1)  # 4 x 5 x 30
            D0.append(d[:, 0]); Do.append(d[:, 1:].mean(1))
            g = X.mean(2)  # 4 x 5 row means
            G0.append(g[:, 0] - g[:, 0].mean()); Go.append(g[:, 1:].mean(1) - g[:, 1:].mean())
            raw0.append(X[:, 0]); rawo.append(X[:, 1:].mean(1))
        D0, Do = np.concatenate(D0), np.concatenate(Do)  # (prompts*4) x 30
        G0, Go = np.concatenate(G0), np.concatenate(Go)
        per_t = [float(np.corrcoef(D0[:, t], Do[:, t])[0, 1]) for t in range(30)]
        # share of offset-0 DC variance reproduced by the other offsets (regression slope = shrinkage)
        slope_t = [float((D0[:, t] * Do[:, t]).sum() / (D0[:, t] ** 2).sum()) for t in range(30)]
        tot = float((D0 * Do).sum() / (D0 ** 2).sum())
        out[seed] = {
            "dc_reliability_per_second": per_t,
            "dc_shrinkage_slope_per_second": slope_t,
            "dc_overall_slope": tot,
            "dc_body24_corr": float(np.corrcoef(D0[:, :24].ravel(), Do[:, :24].ravel())[0, 1]),
            "dc_tail6_corr": float(np.corrcoef(D0[:, 24:].ravel(), Do[:, 24:].ravel())[0, 1]),
            "dc_energy_share_tail6": float((D0[:, 24:] ** 2).sum() / (D0 ** 2).sum()),
            "global_rowmean_corr": float(np.corrcoef(G0, Go)[0, 1]),
            "n_groups": int(len(D0) // 4),
            "caveat": "rows are four different models for one prompt, not four samples of one policy",
        }
    return out


def a8_boundaries():
    d = json.loads(ROLL.read_text(encoding="utf-8"))["rollouts"]
    r0 = [np.array(g["r"]) for v in d.values() if not v["config"].get("prompts_per_update")
          for st in ("early", "tail") for g in v[st]]
    r2 = [np.array(g["r"]) for v in d.values() if v["config"].get("prompts_per_update")
          for st in ("early", "tail") for g in v[st]]
    rng = np.random.default_rng(5)
    res = {}

    def run(groups, A, lam, mask_kind, G=None, tag=""):
        reasons, its, times, changed = defaultdict(int), [], [], []
        for r in groups:
            if G is not None and G < r.shape[0]:
                r = r[rng.choice(r.shape[0], G, replace=False)]
            rr = torch.tensor(r, dtype=torch.float64)
            mask = torch.ones_like(rr, dtype=torch.bool)
            if mask_kind == "unequal_len":
                L = rng.integers(24, 31, size=rr.shape[0])
                L[0] = 30
                mask = torch.arange(30)[None] < torch.tensor(L)[:, None]
            C.JOINT_COUNTS.update(groups=0, fallbacks=0, unconverged=0)
            t0 = time.perf_counter()
            w, info = C.credit_weights(rr, mask=mask, method="double_centered", mapping="joint",
                                       strength=lam, adv_clip=A)
            times.append((time.perf_counter() - t0) * 1e3)
            fb = bool(info["joint_fallback"])
            reasons["fallback" if fb else "ok"] += 1
            if not fb:
                its.append(int(info["joint_iterations"]))
                changed.append(float(info["joint_changed_fraction"]))
        n = len(groups)
        res[tag] = {"groups": n, "fallback_frac": reasons["fallback"] / n,
                    "mean_iterations": float(np.mean(its)) if its else None,
                    "max_iterations": int(np.max(its)) if its else None,
                    "mean_ms": float(np.mean(times)), "p99_ms": float(np.percentile(times, 99)),
                    "mean_changed_frac": float(np.mean(changed)) if changed else None}

    for A in (1.0, 1.5, 2.0, 3.0, 5.0):
        for G in (2, 3, 4):
            run(r0, A, 1.0, "full", G=G, tag=f"R0|G{G}|A{A}|lam1|full")
        run(r0, A, 2.0, "full", tag=f"R0|G4|A{A}|lam2|full")
        run(r0, A, 1.0, "unequal_len", tag=f"R0|G4|A{A}|lam1|unequal_len")
        if r2:
            run(r2, A, 1.0, "full", tag=f"R2batch|G32|A{A}|lam1|full")
    # theory check: with full masks the docstring says feasible iff max|z_i| < A
    zmax = []
    for r in r0:
        R = r.mean(1)
        zmax.append(float(np.abs((R - R.mean()) / (R.std() + 1e-4)).max()))
    res["theory_full_mask"] = {"max_abs_group_z_G4": float(np.max(zmax)), "sqrt_G_minus_1": float(np.sqrt(3)),
                               "frac_groups_maxz_ge": {str(A): float(np.mean(np.array(zmax) >= A)) for A in (1.0, 1.5, 2.0)}}
    return res


if __name__ == "__main__":
    write(RES / "e6_reliability_a8.json", {"reliability": reliability(), "a8": a8_boundaries()})
    print("written")
