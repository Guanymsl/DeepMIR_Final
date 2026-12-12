"""Paired training-seed summary of the post-weekend round (docs/BLITZ_2026-12-13.md)."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tnft.runtime import ROOT, json_write

METRICS = ("R", "bottom10", "CLAP_center10s")
PRIMARY_METRICS = ("R", "bottom10")
# Primary contrasts per branch get one Holm family over R and bottom10; the rest are secondary.
PRIMARY = {
    "theory": (("TH", "A3"), ("TH", "TH_perm"), ("TH", "TH_shift"), ("TH", "A1")),
    "training": (("A3_lr4", "base"), ("TH", "A3"), ("TH_lr4", "A3_lr4")),
}
SECONDARY = {
    "theory": (("TH", "A7"), ("TH", "A6"), ("TH_lambda_0.5", "TH"), ("TH_lambda_2", "TH"),
               ("A6", "A3"), ("A2", "A1"), ("A7", "B2"), ("A7", "B5"), ("A7", "B6"),
               ("C_5s", "A7"), ("A7", "A3"), ("A7", "B1"), ("TH", "base"), ("A3", "base")),
    "training": (("TH", "TH_perm"), ("TH_lr4", "TH_perm_lr4"), ("A3_lr10", "base"),
                 ("TH_lr10", "A3_lr10"), ("A1", "base"), ("A7", "B2"), ("TH", "base"),
                 ("A3", "base")),
}
# Per-second diagnostic: is a gain concentrated in the final seconds, where every clip's
# reward profile drops (docs/CREDIT_THEORY_2026-12-10.md)?
POSITION = (("A7", "A3"), ("TH", "A3"), ("A7", "B1"), ("TH", "TH_perm"))
ENDING = slice(24, 30)


def scores(fold, label):
    path = fold / label / "scores.json"
    if not path.is_file():
        return None
    return {r["example_id"]: r for r in json.loads(path.read_text())["rows"]}


def folds(folder):
    return sorted(p for p in folder.glob("s*_30s") if p.name[1:].split("_")[0].isdigit())


def paired(fold, first, second):
    a, b = scores(fold, first), scores(fold, second)
    if a is None or b is None or len(a) != 300 or a.keys() != b.keys():
        return None
    return a, b


def sign_flip(values):
    n = len(values)
    if n <= 16:
        flips = np.array(list(itertools.product((-1, 1), repeat=n)))
    else:
        flips = np.random.default_rng(20261210).choice((-1, 1), size=(200000, n))
    return float(np.mean(abs((flips * values).mean(1)) >= abs(values.mean()) - 1e-12))


def summarize(effects):
    a = np.asarray(list(effects.values()))
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else None
    width = float(t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
    return {"effects": effects, "n": n, "mean": mean, "sd": sd,
            "ci95": [mean - width, mean + width] if width is not None else None,
            "positive_seeds": int((a > 0).sum()), "negative_seeds": int((a < 0).sum()),
            "paired_sign_flip_p": sign_flip(a) if n > 1 else None}


def contrasts(folder, pairs, primary=()):
    """Per-seed mean paired differences over the 300 shared test captions."""
    rows = []
    for first, second in pairs:
        for metric in METRICS:
            effects = {}
            for fold in folds(folder):
                pair = paired(fold, first, second)
                if pair is not None:
                    a, b = pair
                    effects[int(fold.name[1:].split("_")[0])] = float(
                        np.mean([a[k][metric] - b[k][metric] for k in a]))
            if effects:
                rows.append({"contrast": f"{first}-{second}", "metric": metric,
                             "primary": (first, second) in primary and metric in PRIMARY_METRICS,
                             **summarize(effects)})
    return rows


def holm(rows, primary):
    """Fixed family: every primary contrast on R and bottom10; a missing test counts as p=1."""
    family = []
    for first, second in primary:
        for metric in PRIMARY_METRICS:
            match = [r for r in rows if r["contrast"] == f"{first}-{second}" and r["metric"] == metric
                     and r["paired_sign_flip_p"] is not None]
            family.append((match[0]["paired_sign_flip_p"], match[0]) if match else (1., None))
    previous = 0.
    for i, (p, row) in enumerate(sorted(family, key=lambda x: x[0])):
        previous = max(previous, min(1., (len(family) - i) * p))
        if row is not None:
            row["holm_p"] = previous
            row["holm_family_size"] = len(family)
    return rows


def positions(folder):
    """Seed-averaged per-second paired difference and the share of the R gain in the last 6 s."""
    out = {}
    for first, second in POSITION:
        per_seed = []
        for fold in folds(folder):
            pair = paired(fold, first, second)
            if pair is None:
                continue
            a, b = pair
            # Masked seconds shorten the lists; use only clips with all 30 seconds on both sides.
            keys = [k for k in a if len(a[k].get("r", [])) == 30 and len(b[k].get("r", [])) == 30]
            if keys:
                per_seed.append(np.mean([np.asarray(a[k]["r"]) - np.asarray(b[k]["r"]) for k in keys], axis=0))
        if per_seed:
            profile = np.mean(per_seed, axis=0)
            total = profile.mean()
            ending = profile[ENDING].sum() / 30
            out[f"{first}-{second}"] = {"n_seeds": len(per_seed), "per_second": profile.round(5).tolist(),
                                        "R_gain": float(total), "ending_R_gain": float(ending),
                                        "ending_share_of_R_gain": float(ending / total)
                                        if abs(total) > 1e-6 else None}
    return out


def markdown(branch, gate, rows, position):
    lines = [f"# 週末後實驗彙整({branch} 分支)", "",
             f"分支判定:formal held-out A3−A0 的 R = {gate.get('A3_minus_A0_R')}(來源 {gate.get('source')},"
             f"門檻 {gate.get('threshold')})。", "",
             "每個訓練 seed 先在 300 個 test caption 上取平均配對差，再對 seed 取平均。"
             "標 * 的是主要比較(R、bottom 10%),一起做 Holm 校正；其餘為次要分析。", "",
             "| 比較 | 指標 | 平均差 | 95% CI | seed 數(正/負) | sign-flip p | Holm |",
             "|---|---|---:|---|---|---:|---:|"]
    for r in rows:
        ci = "—" if r["ci95"] is None else f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
        p = "—" if r["paired_sign_flip_p"] is None else f"{r['paired_sign_flip_p']:.3f}"
        h = f"{r['holm_p']:.3f}" if "holm_p" in r else ""
        star = " *" if r["primary"] else ""
        lines.append(f"| {r['contrast']}{star} | {r['metric']} | {r['mean']:+.4f} | {ci} | "
                     f"{r['n']} ({r['positive_seeds']}/{r['negative_seeds']}) | {p} | {h} |")
    lines += ["", "## 逐秒差值(最後 6 秒占 R 增益的比例)", ""]
    for name, d in position.items():
        share = "—" if d["ending_share_of_R_gain"] is None else f"{d['ending_share_of_R_gain']:.2f}"
        lines.append(f"- {name}:{d['n_seeds']} 個 seed,R 增益 {d['R_gain']:+.4f},"
                     f"其中最後 6 秒貢獻 {d['ending_R_gain']:+.4f}(占比 {share})")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "results/weekend/test")
    parser.add_argument("--gate", type=Path, default=ROOT / "results/weekend/blitz_gate.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results/blitz")
    args = parser.parse_args()
    gate = json.loads(args.gate.read_text()) if args.gate.exists() else {"branch": "theory"}
    branch = gate["branch"]
    rows = holm(contrasts(args.folder, PRIMARY[branch] + SECONDARY[branch], PRIMARY[branch]),
                PRIMARY[branch])
    position = positions(args.folder)
    args.out.mkdir(parents=True, exist_ok=True)
    json_write(args.out / "report.json", {"gate": gate, "rows": rows, "positions": position})
    (args.out / "report.md").write_text(markdown(branch, gate, rows, position), encoding="utf-8")
    print(f"{branch}: {len(rows)} contrasts written to {args.out}")


if __name__ == "__main__":
    main()
