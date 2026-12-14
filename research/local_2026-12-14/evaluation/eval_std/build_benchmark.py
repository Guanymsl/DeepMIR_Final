"""Write the top-level BENCHMARK_RESULTS.csv: every locally computed row (results/BENCHMARK_RESULTS_local.csv) plus one
STATUS row for every (arm x milestone x metric) cell that has no local number, so missing evidence is visible instead of
silently absent. Status vocabulary (fixed): done | not evaluated | missing WAV | missing checkpoint | missing reference |
evaluator not validated. Nothing here is a number we did not compute; status rows have empty value columns.
usage: python eval_std/build_benchmark.py"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

ARMS = ["A0", "A1", "A2", "A3", "A6", "A6_perm", "fixed_lam0.25", "anneal", "B1", "RobustNorm"]
MILESTONES = [640, 1280, 2560]
# training state as recorded in TNFT docs / ledger (review/BASELINE_FAIRNESS_REVIEW.md section 1)
# as recorded in the TNFT docs / ledger read on 12-14; the cluster may hold runs not recorded there
TRAINED = {
    "A0": {640, 1280, 2560},                      # base model: no training
    "A1": {640},                                  # lr 1e-5 (3 seeds); lr 1e-4 / 3e-4 s42 only, 640 only
    "A2": set(),                                  # corrected version (84af537) never GPU-trained; old A2 had B1/B2 bugs
    "A3": {640, 1280, 2560},
    "A6": {640, 1280, 2560},
    "A6_perm": {640, 1280, 2560},
    "fixed_lam0.25": set(),                       # prepared, not submitted
    "anneal": {1280},                             # s50 A6->A3 switch at update 160, one seed
    "B1": {2560},
    "RobustNorm": set(),                          # not yet trained
}
TIERS = [
    # (metric, tier, local status when the WAV exists locally, note)
    ("aime_R", "P", "done", "training reward model: NOT an independent evaluator"),
    ("audiobox_CE/CU/PC/PQ", "P", "done", "independent proxy; not validated against human preference (B6)"),
    ("muq_sim_full", "P", "done", "text-audio proxy; CC-BY-NC weights; not validated against human preference"),
    ("CLAP_score", "P", "not evaluated", "no local CLAP weights; cluster (user decision 12-14)"),
    ("signal(trailing silence, fade, clipping, flatness, HF)", "P", "done", "descriptive"),
    ("FD/KID drift vs A0", "D", "done", "drift, NOT FAD (reference = generated A0)"),
    ("FAD-CLAP-music (fadtk, FMA-Pop)", "S", "missing reference", "cluster; check fadtk/stats/fma_pop.npz keys first"),
    ("FAD-inf (fadtk --inf)", "S", "missing reference", "cluster"),
    ("FAD-VGGish (fadtk)", "S", "missing reference", "cluster"),
    ("FD-MERT L12/L4 (fadtk)", "S", "missing reference", "cluster; local FD-MERT is not the fadtk input (Tier S table)"),
    ("KL-PaSST (stable-audio-metrics)", "S", "missing reference", "blocker B11: no lawfully obtainable paired MusicCaps audio"),
    ("human preference", "H", "not evaluated", "no data (B6)"),
]
LOCAL = {("A0", 2560): "regen2560 s42+s45 (40 prompts)", ("A3", 2560): "regen2560 s42+s45 (40 prompts)",
         ("A6", 2560): "regen2560 s42+s45 (40 prompts)", ("A6_perm", 2560): "regen2560 s45 (40 prompts)",
         ("B1", 2560): "regen2560 s42 (40 prompts)",
         ("A3", 1280): "pair1280 s42, s50 (24 prompts)", ("A6", 1280): "pair1280 s42, s50 (24 prompts)",
         ("anneal", 1280): "pair1280 s50 (24 prompts)"}


def main():
    res = core.ROOT / "results"
    local = list(csv.DictReader(open(res / "BENCHMARK_RESULTS_local.csv", encoding="utf-8")))
    cols = list(local[0].keys()) + ["tier", "note"]
    out = []
    for r in local:
        r = dict(r)
        r["status"] = "done" if r["status"].startswith("done") else r["status"]
        if r["metric"].startswith("aime"):
            r["note"] = "training reward model: NOT an independent evaluator"
        if "unreliable" in r.get("variant", ""):
            r["status"] = "evaluator not validated"
            r["note"] = "n < d: estimator unreliable (METRIC_RELIABILITY R2)"
        r["tier"] = "D" if r["metric"].startswith(("FD", "KID")) else "P"
        if r["arm"] == "A6to3_switch":
            r["arm"] = "anneal"
            r["note"] = (r.get("note") or "") + " anneal = A6 switched to A3 (lambda 0) at update 160, seed 50"
        out.append(r)
    for arm in ARMS:
        for ms in MILESTONES:
            for metric, tier, st_local, note in TIERS:
                if arm == "A0" and ms != 2560:
                    continue  # the base model has one row block
                loc = LOCAL.get((arm, ms))
                if ms not in TRAINED[arm]:
                    st, why = "missing checkpoint", "never trained at this budget (BASELINE_FAIRNESS_REVIEW)"
                elif tier == "S" or tier == "H" or metric == "CLAP_score":
                    st, why = st_local, note
                else:  # the formal 300-prompt x >=3-seed cell; any local subset is reported separately above
                    st, why = "missing WAV", "checkpoint on the cluster; 300-prompt development WAVs not on the laptop"
                out.append({c: "" for c in cols} | dict(set="dev300 (formal)", budget=ms if arm != "A0" else 0,
                                                       arm=arm, metric=metric, tier=tier, status=st,
                                                       note=why + (f"; local subset: {loc}" if loc else ""),
                                                       source="coverage"))
    with open(core.ROOT / "BENCHMARK_RESULTS.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n", restval="")
        w.writeheader()
        w.writerows(out)
    from collections import Counter
    print(len(out), dict(Counter(r["status"] for r in out)))


if __name__ == "__main__":
    main()
