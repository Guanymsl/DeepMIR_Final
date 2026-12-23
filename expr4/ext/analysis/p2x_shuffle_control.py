"""Shuffled-reward control: the preregistered analysis (ext/docs/SHUFFLE_CONTROL_PREREG.md, committed before any
SHUF_* record). D100, 50 steps, raw weights at update 125, same-card Base; paired prompt bootstrap (4000 draws, the
first 1000 for FAD, generator seed 42 = ext/phase2_paired_results.py and the report tables).

  T_s = FAD(shuffled) - FAD(Base)          damage without reward information
  R_s = FAD(informative) - FAD(shuffled)   damage added by the reward information
  supported = positive in all three seeds and the s42 95 % interval excludes 0

Usage (CPU): python ext/analysis/p2x_shuffle_control.py EXPR4_ROOT REFERENCE_DIR OUT.json
REFERENCE_DIR holds the locked D100 VGGish reference (reference.npz, reference.json)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1])]

SEEDS = (42, 43, 44)
BASE = "P2_WS2_recover_X01b"
INFORMATIVE, SHUFFLED = "P2_RSF_base_s{}", "SHUF_NFT_s{}"
ROUND = 125
AUDIO = ("lufs", "crest_db", "fade5")                       # descriptive, from the wav files (ext/w29.clip_features)
N_BOOT, N_FAD, RNG = 4000, 1000, 42
SIZE_RATIO = 0.9                                              # preregistration, amendment 1


def label(t: dict, r: dict, m3: dict) -> str:
    """The preregistered table. Each argument: {seed: {"delta": x, "ci95": [lo, hi]} or None}."""
    if any(d.get(s) is None for d in (t, r, m3) for s in SEEDS):
        return "UNRESOLVED"
    ts, rs = supported(t), supported(r)
    out = {(True, True): "BOTH", (False, True): "REWARD", (True, False): "TRAINING",
           (False, False): "UNRESOLVED"}[(ts, rs)]
    return out + (" + M3_ROSE" if supported(m3) else "")


def supported(d: dict) -> bool:
    return bool(all(d[s]["delta"] > 0 for s in SEEDS) and d[42]["ci95"][0] > 0)


def interval(point, draws) -> dict:
    lo, hi = np.quantile(draws, [.025, .975]).tolist()
    return {"delta": float(point), "ci95": [lo, hi]}


def arm(root: Path, item: str, base: bool):
    """One accepted evaluation: status PASS and the scored files equal the hashes that the status records."""
    import common as C
    from ext import phase2_paired_results as P
    folder = root / "ext" / item
    st = C.read_json(folder / "STATUS.json") or {}
    if st.get("state") != "PASS" or st.get("mock_rm") is not False or st.get("limited") or st.get("failed"):
        raise ValueError(f"{item}: expected an accepted full run, found {st.get('state')}")
    evd = folder if base else folder / "run" / "evd"
    if not base and int(st["result"]["evd"]["round"]) != ROUND:
        raise ValueError(f"{item}: evaluated at round {st['result']['evd']['round']}, expected {ROUND}")
    for name in ("per_clip.csv", "_features.npz"):
        key = (evd / name).relative_to(root).as_posix()
        want = st["outputs"].get(key)
        if want is None and base and name == "_features.npz":
            continue                                         # the Base run predates the registration of this file;
        if want != C.sha256_file(evd / name):                # its FAD is checked against set_metrics.json below
            raise ValueError(f"{item}: {name} differs from the accepted STATUS")
    ids, metrics, frames = P.load_arm(evd, "base" if base else None)
    rows = {r["prompt_id"]: r for r in P.read_csv(evd / "per_clip.csv")
            if int(r["steps"]) == 50 and float(r["cfg_scale"]) == 1.0 and (not base or r["model"] == "base")}
    sets = C.read_json(evd / "set_metrics.json") or {}
    fad = [float(v["fad"]) for k, v in sets.items() if k.endswith("|cfg1|s50") and (not base or k.endswith("|base|cfg1|s50"))]
    if len(fad) != 1:
        raise ValueError(f"{item}: {len(fad)} matching groups in set_metrics.json")
    return {"ids": ids, "metrics": metrics, "frames": frames, "fad": fad[0], "paths": [rows[i]["path"] for i in ids]}


def audio_features(root: Path, paths: list[str]) -> dict:
    from ext import w29
    f = [w29.clip_features(root / p) for p in paths]
    return {k: np.array([x[k] for x in f], dtype=np.float64) for k in AUDIO}


def displacement(root: Path, item: str) -> float:
    """D = scale x ||BA||_F of the final raw adapter (descriptive)."""
    import torch
    from ext import rubric_gate as RG
    sd = torch.load(root / "ext" / item / "run" / "checkpoints" / f"round_{ROUND:03d}" / "state.pt",
                    map_location="cpu", weights_only=False)
    r, a = RG._lora_ra(root, item, sd)
    return RG.effective_displacement(sd["lora"], a / r)


def round_correlations(log: list[dict]) -> np.ndarray:
    """shuf_corr per round; an empty cell (four equal rewards) is undefined, not an error."""
    return np.array([float(x["shuf_corr"] or "nan") for x in log])


def update_size(d: dict) -> dict:
    """Amendment 1: D(shuffled) / D(informative) per seed, and whether the update-size explanation stays open."""
    ratio = {s: d[f"shuf_s{s}"] / d[f"inf_s{s}"] if f"shuf_s{s}" in d else None for s in SEEDS}
    return {"ratio": ratio, "open": any(x is None or x < SIZE_RATIO for x in ratio.values())}


def analyse(root: Path, reference: Path, audio: bool = True) -> dict:
    import common as C
    from ext import phase2_quality_gate as G
    names = {"base": BASE, **{f"inf_s{s}": INFORMATIVE.format(s) for s in SEEDS},
             **{f"shuf_s{s}": SHUFFLED.format(s) for s in SEEDS}}
    arms, missing = {}, {}
    for key, item in names.items():
        try:
            arms[key] = arm(root, item, key == "base")
        except (ValueError, KeyError, TypeError, OSError) as e:
            if not key.startswith("shuf"):
                raise
            missing[key] = f"{type(e).__name__}: {e}"        # reported; the label is then UNRESOLVED
    ids = arms["base"]["ids"]
    if any(a["ids"] != ids for a in arms.values()):
        raise ValueError("the prompt sets differ")
    meta = C.read_json(reference / "reference.json")
    index = {p: i for i, p in enumerate(meta["ids"])}
    if set(index) != set(ids):
        raise ValueError("the reference is not the D100 reference")
    with np.load(reference / "reference.npz", allow_pickle=False) as z:
        ref = z["vggish"][[index[p] for p in ids]].astype(np.float64)
    draws = np.random.default_rng(RNG).integers(len(ids), size=(N_BOOT, len(ids)))
    S = {}
    for key, a in arms.items():                              # draws_for refuses a FAD that is not the accepted one
        v = dict(a["metrics"], **(audio_features(root, a["paths"]) if audio else {}))
        S[key] = G.draws_for(v, a["frames"], ref, a["fad"], draws)

    def diff(x, y):
        if x not in S or y not in S:
            return None
        return {m: interval(S[x][m][0] - S[y][m][0], S[x][m][1] - S[y][m][1]) for m in S[x]}

    out = {"items": names, "missing": missing, "absolute": {k: {m: float(v[0]) for m, v in s.items()} for k, s in S.items()},
           "T_shuffled_minus_base": {s: diff(f"shuf_s{s}", "base") for s in SEEDS},
           "R_informative_minus_shuffled": {s: diff(f"inf_s{s}", f"shuf_s{s}") for s in SEEDS},
           "informative_minus_base": {s: diff(f"inf_s{s}", "base") for s in SEEDS}}
    if audio:
        out["displacement"] = {k: displacement(root, names[k]) for k in arms if k != "base"}
        out["update_size"] = update_size(out["displacement"])
    pick = lambda d, m: {s: (d[s] or {}).get(m) for s in SEEDS}
    t, r = pick(out["T_shuffled_minus_base"], "fad"), pick(out["R_informative_minus_shuffled"], "fad")
    out["label"] = label(t, r, pick(out["T_shuffled_minus_base"], "m3"))
    if out["label"].startswith("BOTH"):
        out["training_share"] = {s: t[s]["delta"] / (t[s]["delta"] + r[s]["delta"]) for s in SEEDS}
    out["realised_correlation"] = {}
    for s in SEEDS:
        if f"shuf_s{s}" in arms:
            log = C.read_csv(root / "ext" / SHUFFLED.format(s) / "run" / "training_log.csv")
            c = round_correlations(log)
            out["realised_correlation"][s] = {"mean": float(np.nanmean(c)), "rounds": len(c),
                                              "undefined": int(np.isnan(c).sum())}
    return out


def main(argv: list[str]) -> int:
    root, reference, target = (Path(x) for x in argv)
    out = analyse(root, reference)
    target.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out["label"], out["missing"] or "", out.get("displacement"))
    for name in ("T_shuffled_minus_base", "R_informative_minus_shuffled", "informative_minus_base"):
        for s, d in out[name].items():
            if d:
                print(name, s, " ".join(f"{m} {d[m]['delta']:+.4g} [{d[m]['ci95'][0]:+.4g}, {d[m]['ci95'][1]:+.4g}]"
                                        for m in ("fad", "m3", "clap", "kl_passt", "centroid_hz")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
