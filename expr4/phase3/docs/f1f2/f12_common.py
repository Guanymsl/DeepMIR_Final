"""Shared parts of the F1 and F2 analyses: reading accepted evaluations, paired prompt bootstrap, decision rules.

The decision rules are pure functions (tested in test_f12.py). FAD and its bootstrap reuse the code of the finished control
(ext.phase2_quality_gate.draws_for), which refuses a FAD that is not the accepted one. A clip without a finite value (silence has no
centroid) takes its prompt out of all arms for the per-clip metrics; FAD keeps all 100 clips. CPU only."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
N_BOOT, N_FAD, RNG = 4000, 1000, 42
Z, T2 = 1.96, 4.303                      # normal quantile; Student t quantile with 2 degrees of freedom
ROUND, MAX_LOST = 125, 10
PER_CLIP = ("centroid_hz", "m3", "clap", "kl_passt", "hf_ratio")
METRICS = ("fad",) + PER_CLIP


# ---------------------------------------------------------------------------------------------------- decision rules
def summary(points, boots) -> dict:
    """points: the contrast in each of the three seeds; boots: {seed index: draws}, the same draws for every seed."""
    p, b = np.asarray(points, float), np.asarray(boots, float)
    if p.shape != (3,) or b.ndim != 2 or b.shape[0] != 3 or not (np.isfinite(p).all() and np.isfinite(b).all()):
        raise ValueError("a contrast needs three seeds with finite values")
    q = lambda x: np.quantile(x, [.025, .975]).tolist()                                                   # noqa: E731
    m = b.mean(axis=0)
    half = float(np.sqrt((Z * m.std(ddof=1)) ** 2 + (T2 * p.std(ddof=1) / np.sqrt(3)) ** 2))
    return {"seeds": {str(s): {"delta": float(p[i]), "ci95": q(b[i])} for i, s in enumerate(SEEDS)},
            "mean": float(p.mean()), "mean_ci95": q(m), "seed_ci95": [float(p.mean() - half), float(p.mean() + half)]}


def direction(c: dict) -> int:
    """+1 / -1: all three seeds have this sign and the interval of the three-seed mean excludes 0. Otherwise 0."""
    d, (lo, hi) = [v["delta"] for v in c["seeds"].values()], c["mean_ci95"]
    return 1 if min(d) > 0 and lo > 0 else -1 if max(d) < 0 and hi < 0 else 0


def seed_word(c: dict) -> str:
    lo, hi = c["seed_ci95"]
    return "SEED_ROBUST" if lo > 0 or hi < 0 else "NOT_SEED_ROBUST"


def verdict(c: dict, sign: int) -> dict:
    """sign: the expected direction. The seed word is attached to supported and reversed contrasts only."""
    d = direction(c)
    word = {sign: "SUPPORTED", -sign: "REVERSED", 0: "NOT_SUPPORTED"}[d]
    return {"verdict": word, "seed": seed_word(c) if d else None}


# ------------------------------------------------------------------------------------------------------------ reading
def why(e: Exception, *paths) -> str:
    """The error as text, with the folders of this machine replaced by PATH (the results are published)."""
    text = f"{type(e).__name__}: {e}"
    forms = {f for p in paths if p for q in (Path(p), Path(p).resolve()) if q.is_absolute()
             for f in (repr(str(q))[1:-1], str(q), q.as_posix())}
    for f in sorted(forms, key=len, reverse=True):
        text = text.replace(f, "PATH")
    return text


def setup(expr4: Path) -> None:
    sys.path[:0] = [str(expr4), str(expr4 / "ext" / "analysis")]


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read_evd(folder: Path, model: str | None = None) -> dict:
    """One D100 arm from its evaluation folder. As ext.phase2_paired_results.load_arm, but a per-clip value may be missing (NaN)."""
    import common as C
    from ext import score as S
    rows = sorted((r for r in C.read_csv(folder / "per_clip.csv") if int(r["steps"]) == 50 and float(r["cfg_scale"]) == 1.0
                   and (model is None or r["model"] == model)), key=lambda r: r["prompt_id"])
    ids = [r["prompt_id"] for r in rows]
    if len(ids) != 100 or len(set(ids)) != 100 or any(int(r["k"]) != 0 for r in rows):
        raise ValueError(f"{folder}: not one clip for each of 100 prompts")
    with np.load(folder / "_features.npz", allow_pickle=False) as z:
        index = {str(k): i for i, k in enumerate(z["keys"])}
        if len(index) != len(z["keys"]):
            raise ValueError(f"{folder}: duplicate feature keys")
        frames = z["vggish"][[index[S.clip_key(r)] for r in rows]].astype(np.float64)
    if frames.shape != (100, 10, 128) or not np.isfinite(frames).all():
        raise ValueError(f"{folder}: wrong VGGish features")
    sets = C.read_json(folder / "set_metrics.json") or {}
    fad = [float(v["fad"]) for k, v in sets.items() if model is None or k.endswith(f"|{model}|cfg1|s50")]
    if len(fad) != 1:
        raise ValueError(f"{folder}: {len(fad)} matching groups in set_metrics.json, expected 1")
    return {"ids": ids, "metrics": {m: np.array([num(r[m]) for r in rows]) for m in PER_CLIP}, "frames": frames, "fad": fad[0],
            "paths": [r["path"] for r in rows]}


def accepted(root: Path, item: str, files: list[Path], unregistered: tuple = ()) -> dict:
    """STATUS is a complete real PASS and records the sha256 of every file that is read."""
    import common as C
    st = C.read_json(root / "ext" / item / "STATUS.json") or {}
    if st.get("state") != "PASS" or st.get("mock_rm") is not False or st.get("limited") or st.get("failed"):
        raise ValueError(f"{item}: expected an accepted full run, found {st.get('state')}")
    for f in files:
        key = f.relative_to(root).as_posix()
        want = (st.get("outputs") or {}).get(key)
        if want is None and f.name in unregistered:
            continue
        if want != C.sha256_file(f):
            raise ValueError(f"{item}: {key} differs from the accepted STATUS or is not registered in it")
    return st


def trained(root: Path, item: str, base: bool = False) -> dict:
    """The accepted evaluation of a training run at its last update, or of the same-card Base run."""
    folder = root / "ext" / item / ("." if base else "run/evd")
    # the Base run predates the registration of its feature file; its FAD is checked against set_metrics.json in bootstrap()
    st = accepted(root, item, [folder / "per_clip.csv", folder / "_features.npz"], ("_features.npz",) if base else ())
    if not base and int(st["result"]["evd"]["round"]) != ROUND:
        raise ValueError(f"{item}: evaluated at update {st['result']['evd']['round']}, expected {ROUND}")
    return read_evd(folder, "base" if base else None)


def displacement(root: Path, item: str) -> float:
    """scale x ||BA||_F of the adapter that was evaluated: the state file must have the sha256 that the evaluation recorded."""
    import common as C
    import p2x_shuffle_control as P
    pin = C.read_json(root / "ext" / item / "STATUS.json")["result"]["evd"]["checkpoint_sha256"]
    if C.sha256_file(root / "ext" / item / "run" / "checkpoints" / f"round_{ROUND:03d}" / "state.pt") != pin:
        raise ValueError(f"{item}: the adapter file is not the evaluated one")
    return float(P.displacement(root, item))


def reference_frames(reference: Path, ids: list[str]) -> np.ndarray:
    import common as C
    index = {p: i for i, p in enumerate(C.read_json(reference / "reference.json")["ids"])}
    if set(index) != set(ids):
        raise ValueError("the reference is not the D100 reference")
    with np.load(reference / "reference.npz", allow_pickle=False) as z:
        return z["vggish"][[index[p] for p in ids]].astype(np.float64)


def panel_draws(arms: dict) -> dict:
    """keep: prompts with a finite value of every per-clip metric in every arm; draws: resampled positions among them."""
    ids = next(iter(arms.values()))["ids"]
    if any(a["ids"] != ids for a in arms.values()):
        raise ValueError("the prompt sets differ")
    ok = {k: np.all([np.isfinite(a["metrics"][m]) for m in PER_CLIP], axis=0) for k, a in arms.items()}
    keep = np.all(list(ok.values()), axis=0)
    n = int(keep.sum())
    return {"keep": keep, "draws": np.random.default_rng(RNG).integers(n, size=(N_BOOT, n)) if n else None,
            "enough": len(ids) - n <= MAX_LOST,
            "report": {"prompts_left_out": [p for p, k in zip(ids, keep) if not k],
                       "clips_without_value": {k: int((~v).sum()) for k, v in ok.items() if not v.all()}}}


def means(values: np.ndarray, d: dict):
    v = np.asarray(values, float)[d["keep"]]
    if not np.isfinite(v).all():
        raise ValueError("a value is missing")
    return v.mean(), v[d["draws"]].mean(axis=1)


def bootstrap(arms: dict, reference: Path, d: dict) -> dict:
    """{arm: {metric: (point, draws)}} with one set of prompt draws for every arm. Per-clip metrics are absent if too many prompts
    are lost."""
    from ext import phase2_quality_gate as G
    ids = next(iter(arms.values()))["ids"]
    ref = reference_frames(reference, ids)
    draws = np.random.default_rng(RNG).integers(len(ids), size=(N_BOOT, len(ids)))
    if N_FAD != 1000:
        raise ValueError("draws_for uses the first 1000 draws for FAD")
    out = {}
    for k, a in arms.items():
        out[k] = {"fad": G.draws_for({}, a["frames"], ref, a["fad"], draws)["fad"]}
        if d["enough"]:
            out[k].update({m: means(a["metrics"][m], d) for m in PER_CLIP})
    return out


def combine(S: dict, terms, metric: str) -> dict:
    """terms(seed) -> {arm: coefficient}. The contrast of one metric over the three seeds."""
    pts, bts = [], []
    for s in SEEDS:
        t = terms(s)
        pts.append(sum(c * S[a][metric][0] for a, c in t.items()))
        bts.append(sum(c * np.asarray(S[a][metric][1]) for a, c in t.items()))
    return summary(pts, bts)


def show(name: str, metric: str, c: dict, extra: str = "") -> str:
    f = lambda x: f"{x:+.4g}"                                                                              # noqa: E731
    per = " ".join(f"{s}:{f(v['delta'])}[{f(v['ci95'][0])},{f(v['ci95'][1])}]" for s, v in c["seeds"].items())
    return (f"{name:<14}{metric:<12}mean {f(c['mean'])} [{f(c['mean_ci95'][0])}, {f(c['mean_ci95'][1])}] "
            f"with seeds [{f(c['seed_ci95'][0])}, {f(c['seed_ci95'][1])}] | {per} {extra}")


def write(target: Path, out: dict) -> None:
    target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


def read_table(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
