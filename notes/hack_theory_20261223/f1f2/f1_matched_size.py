"""F1 (F1_MATCHED_SIZE_PREREG.md): matched adapter displacement, informative against shuffled updates.

python f1_matched_size.py EXPR4_CODE EXPR4_ROOT REFERENCE_DIR OUT.json
Items F1_INF_s42..44 and F1_SHUF_s42..44, each with the arms base, full, matched (evd/<arm>/)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import f12_common as F

SCALE = {("inf", 42): .742, ("inf", 43): .512, ("inf", 44): .873,
         ("shuf", 42): 1.347, ("shuf", 43): 1.952, ("shuf", 44): 1.146}
ITEM = {"inf": "F1_INF_s{}", "shuf": "F1_SHUF_s{}"}
TRAINED = {"inf": "P2_RSF_base_s{}", "shuf": "SHUF_NFT_s{}"}
ARMS = ("base", "full", "matched")
EXPECT = {"fad": {"S": 1, "L": 1, "U": 1, "V": 1}, "centroid_hz": {"S": -1, "L": -1, "U": -1, "V": -1}}
SIZE_TOL, CENTROID_TOL, FAD_TOL, OUTPUT_RATIO = .01, .01, .10, .9
TERMS = {"S": lambda s: {f"inf_s{s}_matched": 1, f"shuf_s{s}_full": -1},
         "L": lambda s: {f"inf_s{s}_full": 1, f"shuf_s{s}_matched": -1},
         "U": lambda s: {f"shuf_s{s}_matched": 1, f"shuf_s{s}_base": -1},
         "V": lambda s: {f"inf_s{s}_matched": 1, f"inf_s{s}_base": -1}}


def label(s: str, l: str) -> str:
    if "REVERSED" in (s, l):
        return "CONFLICT"
    return {(True, True): "DIRECTION", (True, False): "DIRECTION_SMALL_ONLY", (False, True): "DIRECTION_LARGE_ONLY",
            (False, False): "NOT_SEPARATED"}[(s == "SUPPORTED", l == "SUPPORTED")]


def size_label(u: str) -> str:
    return "SIZE_EFFECT_" + u


def size_check(D: dict) -> dict:
    """C2: scale x D(adapter) against D of the other adapter of the same seed. A string instead of a number: why D is unknown."""
    out = {}
    for (kind, s), scale in SCALE.items():
        own, want = D[kind, s], D["shuf" if kind == "inf" else "inf", s]
        if isinstance(own, str) or isinstance(want, str):
            out[f"{kind}_s{s}"] = {"error": own if isinstance(own, str) else want, "ok": False}
            continue
        got = scale * own
        out[f"{kind}_s{s}"] = {"D": got, "target": want, "ok": bool(abs(got / want - 1) <= SIZE_TOL)}
    return out


def same_base(a: dict, b: dict) -> dict:
    """C3: two Base arms agree in the centroid of every prompt; a clip without a centroid must be without it in both."""
    if a["ids"] != b["ids"]:
        raise ValueError("the prompt sets differ")
    x, y = a["metrics"]["centroid_hz"], b["metrics"]["centroid_hz"]
    both = np.isfinite(x) & np.isfinite(y)
    worst = float(np.max(np.abs(x[both] / y[both] - 1)))
    return {"largest_relative_centroid_difference": worst,
            "ok": bool(worst <= CENTROID_TOL and (np.isfinite(x) == np.isfinite(y)).all())}


def reproduces(a: dict, b) -> dict:
    """C4: a regenerated full arm agrees with the accepted evaluation in mean centroid and FAD. b a string: it could not be read."""
    if isinstance(b, str):
        return {"error": b, "ok": False}
    x, y = a["metrics"]["centroid_hz"], b["metrics"]["centroid_hz"]
    both = np.isfinite(x) & np.isfinite(y)
    ca, cb = x[both].mean(), y[both].mean()
    return {"centroid": [float(ca), float(cb)], "fad": [a["fad"], b["fad"]],
            "ok": bool(abs(ca / cb - 1) <= CENTROID_TOL and abs(a["fad"] - b["fad"]) <= FAD_TOL)}


def output_distance(arm: dict, base: dict) -> float:
    d = arm["frames"] - base["frames"]
    return float(np.sqrt((d ** 2).mean(axis=(1, 2))).mean())


UNRESOLVED = {"label": "UNRESOLVED", "size": "UNRESOLVED", "informative_small": "UNRESOLVED"}


def decide(S: dict, resolved: bool) -> dict:
    """resolved False (C2 failed): the numbers are kept, no verdict and no seed word is given."""
    have = [m for m in F.METRICS if all(m in a for a in S.values())]
    con = {m: {name: F.combine(S, terms, m) for name, terms in TERMS.items()} for m in have}
    labels = {m: dict(UNRESOLVED) for m in EXPECT}
    for m in EXPECT:
        if not resolved or m not in con:
            continue
        for name, c in con[m].items():
            c.update(F.verdict(c, EXPECT[m][name]))
        v, w = ({n: c[k] for n, c in con[m].items()} for k in ("verdict", "seed"))
        labels[m] = {"label": label(v["S"], v["L"]), "size": size_label(v["U"]), "informative_small": v["V"], "seed_words": w}
    return {"labels": labels, "contrasts": con}


def check_arm(name: str, rows: list[dict], arm: str, scale: float, trained: str, pin: str) -> None:
    """C1: every clip of an arm comes from the pinned adapter at the scale of the table."""
    spec = "base" if arm == "base" else f"ext:{trained}:r125"
    if len(rows) != 100 or {r["checkpoint_spec"] for r in rows} != {spec}:
        raise ValueError(f"{name}: not 100 clips of {spec}")
    if arm != "base" and ({r["checkpoint_sha256"] for r in rows} != {pin}
                          or {float(r["lora_scale"]) for r in rows} != {scale if arm == "matched" else 1.0}):
        raise ValueError(f"{name}: another adapter state or another scale")


def load(root: Path) -> tuple[dict, dict]:
    import common as C
    arms, missing = {}, {}
    for (kind, s), scale in SCALE.items():
        item = ITEM[kind].format(s)
        try:
            trained = C.read_json(root / "ext" / TRAINED[kind].format(s) / "STATUS.json")
            pin = trained["result"]["evd"]["checkpoint_sha256"]                   # the state that was evaluated then
            folders = {a: root / "ext" / item / "evd" / a for a in ARMS}
            F.accepted(root, item, [f / n for f in folders.values() for n in
                                    ("per_clip.csv", "_features.npz", "set_metrics.json", "manifest.csv")])
            got = {}
            for a, folder in folders.items():
                rows = C.read_csv(folder / "manifest.csv")
                check_arm(f"{item}/{a}", rows, a, scale, TRAINED[kind].format(s), pin)
                got[a] = F.read_evd(folder)
            arms.update({f"{kind}_s{s}_{a}": v for a, v in got.items()})
        except (ValueError, KeyError, TypeError, OSError) as e:
            missing[item] = F.why(e, root)
    return arms, missing


def attempt(f, root, *a):
    """The value, or a string that says why there is none."""
    try:
        return f(root, *a)
    except Exception as e:                                                   # any unreadable file: the check fails, the script goes on
        return F.why(e, root)


def main(argv: list[str]) -> int:
    code, root, reference, target = (Path(x) for x in argv)
    F.setup(code)
    arms, missing = load(root)
    if missing:
        F.write(target, {"labels": {m: UNRESOLVED for m in EXPECT}, "missing": missing})
        print("UNRESOLVED", missing)
        return 1
    D = {(k, s): attempt(F.displacement, root, TRAINED[k].format(s)) for k in TRAINED for s in F.SEEDS}
    checks = {"C2_size": size_check(D),
              "C3_base": {f"{k}_s{s}": same_base(arms[f"{k}_s{s}_base"], arms["inf_s42_base"]) for k, s in SCALE},
              "C4_full": {f"{k}_s{s}": reproduces(arms[f"{k}_s{s}_full"], attempt(F.trained, root, TRAINED[k].format(s)))
                          for k, s in SCALE}}
    ok = {c: all(v["ok"] for v in d.values()) for c, d in checks.items()}
    d = F.panel_draws(arms)
    S = F.bootstrap(arms, reference, d)
    out = {**decide(S, ok["C2_size"]), "checks_ok": ok, "checks": checks, **d["report"]}
    F.write(target, out)
    dist = {k: output_distance(a, arms[k.rsplit("_", 1)[0] + "_base"]) for k, a in arms.items() if not k.endswith("_base")}
    out["output_distance"] = dist
    out["output_ratio_large"] = {s: dist[f"shuf_s{s}_matched"] / dist[f"inf_s{s}_full"] for s in F.SEEDS}
    out["output_ratio_small"] = {s: dist[f"shuf_s{s}_full"] / dist[f"inf_s{s}_matched"] for s in F.SEEDS}
    out["informative_changes_audio_more_in_seeds"] = [s for s, r in out["output_ratio_large"].items() if r < OUTPUT_RATIO]
    out["absolute"] = {k: {m: float(v[0]) for m, v in s.items()} for k, s in S.items()}      # the same prompts as in the contrasts
    F.write(target, out)
    print("FAD (primary)", out["labels"]["fad"], "\ncentroid (secondary)", out["labels"]["centroid_hz"], "\nchecks", ok, d["report"])
    print("output ratio, large size", {s: round(r, 3) for s, r in out["output_ratio_large"].items()})
    for m, x in out["contrasts"].items():
        for name, c in x.items():
            print(F.show(name, m, c, c.get("verdict", "")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
