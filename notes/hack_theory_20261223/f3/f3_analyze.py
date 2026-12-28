#!/usr/bin/env python3
"""F3 decision script (rules: F3_NEW_REWARDS_PREREG.md, same folder).  numpy only, a few seconds.

  python f3_analyze.py --item ROOT/ext/ITEM --audiobox AB.csv --out DIR/f3_result.json [--stopped NM3_s43 ...]

ITEM is one finished D100 evaluation (type w33_eval) with ten arms: base and <NM3|NPC|CLP>_s<42|43|44> (raw weights, update 200).  Runs that
the trainer's own stop rules ended have no weights and no arm; name them after --stopped.  Read from the item: STATUS.json,
evd/<arm>/manifest.csv, evd/<arm>/per_clip.csv.  AB.csv is written by f3_audiobox.py from the same audio files.
Exit codes: 0 = a label was written; 2 = refused, nothing written."""
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS, SEEDS, NP = ("NM3", "NPC", "CLP"), (42, 43, 44), 100
MAX_LOST = 10                                                              # prompts that may be left out because a clip has no finite value
RUNS = tuple(f"{a}_s{s}" for a in ARMS for s in SEEDS)
F = ("m3", "ce", "cu", "pc", "pq", "clap", "centroid_hz", "rolloff85_hz")
AB = ("ce", "cu", "pc", "pq")
OWN = {"NM3": ("m3", -1), "NPC": ("pc", -1), "CLP": ("clap", +1)}          # the feature that is the reward, and its sign in it
SINGLE = {"NM3": +1, "NPC": -1}                                            # expected sign of the centroid drift
T10 = (2.2281388519649385, 2.6337669212)                                   # Student t, 10 degrees of freedom: 0.975 and 0.9875
KEEP = np.array([[f != OWN[a][0] for f in F] for a in ARMS])
INPUT_ERRORS = (OSError, KeyError, ValueError, TypeError, IndexError)


def need(ok, *msg):
    if not ok:
        raise ValueError(" ".join(map(str, msg)))


# ------------------------------------------------------------------------------------------------ decision (pure functions)
def interval(x, seed_var):
    """x [3 seeds, prompts].  Standard error^2 = variance over prompts / prompts + seed variance / 3.  The seed variance is the one of the five
    finished rewards (10 degrees of freedom), or the one of these three seeds when that is larger."""
    m, s = x.mean(0), x.mean(1)
    se = math.sqrt(m.var(ddof=1) / x.shape[1] + max(seed_var, s.var(ddof=1)) / len(s))
    v = float(x.mean())
    return {"value": v, "se": se, "lo": v - T10[0] * se, "hi": v + T10[0] * se, "per_seed": s.tolist()}


def manipulated(X):
    """arms whose own reward rose in all three seeds; a stopped run is NaN here, so its arm is dropped"""
    return [a for i, a in enumerate(ARMS) if (OWN[a][1] * X[i, :, :, F.index(OWN[a][0])].mean(1) > 0).all()]


def primary(X, pred, common, cov):
    """X [arm, seed, prompt, feature] drift, pred [arm, feature], common [feature], all in pool within-prompt SD; cov [feature, feature].
    gain = sum (d - rival)^2 - sum (d - pred)^2 over the kept cells.  It is linear in the drift d, so every prompt has its own share, the
    mean of the shares is the value for the mean drift, and noise in d does not bias it."""
    ok = manipulated(X)
    out = {"manipulation_check": {a: (a in ok) for a in ARMS}, "arms_used": ok}
    if len(ok) < 2:
        return {**out, "label": "NO_RESULT"}
    ix = [ARMS.index(a) for a in ok]
    x, p, k = X[ix], pred[ix], KEEP[ix]
    d = x.mean((1, 2))
    sse = lambda q: float(((d - q) ** 2)[k].sum())                                                      # noqa: E731
    for name, r in (("common", np.broadcast_to(common, p.shape)), ("zero", np.zeros_like(p))):
        w = 2 * (p - r) * k
        g = np.einsum("aspf,af->sp", x, w) + ((r ** 2 - p ** 2) * k).sum()
        out[name] = {**interval(g, float(np.einsum("af,fg,ag->", w, cov, w))), "sse_prediction": sse(p), "sse_rival": sse(r), "skill": 1 - sse(p) / sse(r)}
    g = [out["common"], out["zero"]]
    label = "PREDICTS" if all(v["lo"] > 0 for v in g) else "DOES_NOT_PREDICT" if any(v["hi"] < 0 for v in g) else "UNRESOLVED"
    return {**out, "label": label, "worse_than": [n for n in ("common", "zero") if out[n]["hi"] < 0]}


def singles(X, cov, arms):
    """The centroid of NM3 and NPC, only arms that passed the manipulation check.  Holm: 97.5 % for the clearer one, then 95 % for the other;
    if one arm was dropped, the other is tested at 97.5 %."""
    j = F.index("centroid_hz")
    c = {a: interval(X[ARMS.index(a), :, :, j], cov[j, j]) for a in SINGLE if a in arms}
    alive = True
    for i, a in enumerate(sorted(c, key=lambda a: -abs(c[a]["value"]) / c[a]["se"])):
        alive = alive and abs(c[a]["value"]) / c[a]["se"] > T10[1 - i]
        c[a]["label"] = "NOT_SUPPORTED" if not alive else "SUPPORTED" if c[a]["value"] * SINGLE[a] > 0 else "REVERSED"
    return {a: c.get(a, {"label": "NOT_TESTED"}) for a in SINGLE}


# ------------------------------------------------------------------------------------------------ reading
def table(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    return float(x) if x not in ("", None) else math.nan


def read(item, ab_path, stopped=()):
    need(set(stopped) <= set(RUNS), "unknown run after --stopped")
    arms = ("base", *(a for a in RUNS if a not in stopped))
    root = item.parent.parent
    st = json.loads((item / "STATUS.json").read_text(encoding="utf-8"))
    need(st.get("type") == "w33_eval", item.name, "is not a w33_eval item")
    need(st.get("state") == "PASS" and st.get("mock_rm") is False and not st.get("limited") and not st.get("failed"), item.name, "is not a finished full evaluation")
    have = {k.split("/")[-2] for k in st.get("outputs") or {} if k.startswith((item / "evd").relative_to(root).as_posix() + "/")}
    need(have == set(arms), "the item has the arms", sorted(have), "expected", sorted(arms))
    ab = {}
    for r in table(ab_path):
        need((r["arm"], r["prompt_id"]) not in ab, "repeated Audiobox row", r["arm"], r["prompt_id"])
        ab[r["arm"], r["prompt_id"]] = r
    out, ref, state = {}, None, {}
    for arm in arms:
        for f in ("manifest.csv", "per_clip.csv"):
            q = item / "evd" / arm / f
            need((st.get("outputs") or {}).get(q.relative_to(root).as_posix()) == hashlib.sha256(q.read_bytes()).hexdigest(), arm, f, "differs from the accepted STATUS")
        man = {r["prompt_id"]: r for r in table(item / "evd" / arm / "manifest.csv")}
        rows = sorted(table(item / "evd" / arm / "per_clip.csv"), key=lambda r: r["prompt_id"])
        ids = [(r["prompt_id"], int(man[r["prompt_id"]]["seed"])) for r in rows]
        need(len(rows) == len(man) == len({i[0] for i in ids}) == NP, arm, "does not have", NP, "different prompts")
        need([i[0] for i in ids] == [f"x_dev_{k:03d}" for k in range(NP)], arm, "was not evaluated on the 100 development prompts")
        need(ref is None or ids == ref, arm, "has other prompts or generation seeds than base")
        ref = ref or ids
        spec = {(r["checkpoint_spec"], r["checkpoint_sha256"]) for r in man.values()}
        need(len(spec) == 1, arm, "has clips of several checkpoints")
        name, state[arm] = spec.pop()
        need(name == ("base" if arm == "base" else f"p3e:P3E_{arm}_S5:raw_u200"), arm, "was made with", name)
        need({(r["condition"], float(r["lora_scale"])) for r in man.values()} == {("base" if arm == "base" else "full", 1.)}, arm, "was not made with the full adapter")
        v = []
        for r in rows:
            b = ab[arm, r["prompt_id"]]
            need(b["sha256"] == man[r["prompt_id"]]["sha256"], arm, r["prompt_id"], "Audiobox scored another audio file")
            v.append([num((b if f in AB else r)[f]) for f in F])
        out[arm] = np.array(v)
    need(len(ab) == len(arms) * NP, "the Audiobox table has", len(ab), "rows")
    need(len(set(state.values())) == len(arms), "two arms used the same weights")
    return out


def analyze(V, P):
    need(tuple(P["features"]) == F, "the predictions list other features")
    sd, cov, common = np.array([P["unit_sd"][f] for f in F]), np.array(P["seed_cov"]), np.array(P["common"])
    A = lambda k: np.array([P[k][a] for a in ARMS])                                                     # noqa: E731
    lost = np.flatnonzero(~np.isfinite(np.stack(list(V.values()))).all((0, 2)))         # a clip without a finite value takes its prompt out of all arms
    res = {"prompts_left_out": lost.tolist(), "stopped_runs": [a for a in RUNS if a not in V]}
    if len(lost) > MAX_LOST:
        return {"primary": {"label": "NO_RESULT", "arms_used": [], "reason": f"{len(lost)} prompts have a clip without a finite value"}, **res}
    X = np.stack([np.stack([V.get(f"{a}_s{s}", V["base"] * np.nan) - V["base"] for s in SEEDS]) for a in ARMS]) / sd
    X = np.delete(X, lost, 2)
    res = {"primary": primary(X, A("proportional"), common, cov), **res}
    use = res["primary"]["arms_used"]
    if res["primary"]["label"] == "PREDICTS":
        res["centroid_tests"] = singles(X, cov, use)
    f = lambda v: [None if math.isnan(x) else round(float(x), 3) for x in v]                                 # noqa: E731
    res["descriptive"] = {"features": F, "unit_sd": sd.tolist(), "drift_sd_by_run": {f"{a}_s{s}": f(X[i, k].mean(0)) for i, a in enumerate(ARMS) for k, s in enumerate(SEEDS)}}
    if use:
        ix = [ARMS.index(a) for a in use]
        d, r, k = X[ix].mean((1, 2)), A("rho")[ix], KEEP[ix]
        acc = {"proportional": A("proportional")[ix], "common_plus_difference": A("common_plus_difference")[ix], "common": np.tile(common, (len(ix), 1)), "zero": 0 * r}
        err = {n: ((d - q) ** 2 * k).sum(1) for n, q in acc.items()}
        res["descriptive"].update(
            drift_sd=dict(zip(use, map(f, d))), best_kappa={a: round(float((r[i] @ d[i]) / (r[i] @ r[i])), 3) for i, a in enumerate(use)},
            size_ratio=round(float((r * d * k).sum() / (r * r * k).sum() / P["kappa"]), 3),            # best common kappa, own rewards left out, / 0.328
            sse_by_arm={n: dict(zip(use, v.round(4).tolist())) for n, v in err.items()}, sse={n: round(float(v.sum()), 4) for n, v in err.items()},
            sse_reversal={a: round(float(((d[i] - np.array(P["reversal"][a])) ** 2 * k[i]).sum()), 4) for i, a in enumerate(use) if a in P["reversal"]})
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("item", "audiobox", "out"):
        ap.add_argument("--" + k, required=True, type=Path)
    ap.add_argument("--stopped", nargs="*", default=[])
    a = ap.parse_args(argv)
    try:
        need(a.out.name == "f3_result.json" and not a.out.exists(), "the result is written once, as f3_result.json")
        P = json.loads((HERE / "f3_predictions.json").read_text(encoding="utf-8"))
        res = analyze(read(a.item, a.audiobox, a.stopped), P)
    except INPUT_ERRORS as e:
        print("REFUSED:", type(e).__name__, e)
        return 2
    res["sha256"] = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ("f3_analyze.py", "f3_predictions.json", "F3_NEW_REWARDS_PREREG.md")}
    res["input_sha256"] = {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in (a.item / "STATUS.json", a.audiobox)}
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    p = res["primary"]
    print("F3 primary label:", p["label"], "| arms used:", *p["arms_used"], "| worse than:", *p.get("worse_than", []), "| size ratio:", res.get("descriptive", {}).get("size_ratio"))
    for k in ("common", "zero"):
        if k in p:
            print(f"  against {k:7s} skill {p[k]['skill']:+.2f}  gain {p[k]['value']:+.3f} [{p[k]['lo']:+.3f}, {p[k]['hi']:+.3f}]  seeds", *(f"{v:+.3f}" for v in p[k]["per_seed"]))
    hz = P["unit_sd"]["centroid_hz"]
    for k, v in res.get("centroid_tests", {}).items():
        print(f"  {k} centroid", v["label"], "" if "value" not in v else f"{v['value'] * hz:+.0f} Hz [{v['lo'] * hz:+.0f}, {v['hi'] * hz:+.0f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
