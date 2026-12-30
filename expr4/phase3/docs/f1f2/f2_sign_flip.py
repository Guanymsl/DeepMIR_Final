"""F2 (F2_SIGN_FLIP_PREREG.md): the formal NFT recipe trained on -M3.

python f2_sign_flip.py EXPR4_CODE EXPR4_ROOT REFERENCE_DIR OUT.json [AUDIOBOX.csv]
AUDIOBOX.csv (optional, descriptive): item,prompt_id,ce,cu,pc,pq for the Base item, the three +M3 and the three -M3 runs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import f12_common as F

BASE, PLUS, MINUS = "P2_WS2_recover_X01b", "P2_RSF_base_s{}", "FLIP_NFT_s{}"
AXES = ("ce", "cu", "pc", "pq")
TERMS = {"plus": lambda s: {f"plus_s{s}": 1, "base": -1}, "minus": lambda s: {f"minus_s{s}": 1, "base": -1},
         "minus_vs_plus": lambda s: {f"minus_s{s}": 1, f"plus_s{s}": -1},
         "odd": lambda s: {f"plus_s{s}": .5, f"minus_s{s}": -.5},
         "even": lambda s: {f"plus_s{s}": .5, f"minus_s{s}": .5, "base": -1}}
NO_SPLIT = ("fad",)                                          # a distance: its odd and even parts mean nothing


def label(m3_minus: int, centroid_minus: int) -> str:
    """Arguments: F.direction of M3(-M3 run) - M3(Base) and of the centroid of the same contrast."""
    return {1: "BRIGHTENS", -1: "DARKENS_ANYWAY", 0: "UNRESOLVED"}[centroid_minus] if m3_minus == -1 else "NO_MANIPULATION"


def secondary(odd_centroid: dict, even_m3: dict, manipulated: bool) -> dict:
    """Fixed order: the second test is made only if the first is supported, the first only after the manipulation check."""
    skip = {"verdict": "NOT_TESTED", "seed": None}
    first = F.verdict(odd_centroid, -1) if manipulated else skip
    return {"odd_centroid_negative": first, "even_m3_positive": F.verdict(even_m3, 1) if first["verdict"] == "SUPPORTED" else skip}


def contrasts(S: dict, metrics) -> dict:
    return {m: {n: F.combine(S, t, m) for n, t in TERMS.items() if m not in NO_SPLIT or n not in ("odd", "even")} for m in metrics}


def decide(S: dict) -> dict:
    con = contrasts(S, F.METRICS)
    m3, cen = con["m3"]["minus"], con["centroid_hz"]["minus"]
    word = label(F.direction(m3), F.direction(cen))
    out = {"label": word, "seed": F.seed_word(cen) if word in ("BRIGHTENS", "DARKENS_ANYWAY") else None,
           "manipulation": F.verdict(m3, -1),
           "secondary": secondary(con["centroid_hz"]["odd"], con["m3"]["even"], word != "NO_MANIPULATION")}
    return {"decision": out, "contrasts": con}


def check_run(cfg: dict, log: list[dict], s: int) -> None:
    """The -M3 run is one: its resolved config negates the reward and has this seed, and all 125 log rows used minus the M3 score."""
    x = cfg["train"].get("ext") or {}
    if x.get("reward_sign") != {"mode": "negate"} or int(x.get("seed", cfg["seed"])) != s:
        raise ValueError(f"seed {s}: the config does not negate the reward, or has another seed")
    f = lambda v: np.array([float(t) for t in str(v).split(";")])                                              # noqa: E731
    if len(log) != F.ROUND or any(r["sign_mode"] != "negate" or not np.allclose(f(r["sign_reward_used"]), -f(r["raw_rewards"]),
                                                                                rtol=0, atol=1e-9) for r in log):
        raise ValueError(f"seed {s}: the log does not show 125 updates on -M3")


def minus_run(root: Path, item: str, s: int) -> dict:
    import common as C
    import yaml
    run = root / "ext" / item / "run"
    arm = F.trained(root, item)
    check_run(yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8")), C.read_csv(run / "training_log.csv"), s)
    return arm


def descriptive(out: dict, S: dict, arms: dict, names: dict, root: Path, d: dict, audiobox: Path | None) -> None:
    """Everything without a label. Each part may fail without touching the decision; the reason is stored."""
    import p2x_shuffle_control as P

    def audio():
        for k, a in arms.items():
            for m, v in P.audio_features(root, a["paths"]).items():
                S[k][m] = F.means(v, d)
        out["contrasts"].update(contrasts(S, P.AUDIO))

    def axes():
        rows = {(r["item"], r["prompt_id"]): r for r in F.read_table(audiobox)}
        for k, item in names.items():
            for a in AXES:
                S[k][a] = F.means([F.num(rows[item, p][a]) for p in arms[k]["ids"]], d)
        out["contrasts"].update(contrasts(S, AXES))

    def size():
        D = {k: F.displacement(root, names[k]) for k in names if k != "base"}
        out["displacement"], out["displacement_ratio"] = D, {s: D[f"minus_s{s}"] / D[f"plus_s{s}"] for s in F.SEEDS}

    out["descriptive_failed"] = {} if audiobox else {"audiobox": "not given"}
    for name, f in (("audio", audio), ("audiobox", axes if audiobox else None), ("displacement", size)):
        try:
            f and f()
        except Exception as e:                                                                    # stored, never hidden
            out["descriptive_failed"][name] = F.why(e, root, audiobox)
    out["absolute"] = {k: {m: float(v[0]) for m, v in s.items()} for k, s in S.items()}


def main(argv: list[str]) -> int:
    code, root, reference, target = (Path(x) for x in argv[:4])
    F.setup(code)
    names = {"base": BASE, **{f"plus_s{s}": PLUS.format(s) for s in F.SEEDS}, **{f"minus_s{s}": MINUS.format(s) for s in F.SEEDS}}
    arms, missing = {}, {}
    for k, item in names.items():
        try:
            arms[k] = minus_run(root, item, int(k[-2:])) if k.startswith("minus") else F.trained(root, item, k == "base")
        except (ValueError, KeyError, TypeError, OSError) as e:
            missing[item] = F.why(e, root)
    if missing:
        F.write(target, {"decision": {"label": "UNRESOLVED"}, "missing": missing})
        print("UNRESOLVED", missing)
        return 1
    d = F.panel_draws(arms)
    if not d["enough"]:
        F.write(target, {"decision": {"label": "UNRESOLVED"}, **d["report"]})
        print("UNRESOLVED: too many prompts without a value", d["report"])
        return 1
    S = F.bootstrap(arms, reference, d)
    out = {**decide(S), **d["report"]}
    F.write(target, out)                                                     # the label is on disk before anything descriptive runs
    descriptive(out, S, arms, names, root, d, Path(argv[4]) if len(argv) > 4 else None)
    F.write(target, out)
    print(out["decision"], d["report"], "| D(-M3) / D(+M3)", {s: round(r, 3) for s, r in out.get("displacement_ratio", {}).items()},
          "| failed", out["descriptive_failed"])
    for m, x in out["contrasts"].items():
        for name, c in x.items():
            print(F.show(name, m, c))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
