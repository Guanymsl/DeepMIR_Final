"""S6 (S6_MORE_SEEDS_PREREG.md): three more training seeds of the main NFT comparison, read on the 100 development prompts only.

python s6_analyze.py ROOT REFERENCE_DIR OUT.json [--stopped NAME ...] [--repeat NAME_r2 ...]
python s6_analyze.py ROOT REFERENCE_DIR --layout-check      (old arms only; prints structure, no result, writes nothing)

ROOT           experiment root; the items are read from ROOT/ext/<full item name>, never by a pattern
REFERENCE_DIR  cached features of the 100 development references (reference.json, reference.npz), needed for FAD
--stopped      full names of new runs (or of their _r2 repeats) that are a GUARD STOP by their STATUS records (see classify)
--repeat       full names of finished technical repeats (_r2), each read instead of its original, which must be a
               SET-UP FAULT or a TECHNICAL FAILURE; an UNKNOWN case is refused with both options
CPU only, numpy only. Exit codes: 0 result, 1 NO_RESULT (written), 2 REFUSED (nothing written, no label)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RULES = Path(__file__).resolve().parent / "S6_MORE_SEEDS_PREREG.md"
BASE_ITEM, ITEM, ROUND, CARD = "X01_cfg_1v7", "P2_Q4_high_weak_s{}_u200", 200, "RTX 5090"
REPEAT = "_r2"                                              # the one technical repeat; _r3 would need an amendment
OLD, NEW = (42, 43, 44), (45, 46, 47)                                                # seed 42 is the model nft_u200 of BASE_ITEM
SAME_CARD_42 = "P2_Q4_modern_base_s42"                                                          # descriptive sensitivity only
CHECKPOINT = {42: "12ccf16a2c0fdbd1c311998e12762117d72e4de10fec147d95f5ebc58773fa44",          # those of the reported test table
              43: "c6d4b18939770c8d675914ce90729e96d98e415b4c99cfd6d5a3bbb49a2c8b2d",
              44: "8c70801a77626d6a95f9c41676ddfe6157ae6bca5620b4ca801de875e68dc5f8"}
REFERENCE_SHA = "349c5e1b73ed52f4ade78ca0971b36ee823e0fbe057df7217da46c819299ffa1"
SIGN = {"m3": 1, "clap": -1, "kl_passt": 1, "fad": 1, "centroid_hz": -1}                         # predicted direction
PER_CLIP = ("m3", "clap", "kl_passt", "centroid_hz")
N_PROMPTS, FRAMES, N_BOOT, N_FAD, RNG, MAX_LOST = 100, (10, 128), 4000, 1000, 42, 10
Z, T = 1.959964, {3: 3.182446, 4: 2.776445, 5: 2.570582}                                         # Student t .975 by df

NAME = {"m3": "the M3 score", "clap": "the CLAP similarity", "kl_passt": "KL-PaSST", "fad": "FAD",
        "centroid_hz": "the spectral centroid in Hz"}                                              # as written in the sentences
LABELS = ("CONFIRMED", "REVERSED", "NOT_SHOWN", "REPLICATED_IN_NEW_SEEDS", "NOT_REPLICATED_IN_NEW_SEEDS",
          "NO_REPLICATION_READING", "NO_RESULT")
KNOWN = ("The extension was decided after the results of seeds 42 to 44 had been read, on test and on development prompts, "
         "so this pooled interval is not independent evidence.")
SENTENCE = {
    "CONFIRMED": "On the 100 development prompts, over {n} training seeds, {metric} changed in the predicted direction: {mean} "
                 "[{lo}, {hi}] against Base (95 % interval with prompt and seed variation). " + KNOWN,
    "REVERSED": "On the 100 development prompts, over {n} training seeds, {metric} changed against the predicted direction: {mean} "
                "[{lo}, {hi}] against Base (95 % interval with prompt and seed variation). " + KNOWN,
    "NOT_SHOWN": "On the 100 development prompts, {n} training seeds do not settle the direction of the change in {metric}: {mean} "
                 "[{lo}, {hi}] against Base (95 % interval with prompt and seed variation). " + KNOWN,
    "REPLICATED_IN_NEW_SEEDS": "Each of the {k} finished new seeds (of 3 planned) moved {metric} in the predicted direction, with a "
                               "prompt interval that excludes zero, on the same 100 prompts and Base clips as the old seeds.",
    "NOT_REPLICATED_IN_NEW_SEEDS": "Of the {k} finished new seeds (of 3 planned), {hits} moved {metric} in the predicted direction with "
                                   "a prompt interval that excludes zero, on the same 100 prompts and Base clips as the old seeds.",
    "NO_REPLICATION_READING": "Fewer than two new seeds finished ({k} of 3 planned), so the new seeds alone are not read for {metric}.",
    "NO_RESULT": "The extension gives no result for {metric}: {reason}."}

STOPPED = ("At least one of the three planned new runs was stopped by the trainer's own guards and is left out, "
           "which may favour milder runs.")

# Error texts of the runner for this recipe, listed with their places in section 8 of the rules.
GUARD_TEXTS = ("generated audio is not finite", "M3 returned ", "need >= 2 finite rewards, got ", "non-finite NFT loss at round ",
               "non-finite NFT gradient norm at round ", "collapse: every clip silent for ", "frozen weights changed by round ",
               "initial LoRA is not effect-free", "round N: rewards ... are not ... finite values", "round N: non-finite advantages")
SETUP_TEXTS = ("prerequisite(s) not a real PASS", "the base train config (fingerprint ",
               "the loaded policy does not match the resolved config (F2)", "data LOCK check failed", "belongs to a different resolved config",
               "formal shared round-0 validation cannot be reused by this variant", "shared round-0 validation does not match this run",
               "resume refused:", "initial LoRA is not the shared init")
# The scorer is a child process: its errors reach the trainer without the mark force_required.
SCORER_TEXTS = ("M3 scoring server error: FloatingPointError", "M3 scoring server error: ValueError: audio contains NaN/Inf")
EVALUATION_TEXTS = ("EVD per_clip.csv has", "M3 scoring server error: FloatingPointError")            # would fail again in a repeat
# N stands for a round number, ... for anything
GUARD = re.compile("|".join(re.escape(t).replace("N:", r"\d+:").replace(r"\.\.\.", ".*") for t in GUARD_TEXTS), re.S)
SCORES = ("run/evd/per_clip.csv", "run/evd/set_metrics.json")
STOP, SETUP, TECHNICAL, UNKNOWN = "GUARD STOP", "SET-UP FAULT", "TECHNICAL FAILURE", "UNKNOWN"


class Refused(Exception):
    pass


def need(ok, text: str) -> None:
    if not ok:
        raise Refused(text)


# ---------------------------------------------------------------------------------------------------- decision rules
def interval(delta, se):
    """delta, se: per-seed differences and prompt standard errors on the last axis. Returns mean, half width."""
    d, s = np.asarray(delta, float), np.asarray(se, float)
    n = d.shape[-1]
    return d.mean(-1), np.sqrt(Z ** 2 * (s ** 2).mean(-1) + (T[n - 1] * d.std(-1, ddof=1)) ** 2 / n)


def headline(lo: float, hi: float, sign: int) -> str:
    if lo > 0 or hi < 0:
        return "CONFIRMED" if (lo > 0) == (sign > 0) else "REVERSED"
    return "NOT_SHOWN"


def hit(delta: float, ci, sign: int) -> bool:
    """One seed: predicted sign, and its own prompt interval excludes zero on that side."""
    return bool(delta * sign > 0 and (ci[0] > 0 if sign > 0 else ci[1] < 0))


def replication(hits: list[bool]) -> str:
    if len(hits) < 2:
        return "NO_REPLICATION_READING"
    return "REPLICATED_IN_NEW_SEEDS" if all(hits) else "NOT_REPLICATED_IN_NEW_SEEDS"


def pooled(metric: str, seeds: dict) -> dict:
    """seeds: {seed: (difference, [ci low, ci high])}, trained minus Base. Numbers only."""
    order = sorted(seeds)
    d, ci = np.array([seeds[s][0] for s in order]), np.array([seeds[s][1] for s in order])
    need(np.isfinite(d).all() and np.isfinite(ci).all(), f"{metric}: a value is not finite")
    se = (ci[:, 1] - ci[:, 0]) / (2 * Z)
    mean, half = interval(d, se)
    return {"n_seeds": len(order), "df": len(order) - 1, "mean": float(mean), "seed_sd": float(d.std(ddof=1)),
            "prompt_se": float(np.sqrt((se ** 2).mean())), "interval": [float(mean - half), float(mean + half)],
            "seeds": {str(s): {"delta": float(seeds[s][0]), "ci95": [float(x) for x in seeds[s][1]], "new": s in NEW,
                               "predicted_sign": bool(seeds[s][0] * SIGN[metric] > 0), "hit": hit(*seeds[s], SIGN[metric])} for s in order}}


def decide(metric: str, seeds: dict) -> dict:
    """The two readings, always returned together."""
    p = pooled(metric, seeds)
    hits = [v["hit"] for v in p["seeds"].values() if v["new"]]
    a, b = headline(*p["interval"], SIGN[metric]), replication(hits)
    say = dict(n=p["n_seeds"], k=len(hits), hits=sum(hits), metric=NAME[metric], mean=f"{p['mean']:+.4g}",
               lo=f"{p['interval'][0]:+.4g}", hi=f"{p['interval'][1]:+.4g}")
    return {"predicted": "up" if SIGN[metric] > 0 else "down", "label": a, "new_seeds": b, **p,
            "sentences": [SENTENCE[a].format(**say), SENTENCE[b].format(**say)]}


def no_result(reason: str) -> dict:
    return {m: {"label": "NO_RESULT", "sentences": [SENTENCE["NO_RESULT"].format(metric=NAME[m], reason=reason)]} for m in SIGN}


# --------------------------------------------------------------------------------------------------- frechet distance
def gauss(n, s1, s2):
    mu = s1 / n
    return mu, (s2 - n * np.outer(mu, mu)) / (n - 1)


def frechet(mu1, c1, mu2, c2) -> float:
    w, v = np.linalg.eigh((c1 + c1.T) / 2)
    a = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = a @ c2 @ a
    tr = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0, None)).sum()
    return float((mu1 - mu2) @ (mu1 - mu2) + np.trace(c1) + np.trace(c2) - 2 * tr)


def fad_draws(frames, reference, picks) -> np.ndarray:
    """FAD of the clip sets in picks (rows of prompt positions); clips and references of the same prompts are drawn together."""
    def sums(x):
        x = np.asarray(x, np.float64)
        return x.sum(1), np.stack([c.T @ c for c in x]).reshape(len(x), -1)
    (g1, g2), (r1, r2), out = sums(frames), sums(reference), []
    dim, per = frames.shape[2], frames.shape[1]
    for p in picks:
        w = np.bincount(p, minlength=len(frames)).astype(float)
        n = w.sum() * per
        out.append(frechet(*gauss(n, w @ g1, (w @ g2).reshape(dim, dim)), *gauss(n, w @ r1, (w @ r2).reshape(dim, dim))))
    return np.array(out)


# ------------------------------------------------------------------------------------------------------------ reading
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def table(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def accepted(item: Path, files: list[str], unregistered: tuple = ()) -> tuple[dict, dict]:
    """The item is a complete real PASS on the right card, and every file read has the sha256 that its STATUS registered."""
    st = load(item / "STATUS.json")
    need(st.get("state") == "PASS" and st.get("mock_rm") is False and not st.get("limited") and not st.get("failed"),
         f"{item.name}: not an accepted full run")
    need(CARD in str(st.get("gpu")), f"{item.name}: not the card type of seeds 43 and 44")
    used = {}
    for f in files:
        used[f] = sha(item / f)
        want = (st.get("outputs") or {}).get(f"ext/{item.name}/{f}")
        need(want == used[f] or (want is None and f in unregistered), f"{item.name}: {f} is not the registered file")
    return st, used


def read_evaluation(item: Path, where: str, features: str, array: str, model: str, group: str) -> dict:
    """THE READER. How a development evaluation is stored is known in this function only.

    <item>/<where>per_clip.csv      one row per clip; rows of other models, cfg scales or step counts are left out
    <item>/<where>set_metrics.json  {group: {"fad": ...}}
    <item>/<where><features>.npz    keys "model|cfg1|s50|prompt|k0" and the VGGish frames, (clips, 10, 128)"""
    rows = sorted((r for r in table(item / f"{where}per_clip.csv") if r["model"] == model and float(r["cfg_scale"]) == 1
                   and float(r["steps"]) == 50), key=lambda r: r["prompt_id"])
    ids = [r["prompt_id"] for r in rows]
    need(len(ids) == len(set(ids)) == N_PROMPTS and all(float(r["k"]) == 0 for r in rows),
         f"{item.name}: not one clip for each of {N_PROMPTS} prompts ({model})")
    with np.load(item / f"{where}{features}.npz", allow_pickle=False) as z:
        index = {str(k): i for i, k in enumerate(z["keys"])}
        need(len(index) == len(z["keys"]), f"{item.name}: duplicate feature keys")
        frames = z[array][[index[f"{model}|cfg1|s50|{p}|k0"] for p in ids]].astype(np.float64)
    need(frames.shape == (N_PROMPTS, *FRAMES) and np.isfinite(frames).all(), f"{item.name}: wrong VGGish frames")
    return {"ids": ids, "values": {m: np.array([num(r[m]) for r in rows]) for m in PER_CLIP}, "frames": frames,
            "fad": float(load(item / f"{where}set_metrics.json")[group]["fad"])}


def read_base_item(item: Path) -> tuple[dict, dict, dict]:
    st, used = accepted(item, ["per_clip.csv", "set_metrics.json", "embeddings.npz", "manifest.csv"])
    base, s42 = (read_evaluation(item, "", "embeddings", "vggish_frames", m, f"main|{m}|cfg1|s50") for m in ("base", "nft_u200"))
    need({r["checkpoint_sha256"] for r in table(item / "manifest.csv") if r["model"] == "nft_u200"} == {CHECKPOINT[42]},
         f"{item.name}: nft_u200 is not the seed-42 checkpoint of the test table")
    return base, s42, {"files": used, "code_sha256": st.get("code_sha256")}


def read_run(item: Path, seed: int, sensitivity: bool = False) -> tuple[dict, dict]:
    # the sensitivity item predates the registration of its feature file, which must still reproduce the registered FAD
    st, used = accepted(item, [f"run/evd/{f}" for f in ("per_clip.csv", "set_metrics.json", "_features.npz")],
                        ("run/evd/_features.npz",) if sensitivity else ())
    res, count = st["result"], st["counts"]
    evd, spec = res["evd"], f"ext:{item.name}:r{ROUND}"
    need(res["method"] == "diffusion_nft" and res["overrides"] == ({} if sensitivity else {"seed": seed}),
         f"{item.name}: not the recipe with seed {seed} alone")
    need(count["rounds"] == count["optimizer_steps"] == evd["round"] == ROUND and evd["spec"] == spec and evd["mock_rm"] is False,
         f"{item.name}: not evaluated at update {ROUND}")
    need(CARD in str(evd["gpu"]), f"{item.name}: evaluated on another card type")
    need(sensitivity or seed in NEW or evd["checkpoint_sha256"] == CHECKPOINT[seed], f"{item.name}: not the checkpoint of the test table")
    need(res.get("formal_train_fingerprint"), f"{item.name}: no recipe fingerprint")
    return read_evaluation(item, "run/evd/", "_features", "vggish", spec, f"{spec}|cfg1|s50"), {
        "files": used, "code_sha256": st.get("code_sha256"), "recipe": res["formal_train_fingerprint"],
        "train_fingerprint": res.get("train_fingerprint"), "checkpoint": evd["checkpoint_sha256"]}


def read_reference(folder: Path, ids: list[str]) -> np.ndarray:
    need(sha(folder / "reference.npz") == REFERENCE_SHA, "the reference features are not the locked ones")
    index = {p: i for i, p in enumerate(load(folder / "reference.json")["ids"])}
    need(set(index) == set(ids), "the evaluation is not on the 100 development prompts")
    with np.load(folder / "reference.npz", allow_pickle=False) as z:
        return z["vggish"][[index[p] for p in ids]].astype(np.float64)


def status(item: Path) -> dict:
    f = item / "STATUS.json"
    return load(f) if f.is_file() else {}


def history(item: Path) -> list[dict]:
    return [load(f) for f in sorted((item / "status_history").glob("*.json"))]


def failed_before(item: Path) -> bool:
    return any(h.get("state") == "FAIL" for h in history(item))


def classify(item: Path) -> tuple[str, str, str | None]:
    """(class, state, error text) of an item without a PASS. A guard or scorer text in any record, or scores on disk, forbid a repeat."""
    kind, state, error = by_records(item)
    texts = [str(r.get("error")) for r in (status(item / "run"), status(item), *history(item), *history(item / "run"))]
    guarded = any(GUARD.search(x) or any(t in x for t in SCORER_TEXTS) for x in texts)
    if any((item / f).exists() for f in SCORES) or (guarded and kind in (SETUP, TECHNICAL)):
        kind = UNKNOWN
    return kind, state, error


def by_records(item: Path) -> tuple[str, str, str | None]:
    """The class by STATUS.json, run/STATUS.json (the trainer's own record) and status_history/. An item that was started again
    keeps its first failure only in the last two."""
    if not item.exists():
        return TECHNICAL, "no folder", None
    st, trainer, old = status(item), status(item / "run"), history(item)
    state, error = str(st.get("state")), st.get("error")
    forced = [r for r in (trainer, st, *old) if r.get("state") == "FAIL" and r.get("force_required") is True]
    if any(r.get("state") == "PASS" for r in (st, *old)):
        return UNKNOWN, state, error
    if trainer.get("state") == "FAIL" and any(t in str(trainer.get("error")) for t in SCORER_TEXTS):
        return STOP, state, trainer["error"]
    if forced:
        texts = [str(r.get("error")) for r in forced]
        if forced[0] is trainer and GUARD.match(texts[0].partition(": ")[2]):
            return STOP, state, texts[0]
        return SETUP if all(any(t in x for t in SETUP_TEXTS) for x in texts) else UNKNOWN, state, texts[0]
    if trainer.get("state") == "PASS" and any(t in str(r.get("error")) for r in (st, *old) for t in EVALUATION_TEXTS):
        return UNKNOWN, state, error
    if state == "RUNNING" or (state == "FAIL" and st.get("force_required") is False):
        return TECHNICAL, state, error
    return UNKNOWN, state, error


def safe(error) -> str | None:
    """An error text with every folder replaced by PATH."""
    return None if error is None else re.sub(r"(?<![\w.])(?:[A-Za-z]:)?[\\/][^\s'\",;()\[\]]+", "PATH", str(error))[:500]


def record(item: Path) -> dict:
    """When and how an item ended, as its STATUS.json says."""
    st, old = status(item), item / "status_history"
    return {"state": st.get("state"), "ended": st.get("ended"), "force_required": st.get("force_required"), "error": safe(st.get("error")),
            "files_in_status_history": len(list(old.iterdir())) if old.is_dir() else 0}


def not_read(ext: Path, stopped: list[str], repeat: list[str]) -> dict:
    """Class, state and error text of every named item that is not read, and of the original behind a stopped repeat."""
    names = set(stopped) | {n.removesuffix(REPEAT) for n in stopped + repeat}
    return {n: dict(zip(("class", "state", "error"), (c, s, safe(e)))) for n in sorted(names) for c, s, e in [classify(ext / n)]}


def finished(ext: Path, stopped: list[str], repeat: list[str]) -> dict[int, str]:
    """{seed: item to read} of the finished new seeds. Names are matched in full; each seed is named at most once over both lists.
    --repeat NAME_r2   the original is a set-up fault or a technical failure; the repeat is read instead
    --stopped NAME     the trainer's guards stopped the original;  --stopped NAME_r2: they stopped its technical repeat"""
    first = {ITEM.format(s): s for s in NEW}
    second = {n + REPEAT: s for n, s in first.items()}
    both = {**first, **second}
    need(set(stopped) <= set(both), "--stopped takes full names of the three new runs or their _r2 repeats only")
    need(set(repeat) <= set(second), "--repeat takes full names of the _r2 repeats of the three new runs only")
    named = [both[n] for n in stopped + repeat]
    need(len(set(named)) == len(named), "a seed is named more than once in --stopped and --repeat")
    out = {}
    for n, s in first.items():
        r = n + REPEAT
        st, st_r = status(ext / n), status(ext / r)
        ok, ok_r = st.get("state") == "PASS", st_r.get("state") == "PASS"
        need(not (ok and s in named), f"{n} was accepted, so it cannot be stopped or replaced")
        need(ok_r == (r in repeat), f"{r} is " + ("accepted but not named with --repeat" if ok_r else "named with --repeat but not accepted"))
        need(ok or s in named, f"{n} is neither accepted nor named as stopped or repeated")
        for x in (n, r):
            if x in stopped:
                kind = classify(ext / x)[0]
                need(kind == STOP, f"{x} is named as stopped, but its records say {kind}, not {STOP}")
        if r in stopped + repeat:
            kind = classify(ext / n)[0]
            need(kind in (SETUP, TECHNICAL), f"{n} must not be repeated: its records say {kind}")
        if n not in stopped and r not in stopped:
            out[s] = r if r in repeat else n
            need(not failed_before(ext / out[s]), f"{out[s]} was accepted, but its status_history holds a FAIL record")
            files = record(ext / out[s])["files_in_status_history"]
            need(files == 1, f"{out[s]} was accepted, but its status_history holds {files} files, not exactly one")
    return out


# ----------------------------------------------------------------------------------------------------------- analysis
def differences(arms: dict, reference: np.ndarray) -> tuple[dict | None, dict]:
    """{metric: {seed: (difference, ci)}} against Base with one set of prompt draws, and the prompts that had to be left out."""
    ids = arms["base"]["ids"]
    need(all(a["ids"] == ids for a in arms.values()), "the prompts differ from those of Base")
    lost = {k: ~np.all([np.isfinite(a["values"][m]) for m in PER_CLIP], axis=0) for k, a in arms.items()}
    keep = ~np.any(list(lost.values()), axis=0)
    report = {"prompts_left_out": [p for p, k in zip(ids, keep) if not k],
              "clips_without_value": {str(k): int(v.sum()) for k, v in lost.items() if v.any()}}
    n = len(ids)
    picks = np.vstack([np.arange(n), np.random.default_rng(RNG).integers(n, size=(N_BOOT, n))[:N_FAD]])
    fad = {}
    for k, a in arms.items():
        if "fad_draws" not in a:
            a["fad_draws"] = fad_draws(a["frames"], reference, picks)
        fad[k] = a["fad_draws"]
        need(abs(fad[k][0] - a["fad"]) <= 1e-4, f"the features of {k} do not reproduce the stored FAD")
    if (~keep).sum() > MAX_LOST:
        return None, report
    m = int(keep.sum())
    draws = np.random.default_rng(RNG).integers(m, size=(N_BOOT, m))
    q = lambda x: np.quantile(x, [.025, .975]).tolist()                                                        # noqa: E731
    out = {x: {} for x in SIGN}
    for s in (k for k in arms if k != "base"):
        for x in PER_CLIP:
            d = (arms[s]["values"][x] - arms["base"]["values"][x])[keep]
            out[x][s] = (float(d.mean()), q(d[draws].mean(1)))
        d = fad[s] - fad["base"]
        out["fad"][s] = (float(d[0]), q(d[1:]))
    return out, report


def same_card(ext: Path, arms: dict, reference: np.ndarray) -> dict:
    """Seed 42 replaced by the run of the same recipe and seed on the card type of the others. Numbers only, never a label."""
    swapped = dict(arms)
    swapped[42], src = read_run(ext / SAME_CARD_42, 42, sensitivity=True)
    diff, lost = differences(swapped, reference)
    need(diff is not None, "more than 10 prompts have a clip without a value")
    return {**lost, "source": src, "metrics": {m: pooled(m, diff[m]) for m in SIGN}}


def analyse(root: Path, reference: Path, stopped: list[str], repeat: list[str], rules: Path) -> dict:
    ext = root / "ext"
    new = finished(ext, stopped, repeat)
    items = {43: ITEM.format(43), 44: ITEM.format(44), **new}
    arms, source = {}, {}
    arms["base"], arms[42], source["base_and_42"] = read_base_item(ext / BASE_ITEM)
    runs = list(items)
    for s in runs:
        arms[s], source[str(s)] = read_run(ext / items[s], s)
    need(len({source[str(s)]["recipe"] for s in runs}) == 1, "the runs do not share one recipe fingerprint")
    ref = read_reference(reference, arms["base"]["ids"])
    diff, lost = differences(arms, ref)
    reason = "no new seed finished" if not new else "more than 10 prompts have a clip without a value" if diff is None else None
    seen = [BASE_ITEM, ITEM.format(43), ITEM.format(44), SAME_CARD_42] + [ITEM.format(s) + r for s in NEW for r in ("", REPEAT)]
    out = {"analysis_time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "decided_after_results_of_seeds_42_to_44": True, "prompts": "100 development prompts", "stopped": sorted(stopped),
           "stopped_sentence": STOPPED if stopped else None, "runs": {n: record(ext / n) for n in seen if (ext / n).is_dir()},
           "replaced_by_technical_repeat": {n.removesuffix(REPEAT): n for n in sorted(repeat)}, "not_read": not_read(ext, stopped, repeat), **lost,
           "metrics": no_result(reason) if reason else {m: decide(m, diff[m]) for m in SIGN}, "sources": source,
           "code_versions_of_the_runs": len({source[str(s)]["code_sha256"] for s in runs}),
           "sha256": {"rules": sha(rules), "script": sha(Path(__file__)), "reference": REFERENCE_SHA}}
    if not reason:
        try:
            out["sensitivity_same_card_seed_42"] = same_card(ext, arms, ref)
        except Exception as e:                                                      # descriptive: stored, never touches a label
            out["sensitivity_same_card_seed_42"] = {"not_available": clean(e, [root, reference])}
    return out


def layout_check(root: Path, reference: Path) -> None:
    """The reader and its checks on the arms that exist before the new runs. Prints structure only: no mean, no FAD, no label."""
    ext, ref, base, recipe = root / "ext", None, None, {}

    def arm(name: str, e: dict, src: dict, loose: tuple = ()) -> None:
        nonlocal ref, base
        base = base or e
        same = sum(a == b for a, b in zip(e["ids"], base["ids"]))
        print(f"{name}: found | rows {len(e['ids'])} | prompts matched to Base {same} | finite values "
              + ", ".join(f"{m} {int(np.isfinite(e['values'][m]).sum())}" for m in PER_CLIP))
        print(f"  code_sha256 {src['code_sha256']}")
        if "recipe" in src:
            print(f"  formal_train_fingerprint (compared) {src['recipe']}\n  train_fingerprint (not compared) {src['train_fingerprint']}")
        print("  registered hash matched: " + ", ".join(f for f in src["files"] if f not in loose)
              + (f" | hash not required: {', '.join(loose)}" if loose else ""))
        need(same == N_PROMPTS, f"{name}: the prompts differ from those of Base")
        ref = read_reference(reference, e["ids"]) if ref is None else ref
        gap = abs(fad_draws(e["frames"], ref, [np.arange(N_PROMPTS)])[0] - e["fad"])
        print(f"  stored FAD reproduced: {'yes' if gap <= 1e-4 else 'no'} (difference {gap:.1e})")
        need(gap <= 1e-4, f"{name}: the features do not reproduce the stored FAD")

    new = [ITEM.format(s) + r for s in NEW for r in ("", REPEAT)]
    for n in (BASE_ITEM, ITEM.format(43), ITEM.format(44), SAME_CARD_42, *new):
        print(f"{n}: STATUS.json " + ("not there" if not (ext / n / "STATUS.json").is_file() else ", ".join(f"{k} {v!r}" for k, v in record(ext / n).items())
              + f", FAIL in status_history {failed_before(ext / n)}"))
    b, s42, src = read_base_item(ext / BASE_ITEM)
    arm("Base", b, src)
    arm("seed 42", s42, src)
    for s in (43, 44):
        e, src = read_run(ext / ITEM.format(s), s)
        recipe[s] = src["recipe"]
        arm(f"seed {s}", e, src)
    need(recipe[43] == recipe[44], "seeds 43 and 44 do not share one formal_train_fingerprint")
    e, src = read_run(ext / SAME_CARD_42, 42, sensitivity=True)
    arm(SAME_CARD_42, e, src, ("run/evd/_features.npz",))
    print("seeds 45 to 47: only the state above was read")


def show(out: dict) -> str:
    f = "[{:+.4g}, {:+.4g}]".format
    line = lambda m, r: (f"{m}: mean {r['mean']:+.4g} {f(*r['interval'])} | seed sd {r['seed_sd']:.4g} | "               # noqa: E731
                         f"prompt se {r['prompt_se']:.4g} | df {r['df']}")
    each = lambda r: [f"  seed {s}{' (new)' if v['new'] else ''}: {v['delta']:+.4g} {f(*v['ci95'])} "                    # noqa: E731
                      f"{'hit' if v['hit'] else 'no hit'}" for s, v in r["seeds"].items()]
    lines = [f"stopped {out['stopped']} | replaced {out['replaced_by_technical_repeat']} | prompts left out {out['prompts_left_out']} | "
             f"code versions of the runs {out['code_versions_of_the_runs']}"]
    lines += [f"not read: {n} | {v['class']} | state {v['state']} | {v['error']}" for n, v in out["not_read"].items()]
    lines += ["files in status_history (one is normal): " + ", ".join(f"{n} {v['files_in_status_history']}" for n, v in out["runs"].items())]
    lines += [out["stopped_sentence"]] if out["stopped_sentence"] else []
    for m, r in out["metrics"].items():
        lines += [f"{line(m, r)} | predicted {r['predicted']} | {r['label']} | {r['new_seeds']}", *each(r)] if "interval" in r else [
            f"{m}: {r['label']}"]
        lines += ["  " + s for s in r["sentences"]]
    x = out.get("sensitivity_same_card_seed_42")
    if x:
        lines.append(f"Descriptive, no label: seed 42 replaced by {SAME_CARD_42}")
        lines += [s for m, r in x["metrics"].items() for s in (line(m, r), *each(r))] if "metrics" in x else [str(x)]
    return "\n".join(lines)


def clean(e: Exception, paths) -> str:
    """The error as text, with every folder given on the command line replaced by PATH."""
    text = str(e) if isinstance(e, Refused) else f"{type(e).__name__}: {e}"
    forms = {f for p in paths for q in (Path(p).absolute(), Path(p).resolve(), Path(p).resolve().parent)
             for f in (repr(str(q))[1:-1], str(q), q.as_posix())}
    for f in sorted(forms, key=len, reverse=True):
        text = text.replace(f, "PATH")
    return text


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="S6 analysis; see the head of this file")
    ap.add_argument("root", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--stopped", nargs="+", default=[])
    ap.add_argument("--repeat", nargs="+", default=[])
    ap.add_argument("--layout-check", action="store_true")
    a = ap.parse_args(argv)
    if a.layout_check == (a.out is not None) or (a.layout_check and (a.stopped or a.repeat)):
        ap.error("give either OUT.json or --layout-check")
    if a.layout_check:
        try:
            layout_check(a.root, a.reference)
        except Exception as e:
            print("LAYOUT_FAILED:", clean(e, [a.root, a.reference]))
            return 2
        print("LAYOUT_OK")
        return 0
    try:
        need(a.out.suffix == ".json" and not a.out.exists(), "OUT must be a new .json file; a result is written once")
        out = analyse(a.root, a.reference, a.stopped, a.repeat, RULES)
        text = json.dumps(out, indent=1, allow_nan=False) + "\n"
        with open(a.out, "x", encoding="utf-8") as f:
            f.write(text)
    except Exception as e:                                                         # any surprise in the input is a refusal, not a label
        print("REFUSED:", clean(e, [a.root, a.reference, a.out, RULES]))
        return 2
    print(show(out))
    return 1 if any(r["label"] == "NO_RESULT" for r in out["metrics"].values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
