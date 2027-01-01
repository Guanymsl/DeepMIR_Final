"""RD1 runs: the train_variant override `band_reward: {alpha: a, w: [16 numbers]}` (docs of the request: GPU_REQUEST_RD1.md).

Every round the advantage step gets alpha * M3 + sum_b w_b * L_b instead of the raw M3; L_b are the 16 band levels of the same
waveform that M3 gets (ext/band_reward.py, a byte copy of the frozen file, used as it is). Nothing else changes: same seed
streams, same standardisation (float32 cast, group z-score with eps 1e-4), raw M3 in the formal columns, monitoring, validation.

Files in run/, all in the outputs of STATUS.json together with run/resolved_config.yaml (RD runs only):
* rd1_training_clips.csv   one row per clip and round (FIELDS), written before the update; on resume it is cut back to the
                           checkpoint like training_log.csv, so every round is there exactly once.
* rd1_run.json             standardisation, sha256 of the checkpoints at 50 and 125 updates, continued_from.
* rd1_displacement.json    scale * ||BA||_F at 0, 50 and 125 updates (description; a failure is a note, never a stop).

Stops (no automatic repeat): a ValueError of band_reward; a miss of check 2 (check_rows, every round, on the rows read back from
the file, which stay there); round 1 raw M3 not within M3_ROUND1_TOL of the finished run P2_RSF_base_s<seed>.
A killed run continues from round_000 / 050 / 100 only, never from the rolling checkpoint (resume_round)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

import common as C

HERE = Path(__file__).resolve().parent
BAND_SHA256 = "cbf55b9de654e54c57c8a62e918bf5a6f8b6b4cf8e3042fae96e341e9cd7c5e8"      # band_reward.py in the frozen SHA256SUMS


def check_band_file(p=HERE / "band_reward.py") -> None:
    """The copy must be the frozen file (checked here: a check inside the copy would change it)."""
    got = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if got != BAND_SHA256:
        raise RuntimeError(f"ext/band_reward.py has sha256 {got[:12]}, the frozen file has {BAND_SHA256[:12]}")


check_band_file()
from ext import band_reward as B  # noqa: E402  (only after the check)

COMPATIBLE = ("seed", "rounds", "band_reward")               # the only overrides beside it (the finished run's own)
CLIPS, RUN, DISPLACEMENT = "rd1_training_clips.csv", "rd1_run.json", "rd1_displacement.json"
OUTPUTS = (CLIPS, RUN, DISPLACEMENT, "resolved_config.yaml")
LEVELS = [f"L{b:02d}" for b in range(1, B.NB + 1)]
FIELDS = ["round", "prompt_id", "clip", "peak", "m3", *LEVELS, "reward_used", "advantage"]
EARLY, LAST = 50, 125                                        # the two checkpoints the analysis uses
EPS = 1e-4
STANDARDISATION = {"formula": "std_plus_epsilon", "ddof": 0, "epsilon": EPS}
PEAK_TOL = 1e-4
M3_ROUND1_TOL = .05
REFERENCE = "P2_RSF_base_s{seed}"


def _stop(msg: str):
    from algorithms import NonRetryableError
    return NonRetryableError(msg)


# -------------------------------------------------------------------- config
def _number(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"band_reward takes finite numbers only, got {v!r}")
    return float(v)


def settings(v, method: str, overrides: dict) -> dict:
    """Validated band_reward (NFT only, beside seed / rounds only)."""
    if method != "diffusion_nft":
        raise ValueError("band_reward applies to diffusion_nft only")
    if not isinstance(v, dict) or set(v) != {"alpha", "w"}:
        raise ValueError("band_reward must be {alpha: number, w: [16 numbers]}")
    if not isinstance(v["w"], list) or len(v["w"]) != B.NB:
        raise ValueError(f"band_reward needs a list of {B.NB} weights")
    bad = sorted(set(overrides) - set(COMPATIBLE))
    if bad:
        raise ValueError(f"band_reward is allowed beside {list(COMPATIBLE[:2])} only, got {bad}")
    return {"alpha": _number(v["alpha"]), "w": [_number(b) for b in v["w"]]}


# -------------------------------------------------------------------- one round
def step(rewards, waves, sample_rate, st: dict) -> dict:
    """reward_used of a round + what the log needs. waves: the [channel, sample] tensors M3 was computed from."""
    m3 = np.array([float(v) for v in rewards], dtype=np.float64)
    try:
        x = [w.detach().cpu().numpy().T for w in waves]      # band_reward wants [sample, channel]
        if len(x) != len(m3):
            raise ValueError(f"{len(x)} clips and {len(m3)} scores")
        levels = np.array([B.band_levels(a, sample_rate) for a in x])
        used = B.combine(m3, levels, st["alpha"], st["w"])
    except ValueError as e:
        raise _stop(f"band_reward: {e}") from e
    return {"reward_used": used, "m3": m3, "levels": levels, "peak": [float(np.abs(a).max()) for a in x]}


def write_rows(run_dir, r: int, prompt_id, s: dict, adv) -> list[dict]:
    """Append the clips of round r; returns the rows of round r as they are in the file."""
    p = Path(run_dir) / CLIPS
    for i, a in enumerate(adv):
        C.append_csv(p, {"round": r, "prompt_id": prompt_id, "clip": i, "peak": s["peak"][i], "m3": float(s["m3"][i]),
                         **{k: float(v) for k, v in zip(LEVELS, s["levels"][i])},
                         "reward_used": float(s["reward_used"][i]), "advantage": float(a)}, FIELDS)
    return [x for x in C.read_csv(p) if x["round"] == str(r)]


def check_rows(rows: list[dict], st: dict, G: int = 4) -> list[str]:
    """Check 2 of the request on the rows of one round, recomputed in double precision; [] = passed."""
    try:
        m, used, adv = (np.array([float(x[k]) for x in rows]) for k in ("m3", "reward_used", "advantage"))
        lev = np.array([[float(x[k]) for k in LEVELS] for x in rows])
        clips = [int(x["clip"]) for x in rows]
    except (KeyError, TypeError, ValueError) as e:
        return [f"a row cannot be read ({e})"]
    if clips != list(range(G)):
        return [f"clips {clips}, expected 0..{G - 1} once each"]
    w = np.array(st["w"])
    size = 1 + np.abs(m) + np.abs(lev * w).sum(1)
    den = used.std() + EPS
    d_used = np.abs(used - (st["alpha"] * m + lev @ w))
    d_adv = np.abs(adv - (used - used.mean()) / den)
    out = []
    if not (d_used <= 1e-6 * size).all():                    # not(all <=): a non-finite number is a miss
        out.append(f"reward_used is off by {d_used.max():.3g}")
    if not (d_adv <= 1e-5 + 4e-6 * size.max() / den).all():
        out.append(f"advantage is off by {d_adv.max():.3g}")
    return out


def reference_round1(root, seed: int) -> list[float]:
    """Raw M3 of round 1 of the finished run with the same seed (missing: no training)."""
    p = Path(root) / "ext" / REFERENCE.format(seed=seed) / "run" / "training_log.csv"
    if not p.is_file():
        raise FileNotFoundError(f"{REFERENCE.format(seed=seed)}/run/training_log.csv is needed for the round-1 check")
    row = [x for x in C.read_csv(p) if x["round"] == "1"]
    if len(row) != 1:
        raise _stop(f"{REFERENCE.format(seed=seed)}: {len(row)} rows of round 1 in training_log.csv")
    return [float(v) for v in row[0]["raw_rewards"].split(";")]


def after_advantages(run_dir, r: int, prompt_id, s: dict, adv, st: dict, reference, log) -> None:
    """Log the round and run checks 2, 3 and 4, before the update: a stop costs nothing and the rows stay."""
    bad = check_rows(write_rows(run_dir, r, prompt_id, s, adv), st, len(adv))
    if bad:
        raise _stop(f"RD1 check 2 failed in round {r}: {'; '.join(bad)} (rows kept in run/{CLIPS})")
    off = [v for v in s["peak"] if not abs(v - B.PEAK) <= PEAK_TOL]
    if off:
        log(f"RD1 note: round {r}: {len(off)} clip(s) without peak {B.PEAK:.4f}: {[round(v, 5) for v in off]}")
    if r == 1 and reference is not None:
        d = ([abs(a - b) for a, b in zip(s["m3"], reference)] if len(reference) == len(s["m3"]) else [math.inf])
        if not max(d) <= M3_ROUND1_TOL:
            raise _stop(f"RD1 check 3 failed: raw M3 of round 1 differs from the finished run by {max(d):.4g} "
                        f"(> {M3_ROUND1_TOL}); stopped after the round-1 scores, ask before going on")


# -------------------------------------------------------------------- start / resume
def resume_round(checkpoints: dict) -> int | None:
    """The kept checkpoint to continue from (round_*, never the rolling `latest`); None: no checkpoint, fresh start."""
    kept = [m["round"] for k, m in checkpoints.items() if k.startswith("round_")]
    if checkpoints and not kept:
        raise _stop("only a rolling checkpoint is left: an RD1 run continues from round_000, 050 or 100 only")
    return max(kept) if kept else None


def record_start(run_dir, resumed_from: int | None, rounds: int) -> None:
    """rd1_run.json: [] before a fresh start; one more entry after each continuation (a finished training is not continued)."""
    p = Path(run_dir) / RUN
    go = []
    if resumed_from is not None:
        rec = C.read_json(p)
        if not rec or not isinstance(rec.get("continued_from"), list):
            raise _stop(f"run/{RUN} is missing or has no continued_from: the history of this run is not known")
        if resumed_from >= rounds:
            return
        go = rec["continued_from"] + [int(resumed_from)]
    C.write_json(p, {"standardisation": STANDARDISATION, "checkpoints": {}, "continued_from": go})


# -------------------------------------------------------------------- end of the run
def log_checks(run_dir, rows: list[dict], cfg: dict) -> dict:
    """verify_run: the clip log has the columns of the request, every round of training_log.csv exactly once, check 2 in
    every round, and the raw M3 and the advantages of training_log.csv."""
    st, G = cfg["train"]["ext"]["band_reward"], int(cfg["train"]["group_size"])
    bad = dict.fromkeys(("columns", "rounds_once", "check2", "same_as_training_log"), False)
    p = Path(run_dir) / CLIPS
    if not p.is_file():
        return bad
    with open(p, encoding="utf-8") as f:
        head = f.readline().strip().split(",")
    clips = C.read_csv(p)
    by = {}
    for x in clips:
        by.setdefault(x["round"], []).append(x)
    ok = {"columns": head == FIELDS, "rounds_once": list(by) == [str(x["round"]) for x in rows]
          and len(clips) == G * len(rows), "check2": bool(by) and not any(check_rows(v, st, G) for v in by.values())}
    try:
        ok["same_as_training_log"] = all(
            [float(c[k]) for c in by[str(x["round"])]] == [float(v) for v in str(x[col]).split(";")]
            for x in rows for k, col in (("m3", "raw_rewards"), ("advantage", "advantage_values")))
    except (KeyError, ValueError):
        ok["same_as_training_log"] = False
    return ok


def _displacement(run_dir: Path) -> dict:
    import torch
    from ext import rubric_gate as RG
    out = {"definition": "scale*||BA||_F", "0": 0.0}          # B = 0 at the start
    for r in (EARLY, LAST):
        sd = torch.load(run_dir / "checkpoints" / f"round_{r:03d}" / "state.pt", map_location="cpu", weights_only=False)
        rank, alpha = RG._lora_ra(run_dir.parents[2], run_dir.parent.name, sd)
        out[str(r)] = float(RG.effective_displacement(sd["lora"], alpha / rank))
        if not math.isfinite(out[str(r)]):
            raise ValueError(f"displacement at {r} is not finite")
    return out


def finish(run_dir, partial: bool = False) -> list[str]:
    """After the last update: the checkpoint hashes, the displacement, and the notes for STATUS.json. Repeatable: a second
    call leaves the same files. partial: plumbing run that does not reach 125 updates."""
    run_dir = Path(run_dir)
    rec = C.read_json(run_dir / RUN)
    if not rec or not isinstance(rec.get("continued_from"), list):
        raise _stop(f"run/{RUN} is missing or has no continued_from")
    known = (C.read_json(run_dir / "STATUS.json") or {}).get("checkpoints") or {}
    sha = {}
    for r in (EARLY, LAST):
        name = f"round_{r:03d}"
        meta = C.read_json(run_dir / "checkpoints" / name / "META.json") or {}
        if known.get(name) and known[name] == meta.get("state_sha256"):
            sha[str(r)] = known[name]
        elif not partial:
            raise _stop(f"checkpoint {name}: run/STATUS.json and META.json do not name the same state file")
    C.write_json(run_dir / RUN, {"standardisation": STANDARDISATION, "checkpoints": sha,
                                 "continued_from": rec["continued_from"]})
    notes = []
    if not (run_dir / DISPLACEMENT).is_file():
        try:
            C.write_json(run_dir / DISPLACEMENT, _displacement(run_dir))
        except Exception as e:                               # description only: never fails a run
            notes.append(f"RD1: adapter displacement not computed ({type(e).__name__}: {e})")
    clips = C.read_csv(run_dir / CLIPS)
    off = [x for x in clips if not abs(float(x["peak"]) - B.PEAK) <= PEAK_TOL]
    notes.append(f"RD1: check 2 passed in {len({x['round'] for x in clips})} rounds")      # a miss stops the run
    if off:
        notes.append(f"RD1: {len(off)} of {len(clips)} training clips do not have peak {B.PEAK:.4f} (rounds "
                     f"{sorted({int(x['round']) for x in off})[:10]})")
    return notes
