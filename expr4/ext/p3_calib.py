"""Expr4 Phase 3 preparation items (PHASE3_PREREG.md §3, §6). NOT results.

`p3_calibration` (P3_CAL): one Base clip per TRAIN prompt (the 200 of data/train.csv), CFG 1, 50 steps, 10 s, seed
    seed_for("expr4_p3_cal", sample_id) (k = 0), generated with the initial LoRA (B = 0 = ACE-Step 1.5 Base) through
    the validation / test generation path (policy.generate), scored by ext/p3_reward.P3Scorer.raw (the training scorer:
    M3 frozen server + official Audiobox). Writes calibration/clips/*.wav, calibration/scores.csv and calibration.json
    (population mean / std ddof 0 of M3, CE, PQ and AB_raw = (z_CE + z_PQ) / 2, Pearson correlations, every raw score,
    the clip manifest sha256, scorer identities, GPU). FAIL (no training) on any nonfinite score or std < 1e-3.
    Val and test audio are never used. Restartable: verified clips and cached scores are reused.
    No cached Base train-split audio with these exact settings exists in the formal tree (formal rollouts are not
    stored as audio), so the clips are generated; an explicit `cached_dir` with matching manifest would be reused.
`p3_val_refs` (P3_VALREF): MusicCaps references of the 20 VAL prompts from the course archive ($EXPR4_MUSICCAPS_AUDIO,
    <ytid>.mp3; dataset.load_clip, 44.1 kHz stereo PCM_16 exactly as the formal test references) and their formal
    CLAP / VGGish / PaSST features (ext/p3_metrics.build_refs), for KL-PaSST and FAD of the validation sets. Prompts
    whose clip is not in the archive are listed (their KL is NA; FAD uses the prompts with references).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

import common as C
from ext import p3_math as M
from ext import result

CAL_KEY = "expr4_p3_cal"
CAL_KEYS = {"id", "type", "question", "n_prompts", "cached_dir", "batch", "minutes_estimate", "controller", "expected",
            "notes"}
REF_KEYS = {"id", "type", "question", "min_refs", "minutes_estimate", "controller", "expected", "notes"}
SCORE_FIELDS = ["sample_id", "seed", "wav_path", "wav_sha256", "peak", "m3", "ce", "cu", "pc", "pq"]


def _base_cfg(cfg: dict) -> dict:
    from ext import train_variant as TV
    return TV.formal_base(cfg)


# ---------------------------------------------------------------------------------------------------- calibration
def run_calibration(cfg: dict, exp: dict, out, log=None, *, policy=None, scorer=None, base=None,
                    record_extra=None) -> dict:
    """`base` (wave 27b, ext/v1e.py): the config to generate with (default: the formal base of `cfg`); a v1 base marks
    train.ext.backend = acestep_v1 for TV.reset_policy. `record_extra`: keys added to calibration.json."""
    import train as T
    from ext import p3_reward as PR
    from ext import train_variant as TV
    bad = sorted(set(exp) - CAL_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    out = Path(out)
    log = log or C.Log(out / "p3_calibration.log")
    flags = TV.run_flags(cfg, exp)
    base = _base_cfg(cfg) if base is None else base
    rows = C.train_sequence(C.load_split(base, "train"))
    n = int(exp.get("n_prompts", 200))
    if flags["limit_prompts"] is not None:
        n = min(n, int(flags["limit_prompts"]))
    rows = rows[:n]
    if len(rows) != n or len({r["sample_id"] for r in rows}) != n:
        raise RuntimeError(f"{len(rows)} train prompts, expected {n} distinct")
    cdir = out / "calibration"
    clips = cdir / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    tf = base["train"]["reward"]["text_field"]
    sub = base["train"]["acestep"]["audio_subtype"]
    have = {r["sample_id"]: r for r in (C.read_csv(cdir / "scores.csv") if (cdir / "scores.csv").is_file() else [])}
    need_gen = [r for r in rows if not _clip_ok(base, have.get(r["sample_id"]), r)]
    notes = []
    if exp.get("cached_dir"):
        notes.append("cached_dir given but cache reuse needs a manifest with identical settings; not implemented for "
                     "this item: clips are generated")
    else:
        notes.append("no cached Base train-split audio with these settings (formal rollouts are not stored): generated")
    gpu = None
    if need_gen:
        if policy is None:
            from algorithms.policy import build_policy
            policy = build_policy(base)
        TV.reset_policy(policy, base, int(base["train"]["lora"]["init_seed"]))
        if any(bool(v.any()) for k, v in policy.reference_state.items() if "lora_B" in k):
            raise RuntimeError("initial LoRA is not B = 0")
        gpu = policy.gpu_name()
        t0 = time.time()
        for i, r in enumerate(need_gen):
            seed = C.seed_for(CAL_KEY, r["sample_id"])
            (wave, sr), _ = T.with_retries(lambda: policy.generate(r["gen_prompt"], seed, policy.reference_state),
                                           int(base["train"]["gen_retries"]), log, f"cal {r['sample_id']}")
            a = T.check_audio(wave, sr, base)
            wav = clips / f"{r['sample_id']}.wav"
            have[r["sample_id"]] = {"sample_id": r["sample_id"], "seed": seed, "wav_path": C.rel(base, wav),
                                    "wav_sha256": T.write_wav(wav, wave, sr, sub), "peak": a["peak"]}
            if (i + 1) % 20 == 0:
                log(f"calibration clips {i + 1}/{len(need_gen)} ({(time.time() - t0) / (i + 1):.1f} s/clip)")
                C.write_csv(cdir / "scores.csv", [have[x["sample_id"]] for x in rows if x["sample_id"] in have],
                            SCORE_FIELDS)
    C.write_csv(cdir / "scores.csv", [have[x["sample_id"]] for x in rows], SCORE_FIELDS)
    todo = [r for r in rows if have[r["sample_id"]].get("m3") in (None, "")]
    own = scorer is None
    if todo and own:
        scorer = PR.build_scorer(base, None, mock=flags["mock_rm"])
    try:
        from ext import score as S
        bsz = int(exp.get("batch", 8))
        for i in range(0, len(todo), bsz):
            chunk = todo[i:i + bsz]
            ws, sr = [], None
            for r in chunk:
                w, sr = S.load_wave(C.root(base) / have[r["sample_id"]]["wav_path"])
                ws.append(torch.as_tensor(np.asarray(w, dtype=np.float32)))
            raw = scorer.raw(torch.stack(ws), sr, [r[tf] for r in chunk])
            for j, r in enumerate(chunk):
                have[r["sample_id"]].update({k: float(raw[k][j]) for k in ("m3", "ce", "cu", "pc", "pq")})
            C.write_csv(cdir / "scores.csv", [have[x["sample_id"]] for x in rows], SCORE_FIELDS)
        info = scorer.info() if scorer is not None else None
    finally:
        if own and scorer is not None:
            scorer.close()
    sc = [have[r["sample_id"]] for r in rows]
    cal = M.calibration_stats([float(x["m3"]) for x in sc], [float(x["ce"]) for x in sc], [float(x["pq"]) for x in sc])
    rec = {"version": 1, "what": "Phase 3 reward calibration (prereg §3): Base clips of the TRAIN prompts",
           "n": cal["n"], "ddof": 0, "floor": M.FLOOR, "std_abort": M.STD_ABORT, "stats": cal["stats"],
           "problems": cal["problems"], "seed_rule": f'seed_for("{CAL_KEY}", sample_id), one clip per prompt',
           "generation": {"cfg": float(base["train"]["acestep"]["guidance"]), "steps": int(base["train"]["acestep"]["steps"]),
                          "duration_s": float(base["duration_s"]), "lora": "initial (B = 0) = Base",
                          "path": "policy.generate (validation / test path)"},
           "split": "train", "ids": [r["sample_id"] for r in rows],
           "scores": {k: [float(x[k]) for x in sc] for k in ("m3", "ce", "cu", "pc", "pq")},
           "manifest_sha256": C.sha256_file(cdir / "scores.csv"),
           "scorer": info, "gpu": gpu or (C.read_json(out / "calibration.json") or {}).get("gpu"),
           "mock_rm": flags["mock_rm"], "limited": flags["limit_prompts"] is not None}
    rec.update(record_extra or {})
    C.write_json(out / "calibration.json", rec)
    failed = ["calibration_abort"] if cal["problems"] else []
    counts = {"clips": len(sc), "scored": sum(1 for x in sc if x.get("m3") not in (None, "")),
              "problems": len(cal["problems"])}
    expected = {"clips": n, "scored": n, "problems": 0}
    return result(counts, expected, failed, notes + [f"problems: {cal['problems']}" if cal["problems"] else "stats ok"],
                  [out / "calibration.json", cdir / "scores.csv"],
                  calibration_sha256=C.sha256_file(out / "calibration.json"), stats=cal["stats"])


def _clip_ok(cfg: dict, rec: dict | None, row: dict) -> bool:
    if not rec or not rec.get("wav_path"):
        return False
    p = C.root(cfg) / rec["wav_path"]
    return p.is_file() and int(rec["seed"]) == C.seed_for(CAL_KEY, row["sample_id"]) and \
        C.sha256_file(p) == rec["wav_sha256"]


# ---------------------------------------------------------------------------------------------------- val refs
def run_val_refs(cfg: dict, exp: dict, out, log=None) -> dict:
    import os
    import soundfile as sf
    import dataset as D
    from ext import p3_metrics as PM
    bad = sorted(set(exp) - REF_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    out = Path(out)
    log = log or C.Log(out / "p3_val_refs.log")
    base = _base_cfg(cfg)
    d = base["data"]
    env = d["env"]["audio_dir"]
    from ext.p3_reward import site_env
    if not site_env(env):
        raise RuntimeError(f"${env} (course MusicCaps archive, <ytid>.mp3) is not set (env or $EXPR4_ROOT/ext/phase3_site.json)")
    adir = Path(site_env(env))
    rows = C.load_split(base, "val")[: int(base["train"]["val_prompts"])]
    rdir = out / "refs"
    rdir.mkdir(parents=True, exist_ok=True)
    ids, srcs, missing, info = [], [], [], {}
    for r in rows:
        mp3 = adir / f"{r['ytid']}.mp3"
        if not mp3.is_file():
            missing.append(r["sample_id"])
            continue
        wp = rdir / f"{r['sample_id']}.wav"
        if not wp.is_file():
            x, inf = D.load_clip(mp3, r["start_s"], r["end_s"], d)
            if x.shape[1] != int(round(d["duration_s"] * d["out_sr"])):
                missing.append(r["sample_id"])
                info[r["sample_id"]] = {"short": int(x.shape[1])}
                continue
            sf.write(str(wp), x.T, d["out_sr"], subtype="PCM_16")
            info[r["sample_id"]] = inf
        ids.append(r["sample_id"])
        srcs.append(wp)
    prompts = {r["sample_id"]: {"caption": r["caption"], "gen_prompt": r["gen_prompt"]} for r in rows}
    refs = PM.build_refs(base, out / "view", ids, srcs, prompts, log=log)
    refs["missing"] = missing
    refs["meta"] = {"split": "val", "n": len(ids), "missing": missing, "source": f"${env}/<ytid>.mp3",
                    "sha256": {i: C.sha256_file(s) for i, s in zip(ids, srcs)}, "decode": info}
    PM.save_refs(out / "val_refs", refs)
    need = int(exp.get("min_refs", 18))
    failed = [] if len(ids) >= need else [f"only {len(ids)} val references (< {need})"]
    counts = {"val_prompts": len(rows), "refs_ok": int(len(ids) >= need)}
    return result(counts, {"val_prompts": len(rows), "refs_ok": 1}, failed,
                  [f"{len(ids)} references, missing {missing}"], [out / "val_refs.json", out / "val_refs.npz"],
                  missing=missing)
