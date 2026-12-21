"""Generate 10-s clips for the study (A0 baseline, a trained LoRA arm, or the Best-of-N pool).

usage (on the cluster, TNFT repo importable; TNFT_ROOT = the temporal_diffusion_nft project root):
  python gen10.py --arm A0 --split dev_panel --k 1  --out <dir>            # baseline panel
  python gen10.py --arm A0 --split dev_panel --k 16 --out <dir>            # Best-of-N candidate pool
  python gen10.py --arm A3 --state <run>/state.pt --split dev_panel --k 1 --out <dir>
Inference settings are the unchanged formal ones (configs/standard_nft.json: 50 steps, shift 1.0,
guidance 1.0 conditional, [Instrumental]); only duration becomes 10.0.
Writes <out>/<arm>/<example_id>_k<k>.wav (48 kHz, PCM16) + .json (seed, gpu, old-RM per-second scores,
CLAP, signal stats). Resumable; refuses to mix GPU types or configs inside one output folder.
The old AIME-MERT RM score is stored only as a reference column (the new team RM is not delivered yet).

Phase 17 fixes (2026-12-15):
  * audio_metrics is a verbatim copy of scripts/holdout.py:audio_metrics (tests compare the AST).  gen10 no longer imports
    holdout.py, whose module also defines the 30-s formal evaluation that opens frozen_candidate_list, and which
    imports train / research_matrix at module level.  TNFT/scripts is no longer put on sys.path.
  * An audit hook refuses any open() of a path containing "frozen_candidate_list" in this process (frozen holdout).
  * --out must lie under a folder named "study10s" and an existing <out>/<arm> without context.json is refused, so a
    30-s results folder can never be written into.
  * Resume checks each existing row (example id, k, seed, duration, wav present) instead of trusting the file name.
  * dev splits are verified against the pinned study10s_splits_v1 id hashes before generating.
  * A0 checks that the reference LoRA has every lora_B == 0 (A0 is then the untrained base model).
  * --require-gpu NAME refuses any other card; argument checks no longer use assert (removed under python -O).

Phase 17b additions (2026-12-15, generation-only acceptance in the controller):
  * every per-clip row is also its manifest entry: wav_sha256, prompt_sha256 (sha256 of the UTF-8 caption), seed, gpu,
    config_sha256, model_version (config / tnft / CLAP / gen10 identities) and generation_seconds;
  * context.json also records sample_rate and seed_salt ("study10s": seed = seed_for(seed_salt, example_id, k));
  * --repro N re-generates k = 0 of the first N prompts with the loaded model and compares them with the stored WAVs
    (max |diff| on float audio, tolerance REPRO_TOL = 1e-3, the stored PCM16 quantisation included); writes repro.json
    and fails if the tolerance is exceeded.  A passing repro.json for the same prompts is reused on resume.

Phase 19 additions (2026-12-15, instrumental-only 10-s study; bundle study10s_instr_fill_v1):
  * --split dev_panel_instr_new (splits10: the 10 dev_panel_instr prompts outside the v1 dev_panel, selected by the
    hash-pinned instrumental_filter_v1; their ids are verified against the pinned id-list sha256 before generating);
    also dev_panel_instr (20) and dev_screen_instr (80) for later screening / evaluation panels (same pins and guards);
    the phase-19 fill item uses dev_panel_instr_new only;
  * the conditioning is checked, not changed: configs/standard_nft.json must say instrumental = true and
    lyrics = "[Instrumental]" (refused otherwise); every row's model_version records it with the filter version.
  Generation itself (model, sampler, seeds seed_for("study10s", id, k), metrics, files) is unchanged.

Phase 22 (2026-12-16, Track A, bundle study10s_track_a_v1): splits10 now uses instrumental_filter_v2 (f9a83b7c, the filter of
train10.py v2 / score_dir.py); --split accepts only dev_panel_instr (20, ids 054ff506) and dev_screen_instr (78, ids
a41683cc); every other line of generation is unchanged (diff in the phase-22 candidate folder).

Phase 22d (2026-12-16, Best-of-N pool extension, bundle study10s_bon_p22d_v1): --k-start S (default 0) generates only
k = S..K-1 (K = --k).  Allowed: S = 0 with 1 <= K <= 16 (unchanged), or exactly S = 16, K = 32 (the extension of an
existing k = 0..15 pool; seeds stay gen_seed(example_id, k) = seed_for("study10s", example_id, k), so k = 16..31 are new,
disjoint seeds).  --repro needs S = 0.  complete.json also records k_start; clips = prompts x (K - S).  Every other line of
generation (model, sampler, conditioning, metrics, files, guards) is unchanged (diff in the phase-22d candidate folder).
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TNFT = Path(os.environ.get("TNFT_ROOT") or HERE.parents[1] / "TemporalDiffusionNFT").resolve()
sys.path[:0] = [str(TNFT), str(HERE)]
from splits10 import FILTER_VERSION, FROZEN, build, gen_seed  # noqa: E402

DURATION = 10
STUDY_DIR = "study10s"
SAMPLE_RATE = 48000
SEED_SALT = "study10s"
REPRO_TOL = 1e-3
CLAP_ID = ("laion/clap-htsat-unfused", "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prompt_sha256(caption):
    return hashlib.sha256(caption.encode("utf-8")).hexdigest()


def read_pcm16(path):
    """(frames, channels) float64 in [-1, 1) from a PCM16 WAV (stdlib wave + numpy; what gen10 writes)."""
    import wave as wavemod
    import numpy
    with wavemod.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: not PCM16")
        ch, raw = w.getnchannels(), w.readframes(w.getnframes())
    return numpy.frombuffer(raw, dtype="<i2").astype(numpy.float64).reshape(-1, ch) / 32768.0


def repro_diff(regenerated, stored_path):
    """max |regenerated - stored| with regenerated = (channels, samples) float audio, clipped to [-1, 1] as PCM16 is."""
    import numpy
    new = numpy.clip(numpy.asarray(regenerated, dtype=numpy.float64).T, -1.0, 1.0)
    old = read_pcm16(stored_path)
    if new.shape != old.shape:
        return float("inf")
    return float(numpy.abs(new - old).max())


def repro_record(out, idents, diffs, gpu, seconds):
    worst = max(diffs.values()) if diffs else float("inf")
    return {"prompts": list(idents), "k": 0, "tol": REPRO_TOL, "per_prompt": diffs,
            "max_abs_diff": worst if math.isfinite(worst) else None,
            "pass": bool(diffs) and math.isfinite(worst) and worst <= REPRO_TOL, "gpu": gpu, "seconds": round(seconds, 1),
            "note": "stored audio is PCM16; the difference includes its quantisation (<= ~3e-5)"}


def repro_done(out, idents):
    path = out / "repro.json"
    if not path.is_file():
        return False
    r = json.loads(path.read_text(encoding="utf-8"))
    return r.get("pass") is True and r.get("prompts") == list(idents) and r.get("tol") == REPRO_TOL


def forbid_frozen():
    """Process-wide: any open() of the frozen holdout manifest raises (audit hooks cannot be removed)."""
    def hook(event, args):
        if event == "open" and args and FROZEN in str(args[0]):
            raise PermissionError("frozen_candidate_list is frozen; gen10 never opens it")
    sys.addaudithook(hook)


def check_out(out, arm):
    """The output folder must be a study10s folder; an existing arm folder must carry our own context.json."""
    out = Path(out).resolve()
    if STUDY_DIR not in out.parts:
        raise SystemExit(f"refusing {out}: output must lie under a '{STUDY_DIR}' folder (never a 30-s results folder)")
    folder = out / arm
    if folder.exists() and any(folder.iterdir()) and not (folder / "context.json").is_file():
        raise SystemExit(f"refusing {folder}: non-empty folder without a gen10 context.json")
    return folder


def audio_metrics(wave, sr, duration, reward, clap, text):
    batch = reward(wave[None], sample_rate=sr)
    r = batch.values[0][batch.mask[0]].numpy()
    if r.size != duration:
        raise RuntimeError(f"Expected {duration} valid rewards, got {r.size}")
    mono = wave.mean(0).numpy()
    win = clap.window_samples
    center = (len(mono) - win) // 2
    chunks = [mono[i:i+win] for i in range(0, len(mono)-win+1, win)]
    if len(mono) % win:
        chunks.append(mono[-win:])
    embeddings = clap.audio([mono[center:center+win], *chunks])
    similarity = (embeddings @ text).numpy()
    sec_rms = wave.reshape(wave.shape[0], duration, sr).square().mean((0, 2)).sqrt()
    trailing = 0
    for value in sec_rms.flip(0):
        if value >= .001:
            break
        trailing += 1
    return {
        "R":float(r.mean()), "r":r.tolist(),
        "bottom10":float(np.sort(r)[:math.ceil(len(r)*.1)].mean()),
        "worst_second":float(r.min()), "temporal_variance":float(r.var()),
        "CLAP_center10s":float(similarity[0]), "CLAP_windows":float(similarity[1:].mean()),
        "rms":float(wave.square().mean().sqrt()),
        "peak":float(wave.abs().max()), "silence_fraction":float((wave.abs()<1e-4).float().mean()),
        "clipping_ratio":float((wave.abs()>=1.).float().mean()), "trailing_silent_seconds":trailing,
        "audio_embedding":embeddings[0].tolist(),
    }


def existing_row(out, ident, k):
    """None if (ident, k) still has to be generated; raises if an existing row does not belong to this run."""
    path = out / f"{ident}_k{k}.json"
    if not path.is_file():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))
    if (row.get("example_id"), row.get("k"), row.get("seed"), row.get("duration")) != (ident, k, gen_seed(ident, k), DURATION) \
            or not (out / f"{ident}_k{k}.wav").is_file():
        raise RuntimeError(f"{path} does not match this run (id, k, seed, duration or wav)")
    return row


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--state", default="", help="state.pt of a trained arm (omit for A0)")
    ap.add_argument("--split", required=True,
                    choices=("dev_panel_instr", "dev_screen_instr"))
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--k-start", type=int, default=0, help="phase 22d: first k to generate (16 with --k 32 only)")
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-gpu", default="", help="refuse unless torch.cuda.get_device_name(0) equals this")
    ap.add_argument("--repro", type=int, default=0, help="re-generate k=0 of the first N prompts and compare (A0 only)")
    a = ap.parse_args(argv)
    if (a.arm == "A0") != (not a.state):
        ap.error("A0 uses the reference model; other arms need --state")
    k_ok = 1 <= a.k <= 16 if a.k_start == 0 else (a.k_start, a.k) == (16, 32) and not a.repro    # phase 22d
    if not k_ok or a.max_prompts < 0 or not a.arm.replace("_", "").isalnum() or not 0 <= a.repro <= 20:
        ap.error("bad --k / --k-start / --max-prompts / --arm / --repro")
    return a


def main(argv=None):
    global np
    forbid_frozen()
    a = parse(argv)
    out = check_out(a.out, a.arm)
    import numpy as np, soundfile as sf, torch
    from tnft.runtime import GCCA, json_write
    from tnft.generator import NFTGenerator
    from tnft.reward import AIMEAdapter
    from gcca.evaluation.clap import ClapScorer

    gpu = torch.cuda.get_device_name(0)
    if a.require_gpu and gpu != a.require_gpu:
        raise SystemExit(f"refusing: GPU is {gpu!r}, this run requires {a.require_gpu!r}")
    cfg_path = TNFT / "configs/standard_nft.json"
    cfg = json.loads(cfg_path.read_text()); cfg.update(duration=float(DURATION))
    if cfg.get("instrumental") is not True or cfg.get("lyrics") != "[Instrumental]":
        raise SystemExit(f"refusing: conditioning must be instrumental=true, lyrics='[Instrumental]' "
                         f"(config has {cfg.get('instrumental')!r}, {cfg.get('lyrics')!r})")
    prompts = build(GCCA, verify=True)[a.split][: a.max_prompts or None]
    out.mkdir(parents=True, exist_ok=True)
    ctx = {"duration": DURATION, "gpu": gpu, "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
           "split": a.split, "state_sha256": hashlib.sha256(Path(a.state).read_bytes()).hexdigest() if a.state else None,
           "sample_rate": SAMPLE_RATE, "seed_salt": SEED_SALT}
    model_version = {"config_sha256": ctx["config_sha256"], "clap": "@".join(CLAP_ID), "gen10_sha256": sha256_file(__file__),
                     "tnft_sha256": {f: sha256_file(TNFT / f) for f in ("tnft/runtime.py", "tnft/generator.py",
                                                                        "tnft/reward.py")},
                     "acestep_checkpoints_dir": os.environ.get("ACESTEP_CHECKPOINTS_DIR"),
                     "conditioning": {"instrumental": cfg["instrumental"], "lyrics": cfg["lyrics"],
                                      "prompt_filter": FILTER_VERSION}}
    meta = out / "context.json"
    if meta.is_file():
        old = json.loads(meta.read_text())
        if {k: old.get(k) for k in ctx} != ctx:
            raise SystemExit(f"{out} was made in another context: {old}")
    else:
        json_write(meta, ctx)
    todo = {p["example_id"]: [k for k in range(a.k_start, a.k) if existing_row(out, p["example_id"], k) is None]
            for p in prompts}
    repro_ids = [p["example_id"] for p in prompts[: a.repro]]
    if a.repro and a.arm != "A0":
        raise SystemExit("--repro is defined for the A0 panel only")
    if any(todo.values()) or (a.repro and not repro_done(out, repro_ids)):
        gen = NFTGenerator(cfg); reward = AIMEAdapter(cfg)
        if a.state:
            st = torch.load(a.state, map_location="cpu", weights_only=False); gen.assign(st["current"]); del st
        else:
            if not all(not v.any() for n, v in gen.reference_state.items() if "lora_B" in n) or \
                    not any("lora_B" in n for n in gen.reference_state):
                raise RuntimeError("reference LoRA is not the untrained model (some lora_B != 0)")
            gen.assign(gen.reference_state)
        clap = ClapScorer(*CLAP_ID)
        for p in prompts:
            ident = p["example_id"]
            if not todo[ident]:
                continue
            text = clap.text([p["caption"]])[0]
            for k in todo[ident]:
                s = gen_seed(ident, k)
                t0 = time.time()
                _, _, tracks = gen.sample(p["caption"], [s], old=False)
                wave, sr = tracks[0]
                if sr != SAMPLE_RATE or wave.shape[-1] != sr * DURATION:
                    raise ValueError(f"wrong length/rate for {ident} k{k}: {tuple(wave.shape)} {sr}")
                seconds = time.time() - t0
                m = audio_metrics(wave, sr, DURATION, reward, clap, text)
                m.pop("audio_embedding", None)
                wav = out / f"{ident}_k{k}.wav"; tmp = wav.with_suffix(".tmp.wav")
                sf.write(tmp, wave.T.numpy(), sr, subtype="PCM_16"); tmp.replace(wav)
                row = {"arm": a.arm, "example_id": ident, "k": k, "seed": s, "duration": DURATION, "gpu": gpu,
                       "wav_sha256": sha256_file(wav), "prompt_sha256": prompt_sha256(p["caption"]),
                       "config_sha256": ctx["config_sha256"], "model_version": model_version,
                       "generation_seconds": round(seconds, 3),
                       "oldRM_mean": m.pop("R"), "oldRM_per_second": m.pop("r"), **m}
                json_write(out / f"{ident}_k{k}.json", row)
            print(f"{a.arm} {ident} done ({len(todo[ident])} clips)", flush=True)
        if a.repro and not repro_done(out, repro_ids):
            t0, diffs = time.time(), {}
            for p in prompts[: a.repro]:
                ident = p["example_id"]
                if existing_row(out, ident, 0) is None:
                    raise RuntimeError(f"repro needs the stored k=0 clip of {ident}")
                _, _, tracks = gen.sample(p["caption"], [gen_seed(ident, 0)], old=False)
                diffs[ident] = repro_diff(tracks[0][0].numpy(), out / f"{ident}_k0.wav")
            rec = repro_record(out, repro_ids, diffs, gpu, time.time() - t0)
            json_write(out / "repro.json", rec)
            print(f"repro k=0 x{len(diffs)}: max |diff| {rec['max_abs_diff']} (tol {REPRO_TOL})", flush=True)
            if not rec["pass"]:
                raise RuntimeError(f"reproducibility re-generation exceeds {REPRO_TOL}: {diffs}")
    clips = sum(existing_row(out, p["example_id"], k) is not None for p in prompts for k in range(a.k_start, a.k))
    if clips != len(prompts) * (a.k - a.k_start):
        raise RuntimeError(f"only {clips} of {len(prompts) * (a.k - a.k_start)} clips present")
    json_write(out / "complete.json", {**ctx, "prompts": len(prompts), "k": a.k, "clips": clips,
                                       "max_prompts": a.max_prompts, "k_start": a.k_start})


if __name__ == "__main__":
    main()
