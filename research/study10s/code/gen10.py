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
"""
import argparse, hashlib, json, math, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TNFT = Path(os.environ.get("TNFT_ROOT") or HERE.parents[1] / "TemporalDiffusionNFT").resolve()
sys.path[:0] = [str(TNFT), str(HERE)]
from splits10 import FROZEN, build, gen_seed  # noqa: E402

DURATION = 10
STUDY_DIR = "study10s"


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
    ap.add_argument("--split", default="dev_panel", choices=("dev_panel", "dev_screen"))
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-gpu", default="", help="refuse unless torch.cuda.get_device_name(0) equals this")
    a = ap.parse_args(argv)
    if (a.arm == "A0") != (not a.state):
        ap.error("A0 uses the reference model; other arms need --state")
    if not 1 <= a.k <= 16 or a.max_prompts < 0 or not a.arm.replace("_", "").isalnum():
        ap.error("bad --k / --max-prompts / --arm")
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
    prompts = build(GCCA, verify=True)[a.split][: a.max_prompts or None]
    out.mkdir(parents=True, exist_ok=True)
    ctx = {"duration": DURATION, "gpu": gpu, "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
           "split": a.split, "state_sha256": hashlib.sha256(Path(a.state).read_bytes()).hexdigest() if a.state else None}
    meta = out / "context.json"
    if meta.is_file():
        old = json.loads(meta.read_text())
        if {k: old.get(k) for k in ctx} != ctx:
            raise SystemExit(f"{out} was made in another context: {old}")
    else:
        json_write(meta, ctx)
    todo = {p["example_id"]: [k for k in range(a.k) if existing_row(out, p["example_id"], k) is None] for p in prompts}
    if any(todo.values()):
        gen = NFTGenerator(cfg); reward = AIMEAdapter(cfg)
        if a.state:
            st = torch.load(a.state, map_location="cpu", weights_only=False); gen.assign(st["current"]); del st
        else:
            if not all(not v.any() for n, v in gen.reference_state.items() if "lora_B" in n) or \
                    not any("lora_B" in n for n in gen.reference_state):
                raise RuntimeError("reference LoRA is not the untrained model (some lora_B != 0)")
            gen.assign(gen.reference_state)
        clap = ClapScorer("laion/clap-htsat-unfused", "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a")
        for p in prompts:
            ident = p["example_id"]
            if not todo[ident]:
                continue
            text = clap.text([p["caption"]])[0]
            for k in todo[ident]:
                s = gen_seed(ident, k)
                _, _, tracks = gen.sample(p["caption"], [s], old=False)
                wave, sr = tracks[0]
                if sr != 48000 or wave.shape[-1] != sr * DURATION:
                    raise ValueError(f"wrong length/rate for {ident} k{k}: {tuple(wave.shape)} {sr}")
                m = audio_metrics(wave, sr, DURATION, reward, clap, text)
                m.pop("audio_embedding", None)
                wav = out / f"{ident}_k{k}.wav"; tmp = wav.with_suffix(".tmp.wav")
                sf.write(tmp, wave.T.numpy(), sr, subtype="PCM_16"); tmp.replace(wav)
                row = {"arm": a.arm, "example_id": ident, "k": k, "seed": s, "duration": DURATION, "gpu": gpu,
                       "oldRM_mean": m.pop("R"), "oldRM_per_second": m.pop("r"), **m}
                json_write(out / f"{ident}_k{k}.json", row)
            print(f"{a.arm} {ident} done ({len(todo[ident])} clips)", flush=True)
    clips = sum(existing_row(out, p["example_id"], k) is not None for p in prompts for k in range(a.k))
    if clips != len(prompts) * a.k:
        raise RuntimeError(f"only {clips} of {len(prompts) * a.k} clips present")
    json_write(out / "complete.json", {**ctx, "prompts": len(prompts), "k": a.k, "clips": clips,
                                       "max_prompts": a.max_prompts})


if __name__ == "__main__":
    main()
