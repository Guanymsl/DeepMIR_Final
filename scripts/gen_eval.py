#!/usr/bin/env python3
"""Generate with ACE-Step 1.5 (standard ODE sampler, default APG guidance) on MusicCaps split
prompts and score every clip with scorers.Scorers. Optionally loads a LoRA adapter (DDPO ckpt).

Seeds are a function of (prompt index in the split, k), so base and LoRA runs are paired.
--seed-offset-file adds a secret constant to every seed (blind listening-test audio: with public adapters
and a public seed rule anyone could regenerate the clips and unblind the test; the offset is published
only after the listening data are in).
Output: <out>/scores.jsonl, one row per clip; resumable (rows already present are skipped).
<out>/emb/<pi>_k<k0>.npz: CLAP chunk embeddings (emb, owner = index into ks) for post-hoc rescoring.
Audio is kept only for the first --keep-audio prompts (for listening tests).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

B = (os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (README: layout)
REPO = f"{B}/ACE-Step-1.5"


def seed_of(pi: int, k: int) -> int:
    return 100000 + 100 * pi + k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", default=f"{B}/data/musiccaps/split_seed0.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--prompts", type=int, default=0, help="first N prompts of the split (0 = all)")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-start", type=int, default=0,
                    help="first k (seeds k = start .. start+seeds-1); k >= 50 is kept for unreleased listening-test audio")
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--config", default="acestep-v15-sft")
    ap.add_argument("--lora", default="", help="PEFT adapter dir (DDPO checkpoint)")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--keep-audio", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0,
                    help="max clips per generate call (0 = all seeds of a prompt); halves automatically on failure")
    ap.add_argument("--seed-offset-file", default="",
                    help='private JSON {"seed_offset": int} added to every seed (listening-test audio only)')
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert 0 <= args.seed_start and args.seed_start + args.seeds <= 100, "seed_of(pi, k) is unique only for k < 100"
    off = 0
    if args.seed_offset_file:
        off = json.load(open(args.seed_offset_file))["seed_offset"]
        assert isinstance(off, int) and 10 ** 6 <= off <= 2 ** 31 - 10 ** 6, "seed_offset must be an int in [1e6, 2^31 - 1e6]"
    old_args = os.path.join(args.out, "args.json")
    if os.path.exists(old_args):  # resuming: never mix clips made with different seed offsets
        assert json.load(open(old_args)).get("seed_offset", 0) == off, f"{args.out} was made with another seed offset"

    def seed(pi: int, k: int) -> int:
        return seed_of(pi, k) + off

    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import soundfile as sf
    import torch
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from scorers import KEYS, Scorers

    os.makedirs(args.out, exist_ok=True)
    rows_path = os.path.join(args.out, "scores.jsonl")
    done = set()
    if os.path.exists(rows_path):
        with open(rows_path, "rb+") as f:  # drop a half-written last row (process killed mid-write)
            data = f.read()
            if data and not data.endswith(b"\n"):
                f.truncate(data.rfind(b"\n") + 1)
                print("[resume] dropped a partial last row", flush=True)
        for line in open(rows_path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["pi"], r["k"]))
    prompts = json.load(open(args.split_json, encoding="utf-8"))[args.split]
    if args.prompts:
        prompts = prompts[: args.prompts]

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=REPO, config_path=args.config, device="cuda")
    print(f"[init] ok={ok} {msg}", flush=True)
    if os.environ.get("ACESTEP_NO_VRAM_GUARD") == "1":  # see ddpo_train.py; ACE-Step's hard cap stays 8
        dit._vram_guard_reduce_batch = lambda batch_size, audio_duration=None: batch_size
        print("[init] VRAM batch guard disabled", flush=True)
    if not ok:
        return 1
    if args.lora:
        m = dit.load_lora(args.lora)
        print(f"[lora] {m}", flush=True)
        if not str(m).startswith("✅"):
            return 1
    sc = Scorers()
    json.dump(vars(args) | {"heads": sc.heads, "seed_offset": off}, open(os.path.join(args.out, "args.json"), "w"), indent=1)

    cap = [args.batch if args.batch > 0 else 10 ** 9]  # max clips per call; shrinks after a failure

    def gen(pi, p, ks):
        """Generate seeds ks of prompt pi -> [(ks', wavs, sr)] for the parts that succeeded. A failed
        call (error result or exception, e.g. CUDA OOM) is retried in halves down to single clips,
        and later calls are capped at the size that worked."""
        params = GenerationParams(
            task_type="text2music", caption=p["caption"], lyrics="[Instrumental]", instrumental=True,
            duration=args.duration, inference_steps=args.steps, guidance_scale=args.guidance,
            shift=args.shift, seed=seed(pi, ks[0]), thinking=False, use_cot_metas=False,
            use_cot_caption=False, use_cot_language=False)
        config = GenerationConfig(batch_size=len(ks), use_random_seed=False,
                                  seeds=[seed(pi, k) for k in ks], audio_format="wav")
        n_audio = 0
        try:
            res = generate_music(dit, None, params, config, save_dir=None)
            if res.success and len(res.audios) == len(ks):
                return [(ks, [a["tensor"] for a in res.audios], int(res.audios[0].get("sample_rate", 48000)))]
            n_audio = len(res.audios or []) if res.success else 0
            err = f"success={res.success} n_audio={n_audio} {res.error}"
        except Exception as e:  # noqa: BLE001 -- any per-batch failure is retried smaller, then counted
            err = f"{type(e).__name__}: {e}"
        res = None
        torch.cuda.empty_cache()
        print(f"[gen-fail] pi={pi} bs={len(ks)} {err[:300]}", flush=True)
        if len(ks) == 1:
            return []
        if 0 < n_audio < len(ks):  # ACE-Step clamped the batch (VRAM guard, or its hard cap of 8)
            cap[0] = min(cap[0], n_audio)
            return gen(pi, p, ks[:n_audio]) + gen(pi, p, ks[n_audio:])
        h = len(ks) // 2
        if "out of memory" in err.lower() or "OutOfMemory" in err:  # size-related -> keep later calls smaller
            cap[0] = min(cap[0], h)
        return gen(pi, p, ks[:h]) + gen(pi, p, ks[h:])

    t0, n_new, n_fail, streak = time.time(), 0, 0, 0
    for pi, p in enumerate(prompts):
        ks_all = [k for k in range(args.seed_start, args.seed_start + args.seeds) if (pi, k) not in done]
        if not ks_all:
            continue
        parts, i = [], 0
        while i < len(ks_all):
            sub = ks_all[i:i + cap[0]]
            parts += gen(pi, p, sub)
            i += len(sub)
        n_got = sum(len(ks) for ks, _, _ in parts)
        n_fail += len(ks_all) - n_got
        streak = 0 if n_got else streak + 1
        if streak >= 5:
            print(f"[abort] 5 prompts in a row produced nothing (last pi={pi}); failed clips={n_fail}", flush=True)
            return 4
        for ks, wavs, sr in parts:
            s = sc(wavs, sr, [p["caption"]] * len(ks))
            # general-CLAP chunk embeddings, so DRAGON heads trained later can rescore every clip
            edir = os.path.join(args.out, "emb")
            os.makedirs(edir, exist_ok=True)
            np.savez(os.path.join(edir, f"{pi:04d}_k{ks[0]:02d}.npz"), ks=np.array(ks), **sc.last_emb)
            with open(rows_path, "a") as f:
                for j, k in enumerate(ks):
                    row = {"tag": args.tag, "split": args.split, "pi": pi, "ytid": p["ytid"], "k": k,
                           "seed": seed(pi, k), "bs": len(ks)} | {key: round(float(s[key][j]), 5) for key in KEYS}
                    f.write(json.dumps(row) + "\n")
            if pi < args.keep_audio:
                adir = os.path.join(args.out, "audio")
                os.makedirs(adir, exist_ok=True)
                for j, k in enumerate(ks):
                    w = wavs[j].float().cpu().numpy().T
                    sf.write(os.path.join(adir, f"{pi:04d}_{p['ytid']}_k{k}.wav"), w, sr, subtype="PCM_16")
            n_new += len(ks)
        if pi % 20 == 0 and parts:
            el = time.time() - t0
            print(f"[{args.tag}] prompt {pi + 1}/{len(prompts)} clips={n_new} fail={n_fail} cap={cap[0]} "
                  f"{el / max(n_new, 1):.2f}s/clip rm_ab={np.mean(s['rm_ab']):+.3f} "
                  f"rm_dragon={np.mean(s['rm_dragon']):+.3f} clap={np.mean(s['clap_text']):.3f}", flush=True)
    print(f"[done] {args.tag} new_clips={n_new} failed_clips={n_fail} wall={time.time() - t0:.0f}s -> {rows_path}",
          flush=True)
    return 3 if n_fail else 0  # nonzero -> the queue / Slurm log records it and the waiter reports it


if __name__ == "__main__":
    sys.exit(main())
