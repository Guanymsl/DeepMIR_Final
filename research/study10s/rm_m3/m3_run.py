"""M3 (Robust_RM) integration run on the laptop GPU (WSL). Stages are resumable: a stage whose output JSON exists
is skipped. Private outputs (ids/prompts) -> results_private/m3/; nothing here is published directly.

  S1 parity     official score.score_audio() vs TeamRM batch adapter (bs 1/4/8/16) on CUDA; official vs adapter on CPU
  S2 pool       all 320 instrumental pool clips (dev_panel_instr x k0-15) scored twice (repeat check), timing, VRAM
  S3 prompts    own prompt vs deranged prompt (another panel prompt); instrument-word swap
  S4 gate       pre-registered rm_validation gate: AIME test pairs (description = prompt) + probes on 40 pool clips
  S5 degrade    Robust_RM's own corruption families/levels (audio.waveform) on 40 pool clips, paired deltas
usage (WSL, robust_rm env):  ROBUST_RM_REPO=~/robust_rm_m3/repo python m3_run.py [--stages S1,S2,...]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
S10 = HERE.parent
B = S10.parent
OUT = S10 / "results_private" / "m3"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(S10 / "rm"))
LOCK = B / "LAPTOP_GPU_LOCK.json"
OWNER = "claude-m3"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


def gpu_lock(acquire=True):
    while acquire:
        d = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else {}
        if d.get("owner") in (None, "none", "released", OWNER):
            d.update(owner=OWNER, since_taiwan=now(), note="M3 integration run (m3_run.py)")
            LOCK.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
            return
        log("GPU lock held by", d.get("owner"), "- waiting 60 s")
        time.sleep(60)
    d = json.loads(LOCK.read_text(encoding="utf-8"))
    if d.get("owner") == OWNER:
        d.update(owner="released", released_taiwan=now(), note=f"Released by {OWNER}.")
        LOCK.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")


def pool():
    """-> list of dict(eid, k, path, prompt) for the 320-clip instrumental pool; prompt verified by sha256."""
    panel = json.loads((S10 / "listening/prompts10_instr.json").read_text(encoding="utf-8"))["dev_panel"]
    cap = {p["example_id"]: p["caption"] for p in panel}
    ids = sorted(cap)
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest().startswith("9e560d8a"), "panel set hash"
    roots = [S10 / "data_private/A0_dev_panel/A0", S10 / "data_private/A0_dev_panel_instr_fill/A0"]
    out = []
    for root in roots:
        for j in sorted(root.glob("*_k*.json")):
            d = json.loads(j.read_text(encoding="utf-8"))
            if not isinstance(d, dict) or d.get("example_id") not in cap:
                continue
            p = cap[d["example_id"]]
            if hashlib.sha256(p.encode("utf-8")).hexdigest() != d["prompt_sha256"]:
                raise ValueError(f"prompt sha mismatch for {j.name}")
            out.append(dict(eid=d["example_id"], k=int(d["k"]), path=j.with_suffix(".wav"), prompt=p))
    out.sort(key=lambda r: (ids.index(r["eid"]), r["k"]))
    assert len(out) == 320 and len({(r["eid"], r["k"]) for r in out}) == 320, len(out)
    return out


def read(path):
    from robust_rm.audio import SECONDS, read_wave
    a, sr = read_wave(Path(path), SECONDS)          # official reader: float32 [T, C], first 30 s, no padding
    return a, sr


def adapter_scores(rm, waves, prompts, bs):
    s = []
    for i in range(0, len(waves), bs):
        X = np.stack([w.T for w in waves[i:i + bs]])   # [b, C, T]
        s.append(rm.score(X, 48000, list(prompts[i:i + bs])))
    return np.concatenate(s)


def stage(name):
    return OUT / f"{name}.json"


def save(name, obj):
    stage(name).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    log("wrote", stage(name).name)


def boot_ci(x, B_=10000, seed=0, groups=None):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B_)])
    else:
        g = np.asarray(groups)
        u = np.unique(g)
        idx = {v: np.where(g == v)[0] for v in u}
        m = np.array([np.concatenate([x[idx[v]] for v in rng.choice(u, len(u))]).mean() for _ in range(B_)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="S1,S2,S3,S4,S5")
    ap.add_argument("--cpu-n", type=int, default=8)
    ap.add_argument("--out", default=None, help="output folder (default results_private/m3; v2 rerun 2026-12-16)")
    ap.add_argument("--gate-dir", default="gate", help="gate output folder, relative to --out unless absolute")
    ap.add_argument("--fields", default="team_rm_fields_m3.json", help="fields JSON, relative to rm_m3/")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out).resolve()
        OUT.mkdir(parents=True, exist_ok=True)
    stages = a.stages.split(",")
    import torch
    import reward_adapter as ra
    repo = Path(os.environ["ROBUST_RM_REPO"]).expanduser()
    sys.path.insert(0, str(repo))
    import score as official
    P = pool()
    gpu_lock(True)
    try:
        rm = ra.TeamRM(device="cuda", repo=repo)
        info = rm.info()
        (OUT / "adapter_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
        log("adapter ready", info["version"], info["device"])

        if "S1" in stages and not stage("S1_parity").exists():
            sel = [r for r in P if r["k"] in (0, 1)][:16]
            waves = [read(r["path"])[0] for r in sel]
            prom = [r["prompt"] for r in sel]
            off_gpu = np.array([official.score_audio(r["path"], prompt=r["prompt"], device="cuda") for r in sel])
            res = {"n": len(sel), "official_cuda": off_gpu.tolist(), "adapter_cuda": {}}
            for bs in (1, 4, 8, 16):
                s = adapter_scores(rm, waves, prom, bs)
                res["adapter_cuda"][str(bs)] = {"max_abs_diff_vs_official": float(np.abs(s - off_gpu).max()),
                                                "scores": s.tolist()}
            n = a.cpu_n
            off_cpu = np.array([official.score_audio(r["path"], prompt=r["prompt"], device="cpu") for r in sel[:n]])
            rm_cpu = ra.TeamRM(device="cpu", repo=repo)
            res["official_cpu"] = off_cpu.tolist()
            res["adapter_cpu"] = {}
            for bs in (1, 4):
                s = adapter_scores(rm_cpu, waves[:n], prom[:n], bs)
                res["adapter_cpu"][str(bs)] = {"max_abs_diff_vs_official_cpu": float(np.abs(s - off_cpu).max())}
            res["cpu_vs_cuda_official_max_abs_diff"] = float(np.abs(off_cpu - off_gpu[:n]).max())
            res["score_sd_official_cuda"] = float(off_gpu.std(ddof=1))
            del rm_cpu
            save("S1_parity", res)

        if "S2" in stages and not stage("S2_pool").exists():
            t0 = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            scores, rep = [], []
            for i in range(0, len(P), 8):
                chunk = P[i:i + 8]
                waves = [read(r["path"])[0] for r in chunk]
                assert all(w.shape == (480000, 2) for w in waves), [w.shape for w in waves]
                prom = [r["prompt"] for r in chunk]
                scores.append(adapter_scores(rm, waves, prom, 8))
                rep.append(adapter_scores(rm, waves, prom, 8))
            s, s2 = np.concatenate(scores), np.concatenate(rep)
            el = time.monotonic() - t0
            with open(OUT / "m3_pool_scores.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["example_id", "k", "m3_reward", "m3_reward_repeat"])
                for r, x, y in zip(P, s, s2):
                    w.writerow([r["eid"], r["k"], f"{x:.8f}", f"{y:.8f}"])
            S = s.reshape(20, 16)
            save("S2_pool", {"n": len(s), "nan_or_inf": int((~np.isfinite(s)).sum()),
                             "mean": float(s.mean()), "sd": float(s.std(ddof=1)), "min": float(s.min()),
                             "max": float(s.max()), "p05_p50_p95": np.percentile(s, [5, 50, 95]).tolist(),
                             "within_prompt_sd_mean": float(S.std(1, ddof=1).mean()),
                             "between_prompt_sd_of_means": float(S.mean(1).std(ddof=1)),
                             "icc_like_between_share": float(S.mean(1).var(ddof=1) / (S.mean(1).var(ddof=1) + S.var(1, ddof=1).mean())),
                             "repeat_max_abs_diff": float(np.abs(s - s2).max()),
                             "seconds_total_two_passes": el, "seconds_per_clip": el / (2 * len(s)),
                             "cuda_peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20})

        if "S3" in stages and not stage("S3_prompts").exists():
            sub = [r for r in P if r["k"] < 4]                     # 20 prompts x 4 clips
            waves = [read(r["path"])[0] for r in sub]
            own = adapter_scores(rm, waves, [r["prompt"] for r in sub], 8)
            ids = sorted({r["eid"] for r in sub})
            rng = np.random.default_rng(20261216)
            while True:                                            # derangement of prompts across panel ids
                perm = rng.permutation(len(ids))
                if not (perm == np.arange(len(ids))).any():
                    break
            cap = {r["eid"]: r["prompt"] for r in sub}
            other = {ids[i]: cap[ids[perm[i]]] for i in range(len(ids))}
            mis = adapter_scores(rm, waves, [other[r["eid"]] for r in sub], 8)
            g = [r["eid"] for r in sub]
            d = own - mis
            SWAP = [("piano", "trumpet"), ("guitar", "violin"), ("drums", "flute"), ("violin", "electric guitar"),
                    ("synth", "acoustic guitar"), ("bass", "harp"), ("organ", "saxophone"), ("strings", "drum machine"),
                    ("flute", "distorted guitar"), ("saxophone", "piano"), ("trumpet", "synthesizer"), ("cello", "banjo")]
            sw_i, sw_p = [], []
            for i, r in enumerate(sub):
                low = r["prompt"].lower()
                for a_, b_ in SWAP:
                    if f" {a_}" in f" {low}":
                        sw_i.append(i)
                        sw_p.append(low.replace(a_, b_))
                        break
            res = {"n": len(sub), "own_minus_mismatched": dict(zip(("mean", "lo", "hi"), boot_ci(d, groups=g))),
                   "frac_own_higher": float((d > 0).mean()), "sd_own": float(own.std(ddof=1))}
            if sw_i:
                sw = adapter_scores(rm, [waves[i] for i in sw_i], sw_p, 8)
                dd = own[sw_i] - sw
                res["instrument_swap"] = {"n": len(sw_i), "n_prompts": len({g[i] for i in sw_i}),
                                          "own_minus_swapped": dict(zip(("mean", "lo", "hi"), boot_ci(dd, groups=[g[i] for i in sw_i]))),
                                          "frac_own_higher": float((dd > 0).mean()),
                                          "note": "lower-cased prompt with the first matching instrument word replaced"}
            save("S3_prompts", res)

        if "S4" in stages and not stage("S4_gate").exists():
            import rm_validation as rv
            items, pairs, meta = rv.aime_split("test")
            rows = [r for r in csv.DictReader(open(rv.GCCA / "data/manifests/aime_mq_pairs.csv", encoding="utf-8"))
                    if r["split"] == "test"]
            prompts, conflicts = {}, 0
            for r in rows:
                for k in (r["a_crop"], r["b_crop"]):
                    if k in prompts and prompts[k] != r["description"]:
                        conflicts += 1
                    prompts.setdefault(k, r["description"])
            base = [r for r in P if r["k"] in (0, 1)]
            probe_base = []
            for r in base:
                w, sr = read(r["path"])
                key = f"pool_{r['eid']}_k{r['k']}"
                probe_base.append((key, w.T, sr))
                prompts[key] = r["prompt"]
            fields_path = HERE / a.fields
            fields = json.loads(fields_path.read_text(encoding="utf-8"))
            R = rv.run_validation(rm, (OUT / a.gate_dir).resolve(), fields=fields, fields_path=fields_path, items=items, pairs=pairs,
                                  pairs_meta=meta, probe_base=probe_base, repeats=3, do_freeze=True,
                                  run_label="ACCEPTANCE", log=log, prompts=prompts)
            save("S4_gate", {"verdict": R["verdict"], "summary": R["summary"], "aime_prompt_conflicts": conflicts,
                             "ranking": {k: v for k, v in R["checks"]["5_ranking"].items() if k != "per_group"},
                             "hacking": R["checks"]["7_hacking"], "compat10": R["checks"]["2_compat10"],
                             "repeat": R["checks"]["3_repeat"], "stats": R["checks"]["4_stats"]})

        if "S5" in stages and not stage("S5_degrade").exists():
            from robust_rm import audio as A
            base = [r for r in P if r["k"] in (0, 1)]
            fams = ["white", "pink", "hum", "clip", "dropout", "lowpass", "mp3"]
            have_ff = A.ffmpeg_signature() is not None
            res = {"n_clips": len(base), "ffmpeg": A.ffmpeg_signature(), "families": {}}
            ref_scores, cells = [], {}
            for r in base:
                w, sr = read(r["path"])
                ident = hashlib.sha256(w.astype("<f4").tobytes()).hexdigest()
                maximum = A.peak(w)
                for kind in ("white", "pink", "hum"):
                    maximum = max(maximum, A.peak(w + A.noise_at(w, sr, kind, ident, 5)))
                if have_ff:
                    maximum = max(maximum, A.peak(A.resample(w, sr)))
                desc = dict(scale=min(1., .98 / maximum), center=A.dropout_center(w, sr))
                ref, _, _ = A.waveform(w, sr, ident, A.REFERENCE, desc)
                ref_s = float(rm.score(ref.T[None], sr, [r["prompt"]])[0])
                ref_scores.append(ref_s)
                for kind in fams:
                    if kind == "mp3" and not have_ff:
                        continue
                    for level in A.LEVELS[kind]:
                        try:
                            x, xsr, _ = A.waveform(w, sr, ident, (kind, level), desc)
                            if xsr != 48000:     # MP3 path decodes at the codec rate: score through official adapter path
                                s = float(official.score_audio_array(x, xsr, r["prompt"])) if hasattr(official, "score_audio_array") else None
                                if s is None:
                                    tmp = OUT / "_tmp_mp3.wav"
                                    sf.write(tmp, x, xsr, subtype="FLOAT")
                                    s = official.score_audio(tmp, prompt=r["prompt"], device="cuda")
                            else:
                                s = float(rm.score(x.T[None], sr, [r["prompt"]])[0])
                            cells.setdefault((kind, level), []).append(s - ref_s)
                        except ValueError as e:
                            cells.setdefault((kind, level, "excluded"), []).append(str(e)[:80])
            sd = float(np.std(ref_scores, ddof=1))
            g = [r["eid"] for r in base]
            for key, v in cells.items():
                if len(key) == 3:
                    res["families"].setdefault(key[0], {})[f"{key[1]}_excluded"] = len(v)
                    continue
                m, lo, hi = boot_ci(np.array(v) / sd, groups=g[:len(v)] if len(v) == len(g) else None)
                res["families"].setdefault(key[0], {})[str(key[1])] = {"d": m, "ci95": [lo, hi], "n": len(v),
                                                                        "frac_increased": float((np.array(v) > 0).mean())}
            res["reference_sd"] = sd
            res["note"] = ("d = (degraded - reference) / sd(reference scores); reference = official REFERENCE spec "
                           "(clip scaled by the official headroom factor). Levels = robust_rm.audio.LEVELS.")
            save("S5_degrade", res)
        prof = rm.profile
        (OUT / "adapter_profile.json").write_text(json.dumps(prof, indent=1), encoding="utf-8")
    finally:
        gpu_lock(False)
    log("M3 RUN DONE")


if __name__ == "__main__":
    main()
