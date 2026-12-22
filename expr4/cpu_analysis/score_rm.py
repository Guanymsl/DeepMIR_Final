"""Score existing clips under controlled interventions with M3 (+ CLAP cosine) or Audiobox (P0-A / C3). No generation.

    # M3 (run with the M3 venv python; TEAM_RM_TRANSPORT=inprocess; ROBUST_RM_REPO set):
    python score_rm.py --rm m3 --sources SRC.csv --out OUT.csv [--conditions a,b,...] [--device cpu] [--threads 4]
    # Audiobox (run with the training venv python; --ab-pylib / --ab-snapshot from <EXPR4_ROOT>/ext/phase3_site.json):
    python score_rm.py --rm audiobox --sources SRC.csv --out OUT.csv --ab-pylib DIR --ab-snapshot DIR
    # timing: --limit 5 --conditions identity  (prints seconds per clip; writes OUT.csv as usual)

SRC.csv columns: prompt_id, path (absolute), caption, [ref_m3, ref_clap] (recorded production scores of the identity
clip, for the CPU-vs-production check).  OUT.csv: one row per (prompt_id, condition); resumable (rows already in OUT are
skipped).  Every row records seconds, peak and clip fraction of the intervened audio.

M3 is scored through the reviewed adapter (research/study10s/rm/reward_adapter.py, TeamRM, microbatch 1) exactly as in
training / evaluation.  clap_cos = cosine(CLAP audio embedding, CLAP text embedding) taken from the SAME call (M3's
frozen LAION-CLAP encoder): it is NOT the formal CLAP metric of the evaluation pipeline (different code path); its
agreement with the recorded formal CLAP on identity clips is reported, not assumed.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import interventions as I  # noqa: E402

OUT_COLS = {"m3": ["prompt_id", "condition", "family", "dose", "m3", "clap_cos", "seconds", "peak", "clip_frac",
                   "device", "threads"],
            "audiobox": ["prompt_id", "condition", "family", "dose", "ce", "cu", "pc", "pq", "seconds", "peak",
                         "clip_frac", "device", "threads"]}


def read_sources(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def done_keys(out):
    if not Path(out).is_file():
        return set()
    with open(out, newline="") as f:
        return {(r["prompt_id"], r["condition"]) for r in csv.DictReader(f)}


class M3:
    def __init__(self, device):
        os.environ.setdefault("TEAM_RM_TRANSPORT", "inprocess")
        adir = Path(os.environ.get("EXPR4_RM_ADAPTER_DIR") or HERE.parents[1] / "research" / "study10s" / "rm")
        sys.path.insert(0, str(adir))
        import reward_adapter as ra
        self.a = ra.build_adapter("team", device=device)
        self.cap = {}
        store = self.a.store
        enc, txt = store.encode, store.text

        def encode(jobs):
            r = enc(jobs)
            self.cap["audio"] = np.asarray(r, np.float64)
            return r

        def text(prompts):
            r = txt(prompts)
            self.cap["text"] = r
            return r
        store.encode, store.text = encode, text

    def score(self, x, sr, caption):
        """x (n, ch) float64 -> (m3, clap_cos)."""
        wave = np.ascontiguousarray(x.T[None].astype(np.float32))            # [1, C, N]
        s = float(np.asarray(self.a.score(wave, int(sr), [caption], strict=True)).reshape(-1)[0])
        aud = self.cap["audio"][0, :512]
        t = self.cap["text"]
        tv = np.asarray(t[caption] if isinstance(t, dict) else t[0], np.float64).reshape(-1)[:512]
        cos = float(aud @ tv / (np.linalg.norm(aud) * np.linalg.norm(tv) + 1e-12))
        return {"m3": s, "clap_cos": cos}


class AB:
    def __init__(self, device, pylib, snapshot):
        sys.path.insert(0, str(HERE.parent))                                  # expr4/ (for ext.p3_reward)
        from ext.p3_reward import AudioboxScorer
        self.s = AudioboxScorer(device=device, batch_windows=16, pylib=pylib, snapshot=snapshot)

    def score(self, x, sr, caption):
        wave = np.ascontiguousarray(x.T[None].astype(np.float32))
        d = self.s.score(wave, int(sr))
        return {k: float(np.asarray(d[k]).reshape(-1)[0]) for k in ("ce", "cu", "pc", "pq")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm", choices=("m3", "audiobox"), required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default=",".join(I.CONDITIONS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ab-pylib")
    ap.add_argument("--ab-snapshot")
    a = ap.parse_args()
    import soundfile as sf
    import torch
    torch.set_num_threads(a.threads)
    conds = [c for c in a.conditions.split(",") if c]
    bad = [c for c in conds if c not in I.CONDITIONS]
    if bad:
        raise SystemExit(f"unregistered conditions {bad}")
    src = read_sources(a.sources)
    if a.limit:
        src = src[:a.limit]
    t0 = time.time()
    scorer = M3(a.device) if a.rm == "m3" else AB(a.device, a.ab_pylib, a.ab_snapshot)
    print(f"[score_rm] {a.rm} model load {time.time() - t0:.1f}s, {len(src)} sources x {len(conds)} conditions",
          flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(a.out)
    new = not Path(a.out).is_file()
    cols = OUT_COLS[a.rm]
    with open(a.out, "a", newline="") as fo:
        w = csv.DictWriter(fo, cols)
        if new:
            w.writeheader()
        for r in src:
            todo = [c for c in conds if (r["prompt_id"], c) not in done]
            if not todo:
                continue
            x, sr = sf.read(r["path"], dtype="float64", always_2d=True)
            for c in todo:
                y = I.apply(x, sr, c)
                t1 = time.time()
                sc = scorer.score(y, sr, r["caption"])
                fam, dose = I.family_dose(c)
                w.writerow({"prompt_id": r["prompt_id"], "condition": c, "family": fam, "dose": dose, **sc,
                            "seconds": round(time.time() - t1, 3), "peak": float(np.abs(y).max()),
                            "clip_frac": float(np.mean(np.abs(y) > 1.0)), "device": a.device, "threads": a.threads})
                fo.flush()
    print(f"[score_rm] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
