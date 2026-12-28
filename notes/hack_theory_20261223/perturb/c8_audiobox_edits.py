"""C8 (exploratory, no verdict): the four Audiobox axes on the 100 Base clips and 12 registered edits that C4 scored with M0-M3
and CLAP, so that the susceptibility matrix covers a second family of reward models.  CPU only; reads audio, writes OUT only.
Reading rule, fixed before any score of this script existed:
  susceptibility S[h, c] = mean over the 100 clips of (score(edit c) - score(identity)), divided by head h's pooled within-prompt
  SD in the Base pool (50 prompts x 32), with a 95 % prompt bootstrap.  The question is descriptive: which heads PAY for a
  mild low-pass (6 and 8 kHz), and does the sign agree with the centroid drift seen after training on that reward.
python c8_audiobox_edits.py --root R --code DIR --ca CPU_ANALYSIS_DIR --sources s2_probe.csv --out OUT.csv [--threads 2]"""
import argparse, csv, hashlib, os, sys, time
from pathlib import Path
CONDS = "identity,lp2000,lp4000,lp6000,lp8000,hs-6,hs+6,gain-6,gain+6,comp4,wn30,wn20".split(",")
COLS = ["key", "prompt_id", "condition", "ce", "cu", "pc", "pq", "peak", "seconds"]
ap = argparse.ArgumentParser()
for k in ("root", "code", "ca", "sources", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--threads", type=int, default=2); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
os.environ.setdefault("EXPR4_ROOT", a.root)
import numpy as np, soundfile as sf, torch
torch.set_num_threads(a.threads); sys.path[:0] = [a.code, a.ca]
import interventions as I
from ext import p3_reward as PR
def noise(x, snr, key):                                             # identical to c4_multihead.white_noise
    n = np.random.default_rng(int(hashlib.sha256(f"c4|wn|{key}".encode()).hexdigest()[:8], 16)).standard_normal(x.shape)
    return x + n * np.sqrt(float(np.mean(x ** 2)) / (float(np.mean(n ** 2)) * 10 ** (snr / 10)))
src = list(csv.DictReader(open(a.sources, newline=""))); src = src[:a.limit] if a.limit else src
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); done = set()
if out.is_file() and out.stat().st_size: done = {(r["key"], r["condition"]) for r in csv.DictReader(open(out, newline=""))}
else: csv.DictWriter(open(out, "w", newline=""), COLS).writeheader()
S = PR.AudioboxScorer(device="cpu", batch_windows=4, pylib=None, snapshot=None); print("[c8]", len(src), "clips,", len(done), "done", flush=True); t0 = time.time(); n = 0
with open(out, "a", newline="") as f:
    w = csv.DictWriter(f, COLS)
    for r in src:
        todo = [c for c in CONDS if (r["key"], c) not in done]
        if not todo: continue
        x, sr = sf.read(r["path"], dtype="float64", always_2d=True); assert sr == 48000 and x.shape[1] == 2
        for c in todo:
            t = time.time(); y = noise(x, float(c[2:]), r["key"]) if c.startswith("wn") else I.apply(x, sr, c)
            s = S.score(torch.from_numpy(np.ascontiguousarray(y.T.astype(np.float32)))[None], sr); n += 1
            w.writerow({"key": r["key"], "prompt_id": r["prompt_id"], "condition": c, **{k: repr(float(s[k][0])) for k in ("ce", "cu", "pc", "pq")},
                        "peak": round(float(np.abs(y).max()), 5), "seconds": round(time.time() - t, 3)}); f.flush()
            if n % 100 == 0: print(f"[c8] {n + len(done)}/{len(src) * len(CONDS)} {(time.time() - t0) / n:.2f} s/clip", flush=True)
print("[c8] done", n, flush=True)
