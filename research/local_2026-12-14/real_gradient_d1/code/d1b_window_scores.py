"""D1b evaluator window scores (REAL audio; inference only; local laptop).  For every D1b clip (30 s, 48 kHz):
  * Audiobox Aesthetics CE / CU / PC / PQ on each of the six 5-second windows [5k, 5k+5) s (the pinned local Audiobox
    copy through final_project/rm/audiobox_features.py; a 5 s window is one masked inference window, the official
    handling of short audio), plus the full clip;
  * MuQ-MuLan (pinned revision, as eval_std/extract.py) audio embeddings of the six windows and of the full clip, the
    caption embedding, and the cosine text similarities of every window and of the full clip.
Writes one .npz per clip (ab_win [6,4] in AXES order CE CU PC PQ, ab_full [4], muq_win [6,512], muq_full [512],
sim_win [6], sim_full) into a private cache directory.  Uses the shared laptop GPU mutex when --device cuda.
usage: python d1b_window_scores.py MANIFEST.csv CACHE_DIR [--device cpu|cuda]"""
import argparse, csv, os, sys, time
from pathlib import Path
import numpy as np

EVAL = Path(__file__).resolve().parents[2] / "local_eval_2026-12-14" / "eval_std"
sys.path.insert(0, str(EVAL))
import core      # noqa: E402
import extract   # noqa: E402
OWNER, WIN = "claude-eval", 5


def main(a):
    rows = list(csv.DictReader(open(a.manifest, newline="", encoding="utf-8")))
    out = Path(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out / f"{r['uid']}.npz").exists()]
    print(f"{len(todo)} / {len(rows)} clips to score", flush=True)
    if not todo:
        return
    log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    gpu = a.device == "cuda"
    if gpu:
        core.gpu_acquire(OWNER, "Claude D1b window scores", log)
    try:
        import torch
        import torchaudio.functional as AF
        ab, mq = extract.Audiobox(a.device), extract.Muq(a.device)
        nrm = lambda v: v / v.norm(dim=-1, keepdim=True)
        t0 = time.time()
        for i, r in enumerate(todo):
            x = core.load(core.BASE / r["path"])                     # [2, 30 * 48000]
            n = core.SR * WIN
            segs = [x[:, k * n:(k + 1) * n].mean(0) for k in range(6)]
            s_win, _, _ = ab.e.embed(segs, core.SR)
            s_full, _, _ = ab.e.embed([x.mean(0)], core.SR)
            y = AF.resample(torch.from_numpy(x.mean(0).astype(np.float32)), core.SR, 24000)
            with torch.no_grad():
                win = mq.m(wavs=y.reshape(6, 24000 * WIN).to(a.device)).float()
                full = mq.m(wavs=y[None].to(a.device)).float()[0]
                t = mq.m(texts=[r["caption"]]).float()[0]
            res = {"ab_win": s_win.numpy().astype(np.float32), "ab_full": s_full[0].numpy().astype(np.float32),
                   "muq_win": win.cpu().numpy(), "muq_full": full.cpu().numpy(),
                   "sim_win": (nrm(win) @ nrm(t)).cpu().numpy(), "sim_full": np.float32((nrm(full) @ nrm(t)).item())}
            if not all(np.isfinite(v).all() for v in res.values()) or res["ab_win"].shape != (6, 4):
                raise ValueError(f"invalid scores for {r['uid']}")
            p = out / f"{r['uid']}.npz"
            tmp = p.with_name(p.stem + ".tmp.npz")
            np.savez(tmp, **res)
            os.replace(tmp, p)
            if (i + 1) % 20 == 0:
                log(f"{i + 1}/{len(todo)} ({(time.time() - t0) / (i + 1):.2f} s/clip)")
        log(f"done {len(todo)} in {time.time() - t0:.0f} s")
    finally:
        if gpu:
            core.gpu_release(OWNER)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest")
    ap.add_argument("cache")
    ap.add_argument("--device", default="cpu")
    main(ap.parse_args())
