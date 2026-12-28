"""Audiobox aesthetics per 10-s window (0-10, 10-20, 20-30 s) for the seed-46 panels (REAL; laptop GPU; existing audio).
Question: where in the clip is the A6 quality loss, and do R0-body / DMA6 / PDA6 recover it in every window?
Same pinned Audiobox model and loader as eval_std/extract.py; each window is scored on its own (the official clip score
is the mean over these windows, checked against the cached clip score). Pairs on (example_id, generation_seed);
prompt bootstrap B = 10000. Per-uid window scores are cached privately (EVAL_CACHE/audiobox_win); the output JSON has
no example ids.  usage: python windowed_audiobox.py OUT.json MANIFEST [MANIFEST ...]"""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2] / "local_eval_2026-12-14"
sys.path.insert(0, str(ROOT / "eval_std")); sys.path.insert(0, str(ROOT))
import core, extract  # noqa: E402
AX = ["CE", "CU", "PC", "PQ"]
USE = {("fact_ref_s46", "A0"): "A0", ("dm_s46_lr", "A3"): "A3", ("dm_s46_lr", "A6"): "A6", ("fact_s46", "R0A6"): "R0A6",
       ("fact_s46", "R0A3"): "R0A3", ("dm_s46_pd", "PDA6"): "PDA6", ("dm_s46_lr", "DMA6"): "DMA6"}


def main(out, manifests):
    rows = [r for m in manifests for r in csv.DictReader(open(m, encoding="utf-8")) if (r["set"], r["arm"]) in USE]
    cdir = core.CACHE / "audiobox_win"; cdir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (cdir / f"{r['uid']}.npy").exists()]
    if todo:
        log = lambda s: print(s, flush=True)
        core.gpu_acquire(extract.OWNER, "Claude windowed Audiobox", log)
        try:
            ext = extract.Audiobox("cuda")
            for r in todo:
                x = core.load(core.BASE / r["path"]).mean(0)
                W = []
                for w in range(3):
                    seg = x[w * 10 * core.SR:(w + 1) * 10 * core.SR]
                    s, _, _ = ext.e.embed([seg], core.SR)
                    W.append(s[0].numpy())
                np.save(cdir / f"{r['uid']}.npy", np.stack(W).astype(np.float32))
        finally:
            core.gpu_release(extract.OWNER)
    S, chk = {}, []
    for r in rows:
        w = np.load(cdir / f"{r['uid']}.npy")                       # [3 windows, 4 axes]
        S.setdefault(USE[(r["set"], r["arm"])], {})[(r["example_id"], r["generation_seed"])] = w
        full = np.load(core.CACHE / "audiobox" / f"{r['uid']}.npz")["scores"]
        chk.append(float(np.abs(w.mean(0) - full).max()))
    res = {"label": __doc__.splitlines()[0], "max_abs(window mean - cached clip score)": max(chk),
           "means": {a: {ax: [float(np.mean([v[w, i] for v in d.values()])) for w in range(3)] for i, ax in enumerate(AX)}
                     for a, d in S.items()}, "contrasts": {}}
    for x, y in [(a, "A0") for a in ("A3", "A6", "R0A3", "R0A6", "PDA6", "DMA6")] + [("A6", "A3"), ("R0A6", "A6"), ("R0A6", "A3")]:
        ks = sorted(set(S[x]) & set(S[y]))
        g = np.random.default_rng(int(hashlib.sha256(f"win:{x}-{y}".encode()).hexdigest()[:12], 16))
        idx = g.integers(0, len(ks), (10000, len(ks)))
        e = {"n": len(ks)}
        for i, ax in enumerate(AX):
            e[ax] = []
            for w in range(3):
                d = np.array([S[x][k][w, i] - S[y][k][w, i] for k in ks]); bs = d[idx].mean(1)
                e[ax].append({"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]})
        res["contrasts"][f"{x} - {y}"] = e
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("window-mean vs clip score max |diff|:", round(max(chk), 5))
    for k, e in res["contrasts"].items():
        print(f"{k:12s} PQ by window:", [f"{c['mean']:+.2f}[{c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}]" for c in e["PQ"]],
              "CU:", [f"{c['mean']:+.2f}" for c in e["CU"]])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
