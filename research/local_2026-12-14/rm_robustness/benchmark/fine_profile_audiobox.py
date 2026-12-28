"""Fine temporal quality profile: Audiobox on 5-s windows with a 2.5-s hop (11 windows) vs the RM's per-second reward,
seed-46 panels (REAL; laptop GPU; existing audio). Pre-declared question (written before running): is the RM's
end-of-clip penalty mirrored by an independent quality model?  For each metric m (RM, PQ, CU, CE) and arm:
    drop_m = mean_clips[ m(last window 25-30 s) - m(body windows fully inside 0-24 s) ] / sd_clips[ m(body) ]
(RM per window = mean of the per-second rewards inside the window).  If the A0 RM drop (body-SD units) is much larger
than the PQ / CU / CE drops, the RM's tail penalty is not shared by Audiobox (supports the tail-bias reading behind
R0-body); if they are similar, the fade itself lowers perceived quality and R0-body removes a real signal.
Prompt bootstrap B = 10000 for drop CIs and for RM-drop minus PQ-drop.  Output has no example ids.
usage: python fine_profile_audiobox.py OUT.json MANIFEST [MANIFEST ...]"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2] / "local_eval_2026-12-14"
sys.path.insert(0, str(ROOT / "eval_std")); sys.path.insert(0, str(ROOT))
import core, extract  # noqa: E402
AX = ["CE", "CU", "PC", "PQ"]
USE = {("fact_ref_s46", "A0"): "A0", ("dm_s46_lr", "A3"): "A3", ("dm_s46_lr", "A6"): "A6", ("fact_s46", "R0A6"): "R0A6",
       ("fact_s46_job2", "R0A3"): "R0A3", ("dm_s46_pd", "PDA6"): "PDA6", ("dm_s46_lr", "DMA6"): "DMA6"}
STARTS = [i * 2.5 for i in range(11)]               # 0, 2.5, ..., 25 s; 5-s windows
BODY = [i for i, s in enumerate(STARTS) if s + 5 <= 24]  # windows fully inside 0-24 s
TAIL = len(STARTS) - 1                               # 25-30 s


def main(out, manifests):
    rows = [r for m in manifests for r in csv.DictReader(open(m, encoding="utf-8")) if (r["set"], r["arm"]) in USE]
    cdir = core.CACHE / "audiobox_win5"; cdir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (cdir / f"{r['uid']}.npy").exists()]
    if todo:
        core.gpu_acquire(extract.OWNER, "Claude fine Audiobox profile", lambda s: print(s, flush=True))
        try:
            ext = extract.Audiobox("cuda")
            for r in todo:
                x = core.load(core.BASE / r["path"]).mean(0)
                segs = [x[int(s * core.SR):int((s + 5) * core.SR)] for s in STARTS]
                W = [ext.e.embed([g], core.SR)[0][0].numpy() for g in segs]
                np.save(cdir / f"{r['uid']}.npy", np.stack(W).astype(np.float32))
        finally:
            core.gpu_release(extract.OWNER)
    S = {}
    for r in rows:
        w = np.load(cdir / f"{r['uid']}.npy")                                     # [11, 4]
        rr = np.array(json.load(open(core.BASE / r["path"].replace(".wav", ".json"), encoding="utf-8"))["r"], float)
        rm = np.array([rr[int(s):int(s) + 5].mean() for s in STARTS])
        S.setdefault(USE[(r["set"], r["arm"])], []).append(np.column_stack([w, rm]))  # [11, 5]: CE CU PC PQ RM
    M = AX + ["RM"]
    res = {"label": __doc__.splitlines()[0], "window_starts_s": STARTS, "means": {}, "drop_body_sd": {}}
    for a, L in S.items():
        X = np.stack(L)                                                          # [n, 11, 5]
        res["means"][a] = {m: X[:, :, j].mean(0).round(4).tolist() for j, m in enumerate(M)}
        body = X[:, BODY, :].mean(1); tail = X[:, TAIL, :]; sd = body.std(0, ddof=1)
        g = np.random.default_rng(int(hashlib.sha256(f"fine:{a}".encode()).hexdigest()[:12], 16))
        idx = g.integers(0, len(X), (10000, len(X)))
        d = (tail - body) / sd                                                   # per clip, body-SD units
        e = {}
        for j, m in enumerate(M):
            bs = d[idx, j].mean(1)
            e[m] = {"mean": float(d[:, j].mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        for m in ("PQ", "CU", "CE"):
            j = M.index(m); dd = d[:, 4] - d[:, j]; bs = dd[idx].mean(1)
            e[f"RM_minus_{m}"] = {"mean": float(dd.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        res["drop_body_sd"][a] = e
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for a, e in res["drop_body_sd"].items():
        f = lambda k: f"{e[k]['mean']:+.2f}[{e[k]['ci95'][0]:+.2f},{e[k]['ci95'][1]:+.2f}]"
        print(f"{a:5s} tail drop (body-SD): RM {f('RM')} PQ {f('PQ')} CU {f('CU')} CE {f('CE')} | RM-PQ {f('RM_minus_PQ')}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
