"""Audiobox Aesthetics CE/CU/PC/PQ per clip, same definition as local eval_std/extract.py Audiobox:
mono = mean of the two channels (48 kHz float32), AudioboxEmbedder (final_project/rm/audiobox_features.py, vendored)
-> torchaudio 48->16 kHz, official make_inference_batch 10 s windows / 10 s hop, length-weighted window average,
batch_windows = 4; weights: facebook/audiobox-aesthetics safetensors, sha256 checked against the local pinned copy.
Package code: vendored audiobox_aesthetics 0.0.4 (copy of the local vendor dir) under ~/claude_eval/pylib.

  python audiobox.py --set SETNAME [--threads 2]
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402


def snapshot():
    snaps = [d for d in C.AUDIOBOX_SNAP.iterdir() if (d / "model.safetensors").exists()]
    if len(snaps) != 1:
        raise RuntimeError(f"expected one audiobox snapshot, found {len(snaps)}")
    return snaps[0]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class Audiobox:
    def __init__(self):
        sys.path[:0] = [str(C.PYLIB), str(C.PYLIB / "vendor_rm")]
        try:
            import rich  # noqa: F401
        except ImportError:   # same shim as local: the vendored utils.py imports tqdm.rich for a progress bar only
            import types
            import tqdm.std
            sys.modules["tqdm.rich"] = types.SimpleNamespace(tqdm=tqdm.std.tqdm)
        import audiobox_features as ab
        snap = snapshot()
        if sha256(snap / "model.safetensors") != C.AUDIOBOX_SHA:
            raise RuntimeError("audiobox weights sha256 differs from the pinned local copy")
        ab.AB_ID = str(snap)
        self.e = ab.AudioboxEmbedder(device="cpu", batch_windows=4)

    def run(self, x):
        s, _, _ = self.e.embed([x.mean(0)], C.SR)
        return [float(v) for v in s[0].numpy().astype(np.float32)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    C.set_threads(min(a.threads, 8))
    log = C.log_to("audiobox.log")
    d = C.H / "outputs" / a.set
    ok, why = C.set_ready(d)
    if not ok:
        log(f"{a.set}: not ready ({why})")
        sys.exit(2)
    items = C.clips(d)
    todo = [(arm, w, sc) for arm, w, sc in items if not C.emb_path(a.set, arm, w.stem, "audiobox.json").exists()]
    log(f"{a.set} audiobox: {len(todo)}/{len(items)} to do (python {sys.version.split()[0]})")
    if not todo:
        return
    import torch
    ext, t0 = Audiobox(), time.time()
    for i, (arm, w, sc) in enumerate(todo):
        if not C.disk_ok():
            log("free disk below limit; stopping")
            sys.exit(3)
        C.write_json(C.emb_path(a.set, arm, w.stem, "audiobox.json"),
                     {"scores_CE_CU_PC_PQ": ext.run(C.load(w)), "example_id": sc["example_id"],
                      "generation_seed": sc["generation_seed"], "torch": torch.__version__})
        if (i + 1) % 12 == 0:
            log(f"{a.set} audiobox: {i + 1}/{len(todo)} ({(time.time() - t0) / (i + 1):.1f} s/clip)")
    log(f"{a.set} audiobox: done {len(todo)} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
