"""The four Audiobox axes for every clip of the F3 evaluation item.  CPU only; reads audio, writes OUT only; an interrupted run continues.
python f3_audiobox.py --root ROOT --code CODE_DIR --item ITEM --out AB.csv [--threads 2]      (about 1000 clips)
The scorer of CODE_DIR needs two environment variables: EXPR4_AUDIOBOX_PYLIB (its python packages) and EXPR4_AUDIOBOX_SNAPSHOT (its weights)."""
import argparse, csv, hashlib, os, sys
from pathlib import Path
import numpy as np
COLS = ["arm", "prompt_id", "sha256", "ce", "cu", "pc", "pq"]


def main():
    ap = argparse.ArgumentParser()
    for k in ("root", "code", "item", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    os.environ.setdefault("EXPR4_ROOT", a.root)
    import soundfile as sf, torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.code)
    from ext import p3_reward as PR
    todo = [(p.parent.name, r) for p in sorted((Path(a.root) / "ext" / a.item / "evd").glob("*/manifest.csv")) for r in csv.DictReader(open(p, newline="", encoding="utf-8"))]
    out, done = Path(a.out), set()
    if out.is_file():
        done = {(r["arm"], r["prompt_id"]) for r in csv.DictReader(open(out, newline="", encoding="utf-8"))}
    else:
        with open(out, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, COLS).writeheader()
    S = PR.AudioboxScorer(device="cpu", batch_windows=4)
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS)
        for arm, r in todo:
            if (arm, r["prompt_id"]) in done:
                continue
            p = Path(a.root) / r["path"]
            if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
                raise SystemExit(f"{arm} {r['prompt_id']}: the audio file is not the one in the manifest")
            x, sr = sf.read(p, dtype="float32", always_2d=True)
            s = S.score(torch.from_numpy(np.ascontiguousarray(x.T))[None], sr)
            w.writerow({"arm": arm, "prompt_id": r["prompt_id"], "sha256": r["sha256"], **{k: repr(float(s[k][0])) for k in ("ce", "cu", "pc", "pq")}})
            f.flush()
    print("f3_audiobox: done,", len(todo), "clips")


if __name__ == "__main__":
    main()
