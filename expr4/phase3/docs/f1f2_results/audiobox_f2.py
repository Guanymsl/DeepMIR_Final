"""Audiobox table for f2_sign_flip.py (optional, descriptive): item,prompt_id,sha256,ce,cu,pc,pq for the clips that script reads.
Same reading and scoring as the frozen f3_audiobox.py.  CPU only; reads audio, writes OUT only.
python ab_f2.py CODE ROOT OUT.csv ITEM..."""
import csv
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

code, root, out, items = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
os.environ.setdefault("EXPR4_ROOT", str(root))
import soundfile as sf                                # noqa: E402
import torch                                          # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
sys.path.insert(0, str(code))
from ext import p3_reward as PR                       # noqa: E402

todo = []
for item in items:
    base = item == "P2_WS2_recover_X01b"
    f = root / "ext" / item / ("." if base else "run/evd") / "per_clip.csv"
    rows = [r for r in csv.DictReader(open(f, newline="", encoding="utf-8"))
            if int(r["steps"]) == 50 and float(r["cfg_scale"]) == 1.0 and (not base or r["model"] == "base")]
    if len(rows) != 100 or len({r["prompt_id"] for r in rows}) != 100 or any(int(r["k"]) for r in rows):
        raise SystemExit(f"{item}: not one clip for each of 100 prompts")
    todo += [(item, r) for r in sorted(rows, key=lambda r: r["prompt_id"])]
S = PR.AudioboxScorer(device="cpu", batch_windows=4)
with open(out, "x", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["item", "prompt_id", "sha256", "ce", "cu", "pc", "pq"])
    for item, r in todo:
        p = root / r["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            raise SystemExit(f"{item} {r['prompt_id']}: the audio file is not the evaluated one")
        x, sr = sf.read(p, dtype="float32", always_2d=True)
        s = S.score(torch.from_numpy(np.ascontiguousarray(x.T))[None], sr)
        w.writerow([item, r["prompt_id"], r["sha256"]] + [repr(float(s[k][0])) for k in ("ce", "cu", "pc", "pq")])
        f.flush()
print("ab_f2: done", len(todo), "clips")
