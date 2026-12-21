"""TeamRM adapter revision 2: identity and length proofs in the M3 env (cluster GPU, scoring only).
Private outputs -> results_private/m3/v2/.

 P1 identity  The 320 pool clips (all exactly 10.0 s, 48 kHz stereo). Revision 1 = rm/reward_adapter_v1_backup.py.txt
              (sha256 must equal the gate_v1 evaluator hash 73837a85...), revision 2 = rm/reward_adapter.py; both
              wrap the same official objects (score.scorer is lru-cached). Each 8-clip chunk is scored by
              r1 at batch 1 and 8 and by r2 at batch 1 and 8.
              Checks: r2(b1) == r1(b1) bitwise (the 10.0-s path is unchanged); r2(b8) == r2(b1) bitwise (batch
              invariance); r1(b8) vs m3_pool_scores.csv (recorded S2, 8 decimals); r1(b8) - r1(b1) (the rev-1 batch
              effect that failed compat10); r2 vs the csv.
 P2 lengths   4 pool clips cut / tiled to 9.9, 10.1, 30 and 35 s: r2 on the array vs the OFFICIAL score.score_audio()
              on a float32 WAV holding the same samples, both inside the adapter's deterministic scope (TF32 off;
              the official default leaves cuDNN TF32 on, see S1). Expected: bitwise equal. r1 refusals recorded.
              Optional CPU cross-check on one clip (9.9 s and 35 s): official CPU vs r2 CPU.
usage: ROBUST_RM_REPO=... python m3_v2_proofs.py [--skip-cpu]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import time
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
S10 = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(S10 / "rm"))
import m3_run  # noqa: E402  (pool(), read(): official reader, first 30 s, no padding)
import reward_adapter as ra  # noqa: E402

OUT = S10 / "results_private/m3/v2"
V1_FILE = S10 / "rm/reward_adapter_v1_backup.py.txt"
V1_SHA = "73837a8563b61905c64399ef5c69f89503ee4b10374289310da669cf0ab2cf42"
SR = 48000


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def load_v1():
    got = hashlib.sha256(V1_FILE.read_bytes()).hexdigest()
    if got != V1_SHA:
        raise SystemExit(f"revision-1 backup sha256 {got} != gate_v1 evaluator hash {V1_SHA}")
    loader = SourceFileLoader("reward_adapter_r1", str(V1_FILE))
    spec = importlib.util.spec_from_loader("reward_adapter_r1", loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reward_adapter_r1"] = mod             # dataclasses need the module registered
    loader.exec_module(mod)
    return mod


def maxabs(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cpu", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    repo = Path(os.environ["ROBUST_RM_REPO"])
    sys.path.insert(0, str(repo))
    import score as official
    r1mod = load_v1()
    r1 = r1mod.TeamRM(device="cuda", repo=repo)
    r2 = ra.TeamRM(device="cuda", repo=repo)
    assert r1.store is r2.store and r1.model is r2.model, "both revisions must wrap the same official objects"
    log("adapters ready", r1.info()["version"], "|", r2.info()["version"], "microbatch", r2.microbatch)
    P = m3_run.pool()
    rec = {k: [] for k in ("r1_b1", "r1_b8", "r2_b1", "r2_b8")}
    for i in range(0, len(P), 8):
        chunk = P[i:i + 8]
        waves = [m3_run.read(r["path"])[0] for r in chunk]
        assert all(w.shape == (480000, 2) and w.dtype == np.float32 for w in waves)
        X = np.stack([w.T for w in waves])
        pr = [r["prompt"] for r in chunk]
        rec["r1_b1"] += [float(r1.score(X[j:j + 1], SR, pr[j:j + 1])[0]) for j in range(len(X))]
        rec["r1_b8"] += r1.score(X, SR, pr).tolist()
        rec["r2_b1"] += [float(r2.score(X[j:j + 1], SR, pr[j:j + 1])[0]) for j in range(len(X))]
        rec["r2_b8"] += r2.score(X, SR, pr).tolist()
    R = {k: np.array(v) for k, v in rec.items()}
    csv_rows = list(csv.DictReader(open(S10 / "results_private/m3/m3_pool_scores.csv", encoding="utf-8")))
    assert [(r["example_id"], int(r["k"])) for r in csv_rows] == [(p["eid"], p["k"]) for p in P], "pool order"
    rec_csv = np.array([float(r["m3_reward"]) for r in csv_rows])
    with open(OUT / "pool_scores_r1_r2_m3env.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["example_id", "k", "r1_b1", "r1_b8", "r2_b1", "r2_b8"])
        for j, p in enumerate(P):
            w.writerow([p["eid"], p["k"]] + [repr(float(R[k][j])) for k in ("r1_b1", "r1_b8", "r2_b1", "r2_b8")])
    p1 = {"n_clips": len(P), "all_exactly_10s_48k_stereo": True,
          "r1_file_sha256": V1_SHA, "r2_file_sha256": hashlib.sha256(Path(ra.__file__).read_bytes()).hexdigest(),
          "r2_b1_equals_r1_b1_bitwise": bool(np.array_equal(R["r2_b1"], R["r1_b1"])),
          "r2_b8_equals_r2_b1_bitwise": bool(np.array_equal(R["r2_b8"], R["r2_b1"])),
          "r2_b8_equals_r1_b1_bitwise": bool(np.array_equal(R["r2_b8"], R["r1_b1"])),
          "n_r2_b1_ne_r1_b1": int(np.sum(R["r2_b1"] != R["r1_b1"])),
          "r1_b8_vs_recorded_csv_max_abs": maxabs(R["r1_b8"], rec_csv),
          "r1_b8_reproduces_csv_to_8_decimals": bool(maxabs(R["r1_b8"], rec_csv) <= 5.1e-9),
          "r1_b8_minus_r1_b1_max_abs (rev-1 batch effect)": maxabs(R["r1_b8"], R["r1_b1"]),
          "r1_b8_equals_r1_b1_bitwise": bool(np.array_equal(R["r1_b8"], R["r1_b1"])),
          "r2_vs_recorded_csv_max_abs": maxabs(R["r2_b8"], rec_csv),
          "r2_mean_sd": [float(R["r2_b8"].mean()), float(R["r2_b8"].std(ddof=1))],
          "scores_file": "pool_scores_r1_r2_m3env.csv (repr floats, exact)",
          "gpu": __import__("torch").cuda.get_device_name(0)}
    (OUT / "P1_identity.json").write_text(json.dumps(p1, indent=1), encoding="utf-8")
    log("P1", json.dumps(p1))

    sel = [r for r in P if r["k"] == 0][:4]
    p2 = {"clips": len(sel), "variants": {}, "note": "official = score.score_audio(float32 WAV) inside "
          "ra.deterministic_scope(0) (adapter flags: TF32 off, deterministic algorithms)"}
    with tempfile.TemporaryDirectory() as td:
        for ci, r in enumerate(sel):
            w, sr = m3_run.read(r["path"])
            x = w.T                                                   # [2, 480000]
            for name, secs in (("9.9s", 9.9), ("10.1s", 10.1), ("30s_tiled", 30.0), ("35s_tiled", 35.0)):
                n = int(round(secs * SR))
                xv = np.ascontiguousarray(np.tile(x, (1, 4))[:, :n])
                path = Path(td) / f"c{ci}_{name}.wav"
                sf.write(path, xv.T, SR, subtype="FLOAT")
                s2 = float(r2.score(xv[None], SR, [r["prompt"]])[0])
                rep = dict(r2.last_reports[0])
                with ra.deterministic_scope(0):
                    so = float(official.score_audio(path, prompt=r["prompt"], device="cuda"))
                try:
                    r1.score(xv[None], SR, [r["prompt"]])
                    r1_res = "accepted"
                except ValueError as e:
                    r1_res = f"refused: {str(e)[:80]}"
                v = p2["variants"].setdefault(name, {"r2_equals_official_bitwise": [], "max_abs": [], "r1": [],
                                                     "r2_report": []})
                v["r2_equals_official_bitwise"].append(s2 == so)
                v["max_abs"].append(abs(s2 - so))
                v["r1"].append(r1_res)
                v["r2_report"].append({k: rep[k] for k in ("input_samples", "padded_samples", "cropped_samples")})
        p2["all_bitwise_equal"] = all(all(v["r2_equals_official_bitwise"]) for v in p2["variants"].values())
        if not a.skip_cpu:
            r2c = ra.TeamRM(device="cpu", repo=repo)
            r = sel[0]
            w, _ = m3_run.read(r["path"])
            cpu = {}
            for name, secs in (("9.9s", 9.9), ("35s_tiled", 35.0)):
                xv = np.ascontiguousarray(np.tile(w.T, (1, 4))[:, :int(round(secs * SR))])
                path = Path(td) / f"cpu_{name}.wav"
                sf.write(path, xv.T, SR, subtype="FLOAT")
                s2 = float(r2c.score(xv[None], SR, [r["prompt"]])[0])
                with ra.deterministic_scope(0):
                    so = float(official.score_audio(path, prompt=r["prompt"], device="cpu"))
                cpu[name] = {"r2_cpu": s2, "official_cpu": so, "abs_diff": abs(s2 - so), "bitwise": s2 == so}
            p2["cpu_cross_check"] = cpu
    (OUT / "P2_lengths.json").write_text(json.dumps(p2, indent=1), encoding="utf-8")
    log("P2 all_bitwise_equal", p2["all_bitwise_equal"], json.dumps(p2.get("cpu_cross_check")))
    log("PROOFS DONE")


if __name__ == "__main__":
    main()
