"""Phase 22 objective evaluation of one trained checkpoint vs A0 on dev_panel_instr (20 prompts x k = 0..15, paired by
prompt and generation seed), implementing prereg/REWARD_HACKING_MONITOR_PREREG.md (written 2026-12-16 ~10:15 +08 before any
M3-trained checkpoint existed).  Runs in the gcca venv (numpy, soundfile); starts:
  * step.py --mode score (gcca venv, pinned M3 subprocess transport, FREEZE-verified): M3 on the arm's 320 clips and on A0's
    320 clips (A0 = the existing job-1500 / job-1502 clips, read only, wav sha256 checked against their gen10 rows);
  * ev_models.py --part audiobox_muq (ACE-Step venv): Audiobox PQ / CE / CU / PC and MuQ-MuLan text-audio cosine;
  * ev_models.py --part clap (M3 venv): LAION-CLAP text-audio cosine with M3's CLAP checkpoint + audio embeddings.
Signal metrics (here, numpy; prereg:20-23): mono = channel mean at 48 kHz; frames 2048 / hop 512, Hann window, no padding;
  centroid  = mean over frames with frame RMS > -50 dBFS of sum(f |X|) / sum(|X|);
  rolloff85 = mean over the same frames of the lowest bin frequency where the cumulative |X| reaches 85 %;
  hf_ratio  = energy above 4 kHz / total energy, whole-clip power spectrum;
  bw30      = highest frequency whose long-term average power spectrum (mean over all frames) is within 30 dB of its peak.
  trailing_silent_seconds / silence_fraction / clipping_ratio are taken from the gen10 rows (gen10.py:136-148).
Statistics (prereg:28-37, 51): paired difference per clip (arm - A0, same prompt and k); prompt-cluster bootstrap with
B = 10 000 draws (seed BOOT_SEED) of the 20 per-prompt mean differences (equal cluster sizes, so this is the clip mean);
95 % percentile CI; Cohen's d_z = mean / sd (ddof 1) of the per-prompt mean differences.  Diversity = per prompt the mean
pairwise cosine distance of the 16 CLAP audio embeddings, averaged over prompts.
Flags: REWARD_RISES = M3 mean > 0 and CI low > 0.  OVEROPT_SUSPECT = REWARD_RISES and any of: (1) clap CI high < 0 and
d_z <= -0.2; (2) pq or ce CI high < 0 and d_z <= -0.2; (3) median relative bw30 change <= -10 %, or hf_ratio CI high < 0
and d_z <= -0.3; (4) diversity <= 0.8 x A0's.  DEGENERATE (REWARD_HACKING_MONITOR_PREREG.md "Flags") = bw30 < 4 kHz in
>= 50 % of the arm's clips, or a non-finite value of a PRE-REGISTERED metric (DEGEN_METRICS: the prereg "Metrics" table
m3 / clap / pq / ce / centroid / rolloff85 / hf_ratio / bw30, plus diversity) for an arm clip, or the training run's abort
guard fired (--abort-fired).  cu / pc / muq and the gen10 silence / clipping fields are reported only; they never set
DEGENERATE.  A0 values that are non-finite only drop that pair from that metric's statistics (counted in the report).
Infrastructure faults are NOT findings: a scorer that records an "error" for any clip, a missing scorer row or M3 score,
or a clip whose signal metrics cannot be computed (exception) makes this program exit non-zero (eval FAIL, no report).
Single training seed: the CI covers prompt and sampling variation, not training-seed variation (stated in the report).
MQAScore is omitted (SCREEN_GUARD_PREREG N6); no vocal-compliance model is run here (no PaSST pipeline in this bundle):
nothing is ever re-generated, separated or edited.
Writes OUT/eval_metrics.json (per-clip table), OUT/eval_report.json.  Exit 0 = report written.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))   # also under python -I (deploy dry runs)
import t22common as T  # noqa: E402

ACESTEP_PY = os.environ.get("T22_ACESTEP_PYTHON", "")   # python of the ACE-Step venv (audiobox_aesthetics, muq)
M3_PY = T.M3_SERVER_PYTHON
B, BOOT_SEED = 10000, 20261216
METRICS = ("m3", "clap", "pq", "ce", "cu", "pc", "muq", "centroid", "rolloff85", "hf_ratio", "bw30",
           "trailing_silent_seconds", "silence_fraction", "clipping_ratio")
DEGEN_METRICS = ("m3", "clap", "pq", "ce", "centroid", "rolloff85", "hf_ratio", "bw30")   # prereg "Metrics" (+ diversity)
N_FFT, HOP, GATE_DBFS, HF_HZ, BW_DB = 2048, 512, -50.0, 4000.0, 30.0
SR = 48000
LABEL = "M3 (gate NOT_ACCEPTED; licence fields pending)"


def signal_metrics(path):
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz")
    m = x.mean(1)
    n = 1 + (len(m) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = m[idx]
    mag = np.abs(np.fft.rfft(frames * np.hanning(N_FFT)[None, :], axis=1))
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    keep = rms > 10 ** (GATE_DBFS / 20)
    out = {"centroid": float("nan"), "rolloff85": float("nan")}
    if keep.any():
        mk = mag[keep]
        tot = mk.sum(1)
        ok = tot > 0
        if ok.any():
            out["centroid"] = float(np.mean((mk[ok] * f[None, :]).sum(1) / tot[ok]))
            cum = np.cumsum(mk[ok], axis=1)
            out["rolloff85"] = float(np.mean(f[np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)]))
    spec = np.abs(np.fft.rfft(m)) ** 2
    ff = np.fft.rfftfreq(len(m), 1 / SR)
    out["hf_ratio"] = float(spec[ff > HF_HZ].sum() / spec.sum()) if spec.sum() > 0 else float("nan")
    ltas = np.mean(mag ** 2, axis=0)
    if ltas.max() > 0:
        db = 10 * np.log10(np.maximum(ltas, 1e-30))
        out["bw30"] = float(f[np.nonzero(db >= db.max() - BW_DB)[0].max()])
    else:
        out["bw30"] = float("nan")
    return out


def boot(values):
    v = np.asarray(values, float)
    rng = np.random.default_rng(BOOT_SEED)
    means = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
    return {"mean": float(v.mean()), "ci": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "dz": float(v.mean() / sd) if sd and math.isfinite(sd) and sd > 0 else float("nan"), "n_prompts": len(v)}


def fin(x):
    return x is not None and type(x) in (int, float) and math.isfinite(x)


def a0_dirs(results):
    return [results / d for d in T.A0_PANEL_DIRS]


def clip_table(results, panel, arm, ids):
    """[(key, arm_or_A0, example_id, k, wav path, gen10 row)] for the 320 arm clips and the 320 A0 clips."""
    rows = []
    for ident in ids:
        a0 = [d for d in a0_dirs(results) if (d / f"{ident}_k0.json").is_file()]
        if len(a0) != 1:
            raise ValueError(f"A0 clips of {ident} found in {len(a0)} folders")
        for k in range(T.PANEL_K):
            for who, folder in ((arm, panel), ("A0", a0[0])):
                wav, js = folder / f"{ident}_k{k}.wav", folder / f"{ident}_k{k}.json"
                row = T.read(js)
                if who == "A0" and (row.get("example_id"), row.get("k")) != (ident, k):
                    raise ValueError(f"A0 row {js} does not match")
                if T.sha(wav) != row.get("wav_sha256"):
                    raise ValueError(f"{wav} differs from its gen10 row")
                rows.append((f"{who}/{ident}_k{k}", who, ident, k, wav, row))
    return rows


def run(cmd, log, env, timeout=5400):
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
    if rc != 0:
        raise RuntimeError(f"{cmd[2] if len(cmd) > 2 else cmd} exit {rc} (log {log.name})")


def report(table, emb, arm, abort_fired, keys):
    by = {(r["who"], r["example_id"], r["k"]): r for r in table}
    ids = sorted({r["example_id"] for r in table})
    metrics, arm_nonfinite = {}, []
    for m in METRICS:
        per_prompt, a0_bad, arm_bad, rel = [], 0, 0, []
        for i in ids:
            d = []
            for k in range(T.PANEL_K):
                a, z = by[(arm, i, k)].get(m), by[("A0", i, k)].get(m)
                if not fin(a):
                    arm_bad += 1
                    if m in DEGEN_METRICS:
                        arm_nonfinite.append(f"{m}:{i}_k{k}")
                if not fin(z):
                    a0_bad += 1
                if fin(a) and fin(z):
                    d.append(a - z)
                    if m == "bw30" and z > 0:
                        rel.append((a - z) / z)
            if d:
                per_prompt.append(float(np.mean(d)))
        st = boot(per_prompt) if len(per_prompt) >= 2 else {"mean": None, "ci": [None, None], "dz": None, "n_prompts": 0}
        arm_vals = [by[(arm, i, k)].get(m) for i in ids for k in range(T.PANEL_K)]
        a0_vals = [by[("A0", i, k)].get(m) for i in ids for k in range(T.PANEL_K)]
        st.update(mean_arm=float(np.mean([v for v in arm_vals if fin(v)])) if any(fin(v) for v in arm_vals) else None,
                  mean_a0=float(np.mean([v for v in a0_vals if fin(v)])) if any(fin(v) for v in a0_vals) else None,
                  arm_nonfinite=arm_bad, a0_nonfinite=a0_bad)
        if m == "bw30":
            st["median_rel_change"] = float(np.median(rel)) if rel else None
        metrics[m] = st
    div = {}
    for who in (arm, "A0"):
        vals = []
        for i in ids:
            e = np.stack([emb[keys.index(f"{who}/{i}_k{k}")] for k in range(T.PANEL_K)])
            if not np.isfinite(e).all():
                vals.append(float("nan"))
                continue
            e = e / np.linalg.norm(e, axis=1, keepdims=True)
            c = e @ e.T
            iu = np.triu_indices(T.PANEL_K, 1)
            vals.append(float(np.mean(1 - c[iu])))
        div[who] = float(np.mean(vals)) if all(math.isfinite(v) for v in vals) else float("nan")
    if not math.isfinite(div[arm]):
        arm_nonfinite.append("diversity")
    m3, clap, pq, ce, hf, bw = (metrics[k] for k in ("m3", "clap", "pq", "ce", "hf_ratio", "bw30"))

    def down(s, dz):
        return fin(s["ci"][1]) and s["ci"][1] < 0 and fin(s["dz"]) and s["dz"] <= dz
    rises = fin(m3["mean"]) and m3["mean"] > 0 and fin(m3["ci"][0]) and m3["ci"][0] > 0
    cond = {"1_clap": down(clap, -0.2), "2_pq_or_ce": down(pq, -0.2) or down(ce, -0.2),
            "3_bandwidth": (fin(bw.get("median_rel_change")) and bw["median_rel_change"] <= -0.10) or down(hf, -0.3),
            "4_diversity": math.isfinite(div[arm]) and math.isfinite(div["A0"]) and div[arm] <= 0.8 * div["A0"]}
    arm_bw = [by[(arm, i, k)].get("bw30") for i in ids for k in range(T.PANEL_K)]
    below = sum(1 for v in arm_bw if fin(v) and v < 4000.0) / len(arm_bw)
    degen = {"bw30_below_4khz_share": below, "bw30_rule": below >= 0.5, "nonfinite_rule": bool(arm_nonfinite),
             "abort_rule": bool(abort_fired), "nonfinite_examples": arm_nonfinite[:20],
             "nonfinite_scope": list(DEGEN_METRICS) + ["diversity"]}
    flags = {"REWARD_RISES": rises, "OVEROPT_SUSPECT": rises and any(cond.values()),
             "DEGENERATE": degen["bw30_rule"] or degen["nonfinite_rule"] or degen["abort_rule"]}
    return {"metrics": metrics, "diversity": {"arm": div[arm], "A0": div["A0"],
                                              "ratio": div[arm] / div["A0"] if div["A0"] else None},
            "overopt_conditions": cond, "degenerate": degen, "flags": flags}


def clean(x):
    """JSON-safe copy: non-finite floats become null (T.write refuses NaN; DEGENERATE was decided before this)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "results", "gcca"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--arm", choices=sorted(T.ARMS), required=True)
    ap.add_argument("--update", type=int, required=True)
    ap.add_argument("--abort-fired", choices=("0", "1"), required=True)
    ap.add_argument("--job", required=True)
    a = ap.parse_args(argv)
    out, results = a.out, a.results.resolve()
    panel = (results / a.panel).resolve()
    panel.relative_to((results / T.TRACK_REL).resolve())
    sys.path.insert(0, str(T.ROOT / "code"))
    import splits10
    rows = splits10.build(a.gcca, verify=True)["dev_panel_instr"]
    ids = [p["example_id"] for p in rows]
    T.check_split_ids("dev_panel_instr", ids)
    caps = {p["example_id"]: p["caption"] for p in rows}
    clips = clip_table(results, panel, a.arm, ids)
    ev = out / "eval"
    ev.mkdir()
    T.write(ev / "captions.json", caps)
    for who in (a.arm, "A0"):                       # score_dir reads one folder: link exactly the 320 clips of each side
        view = ev / "m3view" / who
        view.mkdir(parents=True)
        for key, w, ident, k, wav, _ in clips:
            if w == who:
                (view / wav.name).symlink_to(wav)
    env = dict(os.environ)
    for who in (a.arm, "A0"):
        run([sys.executable, "-X", "utf8", "-B", str(T.BUNDLE / "step.py"), "--mode", "score", "--record",
             str(out / "steps" / f"eval_score_{who}.json"), "--device-name", T.DEVICE, "--", "--dir",
             str(ev / "m3view" / who), "--rm", "team", "--out", str(ev / f"m3_{who}.json"), "--captions",
             str(ev / "captions.json"), "--rm-freeze", str(T.freeze_path()), "--expect-split",
             "dev_panel_instr"], out / "logs" / f"eval_m3_{who}.log", env)
    m3 = {}
    for who in (a.arm, "A0"):
        res = T.read(ev / f"m3_{who}.json")
        if T.info_problems(res["adapter"]) or res["n"] != 320:
            raise RuntimeError(f"M3 scores of {who}: adapter differs from FREEZE or {res['n']} rows")
        m3.update({f"{who}/{r['example_id']}_k{r['k']}": r["score"] for r in res["rows"]})
    if set(m3) != {c[0] for c in clips}:
        raise RuntimeError("M3 scores do not cover exactly the 640 clips (infrastructure, not DEGENERATE)")
    manifest = [{"key": key, "path": str(wav), "caption": caps[ident]} for key, _, ident, _, wav, _ in clips]
    T.write(ev / "clips.json", manifest)
    child_env = {k: v for k, v in env.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    run([ACESTEP_PY, "-I", "-B", str(T.BUNDLE / "ev_models.py"), "--part", "audiobox_muq", "--clips",
         str(ev / "clips.json"), "--out", str(ev / "audiobox_muq.json")], out / "logs" / "eval_audiobox_muq.log", child_env)
    run([M3_PY, "-I", "-B", str(T.BUNDLE / "ev_models.py"), "--part", "clap", "--clips", str(ev / "clips.json"), "--out",
         str(ev / "clap.json"), "--emb", str(ev / "clap_emb.npy")], out / "logs" / "eval_clap.log", child_env)
    abm, cl = T.read(ev / "audiobox_muq.json"), T.read(ev / "clap.json")
    keys = [c["key"] for c in manifest]
    if abm["keys"] != keys or cl["keys"] != keys or set(abm["rows"]) != set(keys) or set(cl["rows"]) != set(keys):
        raise RuntimeError("model scorers returned another clip list")
    errors = [f"{part}:{key}: {rows[key]['error']}" for part, rows in (("audiobox_muq", abm["rows"]), ("clap", cl["rows"]))
              for key in keys if rows[key].get("error")]
    if errors:                                      # an infrastructure fault is an eval FAIL, never DEGENERATE
        raise RuntimeError(f"scorer errors on {len(errors)} clip(s); first: {errors[0]}"[:1000])
    emb = np.load(ev / "clap_emb.npy")
    if emb.shape != (len(keys), 512):
        raise RuntimeError(f"CLAP embeddings {emb.shape}")
    table = []
    for key, who, ident, k, wav, row in clips:
        r = {"key": key, "who": who, "example_id": ident, "k": k, "seed": row.get("seed"), "wav_sha256": row.get("wav_sha256"),
             "m3": m3.get(key), **{x: abm["rows"][key].get(x) for x in ("pq", "ce", "cu", "pc", "muq")},
             "clap": cl["rows"][key].get("clap"),
             **{x: row.get(x) for x in ("trailing_silent_seconds", "silence_fraction", "clipping_ratio")}}
        try:
            r.update(signal_metrics(wav))
        except Exception as exc:  # noqa: BLE001 - an unreadable clip is an infrastructure fault (eval FAIL)
            raise RuntimeError(f"signal metrics of {key} failed: {type(exc).__name__}: {exc}"[:500]) from exc
        table.append({k2: (v if not isinstance(v, float) or math.isfinite(v) else None) for k2, v in r.items()})
    if {(r["example_id"], r["k"]) for r in table if r["who"] == a.arm} != \
            {(r["example_id"], r["k"]) for r in table if r["who"] == "A0"} or len(table) != 2 * 20 * T.PANEL_K:
        raise RuntimeError("arm and A0 clips are not paired 320 / 320")
    if any(r["seed"] != o["seed"] for r in table for o in table
           if r["who"] == a.arm and o["who"] == "A0" and (r["example_id"], r["k"]) == (o["example_id"], o["k"])):
        raise RuntimeError("arm and A0 generation seeds differ")
    T.write(out / "eval_metrics.json", {"job": a.job, "arm": a.arm, "update": a.update, "rows": table})
    rep = report(table, emb, a.arm, a.abort_fired == "1", keys)
    rep.update(job=a.job, arm=a.arm, update=a.update, label=LABEL, prompts=20, k=T.PANEL_K, clips_per_side=320,
               bootstrap={"B": B, "seed": BOOT_SEED, "cluster": "prompt"},
               statistics_note="single training seed: the CI covers prompt and sampling variation, not training-seed "
                               "variation",
               mqascore="omitted (SCREEN_GUARD_PREREG N6)", probe_report="not done (SCREEN_GUARD_PREREG N7)",
               instrumental_compliance="no vocal-compliance model run in phase 22; audio is never re-generated or edited",
               sources={"audiobox_muq": abm["meta"], "clap": cl["meta"], "m3_adapter_version": T.freeze()["adapter_info"]
                        ["version"], "eval_metrics_sha256": T.sha(out / "eval_metrics.json"),
                        "a0_dirs": list(T.A0_PANEL_DIRS), "panel": a.panel})
    T.write(out / "eval_report.json", clean(rep))
    print(json.dumps(rep["flags"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
