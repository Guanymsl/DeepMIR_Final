"""Instrumental compliance check for generated 10-s clips (vocal detection), with thresholds fixed BEFORE scoring.

Two independent automatic detectors (no source separation: the Demucs weights are not on this machine and are not
downloaded):
  D1 PaSST AudioSet tagger (the av-benchmark PaSST already used for KL-PaSST; whole 10-s clip):
       s_voice = max sigmoid over the voice classes VOICE_IDX (speech, singing, choir, chant, rap, humming, a capella,
       vocal music, beatboxing, shouting, whispering, laughter, speech babble).
  D2 CLAP zero-shot (laion/clap-htsat-unfused @ 8fa0f1c, the formal gen10 checkpoint):
       s_clap = cos(audio, T_VOICE) - cos(audio, T_INSTR).
Phase "calibrate": MusicCaps reference audio (HW3 musiccaps-1.zip) of policy_train prompts only, labelled by
instrumental_filter_v1 on the caption (caption labels are themselves noisy).  Stratified fixed sample: N_CAL voice +
N_CAL instrumental rows, ordered by seed_for("vocal_cal_v1", example_id).  Threshold tau = 95th percentile of each score
on caption-instrumental references (target false-positive rate 5 %); AUC and TPR at tau are reported.  Writes
calibration.json and its sha256; phase "score" refuses to run without it.
Phase "score": uses the eval10 feature caches (refaudio passt_logits, clap_unfused emb) of generated clips; flags a clip
when s_voice >= tau_voice OR s_clap >= tau_clap.  Nothing is regenerated or edited; flags are compliance records.

usage:
  python vocal_check.py calibrate --train PRIVATE_policy_train.json --decisions dec_policy_train.json --out DIR [--device cuda]
  python vocal_check.py score --cache EVAL_OUT/cache --calibration DIR/calibration.json --decisions dec_gradient_eval.json \
         --out DIR/scores_<name>.csv
"""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval10 as E  # noqa: E402

VOICE_IDX = {0: "Speech", 1: "Male speech", 2: "Female speech", 3: "Child speech", 4: "Conversation",
             5: "Narration", 6: "Babbling", 8: "Shout", 11: "Yell", 14: "Screaming", 15: "Whispering",
             16: "Laughter", 27: "Singing", 28: "Choir", 29: "Yodeling", 30: "Chant", 31: "Mantra",
             32: "Male singing", 33: "Female singing", 34: "Child singing", 35: "Synthetic singing", 36: "Rapping",
             37: "Humming", 70: "Speech babble", 218: "Beatboxing", 254: "Vocal music", 255: "A capella"}
T_VOICE = "music with a person singing vocals"
T_INSTR = "instrumental music with no vocals"
N_CAL = 150
FPR = 0.05
VERSION = "vocal_check_v1"


def seed_for(*items):
    return int(hashlib.sha256(':'.join(map(str, items)).encode()).hexdigest()[:8], 16) % (2**31 - 1)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def s_voice(logits):
    p = sig(logits)
    return float(max(p[i] for i in VOICE_IDX))


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1.0  # ties negligible for continuous scores
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def to_10s_48k(mono, sr):
    import torch, torchaudio
    x = torch.from_numpy(np.asarray(mono, dtype=np.float32))[None]
    if sr != E.SR:
        x = torchaudio.functional.resample(x, sr, E.SR)
    x = x[0].numpy()
    n = E.SR * E.DUR
    return np.pad(x, (0, max(0, n - len(x))))[:n]


def calibrate(a):
    train = json.loads(Path(a.train).read_text(encoding="utf-8"))
    dec = json.loads(Path(a.decisions).read_text(encoding="utf-8"))
    if dec.get("manifest") != "policy_train.json":
        raise ValueError("calibration uses policy_train decisions only")
    refs = E.MusicCapsRef()
    rows = [r for r in train if f"audio_mp3/{r['ytid']}.mp3" in refs.names]
    rows.sort(key=lambda r: seed_for("vocal_cal_v1", r["example_id"]))
    pos = [r for r in rows if dec["decisions"][r["example_id"]]["requires_voice"]][:N_CAL]
    neg = [r for r in rows if not dec["decisions"][r["example_id"]]["requires_voice"]][:N_CAL]
    import torch
    owner = "claude-vocal-check"
    core = None
    if a.device.startswith("cuda"):
        E._path(E.EVAL_STD)
        import core
        core.gpu_acquire(owner, "study10s vocal compliance calibration", log=print, poll=60)
    try:
        ra, cl = E.RefAudio(a.device), E.Clap(a.device, E.CLAP_UNFUSED, "clap")
        tv, ti = cl.c.text([T_VOICE])[0], cl.c.text([T_INSTR])[0]
        out = []
        for lab, group in ((1, pos), (0, neg)):
            for r in group:
                mono, sr = refs.mono(r["ytid"])
                f = ra.features(mono, sr)
                x = to_10s_48k(mono, sr)
                emb = cl.c.audio([x])[0]
                out.append({"label_caption_voice": lab, "s_voice": s_voice(f["passt_logits"]),
                            "s_clap": float(emb @ tv - emb @ ti)})
    finally:
        if core is not None:
            core.gpu_release(owner)
    res = {"version": VERSION, "n_pos": len(pos), "n_neg": len(neg), "fpr_target": FPR,
           "voice_classes": VOICE_IDX, "t_voice": T_VOICE, "t_instr": T_INSTR,
           "source": "HW3 musiccaps-1.zip, policy_train rows only (labels: instrumental_filter_v1 on captions)",
           "filter_code_sha256": dec.get("code_sha256"), "vocal_check_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for k in ("s_voice", "s_clap"):
        p = [o[k] for o in out if o["label_caption_voice"]]
        n = [o[k] for o in out if not o["label_caption_voice"]]
        tau = float(np.quantile(n, 1 - FPR))
        res[k] = {"auc": auc(p, n), "tau": tau, "tpr_at_tau": float(np.mean(np.asarray(p) >= tau)),
                  "fpr_at_tau": float(np.mean(np.asarray(n) >= tau)),
                  "median_pos": float(np.median(p)), "median_neg": float(np.median(n))}
    either_p = np.mean([(o["s_voice"] >= res["s_voice"]["tau"]) or (o["s_clap"] >= res["s_clap"]["tau"]) for o in out if o["label_caption_voice"]])
    either_n = np.mean([(o["s_voice"] >= res["s_voice"]["tau"]) or (o["s_clap"] >= res["s_clap"]["tau"]) for o in out if not o["label_caption_voice"]])
    res["either"] = {"tpr": float(either_p), "fpr": float(either_n)}
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    (d / "calibration_rows.json").write_text(json.dumps(out), encoding="utf-8")
    body = json.dumps(res, indent=1, ensure_ascii=False)
    (d / "calibration.json").write_text(body, encoding="utf-8")
    (d / "calibration.sha256").write_text(hashlib.sha256(body.encode()).hexdigest() + "\n")
    print(json.dumps({k: res[k] for k in ("s_voice", "s_clap", "either")}, indent=1))


def score(a):
    cal = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
    want = Path(a.calibration).with_name("calibration.sha256").read_text().strip()
    if hashlib.sha256(Path(a.calibration).read_text(encoding="utf-8").encode()).hexdigest() != want:
        raise ValueError("calibration.json changed after it was frozen")
    dec = json.loads(Path(a.decisions).read_text(encoding="utf-8"))["decisions"]
    cache = Path(a.cache)
    rows = []
    for f in sorted((cache / "refaudio").glob("*.npz")):
        stem = f.stem
        eid, k = stem.rsplit("_k", 1)
        z = np.load(f)
        c = np.load(cache / "clap_unfused" / f.name)
        rows.append((eid, int(k), s_voice(z["passt_logits"]), c["emb"]))
    E._path(E.EVAL_STD)
    cl = E.Clap("cpu", E.CLAP_UNFUSED, "clap")
    tv, ti = cl.c.text([T_VOICE])[0].numpy(), cl.c.text([T_INSTR])[0].numpy()
    tv_, ti_ = cal["s_voice"]["tau"], cal["s_clap"]["tau"]
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["example_id", "k", "prompt_requires_voice", "s_voice", "s_clap", "flag_passt", "flag_clap", "flag_any"])
        for eid, k, sv, emb in rows:
            sc = float(emb @ tv - emb @ ti)
            fp, fc = sv >= tv_, sc >= ti_
            w.writerow([eid, k, int(dec[eid]["requires_voice"]), f"{sv:.4f}", f"{sc:.4f}", int(fp), int(fc), int(fp or fc)])
    print(f"wrote {a.out}: {len(rows)} clips")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("calibrate"); c.add_argument("--train", required=True); c.add_argument("--decisions", required=True)
    c.add_argument("--out", required=True); c.add_argument("--device", default="cuda")
    s = sp.add_parser("score"); s.add_argument("--cache", required=True); s.add_argument("--calibration", required=True)
    s.add_argument("--decisions", required=True); s.add_argument("--out", required=True)
    a = ap.parse_args()
    calibrate(a) if a.cmd == "calibrate" else score(a)


if __name__ == "__main__":
    main()
