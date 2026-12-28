"""Expr4 data: instrumental text filter, test references, splits and LOCK.  CPU only.

prepare(cfg) builds $EXPR4_ROOT/data (train/val/test/human_test csv, references/*.wav, exclusions, statistics, report,
LOCK.json).  It is idempotent: with an existing LOCK it only verifies and returns; it refuses to overwrite a LOCK made
with a different configuration.  verify_lock(root) is for every later stage.

Heavy imports (numpy, soundfile, scipy, torch, demucs) are lazy, so the text/splitting logic is testable anywhere.
Private inputs come from environment variables named in configs/data.yaml; nothing private lives in git.

  python dataset.py features   # decode + vocal-stem statistics of the candidates (cached) and the calibration summary
  python dataset.py prepare    # build and lock everything
"""
import ast
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

FILTER_VERSION = "expr4_filter_v1"
HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- text filter (caption + aspect_list)
# (pattern, kind): "voice" = clear voice request, "uncertain" = counted as voice but flagged (conservative)
VOICE = [
    (r"vocal(s|ist|ists|isation|ization|ising|izing|ly)?", "voice"),
    (r"voices?", "voice"),
    (r"sing(s|ing|er|ers)?|sung|sang|song ?bird", "voice"),
    (r"choir(s)?|choral|chorale|chorus(es)?", "voice"),
    (r"chant(s|ing|ed)?", "voice"),
    (r"rap(s|ping|per|pers|ped)?|mc|emcee", "voice"),
    (r"spoken|speech(es)?|speak(s|ing)?|talk(s|ing)?|chatter(ing)?|chatting|conversation(s)?|narrat(ion|or|ing)|"
     r"announc(er|ement|ing)|voice-?over|monologue|dialogue|whisper(s|ing|ed)?|narrates|narrated|"
     r"recit(e|es|ing|ed|ation|ations)|preach(es|ing|er)?|sermon(s)?|commentary|interview(s|ed|er)?|podcast(s)?|"
     r"host(s|ed)?|presenter|lecture(s|r)?|said|says|say", "voice"),
    (r"lyrics?|karaoke", "voice"),
    (r"a ?cap+el+a", "voice"),
    (r"yodel(s|ing|ling)?|beatbox(ing)?|scat(ting)?|falsetto|ad-?libs?|harmoni[sz]ing vocals?", "voice"),
    (r"shout(s|ing|ed)?|scream(s|ing|ed)?|yell(s|ing|ed)?|growl(s|ing)?|grunt(s|ing)?|laugh(s|ing|ter)?|"
     r"cheer(s|ing|ed)?|giggl(e|es|ing)|moan(s|ing)?|wail(s|ing)?|cry(ing)?|sob(s|bing)?|ooh(s)?|aah(s)?|la ?la", "voice"),
    (r"hum(s|ming|med)?", "uncertain"),
    (r"talk ?box|vocoder(s|ed)?|auto-?tune(d)?|lyrical|voice-?like|vocal-?like|human-?like", "uncertain"),
    (r"duets?|hymn(s|al)?|nursery rhymes?|rhymes?|rhyming|counting|counts? (aloud|out loud|off)|count-?in|"
     r"crowds?|audience|vocables?|mantras?|mumbl(e|es|ing)|babbl(e|es|ing)|whoop(s|ing)?|"
     r"male|female|child|children|kids?|baby|babies|human voices?|"
     r"bass-?baritone|baritone|tenor|soprano|alto|diva|crooner", "uncertain"),
]
# words that merely contain a voice stem
NOT_VOICE_CONTEXT = re.compile(r"\b(speakers?|loud ?speakers?|voicings?|voiced|singular|singularly|single|singles|"
                               r"chorus effect|\w+-speaking|mandolin|mc ?cartney)\b", re.I)
HUM_NOISE = re.compile(r"\b(noise|electric(al)?|amp(lifier)?s?|static|buzz(ing)?|engine|machine|drone|ground|mains|"
                       r"hiss|fridge|motor)\b", re.I)
NEGATORS = re.compile(r"\b(no|without|not|never|none|lack(s|ing)?|zero|nor)\b|n't\b", re.I)
NEG_PHRASE = re.compile(r"\b(absence of|devoid of|free of|instead of|in place of)\b", re.I)
POST_NEG = re.compile(r"^\W*(are|is|were|was)?\s*(absent|missing|not present|nowhere|lacking)", re.I)
SELF_NEG = re.compile(r"\b(non-?vocal|vocal-?free|vocalless|voiceless|no-vocals?|instrumental-only)\b", re.I)
VOICE_RE = [(re.compile(r"\b(" + p + r")\b", re.I), k) for p, k in VOICE]
# non-music-dominant or non-performance content
NONMUSIC = re.compile(
    r"\b(tutorial|lessons?|how to|demonstrat(e|es|ion|ing)|explain(s|ing)?|teach(es|ing)?|news|broadcast|radio show|"
    r"sound effects?|sfx|foley|field recording|ambien(t|ce) noise|background noise|white noise|pink noise|static noise|"
    r"nature sounds?|rain(fall)?|thunder|wind noise|traffic|applause|footsteps|sound ?check|test tone|"
    r"tuning( up)?|metronome|ringtone|alarm|notification|beep(s|ing)?|jingle for|advert(isement)?|commercial|"
    r"video ?game sound|gunshots?|explosion|engine|siren|dog bark(s|ing)?|barking|birds? (chirp|tweet)\w*)\b", re.I)
POS_INSTR = re.compile(r"\binstrumental\b", re.I)


CLAUSE = re.compile(r"[,;:]|\b(?:but|however|although|though|while|whereas|yet)\b", re.I)


def _before_words(text, n=5):
    """The (up to) n words before a mention, inside the same clause (negation does not cross , ; : but ...)."""
    return CLAUSE.split(text)[-1].split()[-n:]


def _sentences(text):
    return [s for s in re.split(r"(?<=[.;!?])\s+|\n+", text) if s.strip()]


def _voice_scan(text):
    """-> (mentions, negated, uncertain, hum_noise) for one text, negation resolved within the same sentence."""
    mentions, negated, uncertain, hum_noise = [], [], [], []
    for sent in _sentences(text):
        masked = NOT_VOICE_CONTEXT.sub(lambda m: "_" * len(m.group(0)), sent)
        masked = SELF_NEG.sub(lambda m: "#" * len(m.group(0)), masked)
        for rx, kind in VOICE_RE:
            for m in rx.finditer(masked):
                word = m.group(0)
                n_before = len(masked[:m.start()].split())
                before = _before_words(masked[:m.start()])
                after = masked[m.end():m.end() + 40]
                window = " ".join(sent.split()[max(0, n_before - 6):n_before + 6])
                if (any(NEGATORS.search(w) for w in before) or NEG_PHRASE.search(" ".join(before))
                        or POST_NEG.search(after)):
                    negated.append(window)
                    continue
                k = kind
                if word.lower().startswith("hum"):
                    ctx = masked[max(0, m.start() - 40):m.end() + 40]
                    if HUM_NOISE.search(ctx) or re.match(r"\s+of\b", masked[m.end():]):
                        hum_noise.append(window)
                        continue
                    k = "uncertain"
                (uncertain if k == "uncertain" else mentions).append(window)
    return mentions, negated, uncertain, hum_noise


def parse_aspects(aspect_list):
    if isinstance(aspect_list, (list, tuple)):
        return [str(a) for a in aspect_list]
    s = (aspect_list or "").strip()
    if not s:
        return []
    try:
        v = ast.literal_eval(s)
        if isinstance(v, (list, tuple)):
            return [str(a) for a in v]
    except (ValueError, SyntaxError):
        pass
    return [a.strip(" '\"[]") for a in s.split(",") if a.strip(" '\"[]")]


def classify_text(caption, aspect_list):
    """Decide from caption + aspect_list whether the clip is explicit, voice-free music.

    KEEP only if (a) there is explicit positive evidence of instrumental music (the word "instrumental" not negated, or a
    negated voice mention such as "no vocals" / "without singing" / "non-vocal"), (b) there is no un-negated voice mention
    of any kind (uncertain ones such as humming, crowds, male/female count as voice), (c) no non-music-dominant content,
    (d) no contradiction (positive evidence together with a voice mention is a contradiction and is excluded).
    Negation is resolved per sentence for the caption and per item for the aspect list.
    -> dict(keep, reasons, positive, n_voice, n_uncertain)"""
    caption = caption or ""
    aspects = parse_aspects(aspect_list)
    texts = [("caption", caption)] + [("aspect", a) for a in aspects]
    voice, unc, neg, pos, nonmusic, neg_instr = [], [], [], [], [], []
    for src, t in texts:
        m, n, u, _ = _voice_scan(t)
        voice += [(src, w) for w in m]
        unc += [(src, w) for w in u]
        neg += [(src, w) for w in n]
        if SELF_NEG.search(t):
            pos.append((src, "self_negated_voice"))
        for sent in _sentences(t):
            for pm in POS_INSTR.finditer(sent):
                before = _before_words(sent[:pm.start()])
                if any(NEGATORS.search(w) for w in before) or NEG_PHRASE.search(" ".join(before)):
                    neg_instr.append((src, sent))
                else:
                    pos.append((src, "instrumental"))
        nm = NONMUSIC.search(t)
        if nm:
            nonmusic.append((src, nm.group(0)))
    if neg:
        pos.append(("any", "negated_voice"))
    reasons = []
    if voice:
        reasons.append("voice_mention")
    if unc:
        reasons.append("uncertain_voice_mention")
    if nonmusic:
        reasons.append("non_music_content")
    if neg_instr:
        reasons.append("negated_instrumental")
    if not pos:
        reasons.append("no_explicit_instrumental_evidence")
    if pos and (voice or unc or neg_instr):
        reasons.append("contradiction")
    return {"keep": not reasons, "reasons": reasons, "positive": sorted({p[1] for p in pos}),
            "n_voice": len(voice), "n_uncertain": len(unc)}


# ---------------------------------------------------------------- selection helpers (pure python)
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm_caption(c):
    return re.sub(r"\W+", " ", (c or "").lower()).strip()


def candidate_order(rows, pool, seed):
    """Fixed candidate order of one pool: sort by (pool_rank, example_id), then Random(seed).shuffle."""
    sel = sorted([r for r in rows if r["pool"] == pool], key=lambda r: (int(float(r["pool_rank"])), r["example_id"]))
    random.Random(seed).shuffle(sel)
    return sel


def combined_order(rows, pools, seed):
    """One fixed order over several pools: sort by (pool, pool_rank, example_id), then Random(seed).shuffle."""
    sel = sorted([r for r in rows if r["pool"] in pools],
                 key=lambda r: (r["pool"], int(float(r["pool_rank"])), r["example_id"]))
    random.Random(seed).shuffle(sel)
    return sel


def test_groups(rows, d):
    """Candidate groups for the test split, in order: the heldout pools, then (approved extension) one combined
    train-side order.  Rows of the extension that become test are removed from the train/val candidates."""
    g = [(p, candidate_order(rows, p, d["seed"])) for p in d["test_pools"]]
    if d.get("test_extension_pools"):
        g.append(("train_side_extension", combined_order(rows, d["test_extension_pools"], d["seed"])))
    return g


def pool_split(rows, cfg):
    """Pool bookkeeping: which rows may be used where.  Excluded pools are only counted, never listed."""
    d = cfg
    excl = {p: sum(1 for r in rows if r["pool"] == p) for p in d["excluded_pools"]}
    return excl


def select_trainval(rows, cfg, text_cache=None, forbid_ytids=(), forbid_captions=()):
    """Text-only selection of validation and train.  Returns (val, train, log, counts)."""
    d = cfg
    seed = d["seed"]
    log, counts = [], Counter()
    order = []
    for p in d["trainval_pools"]:
        order += candidate_order(rows, p, seed)
    counts["pool_rows"] = len(order)
    seen_y, seen_c, kept = set(forbid_ytids), set(forbid_captions), []
    for r in order:
        dec = classify_text(r["caption"], r["aspect_list"])
        if not dec["keep"]:
            counts["text_excluded"] += 1
            log.append(_logrow(r, "text", ";".join(dec["reasons"])))
            continue
        counts["text_kept"] += 1
        nc = norm_caption(r["caption"])
        if r["ytid"] in seen_y:
            counts["dup_ytid"] += 1
            log.append(_logrow(r, "dedupe", "duplicate_or_forbidden_ytid"))
            continue
        if nc in seen_c:
            counts["dup_caption"] += 1
            log.append(_logrow(r, "dedupe", "duplicate_caption"))
            continue
        seen_y.add(r["ytid"])
        seen_c.add(nc)
        kept.append(r)
    counts["after_dedupe"] = len(kept)
    need = d["n_val"] + d["n_train"]
    if len(kept) < need:
        raise RuntimeError(f"train/val shortfall: {len(kept)} valid < {need}")
    val, train = kept[:d["n_val"]], kept[d["n_val"]:need]
    for r in kept[need:]:
        log.append(_logrow(r, "sampling", "valid_but_not_sampled"))
    counts["val"], counts["train"] = len(val), len(train)
    return val, train, log, counts


def _logrow(r, step, reason, extra=""):
    return {"pool": r["pool"], "ytid": r["ytid"], "start_s": r["start_s"], "step": step, "reason": reason, "detail": extra}


def build_rows(selected, split, cfg, order=None, extra=None):
    out = []
    for i, r in enumerate(selected):
        row = {"sample_id": f"e4_{split}_{i:03d}", "split": split, "ytid": r["ytid"], "start_s": r["start_s"],
               "end_s": r["end_s"], "caption": r["caption"], "aspect_list": r["aspect_list"],
               "gen_prompt": r["caption"], "order": i if order is None else order[i]}
        if extra:
            row.update(extra[i])
        out.append(row)
    return out


def train_order(n, seed):
    """order[i] = position of train row i in the single shuffled training sequence (shared by both methods)."""
    seq = list(range(n))
    random.Random(seed).shuffle(seq)
    order = [0] * n
    for pos, i in enumerate(seq):
        order[i] = pos
    return order


def pick_human(test_rows, n, seed):
    idx = sorted(random.Random(seed).sample(range(len(test_rows)), n))
    return [test_rows[i] for i in idx]


COLS = ["sample_id", "split", "ytid", "start_s", "end_s", "caption", "aspect_list", "gen_prompt", "order"]
COLS_TEST = COLS + ["reference_path", "reference_sha256"]
EXCL_COLS = ["pool", "ytid", "start_s", "step", "reason", "detail"]
DATA_FILES = ["train.csv", "val.csv", "test.csv", "human_test.csv", "candidate_exclusions.csv",
              "dataset_statistics.json", "dataset_filtering_report.md"]


# ---------------------------------------------------------------- LOCK
def cfg_fingerprint(d):
    keep = {k: v for k, v in d.items() if k != "env"}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _lock_files(ddir):
    files = {n: sha256_file(ddir / n) for n in DATA_FILES}
    refs = sorted((ddir / "references").glob("*.wav"))
    files["references/*"] = hashlib.sha256(
        "\n".join(f"{p.name}:{sha256_file(p)}" for p in refs).encode()).hexdigest()
    return files, len(refs)


def verify_lock(root):
    """Every later stage calls this.  Raises if LOCK.json is missing or any locked file differs."""
    ddir = Path(root) / "data"
    lock = json.loads((ddir / "LOCK.json").read_text(encoding="utf-8"))
    files, n_refs = _lock_files(ddir)
    if files != lock["files"] or n_refs != lock["counts"]["references"]:
        bad = [k for k in files if files[k] != lock["files"].get(k)]
        raise RuntimeError(f"data LOCK mismatch: {bad}")
    return lock


def lock_sha256(lock):
    return hashlib.sha256(json.dumps(lock, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_lock(ddir, d, counts):
    files, n_refs = _lock_files(ddir)
    lock = {"version": 1, "config_sha256": cfg_fingerprint(d), "filter_version": FILTER_VERSION,
            "counts": dict(counts, references=n_refs), "files": files}
    (ddir / "LOCK.json").write_text(json.dumps(lock, indent=1, sort_keys=True), encoding="utf-8")
    return lock


# ---------------------------------------------------------------- audio (lazy heavy imports)
def load_clip(path, start_s, end_s, d):
    """Decode an mp3, return (stereo float32 [2,N] at out_sr, info).  Cuts [start_s,end_s] only if the file is longer
    than the clip (full video); the course archive already holds the 10-s clip, which is recorded in info."""
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    dur = x.shape[0] / sr
    cut = False
    if dur > d["duration_s"] + 0.5:
        a = int(float(start_s) * sr)
        x = x[a:a + int(d["duration_s"] * sr)]
        cut = True
    x = x.T
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    x = x[:2]
    if sr != d["out_sr"]:
        g = gcd(sr, d["out_sr"])
        x = resample_poly(x, d["out_sr"] // g, sr // g, axis=1).astype("float32")
    n = int(round(d["duration_s"] * d["out_sr"]))
    return x[:, :n], {"orig_sr": sr, "orig_duration_s": round(dur, 4), "cut_applied": cut}


def audio_checks(x, d):
    """-> (ok, reasons, stats).  x: float32 [2,N]."""
    import numpy as np
    n = int(round(d["duration_s"] * d["out_sr"]))
    reasons = []
    if not np.isfinite(x).all():
        reasons.append("nonfinite")
        x = np.nan_to_num(x)
    if x.shape[1] < n * d["min_duration_s"] / d["duration_s"]:
        reasons.append("too_short")
    m = x.mean(0)
    rms_db = 10 * np.log10(float((m ** 2).mean()) + 1e-12)
    fl = int(d["silence"]["frame_s"] * d["out_sr"])
    frames = m[:len(m) // fl * fl].reshape(-1, fl)
    fdb = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    silent = float((fdb < d["silence"]["frame_db"]).mean()) if len(fdb) else 1.0
    if rms_db < d["silence"]["min_rms_db"]:
        reasons.append("too_quiet")
    if silent > d["silence"]["max_silent_frac"]:
        reasons.append("silent_frames")
    return not reasons, reasons, {"rms_db": round(rms_db, 2), "silent_frac": round(silent, 3),
                                  "peak": round(float(np.abs(x).max()), 4)}


def pcm_hash(x, d):
    import numpy as np
    from scipy.signal import resample_poly
    m = resample_poly(x.mean(0), 16000, d["out_sr"]).astype("float32")
    return hashlib.sha256(np.round(m * 32767).astype("int16").tobytes()).hexdigest()


def fingerprint(x, d):
    """Coarse time-resolved band-energy fingerprint (16 bands x 1-s frames), mean-centred and unit norm."""
    import numpy as np
    m = x.mean(0)
    fl = d["out_sr"]
    fr = m[:len(m) // fl * fl].reshape(-1, fl)
    sp = np.abs(np.fft.rfft(fr * np.hanning(fl), axis=1)) ** 2
    edges = np.unique(np.geomspace(20, sp.shape[1] - 1, 17).astype(int))
    f = np.stack([np.log(sp[:, a:b].mean(1) + 1e-10) for a, b in zip(edges[:-1], edges[1:])], 1).ravel()
    f = f - f.mean()
    return f / (np.linalg.norm(f) + 1e-9)


class VocalSeparator:
    """HTDemucs (4 stems) on CPU.  Returns vocal-stem energy ratios of a stereo 44.1 kHz clip."""

    def __init__(self, weights_dir, d):
        import glob
        import torch
        from safetensors.torch import load_file
        from demucs.htdemucs import HTDemucs
        torch.set_num_threads(d["vocal"]["threads"])
        w = sorted(glob.glob(str(Path(weights_dir) / "*.safetensors")))
        if len(w) != 1:
            raise RuntimeError("expected exactly one htdemucs .safetensors file")
        self.weights_sha256 = sha256_file(w[0])
        m = HTDemucs(["drums", "bass", "other", "vocals"], bottom_channels=512, dconv_mode=3)
        m.load_state_dict(load_file(w[0]), strict=True)
        m.segment = d["vocal"]["segment_s"]
        self.model, self.d, self.torch = m.eval(), d, torch

    def ratios(self, x):
        import numpy as np
        from demucs.apply import apply_model
        torch, v = self.torch, self.d["vocal"]
        t = torch.from_numpy(x)
        ref = t.mean(0)
        t = (t - ref.mean()) / (ref.std() + 1e-8)
        with torch.no_grad():
            s = apply_model(self.model, t[None], split=True, overlap=0.25, shifts=0, device="cpu", progress=False)[0]
        voc, mix = s[3].numpy(), t.numpy()
        sr = self.d["out_sr"]
        e_v, e_m = float((voc ** 2).sum()), float((mix ** 2).sum()) + 1e-12
        wl, hp = int(v["window_s"] * sr), int(v["hop_s"] * sr)
        wr = []
        for a in range(0, mix.shape[1] - wl + 1, hp):
            em = float((mix[:, a:a + wl] ** 2).mean())
            db = 10 * np.log10(em * float(ref.std() ** 2) + 1e-12)   # back to the original level
            if db >= v["min_window_db"]:
                wr.append(float((voc[:, a:a + wl] ** 2).mean()) / (em + 1e-12))
        return {"vocal_ratio": e_v / e_m, "vocal_ratio_window_max": max(wr) if wr else 0.0}


# ---------------------------------------------------------------- environment / feature cache
def _paths(cfg):
    d = cfg["data"] if "data" in cfg else cfg
    env = d["env"]
    get = lambda k: os.environ[env[k]]
    return d, Path(get("root")), Path(get("splits_csv")), Path(get("audio_dir")), Path(get("htdemucs_dir"))


def _features(row, d, audio_dir, sep, cache):
    """Decode + checks + hashes + vocal ratios of one candidate, cached by ytid."""
    key = row["ytid"]
    if key in cache:
        return cache[key]
    p = audio_dir / f"{key}.mp3"
    rec = {"ytid": key}
    try:
        x, info = load_clip(p, row["start_s"], row["end_s"], d)
    except Exception as e:  # undecodable / missing
        rec.update(decodable=False, error=type(e).__name__)
        cache[key] = rec
        return rec
    ok, why, st = audio_checks(x, d)
    rec.update(decodable=True, audio_ok=ok, audio_reasons=why, **info, **st)
    rec["pcm_sha256"] = pcm_hash(x, d)
    if ok and sep is not None:
        rec.update(sep.ratios(x))
    cache[key] = rec
    return rec


def _load_cache(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_cache(path, cache):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache), encoding="utf-8")
    tmp.replace(path)


def _text_pass(rows):
    return [r for r in rows if classify_text(r["caption"], r["aspect_list"])["keep"]]


def compute_features(cfg, log=print):
    """Phase 1: audio statistics for every text-valid candidate of the test pools plus the calibration positives."""
    d, root, splits, audio_dir, wdir = _paths(cfg)
    rows = read_csv(splits)
    cache_p = root / "data" / "cache" / "audio_features.json"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache = _load_cache(cache_p)
    sep = VocalSeparator(wdir, d)
    todo = []
    for _, cand in test_groups(rows, d):
        todo += _text_pass(cand)
    first = candidate_order(rows, d["test_pools"][0], d["seed"])
    pos = [r for r in first if _is_strong_vocal(r)][:d["vocal"]["calibration_positives"]]
    todo += pos
    import time
    t0 = time.time()
    for i, r in enumerate(todo):
        had = r["ytid"] in cache
        _features(r, d, audio_dir, sep, cache)
        if not had and (i % 10 == 0):
            _save_cache(cache_p, cache)
            log(f"features {i + 1}/{len(todo)} elapsed {time.time() - t0:.0f}s")
    _save_cache(cache_p, cache)
    return cache, pos, sep.weights_sha256


def _is_strong_vocal(r):
    """Text-labelled vocal clip (for calibration only): an un-negated clear singing/vocal/voice/rap/choir mention."""
    for t in [r["caption"]] + parse_aspects(r["aspect_list"]):
        m, _, _, _ = _voice_scan(t)
        if any(re.search(r"vocal|voice|sing|choir|rap|chant", w, re.I) for w in m):
            return True
    return False


def calibration_summary(cfg, cache, pos, rows):
    """Distribution of vocal ratios of text-instrumental clips vs. text-vocal clips (noisy labels), for the report."""
    import numpy as np
    d = cfg["data"] if "data" in cfg else cfg
    pos_ids = {r["ytid"] for r in pos}
    neg_ids = {r["ytid"] for r in _text_pass(candidate_order(rows, d["test_pools"][0], d["seed"]))}
    out = {}
    for name, ids in (("text_instrumental", neg_ids), ("text_vocal", pos_ids)):
        v = [cache[i] for i in ids if i in cache and "vocal_ratio" in cache[i]]
        for k in ("vocal_ratio", "vocal_ratio_window_max"):
            a = np.array([x[k] for x in v])
            if len(a):
                out[f"{name}.{k}"] = {"n": len(a), **{f"p{q}": round(float(np.percentile(a, q)), 4)
                                                      for q in (5, 25, 50, 75, 90, 95, 99)}}
    return out


# ---------------------------------------------------------------- prepare
def prepare(cfg, log=print):
    d, root, splits, audio_dir, wdir = _paths(cfg)
    ddir = root / "data"
    fp = cfg_fingerprint(d)
    if (ddir / "LOCK.json").exists():
        lock = verify_lock(root)
        if lock["config_sha256"] != fp:
            raise RuntimeError("LOCK exists with a different data configuration; refusing to overwrite")
        log("LOCK present and verified; nothing to do")
        return lock
    (ddir / "references").mkdir(parents=True, exist_ok=True)
    (ddir / "cache").mkdir(exist_ok=True)
    rows = read_csv(splits)
    excl_counts = pool_split(rows, d)
    log(f"excluded pools (counts only): {excl_counts}")
    # ---- test references: candidate order -> text -> audio -> dedupe -> vocal
    import numpy as np
    cache_p = ddir / "cache" / "audio_features.json"
    cache = _load_cache(cache_p)
    sep = VocalSeparator(wdir, d)
    vt = d["vocal"]
    log_rows, steps = [], Counter()
    test_sel, seen_y, seen_c, seen_pcm, fps = [], set(), set(), set(), []
    pool_used = Counter()
    for pool, cand in test_groups(rows, d):
        if len(test_sel) >= d["n_test"]:
            break
        steps[f"{pool}.pool_rows"] = len(cand)
        steps[f"{pool}.text_kept_all"] = len(_text_pass(cand))
        for r in cand:
            if len(test_sel) >= d["n_test"]:
                break
            steps["considered"] += 1
            dec = classify_text(r["caption"], r["aspect_list"])
            if not dec["keep"]:
                steps["rej_text"] += 1
                log_rows.append(_logrow(r, "text", ";".join(dec["reasons"])))
                continue
            nc = norm_caption(r["caption"])
            if r["ytid"] in seen_y or nc in seen_c:
                steps["rej_dup_source_or_caption"] += 1
                log_rows.append(_logrow(r, "dedupe", "duplicate_ytid_or_caption"))
                continue
            f = _features(r, d, audio_dir, sep, cache)
            if not f["decodable"]:
                steps["rej_undecodable"] += 1
                log_rows.append(_logrow(r, "audio", "undecodable", f.get("error", "")))
                continue
            if not f["audio_ok"]:
                steps["rej_audio_quality"] += 1
                log_rows.append(_logrow(r, "audio", ";".join(f["audio_reasons"])))
                continue
            if f["pcm_sha256"] in seen_pcm:
                steps["rej_dup_audio"] += 1
                log_rows.append(_logrow(r, "dedupe", "identical_decoded_audio"))
                continue
            x, _ = load_clip(audio_dir / f"{r['ytid']}.mp3", r["start_s"], r["end_s"], d)
            fpv = fingerprint(x, d)
            if any(float(fpv @ q) > d["near_duplicate_corr"] for q in fps):
                steps["rej_near_dup_audio"] += 1
                log_rows.append(_logrow(r, "dedupe", "near_duplicate_audio"))
                continue
            if f["vocal_ratio"] >= vt["thr_global"] or f["vocal_ratio_window_max"] >= vt["thr_window"]:
                steps["rej_vocal_stem"] += 1
                log_rows.append(_logrow(r, "vocal", "vocal_stem_energy",
                                        f"global={f['vocal_ratio']:.3f} window={f['vocal_ratio_window_max']:.3f}"))
                continue
            seen_y.add(r["ytid"]); seen_c.add(nc); seen_pcm.add(f["pcm_sha256"]); fps.append(fpv)
            test_sel.append((r, x, f))
            pool_used[pool] += 1
    _save_cache(cache_p, cache)
    if len(test_sel) < d["n_test"]:
        raise RuntimeError(f"test shortfall: only {len(test_sel)} valid references of {d['n_test']} required; "
                           f"standard not lowered")
    import soundfile as sf
    extra = []
    for i, (r, x, f) in enumerate(test_sel):
        sid = f"e4_test_{i:03d}"
        wp = ddir / "references" / f"{sid}.wav"
        sf.write(str(wp), x.T, d["out_sr"], subtype="PCM_16")
        extra.append({"reference_path": str(wp), "reference_sha256": sha256_file(wp)})
    test_rows = build_rows([t[0] for t in test_sel], "test", d, extra=extra)
    forbid = {r["ytid"] for r in test_rows}
    caps_test = {norm_caption(r["caption"]) for r in test_rows}
    val, train, tv_log, tv_counts = select_trainval(rows, d, forbid_ytids=forbid, forbid_captions=caps_test)
    tr_order = train_order(len(train), d["seed"])
    val_rows = build_rows(val, "val", d)
    train_rows = build_rows(train, "train", d, order=tr_order)
    train_rows.sort(key=lambda r: r["order"])  # file lists rows in training order; sample_id keeps the draw index
    human = pick_human(test_rows, d["n_human"], d["seed"])
    # ---- checks
    sets = {"train": {r["ytid"] for r in train_rows}, "val": {r["ytid"] for r in val_rows},
            "test": {r["ytid"] for r in test_rows}}
    caps = {k: {norm_caption(r["caption"]) for r in v} for k, v in
            (("train", train_rows), ("val", val_rows), ("test", test_rows))}
    assert (len(train_rows), len(val_rows), len(test_rows), len(human)) == (d["n_train"], d["n_val"], d["n_test"], d["n_human"])
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    assert not (caps["train"] & caps["val"] or caps["train"] & caps["test"] or caps["val"] & caps["test"])
    assert {h["sample_id"] for h in human} <= {t["sample_id"] for t in test_rows}
    assert len({r["ytid"] for r in train_rows + val_rows + test_rows}) == 320
    write_csv(ddir / "train.csv", train_rows, COLS)
    write_csv(ddir / "val.csv", val_rows, COLS)
    write_csv(ddir / "test.csv", test_rows, COLS_TEST)
    write_csv(ddir / "human_test.csv", human, COLS_TEST)
    write_csv(ddir / "candidate_exclusions.csv", log_rows + tv_log, EXCL_COLS)
    vr = np.array([f["vocal_ratio"] for _, _, f in test_sel])
    vw = np.array([f["vocal_ratio_window_max"] for _, _, f in test_sel])
    stats = {"seed": d["seed"], "filter_version": FILTER_VERSION, "config_sha256": fp,
             "counts": {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows), "human": len(human),
                        "unique_ytids": 320},
             "excluded_pools_rows": excl_counts, "test_steps": dict(steps), "test_from_pool": dict(pool_used),
             "trainval_steps": dict(tv_counts),
             "audio": {"source_is_10s_clip": all(not f["cut_applied"] for _, _, f in test_sel),
                       "orig_sr": dict(Counter(f["orig_sr"] for _, _, f in test_sel)),
                       "out": {"sr": d["out_sr"], "channels": 2, "duration_s": d["duration_s"], "subtype": "PCM_16"}},
             "vocal_check": {"model": "htdemucs", "weights_sha256": sep.weights_sha256, "thr_global": vt["thr_global"],
                             "thr_window": vt["thr_window"],
                             "accepted_global_max": round(float(vr.max()), 4), "accepted_global_mean": round(float(vr.mean()), 4),
                             "accepted_window_max": round(float(vw.max()), 4)},
             "caption_words": {s: int(np.mean([len(r["caption"].split()) for r in v])) for s, v in
                               (("train", train_rows), ("val", val_rows), ("test", test_rows))},
             "human_test_ids": [h["sample_id"] for h in human]}
    (ddir / "dataset_statistics.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    cal = calibration_summary(cfg, cache, [r for r in candidate_order(rows, d["test_pools"][0], d["seed"])
                                           if _is_strong_vocal(r)][:vt["calibration_positives"]], rows)
    (ddir / "dataset_filtering_report.md").write_text(_report(d, stats, cal), encoding="utf-8")
    lock = write_lock(ddir, d, {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows),
                                "human": len(human)})
    log(f"LOCK sha256 {lock_sha256(lock)}")
    return lock


def _report(d, s, cal):
    t = s["test_steps"]
    lines = [
        "# Expr4 資料篩選報告", "",
        f"種子 {d['seed']};文字篩選 `{FILTER_VERSION}`(caption + aspect_list);產出由 `expr4/dataset.py` 自動生成。", "",
        "## 1. 方法", "",
        "- 來源:MusicCaps metadata(依 YouTube id 分組,train 側與 heldout 側互斥)與課程提供的 TA 音訊壓縮檔。壓縮檔中每個 mp3 本來就是 10 秒片段"
        f"(取樣率 {s['audio']['orig_sr']}),因此沒有再依時間戳裁切(程式只在檔案長於 10.5 秒時才依 start_s 裁切,這次 0 筆)。"
        f"輸出參考音訊為 {d['out_sr']} Hz 立體聲 16-bit WAV,長度恰為 10.0 秒。",
        "- 排除的池(只計數,不列出、不開啟內容):" + "、".join(f"`{k}`({v} 列:{d['excluded_pools'][k]})"
                                                       for k, v in s["excluded_pools_rows"].items()) + "。",
        ("- **測試池擴充(已獲協調者核准)**:允許的 heldout 池(reference_gradient、pilot_test、pilot_val)文字與音訊檢查後只有 "
         f"{s['test_from_pool'].get('reference_gradient', 0) + s['test_from_pool'].get('pilot_test', 0) + s['test_from_pool'].get('pilot_val', 0)} 個有效參考,不足 {d['n_test']}。"
         "因此候選順序延伸到 train 側(`policy_train` 與 `pilot_train`,合併後以 seed 42 固定洗牌),使用完全相同的文字篩選、音訊檢查與 HTDemucs 門檻,標準沒有降低。"
         "這符合規格:依 YouTube id 分組、跨 split 無相同來源(被選為 test 的來源會自動從 train/val 候選移除,ytid 與 caption 皆不重疊)。"
         "這些 train 側 prompt 在先前不相關的研究中曾是 policy 訓練 prompt,但 Expr4 的模型從 Base checkpoint 重新開始,不受影響。"
         f"最終 test 100 個的來源池:{s['test_from_pool']}。") if s["test_from_pool"].get("train_side_extension") else "- Test 全部來自 heldout 池。",
        "- 候選順序:各池依 (pool_rank, example_id) 排序後以 `random.Random(42)` 洗牌。Test 先取 `reference_gradient`,不足才依序補 `pilot_test`、`pilot_val`。"
        "Validation 與 train 來自 train 側(`policy_train` 與 `pilot_train`)中未被選為 test 的列,只用文字,先取 20 個 validation 再取 200 個 train。",
        "- 文字篩選:需有明確純器樂證據(未被否定的 \"instrumental\",或被否定的人聲描述如 no vocals / no voice / without singing),"
        "且不得有任何未被否定的人聲描述(唱歌、說話、饒舌、合唱、哼唱、群眾、男女聲等不確定詞一律算人聲)、非音樂主導內容(教學、訪談、音效、環境音等),"
        "證據互相矛盾者排除。否定詞在同一句內前 5 個詞內判定;aspect_list 逐項獨立判斷。",
        "- 音訊檢查(僅 test 參考):可解碼、長度 >= " f"{d['min_duration_s']} 秒、整體 RMS >= {d['silence']['min_rms_db']} dBFS、"
        f"0.5 秒框中低於 {d['silence']['frame_db']} dBFS 的比例 <= {d['silence']['max_silent_frac']}、有限值、解碼後 PCM 完全相同者視為重複音訊、"
        f"粗略頻帶指紋相關 > {d['near_duplicate_corr']} 視為近似重複。同一 ytid 與正規化後相同的 caption 只留一個。",
        f"- 人聲檢查:HTDemucs(權重 sha256 前 16 碼 `{s['vocal_check']['weights_sha256'][:16]}`,CPU)分離人聲 stem,"
        f"計算 (a) 整段人聲能量 / 混音能量,(b) 2 秒視窗(hop 1 秒,忽略低於 {d['vocal']['min_window_db']} dBFS 的視窗)的最大比值。"
        f"整段 >= {d['vocal']['thr_global']} 或任一視窗 >= {d['vocal']['thr_window']} 即視為可疑並按候選順序替補。", "",
        "## 2. 人聲門檻校準與侷限", "",
        "校準只用 `reference_gradient` 的候選:文字判為純器樂者(負例)與文字明確提到人聲者(正例,標籤有雜訊,含背景人聲),統計如下。",
        "```", json.dumps(cal, indent=1), "```",
        "門檻是依上述分布一次定下的保守值(寧可誤殺純器樂,也不放過人聲);它沒有人工逐首聽辨的 ground truth。侷限:"
        "(1) HTDemucs 會把主奏小提琴、薩克斯風、合成主旋律或人聲般的音色部分分進 vocals stem(假陽性,代價只是替補);"
        "(2) 很輕的背景人聲、群眾聲可能低於門檻(假陰性);(3) 正例標籤來自文字,不等於聽感事實;(4) 只檢查 test 參考,train/validation 只有文字篩選,"
        "它們的音訊沒有被聽或分析,所以可能含有 caption 沒寫出的人聲。", "",
        "## 3. 各步驟數量", "",
        f"- Test 候選共檢視 {t.get('considered', 0)} 個,最後收 {s['counts']['test']} 個,來源池:{s['test_from_pool']}。",
        "- Test 被拒:" + ", ".join(f"{k[4:]}={v}" for k, v in sorted(t.items()) if k.startswith("rej_")) + "。",
        "- 各池文字通過數:" + ", ".join(f"{k}={v}" for k, v in sorted(t.items()) if k.endswith("text_kept_all") or k.endswith("pool_rows")) + "。",
        "- Train/val(train 側):" + ", ".join(f"{k}={v}" for k, v in s["trainval_steps"].items()) + "。",
        f"- 最終:train {s['counts']['train']}、val {s['counts']['val']}、test {s['counts']['test']}、盲測 {s['counts']['human']}(test 子集);"
        "ytid 與 caption 在三個 split 間無重疊,合計 320 個不同的 ytid。", "",
        "## 4. 其他說明", "",
        f"- `gen_prompt` = 原始 caption(沿用既有流程:lyrics=[Instrumental]、instrumental=True、不使用 LM 改寫 / CoT),所以沒有重寫結果需要快取。",
        f"- 被接受的 test 參考的人聲比值:整段最大 {s['vocal_check']['accepted_global_max']}、平均 {s['vocal_check']['accepted_global_mean']};視窗最大 {s['vocal_check']['accepted_window_max']}。",
        "- 逐筆排除紀錄在 `candidate_exclusions.csv`(含來源 id,僅限私有)。", ""]
    return "\n".join(lines)


def load_cfg(path=None):
    import yaml
    return yaml.safe_load(Path(path or HERE / "configs" / "data.yaml").read_text(encoding="utf-8"))


if __name__ == "__main__":
    cfg = load_cfg(sys.argv[2] if len(sys.argv) > 2 else None)
    stage = sys.argv[1] if len(sys.argv) > 1 else "prepare"
    if stage == "features":
        d, root, splits, *_ = _paths(cfg)
        cache, pos, wsha = compute_features(cfg)
        print(json.dumps(calibration_summary(cfg, cache, pos, read_csv(splits)), indent=1))
    else:
        prepare(cfg)
