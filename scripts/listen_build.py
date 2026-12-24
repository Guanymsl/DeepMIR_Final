"""Build the blind A/B listening bundle (hosting and answer collection: notes/listening_setup.md).

Source audio: runs/eval/<run>_L30/audio/*.wav, 30 s clips of the first 40 test prompts, k = 50, 51, made
with a SECRET seed offset (gen_eval.py --seed-start 50 --seeds 2 --seed-offset-file <private json>, otherwise
as the <run>_30 sets). These clips are NOT released: the released <run>_30 sets (k = 0, 1) are labelled by
run, and with public adapters and public seeds anyone could regenerate a clip and match it, so either
would unblind the test. Do not release the _L30 sets or the offset before data collection ends (the key
records the offset). Every _L30 set must carry the same non-zero offset in its args.json.
Needs data/musiccaps/split_seed0.json too.

Usage (CPU only):
  CUDA_VISIBLE_DEVICES= $PY scripts/listen_build.py --stage pilot --out listen/pilot
  CUDA_VISIBLE_DEVICES= $PY scripts/listen_build.py --stage formal --items-per-cell N --blocks K --out listen/formal
  $PY scripts/listen_build.py --stage pilot --dry-run          # selection only, no audio needed

Writes to --out (refuses an existing --out unless --force: a rebuild draws new clip ids, i.e. a new key):
  bundle[_b<k>]/   what a listener gets (a static site): index.html, trials.js, config.js (where answers are
                   sent; the only file to edit after a build), audio/<id>.mp3 or .flac (anonymous ids)
  key.json         PRIVATE until data collection ends: clip id -> run / prompt / seed, trial -> cell
  loudness.json    PRIVATE too: per-clip loudness before the gain (could hint at the run)
  key.sha256       publish this (e.g. commit it) before collecting data, then publish key.json after
  selection.json   the sampled trials without ids (safe to commit)

Selection depends only on --seed and --stage (prompt pools, cells, items, repeats), so it can be
reproduced and checked before any audio is looked at. Clip ids are random (secrets) and drawn in a
random order, so the key cannot be rebuilt from this script and the seed, and ids say nothing about
runs. Trial ids are in a random order too (not grouped by cell). The bundle version is random too
(secrets; a hash of the selection and the ids would let anyone brute-force the 1 bit per trial), so
answers from another build are never mixed in. All clips are cut to one length, so the mp3 files are
byte-for-byte the same size. The calibration clip shares no (prompt, seed) with any trial.
A/B sides and trial order are randomised per listener inside the page; a repeat trial has the same
default A/B as its original in trials.js, so the page's swap really swaps it.
"""
from __future__ import annotations

import argparse, hashlib, json, os, secrets, shutil, sys

import numpy as np

B = (os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (README: layout)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SEED = 20261203          # fixed in the protocol before any listening-test audio was selected
N_PROMPTS, KS = 40, (50, 51)  # the _L30 sets: first 40 test prompts x gen seeds k = 50, 51 (unreleased)
N_PILOT_PROMPTS = 10     # pilot pool; the other 30 prompts are kept for the formal test
TRAIN_SEEDS = (0, 1, 2)
DDPO = {0: "B", 1: "B1", 2: "G2"}  # standard DDPO (kl 0.04) with the same training seed
COMPARISONS = ("primary", "secondary")  # LCv2 vs DDPO, LCv2 vs BC (window-mean clip reward)
PILOT_ITEMS, PILOT_REPEATS = 3, 2
CALIB_RUN = "base"


def run_names(seed: int, comparison: str):
    other = DDPO[seed] if comparison == "primary" else f"BC{seed}"
    return f"LC{seed}v2", other


def tag_of(run: str) -> str:
    return f"{run}_L30"


def pools(seed: int = SEED):
    perm = np.random.default_rng(seed).permutation(N_PROMPTS)
    return sorted(perm[:N_PILOT_PROMPTS].tolist()), sorted(perm[N_PILOT_PROMPTS:].tolist())


def select(stage: str, seed: int = SEED, items_per_cell: int = PILOT_ITEMS, blocks: int = 1,
           repeats: int = PILOT_REPEATS):
    """-> dict(trials=[...], calibration=dict(pi, k)). Each trial: id, block, train_seed, comparison,
    lc_run, other_run, pi, k, repeat_of. Items are (pi, k); within a cell the prompts are distinct."""
    pilot_pool, formal_pool = pools(seed)
    pool = pilot_pool if stage == "pilot" else formal_pool
    if items_per_cell > len(pool):
        raise ValueError(f"items_per_cell {items_per_cell} > {len(pool)} prompts in the {stage} pool")
    if items_per_cell % blocks:
        raise ValueError("items_per_cell must be a multiple of blocks (every block gets every cell equally)")
    rng = np.random.default_rng([seed, 1 if stage == "pilot" else 2])
    trials = []
    for s in TRAIN_SEEDS:
        # The LCv2 run of a training seed is in both comparisons: its clips must differ between them
        # (a clip heard in two trials would mark the shared system), and where the pool allows, so do
        # the prompts (one prompt heard in two trials of a seed is a weaker hint of the same kind).
        used, used_pi = set(), set()
        for c in COMPARISONS:
            lc, other = run_names(s, c)
            avail = [(pi, k) for pi in pool for k in KS if (pi, k) not in used]
            order = rng.permutation(len(avail)).tolist()
            order.sort(key=lambda j: avail[j][0] in used_pi)  # stable: unused prompts first, each part shuffled
            picks, seen = [], set()
            for j in order:
                pi, k = avail[j]
                if pi not in seen:
                    picks.append((pi, k))
                    seen.add(pi)
                    if len(picks) == items_per_cell:
                        break
            if len(picks) < items_per_cell:
                raise ValueError(f"cannot pick {items_per_cell} unused items for seed {s} {c}")
            used |= set(picks)
            used_pi |= {pi for pi, _ in picks}
            for j, (pi, k) in enumerate(picks):
                trials.append(dict(block=j % blocks + 1, train_seed=s, comparison=c, lc_run=lc,
                                   other_run=other, pi=int(pi), k=int(k), repeat_of=None))
    trials = [trials[i] for i in rng.permutation(len(trials)).tolist()]  # ids say nothing about the cell
    for i, t in enumerate(trials):
        t["id"] = f"t{i + 1:03d}"
    if repeats:
        if blocks != 1:
            raise ValueError("repeats are a pilot check; use --repeats 0 with --blocks > 1")
        # one primary and one secondary trial (then alternating) shown a second time, sides swapped
        by_c = {c: [t for t in trials if t["comparison"] == c] for c in COMPARISONS}
        picks = []
        for r in range(repeats):
            cand = [t for t in by_c[COMPARISONS[r % 2]] if t not in picks]
            picks.append(cand[int(rng.integers(len(cand)))])
        for j, t in enumerate(picks):
            trials.append(dict(t, id=f"r{j + 1:03d}", repeat_of=t["id"]))
    # calibration (a base clip heard first): never the (prompt, seed) of a trial, whose clips start from the
    # same noise and would sound related; an unused prompt if the pool has one, else an unused item, else
    # the other pool
    used_items, used_pi = {(t["pi"], t["k"]) for t in trials}, {t["pi"] for t in trials}
    other_pool = formal_pool if stage == "pilot" else pilot_pool
    spare = ([(p, k) for p in pool for k in KS if p not in used_pi]
             or [(p, k) for p in pool for k in KS if (p, k) not in used_items]
             or [(p, k) for p in other_pool for k in KS])
    cpi, ck = spare[int(rng.integers(len(spare)))]
    calib = dict(run=CALIB_RUN, pi=int(cpi), k=int(ck))
    return dict(stage=stage, seed=seed, items_per_cell=items_per_cell, blocks=blocks, repeats=repeats,
                pilot_pool=pilot_pool, formal_pool=formal_pool, calibration=calib, trials=trials)


def audio_path(run: str, pi: int, k: int, ytid: str) -> str:
    return os.path.join(B, "runs", "eval", tag_of(run), "audio", f"{pi:04d}_{ytid}_k{k}.wav")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "formal"], required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--items-per-cell", type=int, default=PILOT_ITEMS)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=None, help=f"default {PILOT_REPEATS} for pilot, 0 for formal")
    ap.add_argument("--target-lufs", default="auto",
                    help="'auto' = the loudest level every clip reaches without gain above its -1 dBTP headroom")
    ap.add_argument("--max-tp", type=float, default=-1.0, help="true-peak ceiling after the gain (dBTP)")
    ap.add_argument("--min-listen", type=float, default=10.0, help="seconds of each clip before answering")
    ap.add_argument("--format", choices=["mp3", "flac"], default="mp3",
                    help="mp3 = 320 kbit/s CBR (for a web page: every file the same size), flac = lossless 16 bit "
                         "(file sizes follow the content: not for a public page)")
    ap.add_argument("--submit-url", default="",
                    help="https endpoint that receives each finished session as a POST (config.js; editable later)")
    ap.add_argument("--split-json", default=os.path.join(B, "data", "musiccaps", "split_seed0.json"))
    ap.add_argument("--dry-run", action="store_true", help="print the selection and stop")
    ap.add_argument("--force", action="store_true", help="delete an existing --out first (its key is lost)")
    a = ap.parse_args()
    repeats = a.repeats if a.repeats is not None else (PILOT_REPEATS if a.stage == "pilot" else 0)
    sel = select(a.stage, a.seed, a.items_per_cell, a.blocks, repeats)
    if a.dry_run:
        print(json.dumps(sel, indent=1))
        return
    if not a.out:
        ap.error("--out is required unless --dry-run")
    if a.submit_url and not a.submit_url.startswith("https://"):
        ap.error("--submit-url must start with https://")
    ext = a.format
    if os.path.exists(a.out):
        if not a.force:
            raise SystemExit(f"{a.out} exists: a rebuild draws new clip ids (a new key). Use --force to replace it.")
        shutil.rmtree(a.out)

    import soundfile as sf
    from bs1770 import integrated_loudness, true_peak_db

    def gen_offset(run):
        p = os.path.join(B, "runs", "eval", tag_of(run), "args.json")
        try:
            return json.load(open(p)).get("seed_offset", 0)
        except (OSError, ValueError):
            raise SystemExit(f"{p} missing or broken: cannot check the seed offset of {tag_of(run)}")

    prompts = json.load(open(a.split_json, encoding="utf-8"))["test"][:N_PROMPTS]
    os.makedirs(a.out)
    # every distinct clip once: (run, pi, k)
    clips = {}
    for t in sel["trials"]:
        for run in (t["lc_run"], t["other_run"]):
            clips.setdefault((run, t["pi"], t["k"]), None)
    cal = sel["calibration"]
    clips.setdefault((cal["run"], cal["pi"], cal["k"]), None)
    offs = {run: gen_offset(run) for run in sorted({r for r, _, _ in clips})}
    if len(set(offs.values())) != 1 or not next(iter(offs.values())):
        raise SystemExit(f"every _L30 set needs the same secret non-zero seed offset (public seeds unblind the test); "
                         f"zero or mixed in: {sorted(r for r, o in offs.items() if not o)} / {len(set(offs.values()))} distinct")
    seed_offset = next(iter(offs.values()))
    ids = set()
    meas = {}
    order = sorted(clips)
    secrets.SystemRandom().shuffle(order)  # ids drawn in a random order: nothing about a run in id order
    for key in order:
        run, pi, k = key
        p = audio_path(run, pi, k, prompts[pi]["ytid"])
        x, fs = sf.read(p, dtype="float64", always_2d=True)
        while True:
            cid = secrets.token_hex(4)
            if cid not in ids:
                break
        ids.add(cid)
        clips[key] = cid
        meas[cid] = dict(run=run, tag=tag_of(run), pi=pi, k=k, gen_seed=100000 + 100 * pi + k + seed_offset,
                         ytid=prompts[pi]["ytid"], src=os.path.relpath(p, B),
                         src_sha256=sha256_file(p), fs=fs, n=len(x), lufs=integrated_loudness(x, fs), tp_db=true_peak_db(x))
        if not (np.isfinite(meas[cid]["lufs"]) and np.isfinite(meas[cid]["tp_db"])):
            raise SystemExit(f"clip {key} ({p}) is silent or broken: loudness {meas[cid]['lufs']}")
    shapes = {(m["fs"], m["n"]) for m in meas.values()}
    if len({f for f, _ in shapes}) != 1 or max(n for _, n in shapes) - min(n for _, n in shapes) > 0.01 * max(n for _, n in shapes):
        raise SystemExit(f"clips differ in sample rate or length (file sizes would tell them apart): {sorted(shapes)}")
    n_cut = min(n for _, n in shapes)  # every clip cut to one length: equal file sizes
    dur = n_cut / next(iter(shapes))[0]
    if a.min_listen > dur - 0.5:  # the page asks min(min_listen, duration - 0.5); keep that equal to min_listen
        raise SystemExit(f"--min-listen {a.min_listen} > clip length {dur:.2f} s - 0.5 s")
    if a.target_lufs == "auto":
        head = min(m["lufs"] + (a.max_tp - m["tp_db"]) for m in meas.values())
        target = float(np.floor(head * 2) / 2)  # round down to 0.5 LU
    else:
        target = float(a.target_lufs)

    blocks = sorted({t["block"] for t in sel["trials"]})
    bundle_dirs = {b: os.path.join(a.out, "bundle" if len(blocks) == 1 else f"bundle_b{b}") for b in blocks}
    for d in bundle_dirs.values():
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(os.path.join(d, "audio"))
    written = {}
    for key, cid in clips.items():
        m = meas[cid]
        x, fs = sf.read(os.path.join(B, m["src"]), dtype="float64", always_2d=True)
        x = x[:n_cut]
        m["n_used"] = n_cut
        g = 10 ** ((target - m["lufs"]) / 20)
        y = x * g
        m["gain_db"] = target - m["lufs"]
        m["lufs_out"] = integrated_loudness(y, fs)
        m["tp_out_db"] = true_peak_db(y)
        if m["tp_out_db"] > a.max_tp + 1e-6:
            raise SystemExit(f"clip {key} would peak at {m['tp_out_db']:.2f} dBTP > {a.max_tp}: lower --target-lufs")
        tmp = os.path.join(a.out, f".{cid}.{ext}")
        if ext == "mp3":
            sf.write(tmp, y, fs, format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="CONSTANT", compression_level=0.0)
        else:
            sf.write(tmp, y, fs, format="FLAC", subtype="PCM_16")
        z, fz = sf.read(tmp, dtype="float64", always_2d=True)  # what a listener's decoder gets
        m["file_lufs"] = integrated_loudness(z, fz)
        m["file_peak_db"] = float(20 * np.log10(np.abs(z).max() + 1e-12))
        m["file_bytes"] = os.path.getsize(tmp)
        if m["file_peak_db"] > -0.1:
            raise SystemExit(f"clip {key}: decoded {ext} peaks at {m['file_peak_db']:.2f} dBFS (clipping): lower --max-tp")
        written[cid] = tmp
    if ext == "mp3" and len({m["file_bytes"] for m in meas.values()}) != 1:
        raise SystemExit(f"mp3 sizes differ ({sorted({m['file_bytes'] for m in meas.values()})}): a size would mark a clip")

    def need(b):
        s = {clips[(cal["run"], cal["pi"], cal["k"])]}
        for t in sel["trials"]:
            if t["block"] == b:
                s |= {clips[(t["lc_run"], t["pi"], t["k"])], clips[(t["other_run"], t["pi"], t["k"])]}
        return s

    page = open(os.path.join(HERE, "listen_page.html"), encoding="utf-8").read()
    # the version names this build. Random, not a hash of the selection and ids: the selection is public
    # (seed), trials.js lists each trial's two ids, so such a hash would give the key away by brute force.
    version = secrets.token_hex(6)
    key_trials = {}
    for b, d in bundle_dirs.items():
        for cid in need(b):
            shutil.copyfile(written[cid], os.path.join(d, "audio", f"{cid}.{ext}"))
        rng = np.random.default_rng()  # only the default A/B order in trials.js; the page re-randomises it
        tr, pair_of = [], {}
        for t in sel["trials"]:  # originals come before their repeats
            if t["block"] != b:
                continue
            lc, ot = clips[(t["lc_run"], t["pi"], t["k"])], clips[(t["other_run"], t["pi"], t["k"])]
            if t["repeat_of"]:  # same default order as the original, so the page's swap of a repeat is real
                pair = pair_of[t["repeat_of"]]
            else:
                pair = [lc, ot] if rng.random() < 0.5 else [ot, lc]
                pair_of[t["id"]] = pair
            tr.append(dict(id=t["id"], prompt=prompts[t["pi"]]["caption"], a=pair[0], b=pair[1], repeat_of=t["repeat_of"]))
            key_trials[t["id"]] = dict(t, lc_clip=lc, other_clip=ot)
        cfg = dict(stage=a.stage, block=b, version=version, min_listen_s=a.min_listen, ext=ext,
                   calibration=clips[(cal["run"], cal["pi"], cal["k"])], trials=tr)
        with open(os.path.join(d, "trials.js"), "w", encoding="utf-8") as f:
            f.write("window.LISTEN = " + json.dumps(cfg, ensure_ascii=False, indent=1) + ";\n")
        with open(os.path.join(d, "config.js"), "w", encoding="utf-8") as f:  # the only file to edit after a build
            f.write("// Where finished sessions are sent (POST, JSON body); empty = listeners download a file instead.\n"
                    "window.LISTEN_SUBMIT_URL = " + json.dumps(a.submit_url) + ";\n")
        with open(os.path.join(d, "index.html"), "w", encoding="utf-8") as f:
            f.write(page)
    for p in written.values():
        os.remove(p)

    meas = dict(sorted(meas.items()))  # by id (random), not by run
    key = dict(stage=a.stage, version=version, seed=a.seed, target_lufs=target, max_tp=a.max_tp, min_listen_s=a.min_listen,
               format=ext, gen_ks=list(KS), gen_seed_offset=seed_offset, n_samples=n_cut, calibration=clips[(cal["run"], cal["pi"], cal["k"])], clips=meas,
               trials=key_trials)
    kp = os.path.join(a.out, "key.json")
    with open(kp, "w", encoding="utf-8") as f:
        json.dump(key, f, indent=1)
    with open(os.path.join(a.out, "key.sha256"), "w") as f:
        f.write(f"{sha256_file(kp)}  key.json\n")
    with open(os.path.join(a.out, "selection.json"), "w", encoding="utf-8") as f:
        json.dump(dict(sel, version=version), f, indent=1)
    with open(os.path.join(a.out, "loudness.json"), "w", encoding="utf-8") as f:
        json.dump({cid: {k: m[k] for k in ("lufs", "tp_db", "gain_db", "lufs_out", "tp_out_db", "file_lufs", "file_peak_db",
                                           "file_bytes")} for cid, m in meas.items()}, f, indent=1)
    lo = [m["lufs"] for m in meas.values()]
    fl = [m["file_lufs"] for m in meas.values()]
    print(f"[listen] stage={a.stage} version={version} trials={len(sel['trials'])} clips={len(meas)} "
          f"blocks={len(blocks)} target={target:.1f} LUFS (clips {min(lo):.1f}..{max(lo):.1f}) "
          f"max tp_out={max(m['tp_out_db'] for m in meas.values()):.2f} dBTP; {ext} files {min(fl):.2f}..{max(fl):.2f} LUFS, "
          f"max peak {max(m['file_peak_db'] for m in meas.values()):.2f} dBFS, "
          f"{sum(m['file_bytes'] for m in meas.values()) / 1e6:.1f} MB -> {a.out}")


if __name__ == "__main__":
    main()
