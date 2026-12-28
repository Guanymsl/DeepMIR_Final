"""X00_devset (owner: inference/eval): the dev set D100 (PREREG section 0) and its cached reference features.

Selection = the Expr4 test-reference pipeline of dataset.py, called function by function (no copy of a threshold):
    candidates  rows of the train-side pools (data.trainval_pools), minus every YouTube id of Expr4 train / val /
                test / human and every id that occurs in an excluded pool (data.excluded_pools); captions equal (after
                dataset.norm_caption) to an Expr4 train / val / test caption are also skipped (stricter, documented)
    order       sorted by (seed_for("expr4x_dev", ytid), ytid); candidates are taken in that order until n pass
    tests       dataset.classify_text (expr4_filter_v1) -> duplicate ytid / caption -> dataset._features (decode,
                dataset.audio_checks quality, pcm hash, HTDemucs vocal ratios) -> identical decoded audio ->
                near duplicate (dataset.fingerprint, corr > near_duplicate_corr) -> vocal thresholds 0.20 / 0.45
    shortfall   fewer than n passing candidates: all are used, the count is recorded, nothing is loosened
Outputs (private, never committed): $EXPR4_ROOT/ext/data/{dev.csv, dev_refs/<id>.wav (44.1 kHz stereo PCM_16, as the
Expr4 references), dev_filtering_report.md, cache/audio_features.json, LOCK_dev.json}. LOCK_dev.json is written last;
a present LOCK is verified and never rebuilt. Reference features (CLAP audio/text, VGGish, PaSST, M3) are cached in
$EXPR4_ROOT/ext/cache/dev_refs_<lock sha16>/ through the formal extractors (see ext/score.py).

The HTDemucs build needs `demucs` (not in the training / eval venvs): it runs in $EXPR4_PY_DATA when that is set and
the current interpreter cannot import demucs, with EXPR4_SPLITS_CSV, EXPR4_MUSICCAPS_AUDIO, EXPR4_HTDEMUCS_DIR set.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

DEV_COLS = ["sample_id", "split", "ytid", "start_s", "end_s", "caption", "aspect_list", "gen_prompt", "order", "pool",
            "reference_path", "reference_sha256"]
SALT = "expr4x_dev"
VERSION = 1


@dataclass
class DevPaths:
    dir: Path                 # dev.csv, dev_refs/, LOCK_dev.json, report, cache/
    cache: Path               # reference feature cache parent
    n: int                    # target size
    tag: str = "D100"

    @property
    def csv(self) -> Path:
        return self.dir / "dev.csv"

    @property
    def refs(self) -> Path:
        return self.dir / "dev_refs"

    @property
    def lock(self) -> Path:
        return self.dir / "LOCK_dev.json"

    @property
    def report(self) -> Path:
        return self.dir / "dev_filtering_report.md"


def dev_paths(cfg: dict, base: Path | None = None, n: int | None = None) -> DevPaths:
    """Formal D100: $EXPR4_ROOT/ext/data (+ ext/cache). A smoke dev set: base=<exp folder>/dev, n=2."""
    if base is None:
        return DevPaths(C.path(cfg, "ext", "data"), C.path(cfg, "ext", "cache"), int(n or 100), "D100")
    return DevPaths(Path(base), Path(base) / "cache", int(n or 2), f"D{int(n or 2)}")


# ---------------------------------------------------------------------------------------------------- lock
def _refs_sha(d: Path) -> tuple[str, int]:
    refs = sorted(Path(d).glob("*.wav"))
    return hashlib.sha256("\n".join(f"{p.name}:{C.sha256_file(p)}" for p in refs).encode()).hexdigest(), len(refs)


def verify_dev(paths: DevPaths) -> dict:
    """Raises unless LOCK_dev.json exists and dev.csv / every reference still has the locked sha256."""
    if not paths.lock.is_file():
        raise RuntimeError(f"{paths.lock.name} is missing (run X00_devset first)")
    lock = json.loads(paths.lock.read_text(encoding="utf-8"))
    rs, n = _refs_sha(paths.refs)
    bad = []
    if C.sha256_file(paths.csv) != lock["files"]["dev.csv"]:
        bad.append("dev.csv")
    if rs != lock["files"]["dev_refs/*"] or n != lock["counts"]["references"]:
        bad.append("dev_refs/*")
    rows = C.read_csv(paths.csv) if paths.csv.is_file() else []
    for r in rows:
        wp = paths.refs / Path(r["reference_path"]).name
        if not wp.is_file() or C.sha256_file(wp) != r["reference_sha256"]:
            bad.append(f"reference {r['sample_id']}")
    if len(rows) != lock["counts"]["dev"]:
        bad.append("dev.csv rows")
    if bad:
        raise RuntimeError(f"dev LOCK mismatch: {bad}")
    return lock


def lock_sha(paths: DevPaths) -> str:
    return C.sha256_file(paths.lock)


def load_dev(paths: DevPaths) -> list[dict]:
    verify_dev(paths)
    return C.read_csv(paths.csv)


# ---------------------------------------------------------------------------------------------------- selection
def _expr4_forbidden(cfg: dict) -> tuple[set, set, dict]:
    """ytids and normalised captions of Expr4 train / val / test / human (data LOCK verified first, read only)."""
    import dataset as DS
    lock = C.verify_lock(cfg)
    ids, caps, counts = set(), set(), {}
    for n in ("train", "val", "test", "human_test"):
        rows = C.read_csv(C.path(cfg, "data", f"{n}.csv"))
        counts[n] = len(rows)
        ids |= {r["ytid"] for r in rows if r.get("ytid")}
        if n != "human_test":
            caps |= {DS.norm_caption(r["caption"]) for r in rows}
    return ids, caps, {"expr4_rows": counts, "expr4_lock_sha256": lock["sha256"],
                       "expr4_lock_config": lock["lock"].get("config_sha256")}


def candidates(rows: list[dict], d: dict, forbid_ytids: set) -> tuple[list[dict], Counter]:
    """Train-side rows not forbidden and not in any excluded pool, in the fixed dev order."""
    st = Counter()
    excluded = set(d.get("excluded_pools") or [])
    excl_ids = {r["ytid"] for r in rows if r["pool"] in excluded}
    side = set(d["trainval_pools"])
    out = []
    for r in rows:
        if r["pool"] not in side:
            continue
        st["train_side_rows"] += 1
        if r["ytid"] in forbid_ytids:
            st["rej_expr4_split_ytid"] += 1
            continue
        if r["ytid"] in excl_ids:
            st["rej_excluded_pool_ytid"] += 1
            continue
        out.append(r)
    out.sort(key=lambda r: (C.seed_for(SALT, r["ytid"]), r["ytid"], str(r.get("start_s", ""))))
    st["candidates"] = len(out)
    return out, st


def select(cand: list[dict], d: dict, n: int, forbid_caps: set, feat, clip) -> tuple[list, Counter, list]:
    """The Expr4 test-reference loop over the dev candidates. feat(row) -> dataset._features record;
    clip(row) -> stereo float32 [2, N] at out_sr (dataset.load_clip). Returns ([(row, x, f)], step counts, log)."""
    import dataset as DS
    vt = d["vocal"]
    st, log = Counter(), []
    sel, seen_y, seen_c, seen_pcm, fps = [], set(), set(forbid_caps), set(), []
    for r in cand:
        if len(sel) >= n:
            break
        st["considered"] += 1
        dec = DS.classify_text(r["caption"], r["aspect_list"])
        if not dec["keep"]:
            st["rej_text"] += 1
            log.append(("text", ";".join(dec["reasons"])))
            continue
        nc = DS.norm_caption(r["caption"])
        if r["ytid"] in seen_y or nc in seen_c:
            st["rej_dup_source_or_caption"] += 1
            log.append(("dedupe", "duplicate_ytid_or_caption"))
            continue
        f = feat(r)
        if not f["decodable"]:
            st["rej_undecodable"] += 1
            log.append(("audio", "undecodable"))
            continue
        if not f["audio_ok"]:
            st["rej_audio_quality"] += 1
            log.append(("audio", ";".join(f["audio_reasons"])))
            continue
        if f["pcm_sha256"] in seen_pcm:
            st["rej_dup_audio"] += 1
            log.append(("dedupe", "identical_decoded_audio"))
            continue
        x = clip(r)
        fpv = DS.fingerprint(x, d)
        if any(float(fpv @ q) > d["near_duplicate_corr"] for q in fps):
            st["rej_near_dup_audio"] += 1
            log.append(("dedupe", "near_duplicate_audio"))
            continue
        if f["vocal_ratio"] >= vt["thr_global"] or f["vocal_ratio_window_max"] >= vt["thr_window"]:
            st["rej_vocal_stem"] += 1
            log.append(("vocal", "vocal_stem_energy"))
            continue
        seen_y.add(r["ytid"])
        seen_c.add(nc)
        seen_pcm.add(f["pcm_sha256"])
        fps.append(fpv)
        sel.append((r, x, f))
    st["accepted"] = len(sel)
    return sel, st, log


def _report(paths: DevPaths, stats: dict) -> str:
    s, c = stats["steps"], stats["candidates"]
    lines = [f"# Dev set {paths.tag} — filtering report", "",
             f"- Target {stats['n_target']}, accepted **{stats['n']}**" + (" (shortfall: all passing candidates used, "
                                                                          "thresholds not loosened)" if stats["shortfall"] else ""),
             f"- Filter {stats['filter_version']}, order seed_for(\"{SALT}\", ytid), HTDemucs weights sha256 "
             f"{str(stats['htdemucs_sha256'])[:16]}…",
             f"- Vocal thresholds: global {stats['thr_global']}, window {stats['thr_window']}", "",
             "| step | count |", "|---|---|"]
    for k, v in list(c.items()) + list(s.items()):
        lines.append(f"| {k} | {v} |")
    lines += ["", "Excluded: every YouTube id of Expr4 train / val / test / human, every id present in an excluded pool, "
              "captions equal to an Expr4 train / val / test caption. Ids are not listed in this report."]
    return "\n".join(lines) + "\n"


def build(cfg: dict, paths: DevPaths, log=print) -> dict:
    """Select, write the references, dev.csv, the report and finally LOCK_dev.json (in this order)."""
    import dataset as DS
    d = cfg["data"]
    env = d["env"]
    miss = [env[k] for k in ("splits_csv", "audio_dir", "htdemucs_dir") if not os.environ.get(env[k])]
    if miss:
        raise FileNotFoundError(f"dev set build needs {miss} set (MusicCaps metadata, audio archive, HTDemucs weights)")
    splits, audio_dir, wdir = (Path(os.environ[env[k]]) for k in ("splits_csv", "audio_dir", "htdemucs_dir"))
    rows = DS.read_csv(splits)
    forbid_y, forbid_c, ex = _expr4_forbidden(cfg)
    cand, cst = candidates(rows, d, forbid_y)
    paths.dir.mkdir(parents=True, exist_ok=True)
    (paths.dir / "cache").mkdir(exist_ok=True)
    cache_p = paths.dir / "cache" / "audio_features.json"
    cache = DS._load_cache(cache_p)
    sep = DS.VocalSeparator(wdir, d)
    t0 = time.time()
    n_feat = Counter()

    def feat(r):
        n_feat["computed" if r["ytid"] not in cache else "cached"] += 1
        f = DS._features(r, d, audio_dir, sep, cache)
        if n_feat["computed"] and n_feat["computed"] % 10 == 0:
            DS._save_cache(cache_p, cache)
        return f

    def clip(r):
        return DS.load_clip(audio_dir / f"{r['ytid']}.mp3", r["start_s"], r["end_s"], d)[0]
    sel, st, _ = select(cand, d, paths.n, forbid_c, feat, clip)
    DS._save_cache(cache_p, cache)
    log(f"dev selection: {len(sel)}/{paths.n} accepted from {st['considered']} considered ({time.time() - t0:.0f} s)")
    return write_dev(cfg, paths, sel, {"htdemucs_sha256": sep.weights_sha256, "candidates": dict(cst),
                                       "steps": dict(st), "features": dict(n_feat), "build_env": build_env(), **ex})


def build_env() -> dict:
    """Where the build ran (no paths, no user / host names)."""
    import platform
    import torch
    env = {"python": sys.version.split()[0], "platform": platform.system(), "machine": platform.machine(),
           "torch": torch.__version__, "htdemucs_device": "cpu",
           "code_sha256": {f: C.sha256_file(Path(__file__).resolve().parents[1] / f)
                           for f in ("ext/devset.py", "dataset.py", "common.py")}}
    try:
        import demucs
        env["demucs"] = getattr(demucs, "__version__", "?")
    except ImportError:
        pass
    return env


def write_dev(cfg: dict, paths: DevPaths, sel: list, info: dict) -> dict:
    """References (PCM_16 at out_sr), dev.csv, the report and LOCK_dev.json, in this order (the LOCK is last).
    sel: [(candidate row, stereo float32 [2, N], feature record with vocal_ratio)]."""
    import soundfile as sf
    import dataset as DS
    d = cfg["data"]
    if not sel:
        raise RuntimeError("no dev candidate passed the reference tests")
    paths.refs.mkdir(parents=True, exist_ok=True)
    for p in paths.refs.glob("*.wav"):
        p.unlink()
    out = []
    for i, (r, x, f) in enumerate(sel):
        sid = f"x_dev_{i:03d}"
        wp = paths.refs / f"{sid}.wav"
        sf.write(str(wp), x.T, d["out_sr"], subtype="PCM_16")
        out.append({"sample_id": sid, "split": "dev", "ytid": r["ytid"], "start_s": r["start_s"], "end_s": r["end_s"],
                    "caption": r["caption"], "aspect_list": r["aspect_list"], "gen_prompt": r["caption"], "order": i,
                    "pool": r["pool"], "reference_path": C.rel(cfg, wp), "reference_sha256": C.sha256_file(wp)})
    C.write_csv(paths.csv, out, DEV_COLS)
    vr = [f["vocal_ratio"] for _, _, f in sel]
    stats = {"n": len(out), "n_target": paths.n, "shortfall": len(out) < paths.n, "filter_version": DS.FILTER_VERSION,
             "htdemucs_sha256": info.get("htdemucs_sha256"), "thr_global": d["vocal"]["thr_global"],
             "thr_window": d["vocal"]["thr_window"], "candidates": info.get("candidates", {}),
             "steps": info.get("steps", {}), "features": info.get("features", {}),
             "accepted_vocal_global_max": round(float(max(vr)), 4)}
    paths.report.write_text(_report(paths, stats), encoding="utf-8")
    rs, n_refs = _refs_sha(paths.refs)
    extra = {k: v for k, v in info.items() if k.startswith("expr4_")}
    lock = {"version": VERSION, "tag": paths.tag, "order_salt": SALT, "filter_version": DS.FILTER_VERSION,
            "data_config_sha256": DS.cfg_fingerprint(d), "htdemucs_sha256": info.get("htdemucs_sha256"),
            "counts": {"dev": len(out), "references": n_refs, "target": paths.n}, "shortfall": len(out) < paths.n,
            "files": {"dev.csv": C.sha256_file(paths.csv), "dev_refs/*": rs}, "stats": stats, **extra,
            "build_env": info.get("build_env"),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    C.write_json(paths.lock, lock)
    return lock


def derive_dev(cfg: dict, src: DevPaths, dst: DevPaths, log=print) -> dict:
    """dst = the first dst.n prompts of the verified dev set src (same references, linked; own dev.csv and LOCK).
    Used by XS_smoke on the cluster, where HTDemucs is not installed: no selection is re-run."""
    from ext import score as S
    slock = verify_dev(src)
    rows = sorted(C.read_csv(src.csv), key=lambda r: int(r["order"]))[:dst.n]
    dst.refs.mkdir(parents=True, exist_ok=True)
    for p in dst.refs.glob("*.wav"):
        p.unlink()
    out = []
    for r in rows:
        wp = dst.refs / Path(r["reference_path"]).name
        S._link(src.refs / wp.name, wp)
        out.append({**r, "reference_path": C.rel(cfg, wp), "reference_sha256": C.sha256_file(wp)})
    C.write_csv(dst.csv, out, DEV_COLS)
    rs, n_refs = _refs_sha(dst.refs)
    dst.report.write_text(f"# Dev set {dst.tag}\n\nFirst {len(out)} prompts of the locked {slock.get('tag')} "
                          f"(LOCK_dev sha256 {lock_sha(src)[:16]}); no selection re-run.\n", encoding="utf-8")
    lock = {k: slock.get(k) for k in ("version", "order_salt", "filter_version", "data_config_sha256", "htdemucs_sha256",
                                      "build_env")}
    lock.update(tag=dst.tag, counts={"dev": len(out), "references": n_refs, "target": dst.n},
                shortfall=len(out) < dst.n, files={"dev.csv": C.sha256_file(dst.csv), "dev_refs/*": rs},
                derived_from={"tag": slock.get("tag"), "lock_sha256": lock_sha(src)},
                written=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    C.write_json(dst.lock, lock)
    log(f"dev set {dst.tag}: first {len(out)} prompts of the locked {slock.get('tag')}")
    return verify_dev(dst)


def _has_demucs() -> bool:
    try:
        import demucs  # noqa: F401
        return True
    except ImportError:
        return False


def ensure_dev(cfg: dict, paths: DevPaths, log=print) -> dict:
    """The locked dev set: verified if present, else built (in $EXPR4_PY_DATA when this python lacks demucs)."""
    if paths.lock.is_file():
        lock = verify_dev(paths)
        log(f"{paths.lock.name} present and verified ({lock['counts']['dev']} prompts)")
        return lock
    py = os.environ.get("EXPR4_PY_DATA")
    if not _has_demucs() and py and Path(py).resolve() != Path(sys.executable).resolve():
        paths.dir.mkdir(parents=True, exist_ok=True)
        tmp = paths.dir / "_cfg_devset.json"
        tmp.write_text(json.dumps({"cfg": cfg, "dir": str(paths.dir), "cache": str(paths.cache), "n": paths.n,
                                   "tag": paths.tag}, default=str), encoding="utf-8")
        log(f"building the dev set in $EXPR4_PY_DATA ({py})")
        r = subprocess.run([py, str(Path(__file__).resolve()), "build", "--job", str(tmp)], check=False)
        if r.returncode != 0:
            raise RuntimeError(f"dev set build failed in $EXPR4_PY_DATA (exit {r.returncode})")
        return verify_dev(paths)
    if not _has_demucs():
        raise ModuleNotFoundError("the dev set build needs demucs (HTDemucs): set $EXPR4_PY_DATA to a python with "
                                  "demucs, soundfile, scipy, safetensors")
    build(cfg, paths, log)
    return verify_dev(paths)


# ---------------------------------------------------------------------------------------------------- features
def prompts_of(dev: list[dict]) -> dict:
    return {r["sample_id"]: {"caption": r["caption"], "gen_prompt": r["gen_prompt"]} for r in dev}


def ensure_refs(cfg: dict, paths: DevPaths, dev: list[dict] | None = None, *, m3: bool = True, log=print,
                reward=None) -> dict:
    """Reference features of the locked dev set (all prompts, cached once; a subset view is returned for `dev`):
    {ids, index, prompts, vggish [n,10,128], passt_logits [n,527], clap_audio, clap_text, m3 (raw caption), meta}."""
    from ext import run_flags
    from ext import score as S
    lock = verify_dev(paths)
    full = C.read_csv(paths.csv)
    vdir = paths.cache / f"dev_refs_{lock_sha(paths)[:16]}"
    ids = [r["sample_id"] for r in full]
    srcs = [C.root(cfg) / r["reference_path"] for r in full]
    ec = S.E().C.eval_cfg(cfg)
    caps = [r[ec["clap"]["text_column"]] for r in full]
    f = S.extract_view(cfg, vdir, "reference", ids, srcs, caps, clap=True, av=True, log=log)
    out = {"ids": ids, "index": {i: j for j, i in enumerate(ids)}, "prompts": prompts_of(full),
           "vggish": f["vggish"], "passt_logits": f["passt_logits"], "clap_audio": f["clap_audio"],
           "clap_text": f["clap_text"], "clap": S.E().cosine_rows(f["clap_audio"], f["clap_text"]),
           "meta": {"lock_sha256": lock_sha(paths), "tag": paths.tag, "n": len(ids), "view": C.rel(cfg, vdir)}}
    if m3:
        rows = [{"model": "reference", "prompt_id": i, "k": 0, "cfg_scale": "", "steps": "", "path": r["reference_path"],
                 "sha256": r["reference_sha256"]} for i, r in zip(ids, full)]
        own = reward is None
        if own:
            import reward as RW
            reward = RW.build_reward(cfg, mock=run_flags(cfg)["mock_rm"])
        try:
            out["m3"] = S.m3_scores(cfg, rows, [r["gen_prompt"] for r in full], vdir, reward, log)
            out["meta"]["reward"] = reward.info()
        finally:
            if own:
                reward.close()
    if dev is not None and [r["sample_id"] for r in dev] != ids:
        keep = [out["index"][r["sample_id"]] for r in dev]
        for k in ("vggish", "passt_logits", "clap_audio", "clap_text", "clap", "m3"):
            if k in out:
                out[k] = out[k][keep]
        out["ids"] = [r["sample_id"] for r in dev]
        out["index"] = {i: j for j, i in enumerate(out["ids"])}
        out["prompts"] = prompts_of(dev)
    return out


# ---------------------------------------------------------------------------------------------------- handler
def run(cfg: dict, exp: dict, out: Path, log) -> dict:
    """X00_devset: build (or verify) D100 + LOCK_dev, then cache the reference features and M3 scores."""
    from ext import check, is_limited, result
    n = int(exp.get("n", 100))
    if is_limited(cfg):
        lp = cfg["ext_run"].get("limit_prompts")
        paths = dev_paths(cfg, Path(out) / "dev_limited", n=int(lp or 2))
        log(f"limited run: dev set of {paths.n} under {C.rel(cfg, paths.dir)} (the formal D100 is not touched)")
    else:
        paths = dev_paths(cfg, n=n)
    verify_only = str(exp.get("build", "")) == "local_only" and not is_limited(cfg)
    if verify_only:
        if not paths.lock.is_file():
            raise FileNotFoundError(f"{C.rel(cfg, paths.lock)} is missing: D100 is built off-cluster (CPU, HTDemucs, "
                                    "ext/devset.py build) and uploaded; X00 only verifies it, it never runs HTDemucs")
        lock = verify_dev(paths)
        log(f"verify-only: {paths.lock.name} and every reference sha256 verified ({lock['counts']['dev']} prompts)")
    else:
        lock = ensure_dev(cfg, paths, log)
    refs = ensure_refs(cfg, paths, log=log)
    failed, notes = [], []
    n_dev = int(lock["counts"]["dev"])
    be = lock.get("build_env") or {}
    if verify_only:
        notes.append(f"verify-only: D100 was built off-cluster on CPU with the same code (ext/devset.py build; "
                     f"python {be.get('python')}, {be.get('platform')}, torch {be.get('torch')}, demucs "
                     f"{be.get('demucs')}, HTDemucs weights sha256 {str(lock.get('htdemucs_sha256'))[:16]}); "
                     "HTDemucs was not run here")
    if lock.get("shortfall"):
        notes.append(f"dev shortfall: {n_dev} of {paths.n} passed; all used, thresholds not loosened")
    check(failed, "lock_counts", n_dev == lock["counts"]["references"] == len(refs["ids"]))
    check(failed, "features_finite", all(np.isfinite(refs[k]).all() for k in ("vggish", "passt_logits", "clap_audio", "m3")))
    summary = {"n": n_dev, "target": paths.n, "shortfall": bool(lock.get("shortfall")),
               "pass_rates": lock.get("stats", {}).get("steps"), "candidates": lock.get("stats", {}).get("candidates"),
               "ref_m3_mean": float(np.mean(refs["m3"])), "ref_clap_mean": float(np.mean(refs["clap"])),
               "lock_sha256": refs["meta"]["lock_sha256"], "reference_view": refs["meta"]["view"],
               "verify_only": verify_only, "build_env": be, "htdemucs_sha256": lock.get("htdemucs_sha256")}
    C.write_json(Path(out) / "devset_summary.json", summary)
    expected = {"dev_prompts": n_dev if lock.get("shortfall") else paths.n, "references": n_dev, "ref_features": n_dev,
                "ref_m3": n_dev}
    counts = {"dev_prompts": n_dev, "references": int(lock["counts"]["references"]), "ref_features": len(refs["ids"]),
              "ref_m3": int(np.isfinite(refs["m3"]).sum())}
    return result(counts, expected, failed, notes, outputs=[paths.lock, paths.csv, Path(out) / "devset_summary.json"],
                  dev=summary)


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="dev set build (used by ensure_dev in $EXPR4_PY_DATA)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--job", required=True)
    a = ap.parse_args(argv)
    job = json.loads(Path(a.job).read_text(encoding="utf-8"))
    paths = DevPaths(Path(job["dir"]), Path(job["cache"]), int(job["n"]), job["tag"])
    build(job["cfg"], paths, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    _main()
