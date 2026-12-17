"""Expr4 extension scoring (owner: inference/eval): score_set, evd, paired (PREREG section 0, EVD).

Everything that defines a metric is reused from the formal modules, never copied:
  * CLAP, VGGish, PaSST features: eval.extract_clap / eval.extract_av through eval._dispatch (same checkpoints, sha256
    pins, preparation = mono mean, DC removal, torchaudio resampling, 10-s truncate / pad; same environments
    $EXPR4_PY_CLAP / $EXPR4_PY_AV) and eval's own feature cache (keyed by ids, wav sha256 and evaluator identity).
    The extractors read <root>/data/test.csv and <root>/outputs/<group>/<id>.wav; we give them an "eval view": a
    small folder under the experiment (or ext/cache) whose data/test.csv and outputs/g/ (hard links, else symlinks,
    else copies of the clips) look like a formal tree. Their cache therefore lands inside the view, never in
    $EXPR4_ROOT/eval.
  * CLAP score = eval.cosine_rows(audio, text of the ORIGINAL caption); KL = eval.kl_softmax_pairs(reference logits
    of the same prompt, clip logits); FAD = eval.frechet_distance of pooled VGGish frames (eval.ClipStats), set level
    only, against the references of the group's prompts, with a prompt bootstrap (resample prompts, the same draw for
    generated and reference frames, as eval.compute_metrics does); spectral = eval.spectral_metrics on the channel
    mean at the clip's own rate; bootstrap CIs = eval.boot_mean_ci.
  * M3: reward.build_reward(cfg) (the frozen subprocess server, raw caption = gen_prompt), or MockReward for
    --mock-rm plumbing runs. Scores are cached per clip in m3_cache.csv keyed by (wav sha256, text sha256, reward
    identity), so a restarted job never rescores and a mock score can never stand in for an M3 score.

Outputs in out_dir: per_clip.csv (contract columns + block), set_metrics.json ({group_key: {n, means, ci95, fad,
fad_ci95, ...}}), score_meta.json (protocol, reward identity, views), _features.npz (internal: every per-clip feature,
manifest order) and, with embeddings=True, embeddings.npz (CLAP audio, VGGish frame mean and frames, PaSST
probabilities and logits; for X06 / X02 diversity).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

import common as C

PER_CLIP = ["prompt_id", "k", "model", "cfg_scale", "steps", "m3", "clap", "kl_passt", "centroid_hz", "rolloff85_hz",
            "hf_ratio", "bw30_hz", "peak", "rms", "silent", "gen_seconds", "block", "path", "sha256"]
SPECTRAL = ("centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz")
MEAN_METRICS = ("m3", "clap", "kl_passt") + SPECTRAL + ("peak", "rms", "silent", "gen_seconds")
ALL_METRICS = ("m3", "clap", "kl", "fad", "spectral")
M3_CACHE = ["key", "sha256", "text_sha256", "reward_id", "m3"]
VIEW_CHUNK = 1200          # clips per eval view (bounds the work redone after an interruption)


# ---------------------------------------------------------------------------------------------------- small helpers
def E():
    import eval as _E
    return _E


def clip_key(r: dict) -> str:
    return f"{r['model']}|cfg{float(r['cfg_scale']):g}|s{int(r['steps'])}|{r['prompt_id']}|k{int(r['k'])}" \
        if str(r.get("cfg_scale", "")) not in ("", "None") else f"{r['model']}|{r['prompt_id']}|k{int(r['k'])}"


def group_key(r: dict, group_by) -> str:
    parts = []
    for g in group_by:
        v = r.get(g, "")
        if g == "cfg_scale" and str(v) not in ("", "None"):
            v = f"cfg{float(v):g}"
        elif g == "steps" and str(v) not in ("", "None"):
            v = f"s{int(v)}"
        parts.append(str(v))
    return "|".join(parts)


def boot_cfg(cfg: dict) -> dict:
    ec = E().C.eval_cfg(cfg)
    return dict(ec["bootstrap"])


def reward_id(reward) -> str:
    return hashlib.sha256(C.canonical(reward.info())).hexdigest()


def load_wave(p) -> tuple[np.ndarray, int]:
    """[C, N] float32 and the sample rate (read only)."""
    import soundfile as sf
    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
    return np.ascontiguousarray(x.T), int(sr)


def wave_stats(x: np.ndarray, silent_peak: float) -> dict:
    peak = float(np.abs(x).max()) if x.size else 0.0
    return {"peak": peak, "rms": float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0,
            "silent": int(peak < silent_peak)}


def _link(src: Path, dst: Path) -> None:
    """dst = the same bytes as src: hard link, else symlink, else copy. An existing identical dst is kept."""
    src, dst = Path(src), Path(dst)
    if dst.exists() or dst.is_symlink():
        try:
            if os.path.samefile(src, dst):
                return
        except OSError:
            pass
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(os.path.abspath(src), dst)
        except OSError:
            shutil.copyfile(src, dst)


# ---------------------------------------------------------------------------------------------------- eval views
def view_cfg(cfg: dict, vroot: Path, n: int) -> dict:
    """A config the formal extractors accept for a view folder: eval section with group 'g', no LOCK."""
    ev = json.loads(json.dumps(cfg.get("eval") or {}, default=str))
    ev.update(n_prompts=int(n), require_lock=False)
    ev["models"] = dict(ev.get("models") or {}, g={"label": "ext clips", "short": "g", "method": None})
    return {"root": str(Path(vroot).resolve()), "eval": ev}


def build_view(vroot: Path, group: str, ids: list[str], srcs: list[Path], captions: list[str]) -> None:
    """data/test.csv (sample_id, caption) + the clips as <group dir>/<id>.wav; stale wavs are removed."""
    vroot = Path(vroot)
    gdir = vroot / ("data/references" if group == "reference" else f"outputs/{group}")
    gdir.mkdir(parents=True, exist_ok=True)
    keep = set(ids)
    for p in gdir.glob("*.wav"):
        if p.stem not in keep:
            p.unlink()
    for i, s in zip(ids, srcs):
        _link(s, gdir / f"{i}.wav")
    C.write_csv(vroot / "data" / "test.csv",
                [{"sample_id": i, "split": "ext_view", "caption": c, "gen_prompt": c} for i, c in zip(ids, captions)],
                ["sample_id", "split", "caption", "gen_prompt"])


def extract_view(cfg: dict, vroot: Path, group: str, ids, srcs, captions, *, clap=True, av=True, log=print) -> dict:
    """Formal feature extraction of one view; returns the cached arrays (clap/text/av) in id order."""
    Ev = E()
    build_view(vroot, group, ids, srcs, captions)
    vcfg = view_cfg(cfg, vroot, len(ids))
    out = {}
    t0 = time.time()
    if clap:
        Ev._dispatch(vcfg, "clap", list(ids), list(captions), [group])
        d = Ev.cache_dir(vcfg, "clap")
        out["clap_audio"] = np.load(d / f"{group}.npz")["audio_emb"]
        out["clap_text"] = np.load(d / "text.npz")["text_emb"]
    if av:
        Ev._dispatch(vcfg, "av", list(ids), list(captions), [group])
        z = np.load(Ev.cache_dir(vcfg, "av") / f"{group}.npz")
        out["vggish"], out["passt_logits"] = z["vggish"], z["passt_logits"]
    for k, v in out.items():
        if len(v) != len(ids):
            raise RuntimeError(f"view {vroot.name}: {k} has {len(v)} rows for {len(ids)} clips")
        if not np.isfinite(v).all():
            raise FloatingPointError(f"view {vroot.name}: non-finite {k}")
    log(f"features of {len(ids)} clips ({group}, clap={clap}, av={av}) in {time.time() - t0:.0f} s")
    return out


# ---------------------------------------------------------------------------------------------------- M3
def m3_scores(cfg: dict, rows: list[dict], texts: list[str], out_dir: Path, reward, log=print, batch: int = 8) -> np.ndarray:
    """M3 per clip, cached in out_dir/m3_cache.csv (keyed by wav sha256, text sha256, reward identity)."""
    rid = reward_id(reward)
    cache_p = Path(out_dir) / "m3_cache.csv"
    have = {}
    if cache_p.is_file():
        for r in C.read_csv(cache_p):
            if r.get("reward_id") == rid and r.get("m3") not in (None, ""):
                have[(r["sha256"], r["text_sha256"])] = float(r["m3"])
    out = np.full(len(rows), np.nan)
    todo = []
    for i, (r, t) in enumerate(zip(rows, texts)):
        k = (r["sha256"], C.sha256_text(t))
        if k in have:
            out[i] = have[k]
        else:
            todo.append(i)
    if todo:
        import torch
        log(f"M3: scoring {len(todo)} clips ({len(rows) - len(todo)} cached)")
        groups: dict = {}
        for i in todo:
            x, sr = load_wave(C.root(cfg) / rows[i]["path"])
            groups.setdefault((sr, x.shape), []).append((i, x))
        for (sr, _), lst in groups.items():
            for b0 in range(0, len(lst), batch):
                part = lst[b0:b0 + batch]
                s = reward.score(torch.from_numpy(np.stack([x for _, x in part])), sr, [texts[i] for i, _ in part])
                s = np.asarray(s, np.float64).reshape(-1)
                if s.shape != (len(part),) or not np.isfinite(s).all():
                    raise FloatingPointError(f"reward returned {s!r}")
                for (i, _), v in zip(part, s):
                    out[i] = float(v)
                    C.append_csv(cache_p, {"key": clip_key(rows[i]), "sha256": rows[i]["sha256"],
                                           "text_sha256": C.sha256_text(texts[i]), "reward_id": rid, "m3": float(v)},
                                 M3_CACHE)
    return out


# ---------------------------------------------------------------------------------------------------- statistics
def _prompt_means(values: np.ndarray, pids: list[str]) -> np.ndarray:
    """Mean per prompt (prompt order of first appearance), NaN-aware; prompts with no finite value are dropped."""
    order, acc = [], {}
    for v, p in zip(values, pids):
        if p not in acc:
            acc[p] = []
            order.append(p)
        if v is not None and np.isfinite(v):
            acc[p].append(float(v))
    return np.array([np.mean(acc[p]) for p in order if acc[p]], np.float64)


def mean_ci(values, pids, bs: dict) -> tuple[float, list | None, int]:
    v = _prompt_means(np.asarray(values, np.float64), list(pids))
    if not len(v):
        return float("nan"), None, 0
    ci = E().boot_mean_ci(v, int(bs["n"]), int(bs["seed"])) if len(v) > 1 else None
    return float(v.mean()), ci, int(len(v))


def fad_set(gen_frames: np.ndarray, gen_pids: list[str], ref: dict, bs: dict, ddof: int = 1) -> dict:
    """FAD (set level) of the clips against the references of the same prompts; prompt bootstrap CI (eval's form)."""
    Ev = E()
    uniq = list(dict.fromkeys(gen_pids))
    ri = [ref["index"][p] for p in uniq]
    rf = ref["vggish"][ri]
    gf = np.asarray(gen_frames, np.float64)
    d = Ev.fad_diagnostics(gf.reshape(-1, gf.shape[-1]), rf.reshape(-1, rf.shape[-1]).astype(np.float64), ddof)
    val = max(d["fad"], 0.0) if d["fad"] > -1e-6 else d["fad"]
    gstats, rstats = Ev.ClipStats(list(gf)), Ev.ClipStats(list(rf))
    clips_of = {p: [i for i, q in enumerate(gen_pids) if q == p] for p in uniq}
    rng = np.random.default_rng(int(bs["seed"]))
    vals = []
    for _ in range(int(bs["fad_n"])):
        pick = rng.integers(0, len(uniq), len(uniq))
        gi = np.concatenate([clips_of[uniq[j]] for j in pick]).astype(int)
        vals.append(Ev.frechet_distance(*gstats.stats(gi), *rstats.stats(pick)))
    vals = np.array(vals)
    return {"fad": val, "fad_ci95": [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))],
            "fad_bootstrap_n": int(bs["fad_n"]), "fad_diagnostics": d, "_boot": vals}


def fad_paired(fa: np.ndarray, pa: list[str], fb: np.ndarray, pb: list[str], ref: dict, bs: dict) -> dict:
    """FAD(a) - FAD(b) on the prompts both sets share, with one prompt bootstrap applied to a, b and the references."""
    Ev = E()
    shared = [p for p in dict.fromkeys(pa) if p in set(pb)]
    ia = {p: [i for i, q in enumerate(pa) if q == p] for p in shared}
    ib = {p: [i for i, q in enumerate(pb) if q == p] for p in shared}
    sa = Ev.ClipStats(list(np.asarray(fa, np.float64)))
    sb = Ev.ClipStats(list(np.asarray(fb, np.float64)))
    rs = Ev.ClipStats(list(ref["vggish"][[ref["index"][p] for p in shared]].astype(np.float64)))
    full = np.arange(len(shared))

    def one(pick):
        ga = np.concatenate([ia[shared[j]] for j in pick]).astype(int)
        gb = np.concatenate([ib[shared[j]] for j in pick]).astype(int)
        r = rs.stats(pick)
        return Ev.frechet_distance(*sa.stats(ga), *r) - Ev.frechet_distance(*sb.stats(gb), *r)
    rng = np.random.default_rng(int(bs["seed"]))
    vals = np.array([one(rng.integers(0, len(shared), len(shared))) for _ in range(int(bs["fad_n"]))])
    return {"diff": float(one(full)), "ci95": [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))],
            "n_prompts": len(shared), "direction": "a - b"}


def diversity_by_prompt(emb: np.ndarray, pids: list[str]) -> dict:
    """{prompt: mean pairwise 1 - cos of the CLAP audio embeddings of its clips} for prompts with K >= 2 clips."""
    out = {}
    for p in dict.fromkeys(pids):
        idx = [i for i, q in enumerate(pids) if q == p]
        if len(idx) < 2:
            continue
        e = np.asarray(emb[idx], np.float64)
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        iu = np.triu_indices(len(idx), 1)
        out[p] = float(np.mean(1.0 - (e @ e.T)[iu]))
    return out


def diversity(emb: np.ndarray, pids: list[str]) -> dict:
    """PREREG: per prompt with K >= 2 clips, mean pairwise 1 - cos of the CLAP audio embeddings; mean over prompts."""
    per = diversity_by_prompt(emb, pids)
    return {"diversity": float(np.mean(list(per.values()))) if per else None, "diversity_prompts": len(per),
            "diversity_per_prompt": per}


def paired(per_clip_a, per_clip_b, metric: str, *, n_boot: int | None = None, seed: int | None = None) -> dict:
    """Paired difference a - b of one per-clip metric over clips with the same (prompt_id, k): mean diff, 95 %
    bootstrap CI over prompts (k-clips of a prompt are averaged first), share of positive differences.
    per_clip_*: list of row dicts or a path to a per_clip.csv (already filtered to one group each)."""
    rows_a = C.read_csv(per_clip_a) if isinstance(per_clip_a, (str, Path)) else list(per_clip_a)
    rows_b = C.read_csv(per_clip_b) if isinstance(per_clip_b, (str, Path)) else list(per_clip_b)

    def val(r):
        v = r.get(metric)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None
    b = {(r["prompt_id"], int(r["k"])): val(r) for r in rows_b}
    d, pids = [], []
    for r in rows_a:
        key = (r["prompt_id"], int(r["k"]))
        va, vb = val(r), b.get(key)
        if key in b and va is not None and vb is not None:
            d.append(va - vb)
            pids.append(r["prompt_id"])
    if not d:
        return {"metric": metric, "n_pairs": 0, "n_prompts": 0, "mean_diff": None, "ci95": None,
                "share_positive": None, "direction": "a - b"}
    d = np.array(d)
    pm = _prompt_means(d, pids)
    n_boot = int(n_boot or 10000)
    ci = E().boot_mean_ci(pm, n_boot, int(seed if seed is not None else 20261216)) if len(pm) > 1 else None
    return {"metric": metric, "n_pairs": int(len(d)), "n_prompts": int(len(pm)), "mean_diff": float(pm.mean()),
            "ci95": ci, "share_positive": float((d > 0).mean()), "direction": "a - b"}


# ---------------------------------------------------------------------------------------------------- score_set
def _read_manifest(cfg: dict, manifest) -> list[dict]:
    rows = [r for r in C.read_csv(manifest) if r.get("path") and r.get("sha256")]
    bad = []
    for r in rows:
        p = C.root(cfg) / r["path"]
        if not p.is_file() or C.sha256_file(p) != r["sha256"]:
            bad.append(r["path"])
    if bad:
        raise RuntimeError(f"{len(bad)} manifest clips are missing or differ from their sha256, e.g. {bad[:3]}")
    return rows


def score_set(cfg, manifest: Path, out_dir: Path, *, refs: dict | None, metrics=("m3", "clap", "kl", "fad", "spectral"),
              embeddings: bool = False, group_by=("model", "cfg_scale", "steps"), prompts: dict | None = None,
              reward=None, log=None) -> dict:
    """Per-clip CSV (per_clip.csv) + per-group set_metrics.json (means, 95 % bootstrap CIs, FAD with a prompt-bootstrap
    CI against refs). Same checkpoints, preprocessing and definitions as eval.py; M3 via reward.build_reward (frozen).

    refs: devset.load_refs(...) = {"ids", "index", "prompts", "vggish", "passt_logits", ...}; needed for kl / fad.
    prompts: {prompt_id: {"caption", "gen_prompt"}} (default: refs["prompts"]). The M3 text is gen_prompt (the text
    the generator received), the CLAP text the original caption (eval.clap.text_column)."""
    from ext import run_flags
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out_dir / "score.log")
    metrics = tuple(metrics)
    unknown = set(metrics) - set(ALL_METRICS)
    if unknown:
        raise ValueError(f"unknown metrics {unknown}")
    if ("kl" in metrics or "fad" in metrics) and not refs:
        raise ValueError("kl / fad need reference features (refs)")
    prompts = prompts or (refs or {}).get("prompts")
    if not prompts:
        raise ValueError("score_set needs the prompt texts (prompts= or refs['prompts'])")
    rows = _read_manifest(cfg, manifest)
    if not rows:
        raise RuntimeError(f"{manifest} lists no clips")
    t0 = time.time()
    bs = boot_cfg(cfg)
    ec = E().C.eval_cfg(cfg)
    silent_peak = float(cfg["train"]["guards"]["silent_peak"])
    pids = [r["prompt_id"] for r in rows]
    gen_texts = [prompts[p]["gen_prompt"] for p in pids]
    clap_texts = [prompts[p][ec["clap"]["text_column"]] for p in pids]
    per = [{k: r.get(k, "") for k in ("prompt_id", "k", "model", "cfg_scale", "steps", "gen_seconds", "block", "path",
                                       "sha256")} for r in rows]
    # --- waveform statistics and spectral diagnostics (eval.spectral_metrics on the channel mean, own rate)
    for p, r in zip(per, rows):
        x, sr = load_wave(C.root(cfg) / r["path"])
        p.update(wave_stats(x, silent_peak))
        if "spectral" in metrics:
            p.update(E().spectral_metrics(x.mean(axis=0), sr, ec["spectral"]))
    # --- M3
    rinfo = None
    if "m3" in metrics:
        own = reward is None
        if own:
            import reward as RW
            reward = RW.build_reward(cfg, mock=run_flags(cfg)["mock_rm"])
        try:
            rinfo = reward.info()
            s = m3_scores(cfg, rows, gen_texts, out_dir, reward, log)
        finally:
            if own:
                reward.close()
        for p, v in zip(per, s):
            p["m3"] = float(v)
    # --- CLAP / VGGish / PaSST through eval views
    feats = {}
    need_clap, need_av = "clap" in metrics, ("kl" in metrics or "fad" in metrics or embeddings)
    if need_clap or need_av:
        chunks = [list(range(i, min(i + VIEW_CHUNK, len(rows)))) for i in range(0, len(rows), VIEW_CHUNK)]
        parts = []
        for ci, idx in enumerate(chunks):
            parts.append(extract_view(cfg, out_dir / "evalview" / f"v{ci:03d}", "g", [f"c{j:05d}" for j in range(len(idx))],
                                      [C.root(cfg) / rows[i]["path"] for i in idx], [clap_texts[i] for i in idx],
                                      clap=need_clap or embeddings, av=need_av, log=log))
        for k in parts[0]:
            feats[k] = np.concatenate([q[k] for q in parts])
    if "clap_audio" in feats:
        c = E().cosine_rows(feats["clap_audio"], feats["clap_text"])
        for p, v in zip(per, c):
            p["clap"] = float(v)
    if "kl" in metrics:
        ri = np.array([refs["index"][q] for q in pids])
        kl = E().kl_softmax_pairs(refs["passt_logits"][ri], feats["passt_logits"])
        for p, v in zip(per, kl):
            p["kl_passt"] = float(v)
    # --- groups
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(per):
        groups.setdefault(group_key(p, group_by), []).append(i)
    sets = {}
    for g, idx in groups.items():
        gp = [pids[i] for i in idx]
        ent = {"n": len(idx), "n_prompts": len(set(gp)), "means": {}, "ci95": {}, "n_prompts_finite": {}}
        for m in MEAN_METRICS:
            vals = [per[i].get(m) for i in idx]
            if all(v in (None, "") for v in vals):
                continue
            vals = [float(v) if v not in (None, "") else float("nan") for v in vals]
            mean, ci, n = mean_ci(vals, gp, bs)
            ent["means"][m], ent["ci95"][m], ent["n_prompts_finite"][m] = mean, ci, n
        if "fad" in metrics:
            f = fad_set(feats["vggish"][idx], gp, refs, bs, int(ec["fad"]["covariance_ddof"]))
            f.pop("_boot")
            ent.update(f)
        else:
            ent.update(fad=None, fad_ci95=None)
        if "clap_audio" in feats and len(gp) > len(set(gp)):
            ent.update(diversity(feats["clap_audio"][idx], gp))
        sets[g] = ent
    C.write_csv(out_dir / "per_clip.csv", per, PER_CLIP)
    C.write_json(out_dir / "set_metrics.json", sets)
    if feats:
        np.savez(out_dir / "_features.npz", keys=np.array([clip_key(r) for r in rows]), **feats)
    if embeddings:
        logits = feats["passt_logits"].astype(np.float64)
        probs = np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True))
        np.savez(out_dir / "embeddings.npz", keys=np.array([clip_key(r) for r in rows]),
                 clap_audio=feats["clap_audio"].astype(np.float32), vggish_mean=feats["vggish"].mean(1).astype(np.float32),
                 vggish_frames=feats["vggish"].astype(np.float32), passt_probs=probs.astype(np.float32),
                 passt_logits=feats["passt_logits"].astype(np.float32))
    C.write_json(out_dir / "score_meta.json", {
        "manifest": C.rel(cfg, manifest), "clips": len(rows), "groups": list(sets), "group_by": list(group_by),
        "metrics": list(metrics), "reward": rinfo, "mock_rm": run_flags(cfg)["mock_rm"],
        "bootstrap": bs, "eval_protocol": {"clap": ec["clap"], "fad": ec["fad"], "kl": ec["kl"], "spectral": ec["spectral"]},
        "references": (refs or {}).get("meta"), "seconds": time.time() - t0,
        "notes": ["FAD is set level only (never per clip)", "means: per-prompt means first, then the mean over prompts; "
                  "CI = eval.boot_mean_ci over prompts", "M3 text = gen_prompt; CLAP text = original caption"]})
    log(f"scored {len(rows)} clips in {len(sets)} groups ({time.time() - t0:.0f} s)")
    return sets


def load_features(out_dir: Path) -> dict:
    z = np.load(Path(out_dir) / "_features.npz")
    return {k: z[k] for k in z.files}


def compare(per_clip: list[dict], feats: dict | None, refs: dict | None, ga: str, gb: str, group_by, metrics, bs: dict,
            with_fad: bool = True) -> dict:
    """Paired comparison of two groups of one per_clip table: paired() per metric + the FAD difference."""
    a = [r for r in per_clip if group_key(r, group_by) == ga]
    b = [r for r in per_clip if group_key(r, group_by) == gb]
    out = {"a": ga, "b": gb, "metrics": {m: paired(a, b, m, n_boot=int(bs["n"]), seed=int(bs["seed"])) for m in metrics}}
    if with_fad and feats is not None and refs is not None and a and b:
        idx = {k: i for i, k in enumerate(feats["keys"].tolist())}
        ia = [idx[clip_key(r)] for r in a]
        ib = [idx[clip_key(r)] for r in b]
        out["fad"] = fad_paired(feats["vggish"][ia], [r["prompt_id"] for r in a], feats["vggish"][ib],
                                [r["prompt_id"] for r in b], refs, bs)
    return out


# ---------------------------------------------------------------------------------------------------- EVD
def evd(cfg, model_spec: str, out_dir: Path, *, cfg_scale=1.0, steps=50, policy=None, log=None) -> dict:
    """Generate D100 x k0 for one model and score it (EVD in PREREG section 0). Returns the set_metrics dict.
    Uses the locked dev set ($EXPR4_ROOT/ext/data, LOCK_dev.json verified) and its cached reference features."""
    from ext import devset as DV
    from ext import gen as G
    from ext import limit_rows
    out_dir = Path(out_dir)
    log = log or C.Log(out_dir / "evd.log")
    paths = DV.dev_paths(cfg)
    dev = limit_rows(cfg, DV.load_dev(paths))
    refs = DV.ensure_refs(cfg, paths, dev, log=log)
    items = [{"model": model_spec, "prompt_id": r["sample_id"], "caption": r["gen_prompt"], "k": 0,
              "cfg_scale": float(cfg_scale), "steps": int(steps), "block": "evd"} for r in dev]
    man = G.gen_set(cfg, items, out_dir, policy=policy, log=log)
    return score_set(cfg, man, out_dir, refs=refs, embeddings=False, log=log)
