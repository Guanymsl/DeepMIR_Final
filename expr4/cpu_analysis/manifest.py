"""C1: one machine-readable RUN_MANIFEST.csv of every run folder under the Expr4 root (read only).

    python manifest.py --root <EXPR4_ROOT> --out OUTDIR

Folders: <root>/ext/* (every item: train_variant, p3_train / p3e_train runs, evals, tests, probes, collects) and the
original Expr4 runs <root>/runs/{ddpo,diffusion_nft}.  Sources: STATUS.json (ext/<ID>/ or ext/<ID>/run/) and
resolved_config.yaml (same places).  Effective recipe = the base train config + ext.overrides (overrides win), because
resolved_config keeps the base values of overridden keys.  Paths are written relative to <root>; GPU host names are
replaced by node labels (<ws-node> / <ws2-node> / <ws3-node>).  Unknown or not-recorded values are left empty, never
guessed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import yaml

COLS = ["id", "root", "type", "generator", "method", "lr", "c_ref", "kl_beta", "group_size", "prompts_per_round",
        "rollouts_per_update", "updates", "ema", "reward", "reward_arm", "seed", "card", "node", "state", "elapsed_min",
        "started", "ended", "n_checkpoints", "checkpoint_rounds", "checkpoint_dir", "training_log", "val_rounds",
        "audio_sets", "audio_dirs", "per_clip_files", "overrides", "question", "status_path", "config_path"]
NODE_LABEL = {"": ""}


def node_label(host: str) -> str:
    h = (host or "").split(":")[0].strip()
    if not h:
        return ""
    m = re.search(r"ws(\d*)$", h) if "gpu-ws" in h else None
    if m:
        return f"<ws{m.group(1)}-node>"
    return "<node>"


def card_of(s: str) -> str:
    s = s or ""
    if "5090" in s:
        return "5090"
    if "5070" in s:
        return "5070Ti"
    return ""


def first(*paths):
    for p in paths:
        if p and Path(p).is_file():
            return Path(p)
    return None


def get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def load_yaml(p):
    try:
        return yaml.safe_load(open(p)) or {}
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)}


def prompt_set(name: str) -> str:
    n = name.lower()
    if "test" in n:
        return "test100"
    if "dev" in n:
        return "D100"
    if "val" in n:
        return "VAL"
    if "train" in n:
        return "TRAIN"
    return "other"


def audio_inventory(d: Path, root: Path):
    """[(rel_dir, n_wav, prompt_set)] excluding eval views (hard links) and caches."""
    out = []
    for dp, dns, fns in os.walk(d):
        dns[:] = [x for x in dns if x not in ("evalview", "cache", "checkpoints", "status_history")]
        wavs = sorted(f for f in fns if f.endswith(".wav"))
        if wavs:
            out.append((os.path.relpath(dp, root), len(wavs), prompt_set(wavs[0])))
    return out


def generator(cfg: dict, ov: dict) -> str:
    be = str(ov.get("backend") or get(cfg, "train", "backend") or get(cfg, "ext", "backend") or "")
    mc = str(get(cfg, "train", "acestep", "model_config") or "")
    blob = (be + " " + mc).lower()
    if "v1" in be.lower() or "v1-3.5b" in mc.lower() or "ace-step-v1" in mc.lower():
        return "v1"
    if "sft" in blob:
        return "1.5 SFT"
    if "v15" in blob or "1.5" in blob or "base" in blob:
        return "1.5 Base"
    return ""


def recipe(cfg: dict, ov: dict, method: str) -> dict:
    t = cfg.get("train", {}) or {}
    meth = method or str(t.get("method") or "")
    lr = ov.get("learning_rate", get(t, "methods", meth, "learning_rate"))
    c_ref = ov.get("nft.reference_coefficient", get(t, "diffusion_nft", "reference_coefficient")) \
        if "nft" in meth else ""
    if ov.get("adaptive_reference"):
        c_ref = f"adaptive({c_ref})"
    kl = ov.get("kl_beta", get(t, "ddpo", "kl_beta")) if meth == "ddpo" else ""
    g = ov.get("group_size", t.get("group_size"))
    p = ov.get("prompts_per_round", t.get("prompts_per_round"))
    rounds = ov.get("rounds", get(cfg, "ext", "expected", "rounds", default=t.get("rounds")))
    ema = ov.get("ema", t.get("ema", get(t, "ext", "ema")))
    if isinstance(ema, dict):
        ema = ema.get("decay", json.dumps(ema, sort_keys=True))
    rw = get(t, "reward", "kind", default="")
    arm = get(cfg, "ext", "arm", default="") or get(cfg, "ext", "reward_arm", default="") or ""
    if get(t, "ext", "p3") is not None:
        rw = f"{rw}+p3" if rw else "p3"
    try:
        rpu = int(g) * int(p)
    except (TypeError, ValueError):
        rpu = ""
    return {"method": meth, "lr": lr, "c_ref": c_ref, "kl_beta": kl, "group_size": g, "prompts_per_round": p,
            "rollouts_per_update": rpu, "updates": rounds, "ema": ema, "reward": rw, "reward_arm": arm}


def one(d: Path, root: Path, top: str) -> dict:
    st_p = first(d / "STATUS.json", d / "run" / "STATUS.json")
    cf_p = first(d / "resolved_config.yaml", d / "run" / "resolved_config.yaml")
    S = {}
    if st_p:
        try:
            S = json.load(open(st_p))
        except Exception:  # noqa: BLE001
            S = {}
    cfg = load_yaml(cf_p) if cf_p else {}
    ext = cfg.get("ext", {}) or {}
    ov = ext.get("overrides") or {}
    run_ = d / "run" if (d / "run").is_dir() else d
    tl_ = first(run_ / "training_log.csv", d / "training_log.csv")
    log0 = {}
    if tl_:
        with open(tl_, newline="") as fh:
            log0 = next(csv.DictReader(fh), {}) or {}
    method = str(ext.get("method") or get(cfg, "train", "method") or log0.get("method")
                 or (d.name if top == "runs" else ""))
    row = {k: "" for k in COLS}
    row.update(id=d.name, root=top, type=S.get("type") or ext.get("type") or ("expr4_formal" if top == "runs" else ""),
               generator=generator(cfg, ov), state=S.get("state", "NOSTATUS"),
               card=card_of(S.get("gpu") or S.get("host_gpu") or ""), node=node_label(S.get("host_gpu") or ""),
               started=S.get("started", ""), ended=S.get("ended", ""),
               question=str(ext.get("question") or "")[:200].replace("\n", " "),
               overrides=json.dumps(ov, sort_keys=True) if ov else "",
               status_path=os.path.relpath(st_p, root) if st_p else "",
               config_path=os.path.relpath(cf_p, root) if cf_p else "")
    if S.get("elapsed_s") not in (None, ""):
        try:
            row["elapsed_min"] = round(float(S["elapsed_s"]) / 60, 2)
        except (TypeError, ValueError):
            pass
    if cfg:
        row.update(recipe(cfg, ov, method))
        row["seed"] = ov.get("seed", ext.get("seed", get(cfg, "train", "seed", default=cfg.get("seed", ""))))
        if log0.get("lr") not in (None, ""):
            row["lr"] = log0["lr"]                       # the learning rate the trainer actually logged (update 1)
        m_arm = re.search(r"_(R\d)(?:_|$)", d.name)
        if m_arm and not row["reward_arm"]:
            row["reward_arm"] = m_arm.group(1)
    run = d / "run" if (d / "run").is_dir() else d
    ck = run / "checkpoints"
    if ck.is_dir():
        rounds = sorted(x.name for x in ck.iterdir() if x.name.startswith("round_"))
        row.update(n_checkpoints=len(rounds), checkpoint_rounds=";".join(r[6:] for r in rounds),
                   checkpoint_dir=os.path.relpath(ck, root))
    tl = first(run / "training_log.csv", d / "training_log.csv")
    if tl:
        row["training_log"] = os.path.relpath(tl, root)
    val = run / "val"
    if val.is_dir():
        row["val_rounds"] = ";".join(sorted(x.name[6:] for x in val.iterdir() if x.name.startswith("round_")))
    inv = audio_inventory(d, root)
    sets = {}
    for _, n, ps in inv:
        sets[ps] = sets.get(ps, 0) + n
    row["audio_sets"] = ";".join(f"{k}:{v}" for k, v in sorted(sets.items()))
    row["audio_dirs"] = ";".join(f"{r}({n})" for r, n, _ in inv[:40]) + (";..." if len(inv) > 40 else "")
    pcs = sorted(os.path.relpath(p, root) for p in d.rglob("per_clip*.csv") if "evalview" not in p.parts)
    row["per_clip_files"] = ";".join(pcs[:30]) + (";..." if len(pcs) > 30 else "")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in sorted((root / "ext").iterdir()):
        if d.is_dir() and d.name not in ("cache", "data", "analysis"):
            rows.append(one(d, root, "ext"))
    for m in ("ddpo", "diffusion_nft"):
        d = root / "runs" / m
        if d.is_dir():
            rows.append(one(d, root, "runs"))
    with open(out / "RUN_MANIFEST.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by[(r["type"], r["state"])] = by.get((r["type"], r["state"]), 0) + 1
    print(f"RUN_MANIFEST.csv: {len(rows)} rows")
    for k, v in sorted(by.items()):
        print(f"  {k[0] or '-':24s} {k[1]:9s} {v}")


if __name__ == "__main__":
    main()
