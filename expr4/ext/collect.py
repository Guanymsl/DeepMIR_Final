"""X99a / X99b collect (owner: inference/eval): one benchmark table + a privacy-scanned publish folder + a checkpoint
manifest over everything under $EXPR4_ROOT/ext. Read only outside ext/<collect ID>/. PASS whenever it ran; failed or
missing experiments are reported in the table (Status column), never hidden.

Outputs in $EXPR4_ROOT/ext/<ID>/:
  EXPR4_EXTENSION_BENCHMARK.csv / .json   PREREG columns: Experiment, Model, Method, Seed, Train CFG, Infer CFG, Rounds,
                                          G, LR, CLAP, FAD, KL-PaSST, M3, GPU-h, Status (one row per scored group:
                                          set_metrics.json, evd/set_metrics.json; one row per training run without EVD)
  publish/<exp>/{STATUS.json, set_metrics.json, evd_set_metrics.json, training_log.csv}
      scrubbed: the root path -> "$EXPR4_ROOT", any other absolute path -> "<path>", every YouTube id and caption of
      the Expr4 / dev CSVs -> "<redacted>", excluded-pool names -> "<excluded_pool>", columns named caption /
      gen_prompt / ytid dropped; a file that still contains a known id or caption after scrubbing is NOT published
      (reported). No WAV, no checkpoint is copied.
  CHECKPOINT_MANIFEST.csv                 path ($EXPR4_ROOT-relative), sha256, bytes of every ext/*/run/checkpoints/*
                                          file and every replicate ext/R0*_*/runs/<method>/checkpoints/* file
"""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import common as C

COLS = ["Experiment", "Model", "Method", "Seed", "Train CFG", "Infer CFG", "Rounds", "G", "LR", "CLAP", "FAD",
        "KL-PaSST", "M3", "GPU-h", "Status"]
DROP_COLS = {"caption", "gen_prompt", "ytid", "aspect_list", "prompt", "text"}
ABS_PATH = re.compile(r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|/(?:shared|home|mnt|tmp|data|scratch|users|work|opt|srv|var)/)[^\s\"',;]*")
SKIP = {"data", "cache"}


def _yaml(p: Path) -> dict:
    import yaml
    try:
        return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.is_file() else {}
    except Exception:  # noqa: BLE001
        return {}


def secrets(cfg: dict) -> tuple[list[str], list[str]]:
    """(strings to redact, excluded pool names) from the Expr4 and dev CSVs (read only)."""
    vals = set()
    for p in [C.path(cfg, "data", f"{n}.csv") for n in ("train", "val", "test", "human_test")] + \
             list(C.path(cfg, "ext").glob("*/dev.csv")) + list(C.path(cfg, "ext").glob("*/*/dev.csv")):
        if p.is_file():
            for r in C.read_csv(p):
                for k in ("ytid", "caption", "gen_prompt"):
                    v = (r.get(k) or "").strip()
                    if len(v) >= 6:
                        vals.add(v)
    ex = (cfg.get("data") or {}).get("excluded_pools") or []
    pools = [str(k) for k in (ex.keys() if isinstance(ex, dict) else ex) if str(k)]
    return sorted(vals, key=len, reverse=True), pools


def scrub(text: str, cfg: dict, secret: list[str], pools: list[str]) -> str:
    text = text.replace(str(C.root(cfg).resolve()), "$EXPR4_ROOT").replace(str(C.root(cfg)), "$EXPR4_ROOT")
    for s in secret:
        if s in text:
            text = text.replace(s, "<redacted>")
    for p in pools:
        text = re.sub(rf"\b{re.escape(p)}\b", "<excluded_pool>", text)
    return ABS_PATH.sub("<path>", text)


def scrub_csv(text: str) -> str:
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return text
    keep = [c for c in rows[0] if c.lower() not in DROP_COLS]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keep, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _model_info(model: str, rc: dict) -> tuple[str, str]:
    """(method, rounds) of a group's model name."""
    m = re.match(r"^(ddpo|nft)_[ur](\d{3})$", model or "")
    if m:
        return ("ddpo" if m.group(1) == "ddpo" else "diffusion_nft"), str(int(m.group(2)))
    if model == "base":
        return "base", "0"
    tr = rc.get("train") or {}
    meth = (rc.get("ext") or {}).get("method") or ""
    return meth, str(tr.get("rounds", "")) if meth else ""


def benchmark_rows(cfg: dict, d: Path, st: dict, rc: dict) -> list[dict]:
    tr = rc.get("train") or {}
    exp = rc.get("ext") or {}
    seed = (exp.get("overrides") or {}).get("seed", rc.get("seed", ""))
    gpu_h = round(float(st.get("elapsed_s") or 0) / 3600, 3) if st.get("elapsed_s") else ""
    base = {"Experiment": d.name, "Seed": seed, "Train CFG": (tr.get("acestep") or {}).get("guidance", ""),
            "G": tr.get("group_size", ""), "LR": tr.get("lr", (tr.get("optim") or {}).get("lr", "")),
            "GPU-h": gpu_h, "Status": st.get("state", "MISSING")}
    rows = []
    for tag, p in (("", d / "set_metrics.json"), ("evd:", d / "evd" / "set_metrics.json")):
        sm = C.read_json(p) if p.is_file() else None
        for g, ent in (sm or {}).items():
            if not isinstance(ent, dict):
                continue
            parts = g.split("|")
            if tag:                                              # trainer EVD: the run's own method and rounds
                meth, rounds, icfg = exp.get("method", ""), str(tr.get("rounds", "")), "1"
            else:
                model = next((x for x in parts if re.match(r"^(base|ddpo_|nft_|ext_|ext:)", x)), parts[0])
                meth, rounds = _model_info(model, rc)
                icfg = next((x[3:] for x in parts if re.match(r"^cfg[0-9.]+$", x)), "")
            mm = ent.get("means") or {}
            rows.append({**base, "Model": f"{tag}{g}", "Method": meth, "Infer CFG": icfg, "Rounds": rounds,
                         "CLAP": mm.get("clap", ""), "FAD": ent.get("fad", ""), "KL-PaSST": mm.get("kl_passt", ""),
                         "M3": mm.get("m3", "")})
    return rows


def run(cfg: dict, exp: dict, out: Path, log) -> dict:
    from ext import result
    if exp.get('phase2_quality_gate') is True:
        from ext.phase2_quality_gate import run as run_quality_gate
        return run_quality_gate(cfg, exp, out, log)
    if exp.get('ws2_mode') in ('recover_x01b', 'scorer_parity'):
        from ext.phase2_ws2 import run as run_ws2
        return run_ws2(cfg, exp, out, log)
    out = Path(out)
    ext_dir = C.path(cfg, "ext")
    secret, pools = secrets(cfg)
    pub = out / "publish"
    bench, problems, published, ckpts = [], [], 0, []
    dirs = sorted(p for p in ext_dir.iterdir() if p.is_dir() and p.name not in SKIP and p.resolve() != out.resolve()
                  and not p.name.startswith("X99"))
    for d in dirs:
        st = C.read_json(d / "STATUS.json", {}) or {}
        rc = _yaml(d / "resolved_config.yaml")
        runs = [d / "run"] + sorted((d / "runs").glob("*")) if (d / "runs").is_dir() else [d / "run"]
        rows = benchmark_rows(cfg, d, st, rc)
        files = {"STATUS.json": d / "STATUS.json", "set_metrics.json": d / "set_metrics.json",
                 "evd_set_metrics.json": d / "evd" / "set_metrics.json"}
        for r in runs:
            if (r / "training_log.csv").is_file():
                files[f"training_log{'' if r.name == 'run' else '_' + r.name}.csv"] = r / "training_log.csv"
                rst = C.read_json(r / "STATUS.json", {}) or {}
                if not rows or r.name != "run":
                    rows.append({"Experiment": d.name, "Model": r.name, "Method": r.name if r.name != "run" else
                                 (rc.get("ext") or {}).get("method", ""), "Seed": rc.get("seed", ""),
                                 "Train CFG": "", "Infer CFG": "", "Rounds": rst.get("rounds_done", ""), "G": "", "LR": "",
                                 "CLAP": "", "FAD": "", "KL-PaSST": "", "M3": "", "GPU-h": "",
                                 "Status": rst.get("state", st.get("state", "MISSING"))})
            for ck in sorted((r / "checkpoints").rglob("*")) if (r / "checkpoints").is_dir() else []:
                if ck.is_file():
                    ckpts.append({"path": "$EXPR4_ROOT/" + C.rel(cfg, ck), "sha256": C.sha256_file(ck),
                                  "bytes": ck.stat().st_size})
        if not rows:
            rows.append({"Experiment": d.name, "Model": "", "Method": "", "Seed": "", "Train CFG": "", "Infer CFG": "",
                         "Rounds": "", "G": "", "LR": "", "CLAP": "", "FAD": "", "KL-PaSST": "", "M3": "", "GPU-h": "",
                         "Status": st.get("state", "MISSING")})
        bench += rows
        for name, src in files.items():
            if not src.is_file():
                continue
            text = src.read_text(encoding="utf-8", errors="replace")
            if name.endswith(".csv"):
                text = scrub_csv(text)
            text = scrub(text, cfg, secret, pools)
            leak = [s for s in secret if s in text] or [p for p in pools if re.search(rf"\b{re.escape(p)}\b", text)]
            if leak or str(C.root(cfg)) in text:
                problems.append(f"{d.name}/{name}: not published (privacy scan)")
                continue
            dst = pub / d.name / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            C.atomic_write_text(dst, text)
            published += 1
    C.write_csv(out / "EXPR4_EXTENSION_BENCHMARK.csv", bench, COLS)
    C.write_json(out / "EXPR4_EXTENSION_BENCHMARK.json", {"columns": COLS, "rows": bench, "problems": problems,
                                                          "experiments": [d.name for d in dirs]})
    C.write_csv(out / "CHECKPOINT_MANIFEST.csv", ckpts, ["path", "sha256", "bytes"])
    failed_exps = sorted({r["Experiment"] for r in bench if r["Status"] != "PASS"})
    notes = [f"experiments: {len(dirs)}; not PASS: {failed_exps}"] + problems
    log(f"collect: {len(dirs)} experiments, {len(bench)} rows, {published} files published, {len(ckpts)} checkpoint files")
    counts = {"experiments": len(dirs), "benchmark_rows": len(bench), "checkpoint_files": len(ckpts)}
    return result(counts, dict(counts), [], notes, outputs=[out / "EXPR4_EXTENSION_BENCHMARK.csv",
                                                             out / "EXPR4_EXTENSION_BENCHMARK.json",
                                                             out / "CHECKPOINT_MANIFEST.csv"],
                  published=published, problems=problems)
