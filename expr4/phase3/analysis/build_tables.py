"""Expr4 Phase 3: standardized tables (spec section 14) from the saved run / evaluation files. CPU only; never trains,
generates or scores audio.

  python expr4/phase3/analysis/build_tables.py <root> <tables_dir>

<root> is either <EXPR4_ROOT> itself or a mirror with the same layout holding only the small text files:
  ext/P3_<arm>_run/run, ext/P3_<arm>_s<seed>_run/run      training_log.csv, resources.csv, p3_checkpoints.csv,
                                                          p3_val_summary.json, resolved_config.yaml, val/round_*/...
  ext/P3_<arm>_S<k>, ext/P3X_<arm>_s<seed>_S<k>           stage items (STATUS.json: elapsed, peaks, failures)
  ext/P3_RAWEMA_*, ext/P3X_RAWEMA_*                       lane-1 raw / EMA analysis (A1.2 / A3; never selects)
  ext/P3_TEST_B0, ext/P3_TEST_B123, ext/P3_TEST_R<k>, ext/P3X_TEST_R<k>_s<seed>   test records (per_clip_p3.csv,
                                                          summary_p3.json, p3_test_record.json, p3_test_index.json)
  ext/P3_TEST_STATS, ext/P3X_TEST_STATS_s<seed>           p3_test_stats.json (paired deltas; copied, never recomputed)
  ext/P3_CAL, ext/P3_VALREF                               shared items
  runs/ddpo, runs/diffusion_nft, ext/P2_Q4_modern_highstrong_s42/run   B1 / B2 / B3 training records (table01)

Outputs (CSV at full precision, NA for missing; Markdown with 3 decimals, FAD 2, time / VRAM 2):
  table01_training_config, table03_validation_metrics, table04_final_test_metrics (+ table04b_valsel, table04c_raw),
  table05_paired_deltas, table06_compute_budget, table07_human_preference (header only: no labels),
  training_stability.csv, per_sample_scores.csv, validation_metrics.csv, test_metrics.csv.
Seed 42 is the primary result (PHASE3_PREREG Amendment A4); seeds 43 / 44 are replications (column `primary`).
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ARMS = ["R0", "R1", "R2"]
SEEDS = [42, 43, 44]
PRIMARY_SEED = 42
UPDATES_VAL = [10, 20, 25, 30, 40, 50]
REWARD = {"R0": "z(M3)", "R1": "mean(z_M3, z_AB)", "R2": "min(z_M3, z_AB)"}
GIB = 1e9 / 2 ** 30                      # the logs store GB = 1e9 bytes
NA = "NA"
BASE_LABEL = "B0"
# per-clip metric -> table column
PER = [("m3", "m3"), ("ce", "ce"), ("pq", "pq"), ("z_m3", "z_m3"), ("z_ab", "ab_z"), ("R1", "r1"), ("R2", "r2"),
       ("clap", "clap"), ("kl_passt", "kl_passt"), ("centroid_hz", "spectral_centroid_hz"),
       ("rolloff85_hz", "spectral_rolloff_hz")]
DELTA_METRICS = [("m3", "m3"), ("ce", "ce"), ("pq", "pq"), ("z_m3", "z_m3"), ("z_ab", "ab_z"), ("R1", "r1"),
                 ("R2", "r2"), ("clap", "clap"), ("fad", "fad"), ("kl_passt", "kl_passt"),
                 ("centroid_hz", "spectral_centroid_hz"), ("rolloff85_hz", "spectral_rolloff_hz")]
CI_PER_CLIP = ("paired prompt bootstrap of per-prompt deltas, 4000 draws, percentile 95%, numpy default_rng(42) "
               "(ext/p3_math.paired_bootstrap via ext/p3_eval.run_test_stats)")
CI_FAD = ("FAD difference recomputed in each prompt resample (both generated sets and the references resampled "
          "jointly), 1000 draws, percentile 95%, numpy default_rng(42) (ext/score.fad_paired)")
DIRECTION = {"m3": "M3 ↑", "ce": "CE ↑", "pq": "PQ ↑", "z_m3": "z_M3 ↑", "ab_z": "AB z ↑", "r1": "R1 ↑", "r2": "R2 ↑",
             "clap": "CLAP ↑", "fad": "FAD ↓", "kl_passt": "KL-PaSST ↓", "spectral_centroid_hz": "centroid Hz (diag.)",
             "spectral_rolloff_hz": "rolloff85 Hz (diag.)"}


# ---------------------------------------------------------------------------------------------------- io helpers
def rj(p: Path):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rc(p: Path):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ry(p: Path):
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def fnum(v):
    if v is None or v == "" or v == NA:
        return math.nan
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def isna(v):
    return v is None or v == NA or v == "" or (isinstance(v, float) and not math.isfinite(v))


SCRUB = [(re.compile(r"/shared/users/[^/\s]+/expr4"), "<EXPR4_ROOT>"),
         (re.compile(r"/shared/users/[^/\s]+"), "<LAB_SHARE>"), (re.compile(r"/home/[^/\s]+"), "<HOME>")]


def scrub(s: str) -> str:
    """Public-repo hygiene: no user names or absolute cluster paths in any written cell."""
    for rx, rep in SCRUB:
        s = rx.sub(rep, s)
    return s


def short_gpu(g) -> str:
    return str(g).replace("NVIDIA GeForce ", "") if g else NA


def cell_csv(v):
    if isna(v):
        return NA
    if isinstance(v, str):
        return scrub(v)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return repr(v)
    return v


def write_csv(path: Path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([cell_csv(r.get(c)) for c in cols])
    print(f"wrote {path} ({len(rows)} rows)")


def fmt(v, kind):
    if isna(v):
        return NA
    if isinstance(v, str) and kind != "str":
        return scrub(v).replace("|", "/")              # already formatted (or a label)
    if kind == "int":
        return str(int(round(float(v))))
    if kind == "sci":
        return f"{float(v):.2e}"
    if kind in ("f3", "f2"):
        s = f"{float(v):.{3 if kind == 'f3' else 2}f}"
        return s[1:] if s in ("-0.000", "-0.00") else s
    return scrub(str(v)).replace("|", "/")


def write_md(path: Path, title: str, notes: list[str], cols, rows, kinds: dict, heads: dict | None = None):
    heads = heads or {}
    lines = [f"# {title}", ""]
    for n in notes:
        lines.append(f"- {n}")
    if notes:
        lines.append("")
    lines.append("| " + " | ".join(heads.get(c, c) for c in cols) + " |")
    lines.append("|" + "|".join("---" for _ in cols) + "|")
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c), kinds.get(c, "f3")) for c in cols) + " |")
    if not rows:
        lines.append("")
        lines.append("_No rows._")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path}")


def metric_kind(col: str) -> str:
    if col.startswith("fad") or col.endswith("_fad") or "_fad_" in col:
        return "f2"
    if col.endswith("_hours") or col.endswith("_gib") or col.endswith("_s"):
        return "f2"
    return "f3"


# ---------------------------------------------------------------------------------------------------- layout
def run_dir(root: Path, arm: str, seed: int) -> Path:
    return root / "ext" / (f"P3_{arm}_run" if seed == PRIMARY_SEED else f"P3_{arm}_s{seed}_run") / "run"


def stage_item(root: Path, arm: str, seed: int, k: int) -> Path:
    return root / "ext" / (f"P3_{arm}_S{k}" if seed == PRIMARY_SEED else f"P3X_{arm}_s{seed}_S{k}")


def rawema_items(root: Path, arm: str, seed: int):
    if seed == PRIMARY_SEED:
        return [(root / "ext" / f"P3_RAWEMA_{arm}_S{k}", f"S{k}") for k in (1, 2, 3)]
    return [(root / "ext" / f"P3X_RAWEMA_{arm}_s{seed}_S{k}", f"S{k}") for k in (2, 3)]


def test_item(root: Path, arm: str, seed: int) -> Path:
    return root / "ext" / (f"P3_TEST_{arm}" if seed == PRIMARY_SEED else f"P3X_TEST_{arm}_s{seed}")


def stats_file(root: Path, seed: int) -> Path:
    return root / "ext" / ("P3_TEST_STATS" if seed == PRIMARY_SEED else f"P3X_TEST_STATS_s{seed}") / "p3_test_stats.json"


def item_rel(p: Path, root: Path) -> str:
    try:
        return p.relative_to(root).as_posix()
    except ValueError:
        return p.name


def parse_pick(name: str):
    """'R0_ema_u50' -> (arm, 'ema', 50, 'final'); 'R1_valsel_ema_u25' -> (arm, 'ema', 25, 'valsel')."""
    arm, rest = name.split("_", 1)
    if rest.startswith("valsel_ema_u"):
        return arm, "ema", int(rest.rsplit("u", 1)[1]), "valsel"
    wt, u = rest.split("_u")
    return arm, wt, int(u), ("final" if wt == "ema" else "raw")


# ---------------------------------------------------------------------------------------------------- table01
def precision_str(t: dict) -> str:
    p = t.get("precision") or {}
    return f"{p.get('decoder')} decoder, {p.get('lora_master')} LoRA master, TF32 {'on' if p.get('tf32') else 'off'}"


def config_row(arm, cfg, status, method, reward, ckpt_type, notes, seed=None, actual=None):
    t = cfg["train"]
    lr = status.get("lr")
    ext = t.get("ext") or {}
    ema = (ext.get("ema") or {}).get("decay")
    nft = t.get("diffusion_nft") or {}
    is_nft = method == "diffusion_nft"
    adv = ext.get("advantage")
    adv_s = (f"per-prompt centring / one batch std, floor {adv.get('floor')}" if adv and adv.get("name") == "batch_std"
             else f"group std + {t.get('advantage', {}).get('eps')} (Phase 1/2 form)")
    return {
        "arm": arm, "backbone": f"ACE-Step 1.5 Base ({t['acestep']['model_config']})", "reward": reward,
        "seed": seed if seed is not None else (t.get("lora") or {}).get("init_seed"),
        "prompts_per_update": t.get("prompts_per_round", 1), "samples_per_prompt": t.get("group_size"),
        "inference_steps": t["acestep"]["steps"], "training_timesteps": t.get("train_timesteps_per_sample"),
        "lr": lr, "reference_coefficient": nft.get("reference_coefficient") if is_nft else NA,
        "nft_beta": nft.get("beta") if is_nft else NA, "lora_rank": t["lora"]["r"], "lora_alpha": t["lora"]["alpha"],
        "precision": precision_str(t), "ema_decay": ema if ema is not None else NA, "planned_updates": t.get("rounds"),
        "actual_updates": actual if actual is not None else status.get("optimizer_steps"),
        "rollouts": status.get("generated_samples"), "checkpoint_type": ckpt_type,
        "algorithm": "DiffusionNFT" if is_nft else "DDPO", "advantage": adv_s,
        "cfg": t["acestep"].get("guidance"), "train_gpu": status.get("gpu") or status.get("host_gpu"), "notes": notes}


T01_COLS = ["arm", "backbone", "reward", "seed", "prompts_per_update", "samples_per_prompt", "inference_steps",
            "training_timesteps", "lr", "reference_coefficient", "nft_beta", "lora_rank", "lora_alpha", "precision",
            "ema_decay", "planned_updates", "actual_updates", "rollouts", "checkpoint_type"]
T01_EXTRA = ["algorithm", "advantage", "cfg", "train_gpu", "notes"]


def table01(root: Path, out: Path, missing: list):
    rows = []
    b0 = rj(root / "ext" / "P3_TEST_B0" / "B0" / "p3_test_record.json")
    rows.append({"arm": "B0", "backbone": "ACE-Step 1.5 Base (acestep-v15-base)", "reward": "none (no training)",
                 "seed": NA, "prompts_per_update": NA, "samples_per_prompt": NA, "inference_steps": NA,
                 "training_timesteps": NA, "lr": NA, "reference_coefficient": NA, "nft_beta": NA, "lora_rank": 8,
                 "lora_alpha": 8, "precision": "bf16_autocast decoder (inference)", "ema_decay": NA,
                 "planned_updates": 0, "actual_updates": 0, "rollouts": 0, "checkpoint_type": "base",
                 "algorithm": "none", "advantage": NA, "cfg": 1.0, "train_gpu": NA,
                 "notes": f"initial LoRA with B = 0 ({b0['meta'].get('checkpoint')}); test regenerated on the RTX 5090"})
    base_specs = [("B1", root / "runs" / "ddpo", "ddpo", "M3 (raw)", "Phase 1 formal DDPO s42 r200; DDPO KL beta 0.04, "
                   "clip range 1e-4 (no NFT reference loss)"),
                  ("B2", root / "runs" / "diffusion_nft", "diffusion_nft", "M3 (raw)", "Phase 1 formal DiffusionNFT s42 r200"),
                  ("B3", root / "ext" / "P2_Q4_modern_highstrong_s42" / "run", "diffusion_nft", "M3 (raw)",
                   "Phase 2 NFT c_ref = 1 s42 r200 (P2_Q4_modern_highstrong_s42; prereg A2.3)")]
    for arm, d, method, reward, note in base_specs:
        if not (d / "resolved_config.yaml").is_file():
            missing.append(f"table01 {arm}: {item_rel(d, root)}/resolved_config.yaml not found")
            rows.append({"arm": arm, **{c: NA for c in T01_COLS[1:] + T01_EXTRA}})
            continue
        cfg, st = ry(d / "resolved_config.yaml"), rj(d / "STATUS.json")
        rows.append(config_row(arm, cfg, st, method, reward, "raw r200 (existing weights, no EMA)", note))
    for arm in ARMS:
        for seed in SEEDS:
            rd = run_dir(root, arm, seed)
            cfg, st = ry(rd / "resolved_config.yaml"), rj(rd / "STATUS.json")
            tl = rc(rd / "training_log.csv")
            t = cfg["train"]
            ext_seed = (t.get("ext") or {}).get("seed")
            init_seed = t["lora"]["init_seed"]
            if ext_seed is not None and int(ext_seed) != int(init_seed):
                missing.append(f"table01 {arm} s{seed}: ext.seed {ext_seed} != lora.init_seed {init_seed}")
            if int(init_seed) != seed:
                missing.append(f"table01 {arm} s{seed}: resolved init_seed {init_seed} != expected {seed}")
            arm_cfg = (t.get("ext") or {}).get("p3", {}).get("arm")
            if arm_cfg != arm:
                missing.append(f"table01 {arm} s{seed}: resolved p3 arm {arm_cfg}")
            role = "primary (A4)" if seed == PRIMARY_SEED else "replication (A4)"
            rows.append(config_row(arm, cfg, st, "diffusion_nft", REWARD[arm],
                                   "EMA u50 (primary); raw u50 and validation-selected EMA in table04c / table04b",
                                   f"Phase 3 {role}; calibration sha256 {t['ext']['p3']['calibration']['sha256'][:12]}; "
                                   f"train fingerprint {st.get('fingerprint', '')[:12]}", seed=int(init_seed),
                                   actual=len(tl)))
    cols = T01_COLS + T01_EXTRA
    write_csv(out / "table01_training_config.csv", cols, rows)
    kinds = {c: "str" for c in cols}
    for c in ("lr", "reference_coefficient", "nft_beta", "ema_decay", "cfg"):
        kinds[c] = "str"
    write_md(out / "table01_training_config.md", "Table 01: training configuration (resolved configs and run records)",
             ["Values are read from each run's resolved_config.yaml and STATUS.json, not from documents.",
              "B0 is the untrained Base; B1-B3 are existing Phase 1/2 checkpoints (never retrained), regenerated on "
              "the RTX 5090 for the test.",
              "R0/R1/R2: seed 42 is primary; seeds 43 / 44 are the Amendment A4 replications (only the seed differs).",
              "lr / reference coefficient / beta / EMA decay are shown exactly as resolved (no rounding)."],
             cols, rows, kinds)
    return rows


# ---------------------------------------------------------------------------------------------------- validation
def train_state(tl_rows, update):
    """Training state of the run at a given optimizer update (training_log.csv row `round` == update)."""
    if update <= 0:
        return {}
    upto = [r for r in tl_rows if int(r["round"]) <= update]
    row = next((r for r in tl_rows if int(r["round"]) == update), None)
    if row is None:
        return {}
    return {"grad_norm": fnum(row["p3_grad_norm_preclip"]), "batch_reward_std": fnum(row["p3_reward_std_batch"]),
            "adv_std": fnum(row["p3_adv_std"]), "train_wall_s_cum": sum(fnum(r["seconds"]) for r in upto),
            "peak_vram_gib_cum": max(fnum(r["peak_vram_gb"]) for r in upto) * GIB}


def set_row(s: dict, arm, seed, update, ctype, source, gpu, item, primary):
    m = s.get("means") or {}
    fad = s.get("fad") or {}
    row = {"arm": arm, "seed": seed, "update": update, "checkpoint_type": ctype, "n_prompts": s.get("n"),
           "n_prompts_kl_fad": fad.get("n_prompts"), "eval_source": source, "gpu": gpu, "eval_item": item,
           "primary": primary, "n_silent": s.get("n_silent"),
           "fad": fad.get("fad"), "fad_ci_low": (fad.get("fad_ci95") or [None, None])[0],
           "fad_ci_high": (fad.get("fad_ci95") or [None, None])[1], "selection_score": m.get("score_sel")}
    for k, c in PER:
        row[c] = m.get(k)
    d = s.get("deltas") or {}
    for k, c in DELTA_METRICS:
        if k == "fad":
            row["d_fad_point"] = d.get("fad_delta_point")
            continue
        x = d.get(k) or {}
        row[f"d_{c}"] = x.get("mean")
        ci = x.get("ci95") or [None, None]
        row[f"d_{c}_ci_low"], row[f"d_{c}_ci_high"] = ci[0], ci[1]
    dr = s.get("drift") or {}
    row["ref_deviation_D_mean"] = dr.get("D_mean")
    row["ref_deviation_D_rel"] = dr.get("D_rel")
    row["lora_distance"] = dr.get("lora_distance")
    return row


T03_COLS = ["arm", "seed", "update", "checkpoint_type", "n_prompts", "m3", "ce", "pq", "ab_z", "r1", "r2", "clap",
            "fad", "kl_passt", "spectral_centroid_hz", "spectral_rolloff_hz"]
T03_EXTRA = ["n_prompts_kl_fad", "primary", "ref_deviation_D_mean", "gpu", "eval_item"]
VAL_COLS = (["eval_source", "gpu", "eval_item", "arm", "seed", "primary", "update", "checkpoint_type", "n_prompts",
             "n_prompts_kl_fad", "n_silent", "m3", "ce", "pq", "z_m3", "ab_z", "r1", "r2", "clap", "fad", "fad_ci_low",
             "fad_ci_high", "kl_passt", "spectral_centroid_hz", "spectral_rolloff_hz", "selection_score"]
            + [f"d_{c}{s}" for _, c in DELTA_METRICS if c != "fad" for s in ("", "_ci_low", "_ci_high")]
            + ["d_fad_point", "ref_deviation_D_mean", "ref_deviation_D_rel", "lora_distance", "grad_norm",
               "batch_reward_std", "adv_std", "train_wall_s_cum", "peak_vram_gib_cum"])


def validation(root: Path, out: Path, missing: list):
    t03, val = [], []
    # Base (round 0): the in-chain Base audio is identical in all nine runs (same sha256 per clip) -> one B0 row.
    base_shas = {}
    for arm in ARMS:
        for seed in SEEDS:
            p = run_dir(root, arm, seed) / "val" / "round_000" / "p3" / "per_clip_p3.csv"
            base_shas[(arm, seed)] = tuple(sorted((r["prompt_id"], r["sha256"]) for r in rc(p)))
    shared_base = len(set(base_shas.values())) == 1
    if not shared_base:
        missing.append("validation: in-chain Base round 0 differs between runs; one B0 row per run written")
    first = True
    for arm in ARMS:
        for seed in SEEDS:
            rd = run_dir(root, arm, seed)
            tl = rc(rd / "training_log.csv")
            gpu = rj(rd / "STATUS.json").get("gpu")
            prim = seed == PRIMARY_SEED
            rel = item_rel(rd, root)
            if first or not shared_base:
                b = rj(rd / "val" / "round_000" / "p3_val.json")["weights"]["base"]
                r = set_row(b, "B0", NA if shared_base else seed, 0, "base", "inchain_lane0", gpu,
                            f"{rel}/val/round_000" + (" (identical in all 9 runs)" if shared_base else ""), True)
                t03.append(r)
                val.append(r)
                first = False
            for u in UPDATES_VAL:
                pv = rd / "val" / f"round_{u:03d}" / "p3_val.json"
                if not pv.is_file():
                    missing.append(f"validation {arm} s{seed} u{u}: p3_val.json missing")
                    continue
                w = rj(pv)["weights"]
                for wt in ("ema", "raw"):
                    if wt not in w:
                        continue
                    r = set_row(w[wt], arm, seed, u, wt, "inchain_lane0", gpu, f"{rel}/val/round_{u:03d}/{wt}", prim)
                    r.update(train_state(tl, u))
                    t03.append(r)
                    val.append(r)
    # lane-1 raw / EMA analysis items (analysis only; own same-card Base)
    for arm in ARMS:
        for seed in SEEDS:
            tl = rc(run_dir(root, arm, seed) / "training_log.csv")
            for d, stg in rawema_items(root, arm, seed):
                f = d / "p3_ckpt_eval.json"
                if not f.is_file():
                    missing.append(f"validation: {item_rel(d, root)}/p3_ckpt_eval.json missing")
                    continue
                e = rj(f)
                src = "rawema_lane1_early_A3" if stg == "S1" else "rawema_lane1_A1.2"
                rel = item_rel(d, root)
                b = set_row(e["base"], "B0", seed, 0, "base", src, e.get("gpu"), f"{rel}/base", seed == PRIMARY_SEED)
                val.append(b)
                for name, s in sorted(e["sets"].items(), key=lambda kv: (kv[1]["meta"]["round"], kv[1]["meta"]["weights"])):
                    r = set_row(s, arm, seed, int(s["meta"]["round"]), s["meta"]["weights"], src, e.get("gpu"),
                                f"{rel}/{name}", seed == PRIMARY_SEED)
                    r.update(train_state(tl, int(s["meta"]["round"])))
                    val.append(r)
    cols = T03_COLS + T03_EXTRA
    write_csv(out / "table03_validation_metrics.csv", cols, t03)
    kinds = {c: metric_kind(c) for c in cols}
    kinds.update({c: "int" for c in ("seed", "update", "n_prompts", "n_prompts_kl_fad", "primary")})
    kinds.update({"arm": "str", "checkpoint_type": "str", "gpu": "str", "eval_item": "str",
                  "ref_deviation_D_mean": "sci"})
    md_cols = T03_COLS + ["n_prompts_kl_fad", "ref_deviation_D_mean"]
    heads = dict(DIRECTION, n_prompts_kl_fad="n (KL/FAD)", ref_deviation_D_mean="ref. dev. D_mean")
    write_md(out / "table03_validation_metrics.md",
             "Table 03: validation metrics (in-chain, RTX 5090, 20 VAL prompts, paired seeds)",
             ["↑ higher is better, ↓ lower is better; centroid / rolloff are diagnostics without a direction.",
              "Source: each run's val/round_*/p3_val.json (the official lane-0 validation used by the prereg §7 "
              "selection rule). EMA at 10/20/25/30/40/50, raw at 25/50. Round 5 is save-only (no validation set).",
              "B0 = Base at update 0; its in-chain audio is identical (same sha256 per clip) in all nine runs.",
              "M3, CE, PQ, AB z, R1, R2, CLAP use 20 prompts; KL-PaSST and FAD use the 19 prompts with a MusicCaps "
              "reference (A2.4). FAD at n = 19 is noisy and descriptive only.",
              "Seed 42 is primary (A4); seeds 43 / 44 are replications. ref. dev. = unified fixed-bank reference "
              "deviation D_mean (not the on-policy log value), shown in scientific notation because it is ~1e-4.",
              "Every arm is scored with the same reward definitions (calibration sha256 bcd1391c43ea)."],
             md_cols, t03, kinds, heads)
    write_csv(out / "validation_metrics.csv", VAL_COLS, val)
    return t03, val


# ---------------------------------------------------------------------------------------------------- test
def boot_ci(values, n_boot=4000, seed=42):
    """Percentile 95% CI of a mean over prompts (same resampling scheme as ext/p3_math.paired_bootstrap)."""
    d = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if d.size == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(int(n_boot), d.size))
    bs = d[idx].mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def test_records(root: Path, missing: list):
    """Every test record: (arm, seed, name, dir, index) in table order."""
    recs = []
    idx_b0 = rj(root / "ext" / "P3_TEST_B0" / "p3_test_index.json")
    recs.append(("B0", NA, "B0", root / "ext" / "P3_TEST_B0" / "B0", idx_b0))
    idx_b = rj(root / "ext" / "P3_TEST_B123" / "p3_test_index.json")
    for b in ("B1", "B2", "B3"):
        recs.append((b, PRIMARY_SEED, b, root / "ext" / "P3_TEST_B123" / b, idx_b))
    for arm in ARMS:
        for seed in SEEDS:
            d = test_item(root, arm, seed)
            fi = d / "p3_test_index.json"
            if not fi.is_file():
                missing.append(f"test: {item_rel(d, root)} has no p3_test_index.json")
                continue
            idx = rj(fi)
            for name in idx["records"]:
                recs.append((arm, seed, name, d / name, idx))
    return recs, idx_b0


def comparability(idx, idx_b0, arm):
    probs = []
    if idx.get("gpu") != idx_b0.get("gpu"):
        probs.append(f"card {idx.get('gpu')} != {idx_b0.get('gpu')}")
    if idx.get("seed_rule") != idx_b0.get("seed_rule"):
        probs.append(f"seed rule {idx.get('seed_rule')} != {idx_b0.get('seed_rule')}")
    if idx.get("protocol") != idx_b0.get("protocol"):
        probs.append("protocol differs")
    if probs:
        return "NOT comparable: " + "; ".join(probs)
    s = "comparable (RTX 5090, formal_test seeds, same evaluator)"
    if arm in ("B1", "B2", "B3"):
        s += "; existing recipe (200 updates, own LR / reference), recipe-level comparison only (spec §11)"
    return s


T04_COLS = ["arm", "seed", "checkpoint_update", "checkpoint_type", "n_prompts", "m3", "ce", "pq", "ab_z", "r1", "r2",
            "clap", "fad", "kl_passt", "comparability_status"]
T04_CI = [f"{m}_ci_{s}" for m in ("m3", "ce", "pq", "ab_z", "clap", "fad", "kl_passt") for s in ("low", "high")]
T04_EXTRA = ["primary", "record", "n_silent", "spectral_centroid_hz", "spectral_rolloff_hz"] + T04_CI + ["ci_method"]
T04_CI_METHOD = ("unpaired 95% prompt-bootstrap CI of the arm mean (4000 draws, percentile, numpy default_rng(42), "
                 "computed by build_tables.py from per_clip_p3.csv); FAD: the evaluator's set-level prompt-bootstrap "
                 "CI (ext/score.fad_set). Arm differences: use table05 (paired).")
TEST_COLS = (["arm", "seed", "primary", "record", "role", "checkpoint_type", "checkpoint_update", "n_prompts",
              "n_silent", "m3", "ce", "pq", "z_m3", "ab_z", "r1", "r2", "clap", "fad", "fad_ci_low", "fad_ci_high",
              "kl_passt", "spectral_centroid_hz", "spectral_rolloff_hz", "gpu", "seed_rule", "weights_sha256",
              "weights_source", "comparability_status"])
PS_COLS = ["arm", "seed", "primary", "record", "role", "checkpoint_type", "checkpoint_update", "prompt_id", "gen_seed",
           "sha256", "peak", "silent", "m3", "ce", "pq", "z_m3", "ab_z", "r0", "r1", "r2", "clap", "kl_passt",
           "spectral_centroid_hz", "spectral_rolloff_hz"]


def test_tables(root: Path, out: Path, missing: list):
    recs, idx_b0 = test_records(root, missing)
    t04, t04b, t04c, tm, ps = [], [], [], [], []
    for arm, seed, name, d, idx in recs:
        summ, rec = rj(d / "summary_p3.json"), rj(d / "p3_test_record.json")
        per = rc(d / "per_clip_p3.csv")
        if arm.startswith("B"):
            role, ctype = "baseline", ("base" if arm == "B0" else "raw r200 (existing)")
            upd = 0 if arm == "B0" else 200
        else:
            _, ctype, upd, role = parse_pick(name)
        primary = arm.startswith("B") or (seed == PRIMARY_SEED and role == "final")
        m, fad = summ["means"], summ.get("fad") or {}
        meta = rec.get("meta") or {}
        comp = comparability(idx, idx_b0, arm)
        base = {"arm": arm, "seed": seed, "primary": primary, "record": item_rel(d, root), "role": role,
                "checkpoint_type": ctype, "checkpoint_update": upd, "n_prompts": summ.get("n"),
                "n_silent": summ.get("n_silent"), "fad": fad.get("fad"),
                "fad_ci_low": (fad.get("fad_ci95") or [None, None])[0],
                "fad_ci_high": (fad.get("fad_ci95") or [None, None])[1], "gpu": idx.get("gpu"),
                "seed_rule": idx.get("seed_rule"), "weights_sha256": meta.get("sha256"),
                "weights_source": meta.get("spec") or meta.get("checkpoint") or meta.get("label"),
                "comparability_status": comp}
        for k, c in PER:
            base[c] = m.get(k)
        tm.append(dict(base))
        row = dict(base)
        for k, c in (("m3", "m3"), ("ce", "ce"), ("pq", "pq"), ("z_ab", "ab_z"), ("clap", "clap"),
                     ("kl_passt", "kl_passt")):
            lo, hi = boot_ci([fnum(x[k]) for x in per])
            row[f"{c}_ci_low"], row[f"{c}_ci_high"] = lo, hi
        row["fad_ci_low"], row["fad_ci_high"] = base["fad_ci_low"], base["fad_ci_high"]
        row["ci_method"] = T04_CI_METHOD
        if arm.startswith("B") or role == "final":
            t04.append(row)
        elif role == "valsel":
            t04b.append(row)
        else:
            t04c.append(row)
        for x in per:
            ps.append({"arm": arm, "seed": seed, "primary": primary, "record": item_rel(d, root), "role": role,
                       "checkpoint_type": ctype, "checkpoint_update": upd, "prompt_id": x["prompt_id"],
                       "gen_seed": x["seed"], "sha256": x["sha256"], "peak": fnum(x["peak"]),
                       "silent": int(float(x["silent"])), "m3": fnum(x["m3"]), "ce": fnum(x["ce"]),
                       "pq": fnum(x["pq"]), "z_m3": fnum(x["z_m3"]), "ab_z": fnum(x["z_ab"]), "r0": fnum(x["R0"]),
                       "r1": fnum(x["R1"]), "r2": fnum(x["R2"]), "clap": fnum(x["clap"]),
                       "kl_passt": fnum(x["kl_passt"]), "spectral_centroid_hz": fnum(x["centroid_hz"]),
                       "spectral_rolloff_hz": fnum(x["rolloff85_hz"])})
    cols = T04_COLS + T04_EXTRA
    kinds = {c: metric_kind(c) for c in cols}
    kinds.update({c: "int" for c in ("seed", "checkpoint_update", "n_prompts", "primary", "n_silent")})
    kinds.update({c: "str" for c in ("arm", "checkpoint_type", "comparability_status", "record", "ci_method")})
    heads = dict(DIRECTION, checkpoint_update="update")
    md_cols = ["arm", "seed", "checkpoint_update", "checkpoint_type", "n_prompts", "m3", "ce", "pq", "ab_z", "r1",
               "r2", "clap", "fad", "kl_passt", "comparability", "spectral_centroid_hz", "spectral_rolloff_hz"]
    kinds["comparability"] = "str"
    heads["comparability"] = "comparability_status"
    common = ["↑ higher is better, ↓ lower is better; centroid / rolloff are diagnostics without a direction.",
              "100 TEST prompts, one clip per prompt, CFG 1, 50 steps, 10 s, seed rule formal_test, all clips "
              "generated and scored on the same RTX 5090 with one evaluator (prereg §8, A2.2).",
              "Seed 42 is primary (A4); seeds 43 / 44 are replications. CIs (CSV columns *_ci_low/_ci_high) are "
              "unpaired prompt-bootstrap CIs of each mean; for arm differences use the paired table05.",
              "M3, CE, PQ, AB z, R1, R2 are optimized rewards, not independent quality evidence. The test set "
              "selected nothing.",
              "comparability_status: " + comparability(idx_b0, idx_b0, "R0") + " for every row; B1-B3 rows are "
              "recipe-level comparisons only."]
    for name, rows, title, extra in (
            ("table04_final_test_metrics", t04, "Table 04: final test metrics (primary: update-50 EMA)",
             ["Primary fixed checkpoint: EMA at update 50 for R0/R1/R2. B0 = Base; B1/B2/B3 = existing raw r200 "
              "weights (no EMA), seed 42."]),
            ("table04b_valsel", t04b, "Table 04b: validation-selected EMA checkpoints (secondary)",
             ["Prereg §7 rule, fixed before any test result: EMA candidates {10, 20, 25, 30, 40, 50} with validation "
              "ΔCLAP ≥ −0.01 and ΔKL-PaSST ≤ +0.05 vs Base; highest validation mean (z_M3 + z_AB)/2; ties to the "
              "earlier update. Base: see table04."]),
            ("table04c_raw", t04c, "Table 04c: raw (non-EMA) weights at update 50 (secondary)",
             ["Raw LoRA weights at update 50 (the rollout policy's trainable weights, not the EMA). Base: see "
              "table04."])):
        write_csv(out / f"{name}.csv", cols, rows)
        md_rows = [dict(r, comparability=("NOT comparable" if r["comparability_status"].startswith("NOT") else
                                          "comparable, recipe-level" if r["arm"] in ("B1", "B2", "B3") else
                                          "comparable")) for r in rows]
        write_md(out / f"{name}.md", title, extra + common, md_cols, md_rows, kinds, heads)
    write_csv(out / "test_metrics.csv", TEST_COLS, tm)
    write_csv(out / "per_sample_scores.csv", PS_COLS, ps)
    return t04, t04b, t04c, tm, ps


# ---------------------------------------------------------------------------------------------------- table05
T05_COLS = ["arm", "comparator", "metric", "n_prompts", "delta", "ci_low", "ci_high", "ci_method"]
T05_EXTRA = ["seed", "primary", "checkpoint", "checkpoint_type", "checkpoint_update", "comparator_checkpoint",
             "gq_vs_base", "source"]


def table05(root: Path, out: Path, missing: list):
    rows = []
    for ref, ref_label in (("B0", "Base"), ("R0_ema_u50", "R0")):
        for seed in SEEDS:
            f = stats_file(root, seed)
            if not f.is_file():
                missing.append(f"table05: {item_rel(f, root)} missing")
                continue
            comps = rj(f)["comparisons"]
            names = [n for n in comps if n.endswith(f"__vs__{ref}")]
            order = {"B0": 0, "B1": 1, "B2": 2, "B3": 3, "R0": 4, "R1": 5, "R2": 6}
            pick_order = {"final": 0, "valsel": 1, "raw": 2, "baseline": 0}

            def key(n):
                a = n.split("__vs__")[0]
                if a.startswith("B"):
                    return (order[a], 0)
                return (order[a.split("_")[0]], pick_order[parse_pick(a)[3]])
            for n in sorted(names, key=key):
                a = n.split("__vs__")[0]
                c = comps[n]
                if a.startswith("B"):
                    arm, ctype, upd, role = a, ("base" if a == "B0" else "raw r200 (existing)"), (0 if a == "B0" else 200), "baseline"
                else:
                    arm, ctype, upd, role = parse_pick(a)
                primary = seed == PRIMARY_SEED and (a.startswith("B") or role == "final")
                for k, col in DELTA_METRICS:
                    r = {"arm": arm, "comparator": ref_label, "metric": col, "seed": seed, "primary": primary,
                         "checkpoint": a if not a.startswith("B") else a, "checkpoint_type": ctype,
                         "checkpoint_update": upd, "comparator_checkpoint": "base" if ref == "B0" else "ema_u50 (same seed)",
                         "gq_vs_base": (c.get("gq") or {}).get("gq") if ref == "B0" else NA,
                         "source": item_rel(f, root)}
                    if k == "fad":
                        fd = c.get("fad_delta")
                        if fd:
                            r.update(n_prompts=fd.get("n_prompts"), delta=fd.get("diff"), ci_low=fd["ci95"][0],
                                     ci_high=fd["ci95"][1], ci_method=CI_FAD)
                        else:
                            r.update(n_prompts=NA, delta=c.get("fad_delta_point"), ci_low=NA, ci_high=NA,
                                     ci_method="point difference only (no FAD bootstrap in the stats file)")
                            missing.append(f"table05 {n} s{seed}: no fad_delta bootstrap")
                    else:
                        x = c.get(k) or {}
                        ci = x.get("ci95") or [None, None]
                        r.update(n_prompts=x.get("n"), delta=x.get("mean"), ci_low=ci[0], ci_high=ci[1],
                                 ci_method=CI_PER_CLIP)
                    rows.append(r)
    cols = T05_COLS + T05_EXTRA
    write_csv(out / "table05_paired_deltas.csv", cols, rows)
    kinds = {c: "f3" for c in cols}
    kinds.update({c: "str" for c in ("arm", "comparator", "metric", "ci_method", "checkpoint", "checkpoint_type",
                                     "comparator_checkpoint", "gq_vs_base", "source")})
    kinds.update({c: "int" for c in ("n_prompts", "seed", "primary", "checkpoint_update")})
    md_rows = []
    for r in rows:
        x = dict(r)
        x["metric"] = DIRECTION.get(r["metric"], r["metric"])
        if r["metric"] == "fad":
            for c in ("delta", "ci_low", "ci_high"):
                x[c] = fmt(r[c], "f2")
        x["ci_method"] = "FAD resample (1000)" if r["metric"] == "fad" else "paired prompt bootstrap (4000)"
        md_rows.append(x)
    write_md(out / "table05_paired_deltas.md", "Table 05: paired test deltas vs Base and vs R0 (copied from the "
             "test-statistics files)",
             ["delta = arm − comparator, per prompt, over the 100 TEST prompts. ↑ / ↓ give the metric's good "
              "direction (centroid / rolloff: diagnostic).",
              "Numbers are copied from ext/P3_TEST_STATS (seed 42) and ext/P3X_TEST_STATS_s43 / _s44 "
              "p3_test_stats.json; nothing is re-bootstrapped here.",
              "Per-prompt metrics: " + CI_PER_CLIP + ". KL-PaSST is a per-prompt metric (reference of the same "
              "prompt) and is bootstrapped like the others.",
              "FAD (distribution level): " + CI_FAD + ".",
              "Comparator R0 = R0 EMA u50 of the same training seed. Seed 42 is primary (A4). CIs are prompt "
              "uncertainty within one training seed, not seed variability.",
              "gq_vs_base (CSV): prereg §8 quality gate; NONINF = non-inferior without improvement, which is not "
              "equivalence."],
             ["arm", "checkpoint", "seed", "comparator", "metric", "n_prompts", "delta", "ci_low", "ci_high",
              "gq_vs_base", "ci_method"], md_rows, kinds,
             {"checkpoint": "checkpoint", "gq_vs_base": "GQ vs Base"})
    return rows


# ---------------------------------------------------------------------------------------------------- table06
T06_COLS = ["arm", "status", "optimizer_updates", "rollouts", "sample_timestep_terms", "training_wall_hours",
            "reward_inference_hours", "evaluation_wall_hours", "peak_vram_gib", "gpu_model", "failure_reason"]
T06_EXTRA = ["seed", "stage_items_wall_hours", "inchain_overhead_hours", "test_item_hours", "rawema_item_hours",
             "peak_gpu_used_gib", "items", "notes"]


def failures(d: Path) -> list[str]:
    out = []
    for f in sorted((d / "status_history").glob("*FAIL*.json")) if (d / "status_history").is_dir() else []:
        s = rj(f)
        err = s.get("error") or s.get("failed") or ""
        out.append(f"{d.name} attempt FAIL ({float(s.get('elapsed_s') or 0):.0f} s): {str(err)[:120]}")
    return out


def item_status(d: Path):
    f = d / "STATUS.json"
    return rj(f) if f.is_file() else None


def table06(root: Path, out: Path, missing: list):
    rows = []
    h = 1 / 3600.0
    b0 = item_status(root / "ext" / "P3_TEST_B0")
    rows.append({"arm": "B0", "seed": NA, "status": "existing Base (not trained)", "optimizer_updates": 0,
                 "rollouts": 0, "sample_timestep_terms": 0, "training_wall_hours": NA, "reward_inference_hours": NA,
                 "evaluation_wall_hours": b0["elapsed_s"] * h, "test_item_hours": b0["elapsed_s"] * h,
                 "peak_vram_gib": NA, "peak_gpu_used_gib": fnum(b0.get("peak_vram_gb")) * GIB,
                 "gpu_model": short_gpu(b0.get("gpu")), "failure_reason": "none", "items": "P3_TEST_B0",
                 "notes": "test generation + scoring of 100 Base clips"})
    for arm, d in (("B1", root / "runs" / "ddpo"), ("B2", root / "runs" / "diffusion_nft"),
                   ("B3", root / "ext" / "P2_Q4_modern_highstrong_s42" / "run")):
        st = rj(d / "STATUS.json") if (d / "STATUS.json").is_file() else {}
        rows.append({"arm": arm, "seed": PRIMARY_SEED, "status": "existing weights reused (trained in Phase 1/2)",
                     "optimizer_updates": st.get("optimizer_steps"), "rollouts": st.get("generated_samples"),
                     "sample_timestep_terms": st.get("backward_calls"), "training_wall_hours": NA,
                     "reward_inference_hours": NA, "evaluation_wall_hours": NA, "peak_vram_gib": NA,
                     "gpu_model": f"{short_gpu(st.get('gpu'))} (original training); test on RTX 5090",
                     "failure_reason": "none", "items": "P3_TEST_B123 (shared row)",
                     "notes": f"not Phase 3 compute: original training {fnum(st.get('train_seconds')) * h:.2f} h on "
                              f"{st.get('gpu')}; test time in the shared P3_TEST_B123 row"})
    tot = {"training_wall_hours": 0.0, "reward_inference_hours": 0.0, "evaluation_wall_hours": 0.0}
    for arm in ARMS:
        for seed in SEEDS:
            rd = run_dir(root, arm, seed)
            tl = rc(rd / "training_log.csv")
            stages = [item_status(stage_item(root, arm, seed, k)) for k in (1, 2, 3)]
            if any(s is None for s in stages):
                missing.append(f"table06 {arm} s{seed}: stage STATUS missing")
                continue
            fails = sum((failures(stage_item(root, arm, seed, k)) for k in (1, 2, 3)), [])
            fails += failures(test_item(root, arm, seed)) + sum((failures(d) for d, _ in rawema_items(root, arm, seed)), [])
            upd_s = sum(fnum(r["seconds"]) for r in tl)
            roll_s = sum(fnum(r["seconds_rollout"]) + fnum(r["seconds_update"]) for r in tl)
            rew_s = sum(fnum(r["seconds_reward"]) for r in tl)
            stage_s = sum(fnum(s["elapsed_s"]) for s in stages)
            ti = item_status(test_item(root, arm, seed))
            test_s = fnum(ti["elapsed_s"]) if ti else math.nan
            raw_items = [item_status(d) for d, _ in rawema_items(root, arm, seed)]
            raw_s = sum(fnum(s["elapsed_s"]) for s in raw_items if s)
            overhead = stage_s - upd_s
            ev = overhead + test_s + raw_s
            last = stages[-1]["counts"]
            states = {s["state"] for s in stages}
            ok = states == {"PASS"} and int(last["optimizer_steps"]) == 50
            r = {"arm": arm, "seed": seed, "status": f"complete ({last['optimizer_steps']}/50 updates)" if ok else
                 f"incomplete ({sorted(states)})", "optimizer_updates": int(last["optimizer_steps"]),
                 "rollouts": int(last["rollouts"]), "sample_timestep_terms": int(last["backward_calls"]),
                 "training_wall_hours": roll_s * h, "reward_inference_hours": rew_s * h, "evaluation_wall_hours": ev * h,
                 "stage_items_wall_hours": stage_s * h, "inchain_overhead_hours": overhead * h,
                 "test_item_hours": test_s * h, "rawema_item_hours": raw_s * h,
                 "peak_vram_gib": max(fnum(x["peak_vram_gb"]) for x in tl) * GIB,
                 "peak_gpu_used_gib": max(fnum(s.get("peak_vram_gb")) for s in stages) * GIB,
                 "gpu_model": f"{short_gpu(stages[0].get('gpu'))} (train, in-chain val, test) + "
                              f"{short_gpu((raw_items[0] or {}).get('gpu'))} (RAWEMA)",
                 "failure_reason": "; ".join(fails) if fails else "none",
                 "items": ", ".join(item_rel(stage_item(root, arm, seed, k), root).split("/")[-1] for k in (1, 2, 3)),
                 "notes": "zero-signal skips 0" if all(int(x["zero_signal_skipped"] or 0) == 0 for x in tl) else
                          "zero-signal skips present"}
            for k in tot:
                tot[k] += r[k]
            rows.append(r)
    shared = [("P3_CAL", "calibration: 200 Base TRAIN clips + M3 / Audiobox scoring"),
              ("P3_VALREF", "MusicCaps references of the VAL prompts (19 of 20)"),
              ("P3_TEST_B123", "test generation + scoring of B1, B2, B3 (100 clips each)"),
              ("P3_TEST_STATS", "test statistics, seed 42 (CPU work on a lane-1 node)"),
              ("P3X_TEST_STATS_s43", "test statistics, seed 43"), ("P3X_TEST_STATS_s44", "test statistics, seed 44")]
    tot["evaluation_wall_hours"] += rows[0]["evaluation_wall_hours"]
    for name, note in shared:
        d = root / "ext" / name
        st = item_status(d)
        if st is None:
            missing.append(f"table06: {name} STATUS missing")
            continue
        fails = failures(d)
        fail_s = sum(fnum(rj(f).get("elapsed_s")) for f in (d / "status_history").glob("*FAIL*.json")) \
            if (d / "status_history").is_dir() else 0.0
        el = fnum(st["elapsed_s"]) + fail_s
        is_eval = name != "P3_CAL"
        r = {"arm": "shared", "seed": NA, "status": st["state"], "optimizer_updates": NA, "rollouts": NA,
             "sample_timestep_terms": NA, "training_wall_hours": NA,
             "reward_inference_hours": el * h if not is_eval else NA,
             "evaluation_wall_hours": el * h if is_eval else NA, "peak_vram_gib": NA,
             "peak_gpu_used_gib": fnum(st.get("peak_vram_gb")) * GIB, "gpu_model": short_gpu(st.get("gpu")),
             "failure_reason": "; ".join(fails) if fails else "none", "items": name,
             "notes": note + ("; hours include the failed attempt" if fails else "")}
        if name == "P3_CAL":
            r["notes"] += "; counted as reward inference (calibration generation + scoring)"
            tot["reward_inference_hours"] += r["reward_inference_hours"]
        else:
            tot["evaluation_wall_hours"] += r["evaluation_wall_hours"]
        rows.append(r)
    rows.append({"arm": "TOTAL", "seed": NA, "status": "Phase 3 R0/R1/R2 x 3 seeds + shared items",
                 "optimizer_updates": sum(r["optimizer_updates"] for r in rows if r["arm"] in ARMS),
                 "rollouts": sum(r["rollouts"] for r in rows if r["arm"] in ARMS),
                 "sample_timestep_terms": sum(r["sample_timestep_terms"] for r in rows if r["arm"] in ARMS),
                 **tot, "peak_vram_gib": max(r["peak_vram_gib"] for r in rows if r["arm"] in ARMS),
                 "gpu_model": "RTX 5090 (lane 0) + RTX 5070 Ti (lane 1)", "failure_reason": NA,
                 "notes": "sum of the disjoint categories over the rows above (B1-B3 original training excluded)"})
    cols = T06_COLS + T06_EXTRA
    write_csv(out / "table06_compute_budget.csv", cols, rows)
    kinds = {c: metric_kind(c) for c in cols}
    kinds.update({c: "int" for c in ("optimizer_updates", "rollouts", "sample_timestep_terms", "seed")})
    kinds.update({c: "str" for c in ("arm", "status", "gpu_model", "failure_reason", "items", "notes")})
    write_md(out / "table06_compute_budget.md", "Table 06: compute budget (measured wall time, GPU memory)",
             ["Timing categories are disjoint (no double counting):",
              "training_wall_hours = Σ over updates of rollout generation + NFT backward / optimizer / EMA "
              "(training_log.csv seconds_rollout + seconds_update);",
              "reward_inference_hours = Σ over updates of reward scoring of the 16 training rollouts (seconds_reward; "
              "for the shared row: the calibration item). Per update, training + reward = the logged `seconds`;",
              "evaluation_wall_hours = in-stage time outside the updates (in-chain validation of Base / EMA / raw, "
              "model load, checkpoint saves: Σ stage-item elapsed − Σ update seconds) + the arm's test item "
              "(3 records × 100 clips) + its lane-1 RAWEMA items (RTX 5070 Ti). Components are in the CSV.",
              "peak_vram_gib = max torch.cuda.max_memory_allocated of the training process over the 50 updates "
              "(GiB); peak_gpu_used_gib = item-level peak GPU memory (max of the torch peak and the device-level "
              "used memory, STATUS peak_vram_gb) over the stage items, incl. the reward-model "
              "subprocesses.",
              "Failed attempts are listed in failure_reason; their time is included only in the shared rows "
              "where they occurred."],
             ["arm", "seed", "items", "status", "optimizer_updates", "rollouts", "sample_timestep_terms",
              "training_wall_hours", "reward_inference_hours", "evaluation_wall_hours", "peak_vram_gib",
              "peak_gpu_used_gib", "gpu_model", "failure_reason"], rows, kinds,
             {"training_wall_hours": "training h", "reward_inference_hours": "reward inference h",
              "evaluation_wall_hours": "evaluation h", "peak_vram_gib": "peak VRAM GiB (torch)",
              "peak_gpu_used_gib": "peak GPU used GiB (device)"})
    return rows


# ---------------------------------------------------------------------------------------------------- stability
STAB_COLS = ["arm", "seed", "update", "ref_mse", "grad_norm", "nft_loss", "weighted_ref_loss", "batch_reward_std",
             "adv_std", "total_loss", "reward_mean", "adv_max_abs", "adv_e_a2", "update_norm", "drift_raw",
             "drift_ema", "optimizer_steps_cum", "rollouts_cum", "terms_cum", "zero_signal_skipped",
             "silent_rollouts", "adv_invariance_pass", "seconds", "peak_vram_gib", "primary"]


def stability(root: Path, out: Path, missing: list):
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            tl = rc(run_dir(root, arm, seed) / "training_log.csv")
            for x in tl:
                inv = x.get("p3_inv_pass")
                rows.append({"arm": arm, "seed": seed, "update": int(x["round"]), "ref_mse": fnum(x["p3_ref_mse"]),
                             "grad_norm": fnum(x["p3_grad_norm_preclip"]), "nft_loss": fnum(x["p3_nft_policy_loss"]),
                             "weighted_ref_loss": fnum(x["p3_weighted_ref_loss"]),
                             "batch_reward_std": fnum(x["p3_reward_std_batch"]), "adv_std": fnum(x["p3_adv_std"]),
                             "total_loss": fnum(x["p3_nft_loss"]), "reward_mean": fnum(x["p3_R_mean"]),
                             "adv_max_abs": fnum(x["p3_adv_max_abs"]), "adv_e_a2": fnum(x["p3_adv_e_a2"]),
                             "update_norm": fnum(x["p3_update_norm"]), "drift_raw": fnum(x["p3_drift_raw"]),
                             "drift_ema": fnum(x["p3_drift_ema"]), "optimizer_steps_cum": int(x["p3_opt_steps_cum"]),
                             "rollouts_cum": int(x["p3_rollouts_cum"]), "terms_cum": int(x["p3_terms_cum"]),
                             "zero_signal_skipped": int(x["zero_signal_skipped"] or 0),
                             "silent_rollouts": int(x["p3_silent_rollouts"] or 0),
                             "adv_invariance_pass": inv if inv not in ("", None) else NA,
                             "seconds": fnum(x["seconds"]), "peak_vram_gib": fnum(x["peak_vram_gb"]) * GIB,
                             "primary": seed == PRIMARY_SEED})
            if len(tl) != 50:
                missing.append(f"training_stability {arm} s{seed}: {len(tl)} updates logged (expected 50)")
    write_csv(out / "training_stability.csv", STAB_COLS, rows)
    return rows


# ---------------------------------------------------------------------------------------------------- table07
T07_COLS = ["comparison", "n_prompts", "n_raters", "n_judgments", "wins", "ties", "losses", "win_rate", "ci_low",
            "ci_high"]


def table07(out: Path):
    write_csv(out / "table07_human_preference.csv", T07_COLS, [])
    write_md(out / "table07_human_preference.md", "Table 07: human preference (pending: no labels)",
             ["Pending: no Phase 3 human labels exist. No rows are written until actual labels arrive; nothing is "
              "imputed.",
              "Planned deviation: the dev-set listening audio (P3D_EVD_s42, deployed, not yet run when this table "
              "was built) uses 12 public D100 dev prompts, not the spec's 20 preselected prompts."],
             T07_COLS, [], {c: "str" for c in T07_COLS})


# ---------------------------------------------------------------------------------------------------- main
def main(root: str, tables: str):
    root, out = Path(root), Path(tables)
    out.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    table01(root, out, missing)
    validation(root, out, missing)
    test_tables(root, out, missing)
    table05(root, out, missing)
    table06(root, out, missing)
    stability(root, out, missing)
    table07(out)
    (out / "build_tables_notes.json").write_text(json.dumps({"problems": missing}, indent=1) + "\n", encoding="utf-8",
                                                 newline="\n")
    print(f"{len(missing)} problem(s)")
    for m in missing:
        print("  -", m)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
