#!/usr/bin/env python3
"""Build the public, aggregate-only Track A (10-s, M3) benchmark bundle from controller outcomes.

Read-only with respect to the controller: it reads results/*.json, state.json, t22_selection/*.json and
the eval_report.json / summary.json / manifest.json files the Phase 22 jobs wrote, and writes ONLY into
--out (BENCHMARK_10S_AUTO.md, benchmark_10s.json, benchmark_10s.csv, CHECKPOINT_MANIFEST.md/.json,
STATUS_AUTO.md, SHA256SUMS, PRIVACY_SCAN.txt). Standard library only (runs with the cluster's python3).

No prompt ids, prompt text, audio, absolute paths, host or user names go into the bundle; a built-in
privacy scan refuses to finish (exit 3, bundle left in <out>.rejected) if any forbidden pattern appears.

usage: export_bundle10s.py --controller DIR --results-root DIR --out DIR
"""
import argparse, csv, datetime, glob, hashlib, io, json, os, re, shutil, sys

METRICS = ["m3", "clap", "pq", "ce", "cu", "pc", "muq", "centroid", "rolloff85", "hf_ratio", "bw30"]
LABEL = "M3 (gate NOT_ACCEPTED; licence fields pending)"
ARM_NAME = {"A3": "Standard DiffusionNFT (A3)", "A1": "Standard DDPO (A1)"}
FORBIDDEN = [r"/shared", r"/home/", r"/scratch", r"hf_[A-Za-z0-9]{20,}", r"ghp_[A-Za-z0-9]{20,}", r"github_pat_",
             r"PRIVATE KEY", r"@gmail", r"@ntu", r"\b[A-Za-z0-9_-]{11}_\d{1,4}\b", r"password", r"passphrase"]
# Site-specific patterns (account, host and node names, the frozen holdout file name) are kept out of this public
# file: pass them with --extra-patterns FILE (one regex per line) or the EXTRA_PATTERNS_FILE environment variable.


def patterns(extra=None):
    extra = extra or os.environ.get("EXTRA_PATTERNS_FILE")
    pats = list(FORBIDDEN)
    if extra:
        pats += [l.strip() for l in open(extra, encoding="utf-8") if l.strip() and not l.startswith("#")]
    return pats


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return ("%+." + str(nd) + "f") % x if abs(x) < 100 else "%+.0f" % x
    return str(x)


def outcome(ctrl, item):
    p = os.path.join(ctrl, "results", item + ".json")
    return load(p) if os.path.exists(p) else None


def latest_pass(ctrl, base):
    """t22_eval_a3_u160, t22_eval_a3_u160_r2, ... -> the PASS outcome with the highest retry suffix."""
    best = None
    for p in sorted(glob.glob(os.path.join(ctrl, "results", base + "*.json"))):
        name = os.path.basename(p)[:-5]
        if name != base and not re.fullmatch(re.escape(base) + r"_r\d+", name):
            continue
        r = load(p)
        if r.get("state") == "PASS":
            best = (name, r)
    return best


def tree_info(root, rel_ckpt):
    """summary.json / manifest.json of the training tree that produced a checkpoint."""
    d = os.path.dirname(os.path.dirname(os.path.join(root, rel_ckpt)))   # .../<tag>/milestones/x.pt -> .../<tag>
    info = {}
    if os.path.exists(os.path.join(d, "summary.json")):
        s = load(os.path.join(d, "summary.json"))
        info.update({k: s.get(k) for k in ("updates", "generated_samples", "gpu", "gpu_hours", "complete")})
    if os.path.exists(os.path.join(d, "manifest.json")):
        c = load(os.path.join(d, "manifest.json")).get("config", {})
        info["config"] = {k: c.get(k) for k in ("arm", "method_expected", "learning_rate", "group_size", "lora",
                                                "duration", "instrumental", "prompt_pool", "reference_coefficient",
                                                "ddpo_kl_beta", "ddpo_clip", "nft_beta", "max_grad_norm")}
        ra = c.get("reward_adapter", {})
        info["reward"] = {"name": ra.get("name"), "adapter_version": ra.get("adapter_version"), "label": LABEL}
    return info


def build(ctrl, root, out, extra=None):
    plan = load(os.path.join(ctrl, "plan.json"))
    state = load(os.path.join(ctrl, "state.json"))
    jobs = state.get("jobs", {})
    t22 = [it["id"] for it in plan["items"] if it.get("kind", "").startswith("t22")]
    rows, ckpts, status = [], [], []

    sel = {}
    for arm in ("A3", "A1"):
        p = os.path.join(ctrl, "t22_selection", arm + ".json")
        if os.path.exists(p):
            s = load(p)
            sel[arm] = {"selected_lr": s.get("selected"), "grid": s.get("grid"), "grid_edge": s.get("grid_edge"),
                        "delta_m3_by_lr": s.get("select_lr", {}).get("means"),
                        "guard_ok_by_lr": {lr: r.get("guard", {}).get("guard_ok") for lr, r in s.get("runs", {}).items()},
                        "train_reward_first20_last20": {lr: [r.get("flags", {}).get("R_mean_first20"),
                                                             r.get("flags", {}).get("R_mean_last20")]
                                                        for lr, r in s.get("runs", {}).items()},
                        "n_prompts": 78}

    a0 = None
    degenerate_a3_u160 = False
    for arm in ("A3", "A1"):
        for upd in (160, 640):
            base = "t22_eval_%s_u%d" % (arm.lower(), upd)
            hit = latest_pass(ctrl, base)
            row = {"method": ARM_NAME[arm], "arm": arm, "update": upd, "status": None}
            if hit:
                name, res = hit
                rep_p = os.path.join(root, res.get("out", ""), "eval_report.json")
                rep = load(rep_p) if os.path.exists(rep_p) else None
                if rep:
                    row["status"] = "Completed"
                    row["eval_job"] = name
                    row["delta_vs_a0"] = {m: {k: rep["metrics"][m].get(k) for k in ("mean", "ci", "dz")}
                                          for m in METRICS if m in rep["metrics"]}
                    row["arm_mean"] = {m: rep["metrics"][m].get("mean_arm") for m in METRICS if m in rep["metrics"]}
                    row["diversity_ratio"] = rep["diversity"]["ratio"]
                    row["bw30_below_4khz_share"] = rep["degenerate"]["bw30_below_4khz_share"]
                    row["flags"] = rep["flags"]
                    row["overopt_conditions"] = rep["overopt_conditions"]
                    row["n"] = {"prompts": rep["prompts"], "k": rep["k"], "clips_per_side": rep["clips_per_side"]}
                    row["mqascore"] = rep.get("mqascore")
                    if a0 is None:
                        a0 = {m: rep["metrics"][m].get("mean_a0") for m in METRICS if m in rep["metrics"]}
                        a0["diversity"] = rep["diversity"]["A0"]
                        a0["bw30_below_4khz_share"] = None
                        mp = os.path.join(root, res.get("out", ""), "eval_metrics.json")
                        if os.path.exists(mp):
                            bw = [x["bw30"] for x in load(mp)["rows"] if x.get("who") == "A0" and x.get("bw30") is not None]
                            if bw:
                                a0["bw30_below_4khz_share"] = sum(1 for b in bw if b < 4000.0) / len(bw)
                    if arm == "A3" and upd == 160 and rep["flags"].get("DEGENERATE"):
                        degenerate_a3_u160 = True
            rows.append(row)

    # checkpoints: u160 = end of the selected screen run; u640 = formal run
    for arm in ("A3", "A1"):
        for item in [i for i in t22 if i.startswith("t22_panel_%s_" % arm.lower())]:
            r = outcome(ctrl, item)
            if not r or r.get("state") != "PASS" or not r.get("checkpoint"):
                continue
            ck = {"model": "%s u%s" % (ARM_NAME[arm], item.rsplit("_u", 1)[1]), "checkpoint_rel": r["checkpoint"],
                  "checkpoint_sha256": r.get("checkpoint_sha256"), "source_job": r.get("source_job"),
                  "base_model": "ACE-Step 1.5 (frozen; LoRA only)", "training_seed": 42,
                  "location": "lab cluster private storage of the run owner (see TAKEOVER_RUNBOOK §E)"}
            ck.update(tree_info(root, r["checkpoint"]))
            ckpts.append(ck)

    for item in t22:
        r = outcome(ctrl, item)
        js = (jobs.get(item) or {}).get("status") or (jobs.get(item) or {}).get("state")
        if r:
            st = {"PASS": "Completed", "FAIL": "Failed"}.get(r.get("state"), r.get("state"))
        elif js == "ATTEMPT":
            st = "Running"
        elif item in ("t22_formal_a3", "t22_panel_a3_u640", "t22_eval_a3_u640") and degenerate_a3_u160:
            st = "Stopped by rule (A3 u160 DEGENERATE; SCREEN_GUARD_PREREG N2)"
        else:
            st = "Pending"
        status.append({"item": item, "status": st, "elapsed_seconds": (r or {}).get("elapsed_seconds")})
        for row in rows:
            if row["status"] is None and item == "t22_eval_%s_u%d" % (row["arm"].lower(), row["update"]):
                row["status"] = st
    st_of = {x["item"]: x["status"] for x in status}
    for row in rows:
        if row["status"] == "Pending" and row["update"] == 640:
            base = "t22_formal_%s" % row["arm"].lower()
            tries = [st_of[k] for k in st_of if k == base or re.fullmatch(re.escape(base) + r"_r\d+", k)]
            fs = "Running" if "Running" in tries else ("Failed" if tries and all(t == "Failed" for t in tries) else None)
            if fs:
                row["status"] = "%s (formal training%s)" % (fs, ", retry" if len(tries) > 1 and fs == "Running" else "")

    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data = {"generated_utc": now, "label": LABEL, "a0_absolute_mean": a0, "lr_selection": sel, "rows": rows,
            "checkpoints": ckpts, "items": status,
            "notes": ["single training seed (42): CIs cover prompt and sampling variation, not training-seed variation",
                      "20 dev_panel_instr prompts x k=16 per side; paired vs A0 with prompt-cluster bootstrap B=10000",
                      "the frozen final holdout was never opened",
                      "MQAScore omitted in Phase 22 by pre-registration (N6); run separately if needed",
                      "CLAP and M3 share a CLAP encoder: CLAP is not fully independent evidence"]}

    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with open(os.path.join(tmp, "benchmark_10s.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["method", "update", "status"] + ["d_" + m for m in METRICS] + ["diversity_ratio", "bw30_below_4khz_share", "DEGENERATE", "OVEROPT_SUSPECT"])
    for r in rows:
        d = r.get("delta_vs_a0", {})
        w.writerow([r["method"], r["update"], r["status"]] + [d.get(m, {}).get("mean") for m in METRICS] +
                   [r.get("diversity_ratio"), r.get("bw30_below_4khz_share"), (r.get("flags") or {}).get("DEGENERATE"),
                    (r.get("flags") or {}).get("OVEROPT_SUSPECT")])
    open(os.path.join(tmp, "benchmark_10s.csv"), "w", encoding="utf-8", newline="").write(buf.getvalue())

    L = ["# BENCHMARK_10S_AUTO — Track A (10-s instrumental, reward = %s)" % LABEL, "",
         "Generated %s by `code/export_bundle10s.py` from controller outcomes. Do not edit by hand." % now, "",
         "Paired mean difference vs A0 (ACE-Step, same prompts and seeds) [95% CI], d_z. 20 prompts × 16 clips per side; "
         "one training seed (42).", "",
         "| Method | upd | Status | M3 | CLAP | MQA | PQ | CE | CU | PC | MuQ | Div. ratio | bw30 (Hz) | bw30<4k share | train GPU-h |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    sh = (a0 or {}).get("bw30_below_4khz_share")
    a0row = "| ACE-Step A0 (absolute means) | 0 | Completed | %s | %s | not run | %s | %s | %s | %s | %s | 1.00 | %s | %s | 0 |" % (tuple(
        ("%.3f" % (a0 or {})[m] if abs((a0 or {}).get(m) or 0) < 100 else "%.0f" % a0[m]) if (a0 or {}).get(m) is not None else "—"
        for m in ("m3", "clap", "pq", "ce", "cu", "pc", "muq", "bw30")) + ("%.3f" % sh if sh is not None else "—",))
    L.append(a0row)
    gh = {c["model"]: c.get("gpu_hours") for c in ckpts}
    for r in rows:
        d = r.get("delta_vs_a0")
        if not d:
            L.append("| %s | %d | %s |%s" % (r["method"], r["update"], r["status"], " — |" * 12))
            continue
        def cell(m):
            x = d.get(m)
            return "%s [%s, %s], %.2f" % (fmt(x["mean"]), fmt(x["ci"][0]), fmt(x["ci"][1]), x["dz"]) if x else "—"
        g = gh.get("%s u%d" % (r["method"], r["update"]))
        L.append("| %s | %d | %s | %s | %s | not run | %s | %s | %s | %s | %s | %.2f | %s | %.3f | %s |" % (
            r["method"], r["update"], r["status"], cell("m3"), cell("clap"), cell("pq"), cell("ce"), cell("cu"), cell("pc"),
            cell("muq"), r["diversity_ratio"], cell("bw30"), r["bw30_below_4khz_share"], "%.2f" % g if g else "—"))
    L += ["", "Flags (REWARD_HACKING_MONITOR_PREREG):", ""]
    for r in rows:
        if r.get("flags"):
            L.append("- %s u%d: %s; overopt conditions %s" % (r["method"], r["update"],
                     ", ".join(k for k, v in r["flags"].items() if v) or "none",
                     ", ".join(k for k, v in r["overopt_conditions"].items() if v) or "none"))
    L += ["", "## LR screening (78 dev_screen_instr prompts, ΔM3 vs A0, pre-registered selection)", "",
          "| arm | lr | ΔM3 | guard_ok | train reward first20 → last20 | selected |", "|---|---|---|---|---|---|"]
    for arm, s in sel.items():
        for lr in s["grid"] or []:
            fr = s["train_reward_first20_last20"].get(lr) or [None, None]
            L.append("| %s | %s | %s | %s | %s → %s | %s |" % (arm, lr, fmt((s["delta_m3_by_lr"] or {}).get(lr)),
                     s["guard_ok_by_lr"].get(lr), fmt(fr[0]), fmt(fr[1]), "yes (grid edge)" if lr == s["selected_lr"] and s["grid_edge"] else ("yes" if lr == s["selected_lr"] else "")))
    L += ["", "## Item status", "", "| item | status | elapsed (s) |", "|---|---|---|"]
    L += ["| %s | %s | %s |" % (s["item"], s["status"], "%.0f" % s["elapsed_seconds"] if s["elapsed_seconds"] else "—") for s in status]
    L += ["", "Notes:"] + ["- " + n for n in data["notes"]]
    open(os.path.join(tmp, "BENCHMARK_10S_AUTO.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    C = ["# CHECKPOINT_MANIFEST — Track A (auto-generated %s)" % now, "",
         "Weights are NOT in git. They sit in the run owner's private lab storage; see TAKEOVER_RUNBOOK §E for access.", "",
         "| model | sha256 | updates | train GPU | train GPU-h | lr | G | LoRA | reward |", "|---|---|---|---|---|---|---|---|---|"]
    for c in ckpts:
        cfg = c.get("config", {})
        lora = cfg.get("lora") or {}
        C.append("| %s | `%s` | %s | %s | %s | %s | %s | r=%s α=%s %s | %s |" % (
            c["model"], c.get("checkpoint_sha256"), c.get("updates"), c.get("gpu"),
            "%.2f" % c["gpu_hours"] if c.get("gpu_hours") else "—", cfg.get("learning_rate"), cfg.get("group_size"),
            lora.get("r"), lora.get("alpha"), "/".join(lora.get("target_modules") or []), (c.get("reward") or {}).get("name")))
    C += ["", "Relative checkpoint path (under the Phase 22 results root) and full config: `CHECKPOINT_MANIFEST.json`."]
    open(os.path.join(tmp, "CHECKPOINT_MANIFEST.md"), "w", encoding="utf-8").write("\n".join(C) + "\n")
    with open(os.path.join(tmp, "CHECKPOINT_MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(ckpts, f, indent=1, ensure_ascii=False)

    # privacy scan over every file in the bundle
    hits = []
    pats = patterns(extra)
    site = bool(extra or os.environ.get("EXTRA_PATTERNS_FILE"))
    for fn in sorted(os.listdir(tmp)):
        txt = open(os.path.join(tmp, fn), encoding="utf-8").read()
        for pat in pats:
            for m in re.finditer(pat, txt, flags=re.I):
                hits.append("%s: %r" % (fn, m.group(0)))
    open(os.path.join(tmp, "PRIVACY_SCAN.txt"), "w", encoding="utf-8").write(
        "patterns checked: %d (%s)\nhits: %d\n%s\n" % (
            len(pats), "public + site-specific list" if site else "PUBLIC LIST ONLY - site-specific list NOT used",
            len(hits), "\n".join(hits)))
    sums = []
    for fn in sorted(os.listdir(tmp)):
        sums.append("%s  %s" % (hashlib.sha256(open(os.path.join(tmp, fn), "rb").read()).hexdigest(), fn))
    open(os.path.join(tmp, "SHA256SUMS"), "w").write("\n".join(sums) + "\n")
    if hits:
        rej = out + ".rejected"
        shutil.rmtree(rej, ignore_errors=True)
        os.replace(tmp, rej)
        print("PRIVACY_SCAN FAIL: %d hits; bundle left in %s" % (len(hits), rej))
        return 3
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    print("OK %s rows=%d checkpoints=%d items=%d" % (now, len(rows), len(ckpts), len(status)))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", required=True)
    ap.add_argument("--results-root", required=True, help="the Phase 22 results root (contains study10s/track_a)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-patterns", default=None, help="file with site-specific forbidden regexes, one per line")
    a = ap.parse_args()
    sys.exit(build(a.controller, a.results_root, a.out, a.extra_patterns))
