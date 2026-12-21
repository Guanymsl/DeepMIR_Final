"""Slurm-side runner (job `e4report`): one report build.

  out/.tmp_<stamp>_<job>/  is written first, then atomically renamed to out/<stamp>/ (success) or out/<stamp>_failed/;
  RECEIPT.json inside it (status, mode, fingerprints, start/end, job id, error summary, arms included);
  out/LATEST (relative symlink) + out/LATEST.txt point at the newest successful build;
  state/builds.jsonl gets one ledger line per build (driver.py reads it);
  mode freeze: additionally copies the finished build to out/FREEZE_20261221_1800TW/ (once; never overwritten).
"""
import argparse
import json
import os
import platform
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("E4R_ROOT") or CODE.parent)
OUTROOT = ROOT / "out"
STATEDIR = ROOT / "state"
LEDGER = STATEDIR / "builds.jsonl"
# E4R_TEST_FREEZE_* exist only for the isolated freeze test (README "Tests"); cron never sets them.
FREEZE_NAME = os.environ.get("E4R_TEST_FREEZE_NAME") or "FREEZE_20261221_1800TW"
FREEZE_EPOCH = int(os.environ.get("E4R_TEST_FREEZE_EPOCH") or 1797847200)   # timegm((2026, 12, 21, 10, 0, 0))
FREEZE_UTC = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(FREEZE_EPOCH))   # 2026-12-21 18:00 Taiwan


def utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _term(signum, frame):
    raise SystemExit(f"terminated by signal {signum} (Slurm time limit or scancel)")


def write_json(path, obj):
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def update_latest(final):
    (OUTROOT / "LATEST.txt").write_text(f"{final.name}\n{final}\n", encoding="utf-8")
    link_tmp = OUTROOT / ".LATEST.tmp"
    try:
        if link_tmp.is_symlink() or link_tmp.exists():
            link_tmp.unlink()
        os.symlink(final.name, link_tmp)
        os.replace(link_tmp, OUTROOT / "LATEST")
    except OSError as e:                        # filesystem without symlinks: LATEST.txt is the pointer
        print(f"LATEST symlink not updated: {e}", flush=True)


def make_freeze(final, rec):
    dst = OUTROOT / FREEZE_NAME
    if dst.exists():
        return f"{FREEZE_NAME} already exists; not overwritten"
    tmp = OUTROOT / f".tmp_freeze_{rec['stamp']}_{rec['job_id']}"
    shutil.copytree(final, tmp, symlinks=True)
    frec = dict(rec)
    frec.update(freeze=True, freeze_name=FREEZE_NAME, freeze_cutoff_utc=FREEZE_UTC,
                freeze_cutoff_taiwan=time.strftime("%Y-%m-%d %H:%M (UTC+8)", time.gmtime(FREEZE_EPOCH + 8 * 3600)),
                frozen_from=str(final), frozen_at_utc=utc(),
                freeze_note="Report-data freeze snapshot. Only results whose evaluation files existed at the cutoff "
                            "are included (later PASS items are listed in cutoff_excluded). arms_loaded lists every "
                            "included arm with its controller Slurm job id where known. Never overwritten by later "
                            "builds.")
    write_json(tmp / "RECEIPT.json", frec)
    os.rename(tmp, dst)
    return f"frozen to {dst}"


def controller_slurm_ids():
    try:
        import paths
        with open(paths.CONTROLLER_STATE, encoding="utf-8") as h:
            jobs = json.load(h).get("jobs") or {}
        return {j[4:]: (str(v.get("slurm_id")), v.get("state")) for j, v in jobs.items() if j.startswith("e4x_")}
    except Exception:
        return {}


def summarize(res, rec):
    from stage_tables import P2_GROUPS
    stats = res["stats"]
    meta, fam = stats["meta"], stats["families"]
    vb, ab = fam["vs_base"], fam["absolute"]
    sid = controller_slurm_ids()
    loaded, pending, gq = [], [], {}
    for k, m in meta.items():
        if ab.get(k, {}).get("state") == "OK":
            s = sid.get(m["id"], (None, None))
            loaded.append({"key": k, "id": m["id"], "model": m["model"], "card": m["card"], "seed": m["seed"],
                           "rounds": m["rounds"], "group": m["group"], "controller_slurm_id": s[0],
                           "gq": vb.get(k, {}).get("gq")})
            if m["group"] in P2_GROUPS and vb.get(k, {}).get("state") == "OK":   # earlier Phase-2 groups only
                gq[vb[k]["gq"]] = gq.get(vb[k]["gq"], 0) + 1
        elif m["group"] not in ("base", "base_v1"):
            pending.append({"key": k, "id": m["id"], "state": m["state"]})
    rec.update(n_arms_loaded=stats["n_arms_loaded"], gq_counts_phase2=gq, arms_loaded=loaded, arms_pending=pending,
               figures=res["figs"], figure_errors=res["notes"].get("errors", []), scrub_hits=res["scrub_hits"],
               parity=res["parity"], cutoff_excluded=res["cutoff_excluded"],
               stage_errors=res.get("stage_errors", []), new_waves=res.get("new_waves"),
               b3_ddpo=res.get("b3_ddpo"), waves26=res.get("waves26"))
    key_rows = {}
    for k in ("nft_1686", "c1_90_s43", "rubric_like"):
        r = vb.get(k, {})
        if r.get("state") == "OK":
            key_rows[k] = {m: round(r["metrics"][m]["delta"], 4) for m in ("clap", "fad", "kl_passt", "m3")}
    rec["key_numbers_vs_base"] = key_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("normal", "freeze", "manual"), default="normal")
    ap.add_argument("--fp-submit", default="")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _term)
    t0 = time.time()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(t0))
    job = os.environ.get("SLURM_JOB_ID", "nojob")
    OUTROOT.mkdir(parents=True, exist_ok=True)
    STATEDIR.mkdir(parents=True, exist_ok=True)
    tmp = OUTROOT / f".tmp_{stamp}_{job}"
    tmp.mkdir()
    os.environ["E4R_OUTDIR"] = str(tmp)
    os.environ["E4R_ROOT"] = str(ROOT)
    os.environ["E4R_MODE"] = a.mode
    if a.mode == "freeze":
        os.environ["E4R_CUTOFF_EPOCH"] = str(FREEZE_EPOCH)
    sys.path.insert(0, str(CODE))
    rec = {"status": "failure", "mode": a.mode, "job_id": job, "stamp": stamp, "started_utc": utc(t0),
           "host_role": "slurm job" if job != "nojob" else "interactive", "python": sys.version.split()[0],
           "python_exe": sys.executable, "fingerprint_submit": a.fp_submit or None}
    if a.mode == "freeze":
        rec["freeze_cutoff_utc"] = FREEZE_UTC
    try:
        import fingerprint
        fp, detail = fingerprint.compute()
        detail.pop("item_states", None)
        rec["fingerprint"] = fp
        rec["fingerprint_detail"] = detail
    except Exception as e:
        rec["fingerprint"] = None
        rec["fingerprint_error"] = repr(e)
    try:
        import numpy
        import matplotlib
        rec["numpy"], rec["matplotlib"] = numpy.__version__, matplotlib.__version__
        import build_report
        res = build_report.main()
        summarize(res, rec)
        rec["status"] = "success"
    except BaseException as e:                  # incl. SystemExit from stage_stats / SIGTERM
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
        rec["traceback_tail"] = traceback.format_exc()[-4000:]
    rec["finished_utc"] = utc()
    rec["seconds"] = round(time.time() - t0, 1)
    ok = rec["status"] == "success"
    final = OUTROOT / (stamp if ok else f"{stamp}_failed")
    rec["output_dir"] = str(final)
    write_json(tmp / "RECEIPT.json", rec)
    os.rename(tmp, final)
    if ok:
        update_latest(final)
    if ok and a.mode == "freeze":
        try:
            rec["freeze_result"] = make_freeze(final, rec)
        except Exception as e:
            rec["freeze_result"] = f"FREEZE COPY FAILED: {e!r}"
        write_json(final / "RECEIPT.json", rec)
    entry = {k: rec.get(k) for k in ("stamp", "job_id", "mode", "status", "fingerprint", "fingerprint_submit",
                                     "output_dir", "started_utc", "finished_utc", "seconds", "error",
                                     "freeze_result")}
    entry["n_cutoff_excluded"] = len(rec.get("cutoff_excluded") or [])
    with LEDGER.open("a", encoding="utf-8") as h:
        h.write(json.dumps(entry) + "\n")
    print(json.dumps(entry, indent=1), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
