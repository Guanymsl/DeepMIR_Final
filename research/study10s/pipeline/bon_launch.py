"""Phase 22d launcher (bundle study10s_bon_p22d_v1): Best-of-N pool extension of the phase-22 Track A panels on lane 0
(lane 0, NVIDIA GeForce RTX 5090).  Protocol: prereg/PREREG_P22D_BON.md (written 2026-12-16 before any k = 16..31 clip
existed).  One launcher for the eight phase-22d controller jobs (bon22d.JOBS); run_job.py runs it, then judges the output
folder itself (the outcome written here is only a claim).

  t22bon_gen_<arm>    code/gen10.py --k-start 16 --k 32: k = 16..31 of the 20 dev_panel_instr prompts, seeds
                      seed_for("study10s", id, k), the unchanged formal inference config (50 steps, shift 1, guidance 1,
                      [Instrumental]), from the checkpoint the controller resolved (ticket t22bon.checkpoint, re-hashed here and
                      in run_job; A0 = the untrained base, every lora_B == 0) -> gen/<ARM>; the existing k = 0..15 pool's
                      context.json must be the RTX 5070 Ti / same config / same checkpoint.  Then a REPORT-ONLY cross-hardware
                      diagnostic: k = 0 of the first 2 prompts re-generated on the RTX 5090 (xhw/<ARM>) and compared sample by
                      sample with the stored RTX 5070 Ti clip (never a gate).
  t22bon_score_<arm>  every clip of the arm's 32-candidate pool (k = 0..15 from the existing folders, k = 16..31 from the
                      accepted t22bon_gen outcome; wav sha256 checked against each gen10 row): M3 through step.py --mode score
                      (pinned subprocess transport, FREEZE-verified, TF32 off inside the adapter; --device-name RTX 5090),
                      Audiobox PQ / CE / CU / PC + MuQ-MuLan (ev_models.py, ACE-Step venv), LAION-CLAP with M3's checkpoint
                      (ev_models.py, M3 venv), centroid / rolloff85 / hf_ratio / bw30 (evalx.signal_metrics), trailing silence /
                      silence fraction / clipping ratio from the gen10 rows -> bon_scores.json / bon_scores.csv (one row per clip:
                      prompt id, k, arm, generation GPU, scoring GPU, every metric).  The scorers are the t22_eval ones, unchanged.
Every job writes only results/study10s/track_a_bon/<job>; every existing pool folder is read only; frozen_candidate_list is
never opened (audit hooks in gen10.py / step.py; gcca_view does not link it).  Outcome state / exit: COMPLETED / 0,
FAIL / 1, TIMEOUT / 75.  Never resumed.  Written by Claude, to be reviewed by an independent Claude agent; not reviewed by Codex.
usage: launch.py --ticket T --results R --stage S --outcome O --deadline EPOCH [--dry-run]
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))   # also under python -I (deploy dry runs)
import bon22d as D  # noqa: E402
import t22common as T  # noqa: E402

TIMEOUT_EXIT = 75
BUNDLE = D.BUNDLE
FREEZE = T.freeze_path()
GCCA_FILES = ("data/manifests/prompts/policy_train.json", "data/manifests/prompts/gradient_eval.json",
              "outputs/checkpoints/rm/rm_head.pt")
ACESTEP_PY = os.environ.get("T22_ACESTEP_PYTHON", "")     # = evalx.ACESTEP_PY
XHW_RESERVE = 240           # seconds the report-only cross-hardware diagnostic needs; skipped (recorded) if less is left


class Timeout(Exception):
    pass


def check_ticket(ticket, need_slurm=True):
    job = ticket.get("job")
    spec = D.JOBS.get(job)
    if spec is None or ticket.get("seed") != D.SEED or ticket.get("lane") != D.LANE or ticket.get("resume_of") \
            or ticket.get("kind") != spec["kind"]:
        raise ValueError("Unregistered phase-22d allocation (job, seed 42, lane 0, kind; never resumed)")
    if need_slurm and not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Requires an authorized Slurm allocation")
    t = ticket.get("t22bon")
    if not isinstance(t, dict) or t.get("arm") != spec["arm"] or t.get("update") != spec["update"] or \
            t.get("base_dirs") != D.base_dirs(spec):
        raise ValueError("ticket lacks the controller-resolved t22bon payload of this arm")
    h = t.get("checkpoint_sha256")
    if spec["arm"] == "A0":
        if h is not None or t.get("checkpoint") is not None:
            raise ValueError("A0 is the untrained base model: no checkpoint")
    elif not isinstance(h, str) or len(h) != 64:
        raise ValueError("checkpoint hash malformed")
    if spec["kind"] == "t22bon_gen" and spec["arm"] != "A0":
        rel = t.get("checkpoint")
        if not isinstance(rel, str) or rel.startswith("/") or ".." in rel.split("/") or \
                not rel.startswith("study10s/track_a/t22_"):
            raise ValueError("checkpoint path malformed")
    if spec["kind"] == "t22bon_score" and (t.get("gen_job") != f"t22bon_gen_{spec['tag']}" or
                                           t.get("gen_out") != D.gen_out(spec["tag"])):
        raise ValueError("score ticket: k = 16..31 folder is not this arm's t22bon_gen output")
    return spec, t


def out_dir(results, job):
    rel = D.OUT_REL / job
    for p in (results / "study10s", results / D.OUT_REL):
        if p.is_symlink() or (p.exists() and p.resolve() != p):
            raise ValueError(f"{p} is a link; refusing")
    out = results / rel
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"{out} exists: a previous attempt needs review")
    return out, rel


def run_child(cmd, log, env, out, deadline, floor=30):
    left = deadline - time.time()
    if left < floor:
        raise Timeout(f"{left:.0f} s left before {Path(log).name}")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        try:
            rc = subprocess.run(cmd, cwd=out / "work", env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=left).returncode
        except subprocess.TimeoutExpired as exc:
            raise Timeout(f"{Path(log).name} reached the deadline") from exc
    return rc, round(time.time() - t0, 1)


def gpu_name():
    """nvidia-smi's name of the allocated GPU (recorded only; gen10 --require-gpu / step.py --device-name enforce it)."""
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=60).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def pool_context(results, spec, t):
    """The existing k = 0..15 pool folders: RTX 5070 Ti, the same inference config, seed salt and checkpoint."""
    out = []
    for d in t["base_dirs"]:
        ctx = T.read(results / d / "context.json")
        done = T.read(results / d / "complete.json")
        if ctx.get("gpu") != D.BASE_GPU or ctx.get("config_sha256") != D.CONFIG_SHA256 or ctx.get("seed_salt") != "study10s" \
                or ctx.get("duration") != 10 or ctx.get("sample_rate") != 48000 or \
                ctx.get("state_sha256") != t.get("checkpoint_sha256") or done.get("k") != D.K_BASE:
            raise ValueError(f"existing pool {d} is not the RTX 5070 Ti k = 0..15 pool of this checkpoint: {ctx}")
        out.append({"dir": d, "context": ctx, "clips": done.get("clips")})
    return out


def gen_cmd(arm, out, k, k_start, state=None, max_prompts=0):
    return [sys.executable, "-X", "utf8", "-B", str(T.ROOT / "code" / "gen10.py"), "--arm", arm, "--split", D.SPLIT,
            "--k", str(k), "--k-start", str(k_start), "--out", str(out), "--require-gpu", D.DEVICE,
            *(["--state", str(state)] if state else []), *(["--max-prompts", str(max_prompts)] if max_prompts else [])]


def checkpoint(results, t):
    path = (results / t["checkpoint"]).resolve()
    path.relative_to((results / "study10s" / "track_a").resolve())
    if not path.is_file() or T.sha(path) != t["checkpoint_sha256"]:
        raise ValueError("controller-resolved checkpoint missing or changed")
    return path


def holder(results, dirs, ident):
    """The one existing pool folder that holds the prompt's k = 0 clip (A0 is split over two folders)."""
    held = [d for d in dirs if (results / d / f"{ident}_k0.json").is_file()]
    if len(held) != 1:
        raise ValueError(f"k = 0..15 clips of {ident} found in {len(held)} folders")
    return held[0]


def xhw(spec, out, env, deadline, results, t, ckpt):
    """REPORT-ONLY: k = 0 of the first XHW_PROMPTS prompts re-generated on the RTX 5090, compared with the stored RTX 5070 Ti
    clip of the same seed (max |diff|, RMS of the difference, correlation, on float audio read from the PCM16 WAVs)."""
    import numpy as np
    import soundfile as sf
    if deadline - time.time() < XHW_RESERVE:
        return {"ok": False, "skipped": f"less than {XHW_RESERVE} s left"}
    rc, sec = run_child(gen_cmd(spec["arm"], out / "xhw", 1, 0, ckpt, D.XHW_PROMPTS), out / "logs" / "xhw.log", env, out,
                        deadline, 120)
    rec = {"ok": rc == 0, "rc": rc, "wall_seconds": sec, "prompts": [], "note": "report only; never a gate"}
    if rc != 0:
        return rec
    ids = T.panel_ids()[:D.XHW_PROMPTS]
    for ident in ids:
        new_row = T.read(out / "xhw" / spec["arm"] / f"{ident}_k0.json")
        d = holder(results, t["base_dirs"], ident)
        old_row = T.read(results / d / f"{ident}_k0.json")
        a = sf.read(str(out / "xhw" / spec["arm"] / f"{ident}_k0.wav"), dtype="float64", always_2d=True)[0]
        b = sf.read(str(results / d / f"{ident}_k0.wav"), dtype="float64", always_2d=True)[0]
        diff = a - b if a.shape == b.shape else None
        rec["prompts"].append({
            "example_id": ident, "seed_equal": new_row.get("seed") == old_row.get("seed"),
            "new_gpu": new_row.get("gpu"), "ref_gpu": old_row.get("gpu"), "ref_dir": d,
            "identical_wav": new_row.get("wav_sha256") == old_row.get("wav_sha256"),
            "max_abs_diff": float(np.abs(diff).max()) if diff is not None else None,
            "rms_diff": float(np.sqrt(np.mean(diff ** 2))) if diff is not None else None,
            "rms_ref": float(np.sqrt(np.mean(b ** 2))),
            "corr": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if diff is not None and a.std() > 0 and b.std() > 0
            else None})
    return rec


def run_gen(spec, job, out, view, env, deadline, info, results, t):
    info["base_pool"] = pool_context(results, spec, t)
    ckpt = checkpoint(results, t) if spec["arm"] != "A0" else None
    info.update(checkpoint=t.get("checkpoint"), checkpoint_sha256=t.get("checkpoint_sha256"))
    rc, sec = run_child(gen_cmd(spec["arm"], out / "gen", D.K_ALL, D.K_BASE, ckpt), out / "logs" / "gen.log", env, out,
                        deadline, 300)
    info["gen"] = {"rc": rc, "wall_seconds": sec}
    if rc != 0:
        raise RuntimeError(f"gen10 exit {rc}")
    try:
        info["xhw"] = xhw(spec, out, env, deadline, results, t, ckpt)
    except Timeout as exc:
        info["xhw"] = {"ok": False, "skipped": str(exc)}
    except Exception as exc:  # noqa: BLE001 - a report-only diagnostic never fails the generation
        info["xhw"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
    T.write(out / "xhw_report.json", info["xhw"])


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def clip_table(results, spec, t, ids):
    """[(key, example_id, k, wav path, results-relative folder, gen10 row)] for the 640 clips (k = 0..31)."""
    sys.path.insert(0, str(T.ROOT / "code"))
    import splits10
    rows = []
    for ident in ids:
        base = holder(results, t["base_dirs"], ident)
        for k in range(D.K_ALL):
            d = base if k < D.K_BASE else t["gen_out"]
            wav, js = results / d / f"{ident}_k{k}.wav", results / d / f"{ident}_k{k}.json"
            row = T.read(js)
            want_gpu = D.BASE_GPU if k < D.K_BASE else D.DEVICE
            if (row.get("example_id"), row.get("k"), row.get("seed"), row.get("duration")) != \
                    (ident, k, splits10.gen_seed(ident, k), 10) or row.get("gpu") != want_gpu or \
                    row.get("config_sha256") != D.CONFIG_SHA256:
                raise ValueError(f"{js}: row differs (id, k, seed, duration, gpu {want_gpu}, config)")
            if T.sha(wav) != row.get("wav_sha256"):
                raise ValueError(f"{wav} differs from its gen10 row")
            rows.append((f"{ident}_k{k}", ident, k, wav, d, row))
    return rows


def run_score(spec, job, out, view, env, deadline, info, results, t):
    import evalx                                  # byte-identical to the phase-22 bundle's evalx.py (signal_metrics)
    info["base_pool"] = pool_context(results, spec, t)
    ids = T.panel_ids()
    sys.path.insert(0, str(T.ROOT / "code"))
    import splits10
    caps = {p["example_id"]: p["caption"] for p in splits10.build(view, verify=True)[D.SPLIT]}
    clips = clip_table(results, spec, t, ids)
    sc = out / "score"
    (sc / "m3view").mkdir(parents=True)
    T.write(sc / "captions.json", caps)
    for key, _, _, wav, _, _ in clips:            # score_dir reads one folder: link exactly the 640 clips
        (sc / "m3view" / f"{key}.wav").symlink_to(wav)
    cmd = [sys.executable, "-X", "utf8", "-B", str(BUNDLE / "step.py"), "--mode", "score", "--record",
           str(out / "steps" / "score_m3.json"), "--device-name", D.DEVICE, "--", "--dir", str(sc / "m3view"), "--rm", "team",
           "--out", str(sc / "m3.json"), "--captions", str(sc / "captions.json"), "--rm-freeze", str(FREEZE),
           "--expect-split", D.SPLIT_SET]
    rc, sec = run_child(cmd, out / "logs" / "score_m3.log", env, out, deadline, 300)
    info["m3"] = {"rc": rc, "wall_seconds": sec}
    if rc != 0:
        raise RuntimeError(f"M3 scoring exit {rc}")
    res, rec = T.read(sc / "m3.json"), T.read(out / "steps" / "score_m3.json")
    if T.info_problems(res["adapter"]) or res["n"] != len(clips) or rec.get("device") != D.DEVICE:
        raise RuntimeError(f"M3: adapter differs from FREEZE, {res['n']} rows or device {rec.get('device')}")
    m3 = {f"{r['example_id']}_k{r['k']}": r["score"] for r in res["rows"]}
    if set(m3) != {c[0] for c in clips}:
        raise RuntimeError("M3 scores do not cover exactly the 640 clips")
    manifest = [{"key": key, "path": str(wav), "caption": caps[ident]} for key, ident, _, wav, _, _ in clips]
    T.write(sc / "clips.json", manifest)
    child_env = {k: v for k, v in env.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    for part, py, extra in (("audiobox_muq", ACESTEP_PY, []), ("clap", T.M3_SERVER_PYTHON, ["--emb", str(sc / "clap_emb.npy")])):
        rc, sec = run_child([py, "-I", "-B", str(BUNDLE / "ev_models.py"), "--part", part, "--clips", str(sc / "clips.json"),
                             "--out", str(sc / f"{part}.json"), *extra], out / "logs" / f"score_{part}.log", child_env, out,
                            deadline, 120)
        info[part] = {"rc": rc, "wall_seconds": sec}
        if rc != 0:
            raise RuntimeError(f"ev_models {part} exit {rc}")
    abm, cl = T.read(sc / "audiobox_muq.json"), T.read(sc / "clap.json")
    keys = [c["key"] for c in manifest]
    if abm["keys"] != keys or cl["keys"] != keys or set(abm["rows"]) != set(keys) or set(cl["rows"]) != set(keys):
        raise RuntimeError("model scorers returned another clip list")
    errors = [f"{part}:{key}: {rows[key]['error']}" for part, rows in (("audiobox_muq", abm["rows"]), ("clap", cl["rows"]))
              for key in keys if rows[key].get("error")]
    if errors:                                    # an infrastructure fault is a FAIL, never data
        raise RuntimeError(f"scorer errors on {len(errors)} clip(s); first: {errors[0]}"[:1000])
    score_gpu, label = rec.get("device"), D.arm_label(spec)
    table = []
    for key, ident, k, wav, d, row in clips:
        try:
            sig = evalx.signal_metrics(wav)
        except Exception as exc:  # noqa: BLE001 - an unreadable clip is an infrastructure fault
            raise RuntimeError(f"signal metrics of {key} failed: {type(exc).__name__}: {exc}"[:500]) from exc
        r = {"arm": label, "update": spec["update"], "example_id": ident, "k": k,
             "pool_half": "k0_15" if k < D.K_BASE else "k16_31", "seed": row.get("seed"), "wav_sha256": row.get("wav_sha256"),
             "gen_gpu": row.get("gpu"), "gen_seconds": row.get("generation_seconds"), "score_gpu": score_gpu, "source_dir": d,
             "m3": m3[key], **{x: abm["rows"][key].get(x) for x in ("pq", "ce", "cu", "pc", "muq")},
             "clap": cl["rows"][key].get("clap"), **sig,
             **{x: row.get(x) for x in ("trailing_silent_seconds", "silence_fraction", "clipping_ratio", "oldRM_mean")}}
        table.append({c: (r[c] if not isinstance(r[c], float) or math.isfinite(r[c]) else None) for c in D.COLUMNS})
    nonfinite = {m: sum(1 for r in table if not finite(r[m])) for m in D.METRICS}
    gen_s = {h: [r["gen_seconds"] for r in table if r["pool_half"] == h and finite(r["gen_seconds"])]
             for h in ("k0_15", "k16_31")}
    T.write(out / "bon_scores.json", {
        "job": job, "arm": label, "update": spec["update"], "label": D.LABEL, "prompts": len(ids), "k": D.K_ALL,
        "clips": len(table), "columns": list(D.COLUMNS), "nonfinite": nonfinite, "prereg": D.PREREG,
        "prereg_sha256": T.sha(T.ROOT / D.PREREG),
        "hardware": {"k0_15_gen_gpu": D.BASE_GPU, "k16_31_gen_gpu": D.DEVICE, "score_gpu": score_gpu,
                     "nvidia_smi": info.get("gpu"), "gen_seconds_mean": {h: (sum(v) / len(v) if v else None)
                                                                         for h, v in gen_s.items()}},
        "scorer": {"m3_adapter_version": T.freeze()["adapter_info"]["version"], "m3_wall_seconds": info["m3"]["wall_seconds"],
                   "m3_scored": rec.get("scored"), "audiobox_muq": abm["meta"], "clap": cl["meta"],
                   "audiobox_muq_wall_seconds": info["audiobox_muq"]["wall_seconds"],
                   "clap_wall_seconds": info["clap"]["wall_seconds"], "m3_server_runtime": rec.get("m3_server_runtime")},
        "base_pool": info["base_pool"], "gen_out": t["gen_out"], "checkpoint_sha256": t.get("checkpoint_sha256"),
        "rows": table})
    with open(out / "bon_scores.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(D.COLUMNS)
        for r in table:
            w.writerow(["" if r[c] is None else repr(r[c]) if isinstance(r[c], float) else r[c] for c in D.COLUMNS])


KINDS = {"t22bon_gen": run_gen, "t22bon_score": run_score}


def main(args):
    t_start = time.time()
    ticket = json.loads(args.ticket.read_text())
    spec, t = check_ticket(ticket, need_slurm=not (args.dry_run or args.no_slurm))
    gcca = Path(os.environ.get("GCCA_ROOT", "")).resolve() if os.environ.get("GCCA_ROOT") else None
    if gcca is None or any(not (gcca / f).is_file() for f in GCCA_FILES):
        raise ValueError("GCCA_ROOT is not set or lacks the prompt manifests / RM head")
    bad = T.rm_problems()
    if bad:
        raise ValueError("rm/ differs from the pinned public copy: " + "; ".join(bad))
    results, job = args.results.resolve(), ticket["job"]
    out, rel = out_dir(results, job)
    if args.dry_run:
        print(json.dumps({"job": job, "kind": spec["kind"], "out": str(out), "spec": spec, "t22bon": t,
                          "env_problems_now": T.env_problems(os.environ)}, indent=1))
        return 0
    for d in ("steps", "logs", "work"):
        (out / d).mkdir(parents=True)
    info = {"job": job, "kind": spec["kind"], "arm": spec["arm"], "update": spec["update"], "timed_out": False,
            "failed": False, "error": None, "gpu": gpu_name()}
    try:
        env = T.pinned_env(os.environ, out)
        view = T.make_gcca_view(gcca, out)
        env.update(TNFT_ROOT=str(T.install_tree(out)), GCCA_ROOT=str(view))   # as the phase-22 launcher (pinned tree)
        info["env_pin"] = {k: env[k] for k in T.ENV_PIN} | {"ACESTEP_PROJECT_ROOT": env["ACESTEP_PROJECT_ROOT"]}
        KINDS[spec["kind"]](spec, job, out, view, env, args.deadline, info, results, t)
    except Timeout as exc:
        info.update(timed_out=True, error=str(exc)[:1000])
    except Exception as exc:  # noqa: BLE001 - recorded; run_job decides from the folder
        info.update(failed=True, error=f"{type(exc).__name__}: {exc}"[:1000])
    info["elapsed_seconds"] = round(time.time() - t_start, 1)
    state = "TIMEOUT" if info["timed_out"] else "FAIL" if info["failed"] else "COMPLETED"
    T.write(out / "launcher_info.json", info)
    T.write(args.outcome, {"state": state, "job": job, "kind": spec["kind"], "out_dir": rel.as_posix(),
                           "error": info.get("error"), "elapsed_seconds": info["elapsed_seconds"],
                           "note": "launcher claims only; run_job's phase-22d acceptance decides PASS / FAIL"})
    return TIMEOUT_EXIT if state == "TIMEOUT" else 0 if state == "COMPLETED" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ticket", "results", "stage", "outcome"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-slurm", action="store_true", help="run without a Slurm allocation (standalone use)")
    sys.exit(main(parser.parse_args()))
