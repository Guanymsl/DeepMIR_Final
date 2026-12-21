"""Expr4 test generation (owner: trainer): generate(cfg, model) for model in baseline | ddpo | diffusion_nft.

One clip per test prompt, seed seed_for("expr4_test", sample_id), identical inputs (gen_prompt, "[Instrumental]",
instrumental), sampler (stock ACE-Step Euler ODE), 50 steps, shift 1.0, guidance 1.0 for the three models; only the
LoRA differs (baseline = initial LoRA with B = 0, i.e. the base model; ddpo / diffusion_nft = round-200 LoRA).
Raw 10-s output: no selection, no repair, no loudness change; float32 WAV. A technical failure is retried with the
same seed. Writes outputs/<model>/<sample_id>.wav, outputs/<model>/manifest.csv, outputs/<model>/STATUS.json and
the merged outputs/generation_manifest.csv. All three models must be generated on the same GPU type.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch

import common as C
from train import check_audio, ckpt_name, complete_checkpoint, with_retries, write_wav

MANIFEST = ["model", "sample_id", "seed", "checkpoint", "checkpoint_sha256", "wav_path", "wav_sha256", "duration_s",
            "sample_rate", "gpu", "retries", "notes"]


def model_state(cfg: dict, model: str, policy) -> tuple[dict, str, str]:
    """(LoRA state, checkpoint label, checkpoint sha256) of a model; refuses incomplete or foreign training runs."""
    if model == "baseline":
        ref = policy.reference_state
        if not any("lora_B" in k for k in ref) or any(bool(v.any()) for k, v in ref.items() if "lora_B" in k):
            raise RuntimeError("baseline LoRA is not the untrained init (some lora_B != 0)")
        label = f"{getattr(policy, 'acestep_model_config', 'base')} + initial LoRA (B = 0), sha {policy.lora_sha256(ref)[:12]}"
        return ref, label, str(getattr(policy, "checkpoint_sha256", ""))
    if model not in C.METHODS:
        raise ValueError(model)
    rd = C.run_dir(cfg, model)
    r = int(cfg["inference"]["checkpoint_round"])
    st = C.read_json(rd / "STATUS.json", {})
    if st.get("state") != "PASS" or int(st.get("rounds_done", -1)) != r:
        raise RuntimeError(f"runs/{model} is not a PASSed run at round {r} (STATUS {st.get('state')}, "
                           f"round {st.get('rounds_done')}); generate this model after its training passes")
    d = rd / "checkpoints" / ckpt_name(r)
    meta = complete_checkpoint(d)
    if not meta or meta["round"] != r:
        raise RuntimeError(f"checkpoint {d} is incomplete or not round {r}")
    sd = torch.load(d / "state.pt", map_location="cpu", weights_only=False)
    if sd["fingerprint"] != C.train_fingerprint(cfg):
        raise RuntimeError(f"runs/{model} was trained under another config (fingerprint differs)")
    mine = policy.capture()
    if set(sd["lora"]) != set(mine) or any(sd["lora"][k].shape != mine[k].shape for k in mine):
        raise RuntimeError("checkpoint LoRA layout differs from the policy")
    if sd["reference_sha256"] != policy.lora_sha256(policy.reference_state):
        raise RuntimeError("checkpoint was trained from another LoRA init")
    return sd["lora"], f"runs/{model}/checkpoints/{ckpt_name(r)}/state.pt", meta["state_sha256"]


_POLICY: dict = {}


def _policy(cfg: dict):
    """One ACE-Step policy per process (run.py --stage inference without --model generates the 3 models in turn)."""
    key = C.train_fingerprint(cfg)
    if key not in _POLICY:
        from algorithms.policy import build_policy
        _POLICY.clear()
        _POLICY[key] = build_policy(cfg)
    return _POLICY[key]


def generate(cfg: dict, model: str, *, policy=None, log=None, n_prompts: int | None = None) -> dict:
    """Generate (resumably) the test clips of one model. Writes outputs/<model>/STATUS.json. One job per model folder
    (heartbeat lock outputs/<model>/.run.lock)."""
    if model not in C.MODELS:
        raise ValueError(f"--model must be one of {C.MODELS}")
    out = C.path(cfg, "outputs", model)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "inference.log")
    with C.dir_lock(out / ".run.lock", wait_s=420, poll_s=15, log=log):
        return _generate_locked(cfg, model, out, policy, log, n_prompts)


def _generate_locked(cfg, model, out, policy, log, n_prompts) -> dict:
    import signal

    import train as T
    smoke = bool(cfg.get("_smoke"))
    C.archive_status(out)
    t0 = time.time()
    rows_done: list[dict] = []
    old_term = signal.signal(signal.SIGTERM, T._sigterm) if hasattr(signal, "SIGTERM") else None
    try:
        lock_sha = None
        if not smoke:
            lock_sha = C.verify_lock(cfg)["sha256"]
        test = C.load_split(cfg, "test")[: n_prompts or None]
        if not smoke and len(test) != int(cfg["data"]["n_test"]):
            raise RuntimeError(f"test.csv has {len(test)} rows, expected {cfg['data']['n_test']}")
        C.write_status(out, "RUNNING", "inference", model=model, done=0, total=len(test))
        if policy is None:
            policy = _policy(cfg)
        state, ckpt, ck_sha = model_state(cfg, model, policy)
        gpu = policy.gpu_name()
        ctx = {"model": model, "checkpoint": ckpt, "checkpoint_sha256": ck_sha, "gpu": gpu,
               "sampler": {k: cfg["train"]["acestep"][k] for k in ("model_config", "steps", "shift", "guidance")},
               "sample_rate": cfg["sample_rate"], "duration_s": cfg["duration_s"], "seed_salt": "expr4_test",
               "data_lock_sha256": lock_sha,
               "prompts_sha256": C.sha256_text("\n".join(f"{r['sample_id']}\t{r['gen_prompt']}" for r in test))}
        old = C.read_json(out / "context.json")
        if old is not None and old != ctx:
            raise RuntimeError(f"outputs/{model} was generated in another context {old}; refusing to mix")
        for m in C.MODELS:
            other = C.read_json(C.path(cfg, "outputs", m, "context.json"))
            if other and m != model and other["gpu"] != gpu:
                raise RuntimeError(f"outputs/{m} was generated on {other['gpu']}, this job runs on {gpu}; "
                                   "the three models must share one GPU type")
        C.write_json(out / "context.json", ctx)
        have = {r["sample_id"]: r for r in (C.read_csv(out / "manifest.csv") if (out / "manifest.csv").is_file() else [])}
        sub = cfg["train"]["acestep"]["audio_subtype"]
        for i, row in enumerate(test):
            sid, seed = row["sample_id"], C.seed_for("expr4_test", row["sample_id"])
            wav = out / f"{sid}.wav"
            prev = have.get(sid)
            if prev and wav.is_file() and int(prev["seed"]) == seed and C.sha256_file(wav) == prev["wav_sha256"]:
                rows_done.append(prev)
                continue
            (wave, sr), retries = with_retries(lambda: policy.generate(row["gen_prompt"], seed, state),
                                               int(cfg["train"]["gen_retries"]), log, f"{model} {sid}")
            a = check_audio(wave, sr, cfg)
            notes = []
            if a["peak"] >= 1.0:
                notes.append(f"peak {a['peak']:.3f} >= 1 (kept raw, float WAV)")
            if a["peak"] < float(cfg["train"]["guards"]["silent_peak"]):
                notes.append("silent output (kept)")
            rec = {"model": model, "sample_id": sid, "seed": seed, "checkpoint": ckpt, "checkpoint_sha256": ck_sha,
                   "wav_path": C.rel(cfg, wav), "wav_sha256": write_wav(wav, wave, sr, sub),
                   "duration_s": a["duration_s"], "sample_rate": sr, "gpu": gpu, "retries": retries,
                   "notes": "; ".join(notes)}
            have[sid] = rec
            rows_done.append(rec)
            C.write_csv(out / "manifest.csv", [have[r["sample_id"]] for r in test if r["sample_id"] in have], MANIFEST)
            log(f"{model} {i + 1}/{len(test)} {sid} seed {seed} peak {a['peak']:.3f} retries {retries}")
        repro = _repro(cfg, policy, state, test, out, log)
        merge_manifest(cfg)
        return C.write_status(out, "PASS", "inference", model=model, done=len(rows_done), total=len(test),
                              retries=sum(int(r["retries"]) for r in rows_done), checkpoint=ckpt,
                              checkpoint_sha256=ck_sha, gpu=gpu, repro=repro, seconds=time.time() - t0,
                              peak_rss_tree_gb=C.rss_gb(), **C.torch_peaks(reset=False),
                              recovery=f"python3 run.py --stage inference --model {model}")
    except BaseException as e:
        C.write_status(out, "FAIL", "inference", model=model, done=len(rows_done), **C.fail_record(e),
                       recovery=f"python3 run.py --stage inference --model {model}")
        raise
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)


def _repro(cfg, policy, state, test, out, log) -> dict:
    """Re-generate the first N clips and compare with the stored float WAV (determinism record; not a gate)."""
    import soundfile as sf
    n = int(cfg["inference"]["repro_check"])
    diffs = {}
    for row in test[:n]:
        wave, _ = policy.generate(row["gen_prompt"], C.seed_for("expr4_test", row["sample_id"]), state)
        stored, _ = sf.read(str(out / f"{row['sample_id']}.wav"), dtype="float32", always_2d=True)
        new = wave.detach().float().cpu().numpy().T
        diffs[row["sample_id"]] = float(abs(new - stored).max()) if new.shape == stored.shape else None
    if diffs:
        log(f"repro max |diff| {diffs}")
    return {"clips": len(diffs), "max_abs_diff": diffs}


def merge_manifest(cfg: dict) -> None:
    """outputs/generation_manifest.csv = the per-model manifests, rebuilt under a lock (jobs may overlap)."""
    with C.dir_lock(C.path(cfg, "outputs", ".manifest.lock"), wait_s=600, poll_s=2):
        rows = []
        for m in C.MODELS:
            p = C.path(cfg, "outputs", m, "manifest.csv")
            if p.is_file():
                rows += C.read_csv(p)
        C.write_csv(C.path(cfg, "outputs", "generation_manifest.csv"), rows, MANIFEST)


# ---------------------------------------------------------------------------------------------------- smoke (gen part)
def smoke_gen(cfg: dict, mock_rm: bool = False, policy=None, reward=None) -> dict:
    """5090 smoke: generation of 2 test prompts for the three model kinds, 10-s audio, M3 sanity, LoRA zero effect,
    resources, and the eval pipeline on the same tiny tree. Isolated under $EXPR4_ROOT/smoke/gen."""
    import shutil

    import numpy as np

    import train as T
    sroot = C.path(cfg, "smoke", "gen")
    for d in ("outputs", "runs", "data", "eval"):
        shutil.rmtree(sroot / d, ignore_errors=True)
    log = C.Log(sroot / "smoke_gen.log")
    sc = cfg["smoke"]
    n = int(sc["test_prompts"])
    C.archive_status(sroot)
    C.write_status(sroot, "RUNNING", "smoke_gen")
    checks, report = {}, {"label": "SMOKE - not a result", "part": "gen", "mock_rm": mock_rm}
    monitor = C.ResourceMonitor(every=0.5, gpu_every=5).start()
    own = reward is None
    try:
        rows, src = T._smoke_rows(cfg, "test", n, log)
        refs = 0
        for r in rows:
            p = C.path(cfg, "data", "references", f"{r['sample_id']}.wav") if cfg.get("root") else None
            if p is not None and p.is_file():
                dst = sroot / "data" / "references" / f"{r['sample_id']}.wav"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst)
                r["reference_path"] = f"data/references/{r['sample_id']}.wav"
                refs += 1
        T._write_rows(sroot / "data" / "test.csv", rows)
        report["prompt_source"], report["references"] = src, refs
        R = int(sc["rounds"])
        scfg = C.with_root(cfg, sroot, _smoke=True)
        scfg["inference"] = dict(cfg["inference"], checkpoint_round=R)
        scfg["eval"] = dict(cfg["eval"], n_prompts=n, require_lock=False)
        t0 = time.time()
        if policy is None:
            from algorithms.policy import build_policy
            policy = build_policy(cfg)
        report["load_policy"] = {"seconds": time.time() - t0, "rss_tree_gb": C.rss_gb(), **C.torch_peaks(reset=False)}
        t0 = time.time()
        if reward is None:
            import reward as RW
            reward = RW.build_reward(cfg, mock=mock_rm)
        report["load_reward"] = {"seconds": time.time() - t0, "rss_tree_gb": C.rss_gb(), "gpu_used_gb": C.nvidia_used_gb()}
        report["reward_info"] = reward.info()
        report["policy_identity"] = policy.identity() if hasattr(policy, "identity") else None
        ze = policy.zero_effect_check(rows[0]["gen_prompt"], C.seed_for("expr4_test", rows[0]["sample_id"]))
        tol = float(sc["zero_effect_tol"])
        report["zero_effect"] = ze
        checks["lora_zero_effect"] = ze["lora_B_all_zero"] and ze["velocity_rel_diff"] <= tol  # waveform: recorded
        _synthetic_checkpoints(scfg, policy, R)
        for m in C.MODELS:
            t0 = time.time()
            st = generate(scfg, m, policy=policy, log=log)
            report[f"generate_{m}"] = {"seconds": time.time() - t0, "status": st["state"], "repro": st["repro"]}
        man = C.read_csv(sroot / "outputs" / "generation_manifest.csv")
        checks["manifest_complete"] = sorted((x["model"], x["sample_id"]) for x in man) == \
            sorted((m, r["sample_id"]) for m in C.MODELS for r in rows)
        checks["audio_10s_48k"] = all(abs(float(x["duration_s"]) - cfg["duration_s"]) < 1e-9 and
                                      int(x["sample_rate"]) == cfg["sample_rate"] for x in man)
        checks["test_seeds"] = all(int(x["seed"]) == C.seed_for("expr4_test", x["sample_id"]) for x in man)
        import soundfile as sf
        waves = {(x["model"], x["sample_id"]): torch.from_numpy(sf.read(str(sroot / x["wav_path"]), dtype="float32",
                                                                       always_2d=True)[0].T.copy()) for x in man}
        checks["models_differ"] = any(not torch.equal(waves[("baseline", r["sample_id"])], waves[("ddpo", r["sample_id"])])
                                      for r in rows)
        clips = torch.stack(list(waves.values()))
        texts = [next(r for r in rows if r["sample_id"] == sid)[cfg["train"]["reward"]["text_field"]] for _, sid in waves]
        s1 = reward.score(clips, cfg["sample_rate"], texts)
        s2 = reward.score(clips, cfg["sample_rate"], texts)
        probe = T._probe_audio(cfg)
        sp = reward.score(probe, cfg["sample_rate"], [texts[0]] * len(probe))
        report["m3"] = {"clips": {f"{m}/{sid}": float(v) for (m, sid), v in zip(waves, s1)},
                        "probe_noise_chord": sp.tolist(), "mean": float(np.mean(s1)), "std": float(np.std(s1))}
        checks["m3_finite"] = bool(np.isfinite(s1).all() and np.isfinite(sp).all())
        checks["m3_deterministic"] = bool(np.array_equal(s1, s2))
        checks["m3_not_constant"] = float(np.std(np.concatenate([s1, sp]))) > 0
        checks["m3_magnitude_sane"] = bool(np.abs(np.concatenate([s1, sp])).max() < 1e3)
        if refs == n:
            rc = C.call_in_env(scfg, "eval", "eval:run_eval", log=log)
            ev = C.read_json(sroot / "eval" / "STATUS.json", {})
            report["eval_pipeline"] = {"exit_code": rc, "status": ev}
            checks["eval_pipeline"] = rc == 0 and ev.get("state") == "PASS"
        else:
            report["eval_pipeline"] = "SKIPPED: no locked references for the smoke prompts"
        peaks = monitor.stop()
        report["resources"] = {"peak_rss_tree_gb": peaks["rss_gb"], "peak_gpu_used_gb_nvidia_smi": peaks["gpu_used_gb"],
                               **C.torch_peaks(reset=False),
                               "seconds_per_clip": {m: report[f"generate_{m}"]["seconds"] / max(n, 1) for m in C.MODELS},
                               "slurm_mem_gb_recommended": int(np.ceil(float(sc["mem_margin"]) * peaks["rss_gb"] + 4)),
                               "note": "seconds_per_clip includes the repro re-generation of the first clip"}
        report["checks"] = checks
        C.write_json(sroot / "SMOKE_REPORT.json", report)
        ok = all(checks.values())
        return C.write_status(sroot, "PASS" if ok else "FAIL", "smoke_gen", checks=checks,
                              failed=[k for k, v in checks.items() if not v], resources=report["resources"],
                              eval_pipeline=report["eval_pipeline"] if isinstance(report["eval_pipeline"], str) else
                              report["eval_pipeline"]["exit_code"], report="smoke/gen/SMOKE_REPORT.json", mock_rm=mock_rm)
    except BaseException as e:
        peaks = monitor.stop()
        report["checks"], report["error"] = checks, C.fail_record(e)
        C.write_json(sroot / "SMOKE_REPORT.json", report)
        C.write_status(sroot, "FAIL", "smoke_gen", checks=checks, **C.fail_record(e), peak_rss_tree_gb=peaks["rss_gb"])
        raise
    finally:
        if own and reward is not None:
            reward.close()


def _synthetic_checkpoints(scfg: dict, policy, R: int) -> None:
    """SMOKE ONLY: checkpoints in the formal format for ddpo / diffusion_nft whose LoRA is the init with a seeded
    perturbation of lora_B, so the three smoke models differ and the real checkpoint loader is exercised."""
    import train as T
    for i, m in enumerate(C.METHODS):
        g = torch.Generator().manual_seed(1000 + i)
        lora = {k: (v + 1e-3 * torch.randn(v.shape, generator=g)) if "lora_B" in k else v.clone()
                for k, v in policy.reference_state.items()}
        d = C.run_dir(scfg, m) / "checkpoints" / T.ckpt_name(R)
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"format": T.FORMAT, "method": m, "round": R, "lora": lora, "fingerprint": C.train_fingerprint(scfg),
                    "reference_sha256": policy.lora_sha256(policy.reference_state), "smoke_synthetic": True}, d / "state.pt")
        C.write_json(d / "META.json", {"round": R, "method": m, "state_sha256": C.sha256_file(d / "state.pt"),
                                       "smoke_synthetic": True})
        C.write_status(C.run_dir(scfg, m), "PASS", "train", method=m, rounds_done=R, smoke_synthetic=True,
                       note="SMOKE synthetic checkpoint (perturbed lora_B), not a trained model")
