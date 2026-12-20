"""P2_V1_smoke_5090 / P2_V1_smoke_ws2 (type v1_smoke; PHASE2_V1_IMPL.md, PHASE2_V1_VS_15_PREREG.md section B).
SMOKE - not a result. One v1 policy (algorithms/policy_v1) serves every stage; stages run in order and a failed stage
stops the later ones (their checks are reported as not run).

  S1  environment and model: weights manifest (pinned sha256, full per-file sha256), upstream commit / file sha256,
      lyric ids of the policy == the upstream VoiceBpeTokenizer path (pipeline_ace_step.tokenize_lyrics, in a separate
      process with <v1 root>/pydeps appended to sys.path: the language dependencies never enter this process), live
      scheduler grid == TS50 and t * 1000 == scheduler.timesteps bitwise, LoRA layout (r 8 on to_q / to_k / to_v /
      to_out.0 of every block, no adapter on add_* projections, add_* modules never called by the DiT), LoRA
      zero-effect (B = 0; relative velocity difference <= smoke.zero_effect_tol), n_clips 10-s clips (validation
      prompts / seeds, Base) that pass train.check_audio after the tail cut, repeat-generation difference (recorded),
      VRAM peaks.
  S2  M3 (real unless --mock-rm) scores the S1 clips: finite; peak GPU memory of the card (trainer + M3 server,
      nvidia-smi) <= limits.gpu_used_gb.
  S3  3-round NFT through the formal Trainer / ExtTrainer (train_variant.run_smoke: overrides {backend: acestep_v1,
      rounds: 3}, resume test after round 2), first with the mock reward, then with the S2 reward; trainer reserved
      VRAM <= limits.trainer_vram_reserved_gb and card memory <= limits.gpu_used_gb (5070 Ti: 15 / 15.5 GB).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common as C
from ext import result, run_flags

TOKENIZER_PROBE = r'''
import json, sys
root, text = sys.argv[1], sys.argv[2]
sys.path.append(root + "/pydeps")
sys.path.insert(0, root + "/repo")
import acestep.pipeline_ace_step as P
from acestep.language_segmentation import LangSegment, language_filters
from acestep.models.lyrics_utils.lyric_tokenizer import VoiceBpeTokenizer
pipe = P.ACEStepPipeline.__new__(P.ACEStepPipeline)
ls = LangSegment(); ls.setfilters(language_filters.default)
pipe.lang_segment, pipe.lyric_tokenizer = ls, VoiceBpeTokenizer()
print(json.dumps({"ids": [int(i) for i in pipe.tokenize_lyrics(text)], "pydeps": root + "/pydeps"}))
'''
ADD_PROJ = ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")


def tokenizer_probe(root: Path, text: str, timeout: int = 600) -> dict:
    """Upstream lyric ids of `text` from a separate interpreter (-I, pydeps appended at the end of sys.path)."""
    r = subprocess.run([sys.executable, "-I", "-c", TOKENIZER_PROBE, str(root), text], capture_output=True, text=True,
                       timeout=timeout)
    lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
    if r.returncode != 0 or not lines:
        raise RuntimeError(f"upstream tokenizer probe failed (rc {r.returncode}): {r.stderr[-800:]}")
    return json.loads(lines[-1])


def _vram() -> dict:
    if not torch.cuda.is_available():
        return {"max_allocated_gb": None, "max_reserved_gb": None}
    return {"max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "max_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}


def stage_s1(cfg, vcfg, policy, out: Path, exp: dict, log, checks: dict, report: dict) -> list:
    import train as T
    from algorithms import policy_v1 as V1
    s = exp.get("s1") or {}
    rec = {"records": policy.records, "identity": policy.identity()}
    root = V1.v1_root()
    # lyric ids vs the upstream tokenizer path
    probe = tokenizer_probe(root, V1.LYRICS)
    rec["lyric_probe"] = probe
    checks["s1_lyric_ids_match_upstream"] = probe["ids"] == policy.lyric_ids == V1.LYRIC_IDS_INSTRUMENTAL
    checks["s1_vocab_sha256"] = C.sha256_file(root / "repo" / "acestep/models/lyrics_utils/vocab.json") == V1.VOCAB_SHA256
    em = root / "env_manifest.json"
    rec["env_manifest_sha256"] = C.sha256_file(em) if em.is_file() else None
    # sampling grid and the NFT timestep convention
    sched = policy._scheduler(policy.K, device=policy.device)
    tts = [torch.tensor([policy.ts[j]], device=policy.device) * 1000 for j in range(policy.K)]
    checks["s1_grid_is_TS50"] = policy.ts == V1.TS50 and policy.K == 50
    checks["s1_train_timestep_equals_sampler"] = all(bool(torch.equal(tts[j].reshape(()), sched.timesteps[j]))
                                                     for j in range(policy.K))
    # LoRA layout and add_* projections
    lay = policy.lora_info
    rec["lora_layout"] = lay
    want_suffix = sorted(f"{a}.{b}" for a in ("attn", "cross_attn") for b in V1.LORA_TARGETS)
    checks["s1_lora_layout"] = (lay["n_blocks"] == 24 and lay["n_modules"] == 8 * lay["n_blocks"] and not lay["outside_blocks"]
                                and lay["suffixes"] == want_suffix and not lay["add_proj_adapted"])
    checks["s1_lora_fp32_trainable_only"] = (all(p.dtype == torch.float32 and p.requires_grad for p in policy.lora_params)
                                            and policy.frozen_hashes()["non_lora_requires_grad"] == 0)
    calls = {"n": 0}
    hooks = [m.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
             for n, m in policy.transformer.named_modules() if n.split(".")[-1] in ADD_PROJ]
    rec["add_proj_modules"] = len(hooks)
    val = C.load_split(vcfg, "val")[: int(s.get("n_clips", 2))]
    try:
        cond = policy._cond(val[0]["gen_prompt"])
        g = torch.Generator(device="cpu").manual_seed(7)
        x = torch.randn((1, policy.frames, V1.LATENT_C * V1.LATENT_H), generator=g)
        with torch.no_grad():
            policy.velocity(x, torch.tensor([policy.ts[policy.K // 2]]), cond)
    finally:
        for h in hooks:
            h.remove()
    rec["add_proj_calls"] = calls["n"]
    checks["s1_add_proj_off_compute_path"] = calls["n"] == 0
    # zero effect
    ze = policy.zero_effect_check(val[0]["gen_prompt"], C.seed_for("expr4_val", val[0]["sample_id"]))
    rec["zero_effect"] = ze
    checks["s1_lora_zero_effect"] = bool(ze["lora_B_all_zero"]) and ze["velocity_rel_diff"] <= float(cfg["smoke"]["zero_effect_tol"])
    # 10-s clips
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    clips, waves = [], []
    for v in val:
        seed = C.seed_for("expr4_val", v["sample_id"])
        t0 = time.time()
        wave, sr = policy.generate(v["gen_prompt"], seed, policy.reference_state)
        secs = time.time() - t0
        a = T.check_audio(wave, sr, vcfg)
        wav = out / "S1" / f"{v['sample_id']}.wav"
        sha = T.write_wav(wav, wave, sr, vcfg["train"]["acestep"]["audio_subtype"])
        clips.append({"sample_id": v["sample_id"], "seed": seed, "seconds": secs, "decode_samples": policy.last_decode_samples,
                      "expected_decode_samples": V1.output_samples(policy.frames, policy.sr), "samples": int(wave.shape[-1]),
                      "peak": a["peak"], "rms": a["rms"], "wav": C.rel(cfg, wav), "sha256": sha, "text": v[vcfg["train"]["reward"]["text_field"]]})
        waves.append(wave.float())
    w2, _ = policy.generate(val[0]["gen_prompt"], clips[0]["seed"], policy.reference_state)
    rec["repeat_max_abs_diff"] = float((w2 - waves[0]).abs().max())          # recorded, not gated
    rec["clips"] = clips
    rec["vram_generation"] = _vram()
    checks["s1_clips_10s_48k"] = len(clips) == len(val) and all(c["samples"] == 480000 for c in clips)
    checks["s1_clips_not_silent"] = all(c["peak"] >= float(cfg["train"]["guards"]["silent_peak"]) for c in clips)
    checks["s1_tail_cut_lt_50ms"] = all(0 <= c["decode_samples"] - 480000 < 2400 for c in clips)
    report["S1"] = rec
    log(f"S1: {sum(bool(checks[k]) for k in checks if k.startswith('s1_'))}/{sum(k.startswith('s1_') for k in checks)} "
        f"checks pass; clips {[round(c['seconds'], 1) for c in clips]} s; VRAM {rec['vram_generation']}")
    return waves


def stage_s2(cfg, vcfg, reward, waves, out: Path, exp: dict, log, checks: dict, report: dict, monitor) -> None:
    clips = report["S1"]["clips"]
    t0 = time.time()
    scores = reward.score(torch.stack(waves), int(vcfg["sample_rate"]), [c["text"] for c in clips])
    lap = monitor.lap() if monitor else {}
    rec = {"m3": [float(x) for x in scores], "seconds": time.time() - t0, "reward": reward.info() if hasattr(reward, "info") else None,
           "gpu_used_gb_peak": lap.get("gpu_used_gb"), "vram_trainer": _vram()}
    lim = float((exp.get("limits") or {}).get("gpu_used_gb", 15.5))
    checks["s2_m3_finite"] = len(rec["m3"]) == len(clips) and all(np.isfinite(rec["m3"]))
    checks[f"s2_gpu_used_le_{lim:g}gb"] = rec["gpu_used_gb_peak"] is None or rec["gpu_used_gb_peak"] <= lim
    report["S2"] = rec
    log(f"S2: M3 {rec['m3']} ({rec['seconds']:.1f} s), card peak {rec['gpu_used_gb_peak']} GB")


def stage_s3(cfg, policy, mock_reward, reward, out: Path, exp: dict, log, checks: dict, report: dict) -> None:
    from ext import train_variant as TV
    lim = dict(exp.get("limits") or {})
    variant = {"name": "nft3", "method": "diffusion_nft", "overrides": {"backend": "acestep_v1", "rounds": 3},
               "resume_test": True, "resume_after": 2}
    for tag, rw in (("S3_mock", mock_reward), ("S3_m3", reward)):
        sub = {"id": f"{exp['id']}_{tag}", "type": "train_variant", "variants": [variant], "limits": lim}
        res = TV.run_smoke(cfg, sub, out / tag, log, policy=policy, reward=rw)
        for k, v in (res.get("extra") or {}).get("checks", {}).items():
            checks[f"{tag.lower()}_{k}"] = v
        checks[f"{tag.lower()}_pass"] = res.get("state") == "PASS"
        report[tag] = {"state": res.get("state"), "failed": res.get("failed"), "counts": res.get("counts"),
                       "smoke_report": C.rel(cfg, out / tag / "SMOKE_REPORT.json")}
        log(f"{tag}: {res.get('state')} failed={res.get('failed')}")
        if res.get("state") != "PASS":
            break


def run(cfg: dict, exp: dict, out, log, *, policy=None, reward=None) -> dict:
    import reward as R
    from algorithms import policy_v1 as V1
    from ext import train_variant as TV
    out = Path(out)
    flags = run_flags(cfg)
    stages = list(exp.get("stages") or ["S1", "S2", "S3"])
    if stages != ["S1", "S2", "S3"][: len(stages)]:
        raise ValueError(f"stages must be a prefix of S1, S2, S3 (got {stages})")
    checks, report, notes = {}, {"label": "SMOKE - not a result", "stages": stages, "mock_rm": flags["mock_rm"]}, ["SMOKE - not a result"]
    vcfg = TV.apply_overrides(TV.formal_base(cfg), "diffusion_nft", {"backend": "acestep_v1"})
    monitor = C.ResourceMonitor(every=0.5, gpu_every=5).start()
    own_reward = reward is None
    done, err = [], None
    try:
        t0 = time.time()
        if policy is None:
            policy = V1.build_policy_v1(vcfg)
        report["load_seconds"] = time.time() - t0
        report["vram_after_load"] = _vram()
        report["gpu"] = policy.gpu_name()
        if exp.get("gpu_contains"):
            checks["gpu_type"] = str(exp["gpu_contains"]).lower() in str(report["gpu"]).lower()
        waves = stage_s1(cfg, vcfg, policy, out, exp, log, checks, report)
        done.append("S1")
        if "S2" in stages and all(v for k, v in checks.items() if k.startswith("s1_")):
            if reward is None:
                reward = R.build_reward(vcfg, mock=flags["mock_rm"])
            stage_s2(cfg, vcfg, reward, waves, out, exp, log, checks, report, monitor)
            done.append("S2")
        if "S3" in stages and done == ["S1", "S2"] and all(v for k, v in checks.items() if k.startswith("s2_")):
            stage_s3(cfg, policy, R.MockReward(), reward, out, exp, log, checks, report)
            done.append("S3")
    except Exception as e:  # noqa: BLE001 - recorded as a failed check, STATUS written by run_ext
        err = C.fail_record(e)
        report["error"] = err
        checks["no_exception"] = False
        log(f"v1 smoke: exception {type(e).__name__}: {e}")
    finally:
        report["peaks"] = monitor.stop()
        if own_reward and reward is not None:
            reward.close()
    for s in stages:
        if s not in done:
            checks[f"{s.lower()}_ran"] = False
    C.write_json(out / "SMOKE_REPORT.json", report)
    failed = sorted(k for k, v in checks.items() if not v)
    counts = {"stages_done": done}
    expected = {"stages_done": stages}
    return result(counts, expected, failed, notes, [out / "SMOKE_REPORT.json"], checks=checks,
                  peak_gpu_used_gb=report["peaks"].get("gpu_used_gb"))
