"""Expr4 training (owner: trainer): train(cfg, method) for A1 (ddpo) / A3 (diffusion_nft), and the smoke parts.

One run = runs/<method>/ under $EXPR4_ROOT:
  resolved_config.yaml   training_log.csv (one row per rollout round)   ddpo_parity_events.csv (A1)
  resources.csv   train.log   frozen_hashes.json   STATUS.json (RUNNING | PASS | FAIL)
  checkpoints/round_{000,050,100,150,200}/ and checkpoints/latest/  (state.pt + META.json; META is written last)
  val/round_XXX/<sample_id>.wav + val_m3.csv + COMPLETE.json; val_m3.csv (all rounds)
Round r = 1..200 uses the train prompt with order r-1 (single shuffle shared by both methods) and the rollout seeds
seed_for("expr4_train", r, k), k = 0..G-1; training timesteps seed_for("expr4_train", r, k, "timestep") and NFT
noise seed_for("expr4_train", r, k, j, "noise") are shared too. Validation: seed_for("expr4_val", sample_id).
Round 0 validation (initial LoRA = base model) is generated once in runs/_shared_round0 and copied to both runs.
"""
from __future__ import annotations

import copy
import math
import os
import random
import shutil
import signal
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

import common as C

FORMAT = "expr4-ckpt-v1"
LOG_FIELDS = (["round", "prompt_sample_id", "seeds", "raw_rewards"] + [f"raw_reward_{k}" for k in range(4)]
              + ["reward_mean", "reward_std", "loss_input_values"] + [f"loss_input_{k}" for k in range(4)]
              + ["loss", "grad_norm", "lr", "optimizer_steps", "backward_calls", "skipped", "logprob_check_max",
                 "seconds", "peak_vram_gb", "rss_gb",
                 "method", "loss_input_kind", "zero_variance"] + [f"advantage_{k}" for k in range(4)]
              + ["optimizer_steps_cum", "backward_calls_cum", "skipped_cum", "generated_samples", "gen_retries",
                 "reference_deviation", "ddpo_kl", "ddpo_clip_fraction", "ddpo_ratio_outside_fraction",
                 "ddpo_parity_events", "ddpo_first_pass_max", "ddpo_mean_gap_max",
                 "nft_policy_loss", "nft_old_deviation", "nft_old_decay",
                 "silent_clips", "audio_peak_max", "seconds_rollout", "seconds_reward", "seconds_update",
                 "peak_vram_reserved_gb", "rss_tree_gb", "gpu_used_gb"])
VAL_FIELDS = ["round", "sample_id", "seed", "wav_path", "wav_sha256", "m3", "duration_s", "sample_rate", "peak", "rms",
              "gpu", "lora_sha256", "shared_from"]
EVENT_FIELDS = ["round", "sample", "step", "gap", "action"]
RES_FIELDS = ["round", "seconds", "peak_vram_gb", "peak_vram_reserved_gb", "rss_gb", "rss_tree_gb", "gpu_used_gb",
              "disk_free_gb"]
BUILTIN_PROMPTS = ["calm solo piano melody with soft reverb", "upbeat electronic dance track with punchy drums and synth bass",
                   "warm acoustic guitar fingerpicking, mellow and slow", "cinematic orchestral strings with timpani",
                   "lo-fi hip hop beat with vinyl crackle, instrumental", "jazz trio with brushed drums and walking bass"]


class Interrupted(KeyboardInterrupt):
    pass


def _sigterm(*_):
    raise Interrupted("SIGTERM (Slurm time limit or cancel)")


# ---------------------------------------------------------------------------------------------------- helpers
def rng_state() -> dict:
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": np.random.get_state(), "python": random.getstate()}


def restore_rng(s: dict) -> None:
    torch.set_rng_state(s["torch"])
    if torch.cuda.is_available() and s["cuda"]:
        torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def check_audio(wave: torch.Tensor, sr: int, cfg: dict) -> dict:
    """Raw output must be finite, at the expected rate and exactly duration_s long (never padded or cut)."""
    from algorithms import NonRetryableError
    n = int(round(cfg["duration_s"] * cfg["sample_rate"]))
    if sr != cfg["sample_rate"] or wave.ndim != 2 or wave.shape[-1] != n:
        raise RuntimeError(f"generated audio has shape {tuple(wave.shape)} at {sr} Hz, expected [C, {n}] at {cfg['sample_rate']} Hz")
    peak = float(wave.abs().max())
    if not math.isfinite(peak):
        raise NonRetryableError("generated audio is not finite")
    return {"peak": peak, "rms": float(wave.float().square().mean().sqrt()), "duration_s": wave.shape[-1] / sr}


def write_wav(p: Path, wave: torch.Tensor, sr: int, subtype: str) -> str:
    """Raw clip -> WAV (no gain, no clipping). FLOAT is written by hand (IEEE-float WAV, fmt + fact + data chunks):
    libsndfile adds a PEAK chunk with a wall-clock timestamp, which would make identical audio hash differently."""
    import soundfile as sf
    import struct
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    x = wave.detach().float().cpu().numpy().T                    # [N, C]
    if subtype == "FLOAT":
        n, ch = x.shape
        data = np.ascontiguousarray(x, dtype="<f4").tobytes()
        fmt = struct.pack("<HHIIHHH", 3, ch, sr, sr * ch * 4, ch * 4, 32, 0)
        body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"fact" + struct.pack("<II", 4, n)
                + b"data" + struct.pack("<I", len(data)) + data)
        tmp.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    else:
        sf.write(str(tmp), x, sr, subtype=subtype, format="WAV")
    os.replace(tmp, p)
    return C.sha256_file(p)


def with_retries(fn, retries: int, log, what: str):
    """Technical failures are retried with the SAME inputs (same seed); NonRetryableError is not retried."""
    from algorithms import NonRetryableError
    for attempt in range(retries + 1):
        try:
            return fn(), attempt
        except (NonRetryableError, KeyboardInterrupt):
            raise
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                raise
            log(f"{what}: technical failure ({type(e).__name__}: {e}); retry {attempt + 1}/{retries} with the same seed")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def code_files(method: str | None = None) -> list[Path]:
    from algorithms import TNFT_ROOT
    import reward as R
    gcca = Path(os.environ.get("GCCA_ROOT", "/nonexistent"))
    return [C.HERE / "common.py", C.HERE / "train.py", C.HERE / "reward.py", C.HERE / "algorithms" / "__init__.py",
            C.HERE / "algorithms" / "policy.py", C.HERE / "algorithms" / "ddpo.py", C.HERE / "algorithms" / "diffusion_nft.py",
            TNFT_ROOT / "tnft" / "generator.py", TNFT_ROOT / "tnft" / "ddpo.py", TNFT_ROOT / "tnft" / "objective.py",
            TNFT_ROOT / "tnft" / "runtime.py", gcca / "src" / "gcca" / "ace_step" / "policy.py",
            R.ADAPTER_DIR / "reward_adapter.py", R.ADAPTER_DIR / "m3_score_server.py"]


def code_record() -> dict:
    """sha256 of every file that defines training; CRLF / LF differences are normalised away."""
    out = {}
    for f in code_files():
        name = C._code_name(f)
        out[name] = (__import__("hashlib").sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                     if f.is_file() else None)
    return out


def ckpt_name(r: int) -> str:
    return f"round_{r:03d}"


def complete_checkpoint(d: Path) -> dict | None:
    meta = C.read_json(d / "META.json")
    if not meta or not (d / "state.pt").is_file() or C.sha256_file(d / "state.pt") != meta.get("state_sha256"):
        return None
    return meta


def run_dir_for(cfg: dict, method: str) -> Path:
    """runs/<method>/ (formal), or the folder an extension run sets in cfg["_run_dir"] (not part of any fingerprint)."""
    return Path(cfg["_run_dir"]) if cfg.get("_run_dir") else C.run_dir(cfg, method)


# ---------------------------------------------------------------------------------------------------- trainer
class Trainer:
    # Extension hooks (ext/train_variant.ExtTrainer overrides them); the formal values below are the Expr4 ones.
    LOG_FIELDS = LOG_FIELDS
    EXTRA_CSVS: tuple = ()                                # (file name, fields) archived on resume like the log

    def __init__(self, cfg: dict, method: str, policy, reward, log=print, smoke: bool = False):
        from algorithms import setup_paths
        if method not in C.METHODS:
            raise ValueError(method)
        self.cfg, self.method, self.policy, self.reward, self.log, self.smoke = cfg, method, policy, reward, log, smoke
        tc = self.tc = cfg["train"]
        sc = cfg["smoke"]
        self.rounds = int(sc["rounds"] if smoke else tc["rounds"])
        self.ckpt_rounds = sorted(int(x) for x in (sc["checkpoint_rounds"] if smoke else tc["checkpoint_rounds"]))
        self.G = int(tc["group_size"])
        self._check_shape()
        self.dir = run_dir_for(cfg, method)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lr = float(tc["methods"][method]["learning_rate"])
        o = tc["optimizer"]
        if o["name"] != "adamw" or tc["scheduler"] != "constant":
            raise ValueError("configured optimizer / scheduler not supported")
        self.opt = torch.optim.AdamW(policy.lora_params, lr=self.lr, betas=tuple(o["betas"]), eps=float(o["eps"]),
                                     weight_decay=float(o["weight_decay"]))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda _: 1.0)
        seq = C.train_sequence(C.load_split(cfg, "train"))
        self.train_rows = self._select_train_rows(seq)
        n_val = int(sc["val_prompts"] if smoke else tc["val_prompts"])
        self.val_rows = C.load_split(cfg, "val")[:n_val]
        if len(self.val_rows) != n_val:
            raise RuntimeError(f"{len(self.val_rows)} validation prompts, expected {n_val}")
        self.text_field = tc["reward"]["text_field"]
        self.fp = C.train_fingerprint(cfg)
        self.tnft = setup_paths()
        self.code = self._code_record()
        self.lock_sha = cfg.get("_lock_sha256")
        self.counters = {"round": 0, "optimizer_steps": 0, "backward_calls": 0, "skipped": 0, "generated": 0,
                         "gen_retries": 0, "elapsed": 0.0}
        self.guards = {"silent_streak": 0, "refdev": [], "warnings": []}
        self.parity = {"events": 0, "max": 0.0}
        self.t_start = time.time()

    # ---------------------------------------------------------------- formal shape (extension hooks)
    def _check_shape(self) -> None:
        if int(self.tc["prompts_per_round"]) != 1 or self.G != 4:
            raise ValueError("Expr4 fixes one prompt per round and G = 4")

    def _select_train_rows(self, seq: list[dict]) -> list[dict]:
        if len(seq) < self.rounds or (not self.smoke and len(seq) != self.rounds):
            raise RuntimeError(f"{len(seq)} train prompts for {self.rounds} rounds (each prompt is used exactly once)")
        return seq[: self.rounds]

    def _code_record(self) -> dict:
        return code_record()

    def budget_exhausted(self) -> bool:
        """Formal runs stop at a fixed round count only."""
        return False

    def is_complete(self, target: int) -> bool:
        return self.counters["round"] == target

    # ---------------------------------------------------------------- state
    def state_dict(self) -> dict:
        p = self.policy
        return {"format": FORMAT, "method": self.method, "round": self.counters["round"], "lr": self.lr,
                "lora": p.capture(), "old_lora": {k: v.clone() for k, v in p.old_state.items()},
                "reference_sha256": p.lora_sha256(p.reference_state), "optimizer": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(), "rng": rng_state(),
                "cursor": {"next_round": self.counters["round"] + 1,
                           "next_prompt": (self.train_rows[self.counters["round"]]["sample_id"]
                                           if self.counters["round"] < self.rounds else None)},
                "counters": dict(self.counters, elapsed=self.counters["elapsed"] + time.time() - self.t_start),
                "guards": copy.deepcopy(self.guards), "parity": dict(self.parity), "fingerprint": self.fp,
                "code_sha256": self.code, "data_lock_sha256": self.lock_sha, "smoke": self.smoke}

    def load_state_dict(self, sd: dict) -> None:
        p = self.policy
        why = [k for k, ok in (("format", sd.get("format") == FORMAT), ("method", sd.get("method") == self.method),
                               ("config fingerprint", sd.get("fingerprint") == self.fp),
                               ("code", sd.get("code_sha256") == self.code),
                               ("data lock", sd.get("data_lock_sha256") == self.lock_sha),
                               ("reference LoRA", sd.get("reference_sha256") == p.lora_sha256(p.reference_state)))
               if not ok]
        if why:
            from algorithms import NonRetryableError
            diff = sorted(k for k in set(self.code) | set(sd.get("code_sha256") or {})
                          if (sd.get("code_sha256") or {}).get(k) != self.code.get(k))
            raise NonRetryableError(f"resume refused: {why} differ from the checkpoint" + (f" (code: {diff})" if diff else ""))
        p.assign(sd["lora"])
        p.old_state = {k: v.clone() for k, v in sd["old_lora"].items()}
        self.opt.load_state_dict(sd["optimizer"])
        self.sched.load_state_dict(sd["scheduler"])
        restore_rng(sd["rng"])
        self.counters = dict(sd["counters"])
        self.guards = copy.deepcopy(sd["guards"])
        self.parity = dict(sd["parity"])
        self.t_start = time.time()

    def save_checkpoint(self, name: str) -> dict:
        d = self.dir / "checkpoints" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "META.json").unlink(missing_ok=True)
        tmp = d / "state.pt.tmp"
        torch.save(self.state_dict(), tmp)
        os.replace(tmp, d / "state.pt")
        meta = {"round": self.counters["round"], "method": self.method, "state_sha256": C.sha256_file(d / "state.pt"),
                "lora_sha256": self.policy.lora_sha256(), "fingerprint": self.fp, "written": time.time()}
        C.write_json(d / "META.json", meta)
        return meta

    def checkpoints(self) -> dict:
        out = {}
        for d in sorted((self.dir / "checkpoints").glob("*")) if (self.dir / "checkpoints").is_dir() else []:
            meta = complete_checkpoint(d) if d.is_dir() and not d.name.startswith("_") else None
            if meta:
                out[d.name] = meta
        return out

    # ---------------------------------------------------------------- start / resume
    def start(self, resume_from: int | None = None) -> int:
        """Fresh start (round 0) or resume from the latest complete checkpoint (or `resume_from`)."""
        from algorithms import NonRetryableError
        cks = self.checkpoints()
        if resume_from is not None:
            name = ckpt_name(resume_from)
            if name not in cks:
                raise RuntimeError(f"checkpoint {name} is missing or incomplete")
        elif cks:
            name = max(cks, key=lambda k: (cks[k]["round"], k != "latest"))
        else:
            name = None
        if name is None:
            p = self.policy
            if p.lora_sha256() != p.lora_sha256(p.reference_state) or \
                    any(bool(v.any()) for k, v in p.reference_state.items() if "lora_B" in k):
                raise NonRetryableError("initial LoRA is not the shared init (B must be 0, A from init_seed)")
            self._drop_after(0)                                  # leftovers of a run that died before round 1
            torch.manual_seed(self.cfg["seed"])
            np.random.seed(self.cfg["seed"])
            random.seed(self.cfg["seed"])
            C.write_json(self.dir / "frozen_hashes.json", {"round": 0, "hashes": p.frozen_hashes(),
                                                           "lora_init_sha256": p.lora_sha256()})
            self.save_checkpoint(ckpt_name(0))
            self.log(f"{self.method}: fresh start, LoRA init {p.lora_sha256()[:12]}, "
                     f"{sum(x.numel() for x in p.lora_params)} trainable parameters")
        else:
            r = cks[name]["round"]
            self.load_state_dict(torch.load(self.dir / "checkpoints" / name / "state.pt", map_location="cpu",
                                            weights_only=False))
            self._drop_after(r)
            self.log(f"{self.method}: resumed from {name} (round {r})")
        self._pending_validation()
        return self.counters["round"]

    def _drop_after(self, r: int) -> None:
        """Rows and checkpoints past the resume point are archived (never deleted)."""
        stamp = time.strftime("%Y%m%dT%H%M%S")
        for fname, fields in (("training_log.csv", self.LOG_FIELDS), ("ddpo_parity_events.csv", EVENT_FIELDS),
                              ("resources.csv", RES_FIELDS), *self.EXTRA_CSVS):
            p = self.dir / fname
            if not p.is_file():
                continue
            rows = C.read_csv(p)
            keep = [x for x in rows if int(x["round"]) <= r]
            gone = [x for x in rows if int(x["round"]) > r]
            if gone:
                for x in gone:
                    C.append_csv(self.dir / "discarded" / f"{stamp}_{fname}", x, fields)
                C.write_csv(p, keep, fields)
        for d in list((self.dir / "checkpoints").glob("*")):
            meta = C.read_json(d / "META.json") if d.is_dir() and not d.name.startswith("_") else None
            if meta and meta["round"] > r:
                dst = self.dir / "checkpoints" / f"_superseded_{stamp}" / d.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(d), str(dst))
        for d in list((self.dir / "val").glob("round_*")) if (self.dir / "val").is_dir() else []:
            if int(d.name[6:]) > r:
                dst = self.dir / "discarded" / f"{stamp}_val" / d.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(d), str(dst))

    # ---------------------------------------------------------------- one round
    def round_seeds(self, r: int) -> list[int]:
        return [C.seed_for("expr4_train", r, k) for k in range(self.G)]

    def timesteps(self, r: int) -> list[list[int]]:
        steps, n = int(self.tc["acestep"]["steps"]), int(self.tc["train_timesteps_per_sample"])
        return [torch.randperm(steps, generator=torch.Generator().manual_seed(
            C.seed_for("expr4_train", r, k, "timestep")))[:n].tolist() for k in range(self.G)]

    def noise_seeds(self, r: int, ts: list[list[int]]) -> list[dict]:
        """NFT forward-noising seeds of round r: one per (clip k, training grid index j)."""
        return [{j: C.seed_for("expr4_train", r, k, j, "noise") for j in ts[k]} for k in range(len(ts))]

    def rollout(self, r: int, prompt: str, seeds: list[int], k0: int = 0) -> dict:
        """G clips of one prompt: DDPO Flow-SDE trajectories under the current LoRA, or NFT stock-ODE samples under
        the old policy. k0 offsets the clip index in log messages only (two-stage rollouts)."""
        from algorithms.ddpo import ddpo_rollout
        p, tc = self.policy, self.tc
        retries, waves, sr, trajs, items = 0, [], None, [], []
        for k, s in enumerate(seeds, start=k0):
            if self.method == "ddpo":
                tr, n = with_retries(lambda: ddpo_rollout(p, prompt, s), tc["gen_retries"], self.log, f"round {r} k{k}")
                trajs.append(tr)
                wave, sr = tr.audio, tr.sample_rate
            else:
                (clean, cond, audios), n = with_retries(lambda: p.sample(prompt, [s], old=True), tc["gen_retries"],
                                                        self.log, f"round {r} k{k}")
                items.append((clean, cond))
                wave, sr = audios[0]
            retries += n
            check_audio(wave, sr, self.cfg)
            waves.append(wave.float())
        return {"trajs": trajs, "items": items, "waves": waves, "sr": sr, "retries": retries}

    def update(self, r: int, ro: dict, adv, ts: list[list[int]], *, ddpo_cfg: dict | None = None,
               nft_cfg: dict | None = None, loss_scale: float = 1.0) -> tuple[dict, str]:
        """One optimizer step from the group's advantages (formal: tc["ddpo"] / tc["diffusion_nft"], scale 1)."""
        from algorithms.ddpo import ddpo_update
        from algorithms.diffusion_nft import nft_update, nft_weights
        p, tc = self.policy, self.tc
        clip = float(tc["advantage"]["clip"])
        extra = {} if loss_scale == 1.0 else {"loss_scale": loss_scale}
        if self.method == "ddpo":
            m = ddpo_update(p, self.opt, ro["trajs"], ts, adv, ddpo_cfg or tc["ddpo"], clip, float(tc["max_grad_norm"]),
                            r, **extra)
            kind = "clipped advantage A_i (DDPO)"
        else:
            m = nft_update(p, self.opt, ro["items"], nft_weights(adv, clip), ts, self.noise_seeds(r, ts),
                           nft_cfg or tc["diffusion_nft"], clip, float(tc["max_grad_norm"]), r, **extra)
            kind = "optimality weight r_i (DiffusionNFT)"
        self.sched.step()
        return m, kind

    def run_round(self, r: int) -> dict:
        from algorithms import group_advantages
        tc, row = self.tc, self.train_rows[r - 1]
        prompt, text = row["gen_prompt"], row[self.text_field]
        seeds = self.round_seeds(r)
        t0 = time.time()
        ro = self.rollout(r, prompt, seeds)
        t1 = time.time()
        rewards = self.reward.score(torch.stack(ro["waves"]), ro["sr"], [text] * self.G)
        t2 = time.time()
        adv, std, zero_var = group_advantages(rewards, float(tc["advantage"]["eps"]))
        if zero_var and tc["zero_variance"] != "step":
            raise ValueError("only zero_variance = step is implemented")
        ts = self.timesteps(r)
        m, kind = self.update(r, ro, adv, ts)
        t3 = time.time()
        return self.book(r, row, seeds, ro, rewards, adv, zero_var, m, kind, (t0, t1, t2, t3))

    def book(self, r: int, row: dict, seeds: list[int], ro: dict, rewards, adv, zero_var: bool, m: dict, kind: str,
             times: tuple) -> dict:
        """Counters, parity record, guards and the training-log row of round r (shared by every variant)."""
        from algorithms import NonRetryableError
        tc, waves, retries = self.tc, ro["waves"], ro["retries"]
        t0, t1, t2, t3 = times
        G = len(seeds)
        c = self.counters
        c["round"] = r
        c["optimizer_steps"] += m["optimizer_steps"]
        c["backward_calls"] += m["backward_calls"]
        c["generated"] += G
        c["gen_retries"] += retries
        for e in m.get("parity_events", []):
            C.append_csv(self.dir / "ddpo_parity_events.csv", e, EVENT_FIELDS)
        self.parity["events"] += m.get("ddpo_parity_events", 0)
        self.parity["max"] = max(self.parity["max"], m.get("logprob_check_max", 0.0))
        peaks = [float(w.abs().max()) for w in waves]
        g = tc["guards"]
        silent = sum(x < float(g["silent_peak"]) for x in peaks)
        self.guards["silent_streak"] = self.guards["silent_streak"] + 1 if silent == G else 0
        self.guards["refdev"] = (self.guards["refdev"] + [m["reference_deviation"]])[-int(g["reference_deviation_window"]):]
        w = self.guards["refdev"]
        if len(w) == int(g["reference_deviation_window"]) and sum(w) / len(w) > float(g["reference_deviation_warn"]):
            msg = f"round {r}: mean reference deviation {sum(w) / len(w):.4g} over {len(w)} rounds > warn level"
            if not self.guards["warnings"] or r % 10 == 0:
                self.log("WARNING (no action; reference_deviation is the KL for A1 and |v - v_ref|^2 for A3)", msg)
            self.guards["warnings"] = (self.guards["warnings"] + [msg])[-50:]
        out = {"round": r, "prompt_sample_id": row["sample_id"], "seeds": seeds, "reward_mean": float(np.mean(rewards)),
               "reward_std": float(np.std(rewards)), "loss": m["loss"], "grad_norm": m["grad_norm"],
               "lr": self.opt.param_groups[0]["lr"], "optimizer_steps": m["optimizer_steps"],
               "backward_calls": m["backward_calls"], "skipped": 0, "logprob_check_max": m.get("logprob_check_max"),
               "seconds": t3 - t0, "method": self.method, "loss_input_kind": kind, "zero_variance": int(zero_var),
               "optimizer_steps_cum": c["optimizer_steps"], "backward_calls_cum": c["backward_calls"],
               "skipped_cum": c["skipped"], "generated_samples": c["generated"], "gen_retries": retries,
               "silent_clips": silent, "audio_peak_max": max(peaks), "seconds_rollout": t1 - t0,
               "seconds_reward": t2 - t1, "seconds_update": t3 - t2,
               **{k: m.get(k) for k in ("reference_deviation", "ddpo_kl", "ddpo_clip_fraction",
                                        "ddpo_ratio_outside_fraction", "ddpo_parity_events", "ddpo_first_pass_max",
                                        "ddpo_mean_gap_max", "nft_policy_loss", "nft_old_deviation", "nft_old_decay")}}
        out["raw_rewards"] = [float(x) for x in rewards]                  # ";"-joined in the CSV
        out["loss_input_values"] = [float(x) for x in m["loss_inputs"]]
        for k in range(G):
            out[f"raw_reward_{k}"] = float(rewards[k])
            out[f"loss_input_{k}"] = float(m["loss_inputs"][k])
            out[f"advantage_{k}"] = float(adv[k])
        if self.guards["silent_streak"] >= int(g["silent_rounds"]):
            raise NonRetryableError(f"collapse: every clip silent for {self.guards['silent_streak']} consecutive rounds "
                                    f"(round {r})")
        return out

    # ---------------------------------------------------------------- validation
    def val_dir(self, r: int) -> Path:
        return self.dir / "val" / f"round_{r:03d}"

    def _val_generate(self, out: Path, r: int, state: dict, shared_from: str = "") -> list[dict]:
        p, sub = self.policy, self.tc["acestep"]["audio_subtype"]
        saved = rng_state()
        waves, rows = [], []
        for v in self.val_rows:
            seed = C.seed_for("expr4_val", v["sample_id"])
            (wave, sr), _ = with_retries(lambda: p.generate(v["gen_prompt"], seed, state), self.tc["gen_retries"],
                                         self.log, f"val {v['sample_id']}")
            a = check_audio(wave, sr, self.cfg)
            wav = out / f"{v['sample_id']}.wav"
            rows.append({"round": r, "sample_id": v["sample_id"], "seed": seed, "wav_path": C.rel(self.cfg, wav),
                         "wav_sha256": write_wav(wav, wave, sr, sub), "duration_s": a["duration_s"], "sample_rate": sr,
                         "peak": a["peak"], "rms": a["rms"], "gpu": p.gpu_name(), "lora_sha256": p.lora_sha256(state),
                         "shared_from": shared_from})
            waves.append(wave.float())
        scores = self.reward.score(torch.stack(waves), self.cfg["sample_rate"],
                                   [v[self.text_field] for v in self.val_rows])
        for row, s in zip(rows, scores):
            row["m3"] = float(s)
        restore_rng(saved)
        return rows

    def shared_round0(self) -> None:
        """Round 0 = the initial LoRA (base model): generated once under runs/_shared_round0, copied to both runs."""
        from algorithms import NonRetryableError
        p = self.policy
        sdir = C.path(self.cfg, "runs", "_shared_round0")
        shared = sdir / "val" / "round_000"
        with C.dir_lock(sdir / ".lock", wait_s=float(self.tc["round0_wait_s"]), log=self.log):
            rec = C.read_json(shared / "COMPLETE.json")
            if rec is None:
                first = self.val_rows[0]
                ze = p.zero_effect_check(first["gen_prompt"], C.seed_for("expr4_val", first["sample_id"]))
                tol = float(self.cfg["smoke"]["zero_effect_tol"])
                if not ze["lora_B_all_zero"] or ze["velocity_rel_diff"] > tol:   # waveform diff: recorded only
                    raise NonRetryableError(f"initial LoRA is not effect-free: {ze}")
                rows = self._val_generate(shared, 0, p.reference_state)
                C.write_csv(shared / "val_m3.csv", rows, VAL_FIELDS)
                rec = {"lora_init_sha256": p.lora_sha256(p.reference_state), "fingerprint": self.fp, "zero_effect": ze,
                       "ids": [v["sample_id"] for v in self.val_rows], "prompts_sha256": self._val_prompts_sha(),
                       "data_lock_sha256": self.lock_sha, "gpu": p.gpu_name(), "generated_by": self.method,
                       "sha256": {x["sample_id"]: x["wav_sha256"] for x in rows}}
                C.write_json(shared / "COMPLETE.json", rec)
                self.log(f"round-0 validation generated ({len(rows)} clips), zero-effect check {ze}")
        bad = [k for k, ok in (("LoRA init", rec["lora_init_sha256"] == p.lora_sha256(p.reference_state)),
                               ("config", rec["fingerprint"] == self.fp),
                               ("val ids", rec["ids"] == [v["sample_id"] for v in self.val_rows]),
                               ("val prompts", rec.get("prompts_sha256") == self._val_prompts_sha()),
                               ("data lock", rec.get("data_lock_sha256") == self.lock_sha)) if not ok]
        if bad:
            raise NonRetryableError(f"shared round-0 validation does not match this run: {bad}")
        self._copy_round0(shared, rec)

    def _copy_round0(self, shared: Path, rec: dict, **extra) -> None:
        """Copy the shared round-0 clips (sha256-checked) into this run's val/round_000 (read-only on `shared`)."""
        out = self.val_dir(0)
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for x in C.read_csv(shared / "val_m3.csv"):
            dst = out / f"{x['sample_id']}.wav"
            shutil.copyfile(C.root(self.cfg) / x["wav_path"], dst)
            if C.sha256_file(dst) != x["wav_sha256"]:
                raise RuntimeError(f"copy of the shared round-0 clip {x['sample_id']} differs")
            rows.append(dict(x, wav_path=C.rel(self.cfg, dst), shared_from=C.rel(self.cfg, shared)))
        C.write_csv(out / "val_m3.csv", rows, VAL_FIELDS)
        C.write_json(out / "COMPLETE.json", dict(rec, copied_from=C.rel(self.cfg, shared), **extra))

    def _val_prompts_sha(self) -> str:
        return C.sha256_text("\n".join(f"{v['sample_id']}\t{v['gen_prompt']}\t{v[self.text_field]}" for v in self.val_rows))

    def validate(self, r: int, state: dict) -> None:
        if r == 0:
            self.shared_round0()
        else:
            out = self.val_dir(r)
            rows = self._val_generate(out, r, state)
            C.write_csv(out / "val_m3.csv", rows, VAL_FIELDS)
            C.write_json(out / "COMPLETE.json", {"round": r, "n": len(rows), "lora_sha256": self.policy.lora_sha256(state),
                                                 "mean_m3": float(np.mean([x["m3"] for x in rows]))})
            self.log(f"{self.method}: validation round {r}: mean M3 {np.mean([x['m3'] for x in rows]):.4f}")
        allrows = []
        for d in sorted((self.dir / "val").glob("round_*")):
            if (d / "COMPLETE.json").is_file():
                allrows += C.read_csv(d / "val_m3.csv")
        C.write_csv(self.dir / "val_m3.csv", allrows, VAL_FIELDS)

    def _pending_validation(self) -> None:
        for r in self.ckpt_rounds:
            if r <= self.counters["round"] and not (self.val_dir(r) / "COMPLETE.json").is_file():
                if r == self.counters["round"]:
                    state = self.policy.capture()
                else:
                    state = torch.load(self.dir / "checkpoints" / ckpt_name(r) / "state.pt", map_location="cpu",
                                       weights_only=False)["lora"]
                self.validate(r, state)

    # ---------------------------------------------------------------- loop
    def fit(self, until: int | None = None, monitor=None) -> dict:
        from algorithms import NonRetryableError
        until = self.rounds if until is None else min(until, self.rounds)
        every = int(self.tc["latest_every"])
        while self.counters["round"] < until and not self.budget_exhausted():
            r = self.counters["round"] + 1
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            row = self.run_round(r)
            res = {"round": r, "seconds": row["seconds"], **C.torch_peaks(), "rss_gb": C.rss_gb(tree=False),
                   "disk_free_gb": C.disk_free_gb(self.dir)}
            lap = monitor.lap() if monitor else {"rss_gb": C.rss_gb(), "gpu_used_gb": None}
            res["rss_tree_gb"], res["gpu_used_gb"] = lap.get("rss_gb"), lap.get("gpu_used_gb")
            row.update({k: res[k] for k in ("peak_vram_gb", "peak_vram_reserved_gb", "rss_gb", "rss_tree_gb", "gpu_used_gb")})
            C.append_csv(self.dir / "training_log.csv", row, self.LOG_FIELDS)
            C.append_csv(self.dir / "resources.csv", res, RES_FIELDS)
            self.log(f"{self.method} round {r}/{self.rounds}: R {row['reward_mean']:.4f} +- {row['reward_std']:.4f} "
                     f"loss {row['loss']:.4g} |g| {row['grad_norm']:.3g} {row['seconds']:.1f}s "
                     f"vram {row['peak_vram_gb'] or 0:.2f} GB rss {row['rss_tree_gb'] or 0:.2f} GB")
            if r in self.ckpt_rounds:
                hashes = self.policy.frozen_hashes()            # before the checkpoint: a bad state is never saved
                ref = C.read_json(self.dir / "frozen_hashes.json")
                if ref and hashes != ref["hashes"]:
                    raise NonRetryableError(f"frozen weights changed by round {r}: {hashes} vs {ref['hashes']}")
                self.save_checkpoint(ckpt_name(r))
                self.validate(r, self.policy.capture())
            if every and r % every == 0:
                self.save_checkpoint("latest")
        return self.counters

    def summary(self) -> dict:
        cks = self.checkpoints()
        last = max(cks, key=lambda k: (cks[k]["round"], k != "latest")) if cks else None
        return {"method": self.method, "arm": self.tc["methods"][self.method]["arm"], "lr": self.lr,
                "rounds_done": self.counters["round"], "rounds_target": self.rounds,
                "rollouts": self.counters["round"], "generated_samples": self.counters["generated"],
                "optimizer_steps": self.counters["optimizer_steps"], "backward_calls": self.counters["backward_calls"],
                "skipped": self.counters["skipped"], "gen_retries": self.counters["gen_retries"],
                "ddpo_parity": dict(self.parity, **self.tc["ddpo"]["parity"]) if self.method == "ddpo" else None,
                "last_valid_checkpoint": f"runs/{self.method}/checkpoints/{last}" if last else None,
                "checkpoints": {k: v["state_sha256"] for k, v in cks.items()},
                "val_rounds_complete": sorted(int(d.name[6:]) for d in (self.dir / "val").glob("round_*")
                                              if (d / "COMPLETE.json").is_file()) if (self.dir / "val").is_dir() else [],
                "trainable_params": sum(x.numel() for x in self.policy.lora_params),
                "warnings": self.guards["warnings"][-5:], "fingerprint": self.fp,
                "train_seconds": self.counters["elapsed"] + time.time() - self.t_start}


# ---------------------------------------------------------------------------------------------------- stage: train
def train(cfg: dict, method: str, *, mock_rm: bool = False, force_retry: bool = False, policy=None, reward=None,
          until: int | None = None, log=None, trainer_cls=None) -> dict:
    """Formal training of one method (resumable, idempotent). Writes runs/<method>/STATUS.json.
    Only one job per run folder (heartbeat lock runs/<method>/.run.lock; a dead holder's lock expires).
    Extension hook (default off): ext/train_variant passes its Trainer subclass and cfg["_run_dir"] / cfg["_ext"]."""
    smoke = bool(cfg.get("_smoke"))
    rd = run_dir_for(cfg, method)
    rd.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(rd / "train.log")
    if mock_rm and not smoke and not cfg.get("_ext"):
        raise SystemExit("--mock-rm is for smoke / plumbing trees only, never for runs/ of the formal experiment")
    st = C.read_json(rd / "STATUS.json", {})
    target = int(cfg["smoke"]["rounds"] if smoke else cfg["train"]["rounds"])
    if st.get("state") == "PASS" and st.get("fingerprint") == C.train_fingerprint(cfg) and \
            st.get("rounds_done") == target and complete_checkpoint(rd / "checkpoints" / ckpt_name(target)):
        log(f"{method}: already complete (PASS, round {target}); nothing to do")
        return st
    if st.get("state") == "FAIL" and st.get("force_required") and not force_retry:
        raise SystemExit(f"{method}: previous FAIL needs diagnosis ({st.get('error')}); then rerun with "
                         "--force-retry (the FAIL record is kept in status_history/)")
    with C.dir_lock(rd / ".run.lock", wait_s=420, poll_s=15, log=log):
        return _train_locked(cfg, method, rd, log, smoke, target, mock_rm, policy, reward, until,
                             trainer_cls or Trainer)


def _check_resolved(cfg: dict, path: Path, log) -> None:
    """A run folder belongs to one TRAIN config (train fingerprint in the header of resolved_config.yaml). Edits of
    other sections (eval, data, smoke, ...) do not affect training: the old copy is archived and replaced."""
    import re
    from algorithms import NonRetryableError
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        m = re.search(r"train fingerprint = ([0-9a-f]{64})", text.splitlines()[0] if text else "")
        if not m or m.group(1) != C.train_fingerprint(cfg):
            raise NonRetryableError(f"{path.parent} belongs to a different resolved config (train fingerprint "
                                    f"{m.group(1)[:12] if m else '?'} != {C.train_fingerprint(cfg)[:12]}); use another "
                                    "root or move the run folder away")
        dst = path.parent / "status_history" / f"resolved_config_{time.strftime('%Y%m%dT%H%M%S')}.yaml"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst)
    C.save_resolved(cfg, path, refuse_if_different=False)


def _train_locked(cfg, method, rd, log, smoke, target, mock_rm, policy, reward, until, trainer_cls=None) -> dict:
    from algorithms import NonRetryableError
    C.archive_status(rd)
    C.write_status(rd, "RUNNING", "train", method=method, fingerprint=C.train_fingerprint(cfg))
    old_term = signal.signal(signal.SIGTERM, _sigterm) if hasattr(signal, "SIGTERM") else None
    monitor = C.ResourceMonitor().start()
    own_reward = reward is None
    tr = None
    try:
        if not smoke:
            try:
                lk = C.verify_lock(cfg)
            except FileNotFoundError:
                raise
            except Exception as e:  # noqa: BLE001
                raise NonRetryableError(f"data LOCK check failed: {e}") from e
            cfg = dict(cfg, _lock_sha256=lk["sha256"])
        _check_resolved(cfg, rd / "resolved_config.yaml", log)
        if policy is None:
            from algorithms.policy import build_policy
            policy = build_policy(cfg)
        if reward is None:
            import reward as R
            reward = R.build_reward(cfg, mock=mock_rm)
        tr = (trainer_cls or Trainer)(cfg, method, policy, reward, log=log, smoke=smoke)
        tr.start()
        tr.fit(until, monitor=monitor)
        peaks = monitor.stop()
        s = tr.summary()
        done = tr.is_complete(target)
        try:
            ident = policy.identity() if hasattr(policy, "identity") else None
        except Exception as e:  # noqa: BLE001 - a record, never a reason to fail a finished run
            ident = f"identity() failed: {type(e).__name__}: {e}"
        rec = C.write_status(rd, "PASS" if done else "RUNNING", "train", **s, peak_rss_tree_gb=peaks["rss_gb"],
                             peak_gpu_used_gb=peaks["gpu_used_gb"], gpu=policy.gpu_name(),
                             reward=reward.info() if hasattr(reward, "info") else None, policy=ident,
                             recovery=(cfg.get("_ext") or {}).get("recovery") or "python3 run.py --stage train --method " + method)
        log(f"{method}: {'PASS' if done else 'stopped'} at round {s['rounds_done']}")
        return rec
    except BaseException as e:
        peaks = monitor.stop()
        try:
            info = tr.summary() if tr else {}
        except Exception:  # noqa: BLE001
            info = {}
        fr = C.fail_record(e)
        C.write_status(rd, "FAIL", "train", method=method, **fr,
                       parity_events=list(getattr(e, "events", [])), peak_rss_tree_gb=peaks["rss_gb"],
                       peak_gpu_used_gb=peaks["gpu_used_gb"], **{k: v for k, v in info.items() if k != "method"},
                       recovery=((cfg.get("_ext") or {}).get("recovery") or "python3 run.py --stage train --method " + method)
                                + (" --force-retry (after diagnosis)" if fr["force_required"] else ""))
        log(f"{method}: FAIL {type(e).__name__}: {e}")
        raise
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
        if own_reward and reward is not None:
            reward.close()


# ---------------------------------------------------------------------------------------------------- smoke
def _smoke_rows(cfg: dict, split: str, n: int, log) -> tuple[list[dict], str]:
    """First n rows of a locked split (train: by order), or builtin generic prompts if the data are not locked."""
    p = C.path(cfg, "data", f"{split}.csv") if cfg.get("root") else None
    if p is not None and p.is_file() and (p.parent / "LOCK.json").is_file():
        C.verify_lock(cfg)
        rows = C.load_split(cfg, split)
        rows = C.train_sequence(rows) if split == "train" else rows
        rows = [dict(x) for x in rows[:n]]
        for i, x in enumerate(rows):
            x["order"] = i
        return rows, "locked data (first rows)"
    log(f"smoke: data not locked; using {n} builtin generic {split} prompts")
    return ([{"sample_id": f"smoke_{split}_{i:03d}", "split": split, "caption": BUILTIN_PROMPTS[i % len(BUILTIN_PROMPTS)],
              "gen_prompt": BUILTIN_PROMPTS[i % len(BUILTIN_PROMPTS)], "order": i, "aspect_list": "", "ytid": "",
              "start_s": "", "end_s": ""} for i in range(n)], "builtin prompts (data not locked)")


def _write_rows(p: Path, rows: list[dict]) -> None:
    fields = list(rows[0].keys())
    C.write_csv(p, rows, fields)


def smoke(cfg: dict, part: str, mock_rm: bool = False, policy=None, reward=None) -> dict:
    if part == "train":
        return smoke_train(cfg, mock_rm=mock_rm, policy=policy, reward=reward)
    if part == "gen":
        import inference
        return inference.smoke_gen(cfg, mock_rm=mock_rm, policy=policy, reward=reward)
    raise ValueError("--part must be gen or train")


def _state_equal(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and \
            a.shape == b.shape and torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_state_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_state_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    return a == b


def _lora_dist(a: dict, b: dict) -> float:
    return float(sum((a[k].double() - b[k].double()).square().sum() for k in a) ** 0.5)


def smoke_train(cfg: dict, mock_rm: bool = False, policy=None, reward=None) -> dict:
    """5070 Ti smoke: both trainers for smoke.rounds rounds, resume test, frozen weights, LoRA change, peaks.
    Isolated under $EXPR4_ROOT/smoke/train (a fresh mini root every time)."""
    sroot = C.path(cfg, "smoke", "train")
    log = C.Log(sroot / "smoke_train.log")
    for d in ("runs", "data"):
        shutil.rmtree(sroot / d, ignore_errors=True)
    sc = cfg["smoke"]
    scfg = C.with_root(cfg, sroot, _smoke=True)
    C.archive_status(sroot)
    C.write_status(sroot, "RUNNING", "smoke_train")
    checks, report = {}, {"label": "SMOKE - not a result", "part": "train", "mock_rm": mock_rm}
    monitor = C.ResourceMonitor(every=0.5, gpu_every=5).start()
    own = reward is None
    try:
        rows, src = _smoke_rows(cfg, "train", int(sc["rounds"]), log)
        vrows, _ = _smoke_rows(cfg, "val", int(sc["val_prompts"]), log)
        _write_rows(sroot / "data" / "train.csv", rows)
        _write_rows(sroot / "data" / "val.csv", vrows)
        report["prompt_source"] = src
        t0 = time.time()
        if policy is None:
            from algorithms.policy import build_policy
            policy = build_policy(cfg)
        report["load_policy"] = {"seconds": time.time() - t0, "rss_tree_gb": C.rss_gb(), **C.torch_peaks(reset=False)}
        t0 = time.time()
        if reward is None:
            import reward as R
            reward = R.build_reward(cfg, mock=mock_rm)
        report["load_reward"] = {"seconds": time.time() - t0, "rss_tree_gb": C.rss_gb(), "gpu_used_gb": C.nvidia_used_gb()}
        report["reward_info"] = reward.info()
        report["policy_identity"] = policy.identity() if hasattr(policy, "identity") else None   # exercised before
        C.write_json(sroot / "identity_probe.json", report["policy_identity"])                   # the formal PASS
        frozen0 = policy.frozen_hashes()
        probe = _probe_audio(cfg)
        m3_before = reward.score(probe, cfg["sample_rate"], [rows[0]["gen_prompt"]] * len(probe)).tolist()
        checks["m3_probe_finite"] = bool(np.isfinite(m3_before).all())
        report["methods"] = {}
        for method in C.METHODS:
            report["methods"][method] = _smoke_method(scfg, method, policy, reward, sc, log, monitor)
            checks.update({f"{method}_{k}": v for k, v in report["methods"][method]["checks"].items()})
        frozen1 = policy.frozen_hashes()
        checks["frozen_acestep_unchanged"] = frozen0 == frozen1 and frozen1["non_lora_requires_grad"] == 0
        m3_after = reward.score(probe, cfg["sample_rate"], [rows[0]["gen_prompt"]] * len(probe)).tolist()
        checks["m3_frozen_probe_identical"] = m3_before == m3_after
        report["m3_probe"] = {"before": m3_before, "after": m3_after, "note": "same probe clips before and after training"}
        report["frozen_hashes"] = {"before": frozen0, "after": frozen1}
        peaks = monitor.stop()
        report["resources"] = _resource_summary(cfg, report, peaks, scfg)
        ok = all(checks.values())
        report["checks"] = checks
        C.write_json(sroot / "SMOKE_REPORT.json", report)
        return C.write_status(sroot, "PASS" if ok else "FAIL", "smoke_train", checks=checks,
                              failed=[k for k, v in checks.items() if not v], resources=report["resources"],
                              report="smoke/train/SMOKE_REPORT.json", mock_rm=mock_rm)
    except BaseException as e:
        peaks = monitor.stop()
        report["checks"] = checks
        report["error"] = C.fail_record(e)
        C.write_json(sroot / "SMOKE_REPORT.json", report)
        C.write_status(sroot, "FAIL", "smoke_train", checks=checks, **C.fail_record(e), peak_rss_tree_gb=peaks["rss_gb"])
        raise
    finally:
        if own and reward is not None:
            reward.close()


def _probe_audio(cfg: dict) -> torch.Tensor:
    """Two fixed probe clips (seeded noise + a chord), for the M3 before/after identity check."""
    n, sr = int(cfg["duration_s"] * cfg["sample_rate"]), cfg["sample_rate"]
    g = torch.Generator().manual_seed(1234)
    t = torch.arange(n) / sr
    chord = sum(0.1 * torch.sin(2 * math.pi * f * t) for f in (220.0, 277.18, 329.63))
    return torch.stack([0.05 * torch.randn(2, n, generator=g), torch.stack([chord, chord])]).float()


def _smoke_method(scfg, method, policy, reward, sc, log, monitor) -> dict:
    out, checks = {}, {}
    policy.assign(policy.reference_state)                       # fresh init for each method (formal runs do the same)
    policy.old_state = {k: v.clone() for k, v in policy.reference_state.items()}
    t1 = Trainer(scfg, method, policy, reward, log=log, smoke=True)
    t1.start()
    tstart = time.time()
    t1.fit(monitor=monitor)
    out["seconds_per_round"] = (time.time() - tstart) / t1.rounds
    rows1 = C.read_csv(t1.dir / "training_log.csv")
    gn = [float(x["grad_norm"]) for x in rows1]
    checks["grad_finite_nonzero"] = all(math.isfinite(g) and g > 0 for g in gn)
    rw = [float(x[f"raw_reward_{k}"]) for x in rows1 for k in range(4)]
    checks["rewards_finite"] = all(math.isfinite(x) for x in rw)
    checks["one_step_per_round"] = [int(x["optimizer_steps"]) for x in rows1] == [1] * t1.rounds
    ck = {k: torch.load(t1.dir / "checkpoints" / k / "state.pt", map_location="cpu", weights_only=False)
          for k in (ckpt_name(0), ckpt_name(int(sc["resume_from"])), ckpt_name(t1.rounds))}
    l0, lr_, lend = (ck[ckpt_name(0)]["lora"], ck[ckpt_name(int(sc["resume_from"]))]["lora"], ck[ckpt_name(t1.rounds)]["lora"])
    out["lora_change_l2"] = _lora_dist(l0, lend)
    out["lora_change_max_abs"] = max(float((lend[k] - l0[k]).abs().max()) for k in l0)
    checks["lora_changed"] = out["lora_change_l2"] > 0 and out["lora_change_max_abs"] > 0
    checks["val_rounds_complete"] = all((t1.val_dir(r) / "COMPLETE.json").is_file() for r in t1.ckpt_rounds)
    audio_ok = all(abs(float(x["duration_s"]) - scfg["duration_s"]) < 1e-9 for x in C.read_csv(t1.dir / "val_m3.csv"))
    checks["val_audio_10s"] = audio_ok
    # ---- resume test: restore the mid-run checkpoint into a perturbed policy, compare the STATE, re-run one round
    r0 = int(sc["resume_from"])
    saved = ck[ckpt_name(r0)]
    g = torch.Generator().manual_seed(99)
    policy.assign({k: torch.randn(v.shape, generator=g) for k, v in policy.capture().items()})
    policy.old_state = {k: torch.randn(v.shape, generator=g) for k, v in policy.old_state.items()}
    t2 = Trainer(scfg, method, policy, reward, log=log, smoke=True)
    t2.start(resume_from=r0)
    now = t2.state_dict()
    same = {k: _state_equal(now[k], saved[k]) for k in ("lora", "old_lora", "optimizer", "scheduler", "rng", "cursor",
                                                          "guards", "parity", "fingerprint", "code_sha256")}
    same["counters"] = {k: v for k, v in now["counters"].items() if k != "elapsed"} == \
        {k: v for k, v in saved["counters"].items() if k != "elapsed"}
    out["resume_state_equal"] = same
    checks["resume_restores_state"] = all(same.values())
    t2.fit(monitor=monitor)
    rows2 = C.read_csv(t2.dir / "training_log.csv")
    a, b = rows1[r0], rows2[r0]                                  # the re-run round r0 + 1
    checks["resume_same_prompt_seeds"] = (a["prompt_sample_id"], a["seeds"]) == (b["prompt_sample_id"], b["seeds"])
    dr = max(abs(float(a[f"raw_reward_{k}"]) - float(b[f"raw_reward_{k}"])) for k in range(4))
    out["resume_rerun_reward_max_abs_diff"] = dr
    checks["resume_rerun_rewards_match"] = dr <= float(sc["resume_reward_tol"])
    out["resume_rerun_grad_norm_rel_diff"] = abs(float(a["grad_norm"]) - float(b["grad_norm"])) / max(float(a["grad_norm"]), 1e-12)
    lend2 = torch.load(t2.dir / "checkpoints" / ckpt_name(t2.rounds) / "state.pt", map_location="cpu",
                       weights_only=False)["lora"]
    out["resume_rerun_param_dist"] = _lora_dist(lend, lend2)
    out["last_update_size"] = _lora_dist(lr_, lend)
    out["note"] = ("resume is judged on the restored state (bitwise) and the re-run rollout (forward determinism); "
                   "the re-run update is reported only: GPU backward passes are not bitwise deterministic")
    out["checks"] = checks
    out["counters"] = t2.summary()
    log(f"smoke {method}: {checks}")
    return out


def _resource_summary(cfg: dict, report: dict, peaks: dict, scfg: dict) -> dict:
    """Measured peaks -> Slurm requests for the formal jobs (memory = margin * peak RSS of trainer + M3 server + 4 GB)."""
    sc = cfg["smoke"]
    vram, spr = [], {}
    for m, r in report.get("methods", {}).items():
        spr[m] = r.get("seconds_per_round")
        rows = C.read_csv(C.run_dir(scfg, m) / "training_log.csv")
        vram += [float(x["peak_vram_reserved_gb"]) for x in rows if x.get("peak_vram_reserved_gb")]
    rss = peaks.get("rss_gb") or 0.0
    n_val, R = int(cfg["train"]["val_prompts"]), int(cfg["train"]["rounds"])
    return {"peak_rss_tree_gb": rss, "peak_gpu_used_gb_nvidia_smi": peaks.get("gpu_used_gb"),
            "peak_trainer_vram_reserved_gb": max(vram) if vram else None, "seconds_per_round": spr,
            "eta_hours_200_rounds": {m: (s * R) / 3600 for m, s in spr.items() if s},
            "slurm_mem_gb_recommended": int(math.ceil(float(sc["mem_margin"]) * rss + 4)),
            "note": f"ETA excludes validation ({n_val} clips x 4 checkpoints + round 0) and model loading"}
