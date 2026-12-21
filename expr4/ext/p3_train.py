"""Expr4 Phase 3 training arms R0 / R1 / R2 (PHASE3_SPEC_TEAMMATE.md §7-§10, PHASE3_PREREG.md incl. Amendment A1).
Handler `p3_train` of ext/run_ext.py; one controller item per (arm, stage). NOT a result by itself.

Recipe (identical for the three arms; only the scalar reward differs, ext/p3_math.py):
  ACE-Step 1.5 Base, DiffusionNFT beta 1, AdamW LR 4e-5 (betas .9/.999, wd .01, grad-clip 1, constant), c_ref 1 on the
  velocity-MSE reference loss, LoRA r8 / alpha 8 on q/k/v/o (init seed 42), bf16 autocast + fp32 LoRA master, TF32 off,
  50 steps, shift 1, CFG 1, 10 s, 4 training timesteps per clip, 50 optimizer updates of 4 prompts x 4 clips.
  Resolved through ext/train_variant.apply_overrides (P3_OVERRIDES) + checkpoint rounds 0/5/10/20/25/30/40/50 + the arm /
  calibration record in train.ext.p3 (all part of the training fingerprint).
Per update (ExtTrainer._run_batch_round, ported multi-prompt path): prompts 4(r-1) .. 4r-1 of the formal train order
  (each of the 200 train prompts exactly once in 50 updates, the same schedule for every arm), 4 clips each from the
  old (rollout) policy with seeds seed_for("expr4_train", r, b, k), scored by M3 + Audiobox, calibrated per clip into
  the arm reward, advantages A = (R - mu_p) / max(sigma_batch, 1e-6), the unchanged NFT map, the formal nft_update over
  16 x 4 terms (loss / 64 per backward), ONE clip_grad_norm_, ONE AdamW step, ONE old-policy update, ONE EMA update
  (0.99, constant, never the rollout policy). An all-zero advantage batch is skipped and logged.
Staging (prereg §5): S1 = updates 1-5, S2 = resume to 25, S3 = resume to 50, one run folder per arm
  ($EXPR4_ROOT/ext/P3_<arm>_run/run), resumed from the latest checkpoint (raw LoRA, old policy, AdamW, EMA, RNG,
  counters); a later stage refuses to start from scratch.
Stop rules (prereg §5, A1.3, A1.5): nonfinite loss / gradient / reward / advantage; > 2 of 16 silent rollout clips in
  3 consecutive updates; bookkeeping mismatch; |A| > sqrt(12) (impossible = implementation error); R0 invariance
  violation; severe validation collapse of any in-chain validated weight set. A stop writes P3_STOP.json in the run
  folder (no later stage of that arm starts).
Logged per update (training_log.csv, p3_* columns): every raw and calibrated component per clip and their means, the
  arm reward, batch reward std, advantage std / E[A^2] / max |A|, mapped NFT weights, NFT loss, reference MSE, c_ref x
  reference MSE, NFT policy loss, pre-clip gradient norm, the actual AdamW update norm ||theta_t - theta_{t-1}|| and the
  cumulative drifts ||theta_t - theta_0|| / ||theta_EMA,t - theta_0|| (fp32), R0 invariance (raw M3 vs z_M3:
  max |dA|, max |dr|), separate counters (rollouts, backward calls, sample-timestep terms, optimizer steps, EMA
  updates), wall time, peak VRAM.
Checkpoints 5/10/20/25/30/40/50 (A1.1): lora_raw.pt + lora_ema.pt + WEIGHTS.json (sha256, sum ||s B A||_F of raw / EMA
  and their ratio, drifts) + the full resumable state.pt; a gradient decomposition (A1.4) on one fixed microbatch
  (||g_NFT||, ||g_ref|| (c_ref-weighted), cos) with autograd.grad (gradient buffers untouched) and every RNG state
  saved / restored (tests/test_phase3_train.py: the trajectory is bit-identical with and without it).
Validation (prereg §6): 20 VAL prompts, seeds seed_for("expr4_val", id) (paired with Base), at round 0 (Base) and
  10/20/25/30/40/50 with the EMA weights, plus raw at 25 / 50: M3, CE, PQ, AB_z, R1, R2, CLAP, KL-PaSST, FAD
  (descriptive), centroid / rolloff, unified fixed-bank drift; paired deltas vs Base; §7 selection at round 50.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import train as T
from ext import p3_math as M
from ext import result
from ext import train_variant as TV

HERE = Path(__file__).resolve().parent
P3_CODE = ("p3_math.py", "p3_reward.py", "p3_metrics.py", "p3_train.py", "num_refdev_unified.py")
P3_OVERRIDES = {"learning_rate": 4e-5, "nft.reference_coefficient": 1.0, "prompts_per_round": 4, "group_size": 4,
                "train_timesteps_per_sample": 4, "rounds": 50, "advantage": "batch_std", "batch_std_mode": "raw",
                "batch_std_floor": M.FLOOR, "ema": {"decay": 0.99, "use_for_eval": True, "warmup": False},
                "zero_signal": "skip"}
CHECKPOINT_ROUNDS = [0, *M.SAVE_ROUNDS]
GDIAG_KEY, GDIAG_NOISE = "expr4_p3_gdiag", "expr4_p3_gdiag_noise"
GDIAG_CLIPS, GDIAG_TIMESTEPS = 4, 4
KEYS = {"id", "type", "question", "arm", "stage", "seed", "calibration", "calibration_sha256", "val_refs", "run_name",
        "minutes_estimate", "controller", "expected", "notes"}
LIST_KEYS = ("m3", "ce", "pq", "z_m3", "z_ce", "z_pq", "ab_raw", "z_ab", "R0", "R1", "R2")
P3_FIELDS = (["p3_arm", "p3_prompts", "p3_R_mean", "p3_reward_std_batch"]
             + [f"p3_{k}_mean" for k in LIST_KEYS] + [f"p3_{k}" for k in LIST_KEYS]
             + ["p3_adv_std", "p3_adv_e_a2", "p3_adv_max_abs", "p3_adv_clip_binds", "p3_weights_r",
                "p3_nft_loss", "p3_ref_mse", "p3_weighted_ref_loss", "p3_nft_policy_loss", "p3_grad_norm_preclip",
                "p3_update_norm", "p3_drift_raw", "p3_drift_ema",
                "p3_inv_max_abs_dA", "p3_inv_max_abs_dr", "p3_inv_applicable", "p3_inv_pass",
                "p3_rollouts", "p3_terms", "p3_rollouts_cum", "p3_terms_cum", "p3_backward_cum", "p3_opt_steps_cum",
                "p3_ema_updates_cum", "p3_silent_rollouts", "p3_silent_streak"])
CKPT_FIELDS = ["round", "lora_raw_sha256", "lora_ema_sha256", "delta_w_raw", "delta_w_ema", "ema_raw_dw_ratio",
               "drift_raw", "drift_ema", "gd_norm_nft", "gd_norm_ref", "gd_cos", "gd_ratio_ref_nft", "gd_norm_total",
               "gd_terms", "gd_batch_sha256"]


def run_name(arm: str, seed: int = 42) -> str:
    """Run folder of one arm; seed 42 keeps the original name (A4: s43 / s44 replications get their own folder)."""
    return f"P3_{arm}_run" if int(seed) == 42 else f"P3_{arm}_s{int(seed)}_run"


# ---------------------------------------------------------------------------------------------------- trainer
class P3Trainer(TV.ExtTrainer):
    """ExtTrainer (multi-prompt batch path) + the Phase 3 reward, logging, checkpoints, validation and stop rules."""

    def __init__(self, cfg: dict, method: str, policy, reward, log=print, smoke: bool = False):
        self.p3 = dict(cfg["train"]["ext"]["p3"])
        self.p3rt = dict(cfg.get("_p3") or {})
        self.arm = self.p3["arm"]
        self.cal_stats = self.p3["calibration"]["stats"]
        self.diag = bool(self.p3rt.get("diagnostics", True))
        if method != "diffusion_nft":
            raise ValueError("Phase 3 arms are DiffusionNFT")
        super().__init__(cfg, method, policy, reward, log=log, smoke=smoke)
        self.LOG_FIELDS = self.LOG_FIELDS + P3_FIELDS
        if self.P != M.P or self.G != M.G or int(self.tc["train_timesteps_per_sample"]) != M.T_PER_CLIP:
            raise ValueError("Phase 3 needs 4 prompts x 4 clips x 4 timesteps")
        if self.ema_cfg is None or self.adv_name != "batch_std":
            raise ValueError("Phase 3 needs advantage batch_std and the EMA")
        self.c_ref = float(self.tc["diffusion_nft"]["reference_coefficient"])
        self.lora_scale = float(self.tc["lora"]["alpha"]) / float(self.tc["lora"]["r"])
        self.p3c = {"rollouts": 0, "terms": 0, "ema_updates": 0, "silent_streak": 0}
        self._theta_prev = None
        self._comps = None
        self._banks = None
        self._base_eval = None
        self.silent_peak = float(self.tc["guards"]["silent_peak"])
        self.save_rounds = [0] + [int(x) for x in self.p3["save_rounds"]]
        self.val_rounds = [int(x) for x in self.p3["val_rounds"]]
        self.raw_val_rounds = [int(x) for x in self.p3["raw_val_rounds"]]

    # ---------------------------------------------------------------- code / state
    def _code_record(self) -> dict:
        rec = super()._code_record()
        for f in P3_CODE:
            p = HERE / f
            rec[C._code_name(p)] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if p.is_file() else None
        return rec

    def ext_state(self) -> dict:
        es = super().ext_state()
        es["p3"] = dict(self.p3c)
        return es

    def load_state_dict(self, sd: dict) -> None:
        from algorithms import NonRetryableError
        super().load_state_dict(sd)
        p3 = (sd.get("ext_state") or {}).get("p3")
        if not isinstance(p3, dict):
            raise NonRetryableError("resume refused: the checkpoint has no Phase 3 counters")
        self.p3c = dict(p3)

    def start(self, resume_from: int | None = None) -> int:
        from algorithms import NonRetryableError
        stop = C.read_json(self.dir / "P3_STOP.json")
        if stop:
            raise NonRetryableError(f"arm {self.arm} stopped earlier (P3_STOP.json: {stop.get('reason')}); no resume")
        return super().start(resume_from)

    def _stop(self, reason: str, **extra):
        from algorithms import NonRetryableError
        C.write_json(self.dir / "P3_STOP.json", {"arm": self.arm, "round": self.counters["round"], "reason": reason,
                                                  "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra})
        raise NonRetryableError(f"Phase 3 stop rule ({self.arm}, round {self.counters['round']}): {reason}")

    # ---------------------------------------------------------------- the update
    def _run_batch_round(self, r: int) -> dict:
        self._theta_prev = self.policy.capture() if self.diag else None
        return super()._run_batch_round(r)

    def _batch_rewards(self, r: int, rows: list[dict], ros: list[dict]) -> tuple[np.ndarray, dict]:
        parts = []
        for row, ro in zip(rows, ros):
            waves = torch.stack(ro["waves"])
            parts.append(self.reward.components(waves, ro["sr"], [row[self.text_field]] * len(ro["waves"])))
        comps = {k: np.concatenate([p[k] for p in parts]) for k in LIST_KEYS}
        for k, v in comps.items():
            if not np.isfinite(v).all():
                self._stop(f"nonfinite reward component {k}")
        self._comps = comps
        R = M.arm_reward(self.arm, comps)
        rlog = {"p3_arm": self.arm, "p3_prompts": [x["sample_id"] for x in rows], "p3_R_mean": float(R.mean()),
                **{f"p3_{k}_mean": float(comps[k].mean()) for k in LIST_KEYS},
                **{f"p3_{k}": [float(x) for x in comps[k]] for k in LIST_KEYS}}
        return R, rlog

    def _batch_extra(self, r: int, ctx: dict) -> dict:
        from algorithms.diffusion_nft import nft_weights
        m, adv, skip = ctx["m"], ctx["adv"], ctx["skip"]
        A = adv.double().numpy()
        st = M.advantage_stats(A)
        if not np.isfinite(A).all():
            self._stop("nonfinite advantage")
        if not st["adv_bound_ok"]:
            self._stop(f"|A| = {st['adv_max_abs']:.4f} > sqrt(12) (implementation error, MATH_CHECKS §5)")
        if not skip and not (math.isfinite(m["loss"]) and math.isfinite(m["grad_norm"])):
            self._stop("nonfinite loss or gradient norm")
        weights = nft_weights(adv, float(self.tc["advantage"]["clip"]))
        out = {"p3_reward_std_batch": float(np.std(ctx["rewards"], ddof=0)), "p3_adv_std": st["adv_std"],
               "p3_adv_e_a2": st["adv_e_a2"], "p3_adv_max_abs": st["adv_max_abs"],
               "p3_adv_clip_binds": int(st["adv_clip_binds"]), "p3_weights_r": [float(x) for x in weights],
               "p3_nft_loss": m["loss"], "p3_ref_mse": m["reference_deviation"],
               "p3_weighted_ref_loss": self.c_ref * m["reference_deviation"] if not skip else float("nan"),
               "p3_nft_policy_loss": m["nft_policy_loss"], "p3_grad_norm_preclip": m["grad_norm"]}
        # counters + bookkeeping (prereg §5.4)
        rows = ctx["rows"]
        n_roll = len(ctx["ro"]["waves"])
        terms = int(m["backward_calls"])
        ema_upd = 1 if (int(m["optimizer_steps"]) == 1 and self.ema_cfg is not None) else 0
        self.p3c["rollouts"] += n_roll
        self.p3c["terms"] += terms
        self.p3c["ema_updates"] += ema_upd
        bad = M.bookkeeping_problems(len(rows), len({x["sample_id"] for x in rows}), n_roll, terms,
                                     int(m["optimizer_steps"]), ema_upd, skip)
        if bad:
            self._stop(f"bookkeeping mismatch: {bad}")
        if self.p3c["ema_updates"] != self.ema_step or self.counters["optimizer_steps"] != self.ema_step:
            self._stop(f"EMA updates {self.p3c['ema_updates']} / EMA step {self.ema_step} / optimizer steps "
                       f"{self.counters['optimizer_steps']} differ")
        # silent rollouts (prereg §5.3)
        peaks = [float(w.abs().max()) for w in ctx["ro"]["waves"]]
        silent = sum(p < self.silent_peak for p in peaks)
        self.p3c["silent_streak"] = self.p3c["silent_streak"] + 1 if silent > M.SILENT_ROLLOUT["gt"] else 0
        out.update(p3_rollouts=n_roll, p3_terms=terms, p3_rollouts_cum=self.p3c["rollouts"],
                   p3_terms_cum=self.p3c["terms"], p3_backward_cum=self.counters["backward_calls"],
                   p3_opt_steps_cum=self.counters["optimizer_steps"], p3_ema_updates_cum=self.p3c["ema_updates"],
                   p3_silent_rollouts=silent, p3_silent_streak=self.p3c["silent_streak"])
        if self.p3c["silent_streak"] >= M.SILENT_ROLLOUT["streak"]:
            self._stop(f"> {M.SILENT_ROLLOUT['gt']} of 16 rollout clips silent in {self.p3c['silent_streak']} "
                       "consecutive updates")
        if self.diag:
            cur = self.policy.capture()
            theta0 = self.policy.reference_state
            out.update(p3_update_norm=M.l2_diff(cur, self._theta_prev), p3_drift_raw=M.l2_diff(cur, theta0),
                       p3_drift_ema=M.l2_diff(self.ema_state, theta0))
            inv = M.r0_invariance(self._comps["m3"].reshape(self.P, self.G), self.cal_stats,
                                  float(self.tc["advantage"]["clip"]))
            out.update({f"p3_{k}": (int(v) if isinstance(v, bool) else v) for k, v in inv.items()
                        if k in ("inv_max_abs_dA", "inv_max_abs_dr", "inv_applicable", "inv_pass")})
            if self.arm == "R0":
                # the R0 trainer advantages themselves must equal the raw-M3 advantages (A1.5)
                A_raw, _, _ = M.batch_advantages(self._comps["m3"].reshape(self.P, self.G))
                dA_tr = float((torch.as_tensor(A_raw.reshape(-1), dtype=torch.float32) - adv.float()).abs().max())
                out["p3_inv_max_abs_dA"] = max(out["p3_inv_max_abs_dA"], dA_tr)
                if inv["inv_applicable"] and (not inv["inv_pass"] or dA_tr > M.INVARIANCE_TOL["dA"]):
                    self._stop(f"R0 invariance violated: max|dA| {out['p3_inv_max_abs_dA']:.3g}, "
                               f"max|dr| {inv['inv_max_abs_dr']:.3g}")
        return out

    # ---------------------------------------------------------------- checkpoints (A1.1, A1.4)
    def save_checkpoint(self, name: str) -> dict:
        r = self.counters["round"]
        if name == T.ckpt_name(r) and r in self.save_rounds:
            d = self.dir / "checkpoints" / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "META.json").unlink(missing_ok=True)
            self._save_weights(d, r)
        return super().save_checkpoint(name)

    def _save_weights(self, d: Path, r: int) -> None:
        raw = self.policy.capture()
        ema = {k: v.clone() for k, v in self.ema_state.items()}
        rec = {"round": r, "arm": self.arm, "ema_step": self.ema_step, "ema_decay": self.ema_cfg["decay"],
               "lora_scale": self.lora_scale}
        for tag, st in (("raw", raw), ("ema", ema)):
            tmp = d / f"lora_{tag}.pt.tmp"
            torch.save(st, tmp)
            tmp.replace(d / f"lora_{tag}.pt")
            rec[f"lora_{tag}_sha256"] = C.sha256_file(d / f"lora_{tag}.pt")
            rec[f"lora_{tag}_state_sha256"] = self.policy.lora_sha256(st)
        row = {"round": r, "lora_raw_sha256": rec["lora_raw_sha256"], "lora_ema_sha256": rec["lora_ema_sha256"]}
        if self.diag:
            theta0 = self.policy.reference_state
            dwr, dwe = M.delta_w_fro(raw, self.lora_scale), M.delta_w_fro(ema, self.lora_scale)
            row.update(delta_w_raw=dwr["delta_w_fro"], delta_w_ema=dwe["delta_w_fro"],
                       ema_raw_dw_ratio=(dwe["delta_w_fro"] / dwr["delta_w_fro"]) if dwr["delta_w_fro"] > 0 else None,
                       drift_raw=M.l2_diff(raw, theta0), drift_ema=M.l2_diff(ema, theta0))
            row.update(self.gradient_decomposition())
        rec.update({k: v for k, v in row.items() if k != "round"})
        C.write_json(d / "WEIGHTS.json", rec)
        prev = [x for x in (C.read_csv(self.dir / "p3_checkpoints.csv") if (self.dir / "p3_checkpoints.csv").is_file()
                            else []) if int(x["round"]) != r]
        C.write_csv(self.dir / "p3_checkpoints.csv", prev + [row], CKPT_FIELDS)

    # ---------------------------------------------------------------- fixed banks
    def banks(self) -> dict:
        """Drift bank (num_refdev_unified form) + gradient-decomposition microbatch, created once per run from the
        reference adapter (RNG saved / restored) and stored in the run folder; reloaded on resume."""
        if self._banks is not None:
            return self._banks
        from ext import p3_metrics as PM
        dpath, gpath = self.dir / "p3_drift_bank.pt", self.dir / "p3_gdiag_batch.pt"
        if dpath.is_file():
            drift = PM.DriftBank.load(dpath, self.policy.device)
        else:
            drift = PM.DriftBank.create(self.cfg, self.policy, list(self.pool_rows), self.log)
            drift.save(dpath)
        if gpath.is_file():
            gd = torch.load(gpath, map_location="cpu", weights_only=False)
        else:
            gd = self._make_gdiag_batch()
            tmp = gpath.with_name(gpath.name + ".tmp")
            torch.save(gd, tmp)
            tmp.replace(gpath)
        gd["cond"] = {k: (v.to(self.policy.device) if hasattr(v, "to") else v) for k, v in gd["cond"].items()}
        self._banks = {"drift": drift, "gdiag": gd, "gdiag_sha256": C.sha256_file(gpath),
                       "drift_sha256": C.sha256_file(dpath)}
        return self._banks

    def _make_gdiag_batch(self) -> dict:
        """One fixed microbatch: the first train prompt (sorted ids), GDIAG_CLIPS clean latents from the reference
        adapter (seeds seed_for(GDIAG_KEY, id, k)), scored with this arm's calibrated reward -> one P = 1 batch_std
        group -> fixed NFT weights; GDIAG_TIMESTEPS grid indices; noise seeds seed_for(GDIAG_NOISE, id, k, j)."""
        from ext import num_refdev_unified as U
        row = sorted(self.pool_rows, key=lambda x: x["sample_id"])[0]
        sid = row["sample_id"]
        saved_rng, saved_old = T.rng_state(), self.policy.old_state
        try:
            self.policy.old_state = {k: v.clone() for k, v in self.policy.reference_state.items()}
            x0s, waves, cond, sr = [], [], None, None
            for k in range(GDIAG_CLIPS):
                (clean, c, audios), _ = T.with_retries(
                    lambda: self.policy.sample(row["gen_prompt"], [C.seed_for(GDIAG_KEY, sid, k)], old=True),
                    int(self.tc["gen_retries"]), self.log, "p3 gdiag batch")
                T.check_audio(audios[0][0], audios[0][1], self.cfg)
                x0s.append(clean.detach().float().cpu())
                waves.append(audios[0][0].float())
                cond, sr = c, audios[0][1]
            comps = self.reward.components(torch.stack(waves), sr, [row[self.text_field]] * GDIAG_CLIPS)
            R = M.arm_reward(self.arm, comps)
            A, _, _ = M.batch_advantages(R.reshape(1, -1))
        finally:
            self.policy.old_state = saved_old
            T.restore_rng(saved_rng)
        idx = U.grid_indices(int(self.tc["acestep"]["steps"]), GDIAG_TIMESTEPS)
        return {"sample_id": sid, "x0": x0s, "cond": {k: (v.detach().cpu() if hasattr(v, "detach") else v)
                                                       for k, v in cond.items()},
                "advantages": [float(a) for a in A.reshape(-1)], "rewards": [float(x) for x in R],
                "timesteps": idx, "noise_seeds": [[C.seed_for(GDIAG_NOISE, sid, k, j) for j in idx]
                                                  for k in range(GDIAG_CLIPS)]}

    def gradient_decomposition(self) -> dict:
        """A1.4: ||g_NFT||, ||g_ref|| (c_ref x reference MSE) and cos on the fixed microbatch at the current weights
        (old policy = the current rollout policy). torch.autograd.grad only (no .grad buffer is read or written; they
        are saved and restored anyway) and every RNG state is restored: training is unchanged."""
        from algorithms.diffusion_nft import nft_weights
        from tnft.objective import nft_loss
        b = self.banks()["gdiag"]
        p = self.policy
        params = list(p.lora_params)
        saved_rng = T.rng_state()
        saved_grad = [None if q.grad is None else q.grad.detach().clone() for q in params]
        ncfg = self.tc["diffusion_nft"]
        clip = float(self.tc["advantage"]["clip"])
        w = nft_weights(b["advantages"], clip)
        g_nft = [torch.zeros_like(q, dtype=torch.float64) for q in params]
        g_ref = [torch.zeros_like(q, dtype=torch.float64) for q in params]
        n = sum(len(b["timesteps"]) for _ in b["x0"])
        try:
            dev = p.device
            for k, x0c in enumerate(b["x0"]):
                x0 = x0c.to(dev)
                for jj, j in enumerate(b["timesteps"]):
                    t = torch.tensor([p.ts[j]], device=dev)
                    g = torch.Generator(device=dev).manual_seed(int(b["noise_seeds"][k][jj]))
                    noise = torch.randn(x0.shape, generator=g, device=dev)
                    xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * noise
                    with torch.no_grad():
                        with p.use_state(p.old_state):
                            old = p.velocity(xt, t, b["cond"]).detach()
                        with p.use_state(p.reference_state):
                            ref = p.velocity(xt, t, b["cond"]).detach()
                    cur = p.velocity(xt, t, b["cond"])
                    l_pol, _ = nft_loss(cur, old, ref, x0, xt, t, w[k:k + 1].to(dev), beta=float(ncfg["beta"]),
                                        adv_clip=clip, reference_coefficient=0.0)
                    l_ref = self.c_ref * (cur - ref).square().mean()
                    gp = torch.autograd.grad(l_pol / n, params, retain_graph=True, allow_unused=True)
                    gr = torch.autograd.grad(l_ref / n, params, allow_unused=True)
                    for i in range(len(params)):
                        if gp[i] is not None:
                            g_nft[i] += gp[i].double()
                        if gr[i] is not None:
                            g_ref[i] += gr[i].double()
                    del cur, old, ref, l_pol, l_ref, gp, gr
        finally:
            for q, s in zip(params, saved_grad):
                q.grad = s
            T.restore_rng(saved_rng)
        fn = torch.cat([x.flatten() for x in g_nft])
        fr = torch.cat([x.flatten() for x in g_ref])
        nn_, nr = float(fn.norm()), float(fr.norm())
        cos = float(fn @ fr / (nn_ * nr)) if nn_ > 0 and nr > 0 else None
        return {"gd_norm_nft": nn_, "gd_norm_ref": nr, "gd_cos": cos, "gd_ratio_ref_nft": nr / nn_ if nn_ > 0 else None,
                "gd_norm_total": float((fn + fr).norm()), "gd_terms": n, "gd_batch_sha256": self.banks()["gdiag_sha256"]}

    # ---------------------------------------------------------------- validation (prereg §6)
    def make_evaluator(self):
        """CLAP / KL-PaSST / FAD / spectral backend (tests override this)."""
        from ext import p3_metrics as PM
        refs = PM.load_refs(Path(self.p3rt["val_refs"])) if self.p3rt.get("val_refs") else None
        return PM.FormalEvaluator(self.cfg, refs, self.log)

    def _prompts(self) -> dict:
        return {v["sample_id"]: {"caption": v["caption"], "gen_prompt": v["gen_prompt"],
                                 self.text_field: v[self.text_field]} for v in self.val_rows}

    def _load_waves(self, rows: list[dict]):
        from ext import score as S
        xs, sr = [], None
        for x in rows:
            w, sr = S.load_wave(C.root(self.cfg) / x["wav_path"])
            xs.append(torch.as_tensor(np.asarray(w, dtype=np.float32)))
        return torch.stack(xs), sr

    def _score(self, rows: list[dict], out: Path, model: str) -> dict:
        from ext import p3_metrics as PM
        if not hasattr(self, "_evaluator"):
            self._evaluator = self.make_evaluator()
        waves, sr = self._load_waves(rows)
        crow = [{"prompt_id": x["sample_id"], "seed": x["seed"], "path": x["wav_path"], "sha256": x["wav_sha256"]}
                for x in rows]
        return PM.score_clipset(self.cfg, self.reward, self._evaluator, crow, waves, sr, self._prompts(),
                                self.text_field, out, model, self.silent_peak)

    def _base(self) -> dict:
        if self._base_eval is None:
            out = self.val_dir(0) / "p3"
            if not (out / "summary_p3.json").is_file():
                rows = C.read_csv(self.val_dir(0) / "val_m3.csv")
                self._base_eval = self._score(rows, out, "base")
            else:
                per = C.read_csv(out / "per_clip_p3.csv")
                for x in per:
                    for k in list(x):
                        if k not in ("prompt_id", "path", "sha256"):
                            x[k] = float(x[k]) if x[k] not in ("", None) else None
                s = C.read_json(out / "summary_p3.json")
                self._base_eval = dict(s, per_clip=per)
        return self._base_eval

    def _round0(self) -> None:
        """Base val clips: the formal shared round 0 (read-only copy) when it was generated on this GPU model, else
        generated here with the initial LoRA (paired seeds either way)."""
        from algorithms import NonRetryableError
        shared = Path(self.rt.get("round0_dir") or C.path(self.cfg, "runs", "_shared_round0", "val", "round_000"))
        rec = C.read_json(shared / "COMPLETE.json")
        if rec is not None and rec.get("gpu") == self.policy.gpu_name():
            return self.shared_round0()
        p = self.policy
        out = self.val_dir(0)
        first = self.val_rows[0]
        ze = p.zero_effect_check(first["gen_prompt"], C.seed_for("expr4_val", first["sample_id"]))
        if not ze["lora_B_all_zero"] or ze["velocity_rel_diff"] > float(self.cfg["smoke"]["zero_effect_tol"]):
            raise NonRetryableError(f"initial LoRA is not effect-free: {ze}")
        rows = self._val_generate(out, 0, p.reference_state)
        C.write_csv(out / "val_m3.csv", rows, T.VAL_FIELDS)
        C.write_json(out / "COMPLETE.json", {"round": 0, "n": len(rows), "lora_sha256": p.lora_sha256(p.reference_state),
                                             "fingerprint": self.fp, "zero_effect": ze, "gpu": p.gpu_name(),
                                             "generated_by": "p3 (own Base round 0)",
                                             "shared_round0_gpu": (rec or {}).get("gpu"),
                                             "sha256": {x["sample_id"]: x["wav_sha256"] for x in rows}})

    def validate(self, r: int, state: dict) -> None:
        if r == 0:
            self._round0()
            base = self._base()
            rec = {"round": 0, "weights": {"base": {k: v for k, v in base.items() if k != "per_clip"}}}
            if self.diag:
                rec["drift_bank_sha256"] = self.banks()["drift_sha256"]
            C.write_json(self.val_dir(0) / "p3_val.json", rec)
        elif r in self.val_rounds:
            self._validate_round(r, state)
        else:
            out = self.val_dir(r)
            out.mkdir(parents=True, exist_ok=True)
            C.write_csv(out / "val_m3.csv", [], T.VAL_FIELDS)
            C.write_json(out / "COMPLETE.json", {"round": r, "n": 0, "save_only": True,
                                                 "note": "checkpoint without in-chain validation (prereg §6)"})
        allrows = []
        for d in sorted((self.dir / "val").glob("round_*")):
            if (d / "COMPLETE.json").is_file() and (d / "val_m3.csv").is_file():
                allrows += C.read_csv(d / "val_m3.csv")
        C.write_csv(self.dir / "val_m3.csv", allrows, T.VAL_FIELDS)

    def _validate_round(self, r: int, raw_state: dict) -> None:
        base = self._base()
        out = self.val_dir(r)
        sets = [("ema", {k: v.clone() for k, v in self.ema_state.items()})]
        if r in self.raw_val_rounds:
            sets.append(("raw", raw_state))
        rec, allrows, stops = {"round": r, "weights": {}}, [], []
        for tag, st in sets:
            rows = self._val_generate(out / tag, r, st)
            allrows += rows
            res = self._score(rows, out / tag / "p3", f"{self.arm}_{tag}_u{r}")
            deltas = self._paired(base, res)
            entry = {k: v for k, v in res.items() if k != "per_clip"}
            entry.update(deltas=deltas, lora_sha256=self.policy.lora_sha256(st))
            if self.diag:
                entry["drift"] = self.banks()["drift"].metrics(self.policy, st)
            why = M.collapse_reasons(deltas["clap"]["mean"], deltas["kl_passt"]["mean"], res["n_silent"], res["n"])
            entry["collapse"] = why
            if why:
                stops.append(f"{tag}: {why}")
            rec["weights"][tag] = entry
        C.write_csv(out / "val_m3.csv", allrows, T.VAL_FIELDS)
        C.write_json(out / "p3_val.json", rec)
        C.write_json(out / "COMPLETE.json", {"round": r, "n": len(allrows), "weights": [t for t, _ in sets],
                                             "mean_m3_ema": rec["weights"]["ema"]["means"]["m3"], "stop": stops})
        self._update_summary()
        self.log(f"P3 {self.arm} validation round {r}: " + "; ".join(
            f"{t} M3 {rec['weights'][t]['means']['m3']:.4f} dCLAP {rec['weights'][t]['deltas']['clap']['mean']}"
            for t, _ in sets))
        if stops:
            self._stop(f"severe validation collapse (prereg §5.5) at round {r}: {stops}")

    def _paired(self, base: dict, res: dict) -> dict:
        from ext import p3_metrics as PM
        return PM.paired_vs(base, res, n_boot=4000, seed=42)

    def _update_summary(self) -> None:
        """run_dir/p3_val_summary.json (every validated round) + the §7 selection over the EMA rounds so far."""
        summ = {}
        for d in sorted((self.dir / "val").glob("round_*")):
            j = C.read_json(d / "p3_val.json")
            if j and int(d.name[6:]) > 0:
                summ[int(d.name[6:])] = {t: {"means": e["means"], "fad": e["fad"], "n_silent": e["n_silent"],
                                             "dclap": e["deltas"]["clap"]["mean"], "dkl": e["deltas"]["kl_passt"]["mean"],
                                             "score": e["means"]["score_sel"], "drift": (e.get("drift") or {}).get("D_mean")}
                                         for t, e in j["weights"].items()}
        sel = M.select_checkpoint({r: v["ema"] for r, v in summ.items() if "ema" in v})
        last = max(self.val_rounds)
        C.write_json(self.dir / "p3_val_summary.json", {"arm": self.arm, "rounds": summ, "selection_so_far": sel,
                                                        "selection_final": sel if last in summ else None})


# ---------------------------------------------------------------------------------------------------- plan
def check_keys(exp: dict) -> None:
    bad = sorted(set(exp) - KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    if exp.get("arm") not in M.ARMS:
        raise ValueError(f"{exp.get('id')}: arm must be one of {M.ARMS}")
    if exp.get("stage") not in M.STAGES:
        raise ValueError(f"{exp.get('id')}: stage must be one of {sorted(M.STAGES)}")


def resolve_train(base: dict, arm: str, cal: dict, n_train: int | None = 200, seed: int = 42) -> dict:
    """The training config of one arm (identical for the three stages; the arm and the calibration enter the train
    fingerprint through train.ext.p3)."""
    ov = dict(P3_OVERRIDES) if int(seed) == 42 else dict(P3_OVERRIDES, seed=int(seed))   # A4: seed salts rollouts / timesteps / LoRA init
    tcfg = TV.apply_overrides(base, "diffusion_nft", ov, n_train=n_train)
    tc = tcfg["train"]
    tc["checkpoint_rounds"] = list(CHECKPOINT_ROUNDS)
    tc["ext"]["p3"] = {"arm": arm, "version": 1, "calibration": {"sha256": cal.get("_sha256"), "stats": {
        k: {"mean": float(cal["stats"][k]["mean"]), "std": float(cal["stats"][k]["std"])}
        for k in ("m3", "ce", "pq", "ab_raw")}, "n": cal.get("n")},
        "advantage": "A = (R - mu_p) / max(sigma_batch_pop, 1e-6); r = clamp(0.5 + clip(A, +-5) / 10, 0, 1)",
        "deviation_from_phase2": "denominator max(sigma, 1e-6) over all 16 rewards with per-prompt centring (Phase 2: "
                                 "group std + 1e-4 per prompt group)",
        "val_rounds": list(M.VAL_ROUNDS), "raw_val_rounds": list(M.RAW_VAL_ROUNDS), "save_rounds": list(M.SAVE_ROUNDS)}
    return tcfg


def expected_counts(until: int, steps_done: int | None = None) -> dict:
    s = until if steps_done is None else steps_done
    return {"rounds": until, "optimizer_steps": s, "backward_calls": s * M.TERMS_PER_UPDATE,
            "generated_samples": until * M.P * M.G, "rollouts": until * M.P * M.G,
            "checkpoints": [0] + [r for r in M.SAVE_ROUNDS if r <= until],
            "raw_ema_weights": [r for r in M.SAVE_ROUNDS if r <= until],
            "val_rounds": [0] + [r for r in M.SAVE_ROUNDS if r <= until]}


def plan(cfg: dict, exp: dict, out: Path, cal: dict | None = None) -> dict:
    from ext import p3_reward as PR
    check_keys(exp)
    flags = TV.run_flags(cfg, exp)
    if flags["limit_rounds"] is not None or flags["limit_prompts"] is not None:
        raise ValueError("Phase 3 arms do not accept --limit-* (stages are fixed)")
    base = TV.formal_base(cfg)
    root = C.root(base)
    cal_path = root / exp["calibration"]
    cal = cal or PR.load_calibration(cal_path, exp.get("calibration_sha256"))
    n_train = len(C.load_split(base, "train"))
    seed = int(exp.get("seed", 42))
    tcfg = resolve_train(base, exp["arm"], cal, n_train=n_train, seed=seed)
    arm_dir = root / "ext" / (exp.get("run_name") or run_name(exp["arm"], seed))
    until = M.STAGES[exp["stage"]]
    tcfg["_run_dir"] = str(arm_dir / "run")
    formal_fp = C.train_fingerprint(base)
    tcfg["_ext"] = {"id": exp["id"], "formal_train_fingerprint": formal_fp, "mock_rm": flags["mock_rm"],
                    "limited": False, "recovery": f"python3 ext/run_ext.py --exp {exp['id']}",
                    "round0_dir": str(C.path(base, "runs", "_shared_round0", "val", "round_000"))}
    tcfg["_p3"] = {"arm": exp["arm"], "stage": exp["stage"], "until": until, "diagnostics": True,
                   "val_refs": str(root / exp["val_refs"]) if exp.get("val_refs") else None,
                   "calibration_path": str(cal_path)}
    return {"id": exp["id"], "cfg": tcfg, "base": base, "arm": exp["arm"], "stage": exp["stage"], "until": until,
            "out": Path(out), "arm_dir": arm_dir, "run_dir": arm_dir / "run", "cal": cal, "mock_rm": flags["mock_rm"],
            "train_fingerprint": C.train_fingerprint(tcfg), "formal_train_fingerprint": formal_fp,
            "previous_until": {"S1": 0, "S2": M.STAGES["S1"], "S3": M.STAGES["S2"]}[exp["stage"]]}


def verify(p: dict) -> tuple[dict, list[str]]:
    """Counts of the arm's run folder after this stage, re-verified from disk."""
    rd, until, failed = p["run_dir"], p["until"], []
    st = C.read_json(rd / "STATUS.json", {}) or {}
    if st.get("fingerprint") != p["train_fingerprint"]:
        failed.append("train_fingerprint")
    if st.get("state") not in ("PASS", "RUNNING"):
        failed.append(f"train_state_{st.get('state', 'missing')}")
    if (rd / "P3_STOP.json").is_file():
        failed.append("p3_stop_rule")
    rows = C.read_csv(rd / "training_log.csv") if (rd / "training_log.csv").is_file() else []
    if [int(x["round"]) for x in rows] != list(range(1, len(rows) + 1)):
        failed.append("training_log_rounds")
    steps = sum(int(x["optimizer_steps"]) for x in rows)
    cks, weights = [], []
    for d in sorted((rd / "checkpoints").glob("round_*")) if (rd / "checkpoints").is_dir() else []:
        meta = T.complete_checkpoint(d)
        if meta and meta["round"] <= until:
            cks.append(int(meta["round"]))
            w = C.read_json(d / "WEIGHTS.json")
            if meta["round"] > 0 and w and all((d / f"lora_{t}.pt").is_file() and
                                               C.sha256_file(d / f"lora_{t}.pt") == w[f"lora_{t}_sha256"]
                                               for t in ("raw", "ema")):
                weights.append(int(meta["round"]))
    vals = sorted(int(d.name[6:]) for d in (rd / "val").glob("round_*") if (d / "COMPLETE.json").is_file()
                  and int(d.name[6:]) <= until) if (rd / "val").is_dir() else []
    counts = {"rounds": len(rows), "optimizer_steps": steps, "backward_calls": sum(int(x["backward_calls"]) for x in rows),
              "generated_samples": sum(int(x.get("p3_rollouts") or 0) for x in rows),
              "rollouts": sum(int(x.get("p3_rollouts") or 0) for x in rows),
              "checkpoints": sorted(cks), "raw_ema_weights": sorted(weights), "val_rounds": vals}
    inv = [x for x in rows if p["arm"] == "R0" and x.get("p3_inv_pass") not in ("1", "True", "true")]
    if inv:
        failed.append("r0_invariance")
    return counts, failed


# ---------------------------------------------------------------------------------------------------- handler
def run(cfg: dict, exp: dict, out, log=None, *, policy=None, reward=None, trainer_cls=None) -> dict:
    """`p3_train` handler: train the arm up to its stage end (resumable), verify, return the handler protocol."""
    from algorithms import NonRetryableError
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "p3_train.log")
    p = plan(cfg, exp, out)
    rd = p["run_dir"]
    have = [int(m["round"]) for m in (T.complete_checkpoint(d) for d in (rd / "checkpoints").glob("*")
                                      if d.is_dir() and not d.name.startswith("_")) if m] \
        if (rd / "checkpoints").is_dir() else []
    if p["previous_until"] and (not have or max(have) < p["previous_until"]):
        raise NonRetryableError(f"{exp['id']}: stage {p['stage']} needs the run folder at round >= "
                                f"{p['previous_until']} (no restart from scratch); found {max(have) if have else None}")
    rd.mkdir(parents=True, exist_ok=True)
    if p["mock_rm"] and not (rd / "PLUMBING.json").is_file():
        if have:
            raise RuntimeError(f"{rd} holds a real run; --mock-rm needs a separate run_name")
        C.write_json(rd / "PLUMBING.json", {"mock_rm": True, "note": "plumbing run (not a result)"})
    if not p["mock_rm"] and (rd / "PLUMBING.json").is_file():
        raise RuntimeError(f"{rd} holds a plumbing run; move it away before the real run")
    if policy is None:
        from algorithms.policy import build_policy
        policy = build_policy(p["cfg"])
    TV.reset_policy(policy, p["cfg"], int(p["cfg"]["train"]["lora"]["init_seed"]))
    own = reward is None
    if own:
        from ext import p3_reward as PR
        reward = PR.build_scorer(p["cfg"], p["cal"], mock=p["mock_rm"])
    t0 = time.time()
    try:
        log(f"{exp['id']}: arm {p['arm']} stage {p['stage']} -> round {p['until']} in {C.rel(p['base'], rd)} "
            f"(fingerprint {p['train_fingerprint'][:12]}, calibration {str(p['cal'].get('_sha256'))[:12]})")
        T.train(p["cfg"], "diffusion_nft", mock_rm=p["mock_rm"], policy=policy, reward=reward, log=log,
                trainer_cls=trainer_cls or P3Trainer, until=p["until"])
    finally:
        if own:
            reward.close()
    counts, failed = verify(p)
    expected = expected_counts(p["until"], counts.get("optimizer_steps"))
    rows = C.read_csv(rd / "training_log.csv")
    skipped = sum(int(x.get("zero_signal_skipped") or 0) for x in rows)
    if counts["optimizer_steps"] != p["until"] - skipped:
        failed.append("optimizer_steps_vs_skips")
    outputs = [f for f in (rd / "training_log.csv", rd / "p3_checkpoints.csv", rd / "p3_val_summary.json",
                           rd / "resources.csv") if f.is_file()]
    secs = [float(x["seconds"]) for x in rows if x.get("seconds")]
    vram = [float(x["peak_vram_gb"]) for x in rows if x.get("peak_vram_gb")]
    extra = {"arm": p["arm"], "stage": p["stage"], "until": p["until"], "run_dir": C.rel(p["base"], rd),
             "train_fingerprint": p["train_fingerprint"], "calibration_sha256": p["cal"].get("_sha256"),
             "zero_signal_skips": skipped, "seconds_per_update_mean": float(np.mean(secs)) if secs else None,
             "peak_vram_gb_max": max(vram) if vram else None, "stage_wall_s": time.time() - t0,
             "minutes_estimate": exp.get("minutes_estimate")}
    return result(counts, expected, failed, [], outputs, **extra)
