"""SMOKE / MOCK end-to-end run of train10.py -> UNMODIFIED scripts/train.py with a fake tiny decoder and MockRM.

NOT A RESULT. It exercises the real trainer code paths for 10 s without ACE-Step weights (not available locally;
the real model also needs ~8.6 GiB at 30 s, more than the 6 GB laptop GPU):
  * a byte-identical copy of TemporalDiffusionNFT (scripts/train.py, tnft/*.py, configs, VERSION.json) is made
    under train/smoke/_run/<stamp>/tree, so nothing is written into TemporalDiffusionNFT/results;
  * NFTGenerator / DDPOGenerator are replaced by subclasses whose __init__ builds a 64x64 linear "decoder" with a
    rank-8 LoRA (names lora_A / lora_B, GuidedPolicy.init_lora) instead of loading ACE-Step. Everything else is the
    real code: NFTGenerator.velocity / capture / assign / use_state / update_old, GuidedPolicy.sample_step /
    transition (Flow-SDE, noise 0.7) / recompute_step, DDPOGenerator.log_probability, tnft.ddpo.train_group, the
    credit, frame map, nft_loss, checkpoint / resume and the abort guard of train.py;
  * latents are [1, 250, 64] (10 s x 25 frames/s, the ACE-Step 1.5 latent rate), audio is a 48 kHz stereo 10-s tone
    whose loudness depends on the latent, scored by MockRM('rms') through TrainRewardBridge.
Checks: A3 4 updates uninterrupted == 2 + resume 2 (bit-identical logs); credit off (temporal_weight_sd 0,
local_advantage_rms 0, 10 constant bins); A1 3 updates (parity, lambda 0, KL in reference_deviation); A1 abort
guard fires with a tiny threshold. GPU (any CUDA device, < 200 MiB): the lab-internal GPU lock is only used when eval_std/core.py exists (default); pass --no-lock otherwise.
usage: python mock_e2e.py [--no-lock]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent
STUDY = TRAIN.parent
BASE = STUDY.parent
SRC = Path(os.environ.get("TNFT_ROOT") or (STUDY.parents[1] / "temporal_nft" if (STUDY.parents[1] / "temporal_nft").is_dir() else BASE / "TemporalDiffusionNFT"))   # public repo: temporal_nft/
os.environ.setdefault("GCCA_ROOT", str(BASE / "gcca_experiment"))   # public use: export GCCA_ROOT first
sys.path.insert(0, str(TRAIN))
sys.path.insert(0, str(STUDY / "rm"))

TIME_KEYS = {"update_seconds", "elapsed_seconds", "peak_vram_gib"}


def make_tree(dst: Path) -> Path:
    for rel in ["scripts/train.py", "VERSION.json", "configs/standard_nft.json", *[f"tnft/{p.name}" for p in (SRC / "tnft").glob("*.py")]]:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SRC / rel, dst / rel)
    return dst


def install_fakes():
    import torch
    from torch import nn
    import tnft.ddpo as dd
    import tnft.generator as tg
    from tnft.runtime import GCCA
    from gcca.common import load_yaml
    from gcca.ace_step.blocks import block_bounds
    from gcca.ace_step.policy import GuidedPolicy, Trajectory, block_sums, gaussian_logp_elements

    class FakeDecoder(nn.Module):
        def __init__(self, C=64, r=8):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.base = nn.Linear(C, C)
            with torch.no_grad():
                self.base.weight.copy_(torch.randn(C, C, generator=g) * 0.05)
                self.base.bias.zero_()
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.lora_A = nn.Parameter(torch.zeros(r, C))
            self.lora_B = nn.Parameter(torch.zeros(C, r))

        def forward(self, hidden_states, timestep, timestep_r, attention_mask, encoder_hidden_states,
                    encoder_attention_mask, context_latents, use_cache, past_key_values):
            h = hidden_states
            lora = (h @ self.lora_A.t().to(h.dtype)) @ self.lora_B.t().to(h.dtype)
            return (self.base(h) + lora + context_latents.to(h.dtype) - h,)

    class FakeMixin:
        def __init__(self, cfg):
            r = load_yaml(GCCA / "configs/rollout.yaml")
            g = load_yaml(GCCA / "configs/guidance.yaml")
            r.update(duration=cfg["duration"], steps=cfg["steps"], shift=cfg["shift"], lyrics=cfg["lyrics"],
                     instrumental=cfg["instrumental"], lora=dict(cfg["lora"], init_seed=cfg["seed"]))
            g["scale"] = cfg["guidance"]
            GuidedPolicy.__init__(self, r, g, device="cuda", load=False)
            dec = FakeDecoder().cuda()
            self.model = SimpleNamespace(decoder=dec)
            self.lora_named = [("decoder.lora_A", dec.lora_A), ("decoder.lora_B", dec.lora_B)]
            self.lora_params = [p for _, p in self.lora_named]
            with torch.no_grad():
                self.init_lora(cfg["seed"])
            for p in self.lora_params:
                p.data = p.data.float()
            self.reference_state, self.old_state = self.capture(), self.capture()
            self.last_clean = self.last_cond = None
            self.checkpoint_sha256 = "SMOKE_FAKE_DECODER"
            self.T = int(round(cfg["duration"] * 25))
            if hasattr(self, "trajectory"):
                self.n_blocks = int(cfg["duration"])          # as DDPOGenerator.__init__

        def _cond(self, caption):
            s = int(hashlib.sha256(caption.encode()).hexdigest()[:8], 16)
            gg = torch.Generator().manual_seed(s)
            return {"enc": torch.randn(1, 4, 8, generator=gg), "enc_m": torch.ones(1, 4),
                    "ctx": 0.1 * torch.randn(1, self.T, 64, generator=gg), "attn": torch.ones(1, self.T)}

        def _audio(self, latent):
            lat = latent.float().reshape(-1, 64)
            env = torch.sigmoid(4 * lat.reshape(10, -1).mean(1))            # 10 one-second blocks
            amp = (0.02 + 0.3 * env).repeat_interleave(48000)
            t = torch.arange(480000) / 48000
            x = amp * torch.sin(2 * torch.pi * 440 * t)
            return torch.stack([x, x]).float()

        def sample(self, caption, seeds, old=True):
            with self.use_state(self.old_state if old else self.capture()), torch.no_grad():
                cond = self._cond(caption)
                x = torch.randn(1, self.T, 64, generator=torch.Generator().manual_seed(int(seeds[0]))).cuda()
                for k in range(self.K):
                    v = self.velocity(x, torch.tensor([self.ts[k]]), cond)
                    x = x + (self.ts[k + 1] - self.ts[k]) * v
            self.last_clean, self.last_cond = x.float().cpu(), cond
            return self.last_clean.clone(), {k: v.clone() for k, v in cond.items()}, [(self._audio(x.cpu()), 48000)]

    class FakeNFT(FakeMixin, tg.NFTGenerator):
        pass

    class FakeDDPO(FakeMixin, dd.DDPOGenerator):
        def trajectory(self, caption, seed):
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False), torch.no_grad():
                cond = {k: v.cuda() for k, v in self._cond(caption).items()}
                x = torch.randn(1, self.T, 64, generator=torch.Generator().manual_seed(int(seed))).cuda()
                bounds = block_bounds(self.T, self.n_blocks)
                gen = torch.Generator(device="cuda").manual_seed(self.noise_seed(seed))
                xs, lpj, lpb, stds = [x], [], [], []
                for k in range(self.K):
                    a, mean, std = self.sample_step(xs[k], k, self.rows_for(cond, [0]), [gen])
                    lp = gaussian_logp_elements(a, mean, std)
                    lpj.append(lp.double().sum())
                    lpb.append(block_sums(lp, bounds)[0])
                    stds.append(float(std))
                    xs.append(a)
            tr = Trajectory(caption=caption, seed=int(seed), noise_seed=self.noise_seed(seed), guidance_hash="SMOKE",
                            policy_id="SMOKE", timesteps=self.ts, stds=stds, bounds=bounds,
                            xs=torch.cat(xs).float().cpu(), logp_joint=torch.stack(lpj).cpu(),
                            logp_blocks=torch.stack(lpb).cpu(), cond={k: v.cpu() for k, v in cond.items()},
                            prompt_emb=torch.zeros(8))
            tr.audio, tr.sample_rate = self._audio(tr.xs[-1]), 48000
            return tr

    tg.NFTGenerator, dd.DDPOGenerator = FakeNFT, FakeDDPO


def rows(tree, tag):
    return [json.loads(s) for s in (tree / "results" / tag / "train_log.jsonl").read_text().splitlines() if s.strip()]


def strip(r):
    return {k: v for k, v in r.items() if k not in TIME_KEYS and not k.startswith("time_")}


def run(no_lock=False):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = HERE / "_run" / stamp
    tree = make_tree(root / "tree")
    resolved = root / "resolved"
    import train10 as t10
    src = t10.source_hashes(tree)
    assert src == t10.REVIEWED_SOURCES, "copied tree is not byte-identical to the reviewed trainer"
    t10.import_train(tree)                       # puts the tree first on sys.path and imports tnft.* from it
    import tnft
    assert Path(tnft.__file__).resolve().parent == (tree / "tnft").resolve()
    install_fakes()
    import reward_adapter as ra
    core = None
    if not no_lock:
        spec = importlib.util.spec_from_file_location("eval_core", BASE / "local_eval_2026-12-14/eval_std/core.py")
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        core.gpu_acquire("claude-study10s-smoke", "study10s SMOKE/MOCK train10 e2e (tiny fake decoder, <200 MiB)")
    report = {"label": "SMOKE/MOCK - not a result", "stamp": stamp, "checks": {}}
    C = report["checks"]
    try:
        common = ["--rm", "mock", "--smoke", "--seed", "42", "--tnft-root", str(tree), "--resolved-dir", str(resolved)]
        rm = ra.MockRM("rms")
        # A3: uninterrupted vs interrupted + resumed
        t10.main(["--arm", "A3", "--lr", "4e-5", "--updates", "4", "--tag", "SMOKE_A3_full", *common], adapter=rm)
        t10.main(["--arm", "A3", "--lr", "4e-5", "--updates", "4", "--tag", "SMOKE_A3_resume", "--stop-after", "2", *common], adapter=rm)
        assert len(rows(tree, "SMOKE_A3_resume")) == 2
        t10.main(["--arm", "A3", "--lr", "4e-5", "--updates", "4", "--tag", "SMOKE_A3_resume", "--resume", *common], adapter=rm)
        full, res = rows(tree, "SMOKE_A3_full"), rows(tree, "SMOKE_A3_resume")
        C["A3_updates"] = [len(full), len(res)]
        C["A3_resume_bit_identical"] = [strip(a) for a in full] == [strip(b) for b in res]
        C["A3_latent_shape"] = full[0]["latent_shape"]
        C["A3_temporal_weight_sd_max"] = max(r["temporal_weight_sd"] for r in full)
        C["A3_local_advantage_rms_max"] = max(r["local_advantage_rms"] for r in full)
        C["A3_bins_per_clip"] = sorted({len(x) for r in full for x in r["r"]})
        C["A3_bins_constant"] = all(len(set(x)) == 1 for r in full for x in r["r"])
        C["A3_reference_deviation"] = [r["reference_deviation"] for r in full]
        C["A3_R_mean"] = [r["R_mean"] for r in full]
        rec = json.loads((tree / "results/SMOKE_A3_full/manifest.json").read_text())
        C["A3_record_rm_label"] = rec["config"]["reward_adapter"]["label"]
        C["A3_record_method"] = rec["config"]["method"]
        C["A3_summary_complete"] = json.loads((tree / "results/SMOKE_A3_full/summary.json").read_text())["complete"]
        # resume with a changed lr must be refused
        try:
            t10.main(["--arm", "A3", "--lr", "1e-4", "--updates", "4", "--tag", "SMOKE_A3_resume", "--resume", *common], adapter=rm)
            C["A3_resume_changed_lr_refused"] = False
        except RuntimeError:
            C["A3_resume_changed_lr_refused"] = True
        # A1 DDPO
        t10.main(["--arm", "A1", "--lr", "3e-4", "--updates", "3", "--tag", "SMOKE_A1", *common], adapter=rm)
        d = rows(tree, "SMOKE_A1")
        C["A1_updates"] = len(d)
        C["A1_latent_shape"] = d[0]["latent_shape"]
        C["A1_effective_lambda"] = sorted({r["ddpo_effective_lambda"] for r in d})
        C["A1_parity_max"] = max(r["ddpo_rollout_parity_max"] for r in d)
        C["A1_first_pass_logratio_max"] = max(r["ddpo_first_pass_logratio_max"] for r in d)
        C["A1_kl_in_reference_deviation"] = all(r["reference_deviation"] == r["ddpo_reference_transition_kl"] for r in d)
        C["A1_kl"] = [r["ddpo_reference_transition_kl"] for r in d]
        C["A1_clip_fraction"] = [r["ddpo_clip_fraction"] for r in d]
        C["A1_optimizer_updates"] = d[-1]["optimizer_updates"]
        C["A1_temporal_weight_sd_max"] = max(r["temporal_weight_sd"] for r in d)
        # A1 abort guard with a tiny threshold (temporary config copy)
        cfg = t10.load_config("A1")
        cfg.update(abort_reference_deviation=-1.0, abort_window_updates=2)  # fires once the window is full
        tmp_cfg = root / "ddpo_10s_abort_smoke.json"
        tmp_cfg.write_text(json.dumps(cfg))
        saved = dict(t10.CONFIGS)
        t10.CONFIGS["A1"] = tmp_cfg
        try:
            t10.main(["--arm", "A1", "--lr", "3e-4", "--updates", "5", "--tag", "SMOKE_A1_abort", *common], adapter=rm)
        finally:
            t10.CONFIGS.update(saved)
        ab = tree / "results/SMOKE_A1_abort/abort.json"
        C["A1_abort_guard_fired"] = ab.exists()
        C["A1_abort_at_update"] = json.loads(ab.read_text())["update"] if ab.exists() else None
    finally:
        if core is not None:
            core.gpu_release("claude-study10s-smoke")
    ok = (C.get("A3_updates") == [4, 4] and C.get("A3_resume_bit_identical") and C.get("A3_latent_shape") == [1, 250, 64]
          and C.get("A3_temporal_weight_sd_max") == 0 and C.get("A3_local_advantage_rms_max") == 0
          and C.get("A3_bins_per_clip") == [10] and C.get("A3_bins_constant") and C.get("A3_record_rm_label") == "SYNTHETIC"
          and C.get("A3_resume_changed_lr_refused") and C.get("A1_updates") == 3 and C.get("A1_effective_lambda") == [0.0]
          and C.get("A1_parity_max", 1) <= 1e-2 and C.get("A1_kl_in_reference_deviation")
          and C.get("A1_abort_guard_fired") and C.get("A1_abort_at_update") == 2)
    report["verdict"] = "SMOKE PASS" if ok else "SMOKE FAIL"
    (root / "SMOKE_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return ok


if __name__ == "__main__":
    if not sys.flags.utf8_mode:   # train.py reads the UTF-8 prompt manifests with the locale codec (cp950 here)
        import subprocess
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-lock", action="store_true")
    sys.exit(0 if run(ap.parse_args().no_lock) else 1)
