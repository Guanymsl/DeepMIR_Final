"""ACE-Step v1 (ACE-Music/ACE-Step-v1-3.5B) LoRA policy for the Phase-2 v1 vs 1.5 study (ext/docs/PHASE2_V1_IMPL.md).

The Expr4 trainer, nft_update / nft_loss, validation, gen_set and EVD only see the policy interface of
algorithms/policy.Expr4Policy; this module implements the same interface on the v1 models, with the 1.5 semantics:
  * LoRA r 8 / alpha 8 / dropout 0 on the DiT attention projections to_q / to_k / to_v / to_out.0 (self- and cross-
    attention of the 24 transformer blocks); LoRA tensors fp32 (1.5: PEFT get_peft_model autocasts adapters to fp32),
    A seeded by GuidedPolicy.init_lora (kaiming_uniform a = sqrt(5) from a CPU generator, sorted names), B = 0; every
    other parameter frozen; sample / velocity under bf16 autocast (base weights bf16) as Expr4Policy.
  * capture / assign / use_state / update_old / init_lora are the reviewed tnft / GCCA functions themselves
    (bound below, not re-implemented); gpu_name, lora_sha256, frozen_hashes, lora_toggles, adapters_disabled,
    zero_effect_check, generate come from PolicyExtras.
  * sampler = the v1 pipeline's own non-CFG Euler path (pipeline_ace_step.text2music_diffusion_process with
    guidance_scale 1): upstream FlowMatchEulerDiscreteScheduler(num_train_timesteps 1000, shift 3.0), set_timesteps(50),
    noise randn_tensor((1, 8, 16, T), [torch.Generator(device).manual_seed(seed)], bf16), one conditional decode per
    step with timestep = sigma * 1000 (float32), scheduler.step(omega = 0). policy.ts = scheduler.sigmas (51 values,
    ts[0] = 1, ts[50] = 0); NFT's x_t = (1 - t) x0 + t eps and v = eps - x0 are the v1 conventions.
  * latent layout: v1 latents are [1, 8, 16, T]; the trainer / nft_loss see [1, T, 128] (seq = permute(0, 3, 1, 2)
    .reshape); velocity() maps back. nft_loss averages over all elements, so the layout does not change the loss.
  * audio: T = 108 latent frames (10.031 s at 44.1 kHz), MusicDCAE.decode(sr = 48000) -> [2, ~481489]; the tail is
    cut to exactly duration_s * 48000 = 480000 samples (pre-registered deviation from the Expr4 "never cut" rule).
  * text: UMT5 (umt5-base) last_hidden_state of the caption (max_length 256), speaker embedding zeros(1, 512),
    lyrics "[Instrumental]" -> token ids LYRIC_IDS_INSTRUMENTAL (upstream VoiceBpeTokenizer + LangSegment ids,
    verified in env_manifest.json and by the S1 smoke; the lyric-language dependencies are therefore not imported).
The upstream package is imported under the alias `acestep_v1_upstream` (the ACE-Step 1.5 package is also called
`acestep`); pipeline_ace_step.py is never imported (it sets global torch flags at import). Before loading, every
weight file is sha256-checked against weights_manifest.json (whose own sha256 is pinned in the train config) and
every imported upstream file against UPSTREAM_SHA256. DDPO (Flow-SDE trajectories) is not implemented for v1.
Paths: $ACESTEP_V1_ROOT, else <$EXPR4_ROOT>/../acestep_v1 (weights/, repo/, weights_manifest.json).
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch

from .policy import PolicyExtras, state_sha256  # noqa: F401  (setup_paths: tnft / gcca importable)
from tnft.generator import NFTGenerator  # noqa: E402
from gcca.ace_step.policy import GuidedPolicy  # noqa: E402

from .v1_config import (  # noqa: F401  (re-exported)
    BACKEND, ALIAS, MODEL_CONFIG, WEIGHTS_REPO, WEIGHTS_REVISION, WEIGHTS_MANIFEST_SHA256, CODE_REPO, CODE_COMMIT,
    LORA_TARGETS, LATENT_C, LATENT_H, HOP_44K, VOCODER_SR, LYRICS, LYRIC_IDS_INSTRUMENTAL, TEXT_MAX_LENGTH,
    UPSTREAM_SHA256, VOCAB_SHA256, TS50, V1_ACESTEP, is_v1, v1_train_section, output_samples, frames_for, trim_tail,
    seq_from_latent, latent_from_seq, v1_root)

# ---------------------------------------------------------------------------------------------------- environment
def _sha_file(p: Path, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


_VERIFIED: dict = {}


def verify_weights(root: Path, pin: str, full: bool = True) -> dict:
    """weights_manifest.json must have sha256 `pin` and revision WEIGHTS_REVISION; every listed file must exist with
    its size and (full = True) sha256, and weights/ must hold no other file. Cached per process."""
    root = Path(root)
    key = (str(root.resolve()), pin, full)
    if key in _VERIFIED:
        return _VERIFIED[key]
    man = root / "weights_manifest.json"
    if not man.is_file():
        raise FileNotFoundError(f"{man} missing (v1 weights not deployed)")
    msha = _sha_file(man)
    if msha != pin:
        raise RuntimeError(f"weights_manifest.json sha256 {msha[:12]} != pinned {pin[:12]}")
    m = json.loads(man.read_text(encoding="utf-8"))
    if m.get("revision") != WEIGHTS_REVISION or m.get("repo") != WEIGHTS_REPO:
        raise RuntimeError(f"weights manifest is {m.get('repo')}@{m.get('revision')}, not {WEIGHTS_REPO}@{WEIGHTS_REVISION}")
    wdir = root / "weights"
    bad = []
    for rel, rec in sorted(m["files"].items()):
        p = wdir / rel
        if not p.is_file() or p.stat().st_size != int(rec["size"]) or (full and _sha_file(p) != rec["sha256"]):
            bad.append(rel)
    have = sorted(p.relative_to(wdir).as_posix() for p in wdir.rglob("*") if p.is_file())
    extra = [x for x in have if x not in m["files"]]
    if bad or extra:
        raise RuntimeError(f"v1 weights differ from the manifest: bad {bad}, extra {extra}")
    rec = {"manifest_sha256": msha, "revision": m["revision"], "files": len(m["files"]),
           "bytes": int(m.get("total_bytes") or sum(int(r["size"]) for r in m["files"].values())), "full_sha256": full,
           "transformer_sha256": m["files"]["ace_step_transformer/diffusion_pytorch_model.safetensors"]["sha256"]}
    _VERIFIED[key] = rec
    return rec


def verify_upstream(repo: Path) -> dict:
    """The upstream clone is at CODE_COMMIT and every file the policy imports has its pinned sha256."""
    repo = Path(repo)
    head = (repo / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        head = (repo / ".git" / head[5:]).read_text().strip()
    if head != CODE_COMMIT:
        raise RuntimeError(f"v1 repo HEAD {head[:12]} != pinned {CODE_COMMIT[:12]}")
    got = {f: _sha_file(repo / f) for f in UPSTREAM_SHA256}
    bad = sorted(f for f in got if got[f] != UPSTREAM_SHA256[f])
    if bad:
        raise RuntimeError(f"v1 upstream files differ from the pinned sha256: {bad}")
    return {"commit": head, "files": len(got)}


def load_upstream(repo: Path) -> SimpleNamespace:
    """Import the v1 modules under ALIAS (no pipeline_ace_step); refuses a changed torch global flag or an imported
    upstream file outside UPSTREAM_SHA256."""
    repo = Path(repo)
    pkg_dir = (repo / "acestep").resolve()
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic,
             torch.backends.cudnn.benchmark, torch.get_float32_matmul_precision())
    if ALIAS in sys.modules:
        if Path(sys.modules[ALIAS].__path__[0]).resolve() != pkg_dir:
            raise RuntimeError(f"{ALIAS} already imported from another folder")
    else:
        spec = importlib.util.spec_from_file_location(ALIAS, pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[ALIAS] = mod
        spec.loader.exec_module(mod)
    ns = SimpleNamespace(transformer=importlib.import_module(ALIAS + ".models.ace_step_transformer"),
                         dcae=importlib.import_module(ALIAS + ".music_dcae.music_dcae_pipeline"),
                         scheduler=importlib.import_module(ALIAS + ".schedulers.scheduling_flow_match_euler_discrete"))
    now = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic,
           torch.backends.cudnn.benchmark, torch.get_float32_matmul_precision())
    if now != flags:
        raise RuntimeError(f"importing the v1 modules changed torch global flags {flags} -> {now}")
    files = sorted(Path(m.__file__).resolve().relative_to(repo.resolve()).as_posix() for k, m in list(sys.modules.items())
                   if k.startswith(ALIAS) and getattr(m, "__file__", None))
    stray = [f for f in files if f not in UPSTREAM_SHA256]
    if stray:
        raise RuntimeError(f"v1 import pulled unpinned upstream files {stray}")
    ns.files = files
    return ns


def inject_lora(transformer: torch.nn.Module, lcfg: dict) -> list:
    """PEFT LoRA (r, alpha, dropout, target_modules) in place; adapters cast to fp32 (as get_peft_model's
    autocast_adapter_dtype does for 1.5); every non-LoRA parameter frozen. Returns [(name, param)] of the LoRA."""
    from peft import LoraConfig, inject_adapter_in_model
    targets = list(lcfg["target_modules"])
    if targets != LORA_TARGETS:
        raise ValueError(f"v1 LoRA targets must be {LORA_TARGETS}, got {targets}")
    inject_adapter_in_model(LoraConfig(r=int(lcfg["r"]), lora_alpha=int(lcfg["alpha"]), lora_dropout=float(lcfg["dropout"]),
                                       target_modules=targets, bias="none"), transformer, adapter_name="default")
    named = []
    for n, p in transformer.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
            named.append((n, p))
        else:
            p.requires_grad_(False)
    return named


def lora_layout(transformer: torch.nn.Module) -> dict:
    """Adapted module names / counts; add_* projections (cross-attention extras) must carry no adapter."""
    mods = sorted(n for n, m in transformer.named_modules() if hasattr(m, "lora_A") and hasattr(m, "enable_adapters"))
    blocks = sorted({n.split(".")[1] for n in mods if n.startswith("transformer_blocks.")}, key=int)
    return {"n_modules": len(mods), "n_blocks": len(blocks), "outside_blocks": [n for n in mods if not n.startswith("transformer_blocks.")],
            "suffixes": sorted({".".join(n.split(".")[2:]) for n in mods}),
            "add_proj_adapted": [n for n in mods if ".add_" in n or "to_add_out" in n],
            "n_params": sum(p.numel() for n, p in transformer.named_parameters() if "lora_" in n)}


# ---------------------------------------------------------------------------------------------------- modules
class V1Decoder(torch.nn.Module):
    """transformer.decode as an nn.Module (the DiT call the formal code hooks: DitProbe pre-hook, lora_toggles)."""

    def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer

    def forward(self, hidden_states, attention_mask, encoder_hidden_states, encoder_hidden_mask, output_length, timestep):
        return self.transformer.decode(hidden_states=hidden_states, attention_mask=attention_mask,
                                       encoder_hidden_states=encoder_hidden_states,
                                       encoder_hidden_mask=encoder_hidden_mask, output_length=output_length,
                                       timestep=timestep).sample


class V1Model(torch.nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.decoder = V1Decoder(transformer)


def load_parts(root: Path, pin: str, device: str, dtype=torch.bfloat16) -> SimpleNamespace:
    """Real v1 models (weights sha-checked first). Order and dtypes as pipeline_ace_step.load_checkpoint."""
    root = Path(root)
    wrec = verify_weights(root, pin)
    urec = verify_upstream(root / "repo")
    up = load_upstream(root / "repo")
    from diffusers.utils.torch_utils import randn_tensor
    from transformers import AutoTokenizer, UMT5EncoderModel
    w = root / "weights"
    tr = up.transformer.ACEStepTransformer2DModel.from_pretrained(str(w / "ace_step_transformer"), torch_dtype=dtype,
                                                                  local_files_only=True)
    tr = tr.to(device).eval().to(dtype)
    dc = up.dcae.MusicDCAE(dcae_checkpoint_path=str(w / "music_dcae_f8c8"), vocoder_checkpoint_path=str(w / "music_vocoder"))
    dc = dc.to(device).eval().to(dtype)
    te = UMT5EncoderModel.from_pretrained(str(w / "umt5-base"), torch_dtype=dtype, local_files_only=True).eval()
    te = te.to(device).eval().to(dtype)
    te.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(str(w / "umt5-base"), local_files_only=True)
    return SimpleNamespace(transformer=tr, dcae=dc, text_encoder=te, tokenizer=tok, randn=randn_tensor,
                           scheduler_cls=up.scheduler.FlowMatchEulerDiscreteScheduler, inject=inject_lora,
                           records={"weights": wrec, "upstream": dict(urec, imported=up.files)})


# ---------------------------------------------------------------------------------------------------- policy
class ExprV1Policy(PolicyExtras):
    # reviewed tnft / GCCA code, bound unchanged (LoRA snapshots, old-policy decay, seeded LoRA init)
    capture = NFTGenerator.capture
    assign = NFTGenerator.assign
    use_state = NFTGenerator.use_state
    update_old = NFTGenerator.update_old
    init_lora = GuidedPolicy.init_lora

    def __init__(self, tcfg: dict, duration_s: float, sample_rate: int, lyrics: str, instrumental: bool,
                 device: str = "cuda", parts: SimpleNamespace | None = None):
        a, lc = tcfg["acestep"], tcfg["lora"]
        want = {k: v for k, v in V1_ACESTEP.items()}
        if {k: a.get(k) for k in want} != want:
            bad = sorted(k for k in want if a.get(k) != want[k])
            raise ValueError(f"train.acestep is not the pinned v1 block (differs: {bad})")
        if lyrics != LYRICS or not instrumental:
            raise ValueError(f"the v1 policy supports the instrumental lyrics {LYRICS!r} only")
        self.duration_s, self.sr = float(duration_s), int(sample_rate)
        self.frames = int(a["frames"])
        if frames_for(self.duration_s, self.sr) != self.frames:
            raise ValueError(f"frames {self.frames} != frames_for({self.duration_s}) = {frames_for(self.duration_s, self.sr)}")
        self.n_samples = int(round(self.duration_s * self.sr))
        self.device = device
        self.rcfg = {"model_config": a["model_config"], "steps": int(a["steps"]), "shift": float(a["shift"]),
                     "duration": self.duration_s, "frames": self.frames, "lyrics": lyrics, "instrumental": True,
                     "decoder_batch": 1, "lora": dict(lc)}
        self.gcfg = {"scale": float(a["guidance"])}
        self.omega = float(a["omega_scale"])
        self.shift = float(a["shift"])
        self.text_max_length = int(a["text_max_length"])
        self.lyric_ids = list(LYRIC_IDS_INSTRUMENTAL)
        if parts is None:
            parts = load_parts(v1_root(), a["weights_manifest_sha256"], device)
        self.parts = parts
        self.records = dict(getattr(parts, "records", {}) or {})
        self.transformer, self.dcae = parts.transformer, parts.dcae
        self.text_encoder, self.tokenizer = parts.text_encoder, parts.tokenizer
        self.randn, self.scheduler_cls = parts.randn, parts.scheduler_cls
        self.model = V1Model(self.transformer)
        self.lora_named = parts.inject(self.transformer, lc)
        self.lora_params = [p for _, p in self.lora_named]
        if not self.lora_params:
            raise RuntimeError("no LoRA parameters were injected")
        lora_ids = {id(p) for p in self.lora_params}
        for m in self.frozen_modules().values():
            for p in m.parameters():
                if id(p) not in lora_ids:
                    p.requires_grad_(False)
        self.init_lora(int(lc.get("init_seed", 42)))
        # --- NFTGenerator.__init__ (reviewed), unchanged:
        for p in self.lora_params:
            p.data = p.data.float()
        self.reference_state = self.capture()
        self.old_state = self.capture()
        self.last_clean = None
        self.last_cond = None
        self.K = int(a["steps"])
        self.ts = self._grid(self.K)
        if self.K == 50 and self.ts != TS50:
            raise RuntimeError("live v1 scheduler grid differs from the pinned TS50 (upstream / diffusers drift)")
        self.acestep_model_config = a["model_config"]
        self.checkpoint_sha256 = (self.records.get("weights") or {}).get("transformer_sha256", "")
        self.lora_info = lora_layout(self.transformer)
        self.last_decode_samples = None

    # ---------------------------------------------------------------- sampler pieces
    def _scheduler(self, steps: int, device=None):
        s = self.scheduler_cls(num_train_timesteps=1000, shift=self.shift)
        s.set_timesteps(int(steps), device=device if device is not None else "cpu")
        return s

    def _grid(self, steps: int) -> list[float]:
        return [float(x) for x in self._scheduler(steps).sigmas.cpu()]

    @contextmanager
    def sampler_override(self, cfg_scale: float, steps: int):
        """ext/gen.sampler for v1: only CFG 1 (the v1 APG / ERG guidance path is not part of this study)."""
        if float(cfg_scale) != 1.0:
            raise NotImplementedError("the v1 backend generates with CFG 1 only (conditional velocity)")
        old = (self.K, list(self.ts))
        self.K, self.ts = int(steps), self._grid(int(steps))
        try:
            yield self
        finally:
            self.K, self.ts = old

    @property
    def decoder_dtype(self) -> torch.dtype:
        lora = {id(p) for p in self.lora_params}
        return next(p.dtype for p in self.transformer.parameters() if id(p) not in lora)

    def _dev_type(self) -> str:
        return torch.device(self.device).type

    def _autocast(self):
        return torch.autocast(self._dev_type(), dtype=torch.bfloat16, enabled=self._dev_type() == "cuda")

    @torch.no_grad()
    def _cond(self, caption: str) -> dict:
        """pipeline_ace_step: get_text_embeddings + zero speaker + instrumental lyric ids -> transformer.encode."""
        dt, dev = self.decoder_dtype, self.device
        inputs = self.tokenizer([caption], return_tensors="pt", padding=True, truncation=True,
                                max_length=self.text_max_length)
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        hs = self.text_encoder(**inputs).last_hidden_state
        speaker = torch.zeros(1, 512).to(dev).to(dt)
        lyr = torch.tensor(self.lyric_ids).unsqueeze(0).to(dev)
        lmask = torch.tensor([1] * len(self.lyric_ids)).unsqueeze(0).to(dev)
        enc, enc_m = self.transformer.encode(hs, inputs["attention_mask"], speaker, lyr, lmask)
        return {"enc": enc, "enc_m": enc_m}

    def _dit(self, lat, cond, timestep):
        T = lat.shape[-1]
        am = torch.ones(lat.shape[0], T, device=lat.device, dtype=self.decoder_dtype)
        with self._autocast():
            return self.model.decoder(hidden_states=lat, attention_mask=am, encoder_hidden_states=cond["enc"],
                                      encoder_hidden_mask=cond["enc_m"], output_length=T, timestep=timestep)

    @torch.no_grad()
    def _sample_latent(self, cond: dict, seed: int) -> torch.Tensor:
        dev, dt = self.device, self.decoder_dtype
        sched = self._scheduler(self.K, device=dev)
        if [float(x) for x in sched.sigmas.cpu()] != self.ts:
            raise RuntimeError("sampling grid differs from policy.ts")
        g = torch.Generator(device=dev).manual_seed(int(seed))
        x = self.randn(shape=(1, LATENT_C, LATENT_H, self.frames), generator=[g], device=torch.device(dev), dtype=dt)
        for t in sched.timesteps:
            out = self._dit(x, cond, t.expand(x.shape[0]))
            x = sched.step(model_output=out.to(x.dtype), timestep=t, sample=x, return_dict=False, omega=self.omega,
                           generator=g)[0]
        return x

    @torch.no_grad()
    def _decode(self, lat: torch.Tensor) -> torch.Tensor:
        sr, wavs = self.dcae.decode(lat, sr=self.sr)
        if int(sr) != self.sr or len(wavs) != 1:
            raise RuntimeError(f"v1 decode returned sr {sr}, {len(wavs)} clips")
        wave = wavs[0].cpu().float()
        self.last_decode_samples = int(wave.shape[-1])          # expected output_samples(frames) (S1 records it)
        return trim_tail(wave, self.n_samples)                  # refuses a clip shorter than duration_s

    # ---------------------------------------------------------------- policy interface
    def sample(self, caption, seeds, old=True):
        if len(seeds) != 1:
            raise NotImplementedError("decoder batch 1 only (one seed per call)")
        with self.use_state(self.old_state if old else self.capture()):
            cond = self._cond(caption)
            lat = self._sample_latent(cond, int(seeds[0]))
        wave = self._decode(lat)
        self.last_clean = seq_from_latent(lat).detach().float().cpu().clone()
        self.last_cond = {k: v.detach().cpu().clone() for k, v in cond.items()}
        clean = self.last_clean.clone()
        cond_out = {k: v.clone() for k, v in self.last_cond.items()}
        return clean, cond_out, [(wave, self.sr)]

    def velocity(self, x, t, cond):
        """Conditional v1 velocity at (x_t, t): x [1, T, 128], t [1] in [0, 1] (timestep = t * 1000, float32)."""
        dev = self.device
        lat = latent_from_seq(x.to(dev)).to(self.decoder_dtype)
        c = {k: v.to(dev) for k, v in cond.items()}
        ts = t.to(dev, torch.float32).reshape(-1) * 1000
        out = self._dit(lat, c, ts)
        return seq_from_latent(out).float()

    def frozen_modules(self) -> dict:
        return {"dit": self.transformer, "dcae": self.dcae, "text_encoder": self.text_encoder}

    def trajectory(self, *a, **k):
        raise NotImplementedError("DDPO (Flow-SDE trajectories) is not implemented for the ACE-Step v1 backend")

    log_probability = trajectory
    rollout = trajectory

    def precision_policy(self) -> dict:
        return {"decoder_param_dtypes": sorted({str(p.dtype) for n, p in self.transformer.named_parameters() if "lora_" not in n}),
                "lora_dtype": sorted({str(p.dtype) for p in self.lora_params}), "autocast": "bf16 (sample, velocity)",
                "encode_dcae": "bf16 without autocast (as the v1 pipeline)",
                "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)}

    def live_sampler(self) -> dict:
        return {"K": self.K, "ts": self.ts, "shift": self.shift, "omega": self.omega, "frames": self.frames,
                "decode_samples": output_samples(self.frames, self.sr), "trim_to": self.n_samples,
                "guidance": self.gcfg["scale"], "scheduler": "upstream FlowMatchEulerDiscreteScheduler"}

    def identity(self) -> dict:
        here = Path(__file__)
        return {"backend": BACKEND, "model_config": self.acestep_model_config, "checkpoint_sha256": self.checkpoint_sha256,
                "weights": self.records.get("weights"), "upstream": self.records.get("upstream"),
                "code": {"policy_v1_py_sha256": hashlib.sha256(here.read_bytes().replace(b"\r\n", b"\n")).hexdigest()},
                "precision": self.precision_policy(), "lora": self.lora_info, "sampler": self.live_sampler(),
                "guidance": self.gcfg, "lyric_ids": self.lyric_ids}


def build_policy_v1(cfg: dict, device: str = "cuda") -> ExprV1Policy:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return ExprV1Policy(cfg["train"], cfg["duration_s"], cfg["sample_rate"], cfg["lyrics"], cfg["instrumental"],
                        device=device)


def build_policy_any(cfg: dict, device: str = "cuda"):
    """The policy of a resolved config: v1 backend -> ExprV1Policy, otherwise the formal Expr4Policy."""
    if is_v1(cfg):
        return build_policy_v1(cfg, device=device)
    from .policy import build_policy
    return build_policy(cfg, device=device)


def code_record() -> dict:
    """Files that define a v1 run beyond the formal trainer record: policy_v1.py, v1_config.py and the pinned upstream /
    weights identity."""
    here = Path(__file__)
    sha = lambda f: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()  # noqa: E731
    return {"algorithms/policy_v1.py": sha(here), "algorithms/v1_config.py": sha(here.with_name("v1_config.py")),
            "acestep_v1_upstream@" + CODE_COMMIT: hashlib.sha256(json.dumps(UPSTREAM_SHA256, sort_keys=True).encode()).hexdigest(),
            "acestep_v1_weights_manifest": WEIGHTS_MANIFEST_SHA256}
