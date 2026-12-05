#!/usr/bin/env python3
"""DDPO (Black et al., ICLR 2024) with LoRA for ACE-Step 1.5 (flow matching), MusicCaps prompts,
plus optional within-clip (local) credit assignment.

Fork of ddpo_train.py (left unchanged). With --local-lambda 0 and --reward not 'temporal' this
runs the code path of ddpo_train.py exactly (same ops, same random streams).

Policy / MDP
  ACE-Step samples with a deterministic ODE and its default guidance (APG) keeps a momentum
  buffer across steps, so neither gives a per-step policy likelihood. As in Flow-GRPO
  (Liu et al., 2025, `sde_step_with_logprob`) we sample with the marginal-preserving SDE of the
  rectified flow (x_t = t*eps + (1-t)*x0, v = eps - x0, t: 1 -> 0, dt < 0):
     mean = x (1 + s^2/(2t) dt) + v (1 + s^2 (1-t)/(2t)) dt,   std = s sqrt(-dt),
     s = a sqrt(t / (1-t))   (t = 1 replaced by t_1 in the denominator),
  and APG guidance WITHOUT momentum (a stateless function of (x_t, t, c)), so every denoising
  step is a Gaussian policy pi(x_{t+dt} | x_t, c) with a computable log-likelihood (averaged
  over latent dims, as in ddpo-pytorch and Flow-GRPO). No KV cache, in sampling and training.
Objective: DDPO-clip (PPO surrogate over all denoising steps). Advantages are normalised per
  prompt within its group of G samples (DDPO per-prompt stat tracking with the buffer = the
  current group) and clipped to [-adv_clip, adv_clip]. Optional KL to the frozen base (LoRA
  disabled), beta * E[|mu_theta - mu_ref|^2 / (2 std^2)] (Flow-GRPO); beta = 0 is plain DDPO.
Reward: scorers.Scorers 'rm_ab' (MusicPrefs RM v2) by default; --reward a,b averages the per-key
  group z-scores (e.g. rm_ab,clap_text). Keys not in --reward (rm_dragon recomputed post hoc from
  eval_emb/, clap_text, Audiobox axes, loudness) are logged for cross-RM monitoring only.
Evaluation inside training: every --eval-every epochs, the standard ACE-Step pipeline (ODE,
  APG with momentum, --eval-steps) on fixed val prompts and seeds, scored by every scorer.
Checkpoints: PEFT adapter dirs (safetensors) + state.pt (optimizer, tensors only). SIGTERM ->
  save and exit (for preemption / time limits).
Within-clip (local) credit, --local-lambda > 0:
  a temporal reward (reward_interface.py, --temporal-reward) scores sliding windows (--local-win s,
  hop --local-hop s) of every training clip; the latent time axis is cut into segments of
  --local-hop s, and each segment gets a local advantage (credit_assignment.local_advantage:
  window-reward deviations, double-centred against the clip's own level and the group's position
  effect, in units of the clip reward's group std). Loss = the DDPO-clip term above (clip
  advantage, clip-level ratio, unchanged) + -sum_k frac_k lambda a_k r_k with per-segment ratios
  r_k, on the samples whose clip-level term PPO did not clip (credit_assignment.local_loss /
  ppo_active: one trust region per sample, the DDPO one). Per frame the gradient is
  -active (A_clip r + lambda a_seg(f) r_seg(f)) / T grad log pi_f, with log pi_f the per-frame
  log-likelihood (mean over channels): lambda = 0 is DDPO (every frame gets the clip advantage),
  lambda = 1 is "C = I" credit; a sample PPO stopped gets no push in any segment. The per-segment
  ratio averages ~T*C/K latent dims, not T*C: it is a new surrogate, not the trajectory ratio of
  DDPO, and has to be validated as such. Segment means are taken in float64 (no TF32 matmul).
  --reward temporal: the clip reward is the mean window reward of --temporal-reward (for the
  synthetic rms_split sanity check, where the target lives in time segments by construction).
"""
import argparse
import json
import math
import os
import random
import signal
import sys
import time

import numpy as np

B = (os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (README: layout)
REPO = f"{B}/ACE-Step-1.5"
STOP = {"flag": False, "why": ""}


def _on_term(signum, _frame):
    STOP["flag"], STOP["why"] = True, f"signal {signum}"


def time_grid(steps: int, shift: float) -> list[float]:
    t = np.linspace(1.0, 0.0, steps + 1)
    if shift != 1.0:
        t = shift * t / (1 + (shift - 1) * t)
    return [float(x) for x in t]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-json", default=f"{B}/data/musiccaps/split_seed0.json")
    ap.add_argument("--config", default="acestep-v15-sft")
    ap.add_argument("--hours", type=float, default=5.0, help="wall-clock budget")
    ap.add_argument("--max-epochs", type=int, default=100000)
    ap.add_argument("--prompts-per-epoch", type=int, default=8)
    ap.add_argument("--group", type=int, default=8, help="G samples per prompt")
    ap.add_argument("--opt-steps-per-epoch", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20, help="SDE sampling steps in training")
    ap.add_argument("--noise-level", type=float, default=0.7)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--shift", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--clip-range", type=float, default=1e-4)
    ap.add_argument("--adv-clip", type=float, default=5.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--kl-beta", type=float, default=0.0)
    ap.add_argument("--reward", default="rm_ab",
                    help="scorer key, or comma list: advantage = mean of per-key group z-scores")
    ap.add_argument("--micro", type=int, default=0, help="micro-batch (samples) in the update; 0 = whole group")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-prompts", type=int, default=32)
    ap.add_argument("--eval-seeds", type=int, default=2)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--local-lambda", type=float, default=0.0,
                    help="weight of the within-clip credit term; 0 = plain DDPO")
    ap.add_argument("--temporal-reward", default="rm_ab", help="window reward (reward_interface.TEMPORAL)")
    ap.add_argument("--local-win", type=float, default=5.0, help="window length (s) of the temporal reward")
    ap.add_argument("--local-hop", type=float, default=2.5, help="window hop = credit segment length (s)")
    ap.add_argument("--local-shuffle", action="store_true",
                    help="placebo control: give each sample the local advantage of another sample of its group")
    ap.add_argument("--local-permute", action="store_true",
                    help="time-misalignment control: one random permutation of the segments per prompt group "
                         "(all K! equally likely, identity included), applied to every sample of the group")
    ap.add_argument("--local-centre", choices=["double", "clip"], default="double",
                    help="double = within-clip + group (position) centring; clip = within-clip only (ablation)")
    args = ap.parse_args()
    assert args.local_lambda >= 0, "--local-lambda < 0 would reverse the within-clip credit"
    assert not args.local_shuffle or args.local_lambda > 0, "--local-shuffle needs --local-lambda > 0"
    assert not args.local_permute or args.local_lambda > 0, "--local-permute needs --local-lambda > 0"
    assert args.local_centre == "double" or args.local_lambda > 0, "--local-centre clip needs --local-lambda > 0"
    assert args.local_shuffle + args.local_permute + (args.local_centre != "double") <= 1, \
        "--local-shuffle, --local-permute and --local-centre clip are separate controls: use one"
    assert "-temporal" not in args.reward.split(","), "--reward -temporal is not supported"

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import soundfile as sf
    import torch
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.models.common.apg_guidance import apg_forward
    from acestep.training.configs import LoRAConfig
    from acestep.training.lora_injection import inject_lora_into_dit
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    from gen_eval import seed_of
    from scorers import KEYS, Scorers, to_mono
    from credit_assignment import (derange_rows, local_advantage, local_geometry, local_loss, permute_segments,
                                   ppo_active, segment_matrix)
    from reward_interface import TEMPORAL, temporal_reward

    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
    split = json.load(open(args.split_json, encoding="utf-8"))
    train_prompts, val_prompts = split["train"], split["val"][: args.eval_prompts]
    t_start = time.time()

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=REPO, config_path=args.config, device="cuda")
    print(f"[init] ok={ok} {msg}", flush=True)
    if os.environ.get("ACESTEP_NO_VRAM_GUARD") == "1":
        # ACE-Step silently shrinks the batch from a conservative free-VRAM estimate (16 GB card: 8 -> 6);
        # the group size must be exact, so turn the guard off (same override as ACE-Step's own tests)
        dit._vram_guard_reduce_batch = lambda batch_size, audio_duration=None: batch_size
        print("[init] VRAM batch guard disabled", flush=True)
    if not ok:
        return 1
    model = dit.model
    _, info = inject_lora_into_dit(model, LoRAConfig(r=args.lora_r, alpha=args.lora_alpha, dropout=0.0))
    print(f"[lora] trainable={info['trainable_params']:,} / {info['total_params']:,}", flush=True)
    model.eval()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(lora_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4, eps=1e-8)
    sc = Scorers()
    ts = time_grid(args.steps, args.shift)
    # "-key" = minimise that scorer (sanity checks, e.g. --reward=-rms_db against the natural loudness drift)
    reward_spec = [(k[1:], -1.0) if k.startswith("-") else (k, 1.0) for k in args.reward.split(",")]
    reward_keys = [k for k, _ in reward_spec]
    assert reward_keys == ["temporal"] or all(k in KEYS for k in reward_keys), reward_keys
    # rm_dragon (DRAGON-recipe RM v4) is live only with a head (env DRAGON_HEAD); otherwise it is NaN
    assert "rm_dragon" not in reward_keys or sc.dragon is not None, "--reward rm_dragon needs DRAGON_HEAD"
    main_key = reward_keys[0]
    TEMP = args.local_lambda > 0 or args.reward == "temporal"  # window rewards are computed
    LOC = args.local_lambda > 0  # the local credit term is in the loss
    assert args.temporal_reward in TEMPORAL, args.temporal_reward
    if LOC:
        # the local term splits the clip reward the clip advantage is made of
        assert args.reward in ("temporal", args.temporal_reward), (args.reward, args.temporal_reward)
    if TEMP:
        K_seg, m_win, W_win, cover = local_geometry(args.duration, args.local_win, args.local_hop)
        SEG = {}  # latent-frame -> segment map, built from the first sampled latents
        print(f"[local] lambda={args.local_lambda} reward={args.temporal_reward} win={args.local_win}s "
              f"hop={args.local_hop}s: {W_win} windows, {K_seg} segments, mask=clip-level PPO"
              + (", SHUFFLED across the group (placebo)" if args.local_shuffle else "")
              + (", segments PERMUTED per group (time-misalignment control)" if args.local_permute else "")
              + (", within-clip centring only (no group centring)" if args.local_centre == "clip" else ""),
              flush=True)

    # ---------- resume ----------
    epoch0 = 0
    state_path = os.path.join(args.out, "latest", "state.pt")
    if os.path.exists(state_path):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        st = torch.load(state_path, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model.decoder, load_file(os.path.join(args.out, "latest", "adapter_model.safetensors")))
        opt.load_state_dict(st["opt"])
        epoch0 = int(st["epoch"])
        print(f"[resume] from epoch {epoch0}", flush=True)

    # ---------- policy pieces ----------
    def guided_v(x, t, cond):
        dtype = cond["ctx2"].dtype
        xx = torch.cat([x, x], 0).to(dtype)
        tt = torch.full((xx.shape[0],), t, device=xx.device, dtype=dtype)
        out = model.decoder(hidden_states=xx, timestep=tt, timestep_r=tt, attention_mask=cond["attn2"],
                            encoder_hidden_states=cond["enc2"], encoder_attention_mask=cond["enc_m2"],
                            context_latents=cond["ctx2"], use_cache=False,
                            past_key_values=EncoderDecoderCache(DynamicCache(), DynamicCache()))
        vc, vu = out[0].chunk(2)
        return apg_forward(pred_cond=vc, pred_uncond=vu, guidance_scale=args.guidance,
                           momentum_buffer=None, dims=[1]).float()

    def sub_cond(cond, sl, G):
        """Rows sl of a CFG-doubled condition dict ([cond rows; uncond rows], 2G rows)."""
        if sl.start == 0 and sl.stop == G:
            return cond
        return {k: torch.cat([v[:G][sl], v[G:][sl]], 0) for k, v in cond.items()}

    def sde_mean_std(x, v, j):
        t, tn = ts[j], ts[j + 1]
        dt = tn - t
        s = args.noise_level * math.sqrt(t / (1.0 - (ts[1] if t >= 1.0 else t)))
        mean = x * (1 + s ** 2 / (2 * t) * dt) + v * (1 + s ** 2 * (1 - t) / (2 * t)) * dt
        return mean, s * math.sqrt(-dt)

    def logp_elem(xn, mean, std):
        """Per-element Gaussian log-likelihood (B, T, C)."""
        return -((xn - mean) ** 2) / (2 * std ** 2) - math.log(std) - 0.5 * math.log(2 * math.pi)

    def logp_of(xn, mean, std):
        lp = logp_elem(xn, mean, std)
        return lp.mean(dim=tuple(range(1, lp.ndim)))

    def seg_logp(lpe):
        """(B, T, C) per-element log-likelihoods -> (B, K) float64 per-segment means (frame mean of
        channel means; float64 so the matmul is exact, not TF32)."""
        return lpe.mean(2).double() @ SEG["M"]

    CAP = {"mode": None}
    orig_generate_audio = model.generate_audio

    def sde_generate_audio(**kw):
        if CAP["mode"] != "sde":
            return orig_generate_audio(**kw)
        if float(kw.get("audio_cover_strength", 1.0)) < 1.0 or kw.get("cover_noise_strength", 0.0) \
                or kw.get("repaint_mask") is not None or kw.get("retake_variance", 0.0):
            raise RuntimeError("DDPO sampler supports plain text2music only")
        t0 = time.time()
        src = kw["src_latents"]
        attn = kw.get("attention_mask")
        if attn is None:
            attn = torch.ones(src.shape[0], src.shape[1], device=src.device, dtype=src.dtype)
        enc, enc_m, ctx = model.prepare_condition(
            text_hidden_states=kw["text_hidden_states"], text_attention_mask=kw["text_attention_mask"],
            lyric_hidden_states=kw["lyric_hidden_states"], lyric_attention_mask=kw["lyric_attention_mask"],
            refer_audio_acoustic_hidden_states_packed=kw["refer_audio_acoustic_hidden_states_packed"],
            refer_audio_order_mask=kw["refer_audio_order_mask"], hidden_states=src, attention_mask=attn,
            silence_latent=kw.get("silence_latent"), src_latents=src, chunk_masks=kw["chunk_masks"],
            is_covers=kw["is_covers"], precomputed_lm_hints_25Hz=kw.get("precomputed_lm_hints_25Hz"),
            audio_codes=kw.get("audio_codes"))
        cond = {"enc2": torch.cat([enc, model.null_condition_emb.expand_as(enc)], 0),
                "enc_m2": torch.cat([enc_m, enc_m], 0), "ctx2": torch.cat([ctx, ctx], 0),
                "attn2": torch.cat([attn, attn], 0)}
        x = model.prepare_noise(ctx, kw.get("seed")).float()
        xs, lps = [x], []
        for j in range(args.steps):
            mean, std = sde_mean_std(x, guided_v(x, ts[j], cond), j)
            x = mean + std * torch.randn_like(mean)
            lps.append(logp_of(x, mean, std))
            xs.append(x)
        CAP["out"] = {"cond": cond, "xs": torch.stack(xs, 1), "logp": torch.stack(lps, 1)}
        dtc = time.time() - t0
        return {"target_latents": x.to(src.dtype),
                "time_costs": {"encoder_time_cost": 0.0, "diffusion_time_cost": dtc,
                               "diffusion_per_step_time_cost": dtc / args.steps, "total_time_cost": dtc}}

    model.generate_audio = sde_generate_audio

    def gen(caption, seeds, steps):
        params = GenerationParams(
            task_type="text2music", caption=caption, lyrics="[Instrumental]", instrumental=True,
            duration=args.duration, inference_steps=steps, guidance_scale=args.guidance, shift=args.shift,
            seed=seeds[0], thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False)
        config = GenerationConfig(batch_size=len(seeds), use_random_seed=False, seeds=list(seeds), audio_format="wav")
        res = generate_music(dit, None, params, config, save_dir=None)
        if not res.success or len(res.audios) != len(seeds):
            raise RuntimeError(f"generation failed: {res.error}")
        return [a["tensor"] for a in res.audios], int(res.audios[0].get("sample_rate", 48000))

    def detach_clone(o):
        if isinstance(o, dict):
            return {k: detach_clone(v) for k, v in o.items()}
        return o.clone()  # outside inference_mode -> a normal tensor usable in autograd

    def save(tag):
        d = os.path.join(args.out, tag)
        model.decoder.save_pretrained(d)
        torch.save({"opt": opt.state_dict(), "epoch": epoch}, os.path.join(d, "state.pt"))
        if tag != "latest":
            open(os.path.join(d, "DONE"), "w").write(f"{epoch}\n")

    def evaluate():
        CAP["mode"] = None
        rows, t0 = [], time.time()
        adir = os.path.join(args.out, "eval_audio", f"ep{epoch:04d}")
        os.makedirs(adir, exist_ok=True)
        os.makedirs(os.path.join(args.out, "eval_emb"), exist_ok=True)
        embs, owners, idx, wins = [], [], [], []
        for pi, p in enumerate(val_prompts):
            seeds = [seed_of(pi, k) for k in range(args.eval_seeds)]
            wavs, sr = gen(p["caption"], seeds, args.eval_steps)
            s = sc(wavs, sr, [p["caption"]] * len(wavs))
            if TEMP:
                wins.append(temporal_reward(args.temporal_reward, sc, [to_mono(w) for w in wavs], sr,
                                            args.local_win, args.local_hop, W_win))
            embs.append(sc.last_emb["emb"])
            owners.append(sc.last_emb["owner"] + len(rows))
            idx += [(pi, k) for k in range(len(wavs))]
            rows += [{key: float(s[key][j]) for key in KEYS} for j in range(len(wavs))]
            if pi < 4:
                sf.write(os.path.join(adir, f"{pi:02d}_{p['ytid']}.wav"), wavs[0].float().numpy().T, sr,
                         subtype="PCM_16")
        extra = {"win_r": np.concatenate(wins).astype(np.float32)} if TEMP else {}
        np.savez(os.path.join(args.out, "eval_emb", f"ep{epoch:04d}.npz"), emb=np.concatenate(embs),
                 owner=np.concatenate(owners), idx=np.array(idx),
                 **{key: np.array([r[key] for r in rows], np.float32) for key in KEYS}, **extra)
        rec = {"epoch": epoch, "n": len(rows), "wall_s": round(time.time() - t0, 1)}
        for key in KEYS:
            v = np.array([r[key] for r in rows])
            rec[key] = round(float(v.mean()), 5)
            rec[key + "_se"] = round(float(v.std(ddof=1) / math.sqrt(len(v))), 5)
        if TEMP:
            wr = extra["win_r"].astype(np.float64)
            rec["win_r"] = [round(float(x), 5) for x in wr.mean(0)]
            rec["win_mean"] = round(float(wr.mean()), 5)
            rec["win_mean_se"] = round(float(wr.mean(1).std(ddof=1) / math.sqrt(len(wr))), 5)
            rec["win_within_sd"] = round(float(wr.std(1, ddof=1).mean()), 5)  # ddof=1 like between_sd
        with open(os.path.join(args.out, "eval_log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[eval] ep={epoch} " + " ".join(f"{k}={rec[k]:+.4f}" for k in ("rm_ab", "rm_dragon", "clap_text")),
              flush=True)

    # ---------- training loop ----------
    epoch = epoch0
    rng = random.Random(args.seed * 7919 + epoch0)
    if epoch0 == 0:
        evaluate()
    deadline = t_start + 3600 * args.hours
    while epoch < args.max_epochs and not STOP["flag"]:
        if time.time() > deadline:
            STOP["why"] = "time budget"
            break
        te = time.time()
        torch.manual_seed(args.seed * 100003 + epoch)
        # 1) sample groups with the current policy
        CAP["mode"] = "sde"
        groups, allsc = [], {k: [] for k in KEYS + (["temporal"] if main_key == "temporal" else [])}
        wstat = {"win_r": [], "within_sd": [], "between_sd": [], "adv_loc": []}
        for p in rng.sample(train_prompts, args.prompts_per_epoch):
            seeds = [rng.randrange(1, 2 ** 31 - 1) for _ in range(args.group)]
            wavs, sr = gen(p["caption"], seeds, args.steps)
            out = detach_clone(CAP.pop("out"))
            assert out["xs"].shape[0] == len(wavs)
            s = sc(wavs, sr, [p["caption"]] * len(wavs))
            if TEMP:
                mono = [to_mono(w) for w in wavs]
                win_r = temporal_reward(args.temporal_reward, sc, mono, sr, args.local_win, args.local_hop, W_win)
                if main_key == "temporal":
                    s["temporal"] = win_r.mean(1).astype(np.float32)
                if not SEG:
                    T = out["xs"].shape[2]
                    M, frac = segment_matrix(T, args.duration, args.local_hop, K_seg)
                    SEG["M"] = torch.tensor(M, dtype=torch.float64, device=out["xs"].device)
                    SEG["frac"] = torch.tensor(frac, dtype=torch.float64, device=out["xs"].device)
                    SEG["frac_np"] = frac
                    print(f"[local] latent T={T} (xs {tuple(out['xs'].shape)}), frames/segment="
                          f"{np.round(frac * T).astype(int).tolist()}, wav {len(mono[0])} samples = "
                          f"{len(mono[0]) / sr:.4f}s @ {sr}", flush=True)
                wstat["win_r"].append(win_r)
                wstat["within_sd"].append(win_r.std(1, ddof=1).mean())  # ddof=1 like between_sd
                wstat["between_sd"].append(np.std(s[main_key], ddof=1))
                if LOC:
                    a = args.local_lambda * local_advantage(win_r, s[main_key], SEG["frac_np"], cover, args.adv_clip,
                                                            group_centre=args.local_centre == "double")
                    if args.local_shuffle:  # own generator: the sampling RNG streams are untouched
                        a = derange_rows(a, np.random.default_rng([args.seed, epoch, len(groups)]))
                    elif args.local_permute:  # own generator, as for --local-shuffle
                        a, _ = permute_segments(a, SEG["frac_np"], np.random.default_rng([args.seed, epoch, len(groups)]))
                    out["adv_loc"] = torch.tensor(a, dtype=torch.float64, device=out["xs"].device)
                    wstat["adv_loc"].append(a)
            for k in allsc:
                allsc[k] += s[k].tolist()
            z = []
            for key, sgn in reward_spec:
                r = sgn * torch.tensor(s[key], dtype=torch.float32, device=out["xs"].device)
                z.append((r - r.mean()) / (r.std() + 1e-4))
            out["adv"] = torch.stack(z).mean(0).clamp(-args.adv_clip, args.adv_clip)
            groups.append(out)
        CAP["mode"] = None
        t_sample = time.time() - te
        stats = {"loss": [], "approx_kl": [], "clipfrac": [], "clipfrac_first": [], "kl": [], "ratio_dev": [],
                 "sample_logp_dev": []}
        if LOC:
            # masked = share of samples whose clip-level term PPO clipped (no gradient, local term off too)
            stats |= {"loss_loc": [], "masked": [], "masked_first": [], "ratio_dev_seg": [],
                      "ratio_dev_seg_first": []}
        # 2a) old log-probs recomputed with the training-pass numerics (same params as the sampler,
        #     so this is the same policy; the inference-mode pass differs by bf16 kernel noise,
        #     which is far above clip_range=1e-4). Reference means for the KL are cached here too.
        #     bf16 results also depend on the batch shape, so this pass uses exactly the micro-batches
        #     of the update below (otherwise ratio-1 ~ 1e-2 >> clip_range from numerics alone).
        with torch.no_grad():
            for g in groups:
                G = g["xs"].shape[0]
                mb = args.micro or G
                old = torch.empty_like(g["logp"])
                mean_ref = torch.empty_like(g["xs"][:, 1:]) if args.kl_beta > 0 else None
                old_seg = g["logp"].new_empty(G, args.steps, K_seg, dtype=torch.float64) if LOC else None
                for j in range(args.steps):
                    for b0 in range(0, G, mb):
                        sl = slice(b0, min(G, b0 + mb))
                        x, xn = g["xs"][sl, j], g["xs"][sl, j + 1]
                        cnd = sub_cond(g["cond"], sl, G)
                        mean, std = sde_mean_std(x, guided_v(x, ts[j], cnd), j)
                        if LOC:
                            lpe = logp_elem(xn, mean, std)
                            old[sl, j] = lpe.mean(dim=tuple(range(1, lpe.ndim)))
                            old_seg[sl, j] = seg_logp(lpe)
                        else:
                            old[sl, j] = logp_of(xn, mean, std)
                        if mean_ref is not None:
                            with model.decoder.disable_adapter():
                                mean_ref[sl, j] = sde_mean_std(x, guided_v(x, ts[j], cnd), j)[0]
                stats["sample_logp_dev"].append(float((torch.exp(old - g["logp"]) - 1).abs().mean()))
                g["logp"] = old
                if mean_ref is not None:
                    g["mean_ref"] = mean_ref
                if LOC:
                    g["logp_seg"] = old_seg
        # 2b) DDPO-clip updates over all denoising steps
        random.Random(epoch).shuffle(groups)
        per = math.ceil(len(groups) / args.opt_steps_per_epoch)
        gnorms = []
        for o in range(0, len(groups), per):
            chunk = groups[o:o + per]
            opt.zero_grad(set_to_none=True)
            for g in chunk:
                G = g["xs"].shape[0]
                mb = args.micro or G
                for j in torch.randperm(args.steps).tolist():
                  for b0 in range(0, G, mb):
                    sl = slice(b0, min(G, b0 + mb))
                    x, xn = g["xs"][sl, j], g["xs"][sl, j + 1]
                    v = guided_v(x, ts[j], sub_cond(g["cond"], sl, G))
                    mean, std = sde_mean_std(x, v, j)
                    if LOC:
                        lpe = logp_elem(xn, mean, std)
                        lp = lpe.mean(dim=tuple(range(1, lpe.ndim)))
                    else:
                        lp = logp_of(xn, mean, std)
                    ratio = torch.exp(lp - g["logp"][sl, j])
                    adv = g["adv"][sl]
                    loss = torch.maximum(-adv * ratio,
                                         -adv * ratio.clamp(1 - args.clip_range, 1 + args.clip_range)).mean()
                    if LOC:
                        active = ppo_active(adv, ratio, args.clip_range).double()  # the clip-level trust region
                        loss_loc, r_seg = local_loss(seg_logp(lpe), g["logp_seg"][sl, j], g["adv_loc"][sl],
                                                     SEG["frac"], active)
                        loss = loss + loss_loc
                        with torch.no_grad():
                            msk = float(1 - active.mean())
                            rds = float((r_seg - 1).abs().mean())
                            stats["loss_loc"].append(float(loss_loc))
                            stats["masked"].append(msk)
                            stats["ratio_dev_seg"].append(rds)
                            if o == 0:
                                stats["masked_first"].append(msk)
                                stats["ratio_dev_seg_first"].append(rds)
                    if args.kl_beta > 0:
                        kl = (((mean - g["mean_ref"][sl, j]) ** 2).mean(dim=(1, 2)) / (2 * std ** 2)).mean()
                        loss = loss + args.kl_beta * kl
                        stats["kl"].append(float(kl))
                    (loss * (len(x) / G) / (args.steps * len(chunk))).backward()
                    with torch.no_grad():
                        d = lp - g["logp"][sl, j]
                        cf = float(((ratio - 1).abs() > args.clip_range).float().mean())
                        stats["loss"].append(float(loss))
                        stats["approx_kl"].append(float(0.5 * (d ** 2).mean()))
                        stats["clipfrac"].append(cf)
                        if o == 0:
                            stats["clipfrac_first"].append(cf)
                        stats["ratio_dev"].append(float((ratio - 1).abs().mean()))
            gnorms.append(float(torch.nn.utils.clip_grad_norm_(lora_params, args.max_grad_norm)))
            opt.step()
        epoch += 1
        rec = {"epoch": epoch, "wall_h": round((time.time() - t_start) / 3600, 3),
               "epoch_s": round(time.time() - te, 1), "sample_s": round(t_sample, 1),
               "grad_norm": round(float(np.mean(gnorms)), 4),
               "mem_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
        rec |= {k: round(float(np.mean(v)), 6) for k, v in stats.items() if v}
        rec |= {f"train_{k}": round(float(np.mean(v)), 5) for k, v in allsc.items()}
        rec["train_reward_std"] = round(float(np.std(allsc[main_key])), 5)
        if TEMP:
            rec["train_win_r"] = [round(float(x), 5) for x in np.concatenate(wstat["win_r"]).mean(0)]
            rec["win_within_sd"] = round(float(np.mean(wstat["within_sd"])), 5)
            rec["win_between_sd"] = round(float(np.mean(wstat["between_sd"])), 5)
            if LOC:
                rec["adv_loc_rms"] = round(float(np.sqrt(np.mean(np.concatenate(wstat["adv_loc"]) ** 2))), 5)
        with open(os.path.join(args.out, "train_log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[ep {epoch}] {rec['epoch_s']}s R={rec['train_' + main_key]:+.4f} "
              f"dragon={rec['train_rm_dragon']:+.4f} clap={rec['train_clap_text']:.4f} "
              f"kl~{rec.get('approx_kl', 0):.2e} clip={rec.get('clipfrac', 0):.3f} gn={rec['grad_norm']:.3f} "
              f"mem={rec['mem_gib']}G", flush=True)
        del groups
        if epoch % args.save_every == 0:
            save(f"ckpt_ep{epoch:04d}")
        save("latest")
        if epoch % args.eval_every == 0 and not STOP["flag"]:
            evaluate()
    if epoch % args.save_every != 0:
        save(f"ckpt_ep{epoch:04d}")
    save("latest")
    if epoch % args.eval_every != 0 and not STOP["flag"]:
        evaluate()
    status = "YIELDED" if STOP["flag"] and STOP["why"].startswith("signal") else "FINISHED"
    open(os.path.join(args.out, status), "w").write(f"epoch={epoch} why={STOP['why'] or 'max epochs'}\n")
    print(f"[{status}] epoch={epoch} why={STOP['why'] or 'max epochs'} wall={(time.time() - t_start) / 3600:.2f}h",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
