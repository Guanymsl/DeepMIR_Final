#!/usr/bin/env python3
"""DDPO (Black et al., ICLR 2024) with LoRA for ACE-Step 1.5 (flow matching), MusicCaps prompts.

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
    args = ap.parse_args()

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
    from scorers import KEYS, Scorers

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
    assert all(k in KEYS for k in reward_keys), reward_keys
    # rm_dragon (DRAGON-recipe RM v4) is live only with a head (env DRAGON_HEAD); otherwise it is NaN
    assert "rm_dragon" not in reward_keys or sc.dragon is not None, "--reward rm_dragon needs DRAGON_HEAD"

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

    def logp_of(xn, mean, std):
        lp = -((xn - mean) ** 2) / (2 * std ** 2) - math.log(std) - 0.5 * math.log(2 * math.pi)
        return lp.mean(dim=tuple(range(1, lp.ndim)))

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
        embs, owners, idx = [], [], []
        for pi, p in enumerate(val_prompts):
            seeds = [seed_of(pi, k) for k in range(args.eval_seeds)]
            wavs, sr = gen(p["caption"], seeds, args.eval_steps)
            s = sc(wavs, sr, [p["caption"]] * len(wavs))
            embs.append(sc.last_emb["emb"])
            owners.append(sc.last_emb["owner"] + len(rows))
            idx += [(pi, k) for k in range(len(wavs))]
            rows += [{key: float(s[key][j]) for key in KEYS} for j in range(len(wavs))]
            if pi < 4:
                sf.write(os.path.join(adir, f"{pi:02d}_{p['ytid']}.wav"), wavs[0].float().numpy().T, sr,
                         subtype="PCM_16")
        np.savez(os.path.join(args.out, "eval_emb", f"ep{epoch:04d}.npz"), emb=np.concatenate(embs),
                 owner=np.concatenate(owners), idx=np.array(idx),
                 **{key: np.array([r[key] for r in rows], np.float32) for key in KEYS})
        rec = {"epoch": epoch, "n": len(rows), "wall_s": round(time.time() - t0, 1)}
        for key in KEYS:
            v = np.array([r[key] for r in rows])
            rec[key] = round(float(v.mean()), 5)
            rec[key + "_se"] = round(float(v.std(ddof=1) / math.sqrt(len(v))), 5)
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
        groups, allsc = [], {k: [] for k in KEYS}
        for p in rng.sample(train_prompts, args.prompts_per_epoch):
            seeds = [rng.randrange(1, 2 ** 31 - 1) for _ in range(args.group)]
            wavs, sr = gen(p["caption"], seeds, args.steps)
            out = detach_clone(CAP.pop("out"))
            assert out["xs"].shape[0] == len(wavs)
            s = sc(wavs, sr, [p["caption"]] * len(wavs))
            for k in KEYS:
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
                for j in range(args.steps):
                    for b0 in range(0, G, mb):
                        sl = slice(b0, min(G, b0 + mb))
                        x, xn = g["xs"][sl, j], g["xs"][sl, j + 1]
                        cnd = sub_cond(g["cond"], sl, G)
                        mean, std = sde_mean_std(x, guided_v(x, ts[j], cnd), j)
                        old[sl, j] = logp_of(xn, mean, std)
                        if mean_ref is not None:
                            with model.decoder.disable_adapter():
                                mean_ref[sl, j] = sde_mean_std(x, guided_v(x, ts[j], cnd), j)[0]
                stats["sample_logp_dev"].append(float((torch.exp(old - g["logp"]) - 1).abs().mean()))
                g["logp"] = old
                if mean_ref is not None:
                    g["mean_ref"] = mean_ref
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
                    lp = logp_of(xn, mean, std)
                    ratio = torch.exp(lp - g["logp"][sl, j])
                    adv = g["adv"][sl]
                    loss = torch.maximum(-adv * ratio,
                                         -adv * ratio.clamp(1 - args.clip_range, 1 + args.clip_range)).mean()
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
        rec["train_reward_std"] = round(float(np.std(allsc[reward_keys[0]])), 5)
        with open(os.path.join(args.out, "train_log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[ep {epoch}] {rec['epoch_s']}s R={rec['train_' + reward_keys[0]]:+.4f} "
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
