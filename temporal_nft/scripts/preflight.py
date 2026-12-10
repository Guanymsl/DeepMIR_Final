"""Actual GPU gates. Results are diagnostic, not evidence of musical improvement."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from tnft.runtime import ROOT, GCCA, json_write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["sampling", "reward", "nft"], required=True)
    ap.add_argument("--config",default=str(ROOT / "configs/pilot.json"))
    ap.add_argument("--suite",default="")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out = ROOT / ("results/preflight" + ("_"+args.suite if args.suite else "")) / args.task
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    started = time.time()
    report = {"task": args.task, "gpu": torch.cuda.get_device_name(), "duration": cfg["duration"], "guidance":cfg["guidance"]}
    if args.task == "reward":
        from gcca.reward_model.scorer import RewardScorer
        import soundfile as sf
        scorer = RewardScorer(GCCA / cfg["reward_checkpoint"], expected_sha256=cfg["reward_checkpoint_sha256"])
        # Existing 30s generation; never zero-pad 10s training audio to pretend it is 30s.
        deepmir = Path(os.environ.get("DEEPMIR_ROOT", GCCA.parent / "deepmir"))
        paths = sorted((deepmir / "runs/eval/base30/audio").glob("*_k0.wav"))
        if not paths:
            raise RuntimeError("No existing 30s base audio found")
        audio, sr = sf.read(paths[0], always_2d=True, dtype="float32")
        wave = torch.from_numpy(audio.T.copy())
        assert abs(wave.shape[-1] / sr - cfg["duration"]) < .1
        variants = {"original":wave, "silence":torch.zeros_like(wave)}
        bad = wave.clone(); bad[:, 10*sr:11*sr] = 0
        variants["mute_second_11"] = bad
        report["source"] = paths[0].name
        report["rm_sha256"] = scorer.sha256
        report["scores"] = {}
        for name, x in variants.items():
            r, R, mask = scorer.score_audio(x, sr)
            assert r.shape == (30,) and bool(mask.all()) and torch.isfinite(r).all()
            report["scores"][name] = {"R": R, "r": r.tolist(), "mask": mask.tolist()}
        # Variable-length inference checks valid bins, rather than padding labels.
        r, R, mask = scorer.score_audio(wave[:, :int(7.3*sr)], sr)
        assert len(r) == 8 and mask.any()
        report["partial_7_3s"] = {"bins":len(r), "mask":mask.tolist(), "R":R}
    else:
        from tnft.generator import NFTGenerator
        from tnft.objective import nft_loss
        gen = NFTGenerator(cfg)
        prompts = json.loads((GCCA / "data/manifests/prompts/pilot_val.json").read_text())
        p = prompts[0]
        seed = 20261210
        clean, cond, audio = gen.sample(p["caption"], [seed])
        import soundfile as sf
        wave, sr = audio[0]
        sf.write(out / "base.wav", wave.T.numpy(), sr, subtype="PCM_16")
        torch.save({"clean":clean,"cond":cond,"caption":p["caption"],"seed":seed}, out / "sample.pt")
        assert clean.ndim == 3 and clean.shape[0] == 1 and torch.isfinite(clean).all()
        report.update(caption=p["caption"], seed=seed, latent_shape=list(clean.shape),
                      sample_rate=sr, samples=wave.shape[-1], duration_actual=wave.shape[-1]/sr,
                      latent_rate=clean.shape[1]/(wave.shape[-1]/sr), sampler="stock Euler ODE + default APG momentum")
        assert abs(report["duration_actual"] - cfg["duration"]) < .1
        if args.task == "sampling":
            clean2, _, audio2 = gen.sample(p["caption"], [seed])
            err = float((clean-clean2).abs().max())
            report["repeat_latent_max_abs"] = err
            report["repeat_audio_max_abs"] = float((audio2[0][0]-wave).abs().max())
            assert err <= 1e-5, report
        else:
            x0 = clean.to("cuda")
            t = torch.tensor([.5],device="cuda")
            noise = torch.randn_like(x0)
            xt = (1-t[:,None,None])*x0 + t[:,None,None]*noise
            with torch.no_grad():
                with gen.use_state(gen.old_state): old = gen.velocity(xt,t,cond).detach()
                with gen.use_state(gen.reference_state): ref = gen.velocity(xt,t,cond).detach()
            current = gen.velocity(xt,t,cond)
            w = torch.tensor([.7],device="cuda")
            # Equality checks scalar-vs-broadcast forward, gradients, and AdamW step.
            loss, diag = nft_loss(current,old,ref,x0,xt,t,w)
            expanded, _ = nft_loss(current,old,ref,x0,xt,t,w[:,None].expand(1,clean.shape[1]))
            assert torch.allclose(loss, expanded, atol=1e-10, rtol=1e-8)
            grads1 = torch.autograd.grad(loss,gen.lora_params,retain_graph=True)
            grads2 = torch.autograd.grad(expanded,gen.lora_params)
            grad_error = max(float((a-b).abs().max()) for a,b in zip(grads1,grads2))
            assert grad_error <= 1e-7, grad_error
            before = gen.capture()
            optimizer = torch.optim.AdamW(gen.lora_params,lr=cfg["learning_rate"])
            optimizer.zero_grad()
            for p0,g0 in zip(gen.lora_params,grads1): p0.grad = g0.clone()
            torch.nn.utils.clip_grad_norm_(gen.lora_params,1.)
            optimizer.step()
            after_scalar = gen.capture()
            gen.assign(before)
            optimizer2 = torch.optim.AdamW(gen.lora_params,lr=cfg["learning_rate"])
            optimizer2.zero_grad()
            for p0,g0 in zip(gen.lora_params,grads2): p0.grad = g0.clone()
            torch.nn.utils.clip_grad_norm_(gen.lora_params,1.)
            optimizer2.step()
            after_temporal = gen.capture()
            update_error = max(float((after_scalar[n]-after_temporal[n]).abs().max()) for n in after_scalar)
            delta = sum(float((after_scalar[n]-before[n]).square().sum()) for n in before)**.5
            assert update_error <= 1e-7 and delta > 0
            frozen_base = [n for n,p0 in gen.model.named_parameters() if p0.requires_grad and "lora_" not in n]
            assert not frozen_base
            assert all(torch.equal(v,gen.reference_state[n]) for n,v in before.items())
            report.update(loss=float(loss.detach()), gradient_max_error=grad_error,
                optimizer_update_max_error=update_error, lora_update_l2=delta,
                trainable_parameters=sum(p.numel() for p in gen.lora_params),
                lora_dtypes=sorted({str(p.dtype) for p in gen.lora_params}),
                trainable_base_parameters=frozen_base)
            report.update({k:float(v) for k,v in diag.items()})
    report["elapsed_seconds"] = time.time()-started
    report["peak_vram_gib"] = torch.cuda.max_memory_allocated()/2**30
    report["passed"] = True
    json_write(out / "result.json",report)
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
