"""Independent microbatch replay with the NFT objective and no model or dataset download."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import time

import torch

from train import batch_credit, noise_seed, timestep_seed
from tnft.credit import credit_weights, frame_map, frame_mass
from tnft.objective import nft_loss


def replay_inputs(prompts, timesteps, sampler_steps, round_index, device, dtype):
    group, bins, frames, channels = 4, 11, 22, 8
    rng = torch.Generator().manual_seed(1203 + round_index)
    reward = torch.randn(prompts, group, bins, generator=rng, dtype=torch.float64)
    reward *= torch.arange(1, prompts + 1, dtype=reward.dtype)[:, None, None]
    mask = torch.ones_like(reward, dtype=torch.bool)
    mask[0, 1, -2:] = False
    mass = frame_mass(bins, frames, duration=bins, bin_seconds=1).expand_as(reward)
    cfg = dict(mapping="clip", adv_clip=5., lambda_local=1., batch_std="raw")
    if prompts == 1:
        weights, _ = credit_weights(reward[0], mask[0], mass[0], method="double_centered",
                                    strength=1., adv_clip=5., mapping="clip")
        weights = weights.unsqueeze(0)
    else:
        weights, _ = batch_credit(reward, mask, mass, cfg, "double_centered", "none", [0] * prompts)
    songs = []
    global_rng = torch.random.get_rng_state()
    for b in range(prompts):
        mapped, valid = frame_map(weights[b], frames, bins, mask[b], bin_seconds=1)
        for k in range(group):
            clean = torch.randn(1, frames, channels, generator=rng, dtype=dtype)
            j_rng = torch.Generator().manual_seed(timestep_seed(42, round_index, b, k, prompts))
            js = torch.randperm(sampler_steps, generator=j_rng)[:timesteps].tolist()
            seeds = [noise_seed(42, round_index, b, k, j, prompts) for j in js]
            noises = [torch.randn(clean.shape, dtype=dtype, generator=torch.Generator().manual_seed(s))
                      for s in seeds]
            ts = torch.tensor([(j + 1) / (sampler_steps + 1) for j in js], dtype=dtype)
            tensors = clean, torch.cat(noises), ts, mapped[k:k + 1].to(dtype), valid[k:k + 1]
            songs.append(tuple(x.to(device) for x in tensors))
    if not torch.equal(global_rng, torch.random.get_rng_state()):
        raise RuntimeError("Per-evaluation seeding leaked into the global RNG")
    return songs


def microbatch_step(model, old, ref, opt, songs, microbatch):
    total = sum(song[2].numel() for song in songs)
    losses, deviations = [], []
    opt.zero_grad(set_to_none=True)
    for clean, noises, ts, weight, valid in songs:
        for first in range(0, len(ts), microbatch):
            t = ts[first:first + microbatch]
            n = len(t)
            x0 = clean.expand(n, -1, -1)
            tv = t[:, None, None]
            xt = (1 - tv) * x0 + tv * noises[first:first + n]
            loss, metrics = nft_loss(xt @ model, xt @ old, xt @ ref, x0, xt, t,
                                     weight.expand(n, -1), beta=.7, reference_coefficient=1e-3,
                                     frame_valid=valid.expand(n, -1))
            # Each call reduces its own mean. A short final chunk has a smaller share.
            contribution = loss * (n / total)
            contribution.backward()
            losses.append(contribution.detach())
            deviations.append(metrics["reference_deviation"] * (n / total))
    loss, deviation = torch.stack(losses).sum(), torch.stack(deviations).sum()
    if not torch.isfinite(loss) or not torch.isfinite(model.grad).all():
        raise RuntimeError("Nonfinite objective")
    grad = model.grad.detach().clone()
    torch.nn.utils.clip_grad_norm_([model], .2)
    opt.step()
    with torch.no_grad():
        old = old.mul(.1).add(model, alpha=.9)
    return (loss, deviation, grad), old


def end_to_end(inputs, microbatch, device, dtype, restore=False):
    initial = torch.arange(64, device=device, dtype=dtype).reshape(8, 8).div(80)
    model = torch.nn.Parameter(initial.clone())
    ref, old = initial * .7, initial * .85
    opt = torch.optim.AdamW([model], lr=1e-4)
    evidence = {}
    torch.manual_seed(23)
    for step, songs in enumerate(inputs):
        expected_rng = torch.random.get_rng_state()
        expected_device_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        (loss, dev, gradient), old = microbatch_step(model, old, ref, opt, songs, microbatch)
        if not torch.equal(torch.random.get_rng_state(), expected_rng):
            raise RuntimeError("Training changed the CPU RNG stream")
        if expected_device_rng is not None and not torch.equal(torch.cuda.get_rng_state(device), expected_device_rng):
            raise RuntimeError("Training changed the device RNG stream")
        evidence.update({f"{step}/{name}": tensor.detach().cpu().clone()
                         for name, tensor in (("loss", loss), ("ref_deviation", dev), ("grad", gradient),
                                              ("parameter", model), ("old", old),
                                              ("adam_m", opt.state[model]["exp_avg"]),
                                              ("adam_v", opt.state[model]["exp_avg_sq"]))})
        if restore and step == 0:
            with BytesIO() as f:
                torch.save(dict(current=model.detach(), old=old, optimizer=opt.state_dict(),
                                rng=expected_rng, device_rng=expected_device_rng, updates=1), f)
                f.seek(0)
                state = torch.load(f, map_location="cpu", weights_only=True)
            assert state["updates"] == 1
            model = torch.nn.Parameter(state["current"].to(device))
            old = state["old"].to(device)
            opt = torch.optim.AdamW([model], lr=1e-4)
            opt.load_state_dict(state["optimizer"])
            torch.random.set_rng_state(state["rng"])
            if state["device_rng"] is not None:
                torch.cuda.set_rng_state(state["device_rng"], device)
    return evidence


def audit(device, dtype):
    torch.set_num_threads(1)
    tolerances = (1e-11, 1e-10) if dtype == torch.float64 else (2e-7, 2e-5)
    outputs = {}
    for name, prompts, times, steps, sizes in (("R0", 1, 4, 50, (1, 2, 4)),
                                               ("R2", 8, 39, 40, (1, 2, 4, 8, 16))):
        rounds = [replay_inputs(prompts, times, steps, i, device, dtype) for i in range(2)]
        runs = {}
        reference = end_to_end(rounds, 1, device, dtype)
        for size in sizes:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            observed = end_to_end(rounds, size, device, dtype)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            resume = end_to_end(rounds, size, device, dtype, restore=True)
            errors = {}
            for key, baseline in reference.items():
                torch.testing.assert_close(observed[key], baseline, atol=tolerances[0], rtol=tolerances[1])
                torch.testing.assert_close(resume[key], observed[key], atol=0, rtol=0)
                metric = key.split("/", 1)[1]
                err = float((observed[key] - baseline).abs().max())
                errors[metric] = max(err, errors.get(metric, 0.))
            runs[size] = {"seconds_two_synthetic_updates": elapsed, "max_abs_error": errors,
                          "resume_bit_exact": True,
                          "peak_replay_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
                          if device.type == "cuda" else None}
        outputs[name] = runs
    return {"scope": "synthetic decoder and rewards, production NFT objective and credit mapping",
            "device": str(device), "dtype": str(dtype), "abs_rtol": tolerances, "profiles": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(torch.device(args.device), torch.float32 if args.device == "cuda" else torch.float64)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
