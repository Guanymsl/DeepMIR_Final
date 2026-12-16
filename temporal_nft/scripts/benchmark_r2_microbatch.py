"""Paired ACE-Step R2 timing, numerical parity, and restart on an isolated Slurm GPU."""

import argparse
import copy
from dataclasses import dataclass, replace
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import pickle
from statistics import mean, median
import subprocess
from threading import Event, Thread
import time

import torch

from train import aggregate, batch_credit, noise_seed, placebo_seed, restore_rng, rng_state
from train import round_prompts, seed_for, source_hash, timestep_seed
from tnft.credit import frame_map, frame_mass
from tnft.objective import nft_loss
from tnft.reward import make_reward
from tnft.runtime import GCCA, json_write


@dataclass
class Song:
    clean: torch.Tensor
    cond: dict
    weights: torch.Tensor
    mask: torch.Tensor
    timesteps: tuple
    noise_seeds: tuple


def adam(gen, cfg, opt_state):
    opt = torch.optim.AdamW(gen.lora_params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    opt.load_state_dict(copy.deepcopy(opt_state))
    return opt


def reset(gen, cfg, state):
    gen.assign(state["current"])
    gen.old_state = {name: tensor.clone() for name, tensor in state["old"].items()}
    restore_rng(state["rng"])
    return adam(gen, cfg, state["optimizer"])


def collect_round(gen, reward, cfg, prompts, schedule, update):
    batch, group = cfg["prompts_per_update"], cfg["group_size"]
    chosen = round_prompts(prompts, schedule, update, batch)
    packs, scores, masks = [], [], []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for b, prompt in enumerate(chosen):
        pack, rows, valid = [], [], []
        for k in range(group):
            seed = seed_for(cfg["seed"], update, prompt["example_id"], k)
            clean, cond, audios = gen.sample(prompt["caption"], [seed])
            audio, sr = audios[0]
            if clean.shape[0] != 1 or audio.shape[-1] != int(cfg["duration"] * sr):
                raise ValueError("Expected one complete waveform and cached latent per sample")
            ratings = reward(audio[None], sample_rate=sr)
            rows.append(ratings.values[0])
            valid.append(ratings.mask[0])
            ts_rng = torch.Generator().manual_seed(timestep_seed(cfg["seed"], update, b, k, batch))
            js = torch.randperm(cfg["steps"], generator=ts_rng)[:cfg["train_timesteps_per_sample"]].tolist()
            pack.append((clean, cond, tuple(float(gen.ts[j]) for j in js),
                         tuple(noise_seed(cfg["seed"], update, b, k, j, batch) for j in js)))
        r, m = aggregate(torch.stack(rows), torch.stack(valid), cfg["credit_resolution_seconds"])
        scores.append(r)
        masks.append(m)
        packs.append(pack)
    r, mask = torch.stack(scores), torch.stack(masks)
    frames = [pack[0][0].shape[1] for pack in packs]
    mass = torch.stack([frame_mass(r.shape[-1], f, duration=cfg["duration"],
                                   bin_seconds=cfg["credit_resolution_seconds"]).expand_as(r[b])
                        for b, f in enumerate(frames)])
    weights, credit = batch_credit(r, mask, mass, cfg, cfg["method"], cfg["placebo"],
                                   [placebo_seed(cfg["seed"], update, p["example_id"], batch) for p in chosen])
    songs = []
    for b, pack in enumerate(packs):
        fw, valid = frame_map(weights[b], frames[b], cfg["duration"], mask[b],
                              bin_seconds=cfg["credit_resolution_seconds"])
        for k, (clean, cond, ts, seeds) in enumerate(pack):
            songs.append(Song(clean, cond, fw[k:k+1], valid[k:k+1], ts, seeds))
    torch.cuda.synchronize()
    return songs, rng_state(), time.perf_counter() - start, float(credit["global_reward"].mean())


def conditioning_for_batch(cond, count, device):
    moved = {}
    for key, tensor in cond.items():
        if tensor.ndim < 1 or tensor.shape[0] != 1:
            raise ValueError(f"Expected one conditioning row, field {key}")
        moved[key] = tensor.expand(count, *tensor.shape[1:]).contiguous().to(device)
    return moved


def velocity_terms(gen, song, clean, cond, first, n, device):
    t = torch.tensor(song.timesteps[first:first+n], dtype=torch.float32, device=device)
    noises = [torch.randn(clean.shape, generator=torch.Generator(device=device).manual_seed(key), device=device)
              for key in song.noise_seeds[first:first+n]]
    x0 = clean.expand(n, -1, -1)
    tv = t[:, None, None]
    xt = (1-tv)*x0 + tv*torch.cat(noises)
    with torch.no_grad():
        with gen.use_state(gen.old_state):
            old = gen.velocity(xt, t, cond).detach()
        with gen.use_state(gen.reference_state):
            ref = gen.velocity(xt, t, cond).detach()
    return gen.velocity(xt, t, cond), old, ref, x0, xt, t


def train_round(gen, cfg, opt, songs, microbatch, step, *, device="cuda", deadline=None,
                capture_gradient=False):
    """Exactly one clip, AdamW call and old-policy update after all terms."""
    total = sum(len(s.timesteps) for s in songs)
    if not total or any(len(s.timesteps) != len(s.noise_seeds) for s in songs):
        raise ValueError("Incomplete timestep/noise replay")
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    sync()
    start = time.perf_counter()
    losses, deviations = [], []
    opt.zero_grad(set_to_none=True)
    for song in songs:
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("Benchmark stopped before an incomplete update could be applied")
        clean = song.clean.to(device)
        base_cond = conditioning_for_batch(song.cond, 1, device)
        for first in range(0, len(song.timesteps), microbatch):
            n = min(microbatch, len(song.timesteps)-first)
            cond = conditioning_for_batch(base_cond, n, device)
            terms = velocity_terms(gen, song, clean, cond, first, n, device)
            w = song.weights.to(device).expand(n, -1)
            mask = song.mask.to(device).expand(n, -1)
            loss, info = nft_loss(*terms, w, beta=cfg["nft_beta"], adv_clip=cfg["adv_clip"],
                                  reference_coefficient=cfg["reference_coefficient"], frame_valid=mask)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite R2 loss")
            (loss * n / total if n > 1 else loss / total).backward()
            losses.append(float(loss.detach()) * n)
            deviations.append(float(info["reference_deviation"]) * n)
            del terms, loss, info
    sync()
    backward_end = time.perf_counter()
    raw_grad = cpu_flat([p.grad for p in gen.lora_params]) if capture_gradient else None
    optimizer_start = time.perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(gen.lora_params, cfg["max_grad_norm"])
    if not torch.isfinite(norm):
        raise RuntimeError("Nonfinite R2 gradient")
    opt.step()
    decay = gen.update_old(step, cfg["old_decay_type"])
    sync()
    end = time.perf_counter()
    row = dict(loss=sum(losses)/total, reference_deviation=sum(deviations)/total,
               preclip_gradient_norm=float(norm), old_decay=float(decay), terms=total,
               forward_backward_s=backward_end-start, optimizer_s=end-optimizer_start)
    return row, raw_grad


def read_util(period=1.):
    stop, readings = Event(), []
    def poll():
        while not stop.is_set():
            try:
                value = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True, timeout=2, stderr=subprocess.DEVNULL).splitlines()
                if len(value) == 1:
                    readings.append(int(value[0]))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stop.wait(period)
    monitor = Thread(target=poll, daemon=True)
    monitor.start()
    return stop, monitor, readings


def cpu_flat(tensors):
    return torch.cat([t.detach().reshape(-1).to("cpu", torch.float64) for t in tensors])


def vector_error(candidate, reference):
    xnorm, ynorm = candidate.norm(), reference.norm()
    diff = (candidate-reference).norm()
    cosine = (candidate.dot(reference)/(xnorm*ynorm)).clamp(-1, 1) if xnorm > 0 and ynorm > 0 else None
    return {"relative_l2": float(diff/ynorm) if ynorm else None,
            "absolute_l2": float(diff), "cosine": float(cosine) if cosine is not None else None}


def capture_trial(gen, cfg, state, songs, noise_rng, mb, prep_s, deadline):
    opt = reset(gen, cfg, state)
    restore_rng(noise_rng)
    torch.cuda.reset_peak_memory_stats()
    stop, monitor, readings = read_util()
    try:
        row, grad = train_round(gen, cfg, opt, songs, mb, state["updates"]+1, deadline=deadline,
                                capture_gradient=True)
    finally:
        stop.set()
        monitor.join(timeout=3)
    current = gen.capture()
    if rng_digest(rng_state()) != rng_digest(noise_rng):
        raise RuntimeError("Replay changed the global RNG streams")
    before = cpu_flat([state["current"][n] for n, _ in gen.lora_named])
    delta = cpu_flat([current[n] for n, _ in gen.lora_named]) - before
    counts = {int(st["step"]) for st in opt.state.values()}
    expected = {int(st["step"])+1 for st in state["optimizer"]["state"].values()}
    if len(counts) != 1 or counts != expected:
        raise RuntimeError("AdamW update count differs from the source plus one")
    row.update(preparation_s=prep_s, full_update_s=prep_s + row["forward_backward_s"] + row["optimizer_s"],
               allocated_gib=torch.cuda.max_memory_allocated()/2**30,
               reserved_gib=torch.cuda.max_memory_reserved()/2**30,
               free_gib_after=torch.cuda.mem_get_info()[0]/2**30,
               gpu_util_mean_pct=mean(readings) if readings else None,
               gpu_util_sample_count=len(readings), gradient_metric="pre_global_clip",
               rng_unchanged=True,
               optimizer_step_count=next(iter(counts)))
    row["samples_per_hour"] = len(songs)*3600/row["full_update_s"]
    return row, grad, delta


def difference(candidate, reference):
    a, g, d = candidate
    b, g0, d0 = reference
    return dict(relative_loss=abs(a["loss"]-b["loss"])/max(abs(b["loss"]), 1e-12),
                absolute_reference_delta=abs(a["reference_deviation"]-b["reference_deviation"]),
                gradient=vector_error(g, g0), displacement=vector_error(d, d0))


def passes(diff):
    g, d = diff["gradient"], diff["displacement"]
    return (diff["relative_loss"] <= 1e-3 and diff["absolute_reference_delta"] <= 1e-3
            and g["relative_l2"] is not None and g["relative_l2"] <= .01 and g["cosine"] >= .9999
            and d["relative_l2"] is not None and d["relative_l2"] <= .02 and d["cosine"] >= .9998)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rng_digest(state):
    sha = hashlib.sha256(pickle.dumps((state["numpy"], state["python"])))
    for value in (state["torch"], *state["cuda"]):
        sha.update(bytes(value.tolist()))
    return sha.hexdigest()


def state_digest(gen, opt, step):
    sha = hashlib.sha256(str(step).encode())
    for name, value in gen.capture().items():
        sha.update(name.encode())
        sha.update(value.numpy().tobytes())
        sha.update(gen.old_state[name].numpy().tobytes())
    for value in opt.state.values():
        for key in sorted(value):
            sha.update(key.encode())
            sha.update(value[key].detach().cpu().numpy().tobytes())
    sha.update(rng_digest(rng_state()).encode())
    return sha.hexdigest()


def continuous(gen, cfg, parent, prompts, schedule, reward, history, mb, rounds, deadline, save_rows):
    """Fresh rollouts each round with an actual save/load round-trip at the final boundary."""
    opt = reset(gen, cfg, parent)
    trailing = list(history)
    stream = BytesIO()
    rows = []
    try:
        for i in range(rounds):
            if time.time() >= deadline:
                raise TimeoutError("No time for another fresh R2 round")
            step = parent["updates"]+i
            if i == rounds-1 and mb > 1:
                torch.save(dict(current=gen.capture(), old=gen.old_state, optimizer=opt.state_dict(),
                                rng=rng_state(), updates=step, generated_samples=parent["generated_samples"]
                                + i*cfg["prompts_per_update"]*cfg["group_size"]), stream)
            started = time.perf_counter()
            songs, after_rng, prep_s, reward_mean = collect_round(gen, reward, cfg, prompts, schedule, step)
            row, _ = train_round(gen, cfg, opt, songs, mb, step+1, deadline=deadline)
            if rng_digest(rng_state()) != rng_digest(after_rng):
                raise RuntimeError("Fresh training replay changed global RNG in the gradient stage")
            trailing.append(row["reference_deviation"])
            trailing = trailing[-cfg["abort_window_updates"]:]
            row.update(update=step+1, reward_mean=reward_mean, preparation_s=prep_s,
                       full_update_s=time.perf_counter()-started, rolling_reference_deviation=mean(trailing))
            rows.append(row)
            save_rows(rows)
            if len(trailing) == cfg["abort_window_updates"] and mean(trailing) > cfg["abort_reference_deviation"]:
                raise RuntimeError("Continuous rolling reference-deviation gate triggered")
        if mb > 1:
            expected = state_digest(gen, opt, step+1)
            stream.seek(0)
            resumed = torch.load(stream, map_location="cpu", weights_only=False)
            assert resumed["updates"] == step
            opt = reset(gen, cfg, resumed)
            songs, _, _, _ = collect_round(gen, reward, cfg, prompts, schedule, step)
            train_round(gen, cfg, opt, songs, mb, step+1, deadline=deadline)
            if state_digest(gen, opt, step+1) != expected:
                raise RuntimeError("Resume replay did not reproduce the actual candidate training state")
    finally:
        stream.close()
    return dict(rounds=rows, checkpoint_parity_checked=mb > 1)


def main(args):
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("Requires its own authorised Slurm GPU allocation")
    if args.gpu not in torch.cuda.get_device_name():
        raise RuntimeError("Unexpected GPU type")
    if args.repeats < 2 or args.profile_seconds < 60:
        raise ValueError("Require at least two paired repeats and a valid profile window")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    record = state["record"]
    cfg = record["config"]
    floor = {"prompts_per_update": 8, "group_size": 4, "steps": 40, "train_timesteps_per_sample": 39,
             "duration": 30, "abort_reference_deviation": .05, "reward": "aime", "method": "double_centered"}
    if any(cfg.get(k) != v for k, v in floor.items()) or cfg["lora"]["r"] != 32:
        raise RuntimeError("Expected the full low-LR R2 A6 protocol")
    if not math.isclose(cfg["learning_rate"], 1e-4) or state["generated_samples"] != 320:
        raise RuntimeError("Expected the paired 320-sample parent")
    prompt_file = GCCA / "data/manifests/prompts" / (cfg["prompt_pool"]+".json")
    if cfg["prompt_pool"] != "policy_train" or digest(prompt_file) != record["prompt_sha256"]:
        raise RuntimeError("Approved training prompt source does not match")
    prompts = json.loads(prompt_file.read_text(encoding="utf-8"))
    schedule = torch.randperm(len(prompts), generator=torch.Generator().manual_seed(cfg["seed"])).tolist()
    history = [json.loads(line) for line in (args.checkpoint.parent/"train_log.jsonl").read_bytes().splitlines()]
    if [row["update"] for row in history] != list(range(1, state["updates"]+1)):
        raise ValueError("Parent checkpoint and training history do not align")
    guard_history = [row["reference_deviation"] for row in history][-cfg["abort_window_updates"]+1:]
    if source_hash() != record["source_hashes"]:
        raise ValueError("Load the original production snapshot via PYTHONPATH")
    from tnft.generator import NFTGenerator
    gen = NFTGenerator(cfg)
    if gen.checkpoint_sha256 != record["base_checkpoint_sha256"] or gen.code_version() != record["acestep_code_version"]:
        raise ValueError("Real model base or sampler source differs from the source checkpoint")
    reward = make_reward(cfg["reward"], cfg)
    gen.model.decoder.eval()
    deadline = time.time()+args.profile_seconds
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError("Choose a fresh benchmark output")
    out = dict(state="initializing", checkpoint_sha256=digest(args.checkpoint), gpu=torch.cuda.get_device_name(),
               total_vram_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
               planned_repeats=args.repeats, repeat_policy="same complete R2 round and parent for all trials",
               guard_threshold=cfg["abort_reference_deviation"], results={}, rejected={})
    json_write(args.out, out)
    # Warm the sampler, VAE and reward model, then rewind policy and RNG.
    reset(gen, cfg, state)
    warm_prompt = round_prompts(prompts, schedule, state["updates"], cfg["prompts_per_update"])[0]
    warm_seed = seed_for(cfg["seed"], state["updates"], warm_prompt["example_id"], 0)
    _, _, warm_audios = gen.sample(warm_prompt["caption"], [warm_seed])
    warm_audio, warm_sr = warm_audios[0]
    reward(warm_audio[None], sample_rate=warm_sr)
    del warm_audios, warm_audio
    torch.cuda.synchronize()
    reset(gen, cfg, state)
    torch.cuda.reset_peak_memory_stats()
    stop, monitor, prep_util = read_util()
    try:
        songs, after_rollout_rng, prep_s, reward_mean = collect_round(
            gen, reward, cfg, prompts, schedule, state["updates"])
    finally:
        stop.set()
        monitor.join(timeout=3)
    out.update(state="benchmarking", paired_samples=len(songs), reward_mean=reward_mean,
               setup_excluded=True, preparation_s=prep_s,
               preparation_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
               preparation_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
               preparation_gpu_util_pct=mean(prep_util) if prep_util else None,
               preparation_gpu_util_samples=len(prep_util))
    baseline = None
    for size in args.microbatches:
        key = str(size)
        rows = []
        out["results"][key] = rows
        if size > 4 and (not all(str(i) in out["results"] and i != size and
                                str(i) not in out["rejected"] for i in (1, 2, 4)) or
                         max(row["reserved_gib"] for row in out["results"]["4"]) > .65*out["total_vram_gib"]):
            out["rejected"][key] = "larger batches require 1/2/4 parity and reserved-memory headroom"
            continue
        try:
            torch.cuda.empty_cache()
            opt = reset(gen, cfg, state)
            restore_rng(after_rollout_rng)
            m = min(size, len(songs[0].timesteps))
            warm = [replace(songs[0], timesteps=songs[0].timesteps[:m], noise_seeds=songs[0].noise_seeds[:m])]
            train_round(gen, cfg, opt, warm, size, state["updates"]+1, deadline=deadline)
            del opt
            for _ in range(args.repeats):
                trial = capture_trial(gen, cfg, state, songs, after_rollout_rng, size, prep_s, deadline)
                row = trial[0]
                if mean([*guard_history, row["reference_deviation"]]) > cfg["abort_reference_deviation"]:
                    raise RuntimeError("Existing rolling reference-deviation gate triggered")
                if baseline is None:
                    baseline = trial
                row["comparison"] = difference(trial, baseline)
                rows.append(row)
                json_write(args.out, out)
            if any(not passes(row["comparison"]) for row in rows):
                out["rejected"][key] = "numerical acceptance gate"
        except torch.cuda.OutOfMemoryError:
            out["rejected"][key] = "CUDA OOM"
            torch.cuda.empty_cache()
        except (RuntimeError, TimeoutError) as exc:
            out["rejected"][key] = type(exc).__name__ + ": " + str(exc)
        finally:
            json_write(args.out, out)
        if key == "1" and key in out["rejected"]:
            break
    accepted = {int(k): median(r["full_update_s"] for r in rows) for k, rows in out["results"].items()
                if k not in out["rejected"] and len(rows) == args.repeats}
    measurements_complete = all(len(out["results"].get(str(k),[])) == args.repeats or
                                str(k) in out["rejected"] for k in (1,2,4)) and 1 in accepted
    out["state"] = "paired_trials_complete" if measurements_complete else "incomplete"
    out["median_full_update_s"] = accepted
    if accepted:
        best = min(accepted, key=accepted.get)
        out["fastest_mb"] = best
        out["median_speedup"] = accepted[1]/accepted[best]
    json_write(args.out, out)
    if measurements_complete and out.get("median_speedup", 0.) >= 1.15 and args.stability_rounds >= 3:
        out["state"] = "stability_running"
        out["continuous"] = {}
        json_write(args.out, out)
        for mb in (1, best):
            def save_rows(rows):
                out["continuous"][str(mb)] = {"partial_rows": rows}
                json_write(args.out, out)
            try:
                out["continuous"][str(mb)] = continuous(gen, cfg, state, prompts, schedule, reward,
                                                         guard_history, mb, args.stability_rounds,
                                                         deadline, save_rows)
                json_write(args.out, out)
            except (RuntimeError, TimeoutError) as exc:
                out["state"] = "stability_incomplete_or_failed"
                out["stability_error"] = type(exc).__name__ + ": " + str(exc)
                json_write(args.out, out)
                return
        out["state"] = "stability_and_checkpoint_parity_complete"
        json_write(args.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpu", default="RTX 5090")
    p.add_argument("--repeats", default=2, type=int)
    p.add_argument("--profile-seconds", required=True, type=int)
    p.add_argument("--stability-rounds", default=3, type=int)
    p.add_argument("--microbatches", type=int, choices=(1,2,4,8,16), nargs="+", default=[1,2,4])
    args = p.parse_args()
    if args.microbatches[:3] != [1,2,4] or sorted(set(args.microbatches)) != args.microbatches:
        p.error("Start with 1 2 4, then optionally add 8 and/or 16")
    main(args)
