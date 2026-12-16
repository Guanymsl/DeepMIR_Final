"""Gradient-level diagnostics v2: how temporal credit changes Temporal DiffusionNFT optimisation.

Subcommands
  matched     Fixed checkpoint (current, old, reference policy and AdamW state), fixed rollouts, noise,
              timesteps and reward matrices; only the credit design changes between arms. Per group it saves
              per-sample gradient components (null / global / local of each arm), 5-second block parts of
              selected components, the AdamW update of every arm from a cloned optimizer state, and the
              first-order velocity-output change of each update per second.
  analyze     Aggregates a matched run: norms, cosines, across-group and across-sample covariance trace and
              SNR, AdamW pieces, per-second breakdown; writes summary.json and figures.
  trajectory  Model-free, each method's own trajectory: LoRA effective-weight displacement and its growth,
              direction persistence, cross-seed alignment, AdamW state (|m|/sqrt(v)), clipping frequency and
              reference deviation from the training logs.

Exact identities used (class A). The NFT policy loss is affine in the mixture weight w of every frame:
  adv_clip/beta * avg(w*lp + (1-w)*ln), so d loss / d v (the output cotangent u) is affine in w and the LoRA
  gradient g = J^T u is linear in u. With w_null = 1/2 everywhere:
      g_arm = g_null + g_glob + g_loc[arm],  g_glob = J^T(u_A3 - u_null),  g_loc[arm] = J^T(u_arm - u_A3).
  At current = old = reference (initial policy) u_null = 0 exactly. Block parts split a component's cotangent
  by frames of 5-second blocks; they sum to the component.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from tnft.runtime import ROOT, GCCA, json_write
from tnft.credit import credit_weights, frame_map, frame_mass, temporal_indices
from tnft.objective import nft_loss
from train import seed_for, aggregate

# id -> (credit method, placebo, mapping) exactly as train.py resolves the formal / Monday arms.
ARMS = {
    "A3": ("standard", "none", "clip"),
    "A5": ("clip_centered", "none", "clip"),
    "A6": ("double_centered", "none", "clip"),
    "A6_perm": ("double_centered", "temporal_permutation", "clip"),
    "A7": ("global_preserving", "none", "projection"),
    "B1": ("global_preserving", "temporal_permutation", "projection"),
    "A8": ("double_centered", "none", "joint"),
}
BETAS, EPS = (0.9, 0.999), 1e-8   # torch AdamW defaults; train.py sets only lr and weight_decay
TAG = "gradient_v2"


# ----------------------------------------------------------------------------------------- credit / loss
def arm_weights(r, mask, mass, arm, cfg, seed, strength=None):
    base, suffix, replicate = arm.partition("@")
    if suffix:
        if base == "A6":
            if strength is not None:
                raise ValueError("Specify the matched A6 strength once")
            try:
                strength = float(replicate)
            except ValueError as exc:
                raise ValueError(f"Invalid matched A6 strength: {arm}") from exc
            if not math.isfinite(strength) or not 0 <= strength <= 1:
                raise ValueError(f"Invalid matched A6 strength: {arm}")
        elif base == "A6_perm" and replicate.isdigit() and int(replicate) >= 1:
            seed = seed_for(TAG, seed, int(replicate))
        else:
            raise ValueError(f"Invalid matched arm: {arm}")
    method, placebo, mapping = ARMS["A6" if base == "M" else base]
    w, stats = credit_weights(r, mask, mass, method=method,
                              strength=cfg["lambda_local"] if strength is None else strength,
                              adv_clip=cfg["adv_clip"], mapping=mapping, placebo=placebo, seed=seed,
                              normalization=cfg.get("normalization", "global"),
                              smoothing=cfg.get("smoothing", "none"), shift_bins=cfg.get("shift_bins", 5))
    if base == "M":
        # Match the final, clipped W weight in the measure used by the frame loss.
        q = stats["q"]
        row_mean = (q * w).sum(-1, keepdim=True)
        w = torch.where(mask, row_mean, 0)
        stats["local_advantage"] = torch.where(mask, (2 * w - 1) * cfg["adv_clip"]
                                                - stats["global_advantage"][:, None], 0)
        stats["saturation_ratio"] = (((w <= 1e-6) | (w >= 1 - 1e-6)) & mask).sum() / mask.sum()
        stats["preservation_error"] = ((q * w).sum(-1) - row_mean[:, 0]).abs()
    return w, stats


def cotangents(cur, old, ref, x0, xt, t, weights, fvalid, cfg, scale):
    """name -> d(scale * nft_loss)/d cur for each frame-weight row [1,F] in `weights`."""
    leaf = cur.detach().requires_grad_(True)
    out = {}
    for name, fw in weights.items():
        loss, _ = nft_loss(leaf, old, ref, x0, xt, t, fw, beta=cfg["nft_beta"], adv_clip=cfg["adv_clip"],
                           reference_coefficient=cfg["reference_coefficient"], frame_valid=fvalid)
        out[name] = torch.autograd.grad(loss * scale, leaf)[0].detach()
    return out


def components(u, arms):
    """Output-space cotangents of the decomposition g_arm = null + glob + loc[arm]."""
    comp = {"null": u["null"], "glob": u["A3"] - u["null"]}
    for a in arms:
        if a != "A3":
            comp[f"loc:{a}"] = u[a] - u["A3"]
    return comp


def flat_vjp(out, params, u, retain):
    gs = torch.autograd.grad(out, params, grad_outputs=u, retain_graph=retain, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1).float() for g, p in zip(gs, params)])


def frame_seconds(frames, cfg, device="cpu"):
    bins = math.ceil(cfg["duration"] / cfg["credit_resolution_seconds"] - 1e-6)
    idx, _, _ = temporal_indices(bins, frames, cfg["duration"], cfg["credit_resolution_seconds"], device)
    return idx, bins


def per_second(x, idx, bins):
    """x [1,F,C] -> mean square per reward second [bins] (float64)."""
    sq = x.detach().double().square().mean(-1)[0]
    return torch.zeros(bins, dtype=torch.float64).index_add_(0, idx.cpu(), sq.cpu()) / \
        torch.bincount(idx.cpu(), minlength=bins).clamp_min(1).double()


# ----------------------------------------------------------------------------------------- one group
class Policy:
    """Minimal interface used by the group engine (real generator or a test mock).

    velocity(xt,t,cond) -> [1,F,C] with graph to `params`; old()/ref() context managers that swap the LoRA
    state; old_is_current / ref_is_current say the swap is the identity (then cur.detach() is used).
    """

    def __init__(self, velocity, params, old=None, ref=None, old_is_current=False, ref_is_current=False):
        self.velocity, self.params = velocity, params
        self.old, self.ref = old, ref
        self.old_is_current, self.ref_is_current = old_is_current, ref_is_current


def group_gradients(policy, items, rewards, mask, cfg, arms, block_targets=("loc:A6", "glob"),
                    block_seconds=5, ident="", log=print, block_edges=None):
    """items: list of (x0 [1,F,C], cond) per sample. Returns dict with per-sample component sums, block parts,
    credit weights and per-second output statistics. Gradient of the group = mean over samples and timesteps,
    exactly as train.py (loss / (group_size * timesteps))."""
    G, J = len(items), cfg["train_timesteps_per_sample"]
    frames = items[0][0].shape[1]
    idx, bins = frame_seconds(frames, cfg)
    mass = frame_mass(rewards.shape[-1], frames, duration=cfg["duration"],
                      bin_seconds=cfg["credit_resolution_seconds"]).expand_as(rewards)
    if "A3" not in arms:
        raise ValueError("A3 anchors the decomposition")
    weights, wstats, fmask = {}, {}, None
    for a in arms:
        w, st = arm_weights(rewards, mask, mass, a, cfg, seed_for(TAG, ident, "placebo"))
        fw, fm = frame_map(w, frames, cfg["duration"], mask, bin_seconds=cfg["credit_resolution_seconds"])
        weights[a], fmask = fw, fm
        wstats[a] = {"w": w.double(), "local": st["local_advantage"].double(), "global_advantage": st["global_advantage"].double(),
                     "saturation": float(st["saturation_ratio"]),
                     **({"joint_fallback": bool(st["joint_fallback"])} if "joint_fallback" in st else {})}
    # Blocks of reward seconds: [edges[b], edges[b+1]); default equal widths of block_seconds.
    if block_edges is None:
        block_edges = list(range(0, bins, block_seconds)) + [bins]
    block_edges = [int(e) for e in block_edges]
    if block_edges[0] != 0 or block_edges[-1] != bins or sorted(set(block_edges)) != block_edges:
        raise ValueError(f"Block edges must increase from 0 to {bins}")
    nblk = len(block_edges) - 1
    block_of_frame = torch.bucketize(idx, torch.tensor(block_edges[1:-1], device=idx.device), right=True)
    P = sum(p.numel() for p in policy.params)
    sample = {}                      # name -> [G,P] float64
    blocks = {}                      # target -> [nblk-1, P] float64 (last block derived in finish)
    out_stats = {"ref_dev_sq_per_second": torch.zeros(G, bins, dtype=torch.float64),
                 "cot_energy_per_second": {}, "null_cotangent_max": 0., "timesteps": [], "backward_passes": 0}
    scale = 1. / (G * J)
    t_start = time.time()
    for k, (x0, cond) in enumerate(items):
        device = policy.params[0].device
        x0 = x0.to(device)
        steps = torch.randperm(cfg["steps"], generator=torch.Generator().manual_seed(
            seed_for(TAG, ident, k, "timestep")))[:J].tolist()
        out_stats["timesteps"].append(steps)
        for j in steps:
            t = torch.tensor([cfg["_ts"][j]], device=device)
            noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(
                seed_for(TAG, ident, k, j, "noise"))).to(device)
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * noise
            # old / reference first (as train.py): swapping LoRA states in place after the current forward
            # would invalidate its saved graph.
            with torch.no_grad():
                old = ref = None
                if not policy.old_is_current:
                    with policy.old():
                        old = policy.velocity(xt, t, cond).detach()
                if not policy.ref_is_current:
                    with policy.ref():
                        ref = policy.velocity(xt, t, cond).detach()
            cur = policy.velocity(xt, t, cond)
            old = cur.detach() if old is None else old
            ref = cur.detach() if ref is None else ref
            out_stats["ref_dev_sq_per_second"][k] += per_second(cur - ref, idx, bins) / J
            fw = {"null": torch.full_like(weights["A3"][k:k + 1], .5).to(device),
                  **{a: weights[a][k:k + 1].to(device) for a in arms}}
            u = cotangents(cur, old, ref, x0, xt, t, fw, fmask[k:k + 1].to(device), cfg, scale)
            comp = components(u, arms)
            out_stats["null_cotangent_max"] = max(out_stats["null_cotangent_max"], float(comp["null"].abs().max()))
            for name, c in comp.items():
                e = out_stats["cot_energy_per_second"].setdefault(name, torch.zeros(G, bins, dtype=torch.float64))
                e[k] += per_second(c, idx, bins)   # mean square per (frame, channel) of each second
            jobs = [(name, c) for name, c in comp.items() if bool((c != 0).any())]
            for tgt in block_targets:
                if tgt in comp and bool((comp[tgt] != 0).any()):
                    for b in range(nblk - 1):
                        m = (block_of_frame == b).to(device)[None, :, None]
                        jobs.append((f"block|{tgt}|{b}", comp[tgt] * m))
            for i, (name, c) in enumerate(jobs):
                g = flat_vjp(cur, policy.params, c, retain=i < len(jobs) - 1).double().cpu()
                out_stats["backward_passes"] += 1
                if name.startswith("block|"):
                    _, tgt, b = name.split("|")
                    blocks.setdefault(tgt, torch.zeros(nblk - 1, P, dtype=torch.float64))[int(b)] += g
                else:
                    sample.setdefault(name, torch.zeros(G, P, dtype=torch.float64))[k] += g
            del cur, u, comp, jobs
        log(f"  sample {k + 1}/{G} done ({time.time() - t_start:.0f}s, {out_stats['backward_passes']} backward)")
    for name in ["null", "glob", *[f"loc:{a}" for a in arms if a != "A3"]]:
        sample.setdefault(name, torch.zeros(G, P, dtype=torch.float64))
    for tgt in block_targets:
        if tgt in sample:
            part = blocks.get(tgt, torch.zeros(nblk - 1, P, dtype=torch.float64))
            blocks[tgt] = torch.cat([part, (sample[tgt].sum(0) - part.sum(0))[None]], 0)
    return {"sample": sample, "blocks": blocks, "weights": wstats, "stats": out_stats, "bins": bins,
            "block_edges": block_edges, "arms": list(arms)}


def arm_gradient(res, arm, per_sample=False):
    s = res["sample"]
    g = s["null"] + s["glob"] + (s[f"loc:{arm}"] if arm != "A3" else 0)
    return g if per_sample else g.sum(0)


# ----------------------------------------------------------------------------------------- AdamW
def split_flat(flat, params):
    out, i = [], 0
    for p in params:
        out.append(flat[i:i + p.numel()].reshape(p.shape))
        i += p.numel()
    return out


def adamw_update(params, grad_flat, opt_state, lr, weight_decay, max_norm):
    """One AdamW step exactly as train.py (clip_grad_norm_ then AdamW.step) on CLONED parameters with a
    deep-copied optimizer state; the caller's parameters and state are untouched. Returns the torch update and
    its fp64 decomposition: delta = weight_decay_term + carry (beta1*m) + fresh ((1-beta1)*clipped g),
    the last two divided by the same Adam denominator."""
    clones = [p.detach().clone().float().requires_grad_(True) for p in params]
    opt = torch.optim.AdamW(clones, lr=lr, weight_decay=weight_decay)
    if opt_state is not None:
        opt.load_state_dict(copy.deepcopy(opt_state))
    pre = []
    for c in clones:
        st = opt.state.get(c, {})
        pre.append((st["exp_avg"].double().clone(), st["exp_avg_sq"].double().clone(), float(st["step"]))
                   if st else None)
    for c, g in zip(clones, split_flat(grad_flat.float(), clones)):
        c.grad = g.to(device=c.device, dtype=c.dtype).clone()
    raw_norm = float(torch.nn.utils.clip_grad_norm_(clones, max_norm))
    gc = torch.cat([c.grad.reshape(-1).double() for c in clones])
    opt.step()
    delta = torch.cat([(c.detach().double() - p.detach().double()).reshape(-1) for c, p in zip(clones, params)])
    grp = opt.param_groups[0]
    lr_, wd_, (b1, b2), eps = grp["lr"], grp["weight_decay"], grp["betas"], grp["eps"]
    theta = torch.cat([p.detach().double().reshape(-1) for p in params])
    m = torch.cat([(s[0] if s else torch.zeros_like(c, dtype=torch.float64)).reshape(-1) for s, c in zip(pre, clones)])
    v = torch.cat([(s[1] if s else torch.zeros_like(c, dtype=torch.float64)).reshape(-1) for s, c in zip(pre, clones)])
    steps = {s[2] for s in pre if s}
    if len(steps) > 1:
        raise ValueError("Parameters with different AdamW step counts")
    t1 = (steps.pop() if steps else 0.) + 1
    m1, v1 = b1 * m + (1 - b1) * gc, b2 * v + (1 - b2) * gc.square()
    bc1, bc2 = 1 - b1 ** t1, 1 - b2 ** t1
    denom = v1.sqrt() / math.sqrt(bc2) + eps
    pieces = {"raw_grad": grad_flat.double(), "clipped_grad": gc, "momentum": m1,
              "carry": -lr_ * b1 * m / bc1 / denom, "fresh": -lr_ * (1 - b1) * gc / bc1 / denom,
              "weight_decay": -lr_ * wd_ * theta}
    pieces["adam_step"] = pieces["carry"] + pieces["fresh"]
    manual = pieces["weight_decay"] + pieces["adam_step"]
    return {"delta": delta, "pieces": pieces, "raw_norm": raw_norm,
            "clip_coef": min(1., max_norm / (raw_norm + 1e-6)), "clipped": raw_norm > max_norm,
            "step_after": t1, "fresh_optimizer": opt_state is None,
            "manual_rel_error": float((manual - delta).norm() / delta.norm().clamp_min(1e-30))}


# ----------------------------------------------------------------------------------------- stats helpers
def finite(x):
    """NaN / inf -> None so that json_write (allow_nan=False) accepts small or degenerate runs."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


def cos(a, b):
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-300))


def across(vectors):
    """Rows are i.i.d. draws (groups or samples). Unbiased signal ||mu||^2, trace covariance, SNR,
    mean pairwise cosine."""
    X = vectors.double()
    n = X.shape[0]
    mean = X.mean(0)
    tr = float(((X - mean) ** 2).sum() / (n - 1)) if n > 1 else float("nan")
    sig = float(mean.square().sum()) - tr / n
    norms = X.norm(dim=1)
    gram = (X @ X.T) / torch.outer(norms, norms).clamp_min(1e-300)
    off = gram[~torch.eye(n, dtype=torch.bool)]
    return {"n": n, "mean_norm": float(mean.norm()), "mean_sq_norm": float(norms.square().mean()),
            "trace_cov": tr, "signal_unbiased": sig, "snr_per_draw": sig / tr if tr > 0 else float("nan"),
            "mean_pairwise_cos": float(off.mean()) if n > 1 else float("nan"),
            "pairwise_cos": off.tolist()}


# ----------------------------------------------------------------------------------------- real model
def build_generator(cfg, device):
    """NFTGenerator on `device` without editing tnft/generator.py (GuidedPolicy defaults to cuda)."""
    import gcca.ace_step.policy as P
    orig = P.GuidedPolicy.__init__

    def init(self, r, g, device_=device, *a, **k):
        orig(self, r, g, device_, *a, **k)
    P.GuidedPolicy.__init__ = init
    try:
        from tnft.generator import NFTGenerator
        gen = NFTGenerator(cfg)
    finally:
        P.GuidedPolicy.__init__ = orig
    return gen


def load_checkpoint(spec, results_root):
    """'init' or a path / run tag[/milestones/<name>.pt]. Returns (cfg override or None, current, old,
    optimizer state or None, label, notes)."""
    if spec == "init":
        return None, None, None, None, "init", ["initial policy: LoRA B = 0, old = reference = current, fresh AdamW"]
    p = Path(spec)
    if not p.exists():
        p = Path(results_root) / spec
    if p.is_dir():
        p = p / "state.pt"
    st = torch.load(p, map_location="cpu", weights_only=False)
    notes = []
    old, opt = st.get("old"), st.get("optimizer")
    if old is None:
        notes.append("milestone without old policy: old := current (documented substitute)")
    if opt is None:
        notes.append("no saved AdamW state: a fresh optimizer is used (first-step Adam, documented substitute)")
    return st["record"]["config"], st["current"], old, opt, f"{p.parent.name}/{p.name}", notes


def matched(args):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    out = Path(args.out)
    (out / "groups").mkdir(parents=True, exist_ok=True)
    (out / "rollouts").mkdir(exist_ok=True)
    log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
    ck_cfg, current, old, opt_state, label, notes = load_checkpoint(args.checkpoint, args.results_root)
    cfg = json.loads((ROOT / "configs/standard_nft.json").read_text())
    if ck_cfg is not None:
        cfg = dict(ck_cfg)
    elif args.init_seed is not None:
        cfg["seed"] = args.init_seed      # LoRA A initialisation of that seed's training runs
        notes.append(f"initial policy of seed {args.init_seed} (LoRA A init seed)")
    if args.lambda_local is not None:
        cfg["lambda_local"] = args.lambda_local
        notes.append(f"lambda_local overridden to {args.lambda_local}")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gen = build_generator(cfg, args.device)
    gen.model.decoder.eval()
    if current is not None:
        names = [n for n, _ in gen.lora_named]
        if list(current) != names:
            raise RuntimeError("Checkpoint LoRA names do not match the generator")
        gen.assign(current)
        gen.old_state = {k: v.clone() for k, v in (old if old is not None else current).items()}
    cfg["_ts"] = list(gen.ts)
    if args.fd_scale is None:   # bf16 forwards need a larger central-difference step than fp32 ones
        args.fd_scale = 300. if gen.decoder_dtype in (torch.bfloat16, torch.float16) else 10.
    same = lambda a, b: all(torch.equal(a[n], b[n]) for n in a)
    cur_state = gen.capture()
    policy = Policy(lambda xt, t, cond: gen.velocity(xt, t, cond), gen.lora_params,
                    old=lambda: gen.use_state(gen.old_state), ref=lambda: gen.use_state(gen.reference_state),
                    old_is_current=same(gen.old_state, cur_state), ref_is_current=same(gen.reference_state, cur_state))
    from gcca.reward_model.scorer import RewardScorer
    from tnft.reward import AIMEAdapter
    reward = AIMEAdapter(cfg, scorer=RewardScorer(GCCA / cfg["reward_checkpoint"], device=args.device,
                                                  expected_sha256=cfg["reward_checkpoint_sha256"]))
    prompts = json.loads((GCCA / f"data/manifests/prompts/{args.pool}.json").read_text())
    order = torch.randperm(len(prompts), generator=torch.Generator().manual_seed(seed_for(TAG, args.pool))).tolist()
    arms = [a for a in args.arms.split(",") if a]
    meta = {"checkpoint": label, "notes": notes, "device": args.device, "threads": args.threads,
            "decoder_dtype": str(gen.decoder_dtype), "arms": arms, "pool": args.pool,
            "block_targets": args.block_targets.split(","), "rollouts_from": args.rollouts_from,
            "block_edges": args.block_edges,
            "old_is_current": policy.old_is_current, "ref_is_current": policy.ref_is_current,
            "config": {k: v for k, v in cfg.items() if k != "_ts"}, "lr": cfg["learning_rate"],
            "fd_scale": args.fd_scale, "source": TAG}
    old_meta = out / "meta.json"
    if old_meta.exists():
        prev = json.loads(old_meta.read_text())
        keys = ("checkpoint", "device", "decoder_dtype", "arms", "pool", "block_targets", "block_edges",
                "rollouts_from", "config", "fd_scale")
        diff = [k for k in keys if prev.get(k) != meta.get(k)]
        if diff:
            raise RuntimeError(f"{out} holds a run with different {diff}; use a new --out")
    json_write(out / "meta.json", meta)
    hp = dict(lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], max_norm=cfg["max_grad_norm"])
    for gi in range(args.start, args.start + args.groups):
        dest = out / "groups" / f"group_{gi:03d}.pt"
        if dest.exists():
            continue
        prompt = prompts[order[gi]]
        ident = prompt["example_id"]
        log(f"group {gi} prompt {ident}")
        cache = Path(args.rollouts_from or out / "rollouts") / f"group_{gi:03d}.pt"
        if cache.exists():
            ro = torch.load(cache, map_location="cpu", weights_only=False)
            if ro["example_id"] != ident:
                raise RuntimeError("Rollout cache belongs to another prompt")
        else:
            xs, conds, rs, ms = [], [], [], []
            for k in range(cfg["group_size"]):
                clean, cond, audios = gen.sample(prompt["caption"], [seed_for(TAG, ident, k)])
                wave, sr = audios[0]
                b = reward(wave[None], sample_rate=sr)
                xs.append(clean); conds.append(cond); rs.append(b.values[0]); ms.append(b.mask[0])
            r, m = aggregate(torch.stack(rs), torch.stack(ms), cfg["credit_resolution_seconds"])
            ro = {"example_id": ident, "x0": xs, "cond": conds, "r": r, "mask": m,
                  "policy": label if not args.rollouts_from else None}
            tmp = cache.with_suffix(".tmp")
            torch.save(ro, tmp)
            tmp.replace(cache)
            log(f"  rollouts done, R = {[round(float(x), 3) for x in r.mean(-1)]}")
        items = [(x, {k: v for k, v in c.items()}) for x, c in zip(ro["x0"], ro["cond"])]
        res = group_gradients(policy, items, ro["r"], ro["mask"], cfg, arms, tuple(meta["block_targets"]),
                              args.block_seconds, ident, log,
                              [int(e) for e in args.block_edges.split(",")] if args.block_edges else None)
        # AdamW updates of every arm from the identical cloned optimizer state at this checkpoint.
        updates, vecs = {}, {}
        for a in arms:
            up = adamw_update(gen.lora_params, arm_gradient(res, a).float(), opt_state, **hp)
            updates[a] = {k: v for k, v in up.items() if k not in {"delta", "pieces"}}
            for name, vec in up["pieces"].items():
                updates[a][f"norm_{name}"] = float(vec.norm())
            updates[a]["norm_delta"] = float(up["delta"].norm())
            vecs[a] = {k: up["pieces"][k] for k in ("raw_grad", "clipped_grad", "momentum", "fresh", "adam_step")}
            vecs[a]["delta"] = up["delta"]
        cosines = {q: {a: {b: cos(vecs[a][q], vecs[b][q]) for b in arms} for a in arms} for q in vecs[arms[0]]}
        # First-order velocity-output change J @ delta per second, by central differences.
        idx, bins = frame_seconds(items[0][0].shape[1], cfg)
        base = [p.detach().clone() for p in gen.lora_params]
        jd = torch.zeros(len(arms), len(items), bins, dtype=torch.float64)
        c = args.fd_scale
        try:
            for ai, a in enumerate(arms):
                d = split_flat(vecs[a]["delta"].float().to(base[0].device), base)
                for k, (x0, cond) in enumerate(items):
                    j = res["stats"]["timesteps"][k][0]
                    t = torch.tensor([cfg["_ts"][j]], device=args.device)
                    x0d = x0.to(args.device)
                    noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(
                        seed_for(TAG, ident, k, j, "noise"))).to(args.device)
                    xt = (1 - t[:, None, None]) * x0d + t[:, None, None] * noise
                    with torch.no_grad():
                        for p, b0, dd in zip(gen.lora_params, base, d):
                            p.copy_(b0 + c * dd)
                        vp = gen.velocity(xt, t, cond)
                        for p, b0, dd in zip(gen.lora_params, base, d):
                            p.copy_(b0 - c * dd)
                        vm = gen.velocity(xt, t, cond)
                    jd[ai, k] = per_second((vp - vm) / (2 * c), idx, bins)
        finally:
            with torch.no_grad():
                for p, b0 in zip(gen.lora_params, base):
                    p.copy_(b0)
        record = {"example_id": ident, "group": gi, "r": ro["r"], "mask": ro["mask"],
                  "sample": {k: v.float() for k, v in res["sample"].items()},
                  "blocks": {k: v.float() for k, v in res["blocks"].items()},
                  "weights": res["weights"], "stats": res["stats"], "updates": updates, "cosines": cosines,
                  "jdelta_sq_per_second": jd, "arms": arms, "bins": res["bins"],
                  "block_edges": res["block_edges"]}
        tmp = dest.with_suffix(".tmp")
        torch.save(record, tmp)
        tmp.replace(dest)
        log(f"  saved {dest.name}; cos(raw A6,A3)={cosines['raw_grad'].get('A6', {}).get('A3', float('nan')):.3f}")


# ----------------------------------------------------------------------------------------- analyze
def analyze(args):
    run = Path(args.run)
    meta = json.loads((run / "meta.json").read_text())
    files = sorted((run / "groups").glob("group_*.pt"))
    if not files:
        raise SystemExit("no groups")
    recs = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    arms = recs[0]["arms"]
    N = len(recs)
    summ = {"run": str(run), "checkpoint": meta["checkpoint"], "notes": meta["notes"], "n_groups": N,
            "groups": [r["example_id"] for r in recs], "arms": arms}
    # Group gradients per arm and per component.
    G = {a: torch.stack([arm_gradient(r, a).double() for r in recs]) for a in arms}
    comps = {name: torch.stack([r["sample"][name].double().sum(0) for r in recs]) for name in recs[0]["sample"]}
    summ["norms"] = {a: {"total": [float(x) for x in G[a].norm(dim=1)],
                         **({"local": [float(x) for x in comps[f"loc:{a}"].norm(dim=1)]} if a != "A3" else {})}
                     for a in arms}
    summ["norms"]["null"] = [float(x) for x in comps["null"].norm(dim=1)]
    summ["norms"]["glob"] = [float(x) for x in comps["glob"].norm(dim=1)]
    per_group = {}
    for a in arms:
        if a == "A3":
            continue
        loc = comps[f"loc:{a}"]
        per_group[a] = {
            "cos_arm_A3": [cos(G[a][i], G["A3"][i]) for i in range(N)],
            "cos_glob_loc": [cos(comps["glob"][i], loc[i]) for i in range(N)],
            "local_to_global_norm": [float(loc[i].norm() / comps["glob"][i].norm().clamp_min(1e-300)) for i in range(N)],
        }
    summ["per_group"] = per_group
    # Across groups: covariance trace, SNR, consistency.
    summ["across_groups"] = {a: across(G[a]) for a in arms}
    summ["across_groups_components"] = {k: across(v) for k, v in comps.items() if k != "null" or bool(v.abs().max() > 0)}
    means = {a: G[a].mean(0) for a in arms}
    cmeans = {k: v.mean(0) for k, v in comps.items()}
    summ["mean_direction_cos"] = {a: {b: cos(means[a], means[b]) for b in arms} for a in arms}
    summ["mean_component_cos"] = {f"{x}~{y}": cos(cmeans[x], cmeans[y]) for x in cmeans for y in cmeans if x < y}
    # Split-half reproducibility of the mean direction (all splits for N <= 12, else 200 random).
    import itertools
    def split_half(X):
        n = X.shape[0]
        if n < 4:
            return float("nan")
        idxs = list(itertools.combinations(range(n), n // 2))
        if len(idxs) > 200:
            gsel = torch.Generator().manual_seed(0)
            idxs = [tuple(torch.randperm(n, generator=gsel)[:n // 2].tolist()) for _ in range(200)]
        vals = []
        for s in idxs:
            m = torch.zeros(n, dtype=torch.bool); m[list(s)] = True
            vals.append(cos(X[m].mean(0), X[~m].mean(0)))
        return float(sum(vals) / len(vals))
    summ["split_half_cos"] = {**{a: split_half(G[a]) for a in arms},
                              **{k: split_half(v) for k, v in comps.items() if k != "null"}}
    permuted = [a for a in arms if a.partition("@")[0] == "A6_perm"]
    if permuted and {"A3", "A6", "M"} <= G.keys():
        perm_mean = sum(G[a] for a in permuted) / len(permuted)
        effects = {"alignment": G["A6"] - perm_mean,
                   "permutation_minus_scalar": perm_mean - G["M"],
                   "scalar_mean_shift": G["M"] - G["A3"]}
        vectors = list(effects.values())
        gram = torch.stack([torch.stack([(u * v).sum() / N for v in vectors]) for u in vectors])
        error = sum(vectors) - (G["A6"] - G["A3"])
        summ["matched_contrasts"] = {
            "permutation_arms": permuted, "gram_order": list(effects),
            "mean_group_gram": gram.tolist(), "gram_eigenvalues": torch.linalg.eigvalsh(gram).tolist(),
            "reconstruction_max_abs": float(error.abs().max()),
            "effects": {k: {"across_groups": across(v), "split_half_cos": split_half(v),
                            "group_norms": v.norm(dim=1).tolist()} for k, v in effects.items()},
        }
    # Across samples within a group (per-sample gradient, 4 samples).
    within = {}
    for a in arms:
        rows = [across(arm_gradient(r, a, per_sample=True).double()) for r in recs]
        within[a] = {"trace_cov_mean": sum(x["trace_cov"] for x in rows) / N,
                     "mean_pairwise_cos_mean": sum(x["mean_pairwise_cos"] for x in rows) / N}
    summ["within_group_samples"] = within
    # AdamW updates (cloned optimizer state) and cosines.
    keys = [k for k in recs[0]["updates"][arms[0]] if isinstance(recs[0]["updates"][arms[0]][k], (int, float, bool))]
    summ["adamw"] = {a: {k: [r["updates"][a][k] for r in recs] for k in keys} for a in arms}
    summ["adamw_cos_vs_A3"] = {q: {a: [r["cosines"][q][a]["A3"] for r in recs] for a in arms}
                               for q in recs[0]["cosines"]}
    summ["clip_fraction"] = {a: sum(bool(r["updates"][a]["clipped"]) for r in recs) / N for a in arms}
    # Per-second / per-block breakdown.
    blocks = {}
    for tgt in recs[0]["blocks"]:
        B = torch.stack([r["blocks"][tgt].double() for r in recs])          # [N, nblk, P]
        tot = B.sum(1)                                                        # [N, P]
        share = torch.einsum("nbp,np->nb", B, tot) / tot.square().sum(1, keepdim=True).clamp_min(1e-300)
        a6 = G["A6"] if "A6" in G else tot
        share_a6 = torch.einsum("nbp,np->nb", B, a6) / a6.square().sum(1, keepdim=True).clamp_min(1e-300)
        blocks[tgt] = {"block_norm": B.norm(dim=2).tolist(), "share_of_component": share.tolist(),
                       "share_along_A6_gradient": share_a6.tolist(),
                       "mean_share_of_component": share.mean(0).tolist(),
                       "mean_share_along_A6": share_a6.mean(0).tolist()}
    summ["blocks"] = blocks
    summ["block_edges"] = recs[0]["block_edges"]
    cot = {}
    for name in recs[0]["stats"]["cot_energy_per_second"]:
        E = torch.stack([r["stats"]["cot_energy_per_second"][name].sum(0) for r in recs])  # [N, bins]
        cot[name] = (E / E.sum(1, keepdim=True).clamp_min(1e-300)).mean(0).tolist()
    summ["cotangent_energy_share_per_second"] = cot
    credit = {}
    for a in arms:
        L = torch.stack([r["weights"][a]["local"].abs() for r in recs])      # [N, G, bins]
        W = torch.stack([(r["weights"][a]["w"] - r["weights"]["A3"]["w"]).abs() for r in recs])
        credit[a] = {"mean_abs_local_per_second": L.mean((0, 1)).tolist(),
                     "mean_abs_weight_change_vs_A3_per_second": W.mean((0, 1)).tolist(),
                     "saturation": [r["weights"][a]["saturation"] for r in recs]}
    summ["credit_per_second"] = credit
    jd = torch.stack([r["jdelta_sq_per_second"] for r in recs])               # [N, arms, G, bins]
    summ["jdelta_rms_per_second"] = {a: jd[:, i].mean((0, 1)).sqrt().tolist() for i, a in enumerate(arms)}
    rd = torch.stack([r["stats"]["ref_dev_sq_per_second"] for r in recs])
    summ["reference_deviation_rms_per_second"] = rd.mean((0, 1)).sqrt().tolist()
    summ["backward_passes"] = [r["stats"]["backward_passes"] for r in recs]
    summ["null_cotangent_max"] = max(r["stats"]["null_cotangent_max"] for r in recs)
    json_write(run / "summary.json", finite(summ))
    if not args.no_figures:
        figures(summ, run / "fig", args.fig_prefix)
    print(json.dumps({k: summ[k] for k in ("n_groups", "clip_fraction", "split_half_cos")}, indent=1))


def figures(s, folder, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    arms = s["arms"]
    tag = f"{prefix}{s['checkpoint'].split('/')[0]}"
    # 1. cosine with A3 per quantity (raw -> clipped -> momentum -> fresh Adam -> full update).
    qs = ["raw_grad", "clipped_grad", "momentum", "fresh", "adam_step", "delta"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for a in arms:
        if a == "A3":
            continue
        vals = [s["adamw_cos_vs_A3"][q][a] for q in qs]
        m = [sum(v) / len(v) for v in vals]
        ax.plot(range(len(qs)), m, marker="o", label=a)
    ax.set_xticks(range(len(qs)), ["raw g", "clipped g", "momentum", "Adam(new g)", "Adam step", "update"], fontsize=8)
    ax.set_ylabel("cos with A3 (mean over groups)")
    ax.set_title(f"Matched intervention at {s['checkpoint']}: N={s['n_groups']} groups", fontsize=9)
    ax.axhline(0, color="k", lw=.5); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(folder / f"{tag}_cos_pipeline.png", dpi=150); plt.close(fig)
    # 2. norms: global vs local per group.
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(s["norms"]["glob"], "k-o", label="global (A3 - null)")
    for a in arms:
        if a != "A3":
            ax.plot(s["norms"][a]["local"], marker=".", label=f"local {a}")
    ax.set_xlabel("group"); ax.set_ylabel("||g|| (raw)"); ax.set_yscale("log"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(folder / f"{tag}_norms.png", dpi=150); plt.close(fig)
    # 3. consistency across groups.
    ag = s["across_groups"]; ac = s["across_groups_components"]
    names = arms + [k for k in ac if k.startswith("loc:") or k == "glob"]
    vals = [ag[n]["mean_pairwise_cos"] if n in ag else ac[n]["mean_pairwise_cos"] for n in names]
    snr = [ag[n]["snr_per_draw"] if n in ag else ac[n]["snr_per_draw"] for n in names]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    axs[0].bar(range(len(names)), vals); axs[0].set_xticks(range(len(names)), names, rotation=60, fontsize=7)
    axs[0].set_title("mean pairwise cos across groups", fontsize=9); axs[0].axhline(0, color="k", lw=.5)
    axs[1].bar(range(len(names)), snr); axs[1].set_xticks(range(len(names)), names, rotation=60, fontsize=7)
    axs[1].set_title("SNR per group = (||mean||^2 - trC/N) / trC", fontsize=9); axs[1].axhline(0, color="k", lw=.5)
    fig.tight_layout(); fig.savefig(folder / f"{tag}_consistency.png", dpi=150); plt.close(fig)
    # 4. per-block share and per-second credit / output change.
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    e = s["block_edges"]
    for tgt, b in s["blocks"].items():
        x = [f"{e[i]}-{e[i + 1] - 1}s" for i in range(len(b["mean_share_of_component"]))]
        axs[0].plot(x, b["mean_share_of_component"], marker="o", label=tgt)
    axs[0].set_title("block share of component (sums to 1)", fontsize=9); axs[0].legend(fontsize=7)
    axs[0].tick_params(axis="x", labelsize=7)
    for a in arms:
        axs[1].plot(range(1, len(s["jdelta_rms_per_second"][a]) + 1), s["jdelta_rms_per_second"][a], label=a)
    axs[1].set_title("RMS |J update| per second (first order)", fontsize=9); axs[1].set_xlabel("second")
    axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(folder / f"{tag}_per_second.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------------------- trajectory
def lora_pairs(state, scale=1.):
    """module -> (A, scale * B), so that B A products are effective weight changes (scale = alpha / r)."""
    out = {}
    for n, v in state.items():
        if "lora_A" in n:
            b = n.replace("lora_A", "lora_B")
            out[n.replace(".lora_A", "")] = (v.double(), scale * state[b].double())
    return out


def ab_inner(x, y):
    """<B1 A1, B2 A2>_F summed over modules, via r x r products."""
    return sum(float(((x[m][1].T @ y[m][1]) * (x[m][0] @ y[m][0].T)).sum()) for m in x)


def init_lora_state(names_shapes, seed):
    """Reproduces GuidedPolicy.init_lora (sorted names, kaiming A from a CPU generator, B = 0)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for name, shape in sorted(names_shapes, key=lambda x: x[0]):
        if "lora_A" in name:
            w = torch.empty(shape, dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(w, a=math.sqrt(5), generator=g)
            out[name] = w
        else:
            out[name] = torch.zeros(shape, dtype=torch.float32)
    return out


def adam_state_stats(opt_state, current, init):
    names = list(current)
    st = opt_state["state"]
    m = torch.cat([st[i]["exp_avg"].double().reshape(-1) for i in range(len(names))])
    v = torch.cat([st[i]["exp_avg_sq"].double().reshape(-1) for i in range(len(names))])
    t = float(st[0]["step"])
    grp = opt_state["param_groups"][0]
    b1, b2 = grp["betas"]
    mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
    rho = mh.abs() / vh.sqrt().clamp_min(1e-30)
    disp = torch.cat([(current[n].double() - init[n].double()).reshape(-1) for n in names])
    step = grp["lr"] * mh / (vh.sqrt() + grp["eps"])
    return {"step": t, "rho_mean": float(rho.mean()), "rho_median": float(rho.median()),
            "rho_frac_gt_0.5": float((rho > .5).double().mean()),
            "adam_step_norm_next_without_new_grad": float(step.norm()),
            "cos_momentum_displacement": cos(-m, disp),
            "B_only_cos_momentum_displacement": cos(-torch.cat([st[i]["exp_avg"].double().reshape(-1) for i, n in enumerate(names) if "lora_B" in n]),
                                                    torch.cat([(current[n].double() - init[n].double()).reshape(-1) for n in names if "lora_B" in n])),
            "lora_param_displacement": float(disp.norm())}


def trajectory(args):
    root = Path(args.results_root)
    runs = [r for r in args.runs.split(",") if r]
    out = {"runs": {}, "cross": {}}
    snaps = {}
    for run in runs:
        d = root / run
        chain, cur = [], d
        while True:            # follow parent_run links to collect the whole trajectory
            chain.append(cur)
            man = json.loads((cur / "manifest.json").read_text())
            par = man.get("parent_run")
            if not par:
                break
            cur = root / par
        files = []
        for c in chain:
            files += [(int(p.stem.split("_")[1]), p) for p in (c / "milestones").glob("update_*.pt")]
            if (c / "state.pt").exists():
                st = torch.load(c / "state.pt", map_location="cpu", weights_only=False)
                files.append((int(st["updates"]), c / "state.pt"))
        byu = {}
        for u, p in files:
            byu.setdefault(u, p)
        final = torch.load(d / "state.pt", map_location="cpu", weights_only=False)
        cfg = final["record"]["config"]
        init = init_lora_state([(n, v.shape) for n, v in final["current"].items()], cfg["seed"])
        pts = {}
        for u in sorted(byu):
            st = torch.load(byu[u], map_location="cpu", weights_only=False)
            pts[u] = lora_pairs(st["current"], cfg["lora"]["alpha"] / cfg["lora"]["r"])
        snaps[run] = pts
        us = sorted(pts)
        norms = {u: math.sqrt(max(ab_inner(pts[u], pts[u]), 0.)) for u in us}
        persist = {}
        for i, a in enumerate(us):
            for b in us[i + 1:]:
                persist[f"{a}->{b}"] = {"cos": ab_inner(pts[a], pts[b]) / (norms[a] * norms[b]),
                                        "random_walk_sqrt_s_over_t": math.sqrt(a / b)}
        incr = {}
        for a, b, c in zip(us, us[1:], us[2:]):
            ab = ab_inner(pts[b], pts[b]) - 2 * ab_inner(pts[a], pts[b]) + ab_inner(pts[a], pts[a])
            bc = ab_inner(pts[c], pts[c]) - 2 * ab_inner(pts[b], pts[c]) + ab_inner(pts[b], pts[b])
            dot = (ab_inner(pts[b], pts[c]) - ab_inner(pts[b], pts[b]) - ab_inner(pts[a], pts[c]) + ab_inner(pts[a], pts[b]))
            incr[f"{a}-{b}|{b}-{c}"] = dot / math.sqrt(max(ab, 1e-300) * max(bc, 1e-300))
        logs = []
        for c in reversed(chain):
            lp = c / "train_log.jsonl"
            if lp.exists():
                logs = [json.loads(s) for s in lp.read_text().splitlines() if s.strip()]
        windows = {}
        for lo in range(0, len(logs), args.window):
            w = logs[lo:lo + args.window]
            gn = [x["gradient_norm"] for x in w]
            rd = [x["reference_deviation"] for x in w if x.get("reference_deviation") is not None]
            windows[f"{lo + 1}-{lo + len(w)}"] = {
                "clip_fraction": sum(g > cfg["max_grad_norm"] for g in gn) / len(gn),
                "grad_norm_median": sorted(gn)[len(gn) // 2],
                "reference_deviation_mean": sum(rd) / len(rd) if rd else None}
        out["runs"][run] = {"chain": [c.name for c in chain], "seed": cfg["seed"], "method": cfg.get("method"),
                            "placebo": cfg.get("placebo"), "updates": us, "effective_dW_norm": norms,
                            "persistence": persist, "increment_cos": incr, "log_windows": windows,
                            "adam_final": adam_state_stats(final["optimizer"], final["current"], init)}
    names = list(snaps)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = sorted(set(snaps[a]) & set(snaps[b]))
            out["cross"][f"{a}~{b}"] = {
                str(u): ab_inner(snaps[a][u], snaps[b][u]) /
                math.sqrt(ab_inner(snaps[a][u], snaps[a][u]) * ab_inner(snaps[b][u], snaps[b][u]))
                for u in common}
    json_write(Path(args.out), out)
    print(f"wrote {args.out}")


def trajectory_figures(args):
    """Figures from a trajectory JSON (real data only)."""
    import statistics as stt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.loads(Path(args.json).read_text())
    out = Path(args.fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    lab = lambda r: r.replace("weekend_budget2560_", "").replace("monday_budget2560_", "").rsplit("_lane", 1)[0]
    arm = lambda r: lab(r).rsplit("_s", 1)[0]
    colors = {"A3": "tab:blue", "A6": "tab:red", "A6_perm": "tab:green", "B1": "tab:olive", "A7": "tab:gray",
              "A5": "tab:purple"}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for run, r in d["runs"].items():
        a = arm(run)
        us = sorted(int(u) for u in r["effective_dW_norm"])
        axs[0].plot([4 * u for u in us], [r["effective_dW_norm"][str(u)] for u in us], marker=".",
                    color=colors.get(a, "k"), alpha=.8, label=a)
        w = r["log_windows"]
        axs[2].plot([int(k.split("-")[1]) * 4 for k in w], [v["reference_deviation_mean"] for v in w.values()],
                    marker=".", color=colors.get(a, "k"), alpha=.8)
    h, l = axs[0].get_legend_handles_labels()
    keep = dict(zip(l, h))
    axs[0].legend(keep.values(), keep.keys(), fontsize=7)
    axs[0].set(xscale="log", yscale="log", xlabel="generated samples", ylabel="||dW||_F = ||B A||_F (all modules)",
               title="effective LoRA weight displacement")
    xs = [160, 320, 640, 1280, 2560]
    axs[0].plot(xs, [.15 * (x / 640) ** .5 for x in xs], "k:", lw=.8)
    axs[0].plot(xs, [.15 * (x / 640) for x in xs], "k--", lw=.8)
    axs[0].text(2600, .3, "~sqrt(t)", fontsize=7); axs[0].text(2600, .6, "~t", fontsize=7)
    groups = {}
    for k, v in d["cross"].items():
        a, b = k.split("~")
        if arm(a) == arm(b) and lab(a).rsplit("_s", 1)[1] != lab(b).rsplit("_s", 1)[1] and "640" in v:
            groups.setdefault(arm(a), []).append(v["640"])
    names = [n for n in ("A3", "A6", "B1", "A7") if n in groups]
    axs[1].bar(names, [stt.mean(groups[n]) for n in names], color=[colors[n] for n in names])
    for i, n in enumerate(names):
        axs[1].scatter([i] * len(groups[n]), groups[n], color="k", s=6, zorder=3)
        axs[1].text(i, stt.mean(groups[n]), f"n={len(groups[n])}", ha="center", va="bottom", fontsize=7)
    axs[1].set(title="cross-seed cos(dW) at 2560 samples", ylabel="cosine between seeds")
    axs[2].set(yscale="log", xlabel="generated samples (window end)", ylabel="mean ||v - v_ref||^2 (train log)",
               title="velocity deviation from reference")
    fig.tight_layout()
    fig.savefig(out / f"{args.prefix}trajectory.png", dpi=150)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for run, r in d["runs"].items():
        a = arm(run)
        inc = r["increment_cos"]
        if inc:
            axs[0].plot([4 * int(k.split("|")[1].split("-")[1]) for k in inc], list(inc.values()), marker="o",
                        color=colors.get(a, "k"), alpha=.8, label=a)
        ad = r["adam_final"]
        axs[1].scatter([list(colors).index(a) if a in colors else 6], [ad["rho_mean"]], color=colors.get(a, "k"))
    h, l = axs[0].get_legend_handles_labels()
    keep = dict(zip(l, h))
    axs[0].legend(keep.values(), keep.keys(), fontsize=7)
    axs[0].axhline(0, color="k", lw=.5)
    axs[0].set(xscale="log", xlabel="generated samples (end of 2nd increment)",
               ylabel="cos(consecutive dW increments)", title="direction persistence (random walk = 0)")
    axs[1].set_xticks(range(len(colors)), list(colors), fontsize=8)
    axs[1].set(ylabel="mean |m_hat| / sqrt(v_hat)", title="AdamW state at 2560 samples (per-coordinate)")
    fig.tight_layout()
    fig.savefig(out / f"{args.prefix}trajectory_adam.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("matched")
    m.add_argument("--checkpoint", default="init", help="'init', a run tag, a run dir, or a state/milestone .pt")
    m.add_argument("--results-root", default=str(ROOT / "results"))
    m.add_argument("--arms", default="A3,A6,A6_perm,A5,A7,A8")
    m.add_argument("--block-targets", default="loc:A6,glob")
    m.add_argument("--block-seconds", type=int, default=5)
    m.add_argument("--block-edges", help="reward-second edges, e.g. 0,24,30 = body 0-23 s / tail 24-29 s")
    m.add_argument("--pool", default="reference_gradient")
    m.add_argument("--groups", type=int, default=8)
    m.add_argument("--start", type=int, default=0)
    m.add_argument("--rollouts-from", help="reuse another run's rollouts/ (matched data across checkpoints)")
    m.add_argument("--lambda-local", type=float)
    m.add_argument("--init-seed", type=int, help="with --checkpoint init: the run seed whose LoRA init to use")
    m.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    m.add_argument("--threads", type=int, default=4)
    m.add_argument("--fd-scale", type=float, default=None,
                   help="central-difference scale for J@update (default 10 for an fp32 decoder, 300 for bf16)")
    m.add_argument("--out", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--run", required=True)
    a.add_argument("--no-figures", action="store_true")
    a.add_argument("--fig-prefix", default="gradient_")
    t = sub.add_parser("trajectory")
    t.add_argument("--results-root", default=str(ROOT / "results"))
    t.add_argument("--runs", required=True, help="comma-separated run tags (parents are followed)")
    t.add_argument("--window", type=int, default=160)
    t.add_argument("--out", required=True)
    f = sub.add_parser("trajectory-figures")
    f.add_argument("--json", required=True)
    f.add_argument("--fig-dir", required=True)
    f.add_argument("--prefix", default="gradient_")
    args = ap.parse_args()
    if args.cmd == "trajectory-figures":
        return trajectory_figures(args)
    if args.cmd == "matched":
        if args.device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        matched(args)
    elif args.cmd == "analyze":
        analyze(args)
    else:
        trajectory(args)


if __name__ == "__main__":
    main()
