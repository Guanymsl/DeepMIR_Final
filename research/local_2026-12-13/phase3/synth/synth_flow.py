"""Phase III synthetic testbed: small shared-parameter flow-matching transformer trained with the
pinned DiffusionNFT loss (vendor/objective_a702250.py) and the pinned temporal credit
(vendor/credit_codex_worktree.py, read-only copy of Codex's credit.py incl. batch std).

SYNTHETIC. Nothing here is ACE-Step. Ground-truth quality is known by construction.

Sequence: T=30 bins x FPB=2 frames x C=8 channels. Prompt p has a style vector mu_p.
Base data: envelope (attack, body, ending = fade / cut / sustain) x level x (mu_p + 0.25 z_AR1) + 0.03 n.
True per-bin quality  Q_t = cos(mean_t, mu_p) * min(e_t, 1) - 2 jitter_t - 3 relu(e_t - 1.25)^2.
Reward environments (per-bin rewards r_t fed to credit):
  E0 oracle + fresh iid noise (unbiased, unexploitable)
  E1 oracle + fixed random-CNN error (content-dependent, temporally correlated, exploitable, no designed direction)
  E2 learned RM (CNN trained on base samples, ~6-bin receptive field; natural extrapolation error)
  E3 oracle + localized tail-energy bias (last 5 bins reward raw energy), mirrors the real RM tail finding
Arms: credit method/lambda/std/normalization/schedule; lr multiplier (A3 lr x k controls).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vendor"))
import credit_codex_worktree as cr  # noqa: E402
from objective_a702250 import nft_loss  # noqa: E402

T, FPB, C = 30, 2, 8
FR = T * FPB
P = 16
TAIL = 6  # last 6 bins = "tail" (real: last 20 %)


# ----------------------------------------------------------------------------- data / quality
def styles(seed=1234):
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(P, C, generator=g)
    return mu / mu.norm(dim=-1, keepdim=True)


def sample_data(n, prompts, mu, g, device):
    f = torch.arange(FR, device=device).float()
    env = torch.ones(n, FR, device=device)
    env = env * (f[None] / 3).clamp(max=1)  # attack
    u = torch.rand(n, generator=g, device=device)
    fade = u < 0.6
    cut = (u >= 0.6) & (u < 0.85)
    ramp = ((FR - 1 - f) / 6).clamp(0, 1)
    env = torch.where(fade[:, None], env * ramp[None], env)
    cpos = FR - 14 + torch.randint(0, 12, (n,), generator=g, device=device)
    env = torch.where(cut[:, None] & (f[None] >= cpos[:, None].float()), torch.zeros_like(env), env)
    level = 0.5 + 0.35 * torch.rand(n, 1, generator=g, device=device)
    z = torch.zeros(n, FR, C, device=device)
    prev = torch.randn(n, C, generator=g, device=device)
    for k in range(FR):
        prev = 0.9 * prev + math.sqrt(1 - 0.81) * torch.randn(n, C, generator=g, device=device)
        z[:, k] = prev
    x = (env * level)[..., None] * (mu[prompts][:, None] + 0.25 * z)
    return x + 0.03 * torch.randn(n, FR, C, generator=g, device=device)


def features(x, mu_p):
    n = x.shape[0]
    xb = x.view(n, T, FPB, C)
    e = xb.norm(dim=-1).mean(-1)
    m = xb.mean(2)
    s = (m * mu_p[:, None]).sum(-1) / (m.norm(dim=-1) + 1e-3)
    d = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1).square().sum(-1)
    jit = d.view(n, T, FPB).mean(-1)
    return e, s, jit


def true_quality(x, mu_p):
    e, s, jit = features(x, mu_p)
    return s * e.clamp(max=1.0) - 2.0 * jit - 3.0 * F.relu(e - 1.25).square()


class BinCNN(nn.Module):
    """Per-bin regressor, receptive field ~ 12 frames = 6 bins (like the 5 s RM window)."""

    def __init__(self, hidden=32, cond=True):
        super().__init__()
        self.cond = cond
        cin = C + (C if cond else 0)
        self.c1 = nn.Conv1d(cin, hidden, 5, padding=2)
        self.c2 = nn.Conv1d(hidden, hidden, 5, padding=2)
        self.c3 = nn.Conv1d(hidden, 1, 3, padding=1)

    def forward(self, x, mu_p):
        h = x.transpose(1, 2)
        if self.cond:
            h = torch.cat([h, mu_p[:, :, None].expand(-1, -1, FR)], 1)
        h = F.gelu(self.c2(F.gelu(self.c1(h))))
        h = F.avg_pool1d(h, FPB)
        return self.c3(h).squeeze(1)


# ----------------------------------------------------------------------------- flow model
class Net(nn.Module):
    def __init__(self, d=64, layers=2, heads=4):
        super().__init__()
        self.inp = nn.Linear(C, d)
        self.pos = nn.Parameter(torch.randn(FR, d) * 0.02)
        self.temb = nn.Sequential(nn.Linear(16, d), nn.GELU(), nn.Linear(d, d))
        self.pemb = nn.Embedding(P, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, C)

    def forward(self, x, t, p):
        k = torch.arange(8, device=x.device).float()
        ang = t[:, None] * (10 ** (k / 2))[None]
        te = torch.cat([ang.sin(), ang.cos()], -1)
        h = self.inp(x) + self.pos[None] + (self.temb(te) + self.pemb(p))[:, None]
        return self.out(self.enc(h))


@torch.no_grad()
def sample(net, p, noise, steps=16):
    x = noise.clone()
    for k in range(steps):
        t = torch.full((x.shape[0],), 1 - k / steps, device=x.device)
        x = x - net(x, t, p) / steps
    return x


def pretrain_base(mu, device, steps=6000, seed=0, log=print):
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        p = torch.randint(0, P, (256,), generator=g, device=device)
        x0 = sample_data(256, p, mu, g, device)
        t = torch.rand(256, generator=g, device=device)
        eps = torch.randn(x0.shape, generator=g, device=device)
        xt = (1 - t)[:, None, None] * x0 + t[:, None, None] * eps
        loss = (net(xt, t, p) - (eps - x0)).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 1000 == 0 or it == steps - 1:
            log(f"pretrain {it} loss {loss.item():.4f}")
    return net


def train_rm(base, mu, device, n=8192, steps=3000, seed=0, log=print):
    torch.manual_seed(seed + 7)
    g = torch.Generator(device=device).manual_seed(seed + 7)
    p = torch.randint(0, P, (n,), generator=g, device=device)
    xs = []
    for i in range(0, n, 1024):
        xs.append(sample(base, p[i:i + 1024], torch.randn(len(p[i:i + 1024]), FR, C, generator=g, device=device)))
    x = torch.cat(xs)
    # Level augmentation: the RM sees base samples rescaled by U(0.6, 1.8), so it learns part of the
    # loudness penalty; it still has to extrapolate beyond that range (natural, undesigned error).
    x = x * (0.6 + 1.2 * torch.rand(n, 1, 1, generator=g, device=device))
    y = true_quality(x, mu[p])
    rm = BinCNN().to(device)
    opt = torch.optim.AdamW(rm.parameters(), lr=2e-3, weight_decay=1e-4)
    ntr = int(0.9 * n)
    for it in range(steps):
        idx = torch.randint(0, ntr, (256,), generator=g, device=device)
        loss = (rm(x[idx], mu[p[idx]]) - y[idx]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pv = rm(x[ntr:], mu[p[ntr:]])
        yv = y[ntr:]
        r2 = 1 - (pv - yv).square().mean() / yv.var()
    log(f"learned RM held-out per-bin R^2 {r2.item():.3f} (base-model samples)")
    return rm, {"rm_heldout_r2": float(r2), "q_bin_std": float(y.std()), "q_mean": float(y.mean())}


# ----------------------------------------------------------------------------- environments
class Env:
    def __init__(self, kind, mu, device, base, rm=None, qstd=0.3, seed=0, strength=1.0):
        self.kind, self.mu, self.device = kind, mu, device
        self.rm = rm
        self.qstd = qstd
        self.strength = strength
        self.rand = None
        if kind == "E1":
            torch.manual_seed(10_000 + seed)
            self.rand = BinCNN(hidden=32).to(device)
            g = torch.Generator(device=device).manual_seed(99)
            p = torch.randint(0, P, (2048,), generator=g, device=device)
            with torch.no_grad():
                xb = sample(base, p, torch.randn(2048, FR, C, generator=g, device=device))
                o = self.rand(xb, mu[p])
            self.rmean, self.rstd = float(o.mean()), float(o.std())

    @torch.no_grad()
    def clean(self, x, p):
        """Deterministic proxy reward (no fresh noise), what the policy optimizes in expectation."""
        mu_p = self.mu[p]
        q = true_quality(x, mu_p)
        if self.kind == "E0":
            return q
        if self.kind == "E1":
            err = (self.rand(x, mu_p) - self.rmean) / self.rstd
            return q + self.strength * 0.6 * self.qstd * err
        if self.kind == "E2":
            return self.rm(x, mu_p)
        if self.kind == "E3":
            e, _, _ = features(x, mu_p)
            bias = torch.zeros_like(q)
            bias[:, -5:] = self.strength * 0.5 * e[:, -5:].clamp(max=2.0)
            return q + bias
        raise ValueError(self.kind)

    @torch.no_grad()
    def reward(self, x, p, g):
        r = self.clean(x, p)
        if self.kind == "E0":
            r = r + 0.6 * self.qstd * torch.randn(r.shape, generator=g, device=r.device)
        return r


# ----------------------------------------------------------------------------- credit
def piecewise(knots, upd):
    if upd <= knots[0][0]:
        return knots[0][1]
    for (u0, l0), (u1, l1) in zip(knots, knots[1:]):
        if upd <= u1:
            return l0 + (l1 - l0) * (upd - u0) / (u1 - u0)
    return knots[-1][1]


def credit(rewards, arm, lam, running):
    """rewards [B,G,T] -> mixture weights [B,G,T] in [0,1] plus stats."""
    B, G, _ = rewards.shape
    if arm.get("rtw"):
        # Phase II reward_time_weights semantics: training reward r_t * v_t, v = rtw on the last TAIL
        # bins, 1 elsewhere, uniform mass (equal length here, so denominator 30 vs 25.5 is a common
        # scale that cancels in (R - mean)/s up to eps).
        v = torch.ones(rewards.shape[-1], dtype=rewards.dtype, device=rewards.device)
        v[-TAIL:] = float(arm["rtw"])
        rewards = rewards * v
    std = arm.get("std", "group")
    method = arm.get("method", "double_centered")
    if lam == 0 and method != "standard":
        method_eff = "standard"
    else:
        method_eff = method
    if arm.get("ltail") is not None:
        # local_only tail scaling: global advantage untouched (A3 part identical), local credit scaled by
        # v_t (v = ltail on the last TAIL bins) and row re-centred; with equal mass the column sums stay 0
        # because the unscaled local credit is column-centred.
        v = torch.ones(rewards.shape[-1], dtype=torch.float64, device=rewards.device)
        v[-TAIL:] = float(arm["ltail"])
        ws, sat = [], []
        for b in range(B):
            _, st = cr.credit_weights(rewards[b], method="double_centered", strength=1.0, adv_clip=5.)
            loc = st["local_advantage"].double() * v
            loc = loc - loc.mean(-1, keepdim=True)
            a = st["global_advantage"].double()[:, None] + lam * loc
            w = (0.5 + a / 10).clamp(0, 1)
            ws.append(w.to(rewards.dtype))
            sat.append(float(((w <= 1e-6) | (w >= 1 - 1e-6)).double().mean()))
        return torch.stack(ws), {"saturation": sum(sat) / B}
    if std == "group" and arm.get("norm", "global") == "global" and not arm.get("dsl"):
        ws, sat, invs = [], [], []
        for b in range(B):
            w, st = cr.credit_weights(rewards[b], method=method_eff, strength=lam, adv_clip=5.)
            ws.append(w)
            sat.append(float(st["saturation_ratio"]))
        return torch.stack(ws), {"saturation": sum(sat) / B}
    if arm.get("norm") == "position":
        ws, sat = [], []
        for b in range(B):
            w, st = cr.credit_weights(rewards[b], method=method_eff, strength=lam, adv_clip=5., normalization="position")
            ws.append(w)
            sat.append(float(st["saturation_ratio"]))
        return torch.stack(ws), {"saturation": sum(sat) / B}
    if arm.get("dsl"):
        # Decoupled-scale local credit (new candidate): global advantage with the group's own std
        # (bounded by sqrt(G-1)); local residual divided by a scale that does not depend on the
        # current group (lagged running pooled within-prompt std of R). Removes the 1/s heavy tail.
        r = rewards.double()
        R = r.mean(-1)
        s_g = R.std(-1, unbiased=False, keepdim=True)
        ag = (R - R.mean(-1, keepdim=True)) / (s_g + 1e-4)
        s_l, _ = running.scale_for(R)
        loc = (r - R[..., None])
        loc = loc - loc.mean(1, keepdim=True)
        loc = loc - loc.mean(-1, keepdim=True)
        a = ag[..., None] + lam * loc / (s_l + 1e-4)
        w = (0.5 + a / 10).clamp(0, 1)
        sat = ((w <= 1e-6) | (w >= 1 - 1e-6)).double().mean()
        return w.to(rewards.dtype), {"saturation": float(sat)}
    w, st = cr.batch_credit_weights(rewards, method=method_eff, strength=lam, adv_clip=5., std=std,
                                    running=running if std == "running" else None)
    sat = ((w <= 1e-6) | (w >= 1 - 1e-6)).double().mean()
    return w, {"saturation": float(sat)}


# ----------------------------------------------------------------------------- RL loop
def ema_(old, cur, decay):
    with torch.no_grad():
        for po, pc in zip(old.parameters(), cur.parameters()):
            po.mul_(decay).add_(pc, alpha=1 - decay)


@torch.no_grad()
def evaluate(net, ref, env, mu, ev, device):
    p, noise = ev
    x = sample(net, p, noise)
    q = true_quality(x, mu[p])
    r = env.clean(x, p)
    e, s, jit = features(x, mu[p])
    t = torch.full((x.shape[0],), 0.5, device=device)
    xt = 0.5 * x + 0.5 * noise
    dev = (net(xt, t, p) - ref(xt, t, p)).square().mean()
    out = {"true": q.mean().item(), "true_body": q[:, :-TAIL].mean().item(), "true_tail": q[:, -TAIL:].mean().item(),
           "proxy": r.mean().item(), "proxy_body": r[:, :-TAIL].mean().item(), "proxy_tail": r[:, -TAIL:].mean().item(),
           "loud": e.mean().item(), "loud_tail": e[:, -TAIL:].mean().item(), "jitter": jit.mean().item(),
           "style": s.mean().item(), "ref_dev": dev.item()}
    return out


def run(cfg, cache, out_path, log=print):
    device = "cuda" if torch.cuda.is_available() and not cfg.get("cpu") else "cpu"
    mu = styles().to(device)
    base = Net().to(device)
    base.load_state_dict(torch.load(cache / "base.pt", map_location=device))
    rm = None
    meta = json.loads((cache / "meta.json").read_text())
    if cfg["env"] == "E2":
        rm = BinCNN().to(device)
        rm.load_state_dict(torch.load(cache / "rm.pt", map_location=device))
        rm.eval()
    env = Env(cfg["env"], mu, device, base, rm=rm, qstd=meta["q_bin_std"], seed=cfg.get("env_seed", 0),
              strength=cfg.get("bias", 1.0))
    seed = cfg["seed"]
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    net = Net().to(device); net.load_state_dict(base.state_dict())
    old = Net().to(device); old.load_state_dict(base.state_dict())
    ref = Net().to(device); ref.load_state_dict(base.state_dict())
    for m in (old, ref):
        m.requires_grad_(False)
    arm = cfg["arm"]
    lr = cfg.get("lr", 1e-4) * arm.get("lr_mult", 1.0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.999))
    ge = torch.Generator(device=device).manual_seed(4242)
    pe = torch.arange(P, device=device).repeat_interleave(4)
    ev = (pe, torch.randn(len(pe), FR, C, generator=ge, device=device))
    running = cr.RunningRewardStd(kind="batch_centered", decay=0.9, lagged=True)
    B, G, N = cfg.get("B", 8), cfg.get("G", 4), cfg.get("updates", 640)
    rows = []
    t0 = time.time()
    tailfrac_acc, sat_acc, n_acc = 0.0, 0.0, 0
    # --- mid-run checkpoint / resume (saved at every eval point, before that update's step) ---
    ckpt_path = Path(str(out_path) + ".ckpt.pt")
    start, prev_seconds = 0, 0.0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        strip = lambda c: {k: v for k, v in c.items() if not k.startswith("_test")}
        if strip(ck["cfg"]) == strip(cfg):
            net.load_state_dict(ck["net"]); old.load_state_dict(ck["old"]); opt.load_state_dict(ck["opt"])
            g.set_state(ck["g"].cpu())
            torch.set_rng_state(ck["torch_rng"].cpu())
            running.__dict__.update(ck["running"])
            rows, start, prev_seconds = ck["rows"], ck["upd"], ck["seconds"]
            log(f"resumed from checkpoint at update {start}")
    lam_now = None
    for upd in range(start, N + 1):
        if upd % cfg.get("eval_every", 20) == 0 and not (upd == start and start > 0):
            row = {"upd": upd, **evaluate(net, ref, env, mu, ev, device),
                   "tail_credit_frac": tailfrac_acc / max(n_acc, 1), "saturation": sat_acc / max(n_acc, 1),
                   "lam": lam_now if upd else None}
            rows.append(row)
            tailfrac_acc, sat_acc, n_acc = 0.0, 0.0, 0
            if upd == N:
                break
            tmpc = Path(str(ckpt_path) + ".tmp")
            torch.save({"cfg": cfg, "upd": upd, "rows": rows, "net": net.state_dict(), "old": old.state_dict(),
                        "opt": opt.state_dict(), "g": g.get_state(), "torch_rng": torch.get_rng_state(),
                        "running": dict(running.__dict__), "seconds": prev_seconds + time.time() - t0}, tmpc)
            os.replace(tmpc, ckpt_path)
            if cfg.get("_test_stop_at") == upd:
                log(f"test stop at {upd}"); sys.exit(17)
        sch = arm.get("knots")
        lam_now = piecewise(sch, upd) if sch else arm.get("lam", 0.0)
        p = torch.randint(0, P, (B,), generator=g, device=device).repeat_interleave(G)
        with torch.no_grad():
            x0 = sample(old, p, torch.randn(B * G, FR, C, generator=g, device=device))
            r = env.reward(x0, p, g).view(B, G, T)
            w, st = credit(r, arm, lam_now, running)
            wg = (w.mean(-1, keepdim=True))
            dev_ = (w - wg).abs()
            tailfrac_acc += float(dev_[..., -TAIL:].sum() / dev_.sum().clamp_min(1e-12))
            sat_acc += st["saturation"]
            n_acc += 1
            wf = w.reshape(B * G, T).repeat_interleave(FPB, dim=1).float()
        loss_tot = 0.0
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.get("t_per_sample", 2)):
            t = 0.02 + 0.96 * torch.rand(B * G, generator=g, device=device)
            eps = torch.randn(x0.shape, generator=g, device=device)
            noised = (1 - t)[:, None, None] * x0 + t[:, None, None] * eps
            cur = net(noised, t, p)
            with torch.no_grad():
                o = old(noised, t, p)
                rf = ref(noised, t, p)
            loss, _ = nft_loss(cur, o, rf, x0, noised, t, wf, beta=1., adv_clip=5., reference_coefficient=1e-4)
            (loss / cfg.get("t_per_sample", 2)).backward()
            loss_tot += loss.item()
        opt.step()
        ema_(old, net, min(0.001 * upd, 0.5))
        if not math.isfinite(loss_tot):
            rows.append({"upd": upd, "error": "nonfinite loss"})
            break
    summary = {"cfg": cfg, "rows": rows, "seconds": prev_seconds + time.time() - t0, "device": device,
               "resumed_from": start}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary))
    os.replace(tmp, out_path)
    if ckpt_path.exists():
        ckpt_path.unlink()
    return summary


def prepare(cache, device, log=print):
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "meta.json").exists():
        return json.loads((cache / "meta.json").read_text())
    mu = styles().to(device)
    base = pretrain_base(mu, device, log=log)
    torch.save(base.state_dict(), cache / "base.pt")
    rm, meta = train_rm(base, mu, device, log=log)
    torch.save(rm.state_dict(), cache / "rm.pt")
    with torch.no_grad():
        g = torch.Generator(device=device).manual_seed(5)
        p = torch.arange(P, device=device).repeat_interleave(16)
        xd = sample_data(len(p), p, mu, g, device)
        xb = sample(base, p, torch.randn(len(p), FR, C, generator=g, device=device))
        meta["data_true"] = float(true_quality(xd, mu[p]).mean())
        meta["base_true"] = float(true_quality(xb, mu[p]).mean())
        meta["base_loud"] = float(features(xb, mu[p])[0].mean())
    (cache / "meta.json").write_text(json.dumps(meta, indent=1))
    log(f"prepared: {meta}")
    return meta


if __name__ == "__main__":
    try:  # opt out of Windows power throttling (hidden detached runs otherwise land on efficiency cores)
        sys.path.insert(0, str(Path(__file__).resolve().parent)); from no_throttle import disable_throttling; disable_throttling()
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--cfg", help="JSON config string")
    ap.add_argument("--out")
    ap.add_argument("--cache", default=str(HERE.parent / "cache" / "synth_v1"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.prepare:
        prepare(Path(a.cache), dev)
    if a.cfg:
        s = run(json.loads(a.cfg), Path(a.cache), Path(a.out))
        last = s["rows"][-1]
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in last.items()}))
        print(f"seconds {s['seconds']:.1f}")
