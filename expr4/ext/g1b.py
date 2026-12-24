"""Wave 33d, G1b branching audit (rules: the stamped G1B_PREREG.md named in the item). Untrained Base model, no training.

For every prompt J fresh Base clips are made with the evaluation sampler (the trunks, x_0). Each trunk latent is noised once per start
level t0 (x_t0 = (1 - t0) x_0 + t0 eps). From that one state one clip is made by the evaluation sampler itself (kind ode) and, for the
levels sde_t_starts and the first sde_trunks trunks only, B clips by a stochastic sampler with independent step noise (kind sde). What
follows from their scores is computed elsewhere, not here.

kind ode: the 50-step Euler loop of the evaluation sampler from step 50 (1 - t0) on, in its dtype and on its rounded time grid. That is
the state in which wave 33a hands over from the adapter to Base (high06: steps 0-19 with the adapter, Base from t = 0.60 on).
kind sde: explicit grid t_i = 1 - i/N (N = 100), start index round((1 - t0) N), and per step of size h = 1/N
    x_{t-h} = x_t - h [2 v(x_t, t) + x_t / (1 - t)] + sqrt(2 t h / (1 - t)) xi,   xi ~ N(0, I)
except the last step (t = h -> 0), which is noise-free: x_0 = x_h - h v(x_h, h). The process has the marginals of the ODE
dx = v dt with x_t = (1 - t) x_0 + t eps and score s = -(x_t + (1 - t) v) / t, at the diffusion level g^2 = 2 t / (1 - t).

The completion replaces only the sampling loop inside the stock generation call (policy._orig_generate_audio); prompt encoding, thread,
precision of the network and audio decoding stay those of every other clip. Item order: stamped rules -> pool facts -> S1 (restart
check, latents only) -> trunks -> completions -> scores. A failed S1 stops the item before the first clip."""
from __future__ import annotations

import contextlib
import json
import math
import re
from pathlib import Path

import numpy as np

import common as C
from ext import check, limit_rows, result

EXPR4 = Path(__file__).resolve().parent.parent
CODE_FIELD = "g1b_code_sha256"
TRUNK_STEPS = 50                                                        # the evaluation sampler; also the grid of kind ode
SAMPLER = {"trunk": "stock_ode", "sde": "flow_sde_em", "ode": "stock_ode_restart"}
EXTRA = ["kind", "t_start", "trunk", "branch", "x0_key", "x0_sha256", "sampler", "noise_level", "grid_steps", "start_index", "eps_seed",
         "step_seed", "t_rounding_max", "v_first_maxdiff", "latent_path", "latent_sha256", "velocity_path", CODE_FIELD]
MERGED = ["prompt_id", "k", "model", "kind", "t_start", "trunk", "branch", "x0_key", "m3", "centroid_hz", "rolloff85_hz", "hf_ratio",
          "bw30_hz", "peak", "rms", "silent", "seed", "eps_seed", "step_seed", "steps", "path", "sha256"]
S1_TOL = 1e-4


# ------------------------------------------------------------------------------------------------------------- the sampler
def grid(n: int) -> list[float]:
    return [1.0 - i / n for i in range(n)] + [0.0]


def start_index(t0: float, n: int) -> int:
    i = round((1.0 - t0) * n)
    if not 0 < i < n or abs(grid(n)[i] - t0) > 1e-9:
        raise ValueError(f"start level {t0} is not an inner point of the {n}-step grid")
    return i


def sde_step(x, v, t: float, h: float, xi):
    """One stochastic step t -> t - h (t < 1). xi has the shape of x."""
    return x - h * (2.0 * v + x / (1.0 - t)) + math.sqrt(2.0 * t * h / (1.0 - t)) * xi


def complete(x, k0: int, n: int, velocity, noise):
    """x at grid(n)[k0] -> x_0. velocity(x, t) is called n - k0 times, noise() n - k0 - 1 times (the last step has none)."""
    ts = grid(n)
    for i in range(k0, n):
        v = velocity(x, ts[i])
        x = x - ts[i] * v if i == n - 1 else sde_step(x, v, ts[i], ts[i] - ts[i + 1], noise())
    return x


def stock_grid(n: int, device, dtype):
    """The time grid of the stock loop (shift 1), rounded to the dtype of the model."""
    import torch
    return torch.linspace(1.0, 0.0, n + 1, device=device, dtype=dtype)


def ode(x, ts, velocity, keep=()):
    """Plain Euler x - v (t - t_next) along ts (floats or tensors); the arithmetic stays in the dtype of x. Returns x_0 and {i: x}."""
    kept = {}
    for i in range(len(ts) - 1):
        if i in keep:
            kept[i] = x.clone()
        x = x - velocity(x, ts[i]) * (ts[i] - ts[i + 1])
    return x, kept


# ------------------------------------------------------------------------------------------------------- inside the generator
class Net:
    """The decoder called exactly as the stock loop does (one cross-attention cache per integration). velocity(x, t) returns the
    dtype of x and records the largest |t passed - t requested| (the decoder takes t in its own dtype)."""

    def __init__(self, policy, cond: dict):
        self.policy, self.cond, self.t_err = policy, cond, 0.0
        self.dtype = cond["ctx"].dtype
        self.reset()

    def reset(self):
        from transformers.cache_utils import DynamicCache, EncoderDecoderCache
        self.cache = EncoderDecoderCache(DynamicCache(), DynamicCache())

    def __call__(self, x, t):
        import torch
        tt = (t * torch.ones((x.shape[0],), device=x.device, dtype=self.dtype)) if torch.is_tensor(t) else \
            torch.full((x.shape[0],), float(t), device=x.device, dtype=self.dtype)
        self.t_err = max(self.t_err, abs(float(tt[0]) - float(t)))
        out = self.policy.model.decoder(hidden_states=x.to(self.dtype), timestep=tt, timestep_r=tt, attention_mask=self.cond["attn"],
                                        encoder_hidden_states=self.cond["enc"], encoder_attention_mask=self.cond["enc_m"],
                                        context_latents=self.cond["ctx"], use_cache=True, past_key_values=self.cache)
        self.cache = out[1]
        return out[0].to(x.dtype)


@contextlib.contextmanager
def sampling_loop(policy, fn):
    """Inside the block the stock generation call runs fn(kw, original) instead of its own sampling loop."""
    orig = policy._orig_generate_audio
    policy._orig_generate_audio = lambda **kw: fn(kw, orig)
    try:
        yield
    finally:
        policy._orig_generate_audio = orig


def _as_stock(x, dtype, secs: float, calls: int) -> dict:
    return {"target_latents": x.to(dtype),
            "time_costs": {"encoder_time_cost": 0.0, "diffusion_time_cost": secs, "diffusion_per_step_time_cost": secs / max(calls, 1),
                           "total_time_cost": secs}}


def noised(x0: np.ndarray, t0: float, eps_seed: int):
    import torch
    x = torch.from_numpy(np.array(x0, dtype=np.float32))
    eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(int(eps_seed)), dtype=torch.float32)
    return (1.0 - t0) * x + t0 * eps


def completion(policy, x_start, kind: str, k0: int, n: int, step_seed, info: dict):
    """The replacement loop of one completion from x_start = the state at step k0 of n. The noise generator is created inside, so a
    retried call repeats the same clip."""
    if kind not in ("sde", "ode"):
        raise ValueError(f"unknown kind {kind!r}")

    def run(kw, orig):
        import time

        import torch
        t = time.perf_counter()
        info.clear()
        with torch.no_grad():
            cond, _ = policy._cond_from_kw(kw)
            net, dev = Net(policy, cond), cond["ctx"].device

            def velocity(x, tc):
                v = net(x, tc)
                if "v_first" not in info:
                    info["v_first"] = v.detach().float().cpu().numpy().copy()
                return v

            if kind == "ode":
                ts = stock_grid(n, dev, net.dtype)
                x, _ = ode(x_start.to(dev, net.dtype)[None], ts[k0:], velocity)
                net.t_err = max(abs(float(a) - b) for a, b in zip(ts[k0:], grid(n)[k0:]))
            else:
                gen = torch.Generator().manual_seed(int(step_seed))
                x = complete(x_start.to(dev, torch.float32)[None], k0, n, velocity,
                             lambda: torch.randn(x_start.shape, generator=gen, dtype=torch.float32)[None].to(dev))
        info.update(t_err=net.t_err, runs=info.get("runs", 0) + 1)
        return _as_stock(x, net.dtype, time.perf_counter() - t, n - k0)
    return run


# ------------------------------------------------------------------------------------------------------------- S1
def s1_loop(policy, n: int, k0s: list[int], seed: int, facts: dict):
    """Restart check with deterministic steps, for one prompt, inside one stock generation call:
    stock  the stock loop runs unchanged; its decoder inputs at the start levels are captured and the loop of kind ode (this file's grid
           and steps) continues from there -> the stock final latent; the two time grids must be identical;
    own    this file's float32 ODE on the n-step grid from noise, then restarted from its own states at k0s -> its own final latent.
    facts[...] = max |difference| per start. Nothing is written; the audio of this call is dropped."""
    def run(kw, orig):
        import torch
        dec, seen = policy.model.decoder, []
        h = dec.register_forward_pre_hook(
            lambda m, a, k: seen.append((k["hidden_states"].detach().clone(), k["timestep"].detach().clone())), with_kwargs=True)
        try:
            res = orig(**kw)
        finally:
            h.remove()
        with torch.no_grad():
            cond, _ = policy._cond_from_kw(kw)
            net = Net(policy, cond)
            stock, ns = res["target_latents"], len(seen)
            ts = stock_grid(ns, stock.device, net.dtype)
            facts["stock_grid_maxdiff"] = max(abs(float(s[1][0]) - float(t)) for s, t in zip(seen, ts))
            for k0 in k0s:
                i = round(k0 * ns / n)
                net.reset()
                x, _ = ode(seen[i][0], ts[i:], net)
                facts[f"stock_from_{i}_of_{ns}"] = float((x.float() - stock.float()).abs().max())
            x1 = torch.randn(stock.shape, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float32).to(stock.device)
            net.reset()
            full, kept = ode(x1, grid(n), net, keep=set(k0s))
            for k0 in k0s:
                net.reset()
                x, _ = ode(kept[k0], grid(n)[k0:], net)
                facts[f"own_from_{k0}_of_{n}"] = float((x - full).abs().max())
            facts["latent_abs_max"] = float(full.abs().max())
            facts["t_rounding_max"] = net.t_err
        return res
    return run


def run_s1(cfg, policy, state, prompts: list[dict], n: int, k0s: list[int], log) -> dict:
    from ext import gen as G
    out = {"tolerance": S1_TOL, "prompts": {}}
    for r in prompts:
        facts: dict = {}
        seed = C.seed_for("expr4x_g1b_s1", r["sample_id"])
        with sampling_loop(policy, s1_loop(policy, n, k0s, seed, facts)):
            G.generate_one(cfg, policy, r["gen_prompt"], seed, state, 1.0, TRUNK_STEPS, log, f"S1 {r['sample_id']}")
        out["prompts"][r["sample_id"]] = facts
        log(f"S1 {r['sample_id']}: {facts}")
    diffs = [v for f in out["prompts"].values() for k, v in f.items() if "_from_" in k]
    same_grid = all(f["stock_grid_maxdiff"] == 0.0 for f in out["prompts"].values())
    out.update(max_abs_diff=max(diffs), n=len(diffs), same_grid=same_grid,
               ok=same_grid and len(diffs) == 2 * len(k0s) * len(prompts) and all(d <= S1_TOL for d in diffs))
    return out


# ------------------------------------------------------------------------------------------------------- guards of the item
def code_identity() -> str:
    """The code that decides how a clip of this item is made."""
    return f"g1b.py:{C.sha256_file(Path(__file__))}"


def check_stamp(exp: dict, base: Path = EXPR4) -> dict:
    """The fixed rules exist: item["stamp"] = {prereg, analysis, sums}, each {file, sha256}; the files in the code tree have those
    sha256 values, and every file listed in the sums file (the time-stamped list), the other two included, lies next to it unchanged.
    Raises otherwise."""
    st = exp.get("stamp") or {}
    if set(st) != {"prereg", "analysis", "sums"}:
        raise RuntimeError(f"stamp must name prereg, analysis and sums, got {sorted(st)}")
    for what, e in st.items():
        p, want = base / str(e.get("file")), str(e.get("sha256"))
        if not re.fullmatch(r"[0-9a-f]{64}", want):
            raise RuntimeError(f"stamp.{what}: no sha256 (the rules are not fixed yet)")
        if not p.is_file():
            raise RuntimeError(f"stamp.{what}: {e.get('file')} is missing")
        if C.sha256_file(p) != want:
            raise RuntimeError(f"stamp.{what}: {e.get('file')} differs from the stamped file")
    sums = base / st["sums"]["file"]
    listed = {}
    for line in filter(str.strip, sums.read_text(encoding="utf-8").splitlines()):
        m = re.fullmatch(r"([0-9a-f]{64})[ \t]+\*?(\S+)", line.strip())
        if not m:
            raise RuntimeError(f"stamp.sums: unreadable line {line[:80]!r}")
        listed[Path(m[2]).name] = m[1]
    for name, want in listed.items():
        if not (sums.parent / name).is_file() or C.sha256_file(sums.parent / name) != want:
            raise RuntimeError(f"stamp.sums: {name} is missing or differs from the list")
    for what in ("prereg", "analysis"):
        if listed.get(Path(st[what]["file"]).name) != st[what]["sha256"]:
            raise RuntimeError(f"stamp.sums does not list the {what} file")
    return {k: v["sha256"] for k, v in st.items()}


def trunk_seed(pid: str, j: int) -> int:
    return C.seed_for("expr4x_g1b_trunk", pid, str(int(j)))


def eps_seed(pid: str, j: int, t0: float) -> int:
    return C.seed_for("expr4x_g1b_eps", pid, str(int(j)), f"{t0:.2f}")


def step_seed(pid: str, j: int, t0: float, b) -> int:
    """b = number of the sde clip; "ode" gives the seed handed to the generation call of the ode clip, which draws nothing from it."""
    return C.seed_for("expr4x_g1b_step", pid, str(int(j)), f"{t0:.2f}", str(b))


def tag(t0: float) -> str:
    return f"t{round(100 * t0):03d}"


def plan(dev: list[dict], exp: dict) -> tuple[list[dict], list[dict]]:
    """(trunk items, completion items); every seed of the item is used once."""
    n, js = int(exp["grid_steps"]), range(int(exp["trunks"]))
    sde_t, sde_j = [float(t) for t in exp["sde_t_starts"]], int(exp["sde_trunks"])
    if not set(sde_t) <= set(map(float, exp["t_starts"])) or not 0 <= sde_j <= len(js) or int(exp["ode_branches"]) < 1:
        raise RuntimeError("the stochastic branches must start from states that also have an ode clip")
    trunks = [{"model": f"g1b_trunk_j{j}", "prompt_id": r["sample_id"], "caption": r["gen_prompt"], "k": 0, "steps": TRUNK_STEPS,
               "block": f"trunk_j{j}", "seed": trunk_seed(r["sample_id"], j), "j": j, "kind": "trunk", "t_start": "trunk",
               "x0_key": f"{r['sample_id']}_j{j}"}
              for r in dev for j in js]
    comps = []
    for r in dev:
        for j in js:
            for t0 in map(float, exp["t_starts"]):
                b_sde = int(exp["branches"]) if t0 in sde_t and j < sde_j else 0
                for kind, count, steps in (("sde", b_sde, n), ("ode", int(exp["ode_branches"]), TRUNK_STEPS)):
                    if kind == "ode" and count > 1:
                        raise RuntimeError("the evaluation sampler has no step noise: more than one ode clip per state is a copy")
                    k0, name = start_index(t0, steps), tag(t0) if kind == "sde" else f"ode_{tag(t0)}"
                    for b in range(count):
                        s = step_seed(r["sample_id"], j, t0, b if kind == "sde" else "ode")
                        comps.append({"model": f"g1b_{name}_j{j}", "prompt_id": r["sample_id"], "caption": r["gen_prompt"], "k": b,
                                      "steps": steps - k0, "block": f"{name}_j{j}", "seed": s, "step_seed": s if kind == "sde" else "",
                                      "j": j, "t0": t0, "kind": kind, "t_start": f"{t0:g}", "k0": k0, "n": steps,
                                      "eps_seed": eps_seed(r["sample_id"], j, t0), "x0_key": f"{r['sample_id']}_j{j}"})
    seeds = [i["seed"] for i in trunks + comps] + sorted({i["eps_seed"] for i in comps})
    if len(set(seeds)) != len(seeds) or len({i["eps_seed"] for i in comps}) != len(dev) * len(js) * len(exp["t_starts"]):
        raise RuntimeError("two random streams of this item share a seed")
    return trunks, comps


def pool_facts(cfg: dict, exp: dict, dev: list[dict], trunks: list[dict], base_sha: str) -> dict:
    """The existing clips used as the reference spread come from the same prompts, texts and model state, and share no trunk seed."""
    p = exp["pool"]
    path = Path(exp["_pool_manifest"]) if exp.get("_pool_manifest") else C.path(cfg, "ext", *str(p["manifest"]).split("/"))
    every = C.read_csv(path)
    rows = [r for r in every if r["model"] == p["model"]]
    texts = {r["sample_id"]: C.sha256_text(r["gen_prompt"]) for r in dev}
    n = {pid: [r for r in rows if r["prompt_id"] == pid] for pid in texts}
    bad = [pid for pid, rs in n.items() if len(rs) != int(p["per_prompt"]) or {r["caption_sha256"] for r in rs} != {texts[pid]}
           or {r["checkpoint_sha256"] for r in rs} != {str(base_sha)}
           or {(float(r["cfg_scale"]), int(r["steps"])) for r in rs} != {(1.0, TRUNK_STEPS)}]
    shared = sorted({int(r["seed"]) for r in every} & {i["seed"] for i in trunks})
    if bad or shared:
        raise RuntimeError(f"reference pool {p['manifest']}: prompts that do not match {bad[:5]}, shared trunk seeds {shared[:5]}")
    return {"manifest": p["manifest"], "manifest_sha256": C.sha256_file(path), "prompts": len(n), "clips": sum(map(len, n.values())),
            "gpu": sorted({r["gpu"] for r in rows}), "shared_seeds": 0}


# ------------------------------------------------------------------------------------------------------- clips and records
def array_sha(a: np.ndarray) -> str:
    import hashlib
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f"{a.dtype.str}{a.shape}".encode() + a.tobytes()).hexdigest()


def _key(r: dict) -> tuple:
    return r["model"], r["prompt_id"], int(r["k"])


class Clips:
    """The clips of the item with one manifest, written after every clip. A clip of an earlier attempt is reused only when its audio and
    latent files are unchanged and seed, text, model state, source latent and code are the same; a clip made by other code or from
    another source is neither reused nor overwritten (the item stops)."""

    def __init__(self, cfg, out: Path, policy, base: dict, order: list[dict], log):
        from ext import gen as G
        self.cfg, self.out, self.policy, self.base, self.log, self.G = cfg, out, policy, base, log, G
        self.man, self.columns, self.code = out / "manifest.csv", G.MANIFEST + EXTRA, code_identity()
        self.order, self.rows, self.new = [_key(i) for i in order], {}, 0
        self.gpu = policy.gpu_name()
        self.have = {_key(r): r for r in C.read_csv(self.man)} if self.man.is_file() else {}
        unknown = sorted(set(self.have) - set(self.order))
        other = sorted({r[CODE_FIELD] for r in self.have.values()} - {self.code})
        if unknown or other:
            raise RuntimeError(f"{self.man.name} of an earlier attempt: clips outside this design {unknown[:3]}, other code {other[:2]}. "
                               "They are neither reused nor overwritten; a person has to move them away")

    def _paths(self, it: dict):
        name = f"{it['model']}/{it['prompt_id']}_k{int(it['k'])}"
        return self.out / "gen" / "audio" / f"{name}.wav", self.out / "gen" / "latents" / f"{name}.npz"

    def reuse(self, it: dict, x0_sha: str):
        r = self.have.get(_key(it))
        if r is None:
            return None
        want = {"seed": it["seed"], "steps": it["steps"], "checkpoint_sha256": self.base["state_sha256"], "x0_sha256": x0_sha,
                "caption_sha256": C.sha256_text(it["caption"]), "kind": it["kind"], "t_start": it["t_start"],
                "eps_seed": it.get("eps_seed", "")}
        diff = [k for k, v in want.items() if str(r[k]) != str(v) and not (k == "x0_sha256" and it["kind"] == "trunk")]
        if diff:
            raise RuntimeError(f"{_key(it)}: the clip of an earlier attempt differs in {diff}; neither reused nor overwritten")
        wav, lat = self._paths(it)
        ok = wav.is_file() and lat.is_file() and C.sha256_file(wav) == r["sha256"] and C.sha256_file(lat) == r["latent_sha256"]
        return r if ok else None

    def write(self, it: dict, gen, latent_dtype, x0_sha: str = "", extra=None) -> dict:
        """gen() -> generate_one(...); the final latent is policy.last_clean of that call."""
        import train as T

        from ext.w33 import _npz_atomic
        wav, lat = self._paths(it)
        wave, sr, retries, secs, probe = gen()
        z = self.policy.last_clean[0].detach().float().cpu().numpy()
        if not np.isfinite(z).all():
            raise RuntimeError(f"{_key(it)}: non-finite latent")
        more = extra() if extra else {}
        a, silent = T.check_audio(wave, sr, self.cfg), float(self.cfg["train"]["guards"]["silent_peak"])
        notes = ([f"peak {a['peak']:.3f} >= 1 (kept raw, float WAV)"] if a["peak"] >= 1.0 else []) + \
            (["silent output (kept)"] if a["peak"] < silent else [])
        for p in (wav, lat):
            p.parent.mkdir(parents=True, exist_ok=True)
        z = z.astype(latent_dtype)
        _npz_atomic(lat, latent=z)
        sha = T.write_wav(wav, wave, sr, self.cfg["train"]["acestep"]["audio_subtype"])
        trunk = it["kind"] == "trunk"
        row = {"model": it["model"], "prompt_id": it["prompt_id"], "k": int(it["k"]), "seed": it["seed"], "cfg_scale": "1",
               "steps": it["steps"], "path": C.rel(self.cfg, wav), "sha256": sha, "gen_seconds": round(secs, 4), "peak": a["peak"],
               "gpu": self.gpu, "block": it["block"], "checkpoint": self.base["label"], "checkpoint_sha256": self.base["state_sha256"],
               "caption_sha256": C.sha256_text(it["caption"]), "rms": a["rms"], "silent": int(a["peak"] < silent), "retries": retries,
               **probe, "notes": "; ".join(notes), "kind": it["kind"], "t_start": it["t_start"], "trunk": it["j"],
               "branch": "" if trunk else int(it["k"]),
               "x0_key": it["x0_key"], "x0_sha256": array_sha(z) if trunk else x0_sha, "sampler": SAMPLER[it["kind"]],
               "noise_level": "sqrt2" if it["kind"] == "sde" else 0, "grid_steps": it["steps"] if trunk else it["n"],
               "start_index": 0 if trunk else it["k0"], "eps_seed": it.get("eps_seed", ""), "step_seed": it.get("step_seed", ""),
               "latent_path": C.rel(self.cfg, lat), "latent_sha256": C.sha256_file(lat), CODE_FIELD: self.code, **more}
        self.new += 1
        return row

    def keep(self, it: dict, row: dict) -> None:
        self.rows[_key(it)] = row
        merged = {**self.have, **self.rows}
        C.write_csv(self.man, [merged[k] for k in self.order if k in merged], self.columns)

    def latent(self, it: dict) -> np.ndarray:
        with np.load(self._paths(it)[1]) as f:
            return f["latent"]


def make_trunks(clips: Clips, trunks: list[dict]) -> dict:
    x0 = {}
    for i, it in enumerate(trunks):
        row = clips.reuse(it, "") or clips.write(
            it, lambda: clips.G.generate_one(clips.cfg, clips.policy, it["caption"], it["seed"], clips.base["state"], 1.0, TRUNK_STEPS,
                                             clips.log, f"{it['model']} {it['prompt_id']}"), np.float32)
        clips.keep(it, row)
        z = clips.latent(it)
        if z.dtype != np.float32 or array_sha(z) != row["x0_sha256"]:
            raise RuntimeError(f"{it['x0_key']}: stored source latent differs from its record")
        x0[it["x0_key"]] = (z, row["x0_sha256"])
        clips.log(f"trunk {i + 1}/{len(trunks)} {it['x0_key']} seed {it['seed']}")
    return x0


def make_completions(clips: Clips, comps: list[dict], x0: dict) -> None:
    from ext.w33 import _npz_atomic
    for i, it in enumerate(comps):
        z, sha = x0[it["x0_key"]]
        row = clips.reuse(it, sha)
        vel = clips.out / "gen" / "velocity" / f"{it['x0_key']}_{tag(it['t0'])}.npz"
        if row is None or not vel.is_file():
            x = noised(z, it["t0"], it["eps_seed"])
            info: dict = {}

            def gen():
                with sampling_loop(clips.policy, completion(clips.policy, x, it["kind"], it["k0"], it["n"], it["step_seed"], info)):
                    return clips.G.generate_one(clips.cfg, clips.policy, it["caption"], it["seed"], clips.base["state"], 1.0, TRUNK_STEPS,
                                                clips.log, f"{it['model']} {it['prompt_id']} k{it['k']}")

            def extra():
                if info.get("runs") != 1:
                    raise RuntimeError(f"{_key(it)}: the completion loop did not run")
                v = info["v_first"][0]
                if vel.is_file():
                    with np.load(vel) as f:
                        if not np.array_equal(f["x"], x.numpy()) or str(f["code"]) != clips.code:
                            raise RuntimeError(f"{vel.name}: stored start state differs or was made by other code")
                        d = float(np.abs(f["v"] - v).max())
                else:
                    _npz_atomic(vel, v=v, x=x.numpy(), t=np.float64(it["t0"]), code=np.array(clips.code))
                    d = 0.0
                return {"t_rounding_max": info["t_err"], "v_first_maxdiff": d, "velocity_path": C.rel(clips.cfg, vel)}

            row = clips.write(it, gen, np.float16, sha, extra)
        clips.keep(it, row)
        if (i + 1) % 24 == 0 or i + 1 == len(comps):
            clips.log(f"completion {i + 1}/{len(comps)} ({clips.new} new clips in this attempt)")


def merged_scores(per: list[dict], rows: list[dict]) -> list[dict]:
    man = {_key(r): r for r in rows}
    out = []
    for p in per:
        m = man[_key(p)]
        if p["sha256"] != m["sha256"]:
            raise RuntimeError(f"{_key(p)}: scored audio is not the generated one")
        out.append({c: p[c] if p.get(c) not in (None, "") else m.get(c, "") for c in MERGED})
    return out


# ------------------------------------------------------------------------------------------------------------- the item
def run(cfg: dict, exp: dict, out: Path, log, policy=None) -> dict:
    from ext import devset as DV
    from ext import gen as G
    from ext import score as S
    out = Path(out)
    stamp = check_stamp(exp, Path(exp.get("_stamp_base") or EXPR4))                 # before a model is loaded
    log(f"stamped rules {stamp}")
    paths = exp.get("_dev_paths") or DV.dev_paths(cfg)
    dev = limit_rows(cfg, DV.load_dev(paths), int(exp["prompts"]))
    n = int(exp["grid_steps"])
    trunks, comps = plan(dev, exp)
    if policy is None:
        policy = G._policy(cfg)
    gpu, want = policy.gpu_name(), exp.get("gpu_contains")
    if want and want.lower() not in str(gpu).lower():
        raise RuntimeError(f"this item needs a {want} card, got {gpu!r}")
    sha0, base = policy.lora_sha256(), G.resolve_model(cfg, "base", policy)
    failed, notes = [], []
    checks = {"gpu": gpu, "code": code_identity(), "stamp": stamp, "pool": pool_facts(cfg, exp, dev, trunks, base["state_sha256"])}
    clips = Clips(cfg, out, policy, base, trunks + comps, log)
    checks["S1"] = run_s1(cfg, policy, base["state"], dev[:int(exp.get("s1_prompts", 2))], n,
                          [start_index(t0, n) for t0 in sorted(map(float, exp["t_starts"]), reverse=True)], log)
    C.write_json(out / "checks.json", checks)
    if not checks["S1"]["ok"]:
        check(failed, "S1_restart", False)
        return result({"clips": 0}, {"clips": len(trunks) + len(comps)}, failed,
                      ["S1 failed: stopped before the first clip"], [out / "checks.json"], checks=checks)
    x0 = make_trunks(clips, trunks)
    make_completions(clips, comps, x0)
    rows = [clips.rows[_key(i)] for i in trunks + comps]
    bad = [_key(r) for r in rows if not G.dit_ok(r)]
    checks["network_calls"] = sum(int(r["dit_calls"]) for r in rows)
    checks["t_rounding_max"] = max(float(r["t_rounding_max"]) for r in rows if r["kind"] != "trunk")
    checks["v_first_maxdiff"] = max(float(r["v_first_maxdiff"]) for r in rows if r["kind"] != "trunk")
    checks["silent"] = sum(int(r["silent"]) for r in rows)
    check(failed, "network_calls_per_clip", not bad)
    check(failed, "files_match_manifest", not G.verify_manifest(cfg, rows))
    check(failed, "distinct_completions", len({r["sha256"] for r in rows if not int(r["silent"])}) == len(rows) - checks["silent"])
    check(failed, "adapter_state_restored", policy.lora_sha256() == sha0)
    S.score_set(cfg, clips.man, out, refs=None, metrics=("m3", "spectral"), embeddings=False, group_by=("block",),
                prompts=DV.prompts_of(dev), log=log)
    scored = merged_scores(C.read_csv(out / "per_clip.csv"), rows)
    C.write_csv(out / "g1b_per_clip.csv", scored, MERGED)
    check(failed, "all_scores_finite", all(math.isfinite(float(r[c])) for r in scored if not int(r["silent"])
                                             for c in ("m3", "centroid_hz")))
    C.write_json(out / "checks.json", checks)
    total = len(trunks) + len(comps)
    want_n = (exp.get("expected") or {}).get("clips")
    if want_n is not None and not (cfg.get("ext_run") or {}).get("limited"):
        check(failed, "design_matches_prereg", total == int(want_n))
    log(json.dumps({k: checks[k] for k in ("network_calls", "t_rounding_max", "v_first_maxdiff", "silent")}))
    return result({"clips": len(rows), "scored": len(scored)}, {"clips": total, "scored": total}, failed, notes,
                  [clips.man, out / "per_clip.csv", out / "g1b_per_clip.csv", out / "set_metrics.json", out / "checks.json"], checks=checks)
