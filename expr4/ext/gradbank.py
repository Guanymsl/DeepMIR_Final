"""X08 fixed-state gradient bank (owner: trainer; PREREG section 1, INTERFACE_EXT "Gradient bank").

States (method, theta): (DDPO, theta0), (DDPO, ddpo_u200), (NFT, theta0), (NFT, nft_u200). theta0 is the initial
LoRA (init seed 42, B = 0, i.e. Base); u200 is the formal round-200 checkpoint of runs/<method>/, sha256-checked
against its META.json and STATUS.json (read-only). For every state: the first n_prompts formal train prompts (formal
order) x n_samples clips, clip seed seed_for("expr4x_gb", <state>, prompt_id, k), <state> in {ddpo_theta0, ddpo_u200,
nft_theta0, nft_u200}; training timesteps randperm(50)[:4] from seed_for("expr4x_gb", <state>, prompt_id, k,
"timestep") (the formal rule, 4 per clip); NFT forward noise seed_for("expr4x_gb", <state>, prompt_id, k, j, "noise").
Every clip is scored with M3 (frozen). Rollouts are the formal ones: DDPO the Flow-SDE trajectory under theta, NFT the
stock ODE under theta_old = theta.

Per-sample LoRA-gradient components (flattened over policy.lora_params, float32, D = number of LoRA parameters):
  DDPO  logp_i = grad sum_{j in ts_i} log p_theta(x_{j+1} | x_j) / (T C)      (the per-element log-ratio of ddpo_update)
        kl_i   = grad sum_{j in ts_i} ||mu_theta - mu_ref||^2 / (T C) / (2 sigma_j^2)
        => the formal DDPO gradient of a group with (clipped) advantages a, at rho = 1 (one inner epoch), is exactly
           sum_i (-a_i logp_i + beta kl_i) / (G t_i)                                  (linear in a)
  NFT   pos_i  = grad sum_j (A_max/beta) mean ||x_t - t v+ - x_0||^2 / w+      (tnft nft_loss with r = 1, c_ref = 0)
        neg_i  = grad sum_j (A_max/beta) mean ||x_t - t v- - x_0||^2 / w-      (r = 0, c_ref = 0; w+- detached)
        ref_i  = grad sum_j mean ||v_theta - v_ref||^2
        => the formal NFT gradient with optimality weights r is sum_i (r_i pos_i + (1 - r_i) neg_i + c ref_i) / (G t_i)
           (linear in r)
Both identities are proven on the CPU test policy against the real ddpo_update / nft_update
(tests/test_ext_train_gradbank.py) and re-checked on the GPU for one prompt per state (meta.json "linearity").

Outputs (out = $EXPR4_ROOT/ext/X08_gradbank/):
  gram_<method>_<theta>.npz   gram (n x n float64, the exact Gram matrix of all n = samples x components vectors),
                              labels (structured: sample, component, prompt, k), rewards (per sample), prompts, ks,
                              seeds, timesteps, sketch_scale (n float64), components, method, state
  sketch_<method>_<theta>.npy CountSketch(16384) of every vector, float16, row-normalised:
                              sketch = npy.astype(float64) * sketch_scale[:, None]
  meta.json                   definitions, sizes, seeds, timings, linearity checks
Memory: the n x D float32 vectors of one state (34 GB for an NFT state, 23 GB for a DDPO state) are streamed to
column-block files under <out>/_scratch (or the disk named by $EXPR4_SCRATCH / exp["scratch"]); only one block
(<= 2 GB) is in RAM while the Gram matrix is accumulated block by block in float64 (G += X_b X_b^T, on the GPU when
available). If that disk is too small the vectors are kept in RAM instead (RSS + vectors + 4 GB <= ram_budget_gb,
default 46 GB; the job's limit is 64 GB). Block files are removed once the state's Gram matrix is written.
Resume: finished states are skipped (verified by sha256 in meta); an interrupted state continues from its last
complete prompt (block files truncated to the recorded vector count; RAM mode restarts the state).
"""
from __future__ import annotations

import copy
import math
import os
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import torch

import common as C

STATES = {"ddpo_theta0": ("ddpo", False), "ddpo_u200": ("ddpo", True),          # (method, formal final checkpoint?)
          "nft_theta0": ("diffusion_nft", False), "nft_u200": ("diffusion_nft", True)}
COMPONENTS = {"ddpo": ("logp", "kl"), "diffusion_nft": ("pos", "neg", "ref")}
FILE_METHOD = {"ddpo": "ddpo", "diffusion_nft": "nft"}
SKETCH_DIM = 16384
LABEL_DTYPE = [("sample", "<i4"), ("component", "<U8"), ("prompt", "<U64"), ("k", "<i4")]


# ---------------------------------------------------------------------------------------------------- components
def _flat(grads) -> torch.Tensor:
    return torch.cat([g.reshape(-1).float() for g in grads])


def _grad(y: torch.Tensor, params, retain: bool) -> torch.Tensor:
    g = torch.autograd.grad(y, params, retain_graph=retain, allow_unused=True)
    return _flat([torch.zeros_like(p) if gi is None else gi for gi, p in zip(g, params)])


def ddpo_components(policy, tr, ts: list[int]) -> dict:
    """logp_i and kl_i of one Flow-SDE trajectory over its training timesteps (the ddpo_update terms)."""
    params, dev = policy.lora_params, policy.device
    frames, channels = tr.xs.shape[-2:]
    with torch.no_grad(), policy.use_state(policy.reference_state):
        ref = {j: policy.log_probability(tr, j)[2].float().cpu() for j in ts}
    out = {"logp": None, "kl": None}
    vals = {"logp": [], "kl": []}
    for j in ts:
        _, joint, mean, _ = policy.log_probability(tr, j)
        lp = joint[0] / (frames * channels)
        kl = (mean - ref[j].to(dev)).square().mean() / (2 * tr.stds[j] ** 2)
        if not (torch.isfinite(lp) and torch.isfinite(kl)):
            raise FloatingPointError("non-finite DDPO log-probability or KL in the gradient bank")
        for name, y, keep in (("logp", lp, True), ("kl", kl, False)):
            g = _grad(y, params, keep)
            out[name] = g if out[name] is None else out[name] + g
        vals["logp"].append(float(lp.detach()))
        vals["kl"].append(float(kl.detach()))
        del joint, mean, lp, kl
    return {"grads": out, "values": vals}


def nft_components(policy, clean, cond, ts: list[int], noise_seeds: dict, ncfg: dict, adv_clip: float) -> dict:
    """pos_i, neg_i, ref_i of one clip (theta_old = the policy's old_state, normally = theta) over its timesteps."""
    from tnft.objective import nft_loss
    params, dev = policy.lora_params, policy.device
    x0 = clean.to(dev)
    beta = float(ncfg["beta"])
    one = torch.ones(1, device=dev)
    out = {"pos": None, "neg": None, "ref": None}
    vals = {"pos": [], "neg": [], "ref": []}
    for j in ts:
        t = torch.tensor([policy.ts[j]], device=dev)
        g = torch.Generator(device=dev).manual_seed(int(noise_seeds[j]))
        noise = torch.randn(x0.shape, generator=g, device=dev)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * noise
        with torch.no_grad():
            with policy.use_state(policy.old_state):
                old = policy.velocity(xt, t, cond).detach()
            with policy.use_state(policy.reference_state):
                ref = policy.velocity(xt, t, cond).detach()
        cur = policy.velocity(xt, t, cond)
        lpos, _ = nft_loss(cur, old, ref, x0, xt, t, one, beta=beta, adv_clip=adv_clip, reference_coefficient=0.0)
        lneg, _ = nft_loss(cur, old, ref, x0, xt, t, 0 * one, beta=beta, adv_clip=adv_clip, reference_coefficient=0.0)
        b, f, ch = cur.shape
        valid = torch.ones((b, f), device=cur.device, dtype=torch.bool)       # nft_loss `average`, full mask
        dref = (((cur - ref).square() * valid[..., None]).sum((1, 2)) / (valid.sum(-1) * ch)).mean()
        for name, y, keep in (("pos", lpos, True), ("neg", lneg, True), ("ref", dref, False)):
            if not torch.isfinite(y):
                raise FloatingPointError(f"non-finite NFT {name} term in the gradient bank")
            gr = _grad(y, params, keep)
            out[name] = gr if out[name] is None else out[name] + gr
            vals[name].append(float(y.detach()))
        del cur, old, ref, lpos, lneg, dref
    return {"grads": out, "values": vals}


class GradCapture:
    """Optimizer stand-in for ddpo_update / nft_update: step() records the (clipped) gradient instead of stepping."""

    def __init__(self, params):
        self.params = list(params)
        self.param_groups = [{"params": self.params, "lr": 0.0}]
        self.grad = None

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            p.grad = None

    def step(self):
        self.grad = _flat([torch.zeros_like(p) if p.grad is None else p.grad.detach() for p in self.params])


def ddpo_combination(comp: list[dict], adv, beta: float, ts: list[list[int]]) -> torch.Tensor:
    n = len(comp)
    return sum((-float(a) * c["grads"]["logp"] + beta * c["grads"]["kl"]) / (n * len(t)) for c, a, t in zip(comp, adv, ts))


def nft_combination(comp: list[dict], r, c_ref: float, ts: list[list[int]]) -> torch.Tensor:
    n = len(comp)
    return sum((float(w) * c["grads"]["pos"] + (1 - float(w)) * c["grads"]["neg"] + c_ref * c["grads"]["ref"])
               / (n * len(t)) for c, w, t in zip(comp, r, ts))


def linearity_check(policy, method: str, cfg: dict, prompt: str, seeds: list[int], ts: list[list[int]],
                    adv, noise: list[dict] | None = None) -> dict:
    """The formal update's gradient (ddpo_update / nft_update with a capturing optimizer, no clipping) versus the
    linear combination of the bank components, at the policy's current state (theta_old = theta for NFT)."""
    from algorithms.ddpo import ddpo_rollout, ddpo_update
    from algorithms.diffusion_nft import nft_update, nft_weights
    tc = cfg["train"]
    clip = float(tc["advantage"]["clip"])
    adv = torch.as_tensor(adv, dtype=torch.float32)
    cap = GradCapture(policy.lora_params)
    if method == "ddpo":
        trajs = [ddpo_rollout(policy, prompt, s) for s in seeds]
        comp = [ddpo_components(policy, tr, t) for tr, t in zip(trajs, ts)]
        a, beta = adv.clamp(-clip, clip), float(tc["ddpo"]["kl_beta"])
        want = ddpo_combination(comp, a, beta, ts)
        scale = sum((abs(float(ai)) * float(c["grads"]["logp"].norm()) + beta * float(c["grads"]["kl"].norm()))
                    / (len(comp) * len(t)) for c, ai, t in zip(comp, a, ts))
        ddpo_update(policy, cap, trajs, ts, adv, tc["ddpo"], clip, 1e30, 0)
    else:
        saved_old = {k: v.clone() for k, v in policy.old_state.items()}
        items = [policy.sample(prompt, [s], old=True)[:2] for s in seeds]
        comp = [nft_components(policy, cl, co, t, nz, tc["diffusion_nft"], clip) for (cl, co), t, nz in zip(items, ts, noise)]
        r = nft_weights(adv, clip)
        cref = float(tc["diffusion_nft"]["reference_coefficient"])
        want = nft_combination(comp, r, cref, ts)
        scale = sum((float(w) * float(c["grads"]["pos"].norm()) + (1 - float(w)) * float(c["grads"]["neg"].norm())
                     + cref * float(c["grads"]["ref"].norm())) / (len(comp) * len(t)) for c, w, t in zip(comp, r, ts))
        nft_update(policy, cap, items, r, ts, noise, tc["diffusion_nft"], clip, 1e30, 0)
        policy.old_state = saved_old                       # nft_update moved theta_old towards theta (= theta)
    got = cap.grad
    err = float((got.double() - want.double()).norm())
    nrm = float(want.double().norm())
    # rel_err: relative to the magnitude of the terms being combined (sum of their norms), the scale of floating-point
    # rounding; a wrong decomposition gives errors of the order of the terms themselves (rel_err ~ 1)
    return {"method": method, "abs_err": err, "norm": nrm, "terms_scale": scale,
            "rel_err": err / scale if scale > 0 else err, "rel_err_vs_norm": err / nrm if nrm > 0 else err,
            "n": len(seeds)}


# ---------------------------------------------------------------------------------------------------- sketch / blocks
class CountSketch:
    def __init__(self, D: int, dim: int = SKETCH_DIM, seed: int | None = None, device="cpu"):
        seed = C.seed_for("expr4x_gb", "countsketch") if seed is None else seed
        g = torch.Generator().manual_seed(int(seed))
        self.h = torch.randint(0, dim, (D,), generator=g).to(device)
        self.s = (torch.randint(0, 2, (D,), generator=g) * 2 - 1).to(device, torch.float64)
        self.dim, self.D, self.seed = dim, D, int(seed)

    def __call__(self, v: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.dim, dtype=torch.float64, device=v.device)
        return out.index_add_(0, self.h.to(v.device), self.s.to(v.device) * v.double())


class BlockStore:
    """n x D float32 vectors written row by row into column blocks (one file per block, rows appended), so the
    Gram matrix can be accumulated one block at a time. Plain file I/O (no mmap), so the page cache never counts
    towards the job's RSS."""

    def __init__(self, folder: Path, D: int, block_cols: int):
        self.folder, self.D = Path(folder), int(D)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.bounds = [(a, min(a + block_cols, D)) for a in range(0, D, block_cols)]
        self.files = [self.folder / f"block_{i:04d}.f32" for i in range(len(self.bounds))]
        self.handles = None

    def rows(self) -> int:
        sizes = {f.stat().st_size // (4 * (b - a)) if f.is_file() else 0 for f, (a, b) in zip(self.files, self.bounds)}
        return min(sizes) if sizes else 0

    def truncate(self, n: int) -> None:
        for f, (a, b) in zip(self.files, self.bounds):
            if f.is_file():
                os.truncate(f, n * 4 * (b - a))
            elif n:
                raise RuntimeError(f"block file {f} missing")

    def open(self) -> None:
        self.handles = [open(f, "ab") for f in self.files]

    def append(self, v: torch.Tensor) -> None:
        x = v.detach().float().cpu().numpy()
        if x.shape != (self.D,):
            raise ValueError(f"vector of shape {x.shape}, expected ({self.D},)")
        for h, (a, b) in zip(self.handles, self.bounds):
            h.write(np.ascontiguousarray(x[a:b], dtype="<f4").tobytes())

    def flush(self) -> None:
        for h in self.handles or []:
            h.flush()
            os.fsync(h.fileno())

    def close(self) -> None:
        for h in self.handles or []:
            h.close()
        self.handles = None

    def gram(self, n: int, device: str = "cpu") -> np.ndarray:
        """Exact Gram matrix sum_b X_b X_b^T in float64 (float32 entries are exact in float64)."""
        G = torch.zeros(n, n, dtype=torch.float64, device=device)
        for f, (a, b) in zip(self.files, self.bounds):
            x = np.fromfile(f, dtype="<f4", count=n * (b - a)).reshape(n, b - a)
            X = torch.from_numpy(x).to(device=device, dtype=torch.float64)
            G += X @ X.T
            del X, x
        G = G.cpu().numpy()
        return np.triu(G) + np.triu(G, 1).T                # exactly symmetric (BLAS X X^T need not be)

    def vectors(self, n: int) -> np.ndarray:
        """All vectors as an n x D float32 array (tests only; RAM n x D x 4 bytes)."""
        return np.concatenate([np.fromfile(f, dtype="<f4", count=n * (b - a)).reshape(n, b - a)
                               for f, (a, b) in zip(self.files, self.bounds)], axis=1)


class RamStore:
    """BlockStore interface with the n x D float32 vectors in RAM (one preallocated array; RSS grows as rows are
    written). Used when the scratch disk is too small; not resumable within a state (a rerun restarts the state)."""

    def __init__(self, n_max: int, D: int, block_cols: int):
        self.D, self.n = int(D), 0
        self.X = np.empty((int(n_max), self.D), dtype=np.float32)
        self.bounds = [(a, min(a + block_cols, D)) for a in range(0, D, block_cols)]

    def rows(self) -> int:
        return self.n

    def truncate(self, n: int) -> None:
        if n > self.n:
            raise RuntimeError(f"RAM store holds {self.n} rows, cannot keep {n}")
        self.n = n

    def open(self) -> None:
        pass

    def append(self, v: torch.Tensor) -> None:
        x = v.detach().float().cpu().numpy()
        if x.shape != (self.D,):
            raise ValueError(f"vector of shape {x.shape}, expected ({self.D},)")
        self.X[self.n] = x
        self.n += 1

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def gram(self, n: int, device: str = "cpu") -> np.ndarray:
        G = torch.zeros(n, n, dtype=torch.float64, device=device)
        for a, b in self.bounds:
            X = torch.from_numpy(np.ascontiguousarray(self.X[:n, a:b])).to(device=device, dtype=torch.float64)
            G += X @ X.T
            del X
        G = G.cpu().numpy()
        return np.triu(G) + np.triu(G, 1).T

    def vectors(self, n: int) -> np.ndarray:
        return self.X[:n].copy()


def choose_store(mode: str, scratch: Path, out: Path, n_vec: int, D: int, ram_budget_gb: float) -> str:
    """disk (resumable block files on scratch) if it has room for all vectors of the state, else RAM if
    the current RSS + the vectors + 4 GB stay within ram_budget_gb, else an error before any GPU work."""
    need = n_vec * D * 4
    probe = scratch if scratch.exists() else (scratch.parent if scratch.parent.exists() else out)
    free = shutil.disk_usage(probe).free
    ram_ok = C.rss_gb() + need / 1e9 + 4.0 <= ram_budget_gb
    if mode == "disk" or (mode == "auto" and free >= 1.05 * need):
        if free < 1.05 * need and mode == "disk":
            raise RuntimeError(f"{free / 1e9:.1f} GB free on the scratch disk, {need / 1e9:.1f} GB needed")
        return "disk"
    if mode in ("ram", "auto") and ram_ok:
        return "ram"
    raise RuntimeError(f"gradient bank needs {need / 1e9:.1f} GB: {free / 1e9:.1f} GB free on the scratch disk "
                       f"({probe}) and RAM budget {ram_budget_gb} GB (RSS {C.rss_gb():.1f} GB); set $EXPR4_SCRATCH "
                       "to a larger disk or raise ram_budget_gb")


# ---------------------------------------------------------------------------------------------------- states
def formal_lora(cfg: dict, method: str, rnd: int) -> tuple[dict, dict]:
    """LoRA of runs/<method>/checkpoints/round_XXX (read-only), sha256-checked against META.json and STATUS.json."""
    import train as T
    d = C.path(cfg, "runs", method, "checkpoints", T.ckpt_name(rnd))
    meta = T.complete_checkpoint(d)
    st = C.read_json(C.path(cfg, "runs", method, "STATUS.json"), {}) or {}
    if not meta:
        raise FileNotFoundError(f"formal checkpoint runs/{method}/checkpoints/{T.ckpt_name(rnd)} missing or incomplete")
    if st.get("state") != "PASS" or (st.get("checkpoints") or {}).get(T.ckpt_name(rnd)) != meta["state_sha256"]:
        raise RuntimeError(f"runs/{method}/{T.ckpt_name(rnd)} does not match its PASS STATUS record")
    sd = torch.load(d / "state.pt", map_location="cpu", weights_only=False)
    if sd.get("fingerprint") != C.train_fingerprint(cfg):
        raise RuntimeError(f"runs/{method}/{T.ckpt_name(rnd)} was trained under another config (fingerprint differs)")
    return sd["lora"], {"checkpoint": f"runs/{method}/checkpoints/{T.ckpt_name(rnd)}", "state_sha256": meta["state_sha256"],
                        "lora_sha256": meta["lora_sha256"], "fingerprint": sd.get("fingerprint"),
                        "reference_sha256": sd.get("reference_sha256")}


def _scratch_root(exp: dict, out: Path) -> Path:
    """Folder for the block files (about 34 GB per NFT state, 23 GB per DDPO state; deleted when the state's Gram
    matrix is written): <out>/_scratch (inside the experiment folder, INTERFACE_EXT write rule) unless the operator
    names another disk (exp["scratch"] or $EXPR4_SCRATCH). The folder name is stable for one output folder, so a
    resubmitted job resumes from the block files of the previous one. Too little disk -> the vectors stay in RAM."""
    tag = C.sha256_text(str(Path(out).resolve()))[:12]
    for cand in (exp.get("scratch"), os.environ.get("EXPR4_SCRATCH")):
        if cand and Path(cand).is_dir() and os.access(cand, os.W_OK):
            d = Path(cand) / f"expr4x_gradbank_{tag}"
            d.mkdir(mode=0o700, exist_ok=True)
            return d
    return out / "_scratch"


def bank_state(policy, reward, cfg: dict, state: str, prompts: list[dict], n_samples: int, out: Path, scratch: Path,
               log, *, lora: dict, lora_info: dict, block_bytes: float = 2e9, gram_device: str | None = None,
               store_mode: str = "auto", ram_budget_gb: float = 46.0) -> dict:
    """One state: rollouts, M3, per-sample components -> block files + sketches -> exact Gram -> npz / npy.
    Resumable per prompt (progress_<state>.json)."""
    import train as T
    from algorithms.ddpo import ddpo_rollout
    method, _ = STATES[state]
    comps = COMPONENTS[method]
    tc = cfg["train"]
    tps, steps = int(tc["train_timesteps_per_sample"]), int(tc["acestep"]["steps"])
    clip = float(tc["advantage"]["clip"])
    text_field = tc["reward"]["text_field"]
    fm = FILE_METHOD[method]
    theta = state.split("_", 1)[1]
    gram_path, sketch_path = out / f"gram_{fm}_{theta}.npz", out / f"sketch_{fm}_{theta}.npy"
    prog_path = out / f"progress_{state}.json"
    policy.assign(lora)
    policy.old_state = {k: v.clone() for k, v in lora.items()}            # theta_old = theta
    D = sum(p.numel() for p in policy.lora_params)
    n_vec_total = len(prompts) * n_samples * len(comps)
    block_cols = max(1, int(block_bytes // (8 * n_vec_total)))
    mode = choose_store(store_mode, scratch, out, n_vec_total, D, ram_budget_gb)
    log(f"gradbank {state}: {n_vec_total} vectors x {D} ({n_vec_total * D * 4 / 1e9:.1f} GB fp32) in "
        f"{'block files under ' + str(scratch / state) if mode == 'disk' else 'RAM'}")

    def new_store():
        return BlockStore(scratch / state, D, block_cols) if mode == "disk" else RamStore(n_vec_total, D, block_cols)
    store = new_store()
    sketch = CountSketch(D, device=policy.device)
    prog = C.read_json(prog_path)
    key = {"state": state, "prompts": [p["sample_id"] for p in prompts], "n_samples": n_samples, "D": D,
           "lora_sha256": policy.lora_sha256(lora), "block_cols": block_cols, "components": list(comps)}
    if not prog or prog.get("key") != key or store.rows() < prog.get("n_vectors", 0):
        if prog:
            log(f"gradbank {state}: progress record does not match (or block files lost); restarting the state")
        shutil.rmtree(scratch / state, ignore_errors=True)
        store = new_store()
        prog = {"key": key, "done_prompts": 0, "n_vectors": 0, "samples": [], "seconds": 0.0}
        (out / f"partial_sketch_{state}.npy").unlink(missing_ok=True)
    store.truncate(prog["n_vectors"])
    sk_rows = list(np.load(out / f"partial_sketch_{state}.npy"))[: prog["n_vectors"]] if prog["n_vectors"] else []
    sk_scale = list(prog.get("sketch_scale", []))
    if len(sk_rows) != prog["n_vectors"] or len(sk_scale) != prog["n_vectors"]:
        raise RuntimeError(f"gradbank {state}: partial sketch rows differ from the progress record")
    store.open()
    t_state = time.time()
    try:
        for pi in range(prog["done_prompts"], len(prompts)):
            row = prompts[pi]
            pid, prompt, text = row["sample_id"], row["gen_prompt"], row[text_field]
            seeds = [C.seed_for("expr4x_gb", state, pid, k) for k in range(n_samples)]
            ts = [torch.randperm(steps, generator=torch.Generator().manual_seed(
                C.seed_for("expr4x_gb", state, pid, k, "timestep")))[:tps].tolist() for k in range(n_samples)]
            waves, data = [], []
            for k, s in enumerate(seeds):
                if method == "ddpo":
                    tr, _ = T.with_retries(lambda: ddpo_rollout(policy, prompt, s), int(tc["gen_retries"]), log,
                                           f"gradbank {state} {pid} k{k}")
                    data.append(tr)
                    wave, sr = tr.audio, tr.sample_rate
                else:
                    (clean, cond, audios), _ = T.with_retries(lambda: policy.sample(prompt, [s], old=True),
                                                              int(tc["gen_retries"]), log, f"gradbank {state} {pid} k{k}")
                    data.append((clean, cond))
                    wave, sr = audios[0]
                T.check_audio(wave, sr, cfg)
                waves.append(wave.float())
            rewards = reward.score(torch.stack(waves), sr, [text] * n_samples)
            samples = []
            for k in range(n_samples):
                if method == "ddpo":
                    c = ddpo_components(policy, data[k], ts[k])
                else:
                    noise = {j: C.seed_for("expr4x_gb", state, pid, k, j, "noise") for j in ts[k]}
                    c = nft_components(policy, data[k][0], data[k][1], ts[k], noise, tc["diffusion_nft"], clip)
                for name in comps:
                    v = c["grads"][name]
                    if not torch.isfinite(v).all():
                        raise FloatingPointError(f"non-finite {name} gradient ({state}, {pid}, k{k})")
                    store.append(v)
                    sv = sketch(v)
                    sc = float(sv.abs().max()) or 1.0
                    sk_rows.append((sv / sc).cpu().numpy().astype(np.float16))
                    sk_scale.append(sc)
                samples.append({"prompt": pid, "k": k, "seed": seeds[k], "timesteps": ts[k], "reward": float(rewards[k]),
                                "values": c["values"]})
                del c
            store.flush()
            tmp = out / f"partial_sketch_{state}.tmp.npy"
            np.save(tmp, np.stack(sk_rows))
            os.replace(tmp, out / f"partial_sketch_{state}.npy")          # atomic; extra rows are trimmed on resume
            prog.update(done_prompts=pi + 1, n_vectors=len(sk_rows), samples=prog["samples"] + samples,
                        sketch_scale=sk_scale, seconds=prog["seconds"] + time.time() - t_state)
            t_state = time.time()
            C.write_json(prog_path, prog)
            log(f"gradbank {state}: prompt {pi + 1}/{len(prompts)} done ({len(sk_rows)} vectors), "
                f"rewards {np.round(np.asarray(rewards), 3).tolist()}")
    finally:
        store.close()
    n = prog["n_vectors"]
    if n != n_vec_total:
        raise RuntimeError(f"gradbank {state}: {n} vectors, expected {n_vec_total}")
    t0 = time.time()
    dev = gram_device or ("cuda" if torch.cuda.is_available() else "cpu")
    gram = store.gram(n, device=dev)
    smp = prog["samples"]
    labels = np.array([(si, comp, s["prompt"], s["k"]) for si, s in enumerate(smp) for comp in comps], dtype=LABEL_DTYPE)
    tmp = gram_path.with_name(gram_path.name + ".tmp.npz")
    np.savez(tmp, gram=gram, labels=labels, rewards=np.array([s["reward"] for s in smp], dtype=np.float64),
             prompts=np.array([s["prompt"] for s in smp]), ks=np.array([s["k"] for s in smp], dtype=np.int32),
             seeds=np.array([s["seed"] for s in smp], dtype=np.int64),
             timesteps=np.array([s["timesteps"] for s in smp], dtype=np.int32),
             sketch_scale=np.asarray(sk_scale, dtype=np.float64), components=np.array(comps), method=np.array(method),
             state=np.array(state))
    os.replace(tmp, gram_path)
    tmp = sketch_path.with_name(sketch_path.name + ".tmp.npy")
    np.save(tmp, np.stack(sk_rows).astype(np.float16))
    os.replace(tmp, sketch_path)
    rec = {"state": state, "method": method, "theta": theta, "n_samples": len(smp), "n_vectors": n, "D": D,
           "components": list(comps), "lora_sha256": policy.lora_sha256(lora), "lora_source": lora_info,
           "gram": gram_path.name, "gram_sha256": C.sha256_file(gram_path), "sketch": sketch_path.name,
           "sketch_sha256": C.sha256_file(sketch_path), "block_cols": block_cols, "n_blocks": len(store.bounds),
           "vector_store": mode,
           "gram_device": dev, "gram_seconds": time.time() - t0, "seconds": prog["seconds"],
           "reward_mean": float(np.mean([s["reward"] for s in smp])), "gpu": C.gpu_name(),
           "values_mean": {c: float(np.mean([np.mean(s["values"][c]) for s in smp])) for c in comps}}
    shutil.rmtree(scratch / state, ignore_errors=True)
    (out / f"partial_sketch_{state}.npy").unlink(missing_ok=True)
    return rec


def state_complete(out: Path, rec: dict | None) -> bool:
    return bool(rec) and all((out / rec[k]).is_file() and C.sha256_file(out / rec[k]) == rec[f"{k}_sha256"]
                             for k in ("gram", "sketch"))


# ---------------------------------------------------------------------------------------------------- handler
def expected_counts(exp: dict) -> dict:
    states = list(exp.get("states") or STATES)
    n = int(exp.get("n_prompts", 32)) * int(exp.get("n_samples", 16))
    return {"states": len(states), "samples": {s: n for s in states},
            "vectors": {s: n * len(COMPONENTS[STATES[s][0]]) for s in states},
            "gram_files": len(states), "sketch_files": len(states), "linearity_pass": len(states)}


def run(cfg: dict, exp: dict, out, log=None, *, policy=None, reward=None) -> dict:
    """`grad_bank` handler (X08). STATUS.json is rewritten on every exit path; exceptions are re-raised."""
    from ext.train_variant import formal_base, run_flags, write_ext_status
    import train as T
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = log or C.Log(out / "gradbank.log")
    started = time.time()
    flags = run_flags(cfg, exp)
    exp_id, typ = str(exp.get("id", "X08_gradbank")), str(exp.get("type", "grad_bank"))
    states = list(exp.get("states") or STATES)
    n_prompts, n_samples = int(exp.get("n_prompts", 32)), int(exp.get("n_samples", 16))
    if flags.get("limit_prompts") is not None:
        n_prompts = max(1, min(n_prompts, int(flags["limit_prompts"])))
    limited = flags.get("limit_prompts") is not None or flags.get("limit_rounds") is not None
    expected = expected_counts(dict(exp, n_prompts=n_prompts, states=states))
    if not limited and exp.get("expected") is not None and exp["expected"] != expected_counts(exp):
        raise ValueError(f"{exp_id}: YAML `expected` {exp['expected']} differs from {expected_counts(exp)}")
    tol = float(exp.get("linearity_tol", 0.05))
    monitor = C.ResourceMonitor().start()
    old_term = signal.signal(signal.SIGTERM, T._sigterm) if hasattr(signal, "SIGTERM") else None
    own_reward = reward is None
    meta_path = out / "meta.json"
    meta = C.read_json(meta_path) or {}
    counts, notes = {}, []
    try:
        base = formal_base(cfg)
        if not flags["mock_rm"]:
            C.verify_lock(base)
        prompts = C.train_sequence(C.load_split(base, "train"))[:n_prompts]
        if len(prompts) != n_prompts:
            raise RuntimeError(f"{len(prompts)} train prompts, need {n_prompts}")
        key = {"prompts": [p["sample_id"] for p in prompts], "n_samples": n_samples, "states": states,
               "train_fingerprint": C.train_fingerprint(base), "mock_rm": flags["mock_rm"]}
        if meta.get("key") != key:
            meta = {"key": key, "states": {}, "linearity": {}}
        todo = [s for s in states if not (state_complete(out, meta["states"].get(s)) and
                                         (meta["linearity"].get(s) or {}).get("pass"))]
        if todo:
            from ext.train_variant import reset_policy
            if policy is None:
                from algorithms.policy import build_policy
                policy = build_policy(base)
            reset_policy(policy, base, int(base["train"]["lora"]["init_seed"]))     # theta0 = the formal initial LoRA
            if reward is None:
                import reward as R
                reward = R.build_reward(base, mock=flags["mock_rm"])
            scratch = _scratch_root(exp, out)
            theta0 = {k: v.clone() for k, v in policy.reference_state.items()}
            for s in todo:
                method, final = STATES[s]
                rnd = int(base["train"]["rounds"])             # the formal final round (200)
                if not final:
                    lora, info = theta0, {"checkpoint": "initial LoRA (B = 0, init seed "
                                                        f"{base['train']['lora']['init_seed']})"}
                else:
                    lora, info = formal_lora(base, method, rnd)
                    if info["reference_sha256"] != policy.lora_sha256(policy.reference_state):
                        raise RuntimeError(f"{info['checkpoint']} was trained from another LoRA init")
                t0 = time.time()
                if not (state_complete(out, meta["states"].get(s))):
                    meta["states"][s] = bank_state(policy, reward, base, s, prompts, n_samples, out, scratch, log,
                                                   lora=lora, lora_info=info,
                                                   block_bytes=float(exp.get("block_bytes", 2e9)),
                                                   store_mode=str(exp.get("vector_store", "auto")),
                                                   ram_budget_gb=float(exp.get("ram_budget_gb", 46.0)))
                    C.write_json(meta_path, meta)
                # GPU re-check of the linearity the offline analysis relies on (one prompt, 4 clips, fresh seeds)
                policy.assign(lora)
                policy.old_state = {k: v.clone() for k, v in lora.items()}
                pid = prompts[0]["sample_id"]
                lseeds = [C.seed_for("expr4x_gb", s, pid, "linearity", k) for k in range(4)]
                lts = [torch.randperm(int(base["train"]["acestep"]["steps"]), generator=torch.Generator().manual_seed(
                    C.seed_for("expr4x_gb", s, pid, "linearity", k, "timestep")))[:int(base["train"]["train_timesteps_per_sample"])].tolist()
                    for k in range(4)]
                lnoise = [{j: C.seed_for("expr4x_gb", s, pid, "linearity", k, j, "noise") for j in lts[k]} for k in range(4)]
                lc = linearity_check(policy, method, base, prompts[0]["gen_prompt"], lseeds, lts,
                                     [1.5, -0.5, 0.25, -1.25], lnoise)
                lc["pass"] = bool(lc["rel_err"] <= tol)
                lc["tol"] = tol
                meta["linearity"][s] = lc
                meta["states"][s]["wall_seconds_incl_linearity"] = time.time() - t0
                C.write_json(meta_path, meta)
                log(f"gradbank {s}: linearity rel err {lc['rel_err']:.3g} ({'PASS' if lc['pass'] else 'FAIL'})")
            shutil.rmtree(scratch, ignore_errors=True)
        else:
            log(f"{exp_id}: every state complete; outputs re-verified")
        meta.update(definitions=__doc__.split("Outputs")[0].strip(), sketch={"dim": SKETCH_DIM,
                    "seed": C.seed_for("expr4x_gb", "countsketch"), "storage": "float16 rows / sketch_scale"},
                    n_prompts=n_prompts, n_samples=n_samples, mock_rm=flags["mock_rm"])
        C.write_json(meta_path, meta)
        done = [s for s in states if state_complete(out, meta["states"].get(s))]
        counts = {"states": len(done), "samples": {s: meta["states"][s]["n_samples"] for s in done},
                  "vectors": {s: meta["states"][s]["n_vectors"] for s in done}, "gram_files": len(done),
                  "sketch_files": len(done),
                  "linearity_pass": sum(bool((meta["linearity"].get(s) or {}).get("pass")) for s in states)}
        failed = [] if counts == expected else ["counts_differ_from_expected"]
        failed += [f"linearity_{s}" for s in states if not (meta["linearity"].get(s) or {}).get("pass")]
        peaks = monitor.stop()
        vram = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
        rec = write_ext_status(out, exp_id, typ, "PASS" if not failed else "FAIL", failed=sorted(set(failed)),
                               counts=counts, expected=expected, started=started, mock_rm=flags["mock_rm"],
                               limited=limited, notes=notes, peak_vram_gb=vram, peak_rss_gb=peaks["rss_gb"],
                               linearity=meta["linearity"], minutes_estimate=exp.get("minutes_estimate"))
        outputs = [out / meta["states"][s][k] for s in done for k in ("gram", "sketch")] + [meta_path]
        return dict(rec, failed=[f for f in rec["failed"] if f != "counts_differ_from_expected"], outputs=outputs,
                    extra={"linearity": meta["linearity"]})
    except BaseException as e:
        peaks = monitor.stop()
        fr = C.fail_record(e)
        interrupted = isinstance(e, (KeyboardInterrupt, T.Interrupted))
        write_ext_status(out, exp_id, typ, "FAIL", failed=["interrupted" if interrupted else "exception"],
                         counts=counts, expected=expected, started=started, mock_rm=flags["mock_rm"], limited=limited,
                         notes=notes, peak_rss_gb=peaks["rss_gb"], reason="interrupted" if interrupted else fr["error"],
                         error=fr["error"], traceback=fr["traceback"],
                         retry_allowed=bool(fr["retry_allowed"] or interrupted),
                         force_required=bool(fr["force_required"] and not interrupted))
        log(f"{exp_id}: FAIL {type(e).__name__}: {e}")
        raise
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
        if own_reward and reward is not None:
            reward.close()
