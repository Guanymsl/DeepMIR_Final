"""X07_m3uncert (owner: inference/eval): Monte-Carlo dropout uncertainty of M3 (PREREG section 1).

M3's head (Robust_RM robust_rm/models/tunejury.py: TuneJury(2048 -> [1024, 512, 256, 128] -> 1, dropout 0.5); the
upstream TuneJury block is Linear -> BatchNorm1d -> ReLU -> Dropout per hidden layer) HAS dropout, so X07 runs MC
dropout; if an inventory of the loaded head ever shows no dropout module, the job records N/A and passes.

How (in the M3 environment, $TEAM_RM_SERVER_PYTHON, the same environment changes as the reviewed TeamRMSubprocess):
  * the official scorer is built exactly as the M3 server builds it: reward_adapter.TeamRM(device, repo,
    microbatch=1, crop_pad="official_first_30s");
  * each clip is scored by the formal rm.score (preprocess, eval check, deterministic scope); a forward pre-hook on
    the TuneJury head captures its 2048-d input [CLAP audio | MERT | CLAP text], so mu_eval is the formal M3 score;
  * T passes of the head alone on that input with ONLY the nn.Dropout modules in train mode (BatchNorm keeps its
    running statistics: eval; every other module eval; the encoders are not re-run, so the MC spread is the head's
    epistemic dropout spread for a fixed embedding), pass t seeded by seed_for("expr4x_mc", clip key, t) inside the
    adapter's deterministic_scope; the head is returned to eval mode afterwards (also on errors);
  * the head replay in eval mode must reproduce mu_eval (recorded as replay_max_abs_diff).
Outputs: mc.csv (key, mu_eval, mc_mean, mc_std, passes), modules.json, calibration.json.

Calibration: PREREG defers the truth proxy to "MATH section 5", which is not in the repository. Every raw pass is
stored, so the pre-registered analysis can be computed later; calibration.json holds PROVISIONAL, exploratory proxies:
  pool     |mu_eval - leave-one-out mean of the other K-1 clips of the same model and prompt|   (X06)
  probe    |mu_eval(condition) - mu_eval(identity)| of the same source                       (X05)
and Spearman(sigma, |deviation|) for each, plus sigma summaries per source group.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

MC_FIELDS = ["key", "group", "prompt_id", "sha256", "text_sha256", "mu_eval", "replay_max_abs_diff", "mc_mean",
             "mc_std", "passes"]


# ---------------------------------------------------------------------------------------------------- torch side
def dropout_modules(head) -> list:
    import torch
    return [m for m in head.modules() if isinstance(m, torch.nn.modules.dropout._DropoutNd)]


def inventory(head) -> dict:
    import torch
    mods = []
    for name, m in head.named_modules():
        if name == "" or list(m.children()):
            continue
        rec = {"name": name, "type": type(m).__name__}
        if isinstance(m, torch.nn.modules.dropout._DropoutNd):
            rec["p"] = float(m.p)
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            rec["num_features"] = int(m.num_features)
        if isinstance(m, torch.nn.Linear):
            rec["shape"] = [int(m.in_features), int(m.out_features)]
        mods.append(rec)
    drop = [m for m in mods if "p" in m]
    return {"n_dropout": len(drop), "dropout_p": sorted({m["p"] for m in drop}),
            "n_batchnorm": sum(1 for m in mods if "num_features" in m), "modules": mods}


@contextmanager
def seeded(seed: int):
    import torch
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available()
                               and torch.cuda.is_initialized() else []):
        torch.manual_seed(int(seed))
        yield


def mc_passes(head, x, key: str, T: int, scope=seeded):
    """T head outputs on input x [1, D] with only the dropout modules in train mode (BN and all else eval)."""
    import numpy as np
    import torch
    if head.training:
        raise RuntimeError("head must be in eval mode before MC dropout")
    drop = dropout_modules(head)
    out = []
    try:
        for m in drop:
            m.train()
        with torch.inference_mode():
            for t in range(int(T)):
                with scope(C.seed_for("expr4x_mc", key, t)):
                    out.append(float(head(x).float().reshape(-1)[0].cpu()))
    finally:
        for m in drop:
            m.eval()
    if any(m.training for m in head.modules()):
        raise RuntimeError("head not fully back in eval mode")
    return np.array(out, np.float64)


class HeadCapture:
    """Forward pre-hook storing the last input of the head (read only)."""

    def __init__(self, head):
        self.head, self.x, self.h = head, None, None

    def _hook(self, mod, args):
        self.x = args[0].detach().clone()

    def __enter__(self):
        self.h = self.head.register_forward_pre_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.h.remove()
        return False


def process(scorer, head, items: list[dict], T: int, out_csv: Path, scope=seeded, log=print) -> int:
    """Score + MC-dropout every item {key, group, prompt_id, path, sha256, text}; append to out_csv (restartable)."""
    import numpy as np
    import soundfile as sf
    import torch
    done = {r["key"]: r for r in C.read_csv(out_csv)} if Path(out_csv).is_file() else {}
    n = 0
    t0 = time.time()
    for it in items:
        prev = done.get(it["key"])
        if prev and prev["sha256"] == it["sha256"] and prev["text_sha256"] == C.sha256_text(it["text"]):
            continue
        x, sr = sf.read(it["path"], dtype="float32", always_2d=True)
        with HeadCapture(head) as cap:
            mu = float(np.asarray(scorer.score(x.T[None], int(sr), [it["text"]]), np.float64).reshape(-1)[0])
        if cap.x is None:
            raise RuntimeError("the head was not called by the scorer")
        with torch.inference_mode():
            replay = float(head(cap.x).float().reshape(-1)[0].cpu())
        p = mc_passes(head, cap.x, it["key"], T, scope)
        C.append_csv(out_csv, {"key": it["key"], "group": it["group"], "prompt_id": it["prompt_id"], "sha256": it["sha256"],
                               "text_sha256": C.sha256_text(it["text"]), "mu_eval": mu,
                               "replay_max_abs_diff": abs(replay - mu), "mc_mean": float(p.mean()),
                               "mc_std": float(p.std(ddof=1)) if len(p) > 1 else 0.0,
                               "passes": ";".join(repr(float(v)) for v in p)}, MC_FIELDS)
        n += 1
        if n % 200 == 0:
            log(f"MC dropout: {n} clips ({time.time() - t0:.0f} s)")
    return n


def job_main(job_path: str) -> int:
    """Runs in the M3 environment: build the official TeamRM, inventory the head, MC-dropout every item."""
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    sys.path.insert(0, job["adapter_dir"])
    import reward_adapter as ra
    rm = ra.TeamRM(device=job["device"], repo=job["repo"], microbatch=1, crop_pad="official_first_30s")
    head = rm.model
    inv = inventory(head)
    inv["adapter_info"] = {k: rm.info().get(k) for k in ("name", "version", "weights_sha256", "repo_commit",
                                                         "team_adapter_revision", "architecture")}
    C.write_json(Path(job["out_dir"]) / "modules.json", inv)
    if not inv["n_dropout"]:
        print("no dropout modules: N/A", flush=True)
        return 0
    process(rm, head, job["items"], int(job["T"]), Path(job["out_dir"]) / "mc.csv",
            scope=lambda s: ra.deterministic_scope(int(s)), log=lambda m: print(m, flush=True))
    return 0


# ---------------------------------------------------------------------------------------------------- mock (CPU)
class SyntheticScorer:
    """SYNTHETIC stand-in for --mock-rm plumbing runs and tests: band-energy features -> a seeded TuneJury-shaped
    MLP (Linear -> BatchNorm1d -> ReLU -> Dropout 0.5) in eval mode. Never a result."""

    def __init__(self, dim: int = 16):
        import torch
        g = torch.Generator().manual_seed(0)
        layers, d = [], dim
        for h in (32, 16):
            layers += [torch.nn.Linear(d, h), torch.nn.BatchNorm1d(h), torch.nn.ReLU(), torch.nn.Dropout(0.5)]
            d = h
        layers.append(torch.nn.Linear(d, 1))
        self.head = torch.nn.Sequential(*layers)
        with torch.no_grad():
            for p in self.head.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        self.head.eval()
        self.dim = dim

    def score(self, audio, sr, texts):
        import numpy as np
        import torch
        x = np.asarray(audio, np.float64).mean(1)                  # [B, N]
        spec = np.abs(np.fft.rfft(x, axis=-1)) ** 2
        bands = np.array_split(spec, self.dim, axis=-1)
        f = np.stack([np.log(b.mean(-1) + 1e-9) for b in bands], -1) / 10.0
        with torch.inference_mode():
            return self.head(torch.tensor(f, dtype=torch.float32)).reshape(-1).numpy().astype(np.float64)


# ---------------------------------------------------------------------------------------------------- analysis
def _rank(v):
    import numpy as np
    v = np.asarray(v, np.float64)
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[o] = np.arange(1, len(v) + 1)
    for x in np.unique(v):                                         # average ranks of ties
        m = v == x
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b) -> float | None:
    import numpy as np
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return None
    ra, rb = _rank(a[ok]), _rank(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def calibration(rows: list[dict]) -> dict:
    import numpy as np
    out = {"status": "PROVISIONAL: MATH section 5 (rank-consistent truth) is not in the repository; raw passes kept",
           "groups": {}, "pool": None, "probe": None}
    by = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r)
    for g, rs in sorted(by.items()):
        s = np.array([float(r["mc_std"]) for r in rs])
        mu = np.array([float(r["mu_eval"]) for r in rs])
        out["groups"][g] = {"n": len(rs), "sigma_mean": float(s.mean()), "sigma_median": float(np.median(s)),
                            "mu_mean": float(mu.mean()), "spearman_sigma_mu": spearman(s, mu)}
    pool = [r for r in rows if r["group"].startswith("pool:")]
    if pool:
        dev, sig = [], []
        cell = {}
        for r in pool:
            cell.setdefault((r["group"], r["prompt_id"]), []).append(float(r["mu_eval"]))
        for r in pool:
            v = cell[(r["group"], r["prompt_id"])]
            if len(v) < 2:
                continue
            loo = (sum(v) - float(r["mu_eval"])) / (len(v) - 1)
            dev.append(abs(float(r["mu_eval"]) - loo))
            sig.append(float(r["mc_std"]))
        out["pool"] = {"proxy": "leave-one-out mean M3 of the same model and prompt", "n": len(dev),
                       "spearman_sigma_absdev": spearman(sig, dev)}
    probes = [r for r in rows if r["group"].startswith("probe:")]
    if probes:
        ident = {(r["group"].split(":")[1], r["prompt_id"]): float(r["mu_eval"]) for r in probes
                 if r["group"].endswith(":identity")}
        dev, sig = [], []
        for r in probes:
            _, kind, cond = r["group"].split(":", 2)
            if cond == "identity" or (kind, r["prompt_id"]) not in ident:
                continue
            dev.append(abs(float(r["mu_eval"]) - ident[(kind, r["prompt_id"])]))
            sig.append(float(r["mc_std"]))
        out["probe"] = {"proxy": "M3 of the unperturbed source", "n": len(dev), "spearman_sigma_absdev": spearman(sig, dev)}
    return out


# ---------------------------------------------------------------------------------------------------- handler
def collect(cfg: dict, exp: dict, dev: list[dict], failed: list, notes: list) -> list[dict]:
    """Items from the X06 pool, the dev references and the X05 probes (sha256 from their manifests)."""
    from ext import check
    want = {r["sample_id"] for r in dev}
    text = {r["sample_id"]: r["gen_prompt"] for r in dev}
    src = exp.get("sources") or {}
    items = []
    if src.get("refs", True):
        items += [{"key": f"ref|{r['sample_id']}", "group": "ref", "prompt_id": r["sample_id"],
                   "path": r["reference_path"], "sha256": r["reference_sha256"], "text": r["gen_prompt"]} for r in dev]
    for name, kind in (("x06", "pool"), ("x05", "probe")):
        eid = src.get(name)
        if not eid:
            continue
        man = C.path(cfg, "ext", eid, "manifest.csv" if kind == "pool" else "probe_manifest.csv")
        st = C.read_json(C.path(cfg, "ext", eid, "STATUS.json"), {})
        if not check(failed, f"{eid}_available", man.is_file() and (st.get("state") == "PASS" or exp.get("_allow_unpassed"))):
            notes.append(f"{eid}: manifest or PASS status missing")
            continue
        for r in C.read_csv(man):
            if r["prompt_id"] not in want:
                continue
            if kind == "pool":
                key = f"pool|{r['model']}|{r['prompt_id']}|k{r['k']}"
                group = f"pool:{r['model']}"
            else:
                key = f"probe|{r['model']}|{r['prompt_id']}"
                group = f"probe:{r['model']}"
            items.append({"key": key, "group": group, "prompt_id": r["prompt_id"], "path": r["path"],
                          "sha256": r["sha256"], "text": text[r["prompt_id"]]})
    return items


def _m3_env() -> tuple[str, dict]:
    from reward import ADAPTER_DIR
    py = os.environ.get("TEAM_RM_SERVER_PYTHON")
    if not py or not Path(py).is_file():
        raise FileNotFoundError("TEAM_RM_SERVER_PYTHON (the M3 environment) is not set or missing")
    if not os.environ.get("ROBUST_RM_REPO"):
        raise FileNotFoundError("ROBUST_RM_REPO is not set")
    sys.path.insert(0, str(ADAPTER_DIR))
    import reward_adapter as ra
    env = dict(os.environ)
    for k in ra.TeamRMSubprocess.SERVER_ENV_DROP:
        env.pop(k, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    if os.environ.get("TEAM_RM_SERVER_PATH_PREFIX"):
        env["PATH"] = os.environ["TEAM_RM_SERVER_PATH_PREFIX"] + os.pathsep + env.get("PATH", "")
    return py, env


def run(cfg: dict, exp: dict, out: Path, log) -> dict:
    import numpy as np
    from ext import check, limit_rows, result, run_flags
    from ext import devset as DV
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = exp.get("_dev_paths") or DV.dev_paths(cfg)
    dev = limit_rows(cfg, DV.load_dev(paths), exp.get("prompts"))
    T = int(exp.get("T", 16))
    failed, notes = [], []
    items = collect(cfg, exp, dev, failed, notes)
    for it in items:
        p = C.root(cfg) / it["path"]
        if not p.is_file() or C.sha256_file(p) != it["sha256"]:
            raise RuntimeError(f"X07 input {it['path']} missing or differs from its manifest sha256")
    mc_csv = out / "mc.csv"
    if run_flags(cfg)["mock_rm"]:
        notes.append("SYNTHETIC: --mock-rm uses a synthetic dropout head (plumbing only, never a result)")
        sc = SyntheticScorer()
        C.write_json(out / "modules.json", {**inventory(sc.head), "synthetic": True})
        abs_items = [dict(it, path=str(C.root(cfg) / it["path"])) for it in items]
        process(sc, sc.head, abs_items, T, mc_csv, log=log)
    else:
        from reward import ADAPTER_DIR
        py, env = _m3_env()
        job = {"adapter_dir": str(ADAPTER_DIR), "repo": os.environ["ROBUST_RM_REPO"], "device": exp.get("device", "cuda"),
               "T": T, "out_dir": str(out.resolve()),
               "items": [dict(it, path=str((C.root(cfg) / it["path"]).resolve())) for it in items]}
        jp = out / "_mc_job.json"
        C.write_json(jp, job)
        log(f"MC dropout of {len(items)} clips, T={T}, in the M3 environment")
        r = subprocess.run([py, "-u", str(Path(__file__).resolve()), "job", str(jp.resolve())], env=env,
                           cwd=str(ADAPTER_DIR), check=False)       # same cwd as the M3 server
        if r.returncode != 0:
            raise RuntimeError(f"MC-dropout job failed in the M3 environment (exit {r.returncode})")
    inv = C.read_json(out / "modules.json", {})
    if not inv.get("n_dropout"):
        notes.append("N/A: no dropout layers")
        notes.append("modules: " + ", ".join(f"{m['name']}:{m['type']}" for m in inv.get("modules", [])))
        return result({"dropout_layers": 0}, {"dropout_layers": 0}, failed, notes, outputs=[out / "modules.json"],
                      modules=inv)
    notes.append(f"M3 head: {inv['n_dropout']} dropout (p={inv['dropout_p']}), {inv['n_batchnorm']} BatchNorm1d; "
                 "MC with dropout train, BN eval")
    rows = [r for r in C.read_csv(mc_csv) if r["key"] in {it["key"] for it in items}]
    check(failed, "replay_equals_formal", all(float(r["replay_max_abs_diff"]) <= 1e-6 for r in rows))
    check(failed, "mc_finite", all(np.isfinite([float(v) for v in r["passes"].split(";")]).all() for r in rows))
    check(failed, "mc_spread_nonzero", any(float(r["mc_std"]) > 0 for r in rows))
    C.write_json(out / "calibration.json", calibration(rows))
    expected = {"clips": len(items), "passes_per_clip": T}
    counts = {"clips": len(rows), "passes_per_clip": min((len(r["passes"].split(";")) for r in rows), default=0)}
    return result(counts, expected, failed, notes, outputs=[mc_csv, out / "modules.json", out / "calibration.json"],
                  modules={k: inv.get(k) for k in ("n_dropout", "dropout_p", "n_batchnorm")})


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "job":
        sys.exit(job_main(sys.argv[2]))
    print("usage: uncert.py job <job.json>  (started by ext/run_ext.py --exp X07_m3uncert)", file=sys.stderr)
    sys.exit(2)
