"""Expr4 shared helpers (owner: trainer): config, paths, seeds, STATUS files, logging, resources, env dispatch.

No private paths: the data root is $EXPR4_ROOT (or --root); interpreters and model locations come from env vars.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent          # expr4/
# repository root: temporal_nft/, research/study10s/rm/ and research/study10s/pipeline/pins/ are read from here;
# $EXPR4_REPO points at a checkout of the same commit when expr4/ is deployed on its own
REPO = Path(os.environ.get("EXPR4_REPO") or HERE.parent).resolve()
CONFIG_FILES = ("expr4.yaml", "data.yaml", "eval.yaml")
SECTIONS = ("train", "data", "eval", "inference", "smoke", "envs")
STAGES = ("prepare", "smoke", "train", "inference", "eval", "blind_test", "plot", "human_eval")
METHODS = ("ddpo", "diffusion_nft")
MODELS = ("baseline", "ddpo", "diffusion_nft")


# ---------------------------------------------------------------------------------------------------- config
def deep_merge(a: dict, b: dict, where: str = "") -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v, f"{where}{k}.")
        elif k in out and out[k] != v:
            raise ValueError(f"config key {where}{k} is set differently in two config files")
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path=None, root=None) -> dict:
    """Merge configs/{expr4,data,eval}.yaml (the file given by `path` replaces expr4.yaml).

    Adds cfg["root"] (from `root` or $EXPR4_ROOT, may be None for CPU tests) and cfg["_meta"] (file hashes and the
    sha256 fingerprint of the merged config). Keys starting with "_" and "root" never enter a fingerprint."""
    import yaml
    files = [Path(path) if path else HERE / "configs" / "expr4.yaml",
             HERE / "configs" / "data.yaml", HERE / "configs" / "eval.yaml"]
    cfg, meta = {}, {}
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f"config file missing: {f}")
        text = f.read_bytes()
        meta[f.name] = hashlib.sha256(text).hexdigest()
        cfg = deep_merge(cfg, yaml.safe_load(text.decode("utf-8")) or {})
    r = root or os.environ.get("EXPR4_ROOT")
    cfg["root"] = str(Path(r).resolve()) if r else None
    cfg["_meta"] = {"config_files": meta, "sha256": fingerprint(cfg)}
    return cfg


def _public(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "root" and not str(k).startswith("_")}


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def fingerprint(cfg: dict, sections=None) -> str:
    """sha256 of the config. With `sections`, only the shared top-level scalars plus those sections count, so a
    later edit of e.g. eval.yaml does not invalidate a training run."""
    pub = _public(cfg)
    if sections is not None:
        pub = {k: v for k, v in pub.items() if k in sections or (k not in SECTIONS and not isinstance(v, dict))}
    return hashlib.sha256(canonical(pub)).hexdigest()


def train_fingerprint(cfg: dict) -> str:
    return fingerprint(cfg, sections=("train",))


def save_resolved(cfg: dict, path, refuse_if_different: bool = True) -> str:
    """Write the resolved config (yaml) with its sha256; an existing different copy is refused."""
    import yaml
    path = Path(path)
    body = yaml.safe_dump(_public(cfg), sort_keys=True, allow_unicode=True)
    text = f"# resolved Expr4 config; sha256(full) = {fingerprint(cfg)}; train fingerprint = {train_fingerprint(cfg)}\n" + body
    if path.exists() and path.read_text(encoding="utf-8") != text:
        if refuse_if_different:
            raise RuntimeError(f"{path} exists with a different resolved config; refusing (the run belongs to another config)")
    atomic_write_text(path, text)
    return fingerprint(cfg)


def with_root(cfg: dict, root, **extra) -> dict:
    """A copy of cfg pointing at another root (smoke trees)."""
    out = copy.deepcopy(cfg)
    out["root"] = str(Path(root).resolve())
    out.update(extra)
    return out


# ---------------------------------------------------------------------------------------------------- paths
def root(cfg: dict) -> Path:
    r = cfg.get("root") or os.environ.get("EXPR4_ROOT")
    if not r:
        raise RuntimeError("data root unknown: pass --root or set $EXPR4_ROOT")
    return Path(r)


def path(cfg: dict, *parts) -> Path:
    return root(cfg).joinpath(*map(str, parts))


def run_dir(cfg: dict, method: str) -> Path:
    return path(cfg, "runs", method)


def rel(cfg: dict, p) -> str:
    """Path relative to the root (what manifests store), POSIX style."""
    try:
        return Path(p).resolve().relative_to(root(cfg).resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


# ---------------------------------------------------------------------------------------------------- seeds, hashes
def seed_for(*items) -> int:
    return int(hashlib.sha256(":".join(map(str, items)).encode()).hexdigest()[:8], 16) % (2**31 - 1)


def sha256_file(p, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def code_hashes(files) -> dict:
    out = {}
    for f in files:
        f = Path(f)
        out[f.as_posix() if not f.is_absolute() else _code_name(f)] = sha256_file(f) if f.is_file() else None
    return out


def _code_name(f: Path) -> str:
    for base in (REPO, Path(os.environ.get("GCCA_ROOT", "/nonexistent"))):
        try:
            return f.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            pass
    return f.name


# ---------------------------------------------------------------------------------------------------- data
def read_csv(p) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows: list[dict], fields: list[str]) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _cell(r.get(k)) for k in fields})
    os.replace(tmp, p)


def append_csv(p, row: dict, fields: list[str]) -> None:
    p = Path(p)
    new = not p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: _cell(row.get(k)) for k in fields})
        f.flush()
        os.fsync(f.fileno())


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if not math.isfinite(v) else repr(v)
    if isinstance(v, (list, tuple)):
        return ";".join(str(_cell(x)) for x in v)
    return v


def verify_lock(cfg: dict) -> dict:
    """data/LOCK.json through the data owner's dataset.verify_lock (raises on any difference); returns
    {"lock": ..., "sha256": sha256 of LOCK.json}."""
    import dataset
    lock = dataset.verify_lock(root(cfg))
    return {"lock": lock, "sha256": sha256_file(path(cfg, "data", "LOCK.json"))}


def load_split(cfg: dict, split: str) -> list[dict]:
    rows = read_csv(path(cfg, "data", f"{split}.csv"))
    if not rows:
        raise RuntimeError(f"data/{split}.csv is empty")
    return rows


def train_sequence(rows: list[dict]) -> list[dict]:
    """The single shuffle shared by both methods: rows sorted by `order` (a permutation of 0..n-1)."""
    order = [int(r["order"]) for r in rows]
    if sorted(order) != list(range(len(rows))):
        raise RuntimeError("train.csv `order` is not a permutation of 0..n-1")
    return sorted(rows, key=lambda r: int(r["order"]))


# ---------------------------------------------------------------------------------------------------- status / io
def atomic_write_text(p, text: str) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def clean_json(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            o = o.item()
        elif isinstance(o, np.ndarray):
            o = o.tolist()
    except ImportError:
        pass
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, Path):
        return o.as_posix()
    return o


def write_json(p, obj) -> None:
    """Non-JSON values (e.g. library objects in an identity record) are written as str(), never fail the stage."""
    atomic_write_text(p, json.dumps(clean_json(obj), indent=1, ensure_ascii=False, allow_nan=False, default=str) + "\n")


def read_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else default


def write_status(folder, state: str, stage: str, **fields) -> dict:
    """STATUS.json read by the controller's acceptance: state PASS | FAIL | RUNNING, counts, errors."""
    if state not in ("PASS", "FAIL", "RUNNING"):
        raise ValueError(state)
    rec = {"state": state, "stage": stage, "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "host_gpu": gpu_name(), **fields}
    write_json(Path(folder) / "STATUS.json", rec)
    return rec


def archive_status(folder) -> None:
    """Keep every earlier STATUS.json (FAIL records are never overwritten)."""
    p = Path(folder) / "STATUS.json"
    if p.is_file():
        old = read_json(p, {})
        dst = Path(folder) / "status_history" / f"STATUS_{time.strftime('%Y%m%dT%H%M%S')}_{old.get('state', 'X')}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)


def fail_record(exc: BaseException) -> dict:
    """error, traceback and two flags for the controller: retry_allowed (an automatic resubmission can succeed) and
    force_required (the failure is a property of the run - non-finite values, replay error, collapse, frozen weights
    changed - so a rerun needs --force-retry after diagnosis)."""
    run_bad = getattr(exc, "retry_allowed", True) is False or isinstance(exc, FloatingPointError)
    env_bad = isinstance(exc, (FileNotFoundError, SystemExit))
    return {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-6000:],
            "retry_allowed": not (run_bad or env_bad), "force_required": run_bad}


class Log:
    """Timestamped lines to stdout (Slurm log) and to a file."""

    def __init__(self, file=None):
        self.file = Path(file) if file else None
        if self.file:
            self.file.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(str, msg))
        print(line, flush=True)
        if self.file:
            with open(self.file, "a", encoding="utf-8") as f:
                f.write(line + "\n")


@contextmanager
def dir_lock(p, wait_s: float = 3600, poll_s: float = 10, log=print, stale_s: float = 300, beat_s: float = 30):
    """Cross-node lock on a shared file system (mkdir is atomic). The holder refreshes owner.json every beat_s; a
    lock whose heartbeat is older than stale_s belongs to a dead job (OOM / SIGKILL) and is broken. Waits at most
    wait_s for a live holder, then raises TimeoutError."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            p.mkdir()
            break
        except FileExistsError:
            try:
                owner = read_json(p / "owner.json")
            except (OSError, ValueError):
                owner = None
            beat = (owner or {}).get("beat")
            if beat is None:                     # owner.json not written yet: judge by the folder age
                try:
                    beat = p.stat().st_mtime
                except OSError:
                    continue
            if time.time() - float(beat) > stale_s:
                log(f"breaking stale lock {p} (no heartbeat for {time.time() - float(beat):.0f} s; owner {owner})")
                shutil.rmtree(p, ignore_errors=True)
                continue
            if time.time() - t0 > wait_s:
                raise TimeoutError(f"lock {p} held by a live job for more than {wait_s} s (owner: {owner})")
            log(f"waiting for lock {p.name} (owner {owner})")
            time.sleep(poll_s)
    stop = threading.Event()
    info = {"pid": os.getpid(), "job": os.environ.get("SLURM_JOB_ID"), "since": time.time()}

    def beat_loop():
        while True:
            try:
                write_json(p / "owner.json", dict(info, beat=time.time()))
            except OSError:
                pass
            if stop.wait(beat_s):
                return
    th = threading.Thread(target=beat_loop, daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        th.join(timeout=5)
        shutil.rmtree(p, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------- resources
def gpu_name() -> str | None:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return None


def rss_gb(tree: bool = True) -> float | None:
    """Resident memory of this process (+ its children, e.g. the M3 server) in GB (1e9 bytes)."""
    try:
        import psutil
        p = psutil.Process()
        procs = [p] + (p.children(recursive=True) if tree else [])
        total = 0
        for q in procs:
            try:
                total += q.memory_info().rss
            except psutil.Error:
                pass
        return total / 1e9
    except ImportError:
        pass
    if not Path("/proc/self/status").exists():
        return None
    me = os.getpid()
    pids = [me]
    if tree:
        parent = {}
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    parent[int(d.name)] = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
                except (OSError, ValueError, IndexError):
                    pass
        frontier = [me]
        while frontier:
            kids = [c for c, pp in parent.items() if pp in frontier]
            pids += kids
            frontier = kids
    total = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
        except OSError:
            pass
    return total / 1e9


def nvidia_used_gb() -> float | None:
    """Memory in use on the visible GPU (all processes, i.e. trainer + M3 server) from nvidia-smi, GB."""
    try:
        idx = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", idx],
                             capture_output=True, text=True, timeout=20)
        return float(out.stdout.strip().splitlines()[0]) * 2**20 / 1e9 if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


class ResourceMonitor:
    """Background sampler of RSS (process tree) every `every` s and nvidia-smi every `gpu_every` s; keeps peaks
    overall and since the last `lap()` (one lap per round)."""

    def __init__(self, every: float = 1.0, gpu_every: float = 15.0):
        self.every, self.gpu_every = every, gpu_every
        self.peak = {"rss_gb": 0.0, "gpu_used_gb": 0.0}
        self.lap_peak = dict(self.peak)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._last_gpu = 0.0

    def _sample(self):
        vals = {"rss_gb": rss_gb()}
        if time.time() - self._last_gpu >= self.gpu_every:
            vals["gpu_used_gb"] = nvidia_used_gb()
            self._last_gpu = time.time()
        for k, v in vals.items():
            if v is not None:
                self.peak[k] = max(self.peak[k], v)
                self.lap_peak[k] = max(self.lap_peak[k], v)

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.every)

    def start(self):
        self._t.start()
        return self

    def lap(self) -> dict:
        self._sample()
        out = dict(self.lap_peak)
        self.lap_peak = {k: 0.0 for k in self.lap_peak}
        return out

    def stop(self) -> dict:
        self._stop.set()
        self._t.join(timeout=5)
        self._sample()
        return dict(self.peak)


def torch_peaks(reset: bool = True) -> dict:
    try:
        import torch
        if not torch.cuda.is_available():
            return {"peak_vram_gb": None, "peak_vram_reserved_gb": None}
        out = {"peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
               "peak_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}
        if reset:
            torch.cuda.reset_peak_memory_stats()
        return out
    except Exception:  # noqa: BLE001
        return {"peak_vram_gb": None, "peak_vram_reserved_gb": None}


def disk_free_gb(p) -> float | None:
    try:
        return shutil.disk_usage(Path(p)).free / 1e9
    except OSError:
        return None


# ---------------------------------------------------------------------------------------------------- env dispatch
def python_for(cfg: dict, stage: str) -> str:
    """Interpreter for a stage: the env var named by envs.python_vars[envs.stages[stage]], else this interpreter."""
    env = cfg["envs"]["stages"][stage]
    var = cfg["envs"]["python_vars"][env]
    return os.environ.get(var) or sys.executable


def same_python(a: str, b: str) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return a == b


def call_in_env(cfg: dict, stage: str, target: str, log=print) -> int:
    """Run `module:function(cfg)` (cfg passed as JSON) under the stage's interpreter through run.py --call.
    Returns the exit code; the function's own STATUS.json carries the details."""
    import tempfile
    py = python_for(cfg, stage)
    fd, tmp = tempfile.mkstemp(prefix="expr4_cfg_", suffix=".json")
    os.close(fd)
    Path(tmp).write_text(json.dumps(clean_json(cfg)), encoding="utf-8")
    try:
        cmd = [py, str(HERE / "run.py"), "--call", target, "--cfg-json", tmp]
        log("dispatch:", " ".join(cmd))
        return subprocess.run(cmd, env=dict(os.environ, EXPR4_CHILD="1")).returncode
    finally:
        Path(tmp).unlink(missing_ok=True)
