"""Small helpers shared by eval.py, blind_test.py and plot.py (owner: eval).  No private paths, no model code."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def default_eval_cfg() -> dict:
    import yaml
    with open(HERE / "configs" / "eval.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["eval"]


def eval_cfg(cfg: dict | None) -> dict:
    """Defaults from configs/eval.yaml, overridden by cfg['eval'] (so partial configs work)."""
    return deep_merge(default_eval_cfg(), (cfg or {}).get("eval", {}))


def root_of(cfg: dict) -> Path:
    r = (cfg or {}).get("root") or (cfg or {}).get("paths", {}).get("root") or os.environ.get("EXPR4_ROOT")
    if not r:
        raise ValueError("data root unknown: set cfg['root'] or $EXPR4_ROOT")
    return Path(r)


def sha256_file(path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows: list[dict], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None or (isinstance(r.get(k), float) and not math.isfinite(r[k])) else r.get(k))
                        for k in fields})
    os.replace(tmp, path)


def clean_json(o):
    """NaN / inf -> None so the JSON is strict; numpy scalars -> python."""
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
    return o


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean_json(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def model_keys(ec: dict) -> list[str]:
    return list(ec["models"].keys())


def load_cfg_cli(root: str | None) -> dict:
    """Config for direct command-line use of a module (run.py normally supplies the merged config)."""
    cfg = {"eval": default_eval_cfg()}
    if root:
        cfg["root"] = root
    return cfg
