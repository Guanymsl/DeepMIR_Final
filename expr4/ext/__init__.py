"""Expr4 extension experiments (ext/docs/PREREG.md, ext/docs/INTERFACE_EXT.md).

Importing the package puts expr4/ on sys.path, so `python3 ext/run_ext.py` and `import ext.score` from expr4/ both find
the formal modules (common, inference, eval, reward, dataset, train). The helpers below are shared by the handlers;
they import nothing heavy.

Handler protocol (run_ext.HANDLERS): run(cfg, exp, out, log) -> dict with
    counts   {name: int}     what was produced and verified
    expected {name: int}     what the design requires (PASS needs counts == expected)
    failed   [check names]   named checks that did not hold (PASS needs [])
    notes    [str]           free text for STATUS.json
    outputs  [Path]          result files whose sha256 STATUS.json records (re-verified by the idempotent path)
    extra    {..}            anything else; stored under STATUS.json "result"
"""
import sys
from pathlib import Path

_EXPR4 = str(Path(__file__).resolve().parents[1])
if _EXPR4 not in sys.path:
    sys.path.insert(0, _EXPR4)


def run_flags(cfg: dict) -> dict:
    """{mock_rm, limit_prompts, limit_rounds} of this run (cfg["ext_run"], set by run_ext; empty = formal)."""
    f = dict((cfg or {}).get("ext_run") or {})
    return {"mock_rm": bool(f.get("mock_rm")), "limit_prompts": f.get("limit_prompts"),
            "limit_rounds": f.get("limit_rounds")}


def is_limited(cfg: dict) -> bool:
    f = run_flags(cfg)
    return f["limit_prompts"] is not None or f["limit_rounds"] is not None


def limit_rows(cfg: dict, rows: list, n: int | None = None) -> list:
    """The first n rows (design), further cut by --limit-prompts."""
    rows = list(rows)[: n if n else None]
    lp = run_flags(cfg)["limit_prompts"]
    return rows[: int(lp)] if lp is not None else rows


def result(counts=None, expected=None, failed=None, notes=None, outputs=None, **extra) -> dict:
    return {"counts": dict(counts or {}), "expected": dict(expected or {}), "failed": list(failed or []),
            "notes": list(notes or []), "outputs": [Path(p) for p in (outputs or [])], "extra": extra}


def check(failed: list, name: str, ok) -> bool:
    """Record a named check; a False / None value adds `name` to `failed`."""
    if not ok:
        failed.append(name)
    return bool(ok)
