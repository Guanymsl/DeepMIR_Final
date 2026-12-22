"""Pairing guard for Expr4 test records (python stdlib only; importable by any analysis or report script).

Rule (user directive 2026-12-22, item 8): two trained-arm records may form a FORMAL pair only when both were evaluated
at the same, known update. A pair across unequal updates may only be shown as "descriptive, unmatched"; a pair whose
update cannot be read is "descriptive, update unknown". A comparison against an untrained base record (B = 0) is not an
arm pair and is always allowed.

Where the update comes from (all sources present must agree, else the update is UNKNOWN):
  meta.round                     p3_eval.checkpoint_weights (Phase 3 / P3E arms), gen.resolve_p3e, sft.resolve_sftp3
  meta.spec                      ext:<ID>:rNNN, rep:<ID>:<m>_uNNN, p3:<ID>:<w>_uNNN, p3e:<ID>:<w>_uNNN
  meta.checkpoint / meta.dir     .../round_NNN...
  record name                    ..._uNNN (Phase 3 / P3E naming)
Base records: meta.spec in {init, base, formal:baseline}.

Usage in analysis code:
    from auto import pairing_guard as PG          # expr4/ on sys.path (as for `from ext import ...`)
    lab = PG.pair_label("R1e_s42", rec_a["meta"], "R0e_s42", rec_b["meta"])
    if not lab["formal"]: ...  # print lab["label"], never a GQ / pass label for the pair
    PG.require_formal_pair(...)   # raises UnmatchedUpdateError instead
"""
from __future__ import annotations

import re

BASE_SPECS = ("init", "base", "formal:baseline")
_SPEC_PATTERNS = (
    re.compile(r"^ext:[^:]+:r(\d+)$"),
    re.compile(r"^rep:[^:]+:[a-z]+_[ur](\d+)$"),
    re.compile(r"^p3:[^:]+:(?:ema|raw)_u(\d+)$"),
    re.compile(r"^p3e:[^:]+:(?:ema|raw)_u(\d+)$"),
    re.compile(r"^sftp3:[^:]+:(?:ema|raw)_u(\d+)$"),
    re.compile(r"^formal:[a-z_]+_[ur](\d+)$"),
)
_ROUND_DIR = re.compile(r"round_(\d+)")
_NAME_U = re.compile(r"_u(\d+)$")

FORMAL = "formal"
DESC_UNMATCHED = "descriptive, unmatched"
DESC_UNKNOWN = "descriptive, update unknown"
VS_BASE = "vs base"


class UnmatchedUpdateError(ValueError):
    """Raised by require_formal_pair when two arm records were evaluated at different (or unknown) updates."""


def is_base(meta) -> bool:
    return isinstance(meta, dict) and str(meta.get("spec")) in BASE_SPECS


def update_sources(name: str, meta) -> dict:
    """{source: update} for every source that carries an update number (see module docstring)."""
    out = {}
    m = meta if isinstance(meta, dict) else {}
    r = m.get("round")
    if isinstance(r, bool):
        r = None
    if isinstance(r, (int, float)) and float(r).is_integer():
        out["meta.round"] = int(r)
    elif isinstance(r, str) and r.isdigit():
        out["meta.round"] = int(r)
    spec = m.get("spec")
    if isinstance(spec, str):
        for pat in _SPEC_PATTERNS:
            g = pat.match(spec)
            if g:
                out["meta.spec"] = int(g.group(1))
                break
    for key in ("checkpoint", "dir"):
        v = m.get(key)
        if isinstance(v, str):
            g = _ROUND_DIR.search(v)
            if g:
                out[f"meta.{key}"] = int(g.group(1))
    g = _NAME_U.search(str(name or ""))
    if g:
        out["name"] = int(g.group(1))
    return out


def record_update(name: str, meta) -> dict:
    """{"update": int | None, "base": bool, "source": str, "sources": {...}, "problem": str | None}."""
    if is_base(meta):
        return {"update": None, "base": True, "source": "base (B = 0)", "sources": {}, "problem": None}
    src = update_sources(name, meta)
    if not isinstance(meta, dict) or not meta:
        problem = "record has no meta"
        if src:
            problem += f"; name suffix alone ({src}) is not accepted as evidence"
        return {"update": None, "base": False, "source": "none", "sources": src, "problem": problem}
    if not src:
        return {"update": None, "base": False, "source": "none", "sources": {},
                "problem": "no update in meta (round / spec / checkpoint / dir) or name"}
    vals = sorted(set(src.values()))
    if len(vals) > 1:
        return {"update": None, "base": False, "source": "inconsistent", "sources": src,
                "problem": f"update sources disagree: {src}"}
    return {"update": vals[0], "base": False, "source": "+".join(sorted(src)), "sources": src, "problem": None}


def pair_label(a_name: str, a_meta, b_name: str, b_meta) -> dict:
    """Classify the comparison a vs b. `formal` is True only for a matched known update or a comparison vs base."""
    ua, ub = record_update(a_name, a_meta), record_update(b_name, b_meta)
    out = {"a": a_name, "b": b_name, "update_a": ua["update"], "update_b": ub["update"], "base_a": ua["base"],
           "base_b": ub["base"]}
    if ua["base"] or ub["base"]:
        return dict(out, formal=True, kind=VS_BASE, label=f"{VS_BASE} (no arm pairing)")
    if ua["update"] is None or ub["update"] is None:
        why = "; ".join(f"{n}: {u['problem']}" for n, u in ((a_name, ua), (b_name, ub)) if u["update"] is None)
        return dict(out, formal=False, kind=DESC_UNKNOWN, label=f"{DESC_UNKNOWN} ({why})")
    if ua["update"] != ub["update"]:
        return dict(out, formal=False, kind=DESC_UNMATCHED,
                    label=f"{DESC_UNMATCHED} (u{ua['update']} vs u{ub['update']})")
    return dict(out, formal=True, kind=FORMAL, label=f"{FORMAL}, matched (u{ua['update']})")


def require_formal_pair(a_name: str, a_meta, b_name: str, b_meta) -> dict:
    """pair_label, but raise UnmatchedUpdateError unless the pair may be formal."""
    lab = pair_label(a_name, a_meta, b_name, b_meta)
    if not lab["formal"]:
        raise UnmatchedUpdateError(f"{a_name} vs {b_name}: {lab['label']}; only a descriptive comparison is allowed")
    return lab


def label_for_report(a_name: str, a_meta, b_name: str, b_meta, verdict=None) -> str:
    """Text for a table cell: the verdict (e.g. a GQ label) only for a formal pair, else the descriptive label."""
    lab = pair_label(a_name, a_meta, b_name, b_meta)
    if lab["formal"]:
        return str(verdict) if verdict is not None else lab["label"]
    return lab["label"]
