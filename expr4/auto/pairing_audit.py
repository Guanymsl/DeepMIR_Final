#!/usr/bin/env python3
"""Automatic pairing audit of Expr4 test records (user directive 2026-12-22, item 8). Read-only; python stdlib + PyYAML
(optional: without it the stats definitions are unknown and the affected checks report UNKNOWN).

    python3 pairing_audit.py --root <EXPR4_ROOT> --experiments <CODE>/expr4/ext/experiments --out <OUT_DIR>

Question: is any pair of paired reward arms (R0 / R1 / R2 / R3 of one generator, recipe and seed) compared, or shown side
by side, at different update counts without being labelled? The staged / post-hoc gates (P3E entry -> S5, SFT / v1
final_info) choose each arm's test checkpoint separately, so a partner that stops or FAILs early can be tested at u100
while its partner is tested at u200; p3_test_stats `pairs` would still compare them with a GQ label.

What it reads (never writes under <EXPR4_ROOT>; never copies a metric value into its output):
  ext/<ITEM>/STATUS.json                       state (PASS / FAIL / RUNNING ...), type
  ext/<ITEM>/p3_test_index.json | p3e_test_index.json   record names, stopped, final, notes
  <record>/p3_test_record.json                 only its `meta` (round, spec, checkpoint, dir, pick, final, gates)
  ext/<ITEM>/p3_test_stats.json | p3e_test_stats.json | xgen_stats.json   record lists, comparison KEYS, pairs, groups
  <experiments>/<ITEM>.yaml                    items / phase3_items / pairs / groups (stats), baselines (CARD_TEST_P3E)

Checks and statuses (severity in brackets; the overall verdict is the most severe status found):
  family pairs   every pair of arms of one family / seed / pick (ema, raw; valsel picks are per-arm by design):
                 MATCHED [PASS], UNMATCHED_UPDATE [hard], UNKNOWN, PARTNER_MISSING (test item FAIL, arm stopped, skipped
                 by a gate, pick not evaluated) [WARN], PENDING (partner item not ended yet), NO_RECORDS [WARN]
  stats items    every comparison key A__vs__B: BASE_REF / MATCHED [PASS]; unequal updates -> UNMATCHED_UPDATE [hard]
                 when the comparison is formal (it carries a GQ label or is a declared pair), UNMATCHED_DESCRIPTIVE
                 [WARN] otherwise; unknown update or unresolvable record -> UNKNOWN. Also FAMILY_UNMATCHED [hard]
                 (arms of one family / seed / pick shown side by side at different updates), DECLARED_PAIR_MISSING,
                 SEED_MIXED_UPDATE (a replication group across seeds at different updates), GROUP_MEMBER_MISSING,
                 NAME_COLLISION (two input items carry the same record name: the stats item kept the last one),
                 STATS_RECORDS_DIFFER, STATS_FAILED, RECORD_FROM_NONPASS_ITEM [all WARN].
  MATRIX (xgen)  FAMILY_UNMATCHED per (generator, card, seed) [hard]; cross-generator and card-effect entries of one arm
                 at different updates -> UNMATCHED_DESCRIPTIVE; replication across seeds -> SEED_MIXED_UPDATE [WARN].
Missing information is UNKNOWN, never PASS.
Outputs: <OUT_DIR>/PAIRING_AUDIT.json and PAIRING_AUDIT.md (atomic writes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

try:
    from . import pairing_guard as G
except ImportError:                                   # run as a script: the script directory is on sys.path
    import pairing_guard as G

try:
    import yaml as _yaml
except Exception:                                      # noqa: BLE001 - optional
    _yaml = None

SCHEMA = "expr4_pairing_audit/1"
ENDED = ("PASS", "FAIL")
STATS_TYPES = ("p3_test_stats", "p3e_test_stats", "xgen_report")
STATS_NAME = re.compile(r"STATS|^MATRIX_")
ARMS = ("R0", "R1", "R2", "R3")
PAIR_PICKS = ("ema", "raw")
INDEX_FILES = ("p3_test_index.json", "p3e_test_index.json")
STATS_FILES = {"p3_test_stats": "p3_test_stats.json", "p3e_test_stats": "p3e_test_stats.json",
               "xgen_report": "xgen_stats.json"}
FAMILY_RULES = (
    (re.compile(r"^P3_TEST_(R[0-3])$"), "p3_u50"),            # Phase 3 seed 42 (u50)
    (re.compile(r"^P3X_TEST_(R[0-3])_s(\d+)$"), "p3_u50"),     # Phase 3 seeds 43 / 44 (u50)
    (re.compile(r"^P3E_TEST50_(R[0-3])_s(\d+)$"), "p3_u50"),   # P3E R3 at u50 (compared with Phase 3 R0 u50)
    (re.compile(r"^P3E_TEST_(R[0-3])_s(\d+)$"), "p3e"),        # P3E final (u100 / u200)
    (re.compile(r"^SFT_TEST_(R[0-3])_s(\d+)$"), "sft_p3e"),    # wave 28 SFT, post-hoc final
    (re.compile(r"^V1_TEST_(R[0-3])_s(\d+)$"), "v1_p3e"),      # wave 28 v1, post-hoc final
)
GENERIC_RULE = re.compile(r"^(.+?)_TEST_(R[0-3])(?:_s(\d+))?$")
# several arms in one item (arm / seed from meta): CARD_TEST_P3E, and any later CARD_TEST_P3E_<suffix> (e.g. another
# card / lane); no card or node names are assumed
MULTI_ARM_RULE = re.compile(r"^CARD_TEST_P3E(?:_(\w+))?$")
TRAIN_ITEM_SEED = re.compile(r"_s(\d+)(?:_|$)")
SEVERITY = {"PASS": 0, "PENDING": 1, "WARN": 2, "UNKNOWN": 3, "UNMATCHED_UPDATE": 4}
STATUS_LEVEL = {
    "MATCHED": "PASS", "BASE_REF": "PASS",
    "PENDING": "PENDING",
    "UNMATCHED_UPDATE": "UNMATCHED_UPDATE", "FAMILY_UNMATCHED": "UNMATCHED_UPDATE",
    "UNKNOWN": "UNKNOWN",
    "UNMATCHED_DESCRIPTIVE": "WARN", "PARTNER_MISSING": "WARN", "NO_RECORDS": "WARN", "DECLARED_PAIR_MISSING": "WARN",
    "SEED_MIXED_UPDATE": "WARN", "GROUP_MEMBER_MISSING": "WARN", "NAME_COLLISION": "WARN",
    "STATS_RECORDS_DIFFER": "WARN", "STATS_FAILED": "WARN", "RECORD_FROM_NONPASS_ITEM": "WARN",
}
META_KEEP = ("spec", "kind", "round", "final", "item", "arm", "seed", "pick", "weights", "checkpoint", "dir")


def level_of(status: str) -> str:
    return STATUS_LEVEL.get(status, "UNKNOWN")


def worst(levels) -> str:
    lv = list(levels)
    return max(lv, key=lambda x: SEVERITY[x]) if lv else "PASS"


# ------------------------------------------------------------------------------------------------ reading (read-only)
class Reader:
    """Read-only access to <EXPR4_ROOT>/ext; remembers the bytes of every file it read for the inputs digest."""

    def __init__(self, root: Path, experiments: Path | None):
        self.root = Path(root)
        self.ext = self.root / "ext"
        self.experiments = Path(experiments) if experiments else None
        self.read_digests: dict[str, str] = {}
        self._items: dict[str, dict] = {}
        self._yaml: dict[str, dict | None] = {}

    def _read(self, p: Path):
        try:
            b = p.read_bytes()
        except OSError:
            return None
        try:
            rel = str(p.relative_to(self.root))
        except ValueError:
            rel = "experiments/" + p.name
        self.read_digests[rel] = hashlib.sha256(b).hexdigest()
        return b

    def json(self, p: Path):
        b = self._read(p)
        if b is None:
            return None
        try:
            return json.loads(b.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {"__unreadable__": True}

    def experiment(self, item: str) -> dict | None:
        if item in self._yaml:
            return self._yaml[item]
        out = None
        if _yaml is not None:
            # 1) the definition the item actually ran with: ext/<ID>/resolved_config.yaml["ext"] (run_ext.py writes it)
            b = self._read(self.ext / item / "resolved_config.yaml")
            if b is not None:
                try:
                    ext = (_yaml.safe_load(b.decode("utf-8")) or {}).get("ext")
                    if isinstance(ext, dict) and ext.get("id") == item:
                        out = ext
                except Exception:          # noqa: BLE001 - fall back to the code copy
                    out = None
        if out is None and self.experiments is not None and _yaml is not None:
            # 2) the code copy's ext/experiments/<ID>.yaml (items not started yet, or no resolved config)
            b = self._read(self.experiments / f"{item}.yaml")
            if b is not None:
                try:
                    out = _yaml.safe_load(b.decode("utf-8")) or None
                except Exception:          # noqa: BLE001
                    out = {"__unreadable__": True}
        self._yaml[item] = out
        return out

    def experiment_ids(self) -> list[str]:
        if self.experiments is None or not self.experiments.is_dir():
            return []
        return sorted(p.stem for p in self.experiments.glob("*.yaml"))

    def ext_ids(self) -> list[str]:
        try:
            return sorted(p.name for p in self.ext.iterdir() if p.is_dir())
        except OSError:
            return []

    def status(self, item: str) -> dict:
        st = self.json(self.ext / item / "STATUS.json")
        if not isinstance(st, dict):
            return {"state": None, "type": None, "exists": (self.ext / item).is_dir(), "skipped_by_gate": False}
        res = st.get("result") if isinstance(st.get("result"), dict) else {}
        skipped = bool(res.get("skipped_by_gate")) or (self.ext / item / "p3e_skipped.json").is_file()
        return {"state": st.get("state"), "type": st.get("type"), "exists": True, "ended": st.get("ended"),
                "skipped_by_gate": skipped}

    def test_item(self, item: str) -> dict:
        """{item, status, indexes: {fname: {stopped, final, notes, records: {name: {rel, meta, missing}}}}}."""
        if item in self._items:
            return self._items[item]
        out = {"item": item, "status": self.status(item), "indexes": {}}
        for fname in INDEX_FILES:
            idx = self.json(self.ext / item / fname)
            if not isinstance(idx, dict) or idx.get("__unreadable__"):
                continue
            recs = {}
            for name, rel in (idx.get("records") or {}).items():
                rec = self.json(self.root / rel) if isinstance(rel, str) else None
                meta = rec.get("meta") if isinstance(rec, dict) else None
                recs[name] = {"rel": rel, "meta": meta if isinstance(meta, dict) else None, "missing": rec is None}
            out["indexes"][fname] = {"stopped": bool(idx.get("stopped")), "final": idx.get("final"),
                                     "notes": [str(n) for n in (idx.get("notes") or [])], "records": recs,
                                     "arm": idx.get("arm"), "seed": idx.get("seed")}
        self._items[item] = out
        return out

    def any_index(self, item: str) -> dict | None:
        ti = self.test_item(item)
        for fname in INDEX_FILES:
            if fname in ti["indexes"]:
                return ti["indexes"][fname]
        return None


# ------------------------------------------------------------------------------------------------ record classification
def item_family(item: str):
    """(family, arm, seed) of a single-arm test item, ('<family>', None, None) for multi-arm items, else None."""
    m = MULTI_ARM_RULE.match(item)
    if m:
        return "card_p3e" + (f"_{m.group(1).lower()}" if m.group(1) else ""), None, None
    for pat, fam in FAMILY_RULES:
        m = pat.match(item)
        if m:
            seed = int(m.group(2)) if m.lastindex and m.lastindex >= 2 else 42
            return fam, m.group(1), seed
    m = GENERIC_RULE.match(item)
    if m and not STATS_NAME.search(item):
        return m.group(1).lower(), m.group(2), int(m.group(3)) if m.group(3) else 42
    return None


def pick_of(name: str, meta) -> str:
    m = meta if isinstance(meta, dict) else {}
    p = str(m.get("pick") or "")
    if p == "valsel" or "selection" in m or "_valsel_" in name or re.match(r"^R[0-3]v_s\d+$", name):
        return "valsel"
    if p.startswith("ema"):
        return "ema"
    if p.startswith("raw"):
        return "raw"
    if m.get("weights") in ("ema", "raw"):
        return m["weights"]
    if re.search(r"_ema_u\d+$", name) or re.match(r"^R[0-3]e_s\d+$", name):
        return "ema"
    if re.search(r"_raw_u\d+$", name) or re.match(r"^R[0-3]r_s\d+$", name):
        return "raw"
    return "other"


def arm_seed_from_meta(meta, default_seed=None):
    m = meta if isinstance(meta, dict) else {}
    arm = m.get("arm") if m.get("arm") in ARMS else None
    seed = m.get("seed")
    if not isinstance(seed, int):
        s = TRAIN_ITEM_SEED.search(str(m.get("item") or ""))
        seed = int(s.group(1)) if s else default_seed
    return arm, seed


def meta_summary(meta) -> dict | None:
    if not isinstance(meta, dict):
        return None
    out = {k: meta[k] for k in META_KEEP if k in meta and not isinstance(meta[k], (dict, list))}
    g = meta.get("gates")
    if isinstance(g, dict) and "final_gate" in g:
        out["gates.final_gate"] = g.get("final_gate")
    return out


# ------------------------------------------------------------------------------------------------ family pairs
def expected_family_items(rd: Reader) -> list[str]:
    ids = set(rd.experiment_ids()) | set(rd.ext_ids())
    return sorted(i for i in ids if item_family(i) is not None)


def multi_arm_expectation(rd: Reader, item: str) -> list[tuple[str, int, str]]:
    """(arm, seed, record name) expected in a multi-arm item, from its YAML baselines (p3e:<ID>:<w>_uNNN specs)."""
    exp = rd.experiment(item) or {}
    out = []
    for name, spec in (exp.get("baselines") or {}).items():
        m = re.match(r"^p3e:P3E_(R[0-3])_s(\d+)_S\d:", str(spec))
        if m:
            out.append((m.group(1), int(m.group(2)), name))
    return out


def absence_reason(ti: dict, pick: str, rec_name_hint: str | None = None) -> tuple[str, str]:
    """('PENDING' | 'ABSENT_BY_RULE' | 'ABSENT', reason) for a family item without a record of `pick`."""
    st = ti["status"]
    if not st["exists"] or st["state"] is None:
        return "PENDING", "test item not started (no STATUS.json)"
    if st["state"] not in ENDED:
        return "PENDING", f"test item {st['state']}"
    if st["state"] == "FAIL":
        return "ABSENT", "test item FAIL"
    if st["skipped_by_gate"]:
        return "ABSENT_BY_RULE", "test item skipped by its gate"
    for idx in ti["indexes"].values():
        if idx["stopped"]:
            return "ABSENT_BY_RULE", "arm stopped (index: stopped)"
        tok = ("ema_final", "ema_u") if pick == "ema" else ("raw_final", "raw_u")
        hits = [n for n in idx["notes"] if (rec_name_hint and n.startswith(f"{rec_name_hint}: ")) or
                ("not evaluated" in n and any(t in n for t in tok))]
        if hits:
            return "ABSENT_BY_RULE", f"pick {pick} not evaluated ({hits[0][:160]})"
    if not ti["indexes"]:
        return "ABSENT", "test item PASS but no test index"
    return "ABSENT", f"no {pick} record in the test index"


def training_hint(rd: Reader, family: str, arm: str, seed: int, meta) -> str | None:
    """Training-item state behind a record (cause of a lowered final), when the item can be named."""
    m = meta if isinstance(meta, dict) else {}
    cands = []
    if isinstance(m.get("item"), str):
        cands.append(m["item"])
    if family == "p3e":
        cands.append(f"P3E_{arm}_s{seed}_S5")
    for c in cands:
        st = rd.status(c)
        if st["state"] is not None:
            return f"{c}: {st['state']}"
    return None


def family_records(rd: Reader) -> tuple[dict, list[dict]]:
    """{(family, seed, pick): {arm: entry}} and the flat record list. entry = {record | absence}."""
    table: dict[tuple, dict] = {}
    flat = []
    for item in expected_family_items(rd):
        fam, arm0, seed0 = item_family(item)
        ti = rd.test_item(item)
        idx = rd.any_index(item)
        recs = (idx or {}).get("records") or {}
        expect = [(arm0, seed0, None)] if arm0 else multi_arm_expectation(rd, item)
        seen = set()
        for name, r in recs.items():
            meta = r["meta"]
            arm, seed = (arm0, seed0) if arm0 else arm_seed_from_meta(meta, None)
            if arm0 is None and arm is None:
                m = re.match(r"^(R[0-3])", name)
                arm = m.group(1) if m else None
            pick = pick_of(name, meta)
            upd = G.record_update(name, meta)
            ent = {"item": item, "record": name, "family": fam, "arm": arm, "seed": seed, "pick": pick,
                   "update": upd["update"], "update_source": upd["source"], "update_problem": upd["problem"],
                   "item_state": ti["status"]["state"], "index_final": (idx or {}).get("final"),
                   "meta": meta_summary(meta), "missing_record_file": r["missing"]}
            if isinstance(meta, dict) and isinstance(meta.get("gates"), dict) and meta.get("final") is not None:
                fg = meta["gates"].get("final_gate")
                if fg is not None and meta.get("final") != fg:
                    ent["lowered_final"] = f"arm final u{meta.get('final')} < gate final u{fg}"
            th = training_hint(rd, fam, arm, seed, meta) if arm else None
            if th:
                ent["training"] = th
            flat.append(ent)
            if pick in PAIR_PICKS and arm in ARMS and seed is not None:
                slot = table.setdefault((fam, seed, pick), {})
                prev = (slot.get(arm) or {}).get("record")
                if prev is not None and prev["update"] != ent["update"]:
                    ent = dict(ent, update=None, update_problem=f"two records for {fam} s{seed} {arm} {pick}: "
                               f"{prev['item']}/{prev['record']} u{prev['update']} and {item}/{name} u{ent['update']}")
                slot[arm] = {"record": ent}
                seen.add((arm, seed, pick))
        for arm, seed, hint in expect:
            if arm is None or seed is None:
                continue
            for pick in PAIR_PICKS:
                if (arm, seed, pick) in seen:
                    continue
                if arm0 is None and pick != "ema":       # multi-arm items (CARD) carry EMA picks only
                    continue
                kind, why = absence_reason(ti, pick, hint)
                table.setdefault((fam, seed, pick), {}).setdefault(arm, {"absent": kind, "reason": why,
                                                                         "item": item})
    return table, flat


def family_pairs(rd: Reader, table: dict) -> list[dict]:
    out = []
    for (fam, seed, pick), arms in sorted(table.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        names = sorted(arms)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                ea, eb = arms[a], arms[b]
                row = {"family": fam, "seed": seed, "pick": pick, "arm_a": a, "arm_b": b,
                       "record_a": (ea.get("record") or {}).get("record"), "item_a": (ea.get("record") or ea).get("item"),
                       "record_b": (eb.get("record") or {}).get("record"), "item_b": (eb.get("record") or eb).get("item"),
                       "update_a": (ea.get("record") or {}).get("update"),
                       "update_b": (eb.get("record") or {}).get("update")}
                ra, rb = ea.get("record"), eb.get("record")
                if ra and rb:
                    if ra["update"] is None or rb["update"] is None:
                        row["status"] = "UNKNOWN"
                        row["detail"] = "; ".join(f"{r['record']}: {r['update_problem']}" for r in (ra, rb)
                                                  if r["update"] is None)
                    elif ra["update"] != rb["update"]:
                        row["status"] = "UNMATCHED_UPDATE"
                        hints = [f"{r['arm']}: " + ", ".join(x for x in (r.get("lowered_final"), r.get("training"),
                                                                         f"index final {r.get('index_final')}"
                                                                         if r.get("index_final") is not None else None)
                                                             if x) for r in (ra, rb)]
                        row["detail"] = (f"{a} u{ra['update']} vs {b} u{rb['update']}: any {a}-vs-{b} reading is "
                                         f"descriptive, unmatched. Hints: " + " | ".join(hints))
                    else:
                        row["status"] = "MATCHED"
                    nonpass = [r["record"] for r in (ra, rb) if r["item_state"] != "PASS"]
                    if nonpass and row["status"] == "MATCHED":
                        row["status"] = "RECORD_FROM_NONPASS_ITEM"
                        row["detail"] = f"records from a non-PASS test item: {nonpass}"
                elif ra or rb:
                    miss = eb if ra else ea
                    who = b if ra else a
                    if miss["absent"] == "PENDING":
                        row["status"] = "PENDING"
                    else:
                        row["status"] = "PARTNER_MISSING"
                    row["detail"] = f"{who}: {miss['reason']} ({miss['item']}); no {a}-vs-{b} pair can be formed"
                else:
                    row["status"] = "PENDING" if "PENDING" in (ea.get("absent"), eb.get("absent")) else "NO_RECORDS"
                    row["detail"] = f"{a}: {ea.get('reason')}; {b}: {eb.get('reason')}"
                row["level"] = level_of(row["status"])
                out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ stats items
def stats_item_ids(rd: Reader) -> list[str]:
    ids = set(i for i in rd.experiment_ids() if STATS_NAME.search(i)) | \
        set(i for i in rd.ext_ids() if STATS_NAME.search(i))
    out = []
    for i in sorted(ids):
        exp = rd.experiment(i)
        ty = (exp or {}).get("type") or rd.status(i).get("type")
        if ty is None:
            ty = next((t for t, f in STATS_FILES.items() if (rd.ext / i / f).is_file()), None)
        if ty in STATS_TYPES:
            out.append(i)
    return out


def _finding(status: str, **kw) -> dict:
    return dict(kw, status=status, level=level_of(status))


def _name_map(rd: Reader, ty: str, exp: dict | None, stats_json: dict):
    """name -> (item, meta, item_state) following the stats item's own loading order (last one wins), + findings."""
    findings = []
    if not isinstance(exp, dict) or exp.get("__unreadable__"):
        return None, [_finding("UNKNOWN", what="definition", detail="stats YAML not available (PyYAML missing or file "
                                                                     "absent): record -> item mapping unknown")]
    if ty == "p3_test_stats":
        order = [(it, "p3_test_index.json") for it in exp.get("items") or []]
    else:
        order = [(it, "p3e_test_index.json") for it in exp.get("items") or []] + \
                [(it, "p3_test_index.json") for it in exp.get("phase3_items") or []]
    names: dict[str, dict] = {}
    for it, fname in order:
        ti = rd.test_item(it)
        idx = ti["indexes"].get(fname)
        if not idx or idx["stopped"]:
            continue
        for n, r in idx["records"].items():
            if n in names and names[n]["item"] != it:
                findings.append(_finding("NAME_COLLISION", record=n, items=[names[n]["item"], it],
                                         detail=f"record name {n} in {names[n]['item']} and {it}; the stats item used "
                                                f"the one of {it} (last loaded)"))
            names[n] = {"item": it, "meta": r["meta"], "item_state": ti["status"]["state"]}
    got = set(stats_json.get("records") or [])
    if got and got != set(names):
        extra, lack = sorted(got - set(names)), sorted(set(names) - got)
        findings.append(_finding("STATS_RECORDS_DIFFER", detail=f"records in the stats output but not in the current "
                                 f"indexes {extra}; in the indexes but not in the stats output {lack} (stale stats or "
                                 f"changed indexes)", only_in_stats=extra, only_in_indexes=lack))
    return names, findings


def _compare_status(a: str, b: str, names: dict | None, formal: bool) -> dict:
    row = {"a": a, "b": b, "formal": formal}
    if names is None or a not in names or b not in names:
        miss = [x for x in (a, b) if names is None or x not in names]
        return dict(row, status="UNKNOWN", level="UNKNOWN", detail=f"cannot resolve record(s) {miss}")
    lab = G.pair_label(a, names[a]["meta"], b, names[b]["meta"])
    row.update(update_a=lab["update_a"], update_b=lab["update_b"], items=[names[a]["item"], names[b]["item"]])
    if lab["kind"] == G.VS_BASE:
        st = "BASE_REF"
    elif lab["kind"] == G.FORMAL:
        st = "MATCHED"
    elif lab["kind"] == G.DESC_UNMATCHED:
        st = "UNMATCHED_UPDATE" if formal else "UNMATCHED_DESCRIPTIVE"
    else:
        st = "UNKNOWN"
    row.update(status=st, level=level_of(st), label=lab["label"])
    nonpass = [x for x in (a, b) if names[x]["item_state"] != "PASS"]
    if nonpass and st in ("MATCHED", "BASE_REF"):
        row.update(status="RECORD_FROM_NONPASS_ITEM", level="WARN", detail=f"from a non-PASS test item: {nonpass}")
    return row


def _family_check(entries: list[dict], where: str) -> list[dict]:
    """entries: {record, family, seed, pick, arm, update}. FAMILY_UNMATCHED per (family, seed, pick)."""
    out = []
    groups: dict[tuple, list] = {}
    for e in entries:
        if e.get("arm") in ARMS and e.get("pick") in PAIR_PICKS and e.get("seed") is not None:
            groups.setdefault((e["family"], e["seed"], e["pick"]), []).append(e)
    for (fam, seed, pick), es in sorted(groups.items(), key=lambda kv: str(kv[0])):
        ups = {e["update"] for e in es}
        if len(es) < 2:
            continue
        if None in ups:
            out.append(_finding("UNKNOWN", what="family", family=fam, seed=seed, pick=pick,
                                detail=f"{where}: update unknown for {[e['record'] for e in es if e['update'] is None]}"))
        elif len(ups) > 1:
            out.append(_finding("FAMILY_UNMATCHED", family=fam, seed=seed, pick=pick,
                                arms={e["arm"]: e["update"] for e in es},
                                detail=f"{where}: arms of {fam} s{seed} ({pick}) shown side by side at updates "
                                       + ", ".join(f"{e['arm']} u{e['update']}" for e in sorted(es, key=lambda x: x['arm']))
                                       + "; their comparison is descriptive, unmatched"))
    return out


def _entry_for(rd: Reader, item: str, name: str, meta) -> dict:
    fam = item_family(item)
    if fam is None:
        return {"record": name, "family": None, "seed": None, "pick": pick_of(name, meta), "arm": None,
                "update": G.record_update(name, meta)["update"]}
    f, arm, seed = fam
    if arm is None:
        arm, seed = arm_seed_from_meta(meta, None)
    return {"record": name, "item": item, "family": f, "seed": seed, "pick": pick_of(name, meta), "arm": arm,
            "update": G.record_update(name, meta)["update"]}


def audit_test_stats(rd: Reader, sid: str, ty: str, exp: dict | None, sj: dict) -> dict:
    names, findings = _name_map(rd, ty, exp, sj)
    pairs = [list(p) for p in ((exp or {}).get("pairs") or sj.get("pairs") or []) if isinstance(p, (list, tuple))
             and len(p) == 2]
    pairset = {tuple(p) for p in pairs}
    comps = []
    for key, d in sorted((sj.get("comparisons") or {}).items()):
        if "__vs__" not in key:
            comps.append(_finding("UNKNOWN", key=key, detail="comparison key without __vs__"))
            continue
        a, b = key.split("__vs__", 1)
        formal = (isinstance(d, dict) and "gq" in d) or (a, b) in pairset
        comps.append(dict(_compare_status(a, b, names, formal), key=key))
    keys = set((sj.get("comparisons") or {}).keys())
    for a, b in pairs:
        if f"{a}__vs__{b}" not in keys:
            miss = [x for x in (a, b) if names is None or x not in names]
            findings.append(_finding("DECLARED_PAIR_MISSING", pair=[a, b],
                                     detail=f"declared pair {a} vs {b} not compared (record(s) not available: {miss})"))
    groups = (exp or {}).get("groups") or {g: e.get("records") for g, e in (sj.get("replication") or {}).items()}
    by_key = {c.get("key"): c for c in comps}
    for g, members in (groups or {}).items():
        singles = []
        for m in members or []:
            if isinstance(m, (list, tuple)) and len(m) == 2:
                c = by_key.get(f"{m[0]}__vs__{m[1]}")
                if c is None:
                    findings.append(_finding("GROUP_MEMBER_MISSING", group=g, member=list(m),
                                             detail=f"group {g}: pair {m[0]} vs {m[1]} has no comparison"))
                elif c["status"] == "UNMATCHED_DESCRIPTIVE":            # a group pair is formal by definition
                    findings.append(_finding("UNMATCHED_UPDATE", group=g, member=list(m),
                                             detail=f"group {g}: {c.get('label')}"))
            else:
                singles.append(m)
        ups = {}
        for m in singles:
            if names is None or m not in names:
                findings.append(_finding("GROUP_MEMBER_MISSING", group=g, member=m,
                                         detail=f"group {g}: record {m} not available"))
                continue
            u = G.record_update(m, names[m]["meta"])
            if not u["base"]:
                ups[m] = u["update"]
        if None in ups.values():
            findings.append(_finding("UNKNOWN", group=g, detail=f"group {g}: update unknown for "
                                     f"{[k for k, v in ups.items() if v is None]}"))
        elif len(set(ups.values())) > 1:
            findings.append(_finding("SEED_MIXED_UPDATE", group=g, updates=ups,
                                     detail=f"group {g} (replication across seeds) mixes updates {ups}"))
    if names is not None:
        ents = [_entry_for(rd, v["item"], n, v["meta"]) for n, v in names.items()]
        findings += _family_check(ents, sid)
    return {"comparisons": comps, "findings": findings, "declared_pairs": pairs}


def audit_xgen(rd: Reader, sid: str, sj: dict) -> dict:
    findings, cells = [], {}
    for key, c in (sj.get("cells") or {}).items():
        parts = str(key).split("|")
        if len(parts) != 4 or not isinstance(c, dict):
            findings.append(_finding("UNKNOWN", cell=key, detail="malformed cell entry"))
            continue
        gen, card, arm, seed = parts
        seed = None if seed in ("None", "null", "") else int(seed)
        idx = rd.any_index(c.get("item", "")) or {}
        r = (idx.get("records") or {}).get(c.get("record"))
        meta = r["meta"] if r else None
        upd = G.record_update(c.get("record"), meta)
        cells[key] = {"gen": gen, "card": card, "arm": arm, "seed": seed, "item": c.get("item"),
                      "record": c.get("record"), "update": upd["update"], "base": upd["base"],
                      "pick": pick_of(str(c.get("record")), meta), "problem": upd["problem"] if r else
                      "record not found in the item's current test index"}
        if r is None or (upd["update"] is None and not upd["base"]):
            findings.append(_finding("UNKNOWN", cell=key, detail=f"{c.get('item')}/{c.get('record')}: "
                                     f"{cells[key]['problem']}"))
    ents = [{"record": f"{v['item']}/{v['record']}", "family": f"{v['gen']}|{v['card']}", "seed": v["seed"],
             "pick": v["pick"], "arm": v["arm"], "update": v["update"]} for v in cells.values() if v["arm"] in ARMS]
    findings += _family_check(ents, sid)
    for key, ent in (sj.get("cross_generator") or {}).items():
        try:
            card, arm, seed = str(key).split("|")
        except ValueError:
            continue
        ups = {}
        for g in (ent.get("delta") or {}):
            c = cells.get(f"{g}|{card}|{arm}|{seed}")
            ups[g] = c["update"] if c else None
        if arm != "base" and len({u for u in ups.values()}) > 1:
            st = "UNKNOWN" if None in ups.values() else "UNMATCHED_DESCRIPTIVE"
            findings.append(_finding(st, what="cross_generator", key=key, updates=ups,
                                     detail=f"cross-generator {arm} s{seed} ({card} card) at updates {ups}: descriptive, "
                                            "unmatched"))
    for key in (sj.get("card_effect") or {}):
        try:
            gen, arm, seed = str(key).split("|")
        except ValueError:
            continue
        # every card of this (gen, arm, seed) in the cells; no card / node names are assumed (a lane can be added)
        by_card = {c["card"]: c for c in cells.values() if (c["gen"], c["arm"], str(c["seed"])) == (gen, arm, seed)}
        live = {k: v["update"] for k, v in by_card.items() if not v["base"]}
        if arm != "base" and len(live) > 1 and len(set(live.values())) > 1:
            st = "UNKNOWN" if None in live.values() else "UNMATCHED_DESCRIPTIVE"
            findings.append(_finding(st, what="card_effect", key=key, updates=live,
                                     detail=f"card effect {gen} {arm} s{seed} across cards at updates {live}: "
                                            "descriptive, unmatched"))
    for key in (sj.get("replication") or {}):
        try:
            gen, card, arm = str(key).split("|")
        except ValueError:
            continue
        ups = {c["seed"]: c["update"] for c in cells.values() if (c["gen"], c["card"], c["arm"]) == (gen, card, arm)}
        if arm != "base" and len(set(ups.values())) > 1:
            st = "UNKNOWN" if None in ups.values() else "SEED_MIXED_UPDATE"
            findings.append(_finding(st, what="replication", key=key, updates=ups,
                                     detail=f"replication {key} across seeds at updates {ups}"))
    deltas = [{"key": k, "status": "BASE_REF", "level": "PASS"} for k in (sj.get("deltas_vs_own_base") or {})]
    return {"comparisons": deltas, "findings": findings, "cells": cells}


def audit_stats_items(rd: Reader) -> dict:
    out = {}
    for sid in stats_item_ids(rd):
        exp = rd.experiment(sid)
        st = rd.status(sid)
        ty = (exp or {}).get("type") or st.get("type")
        ent = {"item": sid, "type": ty, "state": st["state"]}
        if st["state"] not in ENDED:
            ent.update(verdict="PENDING", findings=[], comparisons=[],
                       note="not ended" if st["state"] else "not started")
            out[sid] = ent
            continue
        sj = rd.json(rd.ext / sid / STATS_FILES.get(ty, "")) if ty in STATS_FILES else None
        if not isinstance(sj, dict) or sj.get("__unreadable__"):
            f = _finding("STATS_FAILED" if st["state"] == "FAIL" else "UNKNOWN",
                         detail=f"item {st['state']}, no readable {STATS_FILES.get(ty)}")
            ent.update(verdict=f["level"], findings=[f], comparisons=[])
            out[sid] = ent
            continue
        res = audit_xgen(rd, sid, sj) if ty == "xgen_report" else audit_test_stats(rd, sid, ty, exp, sj)
        if st["state"] == "FAIL":
            res["findings"].append(_finding("STATS_FAILED", detail="item FAIL; a partial output was audited"))
        ent.update(res)
        levels = [c["level"] for c in res["comparisons"]] + [f["level"] for f in res["findings"]]
        ent["verdict"] = worst(levels)
        ent["counts"] = _count(res["comparisons"] + res["findings"])
        out[sid] = ent
    return out


def _count(rows) -> dict:
    c = {}
    for r in rows:
        c[r["status"]] = c.get(r["status"], 0) + 1
    return dict(sorted(c.items()))


# ------------------------------------------------------------------------------------------------ top level
def run_audit(root, experiments=None) -> dict:
    t0 = time.time()
    rd = Reader(Path(root), Path(experiments) if experiments else None)
    notes = []
    if _yaml is None:
        notes.append("PyYAML not importable: stats definitions unknown (affected checks report UNKNOWN)")
    if rd.experiments is None or not rd.experiments.is_dir():
        notes.append("experiments directory not available: expected (not yet started) items are not listed")
    table, flat = family_records(rd)
    pairs = family_pairs(rd, table)
    stats = audit_stats_items(rd)
    levels = [p["level"] for p in pairs] + [s["verdict"] for s in stats.values()]
    verdict = worst(levels)
    hard = [dict(p, where="family") for p in pairs if p["level"] == "UNMATCHED_UPDATE"]
    unknown = [dict(p, where="family") for p in pairs if p["level"] == "UNKNOWN"]
    for sid, s in stats.items():
        for r in s.get("comparisons", []) + s.get("findings", []):
            if r["level"] == "UNMATCHED_UPDATE":
                hard.append(dict(r, where=sid))
            elif r["level"] == "UNKNOWN":
                unknown.append(dict(r, where=sid))
    digest = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(rd.read_digests.items())).encode()).hexdigest()
    return {
        "schema": SCHEMA, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": verdict,
        "rule": "two trained-arm records form a formal pair only at the same known update; otherwise the pair is "
                "'descriptive, unmatched' (pairing_guard.pair_label)",
        "counts": {"pairs": _count(pairs), "stats_items": _count([{"status": s["verdict"]} for s in stats.values()]),
                   "records": len(flat), "hard_flags": len(hard), "unknown": len(unknown)},
        "hard_flags": hard, "unknown": unknown, "pairs": pairs, "stats_items": stats, "records": flat,
        "inputs": {"files_read": len(rd.read_digests), "sha256": digest}, "notes": notes,
        "seconds": round(time.time() - t0, 3),
    }


def _md_cell(x) -> str:
    return "" if x is None else str(x).replace("|", "/").replace("\n", " ")


def render_md(rep: dict, max_rows: int = 400) -> str:
    L = [f"# Pairing audit: {rep['verdict']}", "",
         f"Generated {rep['generated_utc']}; inputs sha256 `{rep['inputs']['sha256'][:16]}` ({rep['inputs']['files_read']} "
         f"files). Rule: {rep['rule']}.", "",
         f"- pairs: {rep['counts']['pairs']}", f"- stats items: {rep['counts']['stats_items']}",
         f"- hard flags (UNMATCHED_UPDATE): {rep['counts']['hard_flags']}; UNKNOWN: {rep['counts']['unknown']}", ""]
    for n in rep.get("notes") or []:
        L.append(f"- note: {n}")
    L += ["", "## Hard flags (UNMATCHED_UPDATE)", ""]
    L += [f"- **{_md_cell(h.get('where'))}**: " + " ".join(_md_cell(x) for x in (h.get("key"), h.get("label"),
                                                                                  h.get("detail")) if x)
          for h in rep["hard_flags"]] or ["- none"]
    L += ["", "## UNKNOWN (missing information, never PASS)", ""]
    L += [f"- **{_md_cell(u.get('where'))}**: {_md_cell(u.get('detail') or u.get('key'))}" for u in rep["unknown"]] \
        or ["- none"]
    L += ["", "## Family pairs (arms of one family / seed / pick)", "",
          "| family | seed | pick | pair | records | updates | status | detail |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for p in rep["pairs"][:max_rows]:
        L.append(f"| {p['family']} | {p['seed']} | {p['pick']} | {p['arm_a']}-{p['arm_b']} | "
                 f"{_md_cell(p.get('item_a'))}/{_md_cell(p.get('record_a'))}, {_md_cell(p.get('item_b'))}/"
                 f"{_md_cell(p.get('record_b'))} | {_md_cell(p.get('update_a'))} / {_md_cell(p.get('update_b'))} | "
                 f"{p['status']} | {_md_cell(p.get('detail'))[:220]} |")
    L += ["", "## Stats / MATRIX items", "", "| item | type | state | verdict | counts |", "| --- | --- | --- | --- | --- |"]
    for sid, s in rep["stats_items"].items():
        L.append(f"| {sid} | {s.get('type')} | {s.get('state')} | {s['verdict']} | {_md_cell(s.get('counts', ''))} |")
    L += ["", "## Warnings by stats item", ""]
    for sid, s in rep["stats_items"].items():
        ws = [r for r in s.get("comparisons", []) + s.get("findings", []) if r["level"] == "WARN"]
        if not ws:
            continue
        L.append(f"### {sid}")
        for r in ws[:60]:
            what = " ".join(_md_cell(x) for x in (r.get("key"), r.get("label"), r.get("detail")) if x)
            L.append(f"- {r['status']}: {what[:300]}")
        if len(ws) > 60:
            L.append(f"- ... {len(ws) - 60} more (see PAIRING_AUDIT.json)")
    return "\n".join(L) + "\n"


def write_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="EXPR4_ROOT (holds ext/)")
    ap.add_argument("--experiments", default=None, help="expr4/ext/experiments of the code copy")
    ap.add_argument("--out", required=True, help="output directory (never inside --root)")
    a = ap.parse_args(argv)
    root, out = Path(a.root).resolve(), Path(a.out).resolve()
    if out == root or root in out.parents:
        print("refusing: --out is inside --root (the audit is read-only on results)", file=sys.stderr)
        return 2
    rep = run_audit(root, a.experiments)
    write_atomic(out / "PAIRING_AUDIT.json", json.dumps(rep, indent=1, sort_keys=False, default=str) + "\n")
    write_atomic(out / "PAIRING_AUDIT.md", render_md(rep))
    print(f"pairing audit {rep['verdict']}: hard {rep['counts']['hard_flags']}, unknown {rep['counts']['unknown']}, "
          f"pairs {rep['counts']['pairs']}, stats {rep['counts']['stats_items']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
