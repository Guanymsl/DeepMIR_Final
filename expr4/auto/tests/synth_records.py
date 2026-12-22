"""Synthetic Expr4 result trees for the auto-check tests (same file formats as the lab: STATUS.json, p3_test_index.json /
p3e_test_index.json, <record>/p3_test_record.json with `meta`, *_stats.json, experiments/<ID>.yaml). NOT results."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

SENTINEL = 0.123456789          # metric value planted in every record / comparison; must never reach an audit output


class Tree:
    def __init__(self, base: Path):
        self.root = Path(base) / "expr4"
        self.exp = Path(base) / "code" / "expr4" / "ext" / "experiments"
        (self.root / "ext").mkdir(parents=True, exist_ok=True)
        self.exp.mkdir(parents=True, exist_ok=True)

    def yaml(self, item: str, **body) -> None:
        (self.exp / f"{item}.yaml").write_text(yaml.safe_dump(dict(id=item, **body), sort_keys=False), encoding="utf-8")

    def status(self, item: str, state: str = "PASS", type_: str = "p3_test", **extra) -> Path:
        d = self.root / "ext" / item
        d.mkdir(parents=True, exist_ok=True)
        st = {"state": state, "type": type_, "experiment": item, "ended": "2026-12-22T00:00:00+0000"
              if state in ("PASS", "FAIL") else None, **extra}
        (d / "STATUS.json").write_text(json.dumps(st), encoding="utf-8")
        return d

    def test_item(self, item: str, records: dict, state: str = "PASS", index_file: str = "p3_test_index.json",
                  index_extra: dict | None = None, type_: str | None = None, yaml_body: dict | None = None) -> None:
        """records = {name: meta or None}; meta None writes a record without meta."""
        type_ = type_ or ("p3e_test" if index_file.startswith("p3e") else "p3_test")
        d = self.status(item, state, type_)
        idx = {"gpu": "GPU-X", "seed_rule": "formal_test", "notes": [], "records": {}, **(index_extra or {})}
        for name, meta in records.items():
            rd = d / name
            rd.mkdir(parents=True, exist_ok=True)
            rec = {"means": {"m3": SENTINEL, "clap": SENTINEL}, "n": 100, "fad": SENTINEL, "model": name}
            if meta is not None:
                rec["meta"] = meta
            (rd / "p3_test_record.json").write_text(json.dumps(rec), encoding="utf-8")
            idx["records"][name] = f"ext/{item}/{name}/p3_test_record.json"
        (d / index_file).write_text(json.dumps(idx), encoding="utf-8")
        self.yaml(item, type=type_, **(yaml_body or {}))

    def stats_item(self, item: str, type_: str, comparisons: dict, records: list, state: str = "PASS",
                   yaml_body: dict | None = None, extra: dict | None = None) -> None:
        """comparisons = {key: formal(bool)}: formal ones carry a gq entry (as p3_test_stats writes them)."""
        d = self.status(item, state, type_)
        comps = {}
        for k, formal in comparisons.items():
            c = {"m3": {"mean": SENTINEL, "ci95": [SENTINEL, SENTINEL]}}
            if formal:
                c["gq"] = {"gq": "PASS", "clap_ci95": [SENTINEL, SENTINEL]}
            comps[k] = c
        fname = {"p3_test_stats": "p3_test_stats.json", "p3e_test_stats": "p3e_test_stats.json"}[type_]
        out = {"gpu": ["GPU-X"], "records": sorted(records), "comparisons": comps, "notes": [], **(extra or {})}
        (d / fname).write_text(json.dumps(out), encoding="utf-8")
        self.yaml(item, type=type_, **(yaml_body or {}))

    def xgen_item(self, item: str, stats: dict, state: str = "PASS") -> None:
        d = self.status(item, state, "xgen_report")
        (d / "xgen_stats.json").write_text(json.dumps(stats), encoding="utf-8")
        self.yaml(item, type="xgen_report", cells=[])


def sft_meta(arm: str, seed: int, pick: str, rnd: int, final: int | None = None, gate_final: int = 200) -> dict:
    final = rnd if final is None else final
    item = f"SFT_{arm}_s{seed}"
    return {"spec": f"sftp3:{item}:{pick}", "kind": "sftp3", "round": rnd, "final": final,
            "dir": f"ext/{item}/run/checkpoints/round_{rnd:03d}", "item": item, "arm": arm, "pick": pick,
            "gates": {"final_gate": gate_final, "entry": {"open": True, "evidence": {"m3": SENTINEL}}},
            "state_sha256": "0" * 64, "label": "regenerated on GPU-X", "reused": False, "sha256": "0" * 64}


def ck_meta(rnd: int, weights: str = "ema", valsel: bool = False) -> dict:
    m = {"checkpoint": f"round_{rnd:03d}", "round": rnd, "weights": weights, "sha256": "1" * 64}
    if valsel:
        m["selection"] = {"round": rnd, "label": f"EMA u{rnd}", "candidates": [10, 20, 50], "score": SENTINEL}
    return m


BASE_META = {"spec": "init", "reused": False, "checkpoint": "Base + initial LoRA (B = 0), sha 0", "backend": "x"}
