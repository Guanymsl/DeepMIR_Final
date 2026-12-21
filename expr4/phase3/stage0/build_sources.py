"""Stage 0 step 1: collect the existing clean D100 clips of every source (read only) and the X06 Base BoN pool.

Writes $P3S0_WORK/manifests/sources.csv (one row per source x prompt, k = 0, CFG 1, 50 steps) with the file sha256
re-hashed and checked against the item manifest, the GPU M3 of the item's EVD per_clip.csv (device tag 'gpu_evd'),
and $P3S0_WORK/manifests/bon_base.csv (X06_bonpool Base clips, all k, with their GPU M3).

  python build_sources.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s0common as S  # noqa: E402

FIELDS = ["clip_id", "source", "variant", "prompt_id", "k", "item", "model", "path", "sha256", "manifest_sha256",
          "gpu", "checkpoint", "m3_gpu_evd", "candidate"]


def item_rows(src: dict) -> list[dict]:
    man = S.read_csv(S.EXT / src["manifest"])
    pc = {(r["prompt_id"], r["k"], r["model"], r["cfg_scale"], r["steps"]): r for r in S.read_csv(S.EXT / src["per_clip"])}
    rows = []
    for r in man:
        if src["model"] is not None and r["model"] != src["model"]:
            continue
        if str(r["cfg_scale"]) not in ("1", "1.0") or str(r["steps"]) != "50" or str(r["k"]) != "0":
            continue
        p = pc.get((r["prompt_id"], r["k"], r["model"], r["cfg_scale"], r["steps"]))
        if p is None or p["sha256"] != r["sha256"]:
            raise RuntimeError(f"{src['key']}: per_clip row missing or sha differs for {r['prompt_id']}")
        rows.append(dict(source=src["key"], variant="clean", prompt_id=r["prompt_id"], k=r["k"], item=src["item"],
                         model=r["model"], path=str(S.EXPR4_ROOT / r["path"]), manifest_sha256=r["sha256"],
                         gpu=r.get("gpu", ""), checkpoint=r.get("checkpoint_sha256", ""), m3_gpu_evd=p["m3"],
                         candidate=src["candidate"]))
    return rows


def main():
    out = S.WORK / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in S.SOURCES:
        rs = item_rows(src)
        pids = [r["prompt_id"] for r in rs]
        if len(rs) != 100 or len(set(pids)) != 100:
            raise RuntimeError(f"{src['key']}: expected 100 distinct prompts, got {len(rs)} / {len(set(pids))}")
        rows += rs
    for r in rows:
        r["sha256"] = S.sha256_file(r["path"])
        if r["sha256"] != r["manifest_sha256"]:
            raise RuntimeError(f"sha mismatch {r['path']}")
        r["clip_id"] = f"{r['source']}|clean|{r['prompt_id']}"
    ids = {s: sorted(r["prompt_id"] for r in rows if r["source"] == s) for s in S.SOURCE_KEYS}
    if len({tuple(v) for v in ids.values()}) != 1:
        raise RuntimeError("sources do not share the same 100 prompt ids")
    S.write_csv(out / "sources.csv", rows, FIELDS)
    S.log(f"sources.csv: {len(rows)} clean clips, per source {Counter(r['source'] for r in rows)}, "
          f"gpus {Counter(r['gpu'] for r in rows)}")
    # X06 Base BoN pool (50 prompts x 32 samples) for the advantage simulation
    man = S.read_csv(S.EXT / "X06_bonpool" / "manifest.csv")
    pc = {(r["prompt_id"], r["k"], r["model"]): r for r in S.read_csv(S.EXT / "X06_bonpool" / "per_clip.csv")}
    bon = []
    for r in man:
        if r["model"] != "base":
            continue
        p = pc[(r["prompt_id"], r["k"], r["model"])]
        if p["sha256"] != r["sha256"]:
            raise RuntimeError("X06 per_clip sha differs")
        bon.append(dict(clip_id=f"BON|clean|{r['prompt_id']}_k{r['k']}", source="BON", variant="clean",
                        prompt_id=r["prompt_id"], k=r["k"], item="X06_bonpool", model="base",
                        path=str(S.EXPR4_ROOT / r["path"]), sha256=r["sha256"], manifest_sha256=r["sha256"],
                        gpu=r.get("gpu", ""), checkpoint=r.get("checkpoint_sha256", ""), m3_gpu_evd=p["m3"],
                        candidate="base"))
    for r in bon:
        if S.sha256_file(r["path"]) != r["manifest_sha256"]:
            raise RuntimeError(f"sha mismatch {r['path']}")
    S.write_csv(out / "bon_base.csv", bon, FIELDS)
    S.log(f"bon_base.csv: {len(bon)} clips, {len({r['prompt_id'] for r in bon})} prompts, "
          f"k per prompt {Counter(Counter(r['prompt_id'] for r in bon).values())}")


if __name__ == "__main__":
    main()
