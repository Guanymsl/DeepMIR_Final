"""Build the anonymised crop index and the public pair table from the EXACT GCCA AIME split (REAL data).

Inputs (private, local copy verified byte-identical to the cluster GCCA copy by sha256):
  gcca_experiment/data/manifests/aime_mq_pairs.csv, aime_crops.csv
Outputs:
  private/crop_index_map.csv      crop key -> anon index (PRIVATE; never published)
  private/desc_index_map.csv      description -> anon group index (PRIVATE)
  features/aime_pairs_public.csv  split, anon pair idx, a_idx, b_idx, a_sys, b_sys, group, y (public-safe)
  features/aime_crops_public.csv  anon idx, split, system, group (public-safe)
  private/batch_<k>.txt           crop file lists for streaming from the cluster
Anon index = rank of sha256("cross_rm_2026-12-15|" + key) (deterministic, not invertible without the map).
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

B = Path(__file__).resolve().parents[3]
R = B / "cross_rm_2026-12-15"
MAN = B / "gcca_experiment/data/manifests"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    pairs = pd.read_csv(MAN / "aime_mq_pairs.csv")
    crops = pd.read_csv(MAN / "aime_crops.csv")
    h_pairs, h_crops = sha(MAN / "aime_mq_pairs.csv"), sha(MAN / "aime_crops.csv")
    assert h_pairs.startswith("4f7335fc") and h_crops.startswith("e74f206e"), "manifest changed"
    order = sorted(crops["key"], key=lambda k: hashlib.sha256(f"cross_rm_2026-12-15|{k}".encode()).hexdigest())
    idx = {k: i for i, k in enumerate(order)}
    tracks = pd.read_csv(MAN / "aime_tracks.csv").set_index("track_id")
    crops["idx"] = crops["key"].map(idx)
    crops["system"] = crops["track_id"].map(tracks["model"])
    descs = sorted(pairs["description"].unique(), key=lambda d: hashlib.sha256(f"cross_rm|desc|{d}".encode()).hexdigest())
    didx = {d: i for i, d in enumerate(descs)}
    crops["group"] = crops["track_id"].map(tracks["description"]).map(didx)
    info = pd.read_csv(MAN / "aime_crop_info.csv").set_index("key")
    crops["complete"] = crops["key"].map(info["complete"]).fillna(False).astype(bool)
    crops["sr"] = crops["key"].map(info["sr"])
    (R / "private").mkdir(exist_ok=True)
    crops[["key", "idx", "split", "system", "group", "complete", "sr"]].to_csv(R / "private/crop_index_map.csv", index=False)
    pd.DataFrame({"description": descs, "group": range(len(descs))}).to_csv(R / "private/desc_index_map.csv", index=False)
    pub = pd.DataFrame({
        "pair": range(len(pairs)), "split": pairs["split"], "group": pairs["description"].map(didx),
        "a_idx": pairs["a_crop"].map(idx), "b_idx": pairs["b_crop"].map(idx),
        "a_sys": pairs["a_model"], "b_sys": pairs["b_model"], "y": pairs["y"]})
    (R / "features").mkdir(exist_ok=True)
    pub.to_csv(R / "features/aime_pairs_public.csv", index=False)
    crops.sort_values("idx")[["idx", "split", "system", "group", "complete"]].to_csv(R / "features/aime_crops_public.csv", index=False)
    # streaming batches: val+test first, then train in three batches (only existing, complete crops on the cluster)
    have = crops[crops["complete"]]
    batches = [have[have.split.isin(["val", "test"])], *[g for _, g in have[have.split == "train"].groupby(have[have.split == "train"]["idx"] % 3)]]
    for k, g in enumerate(batches):
        (R / "private" / f"batch_{k}.txt").write_text("\n".join(f"{x}.wav" for x in sorted(g["key"])) + "\n", encoding="utf-8")
    meta = {"label": "REAL", "pairs_manifest_sha256": h_pairs, "crops_manifest_sha256": h_crops,
            "split_manifest_hash12": h_pairs[:12], "n_crops": len(crops), "n_complete": int(crops["complete"].sum()),
            "batches": [len(g) for g in batches], "n_pairs": {s: int((pairs.split == s).sum()) for s in ("train", "val", "test")}}
    (R / "features/INDEX_META.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
