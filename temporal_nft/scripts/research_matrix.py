"""Generate the preregistered run matrix without accessing evaluation results."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tnft.runtime import ROOT


# Three fixed GPU lanes: lane 0 = one 32 GB card, lanes 1-2 = 16 GB cards.
NODES = ("lane0", "lane1", "lane2")
CORE = {
    "A1": "ddpo", "A2": "local_ddpo", "A3": "standard",
    "A4": "direct_additive", "A5": "clip_centered", "A6": "double_centered",
    "A7": "global_preserving", "B1": "global_preserving",
}


def arm(id_, method="global_preserving", placebo="none", **config):
    return {"id": id_, "method": method, "placebo": placebo, "config": config}


# Gated arms (PLAN_V2 sec. 2.3-2.4, gate G5): kept out of CORE, screens() and the formal matrix,
# so the preregistered allocations and holdout.py's formal model list are unchanged.
# A8 = A6 (double-centred credit) with the joint projection onto box, row mean and per-second
# zero-sum (tnft.credit.joint_projection) in place of clipping; everything else as A6.
GATED = {"A8": arm("A8", "double_centered", mapping="joint")}


def screens():
    # A3 also covers C_30s, D_lambda0 and B3 after averaging centered credit.
    return [
        arm("A4", "direct_additive"), arm("A5", "clip_centered"),
        arm("A6", "double_centered"),
        arm("B1", placebo="temporal_permutation"),
        arm("B2", placebo="sample_shuffle"),
        arm("B4", placebo="random_zero_mean"),
        arm("B5", placebo="reverse"), arm("B6", placebo="shift"),
        *[arm(f"C_{seconds}s", credit_resolution_seconds=seconds)
          for seconds in (15, 10, 6, 5, 3, 2)],
        *[arm(f"D_lambda_{strength:g}", lambda_local=strength)
          for strength in (.25, .5, 2, 4)],
        arm("E_position", normalization="position"),
        arm("E_group", "group_centered"),
        arm("E_affine", "clip_centered", mapping="bounded_affine"),
        arm("E_sigmoid", "clip_centered", mapping="sigmoid"),
        *[arm(f"F_{method}", smoothing=method)
          for method in ("moving_average", "gaussian", "multiscale")],
        *[arm(f"G_{size}", group_size=size) for size in (2, 8, 16)],
        *[arm(f"H_ref_{coefficient:g}", reference_coefficient=coefficient)
          for coefficient in (0, .001, .01)],
    ]


def matrix(stage, lane):
    if stage == "screen":
        # Within-node references for each screen. Same training seed on all lanes.
        # Relative throughput is measured by the development jobs. Assignment is fixed.
        rates = (1.6, 1., 1.)
        allocations = [[arm("A3", "standard"), arm("A7")] for _ in NODES]
        # E's mapping controls change just the mapping against clip-centered credit.
        allocations[0].extend([arm("A5", "clip_centered"),
                               arm("E_affine", "clip_centered", mapping="bounded_affine"),
                               arm("E_sigmoid", "clip_centered", mapping="sigmoid")])
        # E_group uses the clipping used by A5/A6. Repeat that anchor as needed.
        allocations[1].extend([arm("A5", "clip_centered"), arm("E_group", "group_centered")])
        fixed = {"A5", "E_affine", "E_sigmoid", "E_group"}
        for row in screens():
            if row["id"] in fixed:
                continue
            index = min(range(3), key=lambda i: len(allocations[i]) / rates[i])
            allocations[index].append(row)
        return allocations[lane], 42, 160
    if stage == "formal":
        rows = [arm(id_, CORE[id_], "temporal_permutation" if id_ == "B1" else "none")
                for id_ in ("A3", "A7", "B1", "A4", "A5", "A6", "A1", "A2")]
        return rows, (42, 43, 44)[lane], 640
    raise ValueError(stage)


def training_config(row, seed, samples):
    cfg = json.loads((ROOT / "configs/standard_nft.json").read_text())
    cfg.update(row["config"], seed=seed)
    if samples % cfg["group_size"]:
        raise ValueError("Sample budget must divide by group size")
    cfg["updates"] = samples // cfg["group_size"]
    return cfg


if __name__ == "__main__":
    for stage in ("screen", "formal"):
        for lane, node in enumerate(NODES):
            rows, seed, budget = matrix(stage, lane)
            print(stage, node, seed, budget, " ".join(row["id"] for row in rows))
