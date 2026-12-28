"""Phase 22d Best-of-N pool extension (bundle study10s_bon_p22d_v1): registry and constants shared by launch.py and the
tests (and mirrored in the controller's gates.T22D_JOBS).  No torch import.  prereg/PREREG_P22D_BON.md (written 2026-12-16 before any k = 16..31 clip existed) is the
protocol; the controller pins its sha256 (run_job.T22D_PREREG_SHA256).

Every phase-22d job runs on lane 0 (lane 0, NVIDIA GeForce RTX 5090) and writes only
results/study10s/track_a_bon/<job>.  The existing k = 0..15 pools (RTX 5070 Ti) are read only:
  A0        study10s/A0_dev_panel/A0 + study10s/A0_dev_panel_instr_fill/A0  (controller jobs 1500 / 1502)
  A3 u160   study10s/track_a/t22_panel_a3_u160/gen/A3                         (t22_panel_a3_u160)
  A1 u160   study10s/track_a/t22_panel_a1_u160/gen/A1                         (t22_panel_a1_u160)
  A1 u640   study10s/track_a/t22_panel_a1_u640/gen/A1                         (t22_panel_a1_u640, from the PASS formal run:
                                                                              t22_formal_a1 or its retry t22_formal_a1_r2)
t22bon_gen_<arm>    k = 16..31 of the 20 dev_panel_instr prompts from the arm's k = 0..15 checkpoint (A0: no LoRA)
t22bon_score_<arm>  M3 / CLAP / Audiobox / MuQ / spectral metrics of all 640 clips (k = 0..31) on the RTX 5090
"""
import os
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent             # research/study10s/pipeline
DEVICE = os.environ.get("T22_BON_DEVICE_NAME", "NVIDIA GeForce RTX 5090")   # GPU of the k = 16..31 extension
BASE_GPU = os.environ.get("T22_DEVICE_NAME", "NVIDIA GeForce RTX 5070 Ti")   # GPU of the existing k = 0..15 pools
LANE = 0
SEED = 42
OUT_REL = Path("study10s") / "track_a_bon"
SPLIT = "dev_panel_instr"
SPLIT_SET = "dev_panel_instr"                 # score_dir --expect-split
K_BASE, K_ALL = 16, 32                        # existing k = 0..15; extension k = 16..31; pool M = 32
N_PROMPTS = 20
CONFIG_SHA256 = "9cbb0016f5e9cf9dec3310d6e458566073300cd3c4b171b6449cfcaad835f05e"   # temporal_nft/configs/standard_nft.json
PREREG = "docs/PREREG_P22D_BON.md"      # relative to research/study10s
LABEL = "M3 (gate NOT_ACCEPTED; licence fields pending)"
XHW_PROMPTS = 2                               # cross-hardware diagnostic: k = 0 of the first 2 prompts, report only
A0_DIRS = tuple(os.environ.get("T22_A0_DIRS", "study10s/A0_dev_panel_instr/A0").split(","))
ARMS = {"a0": ("A0", None), "a3_u160": ("A3", 160), "a1_u160": ("A1", 160), "a1_u640": ("A1", 640)}
METRICS = ("m3", "clap", "pq", "ce", "cu", "pc", "muq", "centroid", "rolloff85", "hf_ratio", "bw30",
           "trailing_silent_seconds", "silence_fraction", "clipping_ratio")
COLUMNS = ("arm", "update", "example_id", "k", "pool_half", "seed", "wav_sha256", "gen_gpu", "gen_seconds", "score_gpu",
           "source_dir") + METRICS + ("oldRM_mean",)


def registry():
    jobs = {}
    for tag, (arm, update) in ARMS.items():
        for kind in ("t22bon_gen", "t22bon_score"):
            jobs[f"{kind}_{tag}"] = {"kind": kind, "arm": arm, "update": update, "lane": LANE, "tag": tag}
    return jobs


JOBS = registry()


def arm_label(spec):
    return spec["arm"] if spec["update"] is None else f"{spec['arm']}_u{spec['update']}"


def base_dirs(spec):
    """results-relative folders that hold the arm's existing k = 0..15 clips."""
    if spec["arm"] == "A0":
        return list(A0_DIRS)
    return [f"study10s/track_a/t22_panel_{spec['arm'].lower()}_u{spec['update']}/gen/{spec['arm']}"]


def gen_out(tag):
    """results-relative folder of the k = 16..31 clips of an arm."""
    return f"{OUT_REL.as_posix()}/t22bon_gen_{tag}/gen/{JOBS['t22bon_gen_' + tag]['arm']}"
