"""Run every math-analysis item (CPU, 4 threads, fixed seeds). Usage: python -m math_analysis.run_all [--quick]
(from the expr4 directory) or python run_all.py [--quick]. Each item writes results/<name>.json."""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ITEMS = ["m1_ddpo_nft", "m2_bias_drift", "m3_ref_dose", "m4_snr_kl", "m5_ensemble", "m6_prior_bias", "m7_fixes",
         "p1b_ema", "p2_warning", "q1_gap_uncertainty", "q1_ladder", "p3_eps_mechanism", "p3_replay_calibration"]


def main(quick: bool = False) -> None:
    for name in ITEMS:
        t0 = time.time()
        mod = importlib.import_module(f"math_analysis.{name}")
        mod.main(quick=quick)
        print(f"{name}: {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
