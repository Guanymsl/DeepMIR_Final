"""Cluster-side paths for the automated report build (no credentials, no hostnames).

ROOT   <SHARED>/expr4_report_auto (or $E4R_ROOT)
DATA   persistent mirror of the per-arm small artifacts copied from ext/ + static inputs + spectra npz
CACHE  persistent FAD bootstrap draw vectors (one .npy per arm x features sha)
STATIC final inputs copied once from the laptop pipeline (VGGish D100 reference, X05/X06 tables, B3 json, parity json)
OUT    this build's output dir ($E4R_OUTDIR, set by run_build.py to out/.tmp_<stamp>_<job>)
"""
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("E4R_ROOT") or CODE.parent)
DATA = ROOT / "data"
CACHE = ROOT / "cache"
STATIC = ROOT / "static"
OUT = Path(os.environ.get("E4R_OUTDIR") or (ROOT / "out" / "_manual"))
EXPR4LIB = CODE / "expr4lib"          # pinned copy of expr4 modules used by stage_stats (score / eval / paired results)
E4 = "<EXPR4_ROOT>"
EXT = E4 + "/ext"
CONTROLLER_STATE = "<CTRL>/after10/state.json"   # read-only
CUTOFF = float(os.environ["E4R_CUTOFF_EPOCH"]) if os.environ.get("E4R_CUTOFF_EPOCH") else None
MODE = os.environ.get("E4R_MODE", "manual")
