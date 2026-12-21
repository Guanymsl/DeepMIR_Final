"""Reuse installed GCCA/ACE-Step dependencies without modifying either project."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GCCA = Path(os.environ.get("GCCA_ROOT", ROOT.parent / "gcca_experiment")).resolve()
os.environ["GCCA_ROOT"] = str(GCCA)
sys.path.insert(0, str(GCCA / "src"))


def json_write(path, obj):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
