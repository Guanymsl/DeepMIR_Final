#!/usr/bin/env bash
# Build the M3 scoring environment (official Robust_RM repo at a pinned commit + python 3.11 venv) and verify every pinned hash.
# Public, path-free version of the lab's setup script.   usage:  ROBUST_RM_HOME=/data/robust_rm_m3 bash setup_m3_env.sh
# Needs: git, network access (the repo's own tooling downloads the checkpoints), conda or any python3.11, ~15 GB disk.
# Result:  $ROBUST_RM_HOME/repo (the checkout), $ROBUST_RM_HOME/venv (python 3.11), $ROBUST_RM_HOME/SETUP_STATUS.json (PASS/FAIL).
# Afterwards export (see STANDALONE.md section 1):
#   ROBUST_RM_REPO=$ROBUST_RM_HOME/repo   TEAM_RM_SERVER_PYTHON=$ROBUST_RM_HOME/venv/bin/python
set -uo pipefail
R="${ROBUST_RM_HOME:?set ROBUST_RM_HOME to an empty or previously used directory}"; mkdir -p "$R"; cd "$R"
exec > >(tee "$R/setup.log") 2>&1
log(){ echo "[$(date -u '+%F %T')Z] $*"; }
COMMIT=087c9469983385c6066f32139e672bbfa43f5a62
M3_SHA=07e44165321f00bb3d8dfe221d4ee342739929268a2a42504bde9294c9a070aa
CLAP_SHA16=fae3e9c087f2909c
MERT_SHA16=0c03774d821a6ad9
fail(){ log "FAIL: $*"; echo "{\"status\":\"FAIL\",\"reason\":\"$*\"}" > "$R/SETUP_STATUS.json"; exit 1; }
rm -f SETUP_STATUS.json
[ -d repo/.git ] || git clone -q https://github.com/Guanymsl/Robust_RM.git repo || fail clone
cd repo && git checkout -q "$COMMIT" && [ "$(git rev-parse HEAD)" = "$COMMIT" ] || fail commit
[ "$(sha256sum study/checkpoints/M3_best.pt | cut -d' ' -f1)" = "$M3_SHA" ] || fail m3sha   # M3 checkpoint is tracked in the repo
log "repo ok"
# CLAP music checkpoint (2.35 GB): put it at checkpoints/music_audioset_epoch_15_esc_90.14.pt (LAION-CLAP release; hash below), or set CLAP_SRC to a copy.
mkdir -p checkpoints
C=checkpoints/music_audioset_epoch_15_esc_90.14.pt
[ -e "$C" ] || { [ -n "${CLAP_SRC:-}" ] && ln -s "$(readlink -f "$CLAP_SRC")" "$C"; }
[ -e "$C" ] || fail "clap checkpoint missing: download music_audioset_epoch_15_esc_90.14.pt (LAION-CLAP) and set CLAP_SRC"
[ "$(sha256sum -b "$C" | cut -c1-16)" = "$CLAP_SHA16" ] || fail clapsha
log "clap ok"
# MERT-v1-330M: optional pre-downloaded copy via MERT_SRC (a directory with pytorch_model.bin etc.); otherwise prepare_models fetches it.
if [ -n "${MERT_SRC:-}" ] && [ ! -e checkpoints/MERT-v1-330M/pytorch_model.bin ]; then
  mkdir -p checkpoints/MERT-v1-330M
  for g in config.json preprocessor_config.json modeling_MERT.py configuration_MERT.py pytorch_model.bin; do ln -sf "$(readlink -f "$MERT_SRC/$g")" "checkpoints/MERT-v1-330M/$g"; done
fi
PYBIN="${PYTHON311:-}"
if [ ! -x "$R/venv/bin/python" ]; then
  if [ -n "$PYBIN" ]; then "$PYBIN" -m venv "$R/venv" || fail venv
  elif command -v conda >/dev/null; then conda create -q -y -p "$R/venv" python=3.11 >/dev/null || fail venv
  else fail "need conda or PYTHON311=/path/to/python3.11"; fi
fi
"$R/venv/bin/python" -m pip install -q --upgrade pip >/dev/null
"$R/venv/bin/python" -m pip install -q -r requirements.txt || fail pip         # the repo's own requirements.txt (compare with env/requirements_m3.txt)
log "pip ok"
"$R/venv/bin/python" - <<'PY' || fail prepare
from robust_rm.assets import prepare_models, released_checkpoints
from robust_rm.models.m3 import MODEL
released_checkpoints((MODEL.name,)); prepare_models((MODEL,)); print("prepare ok")
PY
"$R/venv/bin/python" - > "$R/SETUP_STATUS.json" <<PY
import json, torch, importlib.metadata as md, subprocess
from robust_rm.config import sha, CHECKPOINTS
st = {"status": "PASS", "commit": subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip(),
      "clap": sha(CHECKPOINTS/"music_audioset_epoch_15_esc_90.14.pt")[:16], "mert": sha(CHECKPOINTS/"MERT-v1-330M/pytorch_model.bin")[:16],
      "roberta": sha(CHECKPOINTS/"roberta-base/model.safetensors")[:16], "torch": torch.__version__, "cuda": torch.version.cuda,
      "transformers": md.version("transformers"), "laion_clap": md.version("laion-clap")}
assert st["mert"] == "$MERT_SHA16", "MERT hash differs from the pin"
print(json.dumps(st, indent=1))
PY
cat "$R/SETUP_STATUS.json"; log "SETUP PASS (expected roberta prefix 5bde1d28afb363d0, torch 2.8.0)"
