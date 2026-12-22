#!/bin/bash
# Remove expr4_auto: drop the "# expr4_auto" crontab lines (backup first; the remaining crontab is compared in full,
# blank lines and comments kept), mark DONE so nothing restarts the loop, stop it, and cancel our own in-flight XM job
# (id from out/INDEX.json; scancel filters --name=e4auto-xm --user=$USER AND the id, so no other job can match).
# Outputs (<BASE>/out, logs, state) are kept; delete them by hand if wanted.
#   uninstall.sh [--yes]        (without --yes: show what would change)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${E4AUTO_BASE:-$(cd "$HERE/../../.." && pwd)}"
TAG="# expr4_auto"
export USER="${USER:-$(id -un)}"
OLD="$(crontab -l 2>/dev/null; echo x)"; OLD="${OLD%x}"
KEEP="$(printf '%s' "$OLD" | grep -v -F "$TAG"; echo x)"; KEEP="${KEEP%x}"
JID="$(/usr/bin/python3 -c "import json,sys
t=(json.load(open(sys.argv[1])).get('tasks') or {}).get('xm_score') or {}
print((t.get('job') or {}).get('id', ''))" "$BASE/out/INDEX.json" 2>/dev/null || true)"
echo "crontab lines to remove:"; printf '%s' "$OLD" | grep -F "$TAG" || echo "  (none)"
echo "own XM job to cancel: ${JID:-(none)}"
if [ "${1:-}" != "--yes" ]; then echo "dry run (add --yes)"; exit 0; fi
if printf '%s' "$OLD" | grep -q -F "$TAG"; then
  STAMP=$(date -u +%Y%m%dT%H%M%SZ)
  mkdir -p "$BASE/state"
  printf '%s' "$OLD" > "$BASE/state/crontab.backup.$STAMP"
  if [ -n "$KEEP" ]; then printf '%s' "$KEEP" | crontab -; else crontab -r; fi
  AFTER="$(crontab -l 2>/dev/null; echo x)"; AFTER="${AFTER%x}"
  if [ "$AFTER" != "$KEEP" ]; then
    echo "unexpected crontab content: restoring the backup"; crontab "$BASE/state/crontab.backup.$STAMP"; exit 1
  fi
  echo "crontab lines removed (backup $BASE/state/crontab.backup.$STAMP)"
fi
touch "$BASE/DONE"
bash "$HERE/expr4_auto.sh" stop
if [ -n "$JID" ]; then
  if scancel --name=e4auto-xm --user="$USER" "$JID"; then echo "cancelled own XM job $JID (if it was still queued)"
  else echo "scancel of own XM job $JID failed; check: squeue -u \$USER -n e4auto-xm"; fi
fi
echo "DONE file written; the loop exits after its current step"
