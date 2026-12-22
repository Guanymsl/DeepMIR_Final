#!/bin/bash
# Remove expr4_auto: drop the "# expr4_auto" crontab lines (backup first; the remaining crontab is compared in full,
# blank lines and comments kept), mark DONE so nothing restarts the loop, stop it (the loop cancels its own job on exit),
# wait for its lock, then cancel any own XM job still recorded (id re-read from out/INDEX.json after the stop; scancel
# filters --name=e4auto-xm --user=$USER AND the id, so no other job can match).
# Outputs (<BASE>/out, logs, state) are kept; delete them by hand if wanted.
#   uninstall.sh [--yes]        (without --yes: show what would change)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${E4AUTO_BASE:-$(cd "$HERE/../../.." && pwd)}"
TAG="# expr4_auto"
export USER="${USER:-$(id -un)}"
OLD="$(crontab -l 2>/dev/null; echo x)"; OLD="${OLD%x}"
KEEP="$(printf '%s' "$OLD" | grep -v -F "$TAG"; echo x)"; KEEP="${KEEP%x}"
job_id() { /usr/bin/python3 -c "import json,sys
t=(json.load(open(sys.argv[1])).get('tasks') or {}).get('xm_score') or {}
print((t.get('job') or {}).get('id', ''))" "$BASE/out/INDEX.json" 2>/dev/null || true; }
JID="$(job_id)"
echo "crontab lines to remove:"; printf '%s' "$OLD" | grep -F "$TAG" || echo "  (none)"
echo "own XM job to cancel: ${JID:-(none)} (re-read after the loop has stopped)"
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
# wait (up to 300 s) until the loop has released its lock, so a job it submitted in its last step is seen below
HELD=1
for _ in $(seq 1 150); do
  /usr/bin/python3 -B "$HERE/runner.py" probe-lock any; [ $? -ne 1 ] && { HELD=0; break; }; sleep 2
done
[ "$HELD" = 1 ] && echo "warning: the loop still holds the lock after 300 s (stop it on its host)"
JID="$(job_id)"
if [ -n "$JID" ]; then
  if scancel --name=e4auto-xm --user="$USER" "$JID"; then echo "cancelled own XM job $JID (if it was still queued)"
  else echo "scancel of own XM job $JID failed; check: squeue -u \$USER -n e4auto-xm"; fi
fi
echo "DONE file written; the loop exits after its current step"
