#!/bin/bash
# Remove expr4_auto: drop the "# expr4_auto" crontab lines (backup first; other lines checked unchanged), stop the loop,
# and mark DONE so nothing restarts it. Outputs (<BASE>/out, logs, state) are kept; delete them by hand if wanted.
#   uninstall.sh [--yes]        (without --yes: show what would change)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${E4AUTO_BASE:-$(cd "$HERE/../../.." && pwd)}"
TAG="# expr4_auto"
OLD="$(crontab -l 2>/dev/null || true)"
KEEP="$(printf '%s\n' "$OLD" | grep -v -F "$TAG" | sed '/^$/d' || true)"
echo "crontab lines to remove:"; printf '%s\n' "$OLD" | grep -F "$TAG" || echo "  (none)"
if [ "${1:-}" != "--yes" ]; then echo "dry run (add --yes)"; exit 0; fi
if printf '%s\n' "$OLD" | grep -q -F "$TAG"; then
  STAMP=$(date -u +%Y%m%dT%H%M%SZ)
  mkdir -p "$BASE/state"
  printf '%s\n' "$OLD" > "$BASE/state/crontab.backup.$STAMP"
  if [ -n "$KEEP" ]; then printf '%s\n' "$KEEP" | crontab -; else crontab -r; fi
  AFTER="$(crontab -l 2>/dev/null | sed '/^$/d' || true)"
  if [ "$AFTER" != "$KEEP" ]; then
    echo "unexpected crontab content: restoring the backup"; crontab "$BASE/state/crontab.backup.$STAMP"; exit 1
  fi
  echo "crontab lines removed (backup $BASE/state/crontab.backup.$STAMP)"
fi
touch "$BASE/DONE"
bash "$HERE/expr4_auto.sh" stop
echo "DONE file written; the loop exits after its current step"
