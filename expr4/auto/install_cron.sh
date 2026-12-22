#!/bin/bash
# OPTIONAL persistent configuration (user crontab). Not run by deployment; run it only when the operator decides to.
# Adds two lines tagged "# expr4_auto" that call `expr4_auto.sh ensure`:
#   @reboot (after 120 s)   restart the loop after a login-node reboot
#   23,53 * * * *           restart it if it died (no-op while it runs: the lock is held)
# With --reboot-only only the @reboot line is added. Without --yes it prints the new crontab and changes nothing.
# A backup of the current crontab goes to <BASE>/state/crontab.backup.<UTC stamp>. Only lines carrying the tag are
# filtered; every other line (blank lines and comments included) is kept as is, and the installed crontab is compared
# in full with the intended text (on a difference the backup is restored).
# With these lines installed, `expr4_auto.sh stop` is undone within 30 min: use HOLD or DONE to pause / end.
#   install_cron.sh [--reboot-only] [--yes]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${E4AUTO_BASE:-$(cd "$HERE/../../.." && pwd)}"
TAG="# expr4_auto"
REBOOT_ONLY=0; YES=0
for a in "$@"; do
  case "$a" in --reboot-only) REBOOT_ONLY=1 ;; --yes) YES=1 ;; *) echo "unknown option $a"; exit 2 ;; esac
done
CMD="/bin/bash $HERE/expr4_auto.sh ensure >> $BASE/logs/cron.log 2>&1"
mkdir -p "$BASE/state" "$BASE/logs"
# the trailing "x" keeps trailing newlines through $( )
OLD="$(crontab -l 2>/dev/null; echo x)"; OLD="${OLD%x}"
KEEP="$(printf '%s' "$OLD" | grep -v -F "$TAG"; echo x)"; KEEP="${KEEP%x}"
LINES="@reboot sleep 120; $CMD $TAG"$'\n'
[ "$REBOOT_ONLY" = 1 ] || LINES="$LINES""23,53 * * * * $CMD $TAG"$'\n'
NEW="$KEEP$LINES"
echo "---- new crontab ----"; printf '%s' "$NEW"; echo "---------------------"
if [ "$YES" != 1 ]; then echo "dry run (add --yes to install)"; exit 0; fi
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
printf '%s' "$OLD" > "$BASE/state/crontab.backup.$STAMP"
printf '%s' "$NEW" | crontab -
AFTER="$(crontab -l 2>/dev/null; echo x)"; AFTER="${AFTER%x}"
if [ "$AFTER" != "$NEW" ]; then
  echo "installed crontab differs from the intended text: restoring the backup"
  if [ -n "$OLD" ]; then crontab "$BASE/state/crontab.backup.$STAMP"; else crontab -r; fi
  exit 1
fi
echo "installed; backup $BASE/state/crontab.backup.$STAMP; other lines unchanged ($(printf '%s' "$KEEP" | wc -l) lines)"
