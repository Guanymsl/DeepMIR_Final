#!/bin/bash
# OPTIONAL persistent configuration (user crontab). Not run by deployment; run it only when the operator decides to.
# Adds two lines tagged "# expr4_auto" that call `expr4_auto.sh ensure`:
#   @reboot (after 120 s)   restart the loop after a login-node reboot
#   23,53 * * * *           restart it if it died (no-op while it runs: the lock is held)
# With --reboot-only only the @reboot line is added. Without --yes it prints the new crontab and changes nothing.
# A backup of the current crontab goes to <BASE>/state/crontab.backup.<UTC stamp>; every pre-existing line is kept
# byte-identical (checked after writing; on a difference the backup is restored).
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
OLD="$(crontab -l 2>/dev/null || true)"
KEEP="$(printf '%s\n' "$OLD" | grep -v -F "$TAG" | sed '/^$/d' || true)"
NEW="$KEEP"$'\n'"@reboot sleep 120; $CMD $TAG"
[ "$REBOOT_ONLY" = 1 ] || NEW="$NEW"$'\n'"23,53 * * * * $CMD $TAG"
NEW="$(printf '%s\n' "$NEW" | sed '/^$/d')"
echo "---- new crontab ----"; printf '%s\n' "$NEW"; echo "---------------------"
if [ "$YES" != 1 ]; then echo "dry run (add --yes to install)"; exit 0; fi
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
printf '%s\n' "$OLD" > "$BASE/state/crontab.backup.$STAMP"
printf '%s\n' "$NEW" | crontab -
AFTER="$(crontab -l 2>/dev/null | grep -v -F "$TAG" | sed '/^$/d' || true)"
if [ "$AFTER" != "$KEEP" ]; then
  echo "pre-existing lines changed: restoring the backup"; crontab "$BASE/state/crontab.backup.$STAMP"; exit 1
fi
echo "installed; backup $BASE/state/crontab.backup.$STAMP; pre-existing lines unchanged ($(printf '%s\n' "$KEEP" | grep -c . ) lines)"
