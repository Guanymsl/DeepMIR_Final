#!/bin/bash
# Cron entry point of the automated report build (see README.md). Light checks only on the login node;
# the build itself runs as the CPU-only Slurm job "e4report" (job.sh). Usage: bash driver.sh [--force]
ROOT=<SHARED>/expr4_report_auto
export PATH=/usr/local/bin:/usr/bin:/bin
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec 9>"/tmp/e4report_driver.$(id -u).lock"
if ! /usr/bin/flock -n 9; then
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] another driver instance holds the lock; exit"
  exit 0
fi
/usr/bin/timeout 300 /usr/bin/python3 -B "$ROOT/code/driver.py" "$@"
