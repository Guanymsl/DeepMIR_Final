#!/usr/bin/env bash
# Progress check: driver alive?, per-set status, last log lines, markers. Prints no example ids.
CE=$HOME/claude_eval
pid=$(cat "$CE/results/driver.pid" 2>/dev/null)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "driver: RUNNING"; else echo "driver: not running"; fi
ls "$CE/results" | grep -E "ALL_DONE|FAILED|BLOCKED" || true
python3 -c "import json;s=json.load(open('$CE/results/STATUS.json'));print('updated',s.get('updated'));[print(' ',k,':',v) for k,v in s['sets'].items()]" 2>/dev/null
tail -n 4 "$CE/logs/extract.log" 2>/dev/null; tail -n 2 "$CE/logs/audiobox.log" 2>/dev/null; tail -n 3 "$CE/logs/driver.log" 2>/dev/null
df -h "$HOME" | tail -1 | awk '{print "disk free:",$4}'; du -sh "$CE/results" 2>/dev/null
