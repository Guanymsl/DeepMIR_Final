#!/bin/bash
cd "$(dirname "$0")/.."
until grep -q "all done" logs/screen1.pool.log 2>/dev/null; do sleep 15; done
python synth/run_pool.py synth/screen2.json 5 cache/synth_v1
