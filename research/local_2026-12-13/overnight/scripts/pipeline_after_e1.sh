#!/bin/bash
# Wait for E1 (GPU) to finish, then E2 (GPU, MuQ-MuLan) + E3 (CPU), then analysis. Hard cap 4 h.
cd "$(dirname "$0")"
start=$(date +%s)
while powershell.exe -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*e1_rm_stress.py*' }) { exit 0 } else { exit 1 }"; do
  sleep 60; [ $(( $(date +%s) - start )) -gt 14400 ] && { echo "timeout waiting for E1"; exit 1; }
done
echo "E1 finished $(date +%H:%M)"; tail -2 ../results/e1_run.log
python e3_reward_correction.py > ../results/e3_run.log 2>&1 &
p3=$!
timeout 7200 python e2_muq_quality.py > ../results/e2_run.log 2>&1
echo "E2 exit $? $(date +%H:%M)"; tail -3 ../results/e2_run.log
wait $p3; echo "E3 exit $?"
python analyze.py > ../results/analyze_run.log 2>&1; echo "analyze exit $?"; tail -2 ../results/analyze_run.log
