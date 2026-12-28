# Test run for the GitHub sync, 2026-12-13 12:27 (Python 3.11.9, numpy 2.2.6)

## A. Published tree as committed (scratch copy; sibling TemporalDiffusionNFT checkout linked for the knots check)
- phase2/patches/test_reward_time_weights.py: exit 0 | ALL PASSED (7)
- phase2/patches/check_lambda_schedule_knots.py: exit 0 | ALL PASSED
- phase2/runner/test_runner.py: exit 0 |   GPU deferral + lock take/release
- overnight/patches/run_tests.py (superseded patch): exit 0 | ALL PASSED 0

## B. Local layout (needs local-only inputs listed in PRIVATE_MANIFEST.json)
- phase2/patches/test_position_shape.py: exit 0 | ALL PASSED (9/9)
- phase2/patches/test_drift_trigger_monitor.py: exit 0 | ALL PASSED
- phase2/scripts/r1_offset_invariance.py: exit 0 | ALL PASSED
- phase2/scripts/r1_offset_batch_credit.py: exit 0 | ALL PASSED
- reward_time_weights.diff vs TNFT HEAD 0273bc3: git apply --check --cached OK
- credit_position_shape.diff vs TNFT HEAD: git apply --check --cached OK
