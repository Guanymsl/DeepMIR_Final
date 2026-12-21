# patches/ — SUPERSEDED, do not apply

Written 2026-12-13 ~00:30 against TNFT 3a7abdf. At 02:14 Codex committed c015f9d ("Add
restart-safe temporal credit strength schedules"), which already provides `lambda_schedule`
as `{"mode": "step"|"linear", "knots": [[update, value], ...]}` on the zero-based update clock,
covers both the single-prompt and the R2 batch path, and allows a schedule-only fork from a
completed run. This patch uses the same config key with a different format (`{"kind": ...}`) and
does not apply to TNFT 9ad3b1f (`git apply --check` fails at train.py:442).

The only feature not in c015f9d is the data-dependent `dev_trigger`. On the ten paired budget-2560
seeds it fired at zero-based updates 259–301, so a static linear schedule
`{"mode": "linear", "knots": [[260, 1.0], [340, 0.0]]}` covers it without new code (knots chosen
in-sample, after seeing all ten seeds). `lambda_schedule.py` / `test_lambda_schedule.py` are kept as
the reference implementation of the E9 trigger (the tests reproduce E9 on the real logs);
`train_py_lambda_schedule.diff` is kept only as a record.

Note: the dev_trigger docstring in lambda_schedule.py writes the trigger as 1-based; the returned index (and every index in the report) is 0-based.
