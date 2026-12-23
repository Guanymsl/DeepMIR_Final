# W29 pilot prereg, amendment 2: exploratory seeds 43 and 44 (wave 32)

Written 2026-12-23, after the seed 42 results were read and before any seed 43 / 44 training of these pilots has run.
The project owner approved it on 2026-12-23. It is committed and pushed before the first wave-32 job starts.
The deployed bundle holds an earlier copy of this file, from before the independent review. This version adds the review's
wording rules (displacement, fired stop rules, gates without statistics, reruns); the runs and the thresholds are the same.

## 1. What this is, and what it is not

- `W29_PILOT_PREREG.md` §5.6 opens seeds 43 / 44 only if the seed 42 gate PASSes. **Both seed 42 gates FAILed**, so the
  original items `W29_*_s43` / `W29_*_s44` ended without any GPU work. They stay as they are.
- This amendment runs the same two methods on seeds 43 and 44 anyway. That is a **deviation from the preregistration,
  decided after seeing seed 42**. For FOA it also overrides a stop rule that fired at seed 42 (centroid overshoot).
- Every result is therefore **exploratory** (「探索性結果」) and descriptive only. Amendment 1 A1 still holds: a pilot whose seed 42 gate FAILed is
  **never** reported as "replicated", whatever seeds 43 / 44 show. The seed 42 verdicts do not change.
- Purpose: to see whether the seed 42 pattern (less darkening, with a loss in Audiobox CU) is specific to one seed.

Seed 42, for reference (X − control unless noted; one-sided 95 % bounds, lower / upper):

| | Pilot A (LAG) | Pilot B (FOA) |
|---|---|---|
| ΔM3 vs Base (control: +0.607) | +0.371 [0.315, 0.428] | +0.291 [0.228, 0.360] |
| darkening removed, 1 − slope_X / slope_C | 0.88 [0.78, 0.99] | 1.91 [1.72, 2.17] |
| centroid / Base centroid | 0.98 | 1.12 (stop rule: > 1.10) |
| ΔFAD | −0.73 [−1.12, −0.28] | −1.22 [−1.77, −0.66] |
| ΔKL-PaSST | −0.038 [−0.100, +0.020] | −0.019 [−0.092, **+0.051**] |
| ΔCU | −0.070 [**−0.132**, −0.021] | −0.077 [**−0.151**, −0.013] |
| H_disp supported (prereg §5.4) | no | **yes**: LUFS excess +0.513 (lower +0.026), fade5 excess +0.045 (lower +0.013) |
| gate FAILed on | CU | CU, KL-PaSST, centroid overshoot |

## 2. Runs (19 items, ids `W32_*`)

- **Per seed:** Base anchor (BASEF), control (CTL), FOA, LAG, three D100 evaluations and two gates = 9 items.
- **One more item:** `W32_EV_BASE_ws3`, the D100 evaluation of Base on ws3.
- **Unchanged from the preregistered seed 43 / 44 items:** recipe, 200 updates, all pilot hyperparameters, checkpoint
  r200, D100 prompts, k = 0 / 1, metrics, gate criteria, bootstrap seeds and all code. `tests/test_w32_supplement.py`
  checks this item by item.
- **Changed:** ids; no requirement on the seed 42 gates; card; Slurm memory request on ws3 (12 GB instead of 40 GB for
  trainings; measured peak ≤ 6.7 GB); job order (each item waits only for its own inputs).

| seed | card | control, methods and anchor | Base evaluation |
|---|---|---|---|
| 43 | ws2 (RTX 5070 Ti) | all on ws2 | `W29_EV_BASE` (ws2, already PASS) |
| 44 | ws3 (RTX 5070 Ti) | all on ws3 | `W32_EV_BASE_ws3` |

Every comparison is within one seed and one card. Seeds sit on different machines of the same card model, so differences
between seeds mix seed and machine.

## 3. Reading rules (fixed now)

For each pilot X and each seed, `w29_gate.json` is reported in full: gate PASS / FAIL with its reasons, all bounds, flags
with their direction (Amendment 1 A3). Then, per pilot:

- **R1 "less darkening in all three seeds"**: in seeds 43 **and** 44, the darkening removed is ≥ 0.30 with its lower bound
  > 0, and the control darkens (slope_C < 0). Seed 42 already meets this for both pilots.
- **R2 "still learns the reward in all three seeds"**: ΔM3 vs Base ≥ 0.2 in seeds 43 **and** 44.
- **R3 "FAD below the control in all three seeds"**: the ΔFAD point estimate is < 0 in seeds 43 **and** 44. The bounds are
  reported per seed.
- **R4 cost**: the number of seeds (of 3) in which each NONINF check (FAD, KL-PaSST, CU, PC) or stop rule fails.
- **R5 displacement**: the number of seeds (of 3) in which H_disp is supported. In every such seed where the primary
  criterion holds, the pilot is reported as "spectral improvement by displacement" (prereg §5.4, Amendment 1), with the
  quantity that moved. FOA already is at seed 42.
- **A gate without statistics** (a training stopped or a run failed): R1–R3 count as not met for that seed, and the reason
  is given.

Allowed wording:
- R1 and R2 both met: "in an exploratory three-seed check, X reduced the darkening while M3 still rose", always together
  with R4 and R5. If in any seed a NONINF check failed, a stop rule fired or H_disp is supported, the sentence must name
  it. For FOA it must name the seed 42 overshoot (1.91 of the darkening removed, centroid 1.12 × Base).
- R1 or R2 not met: "the seed 42 effect of X was not consistent across seeds", with the seeds that failed.
- **Not allowed**, whatever the numbers: "replicated", "solves", "no quality loss" (seed 42 already failed CU), any claim
  about perceived quality, and any claim that one pilot is better than the other (no such test is planned).

Any mean over the three seeds is descriptive: no p-value, no interval from three seeds.

## 4. Fixed limits

- Both pilots and both seeds are reported, including failures. No result decides which one is shown.
- No further seeds, arms, hyperparameters, updates, checkpoints or metrics are added after reading these results. No
  test100 evaluation. D100 is the development set, so these are development-set results.
- A run that diverges or triggers a method stop rule (`W29_STOP.json`) is a result: it stays and is not rerun. A run lost
  to infrastructure (node, memory guard, file system) may be rerun **once**, with the same settings on the same card. Evaluations and gates that ended
  FAIL only because of that loss belong to the same single rerun.
- **Diversity flag:** at seed 42 MuQ-MuLan was not available at run time, so both gates used the preregistered fallback
  (VGGish frame means). The same code decides again here. The source is reported per seed, and diversity values from
  different sources are not compared.
- The shuffled-reward control (`ext/docs/SHUFFLE_CONTROL_PREREG.md`) is separate. Its results had not been read when this
  file was written.

## 5. Cost

Measured at seed 42: BASEF 22 min, each training 40–41 min, each evaluation 7 min, each gate about 1 min. That is about
2.9 GPU-hours per seed and 5.9 in total. Peak memory 10.9 GB GPU (of 16 GB) and ≤ 7.4 GB RAM per job.
The 5090 schedule, ws4 and all existing items stay as they are.
