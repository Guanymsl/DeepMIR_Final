DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS dataset=PASS safety=PASS resume=PASS
SCOPE: wave 26j Part B code (1b9243a..099637c, d818472..425cefc)
REVIEWER: Claude-independent
AUTHOR: Claude

# Independent review: wave 26j Part B (AR2 / REG mechanical replication gates)

Reviewed at worktree `expr4_x_reg`, branch `codex/w26j-partb-wip`, HEAD 425cefc. I did not write this code.

## Verdict

**No blockers.** Both gate modes implement their preregistered rules. Every threshold, strictness, window and band
matches the prereg text. The gates read the files that the s42 runs actually write: I checked this read-only on the
real records. No path releases replicates against the rules, except one rare controller/STATUS disagreement (N2).
Every crash or refusal path ends FAIL, so no replicate starts. Deployed items are not affected.

There are six non-blocking findings below (N1–N6). They concern record fidelity in rare edge cases and residual
risks shared with the already-deployed `lr_replication` pattern. None changes a replication outcome in a realistic
run.

## Evidence

- **Tests (lab CPU, scratch copy of the worktree):**
  - `test_w26j_rep_gates.py`: 107 passed, rc 0.
  - `test_reg_match.py`: 21 passed.
  - `test_adaptive_reference_v2.py`: 43 passed. This includes `test_gate_amendment_a1`.
  - `test_phase2_w25r_gates.py`: 76 passed. This shows the lr / v1 modes are unchanged.
- **Real s42 records, read-only structure check:** done on `/shared/users/bachelor1/expr4/ext/*`. No metric value was
  read or printed. The controller was not touched.
  - `Q.ar2_input()` accepts `P2X_AR2_pirl_d12_s42`, `P2X_AR2_piemadb_d12_s42` and `P2_WS2_strong_s42_u200`. For each:
    - STATUS PASS, full run, card 5070 Ti.
    - `run/training_log.csv` and `run/val_m3.csv` are registered in `outputs`, and their sha256 match.
    - STATUS `result.overrides` equals the YAML.
    - 200 log rows, rounds 1..200.
    - `reference_deviation` and `reference_coefficient_used` have no empty cells.
    - 20 unique round-200 val rows.
    - One shared `formal_train_fingerprint`.
  - `P2X_AR2_ctl_pi_d12_s42` and the five REG arms have not run yet.
  - For REG, the same `train_variant` layout was checked on existing 200-round DDPO and NFT runs (`P2_LR_ddpo_lr4e5_s42`,
    `P2_DDPO_lr3e4`, `P2_LR_nft_lr6e4_weak_s42`):
    - `training_log.csv` is in STATUS `outputs`.
    - `reference_deviation` is present and > 0 in all 20 rows of rounds 181–200.
  - The REG gates' D100 inputs use the same `signed_eval` path as the deployed `lr_replication` gates, one of which
    reached a scientific decision (`ddpo_lr4e5`).
- **Diffs:**
  - Deployed 26j bundle `expr4_phase3_w26j_v1` vs this worktree: the only code difference is
    `ext/phase2_quality_gate.py`, plus new and moved YAMLs, tests and docs.
  - Every file in `CODE_FILES`, `ext/train_variant.py`, `ext/reg_match.py`, `ext/adaptive_ref_v2.py` and
    `ext/analysis/p2x_ar2_gate.py` is byte-identical to the 26j bundle.
  - Versus the 26i bundle, where the REG s42 arms run, only `ext/run_ext.py` differs: P3E handler registrations,
    nothing else.

## 1. Rules against the prereg, line by line

### AR2 (PHASE2X_AR2_PREREG §5 + 修正 A1)

**The reviewed script is called, not reimplemented.**
- `run_ar2_replication` (phase2_quality_gate.py:747–792) loads `ext/analysis/p2x_ar2_gate.py` by file and calls
  `G.gate(arm, pi_control, c1_control, delta, lo, hi, step_max)`.
- PASS = G1 ∧ G2 ∧ G3, cross-checked against the script's own `deploy_s43_s44` (line 767).

**Parameters.**
- `delta` 0.0012, `lo` 0.1, `hi` 10, `step_max` 0.25 are read from the arm YAML `overrides.adaptive_reference`
  (line 711).
- `check_run_identity` ties those values to the run's STATUS overrides. These are equal on the real records.
- The values match §3.

**A1 is implemented in the script, which I confirm as reviewer of the s43/s44 batch.**
- G2 uses the trailing 10-round box mean of the logged `reference_deviation`, this round included, divided by δ.
  Its maximum is taken over rounds 51–200 (`dr[50:200]`). The arm must be ≤ 5 and strictly < the same-card PI control,
  both computed with the same δ.
- G1's upper rail is c ≥ 0.999·hi.

**G1–G3 match §5.**
- G1:
  - 200 rows;
  - c within [lo, hi];
  - rail fraction ≤ 0.05;
  - max |Δlog c| ≤ step_max;
  - at most 15 sign changes in rounds 101–200 (`c[100:200]`);
  - max/min ratio ≤ 4 in that window.
- G3: mean round-200 val M3 of arm minus c=1, paired by `sample_id`, complete pairing required, ≥ −0.05.

**Wiring is constants, and the YAML must restate it.**
- arm ∈ {pirl, piemadb}, PI control `P2X_AR2_ctl_pi_d12_s42`, c1 control `P2_WS2_strong_s42_u200`, card 5070.
- The key set is exact (`check_ar2_keys`).
- Each gate releases only its own arm's `_s43` / `_s44`, as §5 says ("該臂").

### REG (PHASE2X_REG_PREREG §7; arms per §3)

**Pairs.**
- DDPO: X = (b) `ddpo_mse`, N = (a) `ddpo_kl`, (c) = `ddpo_wmse`.
- NFT: X = (e) `nft_wmse`, N = (d) `nft_mse`, with no G1.
- Both are hard-coded in `REG_PAIRS` and checked against the YAML in `reg_roles`.

**G1 HOLD causes, all four from §7 and nothing else** (lines 864–882):
1. (c) is not PASS (a terminal FAIL).
2. |FAD(c) − FAD(a)| > 4.4.
3. |M̄3(c) − M̄3(a)| > 0.80.
4. GQ(c) ≠ GQ(a), both versus `X01_cfg_1v7`.

All inequalities are strict, on absolute differences. So "HOLD unless (c) PASS ∧ |ΔFAD| ≤ 4.4 ∧ |ΔM̄3| ≤ 0.80 ∧ equal
GQ" holds. A difference of exactly 4.4 or 0.80 is **not** a HOLD; the tests cover the exact binary boundary.

**G2 T1–T4 on X vs N.**
- T1: |ΔFAD| > 4.4.
- T2: |ΔM̄3| > 0.80.
- T3: GQ(X) ≠ GQ(N).
- T4: D(X)/D(N) < 1/2 or > 2, i.e. outside the closed band [1/2, 2] (line 895).
- Direction: X over N, as written in the prereg.
- accepted = (not HOLD) ∧ (any of T1–T4) (line 896). Under HOLD the T values are recorded but not applied.

**D(X) definition.**
- The mean of `run/training_log.csv` `reference_deviation` over rounds 181..200. Each round must appear exactly once.
- The file sha must equal the STATUS output (lines 819–848).
- For DDPO, every form logs the exact KL (`reg_match.py:282`, `ddpo.py:109`). For NFT, both arms log the unweighted
  forward-noised MSE (`reg_match.py:331`). These are the quantities §7 names.

**FAD, M̄3 and GQ** are the lr_replication values: set_metrics FAD, the mean of 100 per-clip M3, and
`quality(strict=True)` with `independent_gain`, `default_rng(42)`, 4000 draws, and FAD recomputed on the first 1000.
These are §7 definitions taken from W25R §1.

**Other rules.**
- G2 needs X and N PASS: the controller `after` enforces this.
- (c) is read through `after_ended`, and its terminal FAIL is recorded as HOLD, as W26J Part B says.
- (c) has no replicate YAML (tested).

## 2. Data paths

- **AR2:** reads `ext/<ID>/run/training_log.csv` and `run/val_m3.csv`. These are the files `train_variant._outputs`
  registers. Verified on the three existing real inputs (see Evidence).
- **REG:**
  - Reads `ext/<ID>/run/evd/{per_clip.csv, set_metrics.json, _features.npz}` through the unchanged `signed_eval`.
  - Reads `ext/<ID>/run/training_log.csv` for D.
  - Uses Base `X01_cfg_1v7` and the same `reference_features_sha256` as the deployed LR gates.
  - Columns: `round`, `reference_deviation`, `model`, `cfg_scale`, `steps`, `k`, `prompt_id`, `clap`, `kl_passt`, `m3`.
  - The gate's `runs:` block restates each arm's overrides byte for byte. The nested `reference_term` dicts compare
    equal after JSON round-trip.

## 3. Failure modes

| Case | Behaviour | Replicates |
|---|---|---|
| Input missing, partial, tampered (sha), wrong card, wrong overrides, different formal lock, mock/limited | `ValueError` → STATUS FAIL, no decision JSON | never start |
| (c) ended FAIL (incl. SIGTERM/timeout, where run_ext writes FAIL) | HOLD recorded (`outcome: HOLD`, `equivalence_selection`), NOT_QUALIFIED | never start |
| (c) killed so hard that STATUS stays `RUNNING` | raise, no record (N1) | never start |
| (c) ledger FAIL but STATUS PASS | treated as PASS (N2) | may start |
| NaN / empty `reference_deviation` in 181–200 (AR2: anywhere) | raise, no record | never start |
| D(N) = 0 | raise, no record (N3) | never start |
| X or N arm FAIL | gate never runs (controller "no accepted PASS"); gate and replicates wait (N5) | never start |
| Gate re-run | `collect` is never idempotent; deterministic (rng 42, sha-checked inputs) → same decision; old STATUS archived; controller never relaunches a recorded item | unchanged |
| Decision JSON | AR2_GATE.json / D100_GATE.json carry every input sha, parameter, threshold, point value, CI, D series (20 values + log sha), condition and verdict | — |

## 4. Replicates

**REG s43/s44 (8 files).**
- Compared to their s42 sources, they differ only in:
  - the header comment;
  - `id` and `question`;
  - `overrides.seed`;
  - `controller.priority`;
  - the gate prepended to `controller.after`.
- Checked by `diff` and by the textual test.

**AR2 s43/s44 (4 files).**
- Byte-identical to the 26j bundle's `ext/gated/` files except the header comment, `priority` (150 → 216–219) and the
  gate prepended to `after`.
- Checked by direct `diff`, and the test rebuilds the gated sha256.
- `ws2_shared_clap: true` is kept.

**The seed reaches the training config.**
- `train_variant.apply_overrides` (lines 443–447) sets `train.ext.seed = s`, which salts the rollout, timestep and noise
  seeds. It also sets `lora.init_seed = s`.
- `reg_match.COMPATIBLE` allows `seed` together with `reference_term`.
- The test plans every replicate and asserts: `tx.seed == s`, `init_seed == s`, the resolved train section equal to s42
  apart from the seed, the same expected counts, and the same `optional_code`.

## 5. Edits to existing tests

- **`test_reg_match.py`:** one assertion now excludes exactly the 10 Part B ids, through a `fullmatch` regex. Every
  other check is unchanged. A stray `P2X_REG_*` id, e.g. a (c) replicate, still fails.
- **`test_adaptive_reference_v2.py`:**
  - `_yamls()` drops only the two `P2X_AR2_rep_gate_*` collect files.
  - The count stays 11: 7 + 4 moved files.
  - The priority map adds the 4 moved files (216–219).
- No old assertion is weakened.

## 6. Effect on the deployed plan

- **Per-type code sha.**
  - The `collect` code sha256 is `CODE_FILES + ext/collect.py`. `phase2_quality_gate.py` is not in that list, so the
    code sha of every `collect` gate is unchanged.
  - Only `rubric_pilot_gate` lists `phase2_quality_gate.py` (`P2X_RUB_full_gate`, WAITING).
- **Pinned bundles.**
  - Every deployed item runs from its own pinned reviewed bundle. `run_job.reviewed_run` verifies the manifest, and
    p24 never edits existing items, reviews or bundles.
  - So the WAITING items keep their own code: `P2_LR_rep_gate_*_r2` (26e bundle), `P2_Q4_*_s45_gate` and
    `P2X_RUB_full_gate` (26i bundle).
  - The original `P2_LR_rep_gate_*` items are already FAIL, not waiting.
- **How run_ext treats a changed code sha.**
  - A PASS item takes the idempotent path only if both the resolved-config sha and the code sha match; otherwise the
    handler reruns.
  - `collect` never takes the idempotent path.
  - A not-yet-run item has no previous STATUS to compare.
  - The controller never relaunches a recorded item.
  - So nothing breaks: no item is refused on resume, and no PASSed item reruns.
- **lr / v1 records** are written exactly as before: `record.update` runs only in `reg_replication`, and
  `test_phase2_w25r_gates` passes 76/76.

**Controller constraints are met.**
- `minutes` ≥ 10 for every item.
- Lane 0: gates 10 min, replicates 120–126 min (≤ 600).
- Lane 1: gates 10 min with 24 GB, replicates 77 min with 40 GB (≤ 1200 min and ≤ 50 GB).
- Every lane-0 item reaches the P3X s44 `after_ended` barrier through `after`:
  - gate → s42 arm → `P2X_REG_smoke`;
  - replicate → `P2X_REG_smoke`.
- Each new id is ≤ 44 characters (≤ 48 with the controller's 4-character prefix) and is no prefix of, nor prefixed by,
  any existing id or ORDER prefix.
- The 26k candidate `EXPECTED_P26K.json` derives all 16 Part B items, with priorities 204–219 equal to the YAMLs and
  nothing skipped.

## Findings (none blocking)

**N1 (minor, record only): phase2_quality_gate.py:808–813 (`reg_roles`).**
- **Scenario:** (c)'s controller chain ends FAIL, but its STATUS was never finalised, for example after a node loss, a
  SIGKILL, or an orphaned child after the launcher timeout, leaving the state `RUNNING`.
- **What happens:** `after_ended` releases the gate, and `reg_roles` raises "no terminal PASS/FAIL record". The gate ends
  FAIL with no D100_GATE.json.
- **Impact:** the outcome is still correct, since no DDPO replication follows. But the HOLD is not recorded, which
  contradicts W26J "a FAILed (c) is judged HOLD rather than blocking the gate".
- **Minimal fix (optional):** the controller only starts the gate after (c)'s chain ended. So treat every non-PASS
  state as the HOLD case: keep `state` in `equivalence_selection` and set `used = None`. Alternatively, document this
  sub-case.

**N2 (minor, residual risk shared with `lr_roles`): phase2_quality_gate.py:808–816.**
- **Scenario:** the gate trusts (c)'s STATUS, not the controller verdict. If the ledger says FAIL while STATUS says
  PASS, the gate evaluates G1 on (c)'s EVD and could release, although §7 says HOLD on a controller non-PASS. This can
  happen if:
  - the launcher times out or exits non-zero after run_ext wrote PASS; or
  - the controller reports "STATUS not rewritten by this job".
- **Likelihood:** low. The (c) budget is 126 min against an estimate of about 42.
- **Fix:** the gate cannot see the controller ledger. Either document this, or have the operator compare ledger and
  STATUS for `P2X_REG_ddpo_wmse_s42` before the DDPO gate runs.

**N3 (minor): phase2_quality_gate.py:884.**
- **Scenario:** D(N) = 0 raises. By §7's own definition, D(N) = 0 with D(X) > 0 is outside the band (ratio +∞), so it
  should trigger T4.
- **Likelihood:** practically impossible. Real 200-round DDPO and NFT logs are > 0 in all of rounds 181–200.
- **Fix (optional):** treat `d_n == 0 < d_x` as T4 triggered, and `d_x == d_n == 0` as not triggered.

**N4 (minor, record only): phase2_quality_gate.py:907 and 884.**
- **Scenario:** D is computed (and can raise) before the decision. A G1 HOLD is therefore lost if X's or N's
  `reference_deviation` is non-finite in rounds 181–200.
- **Fix (optional):** evaluate and record G1 first, and mark T4 as not evaluable under HOLD.

**N5 (info): §7 "停止：arm … FAIL → 其配對不複驗並記錄".**
- If X or N FAILs, the gate never runs. The only record is the controller wait reason, and the gate and its replicates
  stay waiting indefinitely; they never end FAIL.
- This is the same as the deployed LR pattern and harmless: waiting items are not eligible and block no lane.
- Mention it in the wave report.

**N6 (info).**
- A reviewed `(c)_r2` deployed after the DDPO gate has run cannot overturn a HOLD, because a recorded gate is never
  relaunched; that would need a gate `_r2`. This is consistent with W25R/W26E practice.
- Cosmetic: `run_mechanical` line 505 logs the G2 triggers even under HOLD. The JSON `outcome: HOLD` is authoritative.

**Out of scope (for the 26k deployer).**
- The 26k candidate bundle `expr4_phase3_w26k_v1` equals this branch's Part B, except for Part C edits to
  `ext/run_ext.py`, `ext/gen.py` and `ext/docs/INTERFACE_EXT.md`. Its `phase2_quality_gate.py` is identical.
- `run_ext.py` and `gen.py` are in `CODE_FILES`. Those edits therefore change the code_sha256 of the Part B training
  replicates compared to 425cefc and to s42. They look additive (a `p3:` model-spec branch and `optional_code` for
  gen_eval with p3 models), but they belong to Part C's own review.
