DISPOSITION: REJECT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=FAIL
MANIFEST: e54c68d5b3a750af73e288ba836690accfa8cdbad3b40456141c9cd54c383cc9 (697 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review: P3E (Phase 3 Extension) at 111280d for wave 26j (12-minute review)

## BLOCKER (resume): almost all R0-R2 forks will refuse, so S4/S5/CK/TEST for R0-R2 cannot run
- `fork_run` refuses (NonRetryable) when the source u50 `state.pt` code record differs from `full_code_record()` anywhere except `ext/p3e.py` (default `allow_code_diff`). None of the 102 YAMLs overrides this.
- Two recorded trainer files changed after the teammate's chains were trained:
  - `ext/p3_train.py` changed at f23d84d (12/21 11:32 +0800, seed plumbing). The s42 chain was deployed at 05b6543 (01:23) and finished before A4, so its u50 record holds the old hash.
  - `ext/train_variant.py` (EXT_CODE) changed in 4af1a35, 8d6422b, 96ae938, a10f8ad, 3268442 and ea856fa (12:48-13:43).
- Effect: all 3 s42 R0-R2 forks fail for certain. The 6 s43/s44 forks fail too unless their S3 ran with the 12:48+ code. Then:
  - the S4 `after` edges never clear;
  - the S5 gate closes (no `have100`);
  - the s43/s44 entry gates close (`seed_gate`).
  Only R3 would train. The smoke chain cannot catch this because it runs entirely under the current code.
- Not corruption: the source stays read-only and the failure is fail-closed. P3E_IMPL risk 5 documents it as "intended; lead decides". But as deployed, the dependency chain cannot succeed.
- Diffs checked: both are semantically neutral for P3 configs.
  - p3_train.py: `seed` defaults to 42 and the KEYS addition changes nothing.
  - train_variant.py: everything is opt-in (`reference_term`, AR-V2 controllers, v1 DDPO backend). P3 configs use none of these, so the LR/c_ref/EMA/4x4/4-timestep path is unchanged.
- **Minimal amendment (either one clears the blocker):**
  - (a) In the 9 `P3E_FORK_R{0,1,2}_s{42,43,44}` YAMLs, set `allow_code_diff: [ext/p3e.py, ext/p3_train.py, ext/train_variant.py]`. Record the deviation in P3E_PREREG §13. `code_diff` is already written into P3E_FORK.json.
  - (b) First run a CPU check on the cluster that compares each source `checkpoints/round_050/state.pt["code_sha256"]` with `full_code_record()` at 111280d, then apply (a) to the forks that differ.
  - Do not widen the allow-list beyond these two files.

## Checks that PASS
1. **Teammate spec safety.**
   - Fork reads the source only: `rb` copies; the tmp dir is `<dst>.forking`, so `rmtree` touches only the destination; the full-tree manifest (size/mtime/sha256) is compared before and after; the existing-destination refusal is in place.
   - No P3_*/P3X_* YAML and no p3_*.py file changed in this commit.
   - `_resolve` = P3_OVERRIDES with only rounds 200, `prompt_order: repeat` and the extra save/val rounds. That keeps LR 4e-5, c_ref 1, EMA .99 (no warmup), 4x4, 4 timesteps. Scheduler is `constant`, so extending `rounds` does not change the LR.
2. **Gates.**
   - Entry gate: stop/have50/A1.6 evidence; consent; for s43/44, seed-42 R0-R2 at ckpt 100 with no stop. Matches prereg §5.
   - S5 gate: growth ≥ 0.10 or raw M3(100) > M3(50); joint; s43/44 also need the s42 S5 gate open. Matches prereg §5.
   - Consent fails closed: a missing file or missing key gives `consent_ok=False`. All 3 entry YAMLs set `require_consent: true` and point at `ext/P3E_CONSENT/consent.json`.
   - Gate path `root/ext/<item>/p3e_gate.json` matches the run_ext out dir. A missing record raises NonRetryable, which also fails closed.
3. **Correctness.**
   - Fork: sha256-verified copies; state.pt LoRA/EMA checked against lora_raw/ema.pt; payload digest (excluding the 4 migrated fields) checked before, after and on reload.
   - Resume uses train.py's strict fingerprint/code check plus the full restore (optimizer, scheduler, RNG, counters).
   - Cursor: `seq[(50*P) % 200]`, the first prompt of the cycled order.
   - R3 = `comps["z_ab"]`, the same calibration dict and key family as R1/R2.
   - Selection uses validation only (dCLAP ≥ −.01, dKL ≤ +.05, max (z_M3+z_AB)/2, ties go to the earlier round). Test is run once per arm. Stats only read finished records.
   - Matched math is correct: bias-corrected `lr·m̂/(√v̂+ε)`; interpolation only inside the common range; `inverse_updates` interpolates linearly; source folders are read with `torch.load` only.
4. **Controller fit.**
   - Every lane-0 item's `after_ended` contains P3X_TEST_R{0,1,2}_s44. 24 items have a superset, which is fine.
   - All dependencies exist; no cycles; gate items wait via `after_ended`.
   - Per-item max: lane 0 300 min, lane 1 120 min; min 10. Priorities 120/85.
   - The diff since 303b0ea matches the lead's description: run_ext keeps both handler sets, and `optional_code` applies only to train_variant.
5. **Safety.** No username, hostname or IP in the P3E files, the YAMLs or the consent record.

## NOTES (document only)
- Aggregate lane minutes are lane 0 7,506 and lane 1 3,135, i.e. 3× estimates. That is within the per-item bounds; if the bounds were meant per lane, re-check.
- The S5 gate is a plateau guard, not an evidence gate. Prereg §5 already says so.
- `m3_raw50` depends on raw weights having been validated at round 50 in the copied val tree. If not, only the drift clause applies.
- Cycled prompts are a confound for updates 51+. Already declared.
