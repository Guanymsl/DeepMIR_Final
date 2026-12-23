# Report pipeline: 26f–26j extension (CHANGE NOTES, 2026-12-21)

**Result: PASS (isolated re-test after the independent-review fixes).** The test build Slurm job is **2043** (`e4rtest`).
- RECEIPT `status: success`; `stage_errors` is `[]`, `waves26.errors` is `[]`, there are no scrub hits, and the build took 24.6 s.
- All 16 existing tables (csv and md) and all 12 figures are **byte-identical** to live LATEST `20261221T125103Z` (job 2042).
- `b3_ddpo/`: 9 of 14 files are identical. The 5 PDFs differ only in `/CreationDate`, which is known and pre-existing.
- Nothing is installed. The live pipeline, cron and controller files were not touched.

Earlier test: job 2041 on 1e675f2, also success and identical against job 2039. The review
(`INDEPENDENT_REVIEW_REPORT_26FJ.md`) returned ADOPT WITH FIXES. The fixes are listed in the next section.

- Candidate (live paths, exactly what was tested): `tmp/report_registry_26fj/candidate/`. The same files are on the
  cluster in `<SHARED>/report_registry_test_26fj/code/`.
- Repo copy (redacted): branch `codex/report-26fj`, commits `1e675f2`, then `7a29480` (the review fixes), in worktree
  `C:\Users\User\Desktop\台大電機\大四上\深度學習於音樂分析及生成\expr4_report26fj`. It is not pushed.
- Unchanged live snapshot used as the base: `tmp/report_registry_26fj/live_snapshot/`.

## Review fixes (7a29480)

- **B1: no cause label.**
  - `cause_label_26f` is replaced by `rule26f_conditions`. It reports:
    - the ΔM3 of (single − base), with "(CI includes 0)" when it does, and of (approx − LOO);
    - sign agreement for M3, CLAP, FAD and KL;
    - the collapse direction (both ΔM3 < 0);
    - single vs Base ΔM3 and whether it reaches the COLLAPSE class (< −1.0);
    - the GQ of the single-add arm vs Base, the RSF control vs Base, and single vs control;
    - the literal text "no cause label (prereg rule is necessary, not sufficient)".
  - The RECEIPT key `rsf_cause_labels` becomes `rsf_rule26f_conditions`. The REPORT_ASSETS line becomes "26f naming-rule conditions:".
  - The table note now says that the rule only restricts naming and that the table never assigns a cause.
  - Current s42 values: all four factors agree on the ΔM3 sign in the collapse direction, and none reaches the COLLAPSE class.
    pooled disagrees on CLAP and FAD; c_ref 1e-3 disagrees on KL and its single − base CI includes 0.
- **B2: REG T3 and the G1 HOLD "GQ differs" check** now compare binary strict GQ (PASS vs not PASS), as
  `phase2_quality_gate.reg_replication_decision` does. NONINF vs FAIL no longer counts as differing. Checked by a unit test.
- **N1: GQ vs the RSF control.** `stage_stats.run` applies the same `gq()` margins to contrasts flagged `gq_vs_ctrl`:
  - rsf_vs_ctrl;
  - the Rubric single factor − RSF base rows (r32a64g, ema09 EMA, ema09 raw);
  - not k40s3 − RSF base, which compares different samplers.

  This adds the column `GQ_vs_Ctrl` in rsf_single_factor and fills the GQ cell of those rubric_port rows. Existing families
  are unchanged. Current s42: pooled PASS, c_ref NONINF, LR FAIL, 39 ts FAIL, matching the reviewer's hand computation.
- **N3: `card_check` column** at the end of every new table. It reads `ok`, or `CARD MISMATCH: a (card) & b (card)` when a
  computed contrast pairs arms whose STATUS cards differ, or is empty while nothing is computed. Checked by a unit test;
  every row in job 2043 is `ok` or empty.
- **N4–N6:**
  - w26j `same_sign_k_of_n` also prints `+a/−b`.
  - The REPORT_ASSETS pending line notes the 2 Base 40/3 EVD items.
  - The XM DDPO prediction is worded as "DDPO half of the … prediction; see the NFT rows".
- **N9:** the install and rollback steps below are wrapped in `HOLD`.
- **Not done:**
  - N7 (skip spectra requests for 40-step arms): optional, it only removes log noise.
  - N8: these remain summary tables, not the complete prereg report (no curves, no validation-M3 trajectories).

## Files changed (candidate vs live)

| file | change | sha256 (first 16 hex) |
|---|---|---|
| code/registry.py | `add(steps=None)`. New groups rsf, xm, ar2, reg, rub_port and base_rub4030 (176 arms; the earlier 111 are unchanged and in the same order). New mappings `RSF_LOO`, `XM_FORMAL`, `AR2_*`, `REG_PAIRS`, `RUB_GATE`. `WATCH_IDS` adds the smokes, the REG checkpoint diagnostic, the Rubric gate and the 26j Part B gates. `NEW_GROUPS_25` keeps the 25o–25r set. | 5c397debb453ddfc |
| code/stage_stats.py | `load_arm_steps` is the pinned `load_arm` with steps as a parameter. It is used only for `steps != 50`; the 50-step path is unchanged. `define_contrasts_26fj` is isolated and adds the families rsf_vs_ctrl, rsf_approx_minus_loo, xm_vs_formal, ar2_pairs, reg_pairs and rub_pairs through the same `contrast()`/`gq()`; gq() also for the vs-control contrasts flagged `gq_vs_ctrl` (review N1). | a0bd93d04a3639a7 |
| code/stage_waves26.py | **new**: the six tables (each ends with `card_check`) and the REPORT_ASSETS section | 8379ed11244dff70 |
| code/stage_sync.py | Also mirrors `run/evd_raw/*`, `evd/*` and both set_metrics.json files. | ce92af6cc5dc8830 |
| code/fingerprint.py | Also fingerprints those files and `RUBRIC_GATE.json`. | f7271e1cf2850c22 |
| code/build_report.py | Runs `stage_waves26` isolated after the 25o–25r stage. Adds the "newer-wave arms not loaded" line and the RECEIPT `waves26` summary. The `n_new` line is unchanged (it uses NEW_GROUPS_25). | 9d29298bced40641 |
| code/run_build.py | Adds `RECEIPT.waves26`. | 257e905c391dbfb8 |
| code/expr4lib/analysis/rubric_gate.py | **new**: pinned copy, byte-identical to expr4 `ext/rubric_gate.py` at b39e0fa. Used for LoRA drift D=(α/r)·sqrt(Σ‖BA‖²_F). | f9b98bdc4029b64c |
| code/expr4lib/analysis/p2x_ar2_gate.py | **new**: pinned copy, byte-identical to `ext/analysis/p2x_ar2_gate.py` at b9fea82 (includes amendment A1). | 557f5930bd897122 |
| README.md | Adds the section "Newer-wave extension". | – |

driver.sh, driver.py, job.sh, paths.py, the freeze/retry/block logic, the GQ thresholds and the bootstrap counts are
unchanged. The repo commit leaves out `code/expr4lib/`, following the same convention as the existing pins.

## New tables (`tables/<name>.csv` + `.md`)

- **rsf_single_factor** (18 rows). Columns:
  - Identity: factor, seed, key, arm_id, card, rounds, state.
  - Δ vs same-card Base: vsBase_{dM3,dCLAP,dKL,dFAD}_95CI, abs_FAD, abs_M3, GQ_vs_Base.
  - Δ vs control P2_RSF_base: control_key, vsCtrl_{dM3,dCLAP,dKL,dFAD}_95CI.
  - Drift: LoRA_D_final, LoRA_D_by_ckpt, refdev_last.
  - (approx − LOO), s42 only: LOO_key, approxMinusLOO_{dM3,dCLAP,dKL,dFAD}_95CI.
  - GQ_vs_Ctrl (after the vsCtrl CIs), sign_agree_{M3,CLAP,KL,FAD}, rule26f_conditions, card_check.
- **xm_cross_matched** (6 rows). Columns:
  - Identity: method, regularization, seed, key, arm_id, card, rounds, state.
  - vsBase_* ×4, abs_FAD, abs_M3, GQ_vs_Base.
  - Formal comparator: formal_key, formal_arm_id, formal_state, formal_vsBase_dM3_95CI, formal_GQ.
  - XMminusFormal_* ×4, LoRA_D_final, refdev_last, formal_refdev_last, prediction_check_26fB, card_check.
- **ar2** (19 rows). Columns:
  - Identity: role, seed, key, arm_id, controller, card, rounds, state.
  - vsBase_* ×4, abs_FAD, abs_M3, GQ_vs_Base, vsC1_{dM3,dFAD}_95CI, vsPI_{dM3,dFAD}_95CI.
  - Pinned gate statistics: c_min, c_max, frac_c_on_hi, max_abs_dlogc, late_sign_changes_r101_200,
    late_cmax_over_cmin_r101_200, max_drift_over_delta_r51_200, PI_control_max_drift_over_delta.
  - G1_c_stability, G2_drift_tracking, G3_valM3_minus_c1(mean, n), G1_G2_G3, rep_gate, LoRA_D_final, refdev_last,
    card_check.
- **reg_shape** (20 rows: 13 arm rows + 7 pair rows). Columns:
  - Identity: row_type, pair, role, seed, key, arm_id, card, rounds, state.
  - d{M3,CLAP,KL,FAD}_95CI, abs_FAD, abs_M3, set_FAD, GQ_vs_Base, D_refdev_mean_r181_200, LoRA_D_final.
  - T1_absdFAD_gt_4.4, T2_absdM3bar_gt_0.80, T3_GQ_differs (binary PASS vs not PASS), T4_Dratio_outside_0.5_2,
    G1_HOLD_check, rep_gate, card_check.
- **rubric_port** (41 rows). Columns:
  - Identity: role, seed, key, arm_id, weights (EMA/raw), sampler, card, rounds, state, comparison.
  - d{M3,CLAP,KL,FAD}_95CI, abs_FAD, abs_M3, GQ (also on the 'vs control' rows), LoRA_D_by_ckpt, refdev_last, card_check.
  - The note quotes RUBRIC_GATE.json verbatim once it exists.
- **w26j_replication** (152 rows, long format). Columns: track, arm, comparison, metric, s42, s43, s44,
  seeds_with_result, mean_of_seed_deltas, same_sign_k_of_n (k/n (sign of mean); +a/−b), GQ_s42/s43/s44, card_check.

REPORT_ASSETS.md gets a section "## Newer waves (26f–26j …)" before "Missing / pending arms". It also gets the line
"N newer-wave arms (26f-26j) not loaded yet".

Pending or absent arms appear as `NOT_STARTED`, `RUNNING` or `NOT_STARTED (gate not_started)` rows. Contrasts with a
missing side show `PENDING: …`. In jobs 2041 and 2043, 7 new arms were loaded (RSF base/pooled/lr3e4/cref1e3/ts39 s42 and AR2
pirl/piemadb s42) and 56 were pending; no new arm crashed the build.

## Test builds and identity check

Both test builds used the scratch root `<SHARED>/report_registry_test_26fj/`, which has its own code, static, out, cache, state, logs and data:
- data/ and cache/ were seeded once, as read-only copies of the live mirror; data/ was copied inside job 2041.
- `E4R_ROOT` pointed at the scratch root; `sbatch -J e4rtest -p gpu --nodelist=<GPU_NODE> -c 2 --mem=8G -t 00:40:00 --nice=100`, with no `--gres`.
- Python 3.12.3, numpy 2.3.5, matplotlib 3.10.8.

**Job 2043 (code = 7a29480 + live paths):**
- Status success in 24.6 s; n_arms_loaded 110, which is the live 103 plus the 7 new arms; LoRA drift 23 checkpoints, all cached, 0 errors.
- RECEIPT compared with live job 2042: `gq_counts_phase2` `{FAIL 50, NONINF 8, PASS 4}`, `key_numbers_vs_base`,
  `parity`, `new_waves`, `b3_ddpo` and gq/id of all 103 common loaded arms are equal. The only new key is `waves26`.
- Identity: 16/16 existing tables are byte-identical (csv and md), 12/12 figures are byte-identical, and the b3_ddpo
  json/csv/md/png files are identical. The 5 b3 PDFs differ only in `/CreationDate` (3 bytes); the two live builds also differ there.
- REPORT_ASSETS.md: the only existing line that changes is header line 3 (timestamp, job id, arm count 103 → 110). The rest
  is the appended 26f–26j section and one pending-count line.
- Output: `tmp/report_registry_26fj/localtest/test2043_vs_live.txt`. Fetched outputs: `localtest/test2043/` and `localtest/live_now2/`.

**Job 2041 (1e675f2):** status success, and identical against job 2039 in the same way (`test2041_vs_live.txt`).

**Local dry runs:** all FAD draws recomputed without the cache gave csv tables identical to live.

**Pending arms:** they appear as `NOT_STARTED`, `RUNNING` or `NOT_STARTED (gate not_started)` rows, and contrasts with a missing side
show `PENDING: …`. 7 new arms were loaded (RSF base/pooled/lr3e4/cref1e3/ts39 s42, AR2 pirl/piemadb s42) and 56 were pending.

The scratch root is left in place for review (about 190 MB). Remove it afterwards with `rm -rf <SHARED>/report_registry_test_26fj`.

## Interpretive choices for the reviewer

1. **26f naming rule.** No cause label is assigned (review B1). `rule26f_conditions` lists the rule's conditions per
   metric, with the collapse direction and the GQ of both the single-add arm and the control.
2. **XM formal comparators.** NFT uses nft_1686 (s42) and nft_s43/s44. DDPO uses ddpo_r04 (s42) and ddpo_b04_s43/s44.
3. **40-step Rubric arms.** GQ is taken against the same-sampler Base 40/3 item. The k40s3 arm also gets a
   difference-in-differences against RSF base / Base 50.
4. **REG T1–T4** are shown as descriptive values and flags, plus the G1 HOLD check. T3/G1 use binary strict GQ, as the gate does. They are not a verdict.
   **AR2 G1–G3** come from the pinned gate script. G2 stays "pending" until `P2X_AR2_ctl_pi_d12_s42` exists.
5. **26j Part B ids.** P2X_AR2/REG rep gates and REG s43/s44 are taken from PHASE2X_W26J_PREREG and the
   `codex/w26j-partb-wip` / `codex/w26k-deploy` YAMLs. They are not deployed yet and show as pending.
6. **Out of scope:** Phase 3 / P3E items, including P3D_EVD_s42 from 26k.

Verified: the identity check above (jobs 2041 and 2043); local dry runs; py_compile; unit checks of `card_check` and of
the binary GQ comparison; a hostname/username/IP scan of the repo copy (clean); the redaction function reproduces the
2026-12-20 repo copy byte for byte; the independent review of 1e675f2 (ADOPT WITH FIXES; its fixes are applied in 7a29480).

Not verified: arms that do not exist yet (XM, REG, RUB, AR2 controls, s43/s44). Their code paths were exercised only as
pending rows, so their numeric rows will appear for the first time after install. The fix commit 7a29480 itself has not been
reviewed independently.

## Install steps (for the lead, after review)

```bash
R=<SHARED>/expr4_report_auto; T=<SHARED>/report_registry_test_26fj; STAMP=$(date -u +%Y%m%dT%H%M%SZ)
touch "$R/HOLD"                       # 0. pause the driver (documented pause; not a cron change)
squeue -u "$USER" -n e4report -h      #    must print nothing; if a build is running, wait for it to finish, then re-check
cp -a "$R/code" "$R/code.bak.$STAMP"  # 1. back up the live code dir
mkdir -p "$R/code/expr4lib/analysis"
for f in build_report.py fingerprint.py registry.py run_build.py stage_stats.py stage_sync.py stage_waves26.py \
         expr4lib/analysis/rubric_gate.py expr4lib/analysis/p2x_ar2_gate.py; do
  cp -p "$T/code/$f" "$R/code/$f"     # 2. copy exactly the tested files (LF, live paths)
done
cp -p "$T/README.md" "$R/README.md"   #    optional (docs only)
(cd "$R/code" && sha256sum build_report.py fingerprint.py registry.py run_build.py stage_stats.py stage_sync.py \
   stage_waves26.py expr4lib/analysis/rubric_gate.py expr4lib/analysis/p2x_ar2_gate.py | cut -c1-16)
grep -c $'\r' "$R"/code/*.py "$R"/code/expr4lib/analysis/*.py | grep -v ':0$'   # 3. must print nothing
rm "$R/HOLD"                          # 4. resume only after the sha table above matches
```

Expected shas (first 16 hex), in that order: 9d29298bced40641, f7271e1cf2850c22, 5c397debb453ddfc,
257e905c391dbfb8, a0bd93d04a3639a7, ce92af6cc5dc8830, 8379ed11244dff70, f9b98bdc4029b64c, 557f5930bd897122.

After install:
- Do not touch cron, driver.sh or job.sh.
- The code sha and EVAL_FILES change the fingerprint, so after `rm HOLD` the next cron tick submits one normal rebuild by
  itself. Do not submit one by hand. That build creates `cache/lora_disp_26fj.json` and computes spectra for the new
  arms (about 40 s; 40-step arms are requested and skipped, review N7).

Rollback, also wrapped in HOLD:

```bash
touch "$R/HOLD"; squeue -u "$USER" -n e4report -h   # wait until empty
rm -rf "$R/code" && mv "$R/code.bak.$STAMP" "$R/code"
rm "$R/HOLD"
```

If the candidate is installed from local `candidate/` instead of `$T/code/`, it is the same files: strip CRs if they
were copied via Windows.

# XM card correction (2026-12-23)

- Files: `code/registry.py`, `code/stage_stats.py`, `code/stage_waves26.py`, and README. Three versions went live on the same day:
  1. 07:57Z: own first fix, installed before Amendments 1 and 1b were checked. It replaced the raw difference by a DiD
     against the second GPU's Base. Used in the 08:01Z build only. Its DiD values equal the later ones, because the 5070 Ti
     Base results agree across nodes.
  2. 08:10Z: the version of commit d36b1cc (own-node Base; XM - formal both raw and as a DiD). Independent review: ADOPT,
     with three medium defects in labels to fix before any XM - formal number is published.
  3. 08:24Z (current): those defects fixed. Second independent review: ADOPT; its text remarks were then applied (labels and
     notes only; `stats.json` byte-identical before and after them).
- What version 3 adds: family `xm_sensitivity` (2 contrasts), 6 columns in `xm_cross_matched`, 8 DiD rows in `w26j_replication`
  (its count of comparisons goes from 23 to 25 because raw and DiD count separately), the bounds and the A5 rule in the notes.
- Reason: the pipeline labelled the XM arms RTX 5090 and gave only a cross-card difference. Amendments 1 and 1b, written
  before any XM record, require more.
- Isolated test builds against live builds: version 2 (job 2472 against 20261223T072115Z): `vs_base` and `xm_vs_formal`
  numbers identical, new family `xm_vs_formal_did` (6). Version 3 (job 2477 against 20261223T081115Z): one difference in
  `stats.json`, the new family; all 34 old columns of `xm_cross_matched` identical.
- Fault found in testing, never live: the first test of version 3 (job 2475) lacked an import, so every 26f-26j contrast
  fell back to "pending" while the build ended "success".
- Shas (first 16), live since 08:24Z: registry ce7f733885e9de93, stage_stats 46ebc6572d6fff46, stage_waves26 d83b3535ff3a7093.
- Backups: `code.bak.20261223T075713Z` (before any change), `code.bak.20261223T081047Z` (version 1),
  `code.bak.20261223T082416Z` (version 2). Rollback: as above, with the chosen backup.
