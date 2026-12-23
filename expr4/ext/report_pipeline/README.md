# expr4_report_auto — automated D100 report-asset build (cluster side)

This is the laptop pipeline `tmp/expr4_report_20261221/` (build_report.py + stage_*.py) moved onto the cluster so that
the report tables, figures and `REPORT_ASSETS.md` keep rebuilding as GPU arms finish, with the laptop off.
It reads `<EXPR4_ROOT>/ext/<item>/` and the controller's `after10/state.json` **read-only**; it never
touches the controller, its plan/state, or any job other than its own `e4report` jobs. No credentials are stored here.

## How it runs

* cron (login node) runs `driver.sh` at minutes 1,11,21,31,41,51. The driver does light checks only:
  `HOLD`/`DONE` file, or a UTC date after 2026-12-31 -> exit; an `e4report` job already PENDING/RUNNING -> exit;
  input fingerprint (`code/fingerprint.py`) equal to the last full successful build -> exit; otherwise it submits
  **one** CPU-only Slurm job (`job.sh`: `-p gpu --nodelist=<GPU_NODE> -c 2 --mem=8G -t 00:40:00 --nice=100
  -J e4report`, no `--gres`).
* Fingerprint = hash of (registry items' STATUS states + size/mtime of the evaluation files of PASS items;
  all PASS/FAIL records of the controller state; sha of `code/**/*.py` and `static/`). Training logs of RUNNING arms
  are not part of it, so partial learning curves refresh only when something else changes.
* Bounded retries: 2 failures for the same fingerprint -> `BLOCKED_<fp>` file, that fingerprint is not retried;
  6 consecutive failures -> `BLOCKED_GLOBAL` (driver stops until the file is removed). A job that dies without a
  receipt (time limit / OOM / scancel) is recorded as a failure by the next driver tick.
* The job (`code/run_build.py`, python = `<SHARED>/gcca/.venv/bin/python`, fallback
  `miniforge3/envs/fw_csi`) mirrors the small per-arm files into `data/`, computes spectra for new arms inline,
  FAD bootstrap draws for new arms (cached in `cache/fad/`), stats, tables, figures, and writes everything to
  `out/.tmp_<stamp>_<job>/`, then renames it atomically to `out/<stamp>/` (or `out/<stamp>_failed/`).
  A build takes ~2–3 min.

## Where to look

| what | path |
|---|---|
| newest successful build | `out/LATEST` (symlink) or `cat out/LATEST.txt` |
| report text / tables / figures | `out/LATEST/REPORT_ASSETS.md`, `out/LATEST/tables/*.csv|md`, `out/LATEST/figures/*.png` |
| build receipt | `out/<stamp>/RECEIPT.json` — status, mode, fingerprints, start/end, job id, error + traceback tail, arms loaded (with controller Slurm ids), pending arms, GQ counts, figure errors |
| stats / build log of a build | `out/<stamp>/cache/stats.json`, `out/<stamp>/cache/build_log.txt` |
| new-wave tables (25o / 25p / 25r) | `out/LATEST/tables/{matched_lr, matched_lr_cross_method, backbone_v1_vs_15, rubric_loo}.csv|md`, `out/LATEST/figures/i_matched_lr.png`, section "New waves" of `REPORT_ASSETS.md` |
| DDPO B3 (25q) | `out/LATEST/b3_ddpo/` (`ddpo_vs_nft_b3_table.csv|md`, `ddpo_vs_nft_b3_summary.json`, `fig_b3_*.png|pdf`, `STAGE_SUMMARY.json`) |
| ledger of all builds | `state/builds.jsonl` (one line per build) |
| driver log | `logs/driver.log`; Slurm logs `logs/e4report-<jobid>.out` |

## Report-data freeze (2026-12-21 18:00 Taiwan = 2026-12-21T10:00Z)

The first driver tick at or after 10:00Z (normally 10:01Z) submits a **freeze build** regardless of the fingerprint.
In that build any PASS item whose evaluation files (`per_clip.csv` / `_features.npz`) were written after 10:00Z is
treated as pending (`AFTER_FREEZE_CUTOFF`, listed in `RECEIPT.json: cutoff_excluded`). When it succeeds the build is
copied to **`out/FREEZE_20261221_1800TW/`**; its `RECEIPT.json` has `freeze: true`, the cutoff, `frozen_at_utc` and
`arms_loaded` (every included arm with its controller Slurm job id). The freeze directory is never overwritten.
Up to 3 freeze attempts; then `BLOCKED_FREEZE`. Normal builds continue afterwards (they include later arms) and only
move `out/LATEST`. If an `e4report` job happens to be running at 10:00Z, the freeze build follows on the next tick.
`HOLD` also stops the freeze build — remove `HOLD` before 10:00Z if you paused.

## Common operations

```bash
R=<SHARED>/expr4_report_auto
touch $R/HOLD            # pause (driver exits immediately; a running job finishes normally)
rm $R/HOLD               # resume
touch $R/DONE            # stop for good
bash $R/driver.sh --force    # build now even if the fingerprint is unchanged (still one job at a time)
tail -n 20 $R/logs/driver.log; tail -n 3 $R/state/builds.jsonl
rm $R/BLOCKED_GLOBAL     # after fixing the cause of repeated failures
```

### Add an arm

Edit `code/registry.py` (same `add(key, ext_id, ...)` format as the laptop version; the group decides which tables
it lands in; new contrasts go in `code/stage_stats.py: define_contrasts`), strip CRs if edited on Windows
(`sed -i 's/\r$//' code/registry.py`), and wait for the next tick — the code hash is part of the fingerprint, so the
change itself triggers a rebuild. `RECEIPT.json: fingerprint_detail.controller_pass_p2_not_in_registry` lists
controller-PASS `P2_*` items that the registry does not use (most are smokes / B3 / helper items by design).

### Remove the cron line

```bash
crontab -l | grep -v 'expr4_report_auto/driver.sh' | crontab -
crontab -l    # the three pre-existing entries must be unchanged; backup in crontab.backup.<stamp>
```

## New-wave extension (2026-12-20, waves 25o / 25p / 25q / 25r)

Added after the deployment above; driver.sh, driver.py, job.sh, the freeze / retry / block logic, the GQ thresholds and
the bootstrap counts are unchanged. Previous code: `code.bak.20261220T112419Z/`.

* `code/registry.py`: new groups `matched_lr` (25o s42 cells + 25r s43/s44 replications), `base_v1` (`P2_V1_base_evd`),
  `v1_nft` (25p/25r v1 NFT formal / c=1, s42-s44), `rubric_loo` (25r leave-one-out). `NEW_GROUPS` arms are **not**
  added to `master_vs_base` / `absolute_metrics` (and not to the earlier GQ counts in REPORT_ASSETS /
  `RECEIPT.gq_counts_phase2`), so all earlier tables stay byte-identical; they appear only in the new tables.
  v1 arms carry `base="v1base"`: their Δ / GQ are against v1's own Base EVD, never against the 1.5 Base. `WATCH_IDS`
  (B3 items + 25r gate items) are part of the fingerprint, so a finished B3 item or gate decision triggers a rebuild.
* `code/stage_stats.py`: vs_base uses the arm's `base` if set; new descriptive families `matched_lr_xmethod`,
  `backbone` (v1 Base − 1.5 Base and per-arm DiD), `rubric_loo` (LOO − approx). A new-wave arm whose prompt set differs
  from the D100 lock is marked `INVALID (... not pairable)` instead of failing the build (earlier arms still fail hard).
* `code/stage_newwaves.py`: tables `matched_lr` (method × regularization × LR incl. the existing cells of
  PHASE2_W25O_PREREG, Δ M3/CLAP/FAD/KL/centroid with CI, GQ, drift = last finite `reference_deviation`, grad norm =
  median `grad_norm` of the last 20 logged rounds, replication gate), `matched_lr_cross_method`, `backbone_v1_vs_15`,
  `rubric_loo` (class COLLAPSE / DEGRADED / NONINF / PASS per PHASE2_W25R_RUB_LOO_PREREG §3) and figure
  `i_matched_lr.png`. Gate decisions are read read-only from `ext/<gate>/D100_GATE.json` (PASS / NOT_QUALIFIED; a
  gate that failed its input checks shows `FAIL (no decision ...)`); 25r s43/s44 items show `NOT_STARTED (gate ...)`
  or `GATED (gate NOT_QUALIFIED; never starts)`. v1 pairing: v1 EVD per_clip uses the same 100 D100 prompt ids, k=0,
  CFG 1, 50 steps and VGGish (100, 10, 128) (same evaluator, PHASE2_V1_IMPL.md), so the prompt-paired bootstrap is
  used; the table note states the pairing check result of each build (if a v1 arm were not pairable, its rows would
  show unpaired descriptive means only).
* `code/stage_b3ddpo.py` + `code/expr4lib/analysis/p2_ddpo_b3.py` (byte-identical to expr4 `ext/analysis/p2_ddpo_b3.py`
  at commit 5e320d7, incl. review condition C1; sha256 23eadd66...): runs the analysis on a per-build symlink view of
  the B3 items (freeze mode: only json files written at or before the cutoff), output in `out/<stamp>/b3_ddpo/`, summary
  (verdict, failed_items, missing_items) in REPORT_ASSETS and `RECEIPT.b3_ddpo`. DESCRIPTIVE; diagnostic card
  RTX 5070 Ti. Until the DDPO B3 items finish the verdict is `PENDING`.
* Isolation: the new-wave tables, the B3 stage and the new REPORT_ASSETS section run inside a try/except in
  `build_report.py`; a failure is listed in `RECEIPT.stage_errors` (and `RECEIPT.b3_ddpo.status = STAGE_FAILED ...`)
  and the build still succeeds with all earlier tables. RECEIPT also has `new_waves` (tables, figures, gates,
  v1_pairing, rubric_loo_class, gq_counts_new_waves).
* Tests (isolated copy, `E4R_ROOT=expr4_report_auto_test_nw`, Slurm job 1757; logs in
  `logs/deploy_tests_20261220_newwaves/`): normal build (all 24 earlier table files identical to production build
  1758 except `ar_controller_summary`, which differs only in the partial row of the still-running
  `P2_AR_WS2_pi_d12_s44`), freeze build with a past cutoff (5 items excluded, freeze copy written, new tables present),
  and an isolation build with a deliberately broken `stage_newwaves.run` and broken B3 analysis (build success,
  `stage_errors` recorded, B3 `STAGE_FAILED`, earlier tables unchanged). The copy was deleted afterwards.

## Newer-wave extension (2026-12-21, waves 26f / 26g / 26i / 26j)

Additive like the 25o–25r extension: driver.sh, driver.py, job.sh, the freeze / retry / block logic, GQ thresholds and
bootstrap counts are unchanged, and every earlier table and figure is unchanged for the earlier arms.

* `code/registry.py`: new groups `rsf` (26f A Rubric single factors, s42–s44), `xm` (26f B cross-matched
  regularization, s42–s44), `ar2` (26g AR2 arms s42 + gated s43/s44, four new controls), `reg` (26i matched-shape
  regularization, s42 + gated s43/s44), `rub_port` (26i Rubric port + 26j replicates) and `base_rub4030` (40-step
  shift-3 Base EVDs). They are added to `NEW_GROUPS` (so not in master_vs_base / absolute_metrics / earlier GQ counts);
  `NEW_GROUPS_25` keeps the 25o–25r set for the earlier REPORT_ASSETS count line. Optional `steps=40` (40-step EVDs) and
  `run/evd_raw` arms (raw weights of EMA items). `WATCH_IDS` += smokes, the REG checkpoint diagnostic, the Rubric pilot
  gate and the 26j Part B gates.
* `code/stage_stats.py`: `load_arm_steps` (= pinned `load_arm` with the steps filter as a parameter; used only for
  `steps != 50` arms), `define_contrasts_26fj` (isolated: an error only leaves the new families empty) with families
  `rsf_vs_ctrl`, `rsf_approx_minus_loo`, `xm_vs_formal`, `xm_vs_formal_did`, `xm_sensitivity`, `ar2_pairs`, `reg_pairs`, `rub_pairs`; same `contrast` / `gq`.
* `code/stage_waves26.py`: tables `rsf_single_factor`, `xm_cross_matched`, `ar2`, `reg_shape`, `rubric_port`,
  `w26j_replication` (.csv/.md) and the REPORT_ASSETS section "Newer waves (26f–26j)". LoRA drift via the pinned
  `code/expr4lib/analysis/rubric_gate.py` (expr4 `ext/rubric_gate.py` at b39e0fa; torch on CPU, cached in
  `cache/lora_disp_26fj.json`); AR2 controller statistics via the pinned `code/expr4lib/analysis/p2x_ar2_gate.py`
  (expr4 `ext/analysis/p2x_ar2_gate.py` at b9fea82, incl. amendment A1). The 26f naming rule is only reported as its
  conditions (`rule26f_conditions`: per-metric sign agreement, collapse direction, GQ of the single-add arm and of the
  control); no table assigns a cause. Single factor − formal control rows also get the GQ margins (`GQ_vs_Ctrl`). REG
  T3 / G1 compare binary strict GQ (PASS vs not PASS) as the gate does. Every new table ends with `card_check`
  (`CARD MISMATCH` if a computed contrast pairs arms run on different GPU types).
* `code/stage_sync.py` / `code/fingerprint.py`: also mirror / fingerprint `run/evd_raw/*`, `evd/*` and
  `RUBRIC_GATE.json`. `code/build_report.py`: runs the stage isolated after the 25o–25r stage; `code/run_build.py`:
  `RECEIPT.waves26`.

## Layout

`code/` pipeline (paths.py = cluster paths; expr4lib/ = pinned copy of expr4 `common/eval/eval_common.py` and
`ext/{score,phase2_paired_results,phase2_reward_audit}.py` from `codex/expr4-phase2` c5fdfe1-era worktree, so the
FAD/bootstrap estimator matches the laptop build), `static/` final inputs copied once from the laptop
(D100 VGGish reference, X05/X06 tables, B3 checkpoint_step json, parity json); `code/expr4lib/analysis/` = pinned
`p2_ddpo_b3.py` (DDPO B3 analysis, commit 5e320d7), `data/` persistent mirror + spectra,
`cache/fad/` FAD draws, `out/` builds, `state/` ledger, `logs/`.

## Tests done at deployment (2026-12-20)

* Build job 1750 (first remote build): every row of the laptop tables of 2026-12-20 17:59 Taiwan that exists in both
  was reproduced exactly (259/259 overlapping CSV rows identical); the only differences come from
  `P2_AR_WS2_pi_d12_s43` finishing after the laptop build (now PASS, GQ FAIL -> FAIL 41 / NONINF 7 / PASS 4) and
  `P2_WS2_strong_s44_u200` now RUNNING. Parity vs `ext/analysis/p2_ar_var.py`: max |diff| 6.5e-13.
* Build job 1755 (final code): tables byte-identical to 1750; the next driver run skipped (fingerprint unchanged).
* Freeze path, post-freeze normal build, failure receipts and the 2-failure block were tested in an isolated copy of
  this directory (jobs 1751–1754; logs in `logs/deploy_tests_20261220/`) using the test-only environment overrides
  `E4R_ROOT`, `E4R_TEST_NOW`, `E4R_TEST_FREEZE_NAME`, `E4R_TEST_FREEZE_EPOCH` (cron never sets them); the copy was
  deleted afterwards.
* crontab: backup `crontab.backup.20261220T105309Z`; the 5 pre-existing lines are byte-identical, one line appended.

## Known limits

* `static/` is a frozen copy: if X05/X06/B3/reference inputs change on the laptop side they must be re-copied.
* Arms not in `code/registry.py` are not reported until added. Waves 25o / 25p / 25r and the 25q DDPO B3 are
  registered (2026-12-20); waves 26f / 26g / 26i / 26j on 2026-12-21 (`stage_waves26.py`); later waves need a registry
  entry (and, for new tables, code in a stage module). Phase 3 / P3E items have their own stats items and are not here.
* `matched_lr` 6e-4 DDPO references differ from the new cells in seed, training card or runtime (prereg suppl. 1);
  drift / grad norm come from the arm's own `run/training_log.csv` and are blank for re-evaluation items.
* Learning curves for running arms are as of the last build.
* The job is pinned to <GPU_NODE> (`--nodelist`); if that node is down/drained the job stays PENDING and no new
  build (including the freeze build) is submitted until it runs — check `squeue -n e4report`.
* Each build keeps its own `out/<stamp>/` (~4 MB); nothing is pruned automatically.
* Proxy metrics only (CLAP / FAD / KL-PaSST / M3); human blind-listening results are not part of this build.

> Repository copy (2026-12-20): cluster paths are replaced by placeholders `<SHARED>`, `<EXPR4_ROOT>`, `<CTRL>`, `<GPU_NODE>`; set them (or `$E4R_ROOT`) before running. The live copy runs on the cluster from cron.

## XM card correction (2026-12-23)

The six XM arms (26f B and its 26j replicates) ran on RTX 5070 Ti GPUs, not on the 5090 as the first registry comment
said. `XM_EPS_PREREG_AMENDMENT_1` and `1B` moved them before any XM record existed. The code now follows A3.3:

* `vs_base` uses the Base clips of the arm's own node: `base_ws3` for the DDPO arm, `base_ws4` for the NFT arm.
* `xm_vs_formal` is the raw paired difference, labelled cross-card (its `card_check` reads `CARD MISMATCH` on purpose).
  `xm_vs_formal_did` is `(XM - own Base) - (formal - its Base)`. The DiD removes the generation-card part only, not a
  possible effect of the training card.
* `xm_sensitivity` (A3.3(iii), s42, report only) compares the same XM arm with the formal run trained on a 5070 Ti
  (`a1_ddpo_orig_g70`, `a3_nft_orig_g70`, each against `base5070`). A metric whose sign differs from the primary DiD is
  labelled `card-sensitive`. That is the pre-registered label, not a cause: for NFT s42 the three other formal runs on
  the 5090 also give the opposite FAD and KL-PaSST signs.
* The A3.3(ii) training-card bounds and the A5 reading rule are printed with every XM - formal number, and
  `w26j_replication` shows a raw row and a DiD row.

Known limit: an exception inside `define_contrasts_26fj` leaves all 26f-26j contrasts "pending" while the build still ends
"success". Read the "stage errors" line of REPORT_ASSETS after every code change.

No threshold, bootstrap count or other contrast changed. The numbers in `vs_base` are identical to the earlier build.
