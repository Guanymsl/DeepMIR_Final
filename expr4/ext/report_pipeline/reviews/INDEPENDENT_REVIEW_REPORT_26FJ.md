DISPOSITION: ADOPT
CHECKS: stats=PASS identity=PASS robustness=PASS safety=PASS wording=PASS
REVIEWER: Claude-independent
AUTHOR: Claude

> These header lines cover fix commit **7a29480**, per the delta review at the end of this file. The original review of
> 1e675f2 was ADOPT WITH FIXES, with stats=FAIL and wording=FAIL (B1, B2). Its text below is kept unchanged.

# Independent review: report pipeline extension 26f–26j (`codex/report-26fj` @ 1e675f2)

Reviewed on 2026-12-21. Inputs: the diff 88a3774..1e675f2, `candidate/` (the live-path copy), `live_snapshot/`, CHANGE_NOTES.md, the
five preregs, and read-only access to the scratch build (job 2041) and the live outputs.

**Bottom line.**
- The extension is additive, and the identity claim holds; I re-verified it myself.
- The driver cannot loop or block because of this change.
- The comparators and pairing follow the preregs.
- Two things must change before install:
  - **B1.** The 26f "cause" label is not a faithful reading of the prereg, and it is misleading on the current data.
  - **B2.** The REG §7 restatement compares the three-level GQ labels, but the preregistered rule and its gate use a binary GQ.
- Both fixes stay inside `stage_waves26.py`. After them, re-run the scratch build and re-check identity (the expected result is still identical).

---

## Blockers (fix before install)

### B1 — 26f "cause" label: not faithful, and misleading (wording; stats)

**Where:**
- `code/stage_waves26.py:258-282`: label construction.
- `:289-299`: the table note ("a met condition is labelled 'may be named a cause'").
- `:786-791`: the REPORT_ASSETS line "cause rule: …".
- `:730` and `code/build_report.py:265`: the RECEIPT key `rsf_cause_labels`.

**What the prereg says.** PHASE2X_W26F_PREREG §A: "No factor is called 'the cause' of the approx collapse unless both
estimates agree in sign and the single-add arm alone fails GQ."
- This is a **prohibition with a necessary condition**. It never grants permission to name a cause.
- The surrounding documents exclude causal claims outright:
  - 26f §B: "never causal claims";
  - W26J analysis: "no significance or causal claim";
  - Rubric prereg §8: "No causal attribution".

**What the code does.** When the conditions hold, it prints "rule condition met: **may be named a cause** (…)". That text turns
the prohibition into a permission. The job-2041 build prints it for all four eligible factors, in the table and in REPORT_ASSETS.md.

**Why it is misleading on the current data** (s42, from the job-2041 tables):

| factor | single − control ΔM3 | approx − LOO ΔM3 | single − control ΔFAD | single − control ΔKL | GQ single vs Base | GQ of (single − control) margins* |
|---|---|---|---|---|---|---|
| pooled | −0.056 [−0.112, −0.004] | −4.753 | **−0.544 [−0.933, −0.112]** (better) | −0.088 [−0.192, −0.000] | FAIL | PASS |
| c_ref 1e-3 | **−0.002 [−0.019, +0.015]** | −5.326 | +0.111 [−0.055, +0.297] | −0.003 [−0.027, +0.025] | FAIL | NONINF |
| LR 3e-4 | −0.727 [−1.117, −0.363] | −3.708 | +17.580 | +1.387 | FAIL | FAIL |
| 39 ts | −0.939 [−1.345, −0.549] | −4.363 | +7.086 | +0.610 | FAIL | FAIL |

\* These are my hand application of the existing `gq()` margins to the vsCtrl CIs. It is not a preregistered verdict; it is shown only to illustrate.

**Problem 1. "Fails GQ" does not discriminate here.**
- The control `P2_RSF_base_s42` fails GQ vs Base on its own: FAD +1.740 [+0.744, +2.622], with an upper bound above +0.50.
- So any single-add arm that does not improve FAD "fails GQ".
- `pooled` *improves* FAD and KL relative to the control and still meets "fails GQ".
- The condition therefore cannot attribute anything to the factor. The parenthetical "the RSF control itself also fails
  GQ vs Base" names the issue but leaves the permissive label in place.

**Problem 2. The sign rule runs on point estimates only, and the direction is not checked.**
- For c_ref 1e-3 the single − control ΔM3 is −0.002 with a CI that spans 0. A sign "agreement" on that is noise.
- The code (`:272-273`) also accepts agreement in either direction. Two positive ΔM3 estimates would "meet" the rule, but
  a factor that raises M3 cannot be a cause of a collapse defined by falling M3.
- ΔM3 is a defensible primary metric, because PHASE2_W25R_RUB_LOO_PREREG §3 defines COLLAPSE as a ΔM3 point estimate < −1.0.
- However, 25r describes the approx collapse as M3 *and quality* collapsing together (FAD +13.5, CLAP −.23). The quality
  metrics therefore have to be shown with equal weight, not as a footnote to an M3-based label. Currently pooled disagrees
  on CLAP and FAD, and c_ref disagrees on KL.

**Problem 3. A material fact is not shown: no single-add arm reaches the COLLAPSE class.** ΔM3 vs Base is +0.590, −0.082,
+0.644 and −0.294, all above −1.0.

**Minimal faithful labelling (required):**
1. Rename `cause_label_26f` to `rule26f_conditions`, and rename RECEIPT `rsf_cause_labels` to `rsf_rule26f_conditions`.
2. Report only the conditions, never a cause label. Example for pooled:
   `ΔM3 single−base −0.056 / approx−LOO −4.753: same sign (collapse direction); other metrics agree: KL; differ: CLAP, FAD; GQ single vs Base FAIL; GQ control vs Base FAIL → the GQ condition does not isolate the factor; no cause label (the 26f rule is a necessary condition only; single seed, descriptive).`
   - Add "single−base CI includes 0" when it does.
   - Require the collapse direction (both ΔM3 < 0) for the sign condition, or at least print the direction.
3. Replace the note sentence at `:297-298` with: "The 26f rule only restricts naming; this table reports its conditions
   per metric and never assigns a cause."
4. Change REPORT_ASSETS `:791` from "cause rule:" to "26f naming-rule conditions:" with the same text.
5. When a condition fails, the current text ("not called the cause (…)") is acceptable. Keep it, or fold it into the same format.

### B2 — REG §7 restatement uses three-level GQ where the rule is binary (stats)

**Where:**
- `code/stage_waves26.py:501`: T3 `gx != gn`.
- `:513`: the G1 HOLD check `("GQ differs", gx != gn)`.

**What the rule is.**
- PHASE2X_REG_PREREG §7 defines GQ as `quality(metrics, strict=True)` together with `independent_gain()`.
- `ext/phase2_quality_gate.py:851-892` (`reg_replication_decision`) requires `isinstance(rec['gq'], bool)`. T3 and the G1 "GQ
  differs" check compare **pass vs not pass**.

**What the code does.** The table compares the pipeline labels PASS / NONINF / FAIL. Its T3 and G1 HOLD check would
therefore print "yes" / "HOLD (GQ differs)" for NONINF vs FAIL. The controller gate would decide "not triggered" on the same
inputs, so the table would show a different trigger than the gate.

**When it shows up.** Nothing is wrong yet, because no REG arm exists. The wrong value would first appear unattended, as soon as the REG arms land.

**Fix (required).**
- `'yes' if (gx == 'PASS') != (gn == 'PASS') else 'no'` at `:501`.
- `("GQ differs", (gx == "PASS") != (gn == "PASS"))` at `:513`.
- Add to the note: "T3/G1 GQ = binary strict GQ (PASS vs not PASS), as in the gate."

---

## Non-blocking findings (recommended)

**N1 — GQ vs the RSF control is not reported.**
- 26f §A "Reported" lists "for every arm versus P2_RSF_base_s42 and versus the same-card Base: … the GQ verdict".
- The table gives GQ vs Base only. In `stage_stats.py:321`, gq is computed only for `vs_base`.
- Fix: `if f in ("vs_base", "rsf_vs_ctrl")`. Add a `GQ_vs_Ctrl` column, and the same for `rub_pairs` "vs control" rows if wanted.
- Only the new families change, so identity is unaffected.
- This also gives B1 its informative condition.

**N2 — "Fails GQ" vs NONINF (`stage_waves26.py:274`).** The code treats only FAIL as failing. Under the binary formal GQ,
NONINF is "not PASS". The point becomes moot once B1 removes the label; just print the verdict string.

**N3 — Same-card pairing is assumed, not checked.**
- Neither `define_contrasts_26fj` nor the explicit `base=` of the 40-step arms (`registry.py`, `rubb_ws2` / `rubb_5090`)
  checks the cards; `stage_stats.py:154` takes the explicit base whatever the arm's STATUS card is.
- Lane pinning makes a mismatch unlikely. A one-line flag in each new table (`CARD MISMATCH` when
  `meta[a]['card'] != meta[b]['card']`) would make one visible instead of silent.

**N4 — w26j "same sign k/n" (`stage_waves26.py:688-694`).** It counts the seeds that agree with the sign of the mean. With
+0.1, +0.1, −1.0 it prints "1/3 (−)", whereas "number of seeds with the same sign" would naturally read 2/3 (+). The note
discloses the definition, so this is not wrong. Suggestion: also print "+a/−b".

**N5 — Two different pending counts in REPORT_ASSETS.** The section line says "pending: 56" (`stage_waves26.py:777`, which
excludes the two Base 40/3 items). "Missing / pending arms" says "58 newer-wave arms" (`build_report.py:185-188`, which
includes them). This is cosmetic: align them, or say "(incl. 2 Base 40/3 EVDs)".

**N6 — XM prediction wording (`stage_waves26.py:321-325`).** The DDPO row says "pattern predicted if regularizer strength is the
main reason". The 26f §B prediction is a conjunction of the DDPO half and the NFT half. Suggested wording: "DDPO half of
the strength-explanation prediction; see the NFT rows".

**N7 — Spectra for 40-step arms.** `remote_spec.py:109` keeps only 50-step rows, so 40-step and Base 40/3 arms are re-requested
and skipped on every build. The cost is small (no WAV loads), there is no fingerprint effect, and no build fails, but the
"spectra: N requested, 0 computed" log line is noisy. Optional fix: skip `steps != 50` arms in `spectra_stage`.

**N8 — Prereg report items not covered by these tables.**
- Rubric prereg §7: validation M3 at 0/50/100/125, the on-policy reference-deviation trajectory, and FAD "computed directly
  from the per-clip files and the set FAD" for 40-step arms. Here the pipeline's bootstrap FAD is used. This is disclosed
  in the note and acceptable, because the point FAD equals the set FAD in the formal tool to within 1e-4.
- REG §8 / AR2 §6: the curves.
- These are summary tables; nobody should treat them as the complete prereg report.

**N9 — Install steps.**
- Close the cron race. Between the `squeue` check and the end of the copy, a tick could start a build on a mix of old and
  new files. At worst that is one failed build, and it recovers on the next fingerprint; it cannot reach BLOCKED.
- Add `touch "$R/HOLD"` before the backup and `rm "$R/HOLD"` after the sha/CR check. HOLD is the documented pause
  (driver.py:134-137), and it is not a cron change.
- Use the same HOLD bracket for rollback.
- Prefer `squeue -u "$USER" -n e4report -h`, re-run after HOLD is in place.
- After the B1/B2 fixes, update the sha table in CHANGE_NOTES and copy from the re-tested scratch `code/`.

---

## Checks performed (and results)

### 1. Identity: PASS (re-verified by me on the cluster)

**Tables and figures.** I compared scratch `out/20261221T124736Z` with live `20261221T123103Z` (the author's baseline) and
with the **current** live LATEST `20261221T125103Z` (job 2042, built after the test). All 32 live table files (16 csv + 16 md)
and all 12 figures are byte-identical (`cmp`) against both live builds.

**`b3_ddpo/`.**
- All json/csv/md/png files are identical.
- 5 PDFs differ only in `/CreationDate` (4 bytes). The same 5 PDFs also differ between the two live builds, so this is
  pre-existing nondeterminism, not caused by the candidate.

**REPORT_ASSETS.md.**
- Lines 1–161 differ only on line 3 (timestamp, job, "103 → 110 arms").
- After that come the appended 26f–26j section (51 lines) and one pending-count line. The rest is unchanged.

**RECEIPT.** Against live 125103Z, `key_numbers_vs_base`, `parity`, `new_waves`, `b3_ddpo` and `gq_counts_phase2` are equal.
The only new key is `waves26`. `arms_loaded` / `n_arms_loaded` grow by the 7 new arms.

**Driver safety.**
- The code part changes once at install, so exactly one rebuild follows.
- The new EVAL_FILES are stat'ed only for PASS items, and only their state is hashed otherwise, so a RUNNING item cannot
  force rebuilds.
- `registry.py` runs on the login node's `/usr/bin/python3` (3.12.3). I exec'd it read-only: 176 arms, 31 WATCH_IDS, stdlib only.
- The new stage is isolated: `build_report.py:247-249`, `define_contrasts_26fj` in try/except, and per-table try/except
  inside `stage_waves26.run`.
- In the non-isolated path, new arms enter only `load_all`, where an exception gives INVALID. A prompt-set mismatch gives
  INVALID because the new groups are in `NEW_GROUPS`. New arms also enter `fad_draws` and the cached spectra, with the same
  risk as existing arms.
- Cost per new arm: FAD ≈ 2 s, spectra ≈ 5 s. LoRA drift is cached per checkpoint sha, and its torch import and load sit
  inside a try. That leaves ample room under the 40-min limit.
- No path writes BLOCKED_*. I found no loop mechanism.

### 2. 26f cause labelling: FAIL (B1)

### 3. Comparators: PASS

- **XM.** NFT uses `nft_1686` / `nft_s43` / `nft_s44`. DDPO uses `ddpo_r04` / `ddpo_b04_s43` / `ddpo_b04_s44`. All are on the
  5090 and paired against `base5090` = `X01_cfg_1v7`.
  - The DDPO s43/s44 comparators are round-200 snapshots of 600-round runs. That is valid, because `configs/expr4.yaml`
    uses a constant LR scheduler.
- **RSF and Rubric single factors.** They are compared with `P2_RSF_base_s4x` of the same seed, and with `base5070` =
  `P2_WS2_recover_X01b`.
- **40-step arms.** `k40s3` uses `rubb_ws2`; the full recipe uses `rubb_5090`. These match Rubric prereg §2–3.
  - The extra `k40s3 − RSF base` row (labelled "different samplers") and the DiD are descriptive extras.
- **AR2.** G2 uses `P2X_AR2_ctl_pi_d12_s42` at s42 and `P2_AR_WS2_pi_d12_s4x` at s43/s44. G3 uses `P2_WS2_strong_s4x_u200`.
  This is as in AR2 §4–5.
- **REG pairs.** (b)−(a), (c)−(a) at s42 only, and (e)−(d); FAD from set_metrics; D over rounds 181–200. This is as in §7,
  except for B2.
- **approx − LOO.** It equals exactly −(LOO − approx) of the live `rubric_loo` table (e.g. +3.708 → −3.708).
- **Statistics.** All of them go through the unchanged `contrast()` / `gq()`. The draws are fixed (rng 42, independent of the
  arm set), and the per-arm FAD draws use the same picks, so every contrast is prompt-paired on the same D100 prompts.

### 4. Robustness: PASS

- **Pending and absent arms.** 56 pending rows appear (NOT_STARTED / RUNNING / "NOT_STARTED (gate not_started)") and no crash
  occurs. Every table function guards dictionary access on `state == "OK"`.
- **Partial and failed arms.** An arm loads only when it is PASS, has the files present, and has an exact 100-prompt D100 panel
  (`P.load_arm` / `load_arm_steps`, finiteness and the VGGish shape). Otherwise it shows as INVALID; nothing partial is
  included silently. Evaluation files are mirrored only for PASS items.
- **Output paths.** The 40-step and EMA layouts match the producers: Base EVD in `ext/<id>/evd/`, EMA arms in `run/evd` (EMA)
  and `run/evd_raw` (raw), as `ext/rubric_gate.py:138-140` and `rubric_variant.py` write them.
- **Test set.** Nothing in the new code references the frozen test set or any P3/TEST item. The data read are D100 EVDs,
  validation `val_m3.csv` and training logs.
- **Pinned copies.** Both are byte-identical to the repo at the named commits and to phase3 HEAD:
  - `rubric_gate.py` (sha256 f9b98bdc…) at b39e0fa;
  - `p2x_ar2_gate.py` (557f5930…) at b9fea82.
- **Sanity checks.**
  - The pinned AR2 statistics reproduce the AR2-prereg §2 evidence: pi d12 s42 max |dlog c| 1.64 / c_max 10; prop 2.87;
    pi s43 c_min 0.159 / c_max 1.48.
  - LoRA D of RSF base u125 is 1.386, which falls between the prereg's formal ws2 u100 (1.133) and u150 (1.784).

### 5. Public-repo hygiene: PASS

The committed diff and the commit message contain no username, hostname, IP or home path. Placeholders are used
(`<EXPR4_ROOT>`, `<CTRL>`, `<SHARED>`, `<GPU_NODE>`, and the split `"icc" "id"` regex). The repo copy equals the candidate
except for these redactions (`build_report.py:209`, `fingerprint.py:20-21`, README). `expr4lib/` is not committed, which
follows the existing convention.

### 6. Install steps: PASS, with the N9 improvement

The backup is `cp -a code code.bak.$STAMP`, a sibling directory that the fingerprint does not include. The copy uses an
explicit file list and is followed by a sha and CR check. There is no cron, driver.sh or job.sh change, and rollback is a
directory swap. Everything is reversible. The scratch shas match the CHANGE_NOTES table, and the scratch files have 0 CRs.

## Not verified

- Numeric rows of the arms that do not exist yet (XM, REG, RUB, AR2 controls, all s43/s44). For those I checked the code
  paths and the producer layouts by reading, not by running.
- The LoRA-drift helper on DDPO checkpoints. If the checkpoint format differs, the error would be caught and the row left blank.
- I did not run the candidate and wrote nothing on the cluster. I did not touch the live pipeline or the controller.
- After the B1/B2 fixes, the scratch build has to be re-run and the identity re-checked. That has not been done.

---

## Addendum — delta review of fix commit 7a29480 (2026-12-21)

**Result: ADOPT.** Both blockers are fixed faithfully. I re-checked the identity myself and it holds; nothing regressed.
`candidate/` equals the commit apart from the redactions, and the install steps are safe.

**Scope.**
- Diff 1e675f2..7a29480 touches 4 files, all under `expr4/ext/report_pipeline/`: `stage_waves26.py`, `stage_stats.py`,
  `build_report.py` and `README.md`.
- Scratch build: job 2043, `out/20261221T131133Z`.
- Live LATEST: still `20261221T125103Z` (job 2042). No HOLD or BLOCKED_* file is present.

### B1 (26f naming rule): FIXED

- `cause_label_26f` is replaced by `rule26f_conditions` (`stage_waves26.py:282-307`), and the RECEIPT key is now
  `rsf_rule26f_conditions` (`build_report.py:265`, `stage_waves26.py:763`).
- Every non-control row ends with the literal "no cause label (prereg rule is necessary, not sufficient)".
- The eligible rows report the conditions I asked for:
  - ΔM3 of (single − base) with "(CI includes 0)" when it does, and ΔM3 of (approx − LOO);
  - sign agreement on M3, CLAP, FAD and KL;
  - the collapse direction (both ΔM3 < 0);
  - the COLLAPSE class of the single-add arm (ΔM3 vs Base < −1.0);
  - GQ of the single-add arm vs Base, GQ of the control vs Base, and GQ of single vs control.
- **Rendered in job 2043 (s42):**

  | factor | GQ single vs control | notes |
  |---|---|---|
  | pooled | PASS | |
  | c_ref 1e-3 | NONINF | ΔM3 −0.002 is flagged "(CI includes 0)" |
  | LR 3e-4 | FAIL | |
  | 39 ts | FAIL | |

  - These GQ values equal my hand calculation in B1.
  - Every factor shows COLLAPSE class "no".
  - Control GQ vs Base: FAIL.
- I searched the source, all 22 table files and REPORT_ASSETS.md: "may be named" no longer appears anywhere. Every
  remaining use of "cause" is a prohibition or a "no cause label" statement.
- The note (`:313-322`) now says the rule "only restricts naming … never assigns a cause".
- Optional, not required: the text could add "→ the GQ condition does not isolate the factor" when the control fails GQ.
  Showing the control's GQ already conveys this.

### B2 (REG binary GQ): FIXED

- T3 (`stage_waves26.py:527`) and the G1 "GQ differs" check (`:540`) now use `(gx == 'PASS') != (gn == 'PASS')`. This is
  exactly `reg_replication_decision` (binary `quality(strict=True)`).
- The note states that NONINF vs FAIL is not a difference.

### Recommended items

- **N1 `GQ_vs_Ctrl`:** done. `stage_stats.py:323` computes gq only when `f == "vs_base" or info.get("gq_vs_ctrl")`. The flag is
  set only on the new rsf_vs_ctrl rows and on the rub_pairs r32a64g and ema09 EMA/raw "vs control" rows. The different-sampler
  k40s3 − RSF base row correctly gets no flag. Existing families are untouched.
- **N3 `card_check`:** done in all six tables. It reads only the meta cards of the computed contrasts. Job 2043 shows `ok` or
  empty everywhere, with no mismatch.
- **N4:** done; "+a/−b" is added to k/n.
- **N5:** done; the section line now adds "(plus 2 Base 40/3 EVD items …)", consistent with the 58.
- **N6:** done; the XM wording is now "DDPO half … see the NFT rows", with the conjunction stated in the note.
- **N7:** documented, not changed. This is acceptable.
- **N9:** done; see "Install" below.

### Identity re-verified (job 2043 vs live 125103Z, read-only `cmp` on the cluster): PASS

- **Tables and figures:** 32/32 table files and 12/12 figures are byte-identical.
- **`b3_ddpo/`:** all non-PDF files are identical. The 5 PDFs differ by 3 bytes, the `/CreationDate` timestamp
  (131155Z vs 125125Z), the same pre-existing nondeterminism as between the live builds.
- **REPORT_ASSETS.md:** only line 3 changes, plus the appended section (lines 162–212) and the one pending line.
- **RECEIPT:**
  - status success; `stage_errors`, `waves26.errors` and `scrub_hits` are empty;
  - `key_numbers_vs_base`, `parity`, `new_waves`, `b3_ddpo` and `gq_counts_phase2` equal live;
  - the only new key is `waves26`, which contains `rsf_rule26f_conditions`.
- **Unchanged live files:** driver.py, paths.py, stage_tables.py, stage_figs.py, stage_newwaves.py, stage_b3ddpo.py and
  remote_spec.py on scratch equal the live copies.

### candidate/ = commit, and the install steps

- **Candidate vs commit:** `candidate/code/*.py` equal `7a29480` once CRs are stripped. The only differences are the known
  redactions (`build_report.py:209`, `fingerprint.py:20-21`) and the README placeholders.
- **Hashes:** the candidate and scratch shas match the CHANGE_NOTES table: 9d29298b…, f7271e1c…, 5c397deb…, 257e905c…,
  a0bd93d0…, ce92af6c…, 8379ed11…, f9b98bdc…, 557f5930…. The scratch files have 0 CRs.
- **Hygiene:** the commit's added lines and its message contain no username, hostname or IP.
- **Install and rollback** are wrapped in `touch HOLD` / `rm HOLD`, which is the documented pause (driver.py:134-137, exits
  before reconcile or submit). `squeue -u "$USER" -n e4report -h` is checked after HOLD. The steps are: backup to the sibling
  `code.bak.$STAMP`, explicit-list copy from the tested scratch `code/`, sha and CR checks, then resume. There is no cron,
  driver.sh or job.sh change, and rollback is a directory swap. Everything is safe and reversible.
- **Remaining nit:**
  - Step 4 `rm "$R/HOLD"` would also remove a HOLD that someone had set before the install. There is none now. If one exists
    at install time, leave it in place.
  - Keep the same shell, or note `$STAMP`, so that the rollback can find the backup.

### Still not verified

- Numeric rows of the arms that do not exist yet (XM, REG, RUB, AR2 controls, s43/s44). They were exercised only as pending
  rows, and the B2 path only in code review: the author reports unit checks.
- I wrote nothing on the cluster and did not touch the live pipeline or the controller.
