# Final Project Report: plan, section status and freeze rules (DeepMIR Expr4, due 2026-12-29)

**Status (restructured 2026-12-23, before the P3E test100 unblinding, the XM runs, wave 28 and wave 29 results).**
Sections 1–4, 5.1–5.4, 6 and 10 can be written now; 5.5 (human), 7.5–7.6 and 8.2–8.3 still wait for data; Abstract, Discussion and Conclusion are final-integration work.
The main open dependencies are P3E test100, human evaluation and XM (§4 below).

**Framing (team decision 12/23): reward model hacking.**
- The report is about how RL fine-tuning exploits the learned reward model M3.
- The team-spec comparisons stay the experimental backbone: comparison 1 = DDPO vs DiffusionNFT; comparison 2 = reward variants R0 / R1 / R2 (R3 control).
- Narrative: setup → diagnosis (reward up, independent quality not) → cause I, RM side → cause II, generator / optimizer side → mitigation (judged on independent quality plus a hack-displacement check) → limitations and ongoing work.
- The AdamW-epsilon account is post hoc and sits in Appendix F. It moves into §7 only if XM confirms it under the frozen preregistration.
- No number changed in the restructure; every block moved verbatim with its `src` comment. The only new numbers are the B3 displacement check in draft §8.1.3 (`notes/cpu_analysis_20261222/results/moves_elsewhere.csv:171–172`; `CPU_ANALYSIS_RESULTS.md:83`).

- **Language: English.**
  - The brief asks for English unless an earlier team report uses another language.
  - The course handouts (for example the Homework 2 handout) are in English.
  - The only teammate-authored design document in the repository, `expr4/phase3/docs/PHASE3_SPEC_TEAMMATE.md`, is in English.
  - The earlier write-ups in the repository are in Traditional Chinese: `expr4/results/final_report.md`, `notes/expr4_phase2_report/` and `notes/final_inventory_20261222/`. They are internal research records written for the project owner, not reports submitted to the course.
  - If the team decides to submit in Chinese, every section and pack keeps its structure. Only the prose changes.
- **Course format requirements.** The repository and the course folder contain none: no template, page limit or rubric. Before 12/26 the main report owner should check the course page for a template and page limit and adjust §1 below. Until then, assume an ISMIR-style paper: about 6–8 pages of main text, plus references and appendix.
- **Where things are.** All paths are relative to the repository root, branch `codex/expr4-phase3`.
  - Plan: this file.
  - Draft: `report_draft.md`.
  - Teammate packs: `teammate_packs/PACK_*.md`.
- **Sources.** Every number in the draft carries a `<!-- src: path:line -->` comment. When older text conflicts with newer text, these rules decide:
  - `COMPLETE_RESEARCH_REPORT.md` §0.4–0.6 and `FINAL_RESULTS_SUMMARY.md` override the older chapter text;
  - `PAPER_CORE_CONTRIBUTIONS.md` v3 (two review rounds) overrides both where it records a correction (its Appendix A).

## 0. Writing rules (apply to every section and pack)

1. **A reward increase is not success.** Write "reward increased" for M3, z_AB, R1/R2 or CE/PQ when they are in the arm's reward. Never write "quality improved". <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:79 -->
2. **Layer A = GQ PASS:** all three non-inferiority bounds pass and at least one of CLAP, FAD or KL-PaSST improves significantly. An arm that reaches PASS only through CLAP is labelled **A(CLAP)**, because the CLAP evaluator is M3's frozen input encoder. <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:80,87 -->
3. **Layer B = all three bounds pass (PASS or NONINF). NONINF ≠ improvement, and NONINF ≠ equivalence.** <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:81 -->
4. **Layer C = human preference** under the preregistered listening analysis. **No result has reached C.** <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:82,109 -->
5. **Labels.**
   - "Refuted" only when there is reverse evidence.
   - A null result is "not supported".
   - Something with no direct experiment is "not tested".
   - A single-seed reverse result is a "single-seed counterexample".
   - Never upgrade a label from the sources. <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:71; notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:26 -->
6. **Improvement relative to an arm's own Base is not absolute quality.** <!-- src: notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:28 -->
7. **Data levels stay separate.**
   - A result on dev D100 is never written as a formal result.
   - Non-inferiority (B) cannot be judged on VAL20: its FAD uses 19 prompts and has no CI. <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:90 -->
8. **All CIs are prompt-level bootstraps and exclude training-seed variance.** The same setting re-run on the RTX 5090 moved FAD by up to 4.4. <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:56 -->
9. **Test isolation.**
   - test100 results never select a checkpoint or add a seed. <!-- src: notes/RESEARCH_HANDOFF_LATEST.md:409 -->
   - The P3E headline (R1 EMA u200) was fixed before unblinding. <!-- src: notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md:440 -->
   - test100 CPU analysis is descriptive only. <!-- src: notes/RESEARCH_HANDOFF_LATEST.md:455 -->
10. **Low-pass note.** Annotate a result when its centroid or rolloff drops ≥ 10 % against Base, even if it is a GQ PASS. <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:92 -->
11. **Pending items stay visibly pending:** `[PENDING: item, ETA]`. Anything not frozen by 12/27 is reported as ongoing or future work (§3).
12. **Hygiene.**
    - Leave out account names, home or shared cluster paths, host names (write RTX 5090 / ws2 / ws3) and personal paths.
    - Leave out emails, credentials and personal names.
    - Never include listening answer keys.

## 1. Section outline and status

Status codes:
- **(a)** writable now;
- **(b)** waiting for data (item and ETA in Taiwan time, TW = UTC+8);
- **(c)** suited for a teammate (pack number);
- **(d)** final integration by the main report owner.

Evidence levels follow §0. "Table/figure" lists an existing output path, or **NEW** with the data source, or **SCHED** for an output the lab controller will produce.

| § | Section (storyline role) | Status | Draft | Pack | Old § (11566f5) |
|---|---|---|---|---|---|
| 0 | Abstract (reward model hacking framing) | (d) | skeleton | — | 0 |
| 1 | Introduction: RQ, backbone comparisons 1–2, storyline | (a)(c) | written | 2 | 1 |
| 2 | Related work | (a)(c) | written | 2, 5 | 2 |
| 3 | Alignment setup: generators, M3 (exploited RM), Audiobox (second RM), DDPO / NFT, R0–R3, MEANO, EMA | (a)(c) | written | 1, 3 | 3 + 4 |
| 4 | Experimental setup: data, metrics, GQ, three layers, statistics, preregistration | (a)(c) | written | 4 | 5 |
| 5 | Diagnosis: reward up, independent quality not (comparison 1 on test100; D100 seeds; DDPO; displacement features; human evaluation = layer C) | (a); CPU t6/t7 (b); human (b) | written + pending | 1, 5 | 6.1, 6.2, 6.6, 6.5, 12 |
| 6 | Cause I, RM side: M3 prefers mild low-passing, Audiobox disagrees; X06; K10 | (a) | written | 1, 5 | 6.3, 6.4, 6.5 (K10) |
| 7 | Cause II, generator / optimizer side: theorems, drift gap, refuted isotropic KL, timestep; XM / REG pending; v1 generator (V1C); wave 28 pending | (a); (b) XM, V1C DDPO, wave 28 | written + pending | 3, 5 | 7.1–7.3, 7.5, 7.6, 10.1, 10.3 |
| 8 | Mitigation: 8.1 reference regularization (dose, Q4, B3 + displacement, AR); 8.2 reward ensembles (Stage 0, R0/R1/R2 u50, P3E, V1E); 8.3 wave 29; 8.4 status table | (a) 8.1, 8.2.1–8.2.2, 8.2.4; (b) P3E, wave 28 F1/F2, wave 29 | partial | 5 | 8, 9, 10.2, 11 |
| 9 | Discussion | (d) | outline | — | 13 |
| 10 | Limitations, threats to validity and ongoing work | (a) | written | 4 | 14 |
| 11 | Conclusion and future work | (d) | outline | — | 15 |
| R | References | (a)(c) | keys used | 2, 5 | R |
| App. | A early lines; B full arm tables; C hyperparameters; D negative / null results; E proofs and toy models; **F AdamW-epsilon account (post hoc)** | (a)(c) | outline; F written | 3, 4, 5 | App. + 7.4 |

### 1.1 Per-section detail: claims, evidence, figures/tables, dependencies

*The headings below give the new § first and the 11566f5 § in brackets. The claim tables were not changed.*

**§0 Abstract (d).** Write it last, from the frozen results.
- The skeleton in the draft lists the claims allowed today.
- Model wording: the abstract draft in `notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:42–58`, which "must be rewritten after wave 27 / XM / human results". <!-- src: notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:42 -->

**§1 Introduction (a)(c, pack 2).**
- Claims:
  - learned audio reward models can be exploited;
  - in this project each reward model was exploited along a different acoustic axis (DESCRIPTIVE cross-phase synthesis); <!-- src: notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:304 -->
  - the study reports results in three evidence layers.
- Figure 1:
  - training reward and validation M3 for DDPO vs NFT: `expr4/results/figure1_training_reward.png`;
  - plus the validation spectral trajectory: `expr4/ext/results/P1a/fig2_val_spectral.png`.

**§2 Related work (a)(c, packs 2 and 5).**
- Source: `notes/literature_20261222/LITERATURE_REVIEW.md` §2, with bib keys from `references.bib` (122 verified entries). <!-- src: notes/literature_20261222/LITERATURE_REVIEW.md:9 -->
- Table: literature comparison (pack 5, NEW, from LIT §2 tables).
- Claims: only literature claims, at the evidence marks the review gives them (〔摘〕 abstract-level, 〔全〕 full text, 〔碼〕 code).

**§3 Alignment setup, part 1: generators and reward models [old §3] (a)(c, packs 1 and 3).**
- Claims:
  - M3 architecture and training (DESCRIPTIVE);
  - the M3 gate is NOT_ACCEPTED; <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:868 -->
  - M3 has no measurable text sensitivity. <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:867 -->
- Table: generator comparison (1.5 Base / 1.5 SFT / v1). NEW, from LIT:160–161 and `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:1121–1127`.

**§3 Alignment setup, part 2: algorithms and reward variants [old §4] (a)(c, pack 3).**
- Claims:
  - DDPO loss and the KL ↔ velocity-MSE conversion (theorem T2);
  - single-inner-epoch ratio identity (theorem T1);
  - the NFT loss with c_ref (official code default 1e-4, not in the paper);
  - the P3 recipe and R0–R3;
  - min = mean − std (T10).
- Table: hyperparameters. From `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:1119–1147` and `expr4/phase3/tables/table01_training_config.csv`.

**§4 Experimental setup [old §5] (a)(c, pack 4).**
- Tables:
  - data splits: `notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md:19–24` and `COMPLETE_RESEARCH_REPORT.md:1101–1111`;
  - GQ and the three layers: `COMPLETE_RESEARCH_REPORT.md:77–93`;
  - metric-independence matrix: NEW, from `COMPLETE_RESEARCH_REPORT.md:85–89`.

**§5 Diagnosis and §6 Cause I (RM side) [old §6] (a).** Rows on M3 low-pass, BoN and K10 belong to §6; the rest to §5.

| Claim | Evidence level | Data level | Table / figure |
|---|---|---|---|
| Original NFT (c_ref 1e-4) degrades CLAP / FAD / KL-PaSST on test100 and darkens the audio | CONFIRMED (test100 single seed; D100 3 seeds, 6 runs, all GQ FAIL) | test100 + D100 | Tab. test100 G1: `expr4/phase3/tables/table04_final_test_metrics.csv`, `table05_paired_deltas.csv`; spectral `expr4/phase3/figures/fig08_spectral_diagnostics.png`, `notes/expr4_phase2_report/assets/figures/c_spectrum_diff.png` |
| Hacking (s43/s44) vs collapse (s42) are two regimes | DESCRIPTIVE | D100 | from `notes/final_inventory_20261222/data/report_latest_20261221T165104Z/tables/master_vs_base.csv` |
| M3 prefers mild low-pass; the four Audiobox axes penalize it | CONFIRMED (RM-side causal, offline) | D100 Base audio | NEW dose-response plot from `notes/cpu_analysis_20261222/results/p0a_d100_dose.csv`; existing `notes/expr4_phase2_report/assets/figures/d_x05_probe.png`, `d_x05_replication.png` |
| NFT exploits this preference | DESCRIPTIVE (correlational) | test100/D100 | K10 cosine (CPU) |
| Raising M3 by selection (BoN) does not lower CLAP; NFT moves in a direction BoN does not take | DESCRIPTIVE | D100 | `notes/expr4_phase2_report/assets/figures/d_x06_bon.png` |
| NFT moves in 14/14 displacement features (louder, compressed, fade gone, less diverse) | measurement | D100 / test100 | NEW from `notes/cpu_analysis_20261222/results/moves_elsewhere.csv` |
| ΔFAD tracks loudness / crest / HF; a link with ΔM3 is not supported | correlation | D100 cells | NEW from `notes/cpu_analysis_20261222/results/c5_spearman.csv` |
| DDPO (B1) is near Base, but GQ FAIL on the CLAP bound and, marginally, the KL-PaSST bound (upper +0.057 vs +0.05) <!-- src: expr4/phase3/tables/table05_paired_deltas.csv:9,11 --> | single seed | test100 | same test100 table |

- **Waiting:**
  - [PENDING: test100 P0-A replication (CPU job t6) and t7 feature refresh; ran on the lab 12/22 ~14:15Z per `notes/cpu_analysis_20261222/CPU_ANALYSIS_RESULTS.md:103`, not yet synced to notes]. <!-- src: notes/RESEARCH_HANDOFF_LATEST.md:435 -->
  - The P3E arms' CPU features follow after P3E test100.

**§7 Cause II, generator / optimizer side [old §7] (a for Phase 1–2; b for the rest).** The eps row is Appendix F (post hoc) unless XM confirms it.

| Claim | Evidence level | Table / figure |
|---|---|---|
| T1: with one inner epoch the DDPO ratio ρ ≡ 1, so the clip cannot bind | theorem + log check | — |
| T6: Adam is scale-invariant, so the 9.9× gradient-norm gap barely matters | theorem + measurement | — |
| Same-unit drift gap NFT/DDPO = 6.9× [2.5, 19.1] (run level); per seed 3.3–10.9 | measurement with CI | NEW from `expr4/math_analysis/results/q1_gap_uncertainty.json` |
| The isotropic KL pull k = 26.9 (Phase 1 M1-D) is inconsistent with checkpoint data | refuted for that k (weaker pull not excluded) | ladder table `expr4/math_analysis/results/q1_ladder.json` |
| DDPO parameter drift ≈ AdamW noise floor; 40–43 % of 1.5 DDPO coordinates eps-limited; inside the cross-attention v/k LoRA-A matrices 95–96 % of coordinates are eps-limited (these two matrices hold ≈ 32 % of all eps-limited coordinates) <!-- src: notes/math_analysis_20261222/MATH_RESULTS.md:603 --> | measurement; the eps account is **post hoc** | NEW from `expr4/math_analysis/real/data/adam_state_probe.json` |
| NFT drift concentrated at high noise (t = .92), DDPO at low noise (t = .14) | measurement | timestep table, `notes/math_analysis_20261222/MATH_RESULTS.md:616–622` |
| B3: reference / policy gradient ratio ≤ .016 % for NFT c 1e-4 | DESCRIPTIVE | `notes/expr4_phase2_report/assets/figures/e_b3_gradients.png`, `assets/b3_ddpo/fig_b3_*.png` |

- **Waiting:**
  - [PENDING: XM DDPO (β 9.03e-4) and XM NFT (c 4.428e-3), s42–s44, scored against `notes/math_analysis_20261222/XM_EPS_PREREG.md` (frozen, 2fab3da). XM runs as a lane-0 filler after the wave-28 trainings, from ≈ 12/25 09:04 TW. XM s42 ×2 are the first fillers in the queue. No completion ETA exists; earlier total estimate 3.5 GPU-h. At risk for the 12/27 freeze.] <!-- src: expr4/phase3/reviews/wave28/ESTIMATE_28.md:15,71; notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md:442 -->
  - [PENDING: REG (matched-shape regularizer), same queue, same risk.]
  - [PENDING: the eps-mechanism directive items 1–6 (offline eps sensitivity, unified model, why cross-attention v/k LoRA-A, JVP / finite-difference drift → output, NFT multi-dimensional degradation). Math track, no ETA. Each needs Claude or a person online.] <!-- src: notes/RESEARCH_HANDOFF_LATEST.md:446-453 -->

**§8.1 Mitigation: reference regularization [old §8] (a).**

| Claim | Evidence level | Table / figure |
|---|---|---|
| c_ref dose (1e-4 → 3) trades ΔM3 against ΔFAD | DESCRIPTIVE (single seed except c = 1) | dose table from `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:156–159`; NEW plot |
| LR × c_ref FAD interaction, 3 seeds | CONFIRMED (FAD only); replicate gate NOT_QUALIFIED | `notes/expr4_phase2_report/assets/figures/f_q4_interaction.png`; data `.../tables/q4_factorial.csv` |
| "Raising c alone gives 1.5 + NFT a GQ PASS" | not supported (no NFT arm PASS on D100; c = 1 test100 FAIL) | 52-arm trade-off scatter, NEW via `notes/final_inventory_20261222/data/scripts/tradeoff.py` + `master_vs_base.csv` |
| Centroid falls at every c, including c = 3 at 600 rounds | DESCRIPTIVE (the sign only, not the "same direction") | — |
| Adaptive reference (AR) offers no improvement over fixed c = 1 | not supported (FAILED decision rule) | Appendix D; `notes/expr4_phase2_report/assets/figures/b_ar_controller.png` |

**§8.2 Mitigation: reward ensembles [old §9] (b).**
- Final now:
  - Phase 3 u50 on test100, 3 seeds: measurable but negligible; ensemble differences NO-EFFECT.
  - Stage-0 offline: Audiobox penalizes plain LPF but rewards the M3 hacking candidates (DESCRIPTIVE).
- Preliminary: P3E VAL20, s42, u100 raw (PRELIMINARY, one seed, B not judged).
- Tables:
  - `expr4/phase3/tables/table04_final_test_metrics.csv`, `table04c_raw.csv`;
  - `notes/final_inventory_20261222/data/snapshot/p3e_val_table.md` (script `data/scripts/p3e_val_table.py`);
  - figures `expr4/phase3/figures/fig03_reward_curves.png`, `fig06_final_test_metrics.png`.
- **Waiting:**
  - [PENDING: P3E test100 R0–R3 × s42–s44, u200, EMA primary and raw secondary, plus the P3E statistics and FIGS_P3E. All test results in by 12/23 00:41 TW (range 12/22 21:27 – 12/23 09:24).] <!-- src: notes/RESEARCH_HANDOFF_LATEST.md:420 -->
  - Headline: R1 EMA u200, fixed before unblinding.
  - Score the preregistered predictions PR1 (EMA/raw ratio band), PR2 (centroid slope) and PR8 against the frozen text. <!-- src: notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:138,139,145 -->
  - Pre-written upgrade rule: B only if 3/3 seeds are GQ PASS or NONINF and ΔM3 replicates. A only if FAD or KL-PaSST replicates in 3/3 seeds. <!-- src: notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:400 -->
  - [PENDING: wave 28 F1 (1.5 Base MEANO) and F2 (SFT MEANO), 12/24 07:13 / 09:50 TW.] <!-- src: notes/RESEARCH_HANDOFF_LATEST.md:427 -->

**§7.6 generator side (V1C, wave 28) and §8.2.4 (V1E) [old §10] (a for V1C/V1E; b for the rest).**
- Final now:
  - V1C test100: the v1 dev A is not confirmed (0/6 GQ PASS), and v1 darkens too.
  - V1E test100: v1 Mean Ensemble 1/3 GQ PASS vs Base. Against single-reward NFT, FAD is better and the darkening smaller in 3/3 seeds, but GQ fails on KL.
- Tables:
  - D100 v1 vs 1.5: `notes/final_inventory_20261222/data/report_latest_20261221T165104Z/tables/backbone_v1_vs_15.csv`;
  - test100: `notes/v1c_result_20261222/v1c_test100_stats_extract.json`, `notes/v1e_result_20261222/v1e_test100_stats_extract.json`.
- **Waiting:**
  - [PENDING: V1C DDPO test100 (`V1C_TEST_DDPO_s42–s44`, `V1C_STATS_DDPO`) after the V1D trainings; the V1D r200 checkpoints existed on 12/22. Status not synced to notes; check the lab record.] <!-- src: notes/math_analysis_20261222/MATH_RESULTS.md:641; expr4/phase3/reviews/wave27/DEPLOY_RECORD_P27A.md:21-22 -->
  - [PENDING: wave 28 SFT core (original NFT, R0, R1, DDPO × 3 seeds) 12/24 04:52 TW (01:20–09:52); F3/F4 (v1 R0/R1, P3E recipe) 12/25 02:39; SFT R2 12/25 09:19; MATRIX_full, the end of wave 28, 12/25 09:57 (03:46–19:18).] <!-- src: expr4/phase3/reviews/wave28/DEPLOY_RECORD_P28.md:38-46 -->
  - Predictions to score: PR4 (V1D) and PR5 / PR7 (SFT / v1 EMA ratio). <!-- src: notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:141-144 -->
  - Operator watch item: R0/R1 tested at different update counts must not be treated as a formal pair. <!-- src: notes/RESEARCH_HANDOFF_LATEST.md:428,454 -->

**§8.3 Mitigation: wave-29 pilots [old §11] (b).**
- Questions: the Lagrangian spectral constraint (Pilot A), FOA (Pilot B) and a random-direction probe, on D100 only.
- Primary endpoint: centroid slope ≥ 30 % better than the same-seed λ ≡ 0 control, with ΔM3 ≥ 0.2.
- The H_disp test checks whether the hack only moved to other axes. <!-- src: expr4/phase3/docs/W29_PILOT_PREREG.md:27-33 -->
- [PENDING: s42 gates 12/23 14:38 TW; probe 15:02 TW; everything including the s43/s44 replication 12/23 22:19 TW (×0.9 20:47, ×1.15 12/24 03:40).] <!-- src: expr4/phase3/reviews/wave29/DEPLOY_RECORD_P29.md:28-33 -->
- A pilot that improves the centroid slope but supports H_disp is reported as a negative result.

**§5.5 Human evaluation, layer C [old §12] (b)(c, pack 1).**
- Claim allowed today: "no human evidence that any fine-tuned model sounds better (or worse) than Base". <!-- src: notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md:5 -->
- Table: preregistered listening analysis (pair1 / pick1 / pick2). Written by the listening-platform owner after the freeze.
- [PENDING: listening freeze (pick1 / pick2 / pair1). No ETA; it needs listeners, not GPU. Thresholds for SAMPLE_MET: pair1 ≥ 20 included listeners and ≥ 60 items per pair; pick ≥ 30 listeners and ≥ 150 items.] <!-- src: notes/final_inventory_20261222/sections/S4_human_listening.md:82 -->

**§9 Discussion [old §13] (d).**
- Model: the outline in the draft.
- Possible themes:
  - the RM bias × generator start point (v1 brighter start, a HYPOTHESIS);
  - brake strength vs movement;
  - why ensembles are expected to fail when the bias is shared.

**§10 Limitations and ongoing work [old §14] (a, pack 4).** From `notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md` §6 (threats to validity).

**§11 Conclusion and future work [old §15] (d).**
- Future work:
  - direction-changing methods (wave 29 if not frozen in time);
  - an RM-side fix (retraining the M3 head with LPF negatives);
  - FAD∞ / KAD / MAD;
  - a larger listening study.

**References (a, packs 2 and 5).** BibTeX: `notes/literature_20261222/references.bib`. Cite only verified entries; LIT §6 lists the unverified leads, which are not to be cited.

**Appendix (a, packs 3–5).**
- A: early lines P0–P3. Not comparable with the Expr4 main line. Source: `notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md:183–208`.
- B: full D100 arm table (`master_vs_base.csv`) and the 52-arm trade-off table.
- C: hyperparameters.
- D: negative / null results. Source: `notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:339–358`.
- E: theorems T1–T13 and the toy models. Source: `PAPER_CORE_CONTRIBUTIONS.md:80–131`.

## 2. Teammate packs

| Pack | Topic | Storyline role | Feeds § (new) | Draft due | Integrator |
|---|---|---|---|---|---|
| `PACK_1_RM_HUMAN_EVAL.md` | Reward models (M3, Audiobox, RM bias) and human evaluation | the exploited RM; cause I; layer C of the diagnosis | 3.2–3.3, 5.5, 6 | 12/26 | main report owner |
| `PACK_2_INTRO_RELATED.md` | Introduction and related work | frames the RQ as reward model hacking with the team-spec backbone | 1, 2 | 12/26 | main report owner |
| `PACK_3_METHODS.md` | ACE-Step / DDPO / DiffusionNFT / R0–R3 method write-up | alignment setup; the loss facts used by cause II | 3, App. C/E/F | 12/26 | main report owner |
| `PACK_4_SETUP.md` | Experimental setup (data, metrics, GQ, criteria, limitations) | the yardstick that separates "reward up" from independent quality | 4, 10, App. C | 12/26 | main report owner |
| `PACK_5_FIGURES_LITTABLE.md` | Figures and the literature table | one figure per storyline step (diagnosis, cause I, cause II, mitigation) | 5–8, 2 | 12/26 (scripts), 12/27 (final renders after freeze) | main report owner |

## 3. Freeze plan

| Date (TW) | Gate | Rule |
|---|---|---|
| 12/23 | P3E test100 unblinded; wave 29 s42 gates | Integrate the P3E statistics into §8.2.3 and score PR1 / PR2 / PR8 against frozen text. Do not change any threshold. |
| 12/24 | SFT core done; V1C DDPO synced | Fill §7.6. Check by hand that R0 and R1 were tested at the same update (DEPLOY_RECORD_P28 operator note). |
| 12/25 | wave 28 done (MATRIX_full); XM starts | Fill §7.6 and §8.2.3. XM moves the eps account from Appendix F into §7 only if its statistics PASS before the freeze. |
| 12/26 | Teammate drafts due; full draft assembled | Main report owner integrates packs 1–5. |
| **12/27 23:59** | **Data freeze** | A number enters the report only if its statistics item PASSed, its result was synced into `notes/`, and that was committed before the freeze. Everything else is written as `ongoing` or `future work`, with the item name and the freeze time. The human data enter only if the platform owner froze them with `--final` (freeze time + SHA-256) before this time. Otherwise §12 reports the design plus "no inferential data". <!-- src: notes/final_inventory_20261222/sections/S4_human_listening.md:22 --> |
| 12/28 | Independent review | Number check (every `src` comment resolves), citation check, label check against §0, hygiene grep, figure check. |
| 12/29 | Submission | Keep a buffer for incidents. |

- A data freeze does not stop research: deployed work keeps running. Post-freeze results do not enter the report.
- Results that would change a claim after the freeze go into a dated "post-freeze note" appendix only if the team agrees. They never change the main text silently.

## 4. Top data dependencies (risk-ranked)

1. **P3E test100 (R0–R3 × s42–s44, u200; EMA primary).**
   - Decides whether the multi-reward recipe reaches B or stays at the reward layer.
   - ETA 12/23 00:41 TW (range 12/22 21:27 – 12/23 09:24). Low freeze risk.
2. **Human evaluation freeze.**
   - The only route to layer C. No ETA; it depends on recruiting listeners.
   - The 12/21 17:21Z local snapshot has 1 listener in pick1 and 0 items in pick2. High risk. <!-- src (local course folder, not in git): final_project/deliverables_20261221/human_eval_report_pick/pick1-20261221/REPORT.md:12; .../pick2-20261221/REPORT.md:15 -->
   - Fallback: report the design and "no inferential data".
3. **XM (and REG).**
   - Decides the KL-vs-eps account of why DDPO barely moves, scored against the frozen `XM_EPS_PREREG.md`.
   - Runs only after wave 28 (≈ 12/25 09:04 TW onward). Medium-high risk.
   - Fallback: Appendix F reports the eps account as post hoc, and §7.5 / §10 report the XM test as ongoing.
- Fourth: wave 28 SFT cross-generator results (12/24–12/25). Medium risk; fallback is v1 vs 1.5 only.
