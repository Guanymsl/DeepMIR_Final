# Pack 4: Experimental setup, success criteria and limitations

**Where this fits (report framing since 12/23: reward model hacking).** The report asks how RL fine-tuning exploits the learned reward model M3. Its backbone is the team-spec comparisons: DDPO vs DiffusionNFT, and reward variants R0 / R1 / R2 (R3 control). The storyline is §3 setup → §5 diagnosis (reward up, independent quality not) → §6 cause I, RM side → §7 cause II, generator / optimizer side → §8 mitigation (judged on independent quality plus a hack-displacement check) → §10 limitations and ongoing work. The AdamW-epsilon account is post hoc and sits in Appendix F unless XM confirms it. Section numbers below follow the restructured `report_draft.md`.
- **Your part in it.** Your setup section is the yardstick of the whole report: it is what lets §5 say "the reward went up but independent quality did not", and what every mitigation in §8 is judged by (GQ on independent metrics). Your limitations section also carries the list of ongoing work.

**What you write.**
- Report §4 *Experimental Setup* (was §5 before the restructure):
  - data;
  - generation;
  - metrics and their independence from the reward;
  - the quality gate (GQ);
  - the three-layer success criteria;
  - statistics and replication;
  - hardware / comparability;
  - preregistration and test isolation.
- §10 *Limitations, Threats to Validity and Ongoing Work* (was §14).
- The compute part of Appendix C.

**Practicalities.**
- A first draft is in `notes/final_report_20261229/report_draft.md` §4 and §10. Make it precise, complete and compact.
- Branch: `codex/expr4-phase3`.
- **Deadline: 12/26 (TW).** The integrator is the main report owner.

## 1. Goal and research questions

- A reader must be able to answer, from §4 alone:
  - which prompts each result is computed on (dev D100 / VAL20 / frozen test100 / human), and why they are not mixed;
  - which metrics are independent of which reward;
  - what PASS / NONINF / FAIL mean;
  - what layers A, B and C mean, and what may be written for each;
  - what the confidence intervals do and do not include;
  - how replication is defined;
  - how test isolation was enforced.
- §10 must list the threats honestly, with the mitigation used for each.

## 2. Sources (exact paths)

| What | Path | Lines |
|---|---|---|
| Data splits (train 200 / val 20 / test 100 + human 20), filters, the 36-prompt back-fill | `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md` | 1099–1111 |
| CFG 1.0 decision | same | 1113–1115 |
| Generation and evaluator settings; noise floor; bootstrap | same | 1121–1143, 1166–1175 |
| Dataset roles (D100 / VAL20 / test100 / human) | `notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md` | 19–24 |
| GQ rule and the three layers (summary) | same | 26–37 |
| Non-comparability table (sets, cards, seeds, backbones, early lines, EMA vs raw) | same | 39–48 |
| Three-layer criteria with supplementary rules (authoritative) | `COMPLETE_RESEARCH_REPORT.md` | 73–93 |
| Evidence labels and the CI caveat | same | 44–56 |
| Label rule (refuted / not supported / not tested) | same | 71 |
| Threats to validity (full table) | `notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md` | 413–432 |
| Preregistrations | `expr4/phase3/docs/PHASE3_PREREG.md`, `P3E_PREREG.md`, `V1C_PREREG.md`, `V1E_PREREG.md`, `SFT_PREREG.md`, `W29_PILOT_PREREG.md` (+ `W29_PILOT_PREREG_AMENDMENT_1.md`); `notes/math_analysis_20261222/XM_EPS_PREREG.md` | — |
| Formal spec of Expr4 | `expr4/SPEC.md` | — |
| Compute budget table | `expr4/phase3/tables/table06_compute_budget.csv` | — |
| All experiments (one row per run, comparability group) | `notes/final_inventory_20261222/ALL_EXPERIMENTS.csv` | — |

## 3. Key numbers and rules (with sources)

**Data**
- Test: 781 candidates; text filter 661, HTDemucs vocals 14, undecodable 5, quality 1. Only 64 held-out prompts qualified, so 36 were back-filled from the train side in a fixed order (disclosed deviation). <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:1105,1109 -->
- D100: 100 prompts × 1 clip, CFG 1, 50 steps, 10 s. VAL20: 20 prompts, FAD on 19. <!-- src: notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md:21-22 -->

**Generation**
- 10.0 s, 48 kHz stereo, instrumental; 50 steps, shift 1.0, guidance 1.0 (ACE-Step default 7.0); peak-normalized to −1 dBFS. <!-- src: COMPLETE_RESEARCH_REPORT.md:1115,1124,1125,1143 -->

**Evaluators**
- CLAP `music_audioset_epoch_15_esc_90.14.pt` (caption cosine).
- FAD with VGGish 16 kHz, set-level against 100 references.
- KL-PaSST `passt-s-f128-p16-s10-ap.476-swa`, KL(ref‖gen). <!-- src: same:1171 -->
- Noise floor: reference half-split FAD 5.01 ± 0.47. <!-- src: same:1172 -->
- The Expr4 FAD bootstrap is upward-biased and asymmetric (e.g. Base 6.34 [5.41, 9.48]). <!-- src: same:1173 -->

**Gate and criteria**
- GQ: CLAP lower bound ≥ −0.01, FAD upper bound ≤ +0.50, KL-PaSST upper bound ≤ +0.05.
  - PASS needs one significant independent improvement; NONINF has none; FAIL misses any bound. <!-- src: FINAL_RESULTS_SUMMARY.md:27-28 -->
- Layers: reward / A / A(CLAP) / B / C and the strength order. <!-- src: COMPLETE_RESEARCH_REPORT.md:77-82,93 -->
- Low-pass flag: a drop of ≥ 10 % in centroid or rolloff is flagged even under PASS. <!-- src: same:92 -->

**Statistics and replication**
- Replication: same sign in 3 seeds and the s42 CI excludes 0. "≥ 2/3 seeds" is a reporting rule, not preregistered. <!-- src: same:91 -->
- CIs are prompt-paired bootstraps and exclude seed variance; same-config reruns differ by up to 4.4 FAD. <!-- src: same:56 -->

**Base levels and hardware**
- Base differs by prompt set: D100 (5090) M3 −0.828, FAD 6.70; test100 M3 −0.880, FAD 6.34; VAL20 M3 −0.922, FAD 9.31. <!-- src: FINAL_RESULTS_SUMMARY.md:43 -->
- RTX 5090 vs RTX 5070 Ti are not bitwise identical. Read only the difference to the same-card Base and difference-in-differences. <!-- src: same:44 -->

## 4. Required tables

| ID | Content | Data |
|---|---|---|
| Tab. S-1 | Data splits and use (incl. human: 12 fixed D100 prompts) | FRS 19–24; CRR 1099–1111 |
| Tab. S-2 | Metric × reward-arm independence matrix. Rows: M3, CE / PQ, CU / PC, CLAP, FAD, KL-PaSST, spectral monitors. Columns: M3-only arms, R1 / R2 / R3, MEANO / V1E. Cells: optimized / partly independent / independent | CRR 85–89 |
| Tab. S-3 | GQ and layers A / B / C with allowed wording | CRR 77–82 |
| Tab. S-4 (App. C) | Compute: GPU type, wall time, peak memory per arm family | `expr4/phase3/tables/table06_compute_budget.csv`; CRR 1144–1145 |

Suggested build: hand-written Markdown / LaTeX. Tab. S-4 can be generated with a 10-line pandas script from the CSV.

## 5. Bib keys

kilgour2019fad, gui2024adapting, tailleur2024fad, huang2025mad, chung2025kad, copet2023musicgen, koutini2022passt, wu2023laionclap, tjandra2025audiobox.

## 6. Delivery

- **Format.** A Markdown or LaTeX section.
- **Length.** §4 about 1 page; §10 about 0.5 page; Appendix C as needed.
- **Deadline.** 12/26.
- **Integrator.** The main report owner.

## 7. Pitfalls

1. **NONINF ≠ improvement, ≠ equivalence.** Reaching B with no reward movement carries no information. <!-- src: COMPLETE_RESEARCH_REPORT.md:93 -->
2. **CLAP is only partly independent for M3-reward arms** (shared encoder). CE / PQ are *not* independent for R1–R3 / MEANO / V1E.
3. **Never write a dev-set (D100) A as a formal result.** Example: v1 went from 3/3 PASS on D100 to 0/6 on test100. B cannot be judged on VAL20.
4. **Test isolation.**
   - test100 results never select checkpoints or add seeds.
   - test100 CPU analysis is descriptive only.
   - The P3E headline (R1 EMA u200) was fixed before unblinding.
5. **Report the disclosed deviations as deviations:** 36-prompt back-fill; CFG 1.0; LR chosen on 1.5 SFT; Q4 replicate gate NOT_QUALIFIED.
6. **Labels.** "Refuted" only with reverse evidence; a null result is "not supported"; no direct experiment means "not tested".
7. **Hygiene.**
   - Job IDs, account names, host names and personal paths do not belong in the report.
   - Write "RTX 5090 / RTX 5070 Ti" (or "ws / ws2 / ws3" if a node must be named).
