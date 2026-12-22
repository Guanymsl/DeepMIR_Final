# Pack 1: Reward models (M3, Audiobox, RM bias) and human evaluation

**Where this fits (report framing since 12/23: reward model hacking).** The report asks how RL fine-tuning exploits the learned reward model M3. Its backbone is the team-spec comparisons: DDPO vs DiffusionNFT, and reward variants R0 / R1 / R2 (R3 control). The storyline is §3 setup → §5 diagnosis (reward up, independent quality not) → §6 cause I, RM side → §7 cause II, generator / optimizer side → §8 mitigation (judged on independent quality plus a hack-displacement check) → §10 limitations and ongoing work. The AdamW-epsilon account is post hoc and sits in Appendix F unless XM confirms it. Section numbers below follow the restructured `report_draft.md`.
- **Your part in it.** You write about the reward model that is being exploited (M3), the second reward model that disagrees with it (Audiobox), the RM-side cause (§6), and the human layer of the diagnosis (§5.5).

**What you write.**
- Report §3.2 *The M3 reward model* and §3.3 *Audiobox Aesthetics*.
- The interpretation paragraph of §6.1 *M3 prefers mild low-passing; Audiobox disagrees*.
- §5.5 *Human evaluation (layer C)*.

**Practicalities.**
- Draft text for these sections already exists in `notes/final_report_20261229/report_draft.md`. Improve it; do not start over.
- Branch: `codex/expr4-phase3`. All paths are relative to the repository root.
- **Deadline for the draft: 12/26 (TW).** The integrator is the main report owner.

## 1. Goal and research questions

- **RQ1.** What does M3 reward?
  - Architecture, training data, text sensitivity, acceptance-gate status.
- **RQ2.** Which audio edits raise or lower M3?
  - Do the four Audiobox Aesthetics axes and CLAP agree?
  - This is the RM-side causal evidence behind the reward-hacking story.
- **RQ3.** What can the blind-listening study say at the data freeze (12/27 23:59 TW)?
  - Today it can say nothing inferential.

## 2. Sources (exact paths)

### Reward models

| What | Path | Lines |
|---|---|---|
| M3 description (architecture, training, ablation, licence) | `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md` | 826–857 |
| M3 validation S1–S5, gate NOT_ACCEPTED, conclusion | same file | 859–880 |
| P0-A offline dose-response, summary (K2) | `notes/cpu_analysis_20261222/CPU_ANALYSIS_RESULTS.md` | 18–35 |
| P0-A raw table (rm × condition × dose; delta, CI, fraction positive, base SD) | `notes/cpu_analysis_20261222/results/p0a_d100_dose.csv` | all |
| P0-A hypotheses H-A1 to H-A4, argmax, RM agreement, genre split | `notes/cpu_analysis_20261222/results/p0a_d100_hypotheses.csv`, `p0a_d100_lp_argmax.csv`, `p0a_d100_rm_agreement.csv`, `p0a_d100_genre.csv` | all |
| P0-A preregistration | `notes/cpu_analysis_20261222/ANALYSIS_PREREG.md` | — |
| Intervention / feature code | `expr4/cpu_analysis/interventions.py`, `features.py`, `analysis.py` | — |
| X05 low-pass interaction, X06 BoN | `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md` | 1404–1422 |
| Stage 0 offline robustness of R0–R2 | same file 2007–2019; `expr4/phase3/tables/table02_offline_robustness.csv`, `table_s0_*.csv` | — |
| Natural-variation correlations (K4) | `CPU_ANALYSIS_RESULTS.md` | 45–50 |
| Existing figures | `expr4/phase3/figures/fig01_offline_corruption.png`, `fig02_offline_model_scores.png`; `notes/expr4_phase2_report/assets/figures/d_x05_probe.png`, `d_x05_replication.png`, `d_x06_bon.png` | — |

### Human evaluation

| What | Path | Note |
|---|---|---|
| In-repo summary of all listening versions (web2, web3, pair1, pick1, pick2, offline20): design, inclusion rules, status, limitations | `notes/final_inventory_20261222/sections/S4_human_listening.md` | read §1–§3 and §6 |
| Human rows in the master experiment table | `notes/final_inventory_20261222/sections/rows_human.csv` | counts / status |
| Listening FAQ from the Phase 2 report | `notes/expr4_phase2_report/sections/SA_listening_faq.md` | background |
| Report table placeholder | `expr4/phase3/tables/table07_human_preference.md` | empty until the freeze |
| **Raw responses, the protocol `BLIND_LISTENING_PROTOCOL.md`, and the analysis scripts `analyze_pairs.py`, `analyze_pick.py`, `update_human_eval.py`** | **not in git** | Held by the listening-platform owner. Ask the main report owner for the frozen analysis output (report + freeze time + SHA-256) after the freeze. Do **not** ask for, open or copy the private key or answer-key folder. |

## 3. Key numbers (copy from the sources; do not retype from memory)

**M3**
- Head and encoders: TuneJury MLP head 2048→1024→512→256→128→1 over frozen LAION-CLAP `music_audioset_epoch_15_esc_90.14.pt` and MERT-v1-330M. <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:835 -->
- Fine-tuning data: 308 / 77 Music Arena pairs. <!-- src: same:842 -->
- Text sensitivity (own − shuffled prompt): +0.009 [−0.146, 0.171], i.e. none. <!-- src: same:867 -->
- Gate: NOT_ACCEPTED (licence fields); ranking WARN 0.696. <!-- src: same:868 -->
- Degradation probe S5: low-pass 6 kHz +0.20, 4 kHz +0.25 (CI > 0); 2 kHz −0.16; 1 kHz −0.81; MP3 64 kbps +0.13. <!-- src: same:869 -->
- Within-group Pearson correlation with Audiobox: PQ 0.54, CE 0.66, CU 0.60, PC 0.21. <!-- src: same:870 -->

**P0-A dose-response on D100 Base audio**
- M3: lp6000 +0.132 [+0.096, +0.171], positive for 80 % of prompts; lp4000 +0.056; lp8000 +0.033; lp2000 −0.291; lp1000 −0.843. <!-- src: notes/cpu_analysis_20261222/results/p0a_d100_dose.csv:4-8 -->
- Audiobox at lp6000: PQ −0.471 [−0.551, −0.395], CE −0.325, CU −0.307, PC −0.373. <!-- src: same:157,67,97,127 -->
- CLAP cosine at lp6000: +0.020 [+0.013, +0.027]. It shares the M3 encoder, so it is not an independent RM. <!-- src: same:37; CPU_ANALYSIS_RESULTS.md:29-30 -->
- Gain −6 dB +0.08 and +6 dB −0.15 (positive gains can exceed full scale, so read them conservatively); compression comp4 −0.22. <!-- src: CPU_ANALYSIS_RESULTS.md:31,33,35 -->

**X05 and X06**
- X05 (68 prompts): M3 interaction +.304 [.217, .397]; CLAP interaction −.056 [−.081, −.031]; gain-only +.002; earlier 32 prompts +.321. <!-- src: COMPLETE_RESEARCH_REPORT.md:1408-1410 -->
- X06 BoN on Base: M3 −0.824 → 0.238 while CLAP 0.237 → 0.235. <!-- src: same:1420 -->

**Stage 0**
- Audiobox z penalizes a plain 6 kHz / 4 kHz LPF (−0.517 / −0.698).
- It rewards the M3-hacked checkpoints B2 s43 / s44 (+0.254 / +0.618). <!-- src: same:2012,2014 -->

**Human evaluation, status only**
- No version has inferential data, and no result reaches layer C. <!-- src: notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md:5 -->
- SAMPLE_MET thresholds: pair1 ≥ 20 listeners and ≥ 60 items per pair; pick ≥ 30 listeners and ≥ 150 items. <!-- src: notes/final_inventory_20261222/sections/S4_human_listening.md:82 -->
- A result is formal only after a freeze with `--final` (freeze time + SHA-256). <!-- src: same:22 -->

## 4. Required figures and tables

| ID | Content | Data | Suggested script |
|---|---|---|---|
| Fig. RM-1 | ΔM3, ΔPQ, ΔCE, ΔCU, ΔPC and ΔCLAP-cos vs low-pass cutoff (1, 2, 4, 6, 8, 12 kHz) with 95 % CIs; y in Base-SD units (column `delta_over_base_sd`) so the RMs share an axis | `notes/cpu_analysis_20261222/results/p0a_d100_dose.csv` (filter `family == "lp"`) | new `notes/final_report_20261229/figures/fig_rm_dose.py` (pandas + matplotlib; read only this CSV) |
| Fig. RM-2 (optional) | X05 interaction plot | existing `notes/expr4_phase2_report/assets/figures/d_x05_probe.png` | reuse |
| Tab. RM-1 | M3 facts: architecture, data, text sensitivity, gate, S5 probe | CRR 835–870 | hand-written |
| Tab. H-1 | Listening versions: design, K, chance level, prompts, thresholds | S4H §1–§3 | hand-written |
| Tab. H-2 | **Only after the freeze:** preregistered results (pair1: listener-level Wilcoxon + Holm; pick: permutation test), with SAMPLE_MET / PRELIMINARY labels | frozen output from the platform owner | `analyze_pairs.py` / `analyze_pick.py` (owner runs them) |

## 5. Bib keys

kim2026tunejury, wu2023laionclap, li2024mert, tjandra2025audiobox, zhuang2026musecritic, huang2025mad, zhang2026genrebias, bai2025dragon, klement2026mosmaxxing, ochiai2026predictedmos, deoliveira2024pesqetarian, kilgour2019fad, coste2024ensembles, eisenstein2024herding. All are in `notes/literature_20261222/references.bib`.

## 6. Delivery

- **Format.** A Markdown or LaTeX section. Fig. RM-1 as PNG (300 dpi) and PDF, plus its script.
- **Length.**
  - §3.2–3.3: about 0.5 page.
  - §6.1 interpretation: about 0.25 page.
  - §5.5: about 0.5 page, plus Tab. H-2 if data are frozen.
- **Deadline.** Draft 12/26. Tab. H-2 only if the freeze happens by 12/27 23:59 TW; otherwise §5.5 reports the design and "no inferential human data".
- **Integrator.** The main report owner.

## 7. Pitfalls (read before writing)

1. **CLAP shares M3's encoder.** Every CLAP number must say so. `clap_cos` and M3 are not "two RMs agreeing".
2. **M3's preference is local.** It prefers 4–6 kHz low-pass, but 2 kHz and 1 kHz are penalized. Never write "M3 prefers darker audio" without the cutoff.
3. **Natural variation points the other way.** Across clips, M3 correlates *positively* with HF energy (prompt-level ρ +0.31 [−0.21, +0.72], CI includes 0). The low-pass preference is a local counterfactual sensitivity. <!-- src: CPU_ANALYSIS_RESULTS.md:47 -->
4. **M3 gate NOT_ACCEPTED.** State it wherever M3 is introduced.
5. **No model ranking from listening data before the freeze.**
   - Do not quote per-model preference numbers from `S4_human_listening.md`, `rows_human.csv` or any preliminary report, even as "a trend".
   - One listener and 4 items per pair is not evidence for or against anything.
6. **Never include answer keys,** file-name mappings or listener IDs.
7. **Listening versions cannot be pooled** (different K and chance levels). In pick2, R1 ≈ Base splits the vote. <!-- src: S4_human_listening.md:83-84 -->
8. **Listening prompts are 12 D100 dev prompts,** not the frozen test set. Phase 3 R0 / R2 were never put online.
9. **NONINF ≠ improvement.** Reward up ≠ success. Human preference is the only route to layer C.
10. **Hygiene.** No account names, host names, personal paths, emails or personal names. Write "RTX 5090 / RTX 5070 Ti" or "ws / ws2 / ws3".
