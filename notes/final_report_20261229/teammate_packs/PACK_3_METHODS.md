# Pack 3: Method write-up (ACE-Step, DDPO, DiffusionNFT, P3 recipe)

**Where this fits (report framing since 12/23: reward model hacking).** The report asks how RL fine-tuning exploits the learned reward model M3. Its backbone is the team-spec comparisons: DDPO vs DiffusionNFT, and reward variants R0 / R1 / R2 (R3 control). The storyline is §3 setup → §5 diagnosis (reward up, independent quality not) → §6 cause I, RM side → §7 cause II, generator / optimizer side → §8 mitigation (judged on independent quality plus a hack-displacement check) → §10 limitations and ongoing work. The AdamW-epsilon account is post hoc and sits in Appendix F unless XM confirms it. Section numbers below follow the restructured `report_draft.md`.
- **Your part in it.** You write the alignment setup (§3): the generators, DDPO and DiffusionNFT (comparison 1) and the R0–R3 reward variants (comparison 2). The loss facts T1–T3 are what §7 (cause II) builds on. Appendix F (eps account) is written already; keep it labelled post hoc.

**What you write.**
- Report §3.1 *Generators* and §3.4–§3.9 (policy, DDPO, DiffusionNFT, R0–R3 recipe, MEANO, EMA); these were §4 *Methods* before the restructure.
- Appendix C *Hyperparameters*.
- Appendix E *Theorems T1–T13* (statements and conditions only; no new proofs).

**Practicalities.**
- A first draft of §3.1 and §3.4–§3.9 is in `notes/final_report_20261229/report_draft.md`. Make it precise and readable, and add a method diagram.
- Branch: `codex/expr4-phase3`.
- **Deadline: 12/26 (TW).** The integrator is the main report owner.

## 1. Goal and research questions

- Describe, at the level of the **implemented code**, what each algorithm optimizes and how the arms differ:
  - DDPO (Flow-SDE, ratio clip, KL);
  - DiffusionNFT (implicit v±, reference term);
  - the Phase 3 / P3E multi-reward recipe (R0–R3, batch-std advantage, EMA);
  - the mean-ensemble NFT variant (MEANO / V1E).
- Questions the text must answer:
  - Why can the DDPO clip never act here?
  - How does DDPO's KL compare in strength with NFT's reference term?
  - Why is R0 identical to raw M3?
  - What does min(z₁, z₂) mean as an ensemble?

## 2. Sources (exact paths)

| What | Path | Lines |
|---|---|---|
| Expr4 hyperparameter table (backbone, LoRA, optimizer, sampler, advantage, method-specific settings, reference, EMA, guards) | `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md` | 1117–1147 |
| DDPO and NFT losses as implemented | same | 1149–1152 |
| Method notes (official) | `expr4/METHODS.md` | DDPO 65–86; NFT 123–138 |
| Config | `expr4/configs/expr4.yaml` | — |
| Code | `expr4/algorithms/ddpo.py`, `expr4/algorithms/diffusion_nft.py`, `expr4/algorithms/policy.py`, `expr4/algorithms/policy_v1.py` (v1), `expr4/ext/train_variant.py` (variants), `expr4/ext/p3_math.py` (z-scores, aggregation, advantage) | — |
| Phase 3 teammate spec (English) | `expr4/phase3/docs/PHASE3_SPEC_TEAMMATE.md` | §3 arms, §5 rewards, §7 training |
| Phase 3 math checks | `expr4/phase3/docs/MATH_CHECKS_P3.md` | — |
| P3E / V1E / SFT preregistrations | `expr4/phase3/docs/P3E_PREREG.md`, `V1E_PREREG.md`, `SFT_PREREG.md` | — |
| Theorems T1–T13, approximations A1–A10 | `notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md` | 80–113 |
| Math derivations (M1 DDPO / NFT gradients) | `notes/math_analysis_20261222/MATH_RESULTS.md` | 44–113 |
| Training config table (Phase 3) | `expr4/phase3/tables/table01_training_config.csv` | — |
| Generator facts (v1, 1.5) | `notes/literature_20261222/LITERATURE_REVIEW.md` | 160–161 |

## 3. Key numbers and statements (with sources)

**Shared settings**
- LoRA r 8, α 8, q/k/v/o: 5,505,024 trainable parameters (0.23 %). <!-- src: notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md:1127 -->
- AdamW (0.9, 0.999), ε 1e-8, wd 0.01, constant LR, grad clip 1.0. <!-- src: same:1128 -->
- Expr4: 200 rounds × 1 prompt × G = 4, i.e. 800 rollouts; 4 training timesteps per clip. <!-- src: same:1131-1134 -->
- Advantage A_i = (R_i − mean R)/(std_pop R + 1e-4), clip ±5. <!-- src: same:1135 -->

**DDPO**
- LR 6e-4; Flow-SDE noise a = 0.7. <!-- src: same:1126,1130 -->
- Clip 1e-4; inner_epochs 1; KL β 0.04. <!-- src: same:1136-1137 -->
- **T1:** ρ ≡ 1, so the clip cannot bind. <!-- src: notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md:84 -->
- **T2:** KL_k = w_k·MSE, w_k = b_k²/(2σ_k²); βw̄ = 4.428e-3; NFT c = 1e-4 ↔ β = 9.03e-4. <!-- src: same:85 -->

**NFT**
- LR 1e-4; r = clamp(0.5 + clip(A, −5, 5)/10, 0, 1); A_max 5; c_ref 1e-4 (official code default). <!-- src: COMPLETE_RESEARCH_REPORT.md:1130,1136-1137; LITERATURE_REVIEW.md:11 -->
- Expr4 evaluates the current θ, not the old-policy EMA. <!-- src: COMPLETE_RESEARCH_REPORT.md:1138 -->
- **T3:** the closed-form gradient at θ = θ_old. <!-- src: PAPER_CORE_CONTRIBUTIONS.md:86 -->

**Advantage and ensemble theorems**
- **T4:** |A| ≤ √(G−1) with group std, so the ±5 clip never acts. <!-- src: same:87 -->
- **T10:** min(z₁, z₂) = mean − std₂ (ddof 0). <!-- src: same:93 -->
- **T12:** EMA 0.99 residual .605 / .366 / .134 at u50 / u100 / u200. <!-- src: same:95 -->

**Phase 3 / P3E**
- R0 = z_M3; R1 = (z_M3 + z_AB)/2; R2 = min(z_M3, z_AB). <!-- src: COMPLETE_RESEARCH_REPORT.md:1991 -->
- LR 4e-5, c_ref 1, 4 × 4 per update, EMA 0.99. <!-- src: same:1994 -->
- R0 ≡ raw M3 (affine invariance of the advantage). <!-- src: same:2000 -->

## 4. Required figures and tables

| ID | Content | Data | Suggested tool |
|---|---|---|---|
| Fig. M-1 | Side-by-side pipeline: DDPO (reverse-chain SDE rollouts → log-prob ratio → policy gradient + KL to the reference) vs DiffusionNFT (ODE rollouts under θ_old → reward → r → implicit v⁺ / v⁻ flow-matching loss + c_ref·‖v_θ − v_ref‖²) | sections above | TikZ or draw.io; export PDF + PNG; commit the source file |
| Tab. M-1 (App. C) | Hyperparameters for Expr4 DDPO / NFT, Phase 3 / P3E, V1E / MEANO, v1 | CRR 1117–1147; `expr4/phase3/tables/table01_training_config.csv`; preregistrations | hand-built Markdown / LaTeX |
| Tab. M-2 (App. E) | T1–T13 with conditions and checks (statements only) | PCC 80–96 | hand-built |

## 5. Bib keys

black2023ddpo, code_ddpo, zheng2025diffusionnft, code_diffusionnft, liu2025flowgrpo, schulman2017ppo, gong2025acestep, gong2026acestep15, karras2024edm2, moralesbrotons2024ema, coste2024ensembles.

## 6. Delivery

- **Format.** A Markdown or LaTeX section. Fig. M-1 as PDF + PNG, plus its source.
- **Length.** §3.1 + §3.4–§3.9 about 1.25 pages; App. C and E as needed.
- **Deadline.** 12/26.
- **Integrator.** The main report owner.

## 7. Pitfalls

1. **Symbol clash.**
   - "β" means three things in the sources: DDPO's KL weight 0.04; NFT's internal `nft_beta` = 1 in v±; and `train.beta` in the official NFT code, which is our c_ref.
   - Define each once and use c_ref for the NFT reference coefficient.
2. **T1 holds only for one inner epoch,** with the old log-prob computed under the same parameters. Do not generalize it to standard DDPO.
3. **c_ref is the official code default, not part of the DiffusionNFT paper.**
4. **EMA roles differ.**
   - Expr4 NFT: an old-policy EMA for rollouts; the current θ is evaluated.
   - Phase 3 / P3E: an EMA 0.99 of the weights is *evaluated* (primary), and raw is secondary.
5. **Base vs SFT.** Expr4 onward uses 1.5 **Base**. Early lines P1–P3 used 1.5 SFT and are not comparable. Wave 28 adds SFT as a third generator.
6. **v1 differs in more than size:** mel DCAE + vocoder, mT5, shift 3; 13 factors could not be aligned. Only within-generator comparisons are valid.
7. **Do not state results here.** Methods only; results live in §5–§8 with their labels.
8. **Hygiene.** No account names, host names, personal paths, emails or personal names.
