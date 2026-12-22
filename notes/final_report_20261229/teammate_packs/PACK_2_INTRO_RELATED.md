# Pack 2: Introduction and related work

**Where this fits (report framing since 12/23: reward model hacking).** The report asks how RL fine-tuning exploits the learned reward model M3. Its backbone is the team-spec comparisons: DDPO vs DiffusionNFT, and reward variants R0 / R1 / R2 (R3 control). The storyline is §3 setup → §5 diagnosis (reward up, independent quality not) → §6 cause I, RM side → §7 cause II, generator / optimizer side → §8 mitigation (judged on independent quality plus a hack-displacement check) → §10 limitations and ongoing work. The AdamW-epsilon account is post hoc and sits in Appendix F unless XM confirms it. Section numbers below follow the restructured `report_draft.md`.
- **Your part in it.** The introduction sets up the research question as reward model hacking, names the two backbone comparisons, and previews the storyline. Related work supplies the overoptimization and reward-hacking literature (§2.2) that the diagnosis builds on.

**What you write.**
- Final text of report §1 *Introduction* (about 0.75 page).
- Final text of §2 *Related Work* (about 1 page), trimmed to the 30–40 most relevant citations.

**Practicalities.**
- A full first draft of both sections, with bib keys, is in `notes/final_report_20261229/report_draft.md` §1–§2. Edit and condense it.
- Branch: `codex/expr4-phase3`.
- **Deadline: 12/26 (TW).** The integrator is the main report owner.

## 1. Goal and research questions

- **Introduction.** Motivate why RL fine-tuning of text-to-music diffusion against a learned reward is risky.
  - State our setting: ACE-Step 1.5 Base, the team's M3 reward, DDPO vs DiffusionNFT, 800 rollouts.
  - List the contributions at their evidence levels.
- **Related work.** Position the project against:
  - (a) RL fine-tuning of diffusion models;
  - (b) reward over-optimization and hacking, including audio quality predictors;
  - (c) ensembles and constraints;
  - (d) preference- and RL-trained music / audio generators;
  - (e) evaluator biases.
- **Questions to answer in the text.**
  - What is new here, according to the literature review's novelty analysis?
  - What did prior work already answer?

## 2. Sources (exact paths)

| What | Path | Lines |
|---|---|---|
| Literature review: 122 verified sources, claim-level evidence marks | `notes/literature_20261222/LITERATURE_REVIEW.md` | §0 7–25; §2 42–217 |
| Novelty analysis by direction D1–D7 | same | 221–316 |
| The 3–5 most defensible contributions | same | 320–338 |
| Questions prior work already answered | same | 342–353 |
| **Unverified leads: do not cite** | same | 361–386 |
| Writing hygiene for claims | same | 388–394 |
| BibTeX (verified entries only) | `notes/literature_20261222/references.bib` | — |
| Candidate titles, abstract draft, omitted claims | `notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md` | 34–65 |
| Contribution list E1–E11 and novelty table | same | 161–337, 376–388 |
| Forbidden upgrades checklist | same | 360–368 |

## 3. Key facts to use (with sources)

- **DiffusionNFT's reference term.** The paper has no KL / reference term. The official code adds `train.beta·mean‖v_θ − v_ref‖²` with a default of 1e-4, so our c_ref = 1e-4 is the official default. <!-- src: notes/literature_20261222/LITERATURE_REVIEW.md:11 -->
- **DDPO's clip range.** The official configuration uses ratio clip range 1e-4. <!-- src: same:12 -->
- **Closest prior work.** Rubric-based optimization for TTM: DiffusionNFT on ACE-Step v1, LoRA r32, KL weight 1e-3, simultaneous CLAP / SongEval / Audiobox gains, listening test 36 / 52. <!-- src: same:120 -->
- **ACE-Step 1.5** reports DiffusionNFT post-training of its DiT, a possible confound. <!-- src: same:161 -->
- **DRAGON.** Predicted aesthetics win rate 85.2 % vs human 60.2 %; CLAP–human aesthetics PLCC 0.194. <!-- src: same:117 -->
- **MusicPrefs.** FAD–human preference correlation 0.14, MAD 0.62. <!-- src: same:174 -->
- **Ensembles.** A mean ensemble is not conservative; errors shared by all members cannot be removed. <!-- src: same:126-127 -->
- **Speech predictors.** Attacking one SSL predictor raises held-out predictors that share the checkpoint. This parallels our CLAP / M3 shared encoder. <!-- src: same:112 -->
- **Search gap.** No published dose-response of Audiobox / CLAP / music-preference RMs to low-pass cutoff, EQ tilt or gain. This is a *search negative, not proof*. <!-- src: same:183-186 -->

## 4. Required figures and tables

| ID | Content | Data | Who |
|---|---|---|---|
| Fig. 1 (Intro) | Training reward and validation M3, DDPO vs NFT, plus a validation spectral trajectory | existing `expr4/results/figure1_training_reward.png` (script `expr4/plot.py`); `expr4/ext/results/P1a/fig2_val_spectral.png` | reuse; pack 5 restyles |
| Tab. Lit | Literature comparison table | LIT §2 tables | **pack 5 builds it**; you choose the rows |

## 5. Bib keys (start set; trim to what you cite)

- **RL for diffusion:** black2023ddpo, code_ddpo, zheng2025diffusionnft, code_diffusionnft, fan2023dpok, liu2025flowgrpo, clark2024draft, prabhudesai2023alignprop, wallace2024diffusiondpo, yang2024d3po, deng2024prdp, zhu2026crd, ye2025ddrl, choi2026designspace, wang2025grpoguard, uehara2024entropy, domingoenrich2024adjoint, kim2025das, xu2023imagereward.
- **Hacking:** gao2023scaling, manheim2018goodhart, skalse2022defining, pan2022effects, laidlaw2025correlated, kwa2024catastrophic, amodei2016concrete, hong2026understanding, chen2026d2align, yan2026adascope, he2025gardo, zhang2024tdpor, jena2024rewarddiversity.
- **Audio hacking:** deoliveira2024pesqetarian, klement2026mosmaxxing, ochiai2026predictedmos, alavi2026hackable, huang2026attackutmos, asonitis2026limits, bai2025dragon, jonason2025smart, wang2026rubric.
- **Ensembles and constraints:** coste2024ensembles, eisenstein2024herding, moskovitz2023constrained, stooke2020pid, khalafi2025constrained, rame2024warp, noukhovitch2023elastic, chen2024dlpo, yu2020pcgrad, schulman2017ppo, ziegler2019finetuning.
- **Music generators:** cideron2024musicrl, liao2024baton, majumder2024tango2, hung2024tangoflux, copet2023musicgen, gong2025acestep, gong2026acestep15, kim2026tunejury, zhuang2026musecritic.
- **Evaluators:** wu2023laionclap, li2024mert, tjandra2025audiobox, kilgour2019fad, gui2024adapting, chung2025kad, tailleur2024fad, huang2025mad, koutini2022passt, zhang2026genrebias, karras2024edm2, moralesbrotons2024ema.

## 6. Delivery

- **Format.** A Markdown or LaTeX section, with `\cite{key}` or `[key]`.
- **Length.** About 1.75 pages in total.
- **Deadline.** 12/26.
- **Integrator.** The main report owner.

## 7. Pitfalls

1. **Citations.**
   - Cite only entries in `references.bib`. LIT §6 lists unverified leads; do not cite them.
   - Write a venue only when LIT gives one; otherwise "arXiv".
   - At most one direct quote per source, under 15 words.
2. **Evidence marks.** Keep LIT's marks in mind: 〔摘〕 is abstract-level, 〔全〕 full text, 〔碼〕 code. Do not present an abstract-level claim as a detailed finding.
3. **No novelty claims beyond LIT §3** ("first", "novel"). The search gap is a search negative.
4. **Contributions keep their labels.**
   - Reward up ≠ success; NONINF ≠ improvement.
   - Null results are "not supported", not "refuted".
   - Improvement relative to an arm's own Base is not absolute quality (v1 fine-tuned is still worse in absolute FAD / CLAP than 1.5 Base).
5. **Do not describe our results** beyond what `report_draft.md` §5–§8 states. Pending items stay pending.
6. **Hygiene.** No account names, host names, personal paths, emails or personal names.
