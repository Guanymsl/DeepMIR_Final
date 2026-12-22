# XM prereg, amendment 1: hardware (2026-12-22 UTC; committed and pushed before any XM record exists)

- **Scope.**
  - This amendment moves the six XM training items from the RTX 5090 (lane 0) to `<ws4-node>`, an RTX 5070 Ti. The items are `P2_XM_ddpo_b903em6_s42/43/44` and `P2_XM_nft_c4428em6_s42/43/44`.
  - It adds a same-card Base and reading labels.
  - It applies to `notes/math_analysis_20261222/XM_EPS_PREREG.md` (2fab3da) and to the XM parts of `expr4/ext/docs/PHASE2X_W26F_PREREG.md` §B and `PHASE2X_W26J_PREREG.md` Part A.
  - **No threshold, category, decision rule, seed, hyper-parameter, item id or scorer changes.** `XM_EPS_PREREG.md` itself is not edited. `xm_score.py` runs as committed (784f2e9).
- **Why.**
  - Schedule only. On the 5090 the XM items are 900+ fillers behind wave 28, so results are expected around 12/25 20:00 TW. On ws4 they would be ready about 2.5 days earlier.
  - No XM result, partial log or checkpoint informed this decision. §A6 records the existence check.
- **Applies per arm.** All three seeds of an arm run on one card. If any seed of an arm already has a record (STATUS, run folder or Slurm job) when this file is pushed, that arm stays entirely on the 5090 and this amendment does not apply to it.

## A1. Hardware change

| item | was | now |
|---|---|---|
| training + D100 EVD of the six XM items | RTX 5090, lane 0 | RTX 5070 Ti `<ws4-node>`, new lane; all seeds of an arm on the same node |
| Base for "vs same-card Base" | `base5090` (X01_cfg_1v7) | **new** `P2_WS4_base_evd`: 1.5 Base, D100, k0, CFG 1, 50 steps; the X01b protocol, generated on `<ws4-node>` before the first XM item |
| comparators "formal run of the same seed" | `XM_FORMAL` (5090: DDPO R04 / s43-r200 / s44-r200; NFT 1686 / Q4 high_weak s43 / s44) | **unchanged** (primary), now labelled cross-card; see A3 |

- The YAMLs change only in `controller.lane`, the card words in `question`, and the comment. The W26J replicate test is
  extended to allow exactly these fields, equally in s42 and its replicates.
- Before the first XM item, a ws4 smoke must PASS:
  - real-model train_variant DDPO and NFT, 3 rounds each, with resume;
  - VRAM and RSS peaks recorded under the watchdog.

## A2. XM_EPS_PREREG: why the thresholds stay as they are

- **The decision quantity compares the run with nothing else.**
  - ρ = (d²/d_n²)/(Φ/.980) uses the run's own d and Φ.
  - d_n = 20.25 and .980 are constants of the AdamW simulation.
  - The thresholds [.93, 1.02], (1.02, 1.10], (1.10, 1.20), ≥ 1.20 and d ∈ [19.5, 21.9] are absolute.
- **The reference band that set them already spans both card types.**
  - s42 formal and s46 were trained on an RTX 5070 Ti; R04, s43, s44 and s45 on the RTX 5090.
  - ρ = .987 / .994 and .988 / .970 / .977 / .962.
  - The prereg's own table already treats R04 as the cross-card replicate (.988 vs .987).
- **Same-seed cross-card pair (s42 formal on a 5070 Ti vs R04 on the 5090), recomputed with the scorer's definitions:**
  - |Δρ| = .0008;
  - |Δd| = .068 (0.39 %);
  - |ΔΦ| = .0053;
  - identical θ_0.
- **Disclosed and unresolved.** The 5070 Ti runs (n = 2) average ρ .016 higher than the 5090 runs (n = 4). This cannot be
  told apart from seed variation (Welch t ≈ 2.4, df ≈ 4). It is not used to adjust anything.

## A3. How cross-card effects are handled

1. **Primary eps verdict.** It is computed exactly as XM_EPS_PREREG §3, from raw ρ and d, per seed, with the majority rule.
   - Report-only flag: a seed whose category would differ if ρ were lowered by .016 (the largest unexplained card-group
     difference) is labelled *card-sensitive* in MATH_RESULTS.
   - The flag never changes the category or the verdict.
2. **Secondary checks (c) and (d)** keep their numbers (`FORMAL_PHI`, `FORMAL_F10`, `FORMAL_D`).
   - For s42 the comparator is a 5070 Ti-trained run (same card model).
   - For s43 and s44 the comparators are 5090 runs, labelled **cross-card**.
   - The observed card offsets (Φ −.006, f10 +1.1 to +1.8 pp) point toward "premise holds". So the f10 sub-check of (d)
     at s43 / s44 is reported as "not readable across cards". Its truth value is still printed.
   - (c) and (d) change no verdict (prereg §3).
3. **W26F / W26J D100 comparisons.**
   - (i) "vs same-card Base" uses `P2_WS4_base_evd`. The pipeline registers XM as `card=C70` with that Base, not `base5090`.
     The Base item records, for information, the per-clip sha256 match and max abs diff against `base5070` (`<ws2-node>`).
   - (ii) "XM − formal (same seed)" keeps the preregistered comparators, now cross-card. It is reported as the DiD
     (XM − Base_ws4) − (formal − Base_5090), next to the raw paired difference.
     - Measured size of the generation part that the DiD cancels: ≤ .10 FAD, ≤ .008 M3, ≤ .002 CLAP, ≤ .012 KL-PaSST.
       These are the formal s42 checkpoints and the Base on the 5090 vs the 5070 Ti.
     - The training-card part cannot be removed. The existing bounds are quoted with every XM − formal number:
       - NFT c = 1, three seeds: ≤ .015 M3, ≤ .06 FAD;
       - NFT c = 1e-4, s42 card means: .03 M3, .06 FAD;
       - DDPO β .04, s42: ΔFAD within .08, ΔM3 unresolved (only one 5090 run, R04).
   - (iii) **Sensitivity, report only.**
     - At s42, XM is also compared with the formal 5070 Ti-trained runs (`runs/ddpo`, `runs/diffusion_nft`), using their
       5070 Ti EVD (`a1_ddpo_orig_g70`, `a3_nft_orig_g70`) against `base5070`.
     - If option B is deployed: the ws4 runs of formal DDPO s43 / s44 and formal NFT s43 / s44, with exactly the
       comparators' YAMLs.
     - A seed whose sign differs between primary and sensitivity is labelled *card-sensitive*. The k/3 count stays the
       primary one.
4. **Labels.** Every XM table carries the training card and generation card of both sides.

## A4. Decision rules, exactly as before

| rule | source | unchanged |
|---|---|---|
| ρ categories [.93, 1.02] H_eps supported; (1.02, 1.10] partial; (1.10, 1.20) H_eps insufficient; ≥ 1.20 and d ∈ [19.5, 21.9] H_KL supported; < .93 extra non-β shrink | XM_EPS_PREREG §3 | yes |
| per seed; ≥ 2/3 seeds; with 2 seeds 2/2, else 待決 | §3 | yes |
| (b), (c), (d) secondary, (e) report only | §2 | yes (labels only, A3.2) |
| ΔM3 vs Base > +.05: regularizer strength; \|ΔM3\| ≤ .05: estimator / LR more likely; single-seed descriptive, no causal claim | W26F §B | yes (Base = same card, A3.3) |
| per-seed paired differences vs the formal same-seed run and Base, mean, k/3 same sign; GQ rules and tolerances incl. FAD +0.50 | W26J analysis | yes |
| replicates start only after the s42 arm PASSes; no metric condition | W26J Part A | yes |
| XM / REG checkpoints unread until scoring; `adam_state_probe.py` excludes XM / REG | XM_EPS_PREREG §3 | yes |

## A5. Error rates and what is not claimed

- No new test or multiplicity is added.
- The card-sensitive flags are descriptive.
- A cross-card XM − formal difference is never reported as a method effect unless it exceeds the quoted training-card
  bound **and** agrees in sign with the s42 same-card-type sensitivity.

## A6. Publication before results

- **Existence check, read-only, cluster clock 2026-12-22T17:25:38Z.**
  - `ext/P2_XM_*` directories: 0;
  - Slurm queue entries with XM in the name: 0;
  - `P2_WS4_*` directories: 0;
  - controller state entries for XM: none (not started).
  - Method as XM_EPS_PREREG §0: directory names and queue names only, no file contents.
  - Earlier checks: 16:05:41Z, 16:56:25Z, 17:15:08Z (all 0), recorded in MATH_RESULTS P3-0.
- **Order.** This file is committed and pushed (server timestamp) before `P2_WS4_base_evd` or any XM item is submitted.
  The deploy record cites the push.
- **Conditional.** The amendment takes effect only if the lane-3 deploy that moves XM goes live. If it does not, XM runs
  on the RTX 5090 exactly as originally preregistered and this file has no effect.
- **Not moved.** The wave-28 SFT original-recipe trainings stay where they are (their prereg forbids non-descriptive
  changes after the first wave-28 record).
- **Review.** Independent review before deploy, as for every wave.
