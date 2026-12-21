# Wave 26l prereg: does reference regularization prevent the learning-rate collapse at the Rubric LR?

Written 2026-12-21 ~12:55Z. None of the arms below exists yet. Code change: none. Every arm uses override keys that already exist and resolve, the same ones the 26f RSF arms use: `learning_rate`, `nft.reference_coefficient`, `rounds`, `seed`.

## Disclosure (why now)

This wave was designed **after** an interim, single-seed look at wave 26f. Formal NFT with only LR 3e-4 added (`P2_RSF_lr3e4_s42`, 125 updates, RTX 5070 Ti) produced:

| D100 EVD | lr3e4 | RSF control |
| --- | --- | --- |
| FAD | 26.1 | 8.5 |
| CLAP | 0.059 | 0.231 |
| M3 | −0.91 | −0.18 |
| centroid | 781 Hz | 1181 Hz |

- This came from the EVD `set_metrics.json` point values. No bootstrap or GQ had been run yet.
- The other 26f single additions (pooled advantage, c_ref 1e-3) stayed near the control.
- That observation motivates the question below. It is **not** a result of this wave and is not used as one.
- The 26f analysis itself is unchanged and stays governed by `PHASE2X_W26F_PREREG.md`.

## Question

At the Rubric learning rate (3e-4, 125 updates), does a stronger reference regularization keep formal NFT near its same-card control? And how does damage scale with LR between the formal 1e-4 and 3e-4?

This extends the deployed Q4 2×2 (LR 4e-5/1e-4 × c_ref 1e-4/1) to the LR at which the Rubric-approx recipe collapsed. It addresses directly:
- whether reference regularization mitigates reward hacking / collapse;
- under which conditions collapse occurs.

## Arms

RTX 5070 Ti, lane 1, formal ACE-Step 1.5 DiffusionNFT, 125 updates. Checkpoints and validation at 0/50/100/125. D100 EVD. Same card, recipe and budget as the 26f RSF arms.

| id (s42) | change vs `P2_RSF_base_s42` | role |
| --- | --- | --- |
| `P2_RSL_lr3e4_c1_s42` | LR 3e-4, c_ref 1 | rescue: strong reference (Q4 "strong") |
| `P2_RSL_lr3e4_c1e2_s42` | LR 3e-4, c_ref 1e-2 | intermediate reference |
| `P2_RSL_lr2e4_s42` | LR 2e-4 (c_ref formal 1e-4) | LR dose between formal 1e-4 and 3e-4 |

- **Seeds 43 and 44:** each arm also runs with seed 43 and 44 (`overrides.seed`), outcome-independent. There is no metric gate. An s43/s44 item starts after its own s42 arm ends PASS, as in 26j Part A.
- **Controls:** these already exist or are queued, and are not re-run here:
  - `P2_RSF_base_s42/s43/s44` (formal, c_ref 1e-4, LR 1e-4);
  - `P2_RSF_lr3e4_s42/s43/s44` (LR 3e-4, c_ref 1e-4).
  - The s43/s44 controls are 26j Part A items.
- **Total:** 9 items, ≈ 50 min each on the 5070 Ti, ≈ 7.5 h.
  - Controller limit 150 min each, mem 40 GB.
  - Priorities 238–246: after every already deployed lane-1 item, so nothing deployed is delayed.

## Reported (fixed now)

**Per seed, each arm vs the same-seed `P2_RSF_base` and vs the same-seed `P2_RSF_lr3e4`:**
- ΔM3, ΔCLAP, ΔKL-PaSST, ΔFAD with the existing prompt-paired bootstrap (4,000 draws; FAD 1,000);
- Δcentroid;
- LoRA drift and reference deviation;
- the GQ verdict vs the same-card Base (unchanged rule: CLAP lower ≥ −.01, FAD upper ≤ +.50, KL upper ≤ +.05; +.51 is a FAIL).

**Pooled across seeds:** descriptive only, as the mean and range of the per-seed deltas, with "same sign k/3" per metric.

**Labels (mechanical):**
- **"rescue" for `lr3e4_c1` (or `lr3e4_c1e2`), on seed s:** ΔFAD vs `P2_RSF_lr3e4` has its upper CI < 0, AND ΔFAD vs `P2_RSF_base` has its upper CI ≤ +0.50.
  - Called **replicated** only if this holds in all 3 seeds.
  - Otherwise report "partial" (k/3) or "no rescue".
- **LR dose for `lr2e4`:** reported as its position between the base and lr3e4 per metric, as the fraction (arm − base)/(lr3e4 − base). Descriptive; no label.
- Nothing is called a cause.
- GQ vs Base is reported for completeness. The control itself fails GQ vs Base, so GQ is not the criterion here.

## Predictions (written now)

- **P1.** If the reference term is what limits damage at high LR, `lr3e4_c1` is labelled "rescue" in ≥ 2/3 seeds, and its FAD sits within +0.5 of the control.
- **P2.** If the collapse at LR 3e-4 is driven by step size rather than by drift from the reference, `lr3e4_c1` still shows ΔFAD vs control > +0.5 in ≥ 2/3 seeds.
  - The Phase 2 B3 gradient decomposition found the formal reference gradient tiny (≈ 1.6e-4 of the policy gradient at c_ref 1e-4). At c_ref 1 it is about 10⁴ × larger, comparable in scale to the policy term.
  - The expectation is therefore P1, but P2 is plausible.
- **P3.** `lr2e4` lies between the base and lr3e4 on FAD and CLAP. The dose curve is not assumed to be linear.

## What is not claimed / gates

- Single-card (RTX 5070 Ti). Cross-card claims are not made.
- Three training seeds give a sign-consistency statement, not a seed-level significance test. CIs are prompt uncertainty.
- No test-set (final) data is used. GQ rules and tolerances are unchanged.
- No follow-up is released by these results without its own prereg.

## Compute

- Lane 1: 9 × ≈ 50 min ≈ 7.5 h on the RTX 5070 Ti.
- It starts only when the already deployed lane-1 queue has no ready item of higher priority. Estimated ≥ 2–3 days after deployment.
- Lane 0: none.

## Amendment W26L-1 (2026-12-21 13:30Z; after the independent review, before any 26l arm has started)

Wave 26l was deployed 2026-12-21 13:22:17Z (plan `c5e36596`) with the reviewed bundle (manifest `4505c301…`); that bundle carries the text above without this amendment. This amendment changes no arm, override, seed or priority; it only tightens the analysis rules, as the review (`phase3/reviews/INDEPENDENT_REVIEW_P26L.md`, findings S1–S5, C1, C2) asked. At this time no 26l arm has run.

1. **Rescue label, full definition (replaces the label rule above).** On seed s, all deltas are paired arm − control on the 100 D100 prompts, 95% prompt-paired bootstrap CIs (4,000 draws; FAD 1,000), using the existing contrast code.
   - **Precondition:** the same-seed `P2_RSF_lr3e4_s` shows the damage on that seed: ΔFAD(lr3e4 − base) lower CI > +0.50. If not, seed s is labelled **"not evaluable (control did not degrade)"**, not "no rescue", and it is excluded from k/3.
   - **Rescue** iff all of:
     - (a) ΔFAD(arm − lr3e4) upper CI < 0;
     - (b) ΔFAD(arm − base) upper CI ≤ +0.50;
     - (c) ΔCLAP(arm − base) lower CI ≥ −0.01;
     - (d) the arm still learns: ΔM3(arm − base) lower CI > −0.05, and the arm's LoRA drift at u125 is ≥ 10% of the base arm's drift (an arm that stops moving is labelled **"rescue by non-learning"**, not "rescue").
   - **Partial:** (a) holds but (b) or (c) fails. **No rescue:** (a) fails.
   - **Replicated rescue:** rescue on every evaluable seed, and at least 2 evaluable seeds. Otherwise report k/n_evaluable.
   - **FAIL / missing run:** a seed whose arm or controls FAILed is "missing", excluded from k/n, and listed.
2. **Interim look disclosure, extended.**
   - For s42, the precondition is already known to hold (interim look). P1 is therefore also reported on s43/s44 alone.
   - Known before this wave: the Q4 2×2 results (degradation concentrated at high LR × weak reference) and the B3 gradient decomposition. The reference/policy gradient ratio of 1.6e-4 quoted above is the top of the measured range, not a typical value.
   - The sentence "No bootstrap or GQ had been run yet" refers to the lr3e4 arm. The statement that the RSF control fails GQ vs Base comes from the cluster report pipeline after that look.
3. **Predictions, completed.**
   - P1/P2 are judged with the labels in item 1, counted over evaluable seeds.
   - P3 (dose) holds if `lr2e4` lies strictly between base and lr3e4 on FAD and on CLAP in ≥ 2 of 3 seeds. The dose fraction is not reported for a seed where |ΔFAD(lr3e4 − base)| < 0.5 (undefined).
   - New P4 for `lr3e4_c1e2`: no directional prediction. Its label is reported only descriptively.
4. **Cross-bundle code (C1).** Every arm–control pair ran from different bundles (controls: waves 26f/26j; arms: 26l), so STATUS `code_sha256` differs. The training-code diff is opt-in only. At analysis time, the round-1 reward and reference deviation of each arm are compared with its same-seed control; a mismatch on the shared first rollout is reported as a caveat.
5. **Queue claim corrected (C2).** "Nothing deployed is delayed" is not exact: the controller backfills, so a lane-1 item that becomes ready later (e.g. a P3E checkpoint evaluation or a p8bstd replicate) can wait behind up to two already-queued 26l items (≤ ≈ 2 × 50 min).
6. **GQ restatement.** The unchanged GQ rule also requires at least one independent improvement for PASS. NONINF = bounds met, no improvement. This is as in every earlier wave.
