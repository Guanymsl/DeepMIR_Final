# What each recipe pays per unit of M3 gain (2026-12-26, descriptive, post hoc)

Script `seed_ci/price_per_gain.py`, output `seed_ci/price_per_gain.json`. It only divides per-seed differences that were already
published (`seed_ci/seed_intervals.json`) and reads the finished LoRA dose lines (`g2_out/g2_result.json`). No new evaluation, no label.
Not independently verified. Price = change of centroid (or FAD) divided by the change of M3, one value per training seed;
brackets are mean +- 4.303 sd / sqrt 3 over three seeds, so they treat the test prompts as fixed.

**1. DDPO and NFT cannot be compared at equal gain with the runs we have.** M3 change of DDPO per seed: 1.5 Base -0.009, +0.112,
-0.025; SFT -0.008, +0.153, +0.029; v1 +0.004, -0.065, -0.020. One seed on 1.5 Base (+0.112) and one on SFT (+0.153) have a prompt
interval above zero; the other seven do not. A recipe without a repeatable gain has no point on the trade-off curve. The report may
say that these DDPO settings moved M3 little and not repeatably. It may not say that DDPO hacks less than NFT
at the same gain. That needs a DDPO recipe that does raise M3 (larger step or more updates), chosen on development prompts.

**2. Mild recipe (P3E), raw weights, test prompts.**

| model | reward | Hz per unit M3 | FAD per unit M3 |
|---|---|---|---|
| 1.5 Base | M3 (R0) | -1076 [-1349, -803] | +0.99 [+0.50, +1.48] |
| 1.5 Base | mean with Audiobox (R1) | -713 [-1092, -335] | +1.71 [+1.08, +2.34] |
| 1.5 Base | min with Audiobox (R2) | -684 [-983, -386] | +1.70 [+1.32, +2.08] |
| 1.5 Base | Audiobox only (R3) | -22 [-546, +501] | +2.97 [+1.09, +4.86] |
| 1.5 SFT | M3 (R0) | -1024 [-1722, -325] | +0.86 [-0.29, +2.01] |
| 1.5 SFT | mean with Audiobox (R1) | -605 [-1225, +16] | +2.05 [+1.42, +2.69] |
| 1.5 SFT | min with Audiobox (R2) | -599 [-1328, +131] | +2.09 [+1.10, +3.09] |
| v1 | M3 (R0) | -1081 [-1367, -795] | -1.16 [-1.77, -0.55] |
| v1 | mean with Audiobox (R1) | -1040 [-1246, -835] | -1.58 [-1.85, -1.32] |

On the two 1.5 models adding Audiobox makes a unit of M3 cost less darkening and more FAD: the damage moves, it does not disappear.
On v1 the darkening price is the same for both rewards and FAD improves. The intervals of R0 and R1 overlap; this is a pattern, not a test.

**3. Strong recipe, one checkpoint at several LoRA strengths, D100 prompts.** Darkening per unit M3 is nearly flat along the dose:
-775 to -845 Hz, -610 to -744 Hz and -577 to -662 Hz for the three checkpoints. FAD per unit M3 mostly rises with the dose
(1.3 to 3.3, 0.6 to 3.8, -1.9 to 2.5). So shrinking the adapter buys less FAD damage per unit of gain, but not less darkening per unit.

**Limits.** Sections 2 and 3 use different prompts, so their prices are not comparable with each other. FAD is not linear in the update, so its
price depends on where on the curve a run sits. Runs whose gain is not shown in all three seeds (all DDPO; strong NFT on 1.5 Base and SFT)
have no price here.
