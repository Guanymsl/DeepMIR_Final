# W29 pilot prereg, amendment 1 (2026-12-22, before any wave-29 job starts)

- **Scope.** This amendment adds **reading rules for the final report only**.
  - It does not change the deployed bundle (`expr4_w29_v1`, manifest `6efb62a0…`), any gate, any threshold or any item.
  - The gate items keep deciding exactly as `W29_PILOT_PREREG.md` §5 says.
  - Wave 29 was deployed 2026-12-22T14:02:28Z. Its first job (W29_CTL_s42) waits for the core barrier and is expected around 12/23 02:37Z.
  - This file is committed and pushed before that.
- **Why.** The independent review (`INDEPENDENT_REVIEW_P29.md`, ADOPT) asked for two reading rules:
  - R1: say when a pilot counts as *replicated* and when it counts as *improving* independent quality, since only non-inferiority is a gate;
  - R2: label the direction of each raised two-sided flag.

## A1. "Replicated" (R1)

A pilot (A = Lagrangian, B = FOA) is reported as **replicated** only if all of these hold:
1. its s42 gate PASSed;
2. its per-seed gates for s43 **and** s44 PASSed under the same rules;
3. the primary improvement (`1 − slope_X / slope_C`) has the same sign in all three seeds.

Otherwise it is reported as **not replicated**, with the seeds that failed and why. A pilot whose s42 gate FAILed is a single-seed negative result (「不支持」), not a refutation.

## A2. "Improves independent quality" vs "non-inferior only" (R1)

- **Non-inferior only.** All four NONINF checks pass: FAD, KL-PaSST, Audiobox CU, Audiobox PC. NONINF ≠ improvement.
- **Improves independent quality.** Requires both:
  - At least one of the four metrics has its one-sided 95 % bound of X − C on the improving side of 0, after Holm correction across the four metrics within the pilot. The improving side is:
    - FAD upper bound < 0;
    - KL-PaSST upper bound < 0;
    - CU or PC lower bound > 0.
  - That metric's point estimate has the same sign in every replicated seed.
- **CLAP** is reported only, because it shares its encoder with M3.
- **Human listening** (layer C) is separate and needed before any claim of perceived quality.
- **Displacement.** A pilot whose primary holds while H_disp (§5.4) is supported is reported as "spectral improvement by displacement", whatever A2 says.

## A3. Flag direction (R2)

- **The gate is unchanged.** The LUFS, crest and fade5 flags stay two-sided, as Q3 specified, and every raised flag counts toward the "≥ 2 flags = stop" rule.
- **Each raised flag is labelled in the report** as one of:
  - **hack-direction:** the same sign as the NFT hack. That is louder (ΔLUFS > 0), more compressed (Δcrest < 0), fade gone (Δfade5 > 0), darker / less HF, or less diverse;
  - **anti-hack:** the opposite sign.
- **A gate FAIL caused only by anti-hack flags** is reported as "gate FAIL by anti-hack flags (partial reversal of the hack)", not as displacement. It still does not open replication; the deployed gate decides, and this limitation is disclosed.

## A4. Error rates

- Each one-sided test in the gate uses α = 0.05 (paired prompt-cluster bootstrap, B = 2000).
- The gate is a conjunction: the primary, four NONINF checks and the flag rule. So the chance that a pilot with no true primary effect passes its gate is at most about 5 %. With two pilots, `GATE_ANY_s42` opens replication by chance with probability ≤ about 10 %.
- Being reported as replicated additionally requires two more seeds to pass the same conjunction, so a false "replicated" is much rarer.
- No further multiplicity correction is applied to the gates. The "improves independent quality" claim (A2) uses Holm across its four metrics.
- **Known non-binding rule:** the λ > 100 stop cannot fire with η_λ = 0.5 over 200 rounds (max λ ≈ 95). It is kept for completeness.
