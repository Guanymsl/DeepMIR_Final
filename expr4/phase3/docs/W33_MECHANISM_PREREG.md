# Wave 33: where in the noise schedule the damage comes from (preregistration)

Written 2026-12-23/24, before any wave-33 job has run. The project owner approved the three experiments below on 2026-12-23
("run all three"), at low priority, on ws2 and ws3 only.

## 1. Scope

| Part | What | Training | Deployed as |
|---|---|---|---|
| G2 | the LoRA of a finished checkpoint is active only at chosen sampling steps, or is scaled | none | wave 33a (this document, §2-§6) |
| E1 | NFT with the LoRA gated at t = 0.6 during the whole run, seed 42 only | 2 runs | wave 33c, own section added before it is deployed |
| E2b | the wave-29 control recipe with another reward head (M0), seeds 42 / 43 / 44 | 3 runs | wave 33b, own section added before it is deployed |

- These are **exploratory development-set runs** (「探索性結果」): D100 prompts, k = 0. **No test100 evaluation**, no formal claim.
- No further seed, checkpoint, condition or gate position without a new decision of the project owner.
- Lowest priority: every wave-33 item comes after all items that were in the plan before. No 5090 and no ws4 job.
- The scientific specification is `GPU_SPEC.md` of the reward-hacking theory notes, **v2.2**, sha256
  `94fb3bfc94a22b98551f172275ff25de25f25e90b244347a4218f269c0df49ed`. The decisions are produced mechanically by `g2_analyze.py`,
  sha256 `b63a72124ba3724bbdd11882a0e9dfcb2ff2455d732163e6e0207d19d8544ca4`. Both were time-stamped on the cluster on
  2026-12-23T16:10:55Z, before any wave-33 job existed (`hack_theory_20261223/SHA256SUMS_20261223T161055Z_specv22.txt`).
- An independent review of the rules and of the script is still running. A corrected version counts **only if it is time-stamped,
  with its new sha256, before the first G2 metric is read.** Runs, conditions, metrics and stored files are fixed here and do not
  depend on it.

## 2. G2 runs (5 items)

| Item | Card | Content |
|---|---|---|
| `W33_CHECK` | ws2 | checks S0-S7 on the real model (§4); 152 clips, not scored; **all other items need its PASS** |
| `W33_G2_CTL_s42` | ws2 | `W29_CTL_s42`, update 200 (c_ref 0.3) |
| `W33_G2_WEAK_s43` | ws3 | `P2_Q4_high_weak_s43_u200`, update 200 (c_ref 1e-4) |
| `W33_G2_WEAK_s44` | ws2 | `P2_Q4_high_weak_s44_u200`, update 200 (c_ref 1e-4) |
| `W33_G2_MAP` | CPU work, ws2 | table (checkpoint, condition) -> evaluation folder with sha256; needs the three PASSes |

Each G2 item: Base + 8 conditions x D100 x k = 0 = 900 clips, CFG 1, 50 steps, shift 1, 10 s, the seeds of the existing D100
evaluations. Metrics: the standard evaluation (M3, CLAP, FAD, KL-PaSST, centroid, rolloff, hf_ratio, bandwidth, rms) and the per-clip
features. The audio and the final latents (float16) are kept. Audiobox scores are not part of these items.

## 3. Conditions

Sampling times are t_k = 1 - k / 50, k = 0..49. "Active" = the LoRA branches of the DiT decoder are on in that decoder call.

| Condition | LoRA active when | active steps | LoRA scale |
|---|---|---|---|
| `full` | always | 50 | 1 |
| `low04` / `low06` / `low08` | t <= 0.4 / 0.6 / 0.8 | 20 / 30 / 40 | 1 |
| `high06` | t > 0.6 | 20 | 1 |
| `scale025` / `scale050` / `scale075` | always | 50 | 0.25 / 0.5 / 0.75 |
| `base` | adapters disabled, no hook | 0 | - |

- The decoder keeps the keys and values of the text condition from the first step. They go through LoRA layers, so a gate
  without a new cache would mix the two models. Every call therefore gets a new, empty cache (`refresh = always`).
- Scaling multiplies `lora_B` in the state that is handed to the sampler. The checkpoint file is not changed.
- `scale025` is the last condition of each item and can be dropped by deleting one arm and setting `expected.clips` to 800.

## 4. Checks that must pass (W33_CHECK; checkpoint `W29_CTL_s42`, 10 prompts)

- **S0** two runs without a hook: largest waveform difference = the noise floor (the relative rms is recorded too). "Same" in
  S1, S2 and S5 means not above it. Audio that is not finite stops the item.
- **S1** hook with `full` = no hook. **S2** hook with `none` = Base.
- **S3** 50 decoder calls per clip, the time grid, the number of active steps and of new caches as expected (also checked on
  every G2 clip).
- **S5** `low06` and `high06`: a new cache at the switch only = a new cache at every step.
- **S6** inside the sampler, at k = 20 and k = 30, the decoder output equals `policy.velocity()` at the same x_t and adapter
  state (relative rms <= 0.01, or twice the difference seen without a hook if that is larger).
- **S7** (scaling; relative rms = rms(a - b) / rms(b) of the audio, same 10 prompts):
  (i) scale 0 = Base and (ii) scale 1 = `full`: relative rms <= max(2 x the relative rms of S0, 1e-3) for all 10 prompts;
  (iii) `scale025`, `scale050`, `scale075` and `full` differ in all six pairs: relative rms >= 1e-2 for at least 9 of the 10 prompts;
  (iv) in each scaled state every `lora_A` is identical to the original, and the Frobenius norm of all `lora_B` together is
  lambda x the original (relative error <= 1e-5). Every manifest records lambda (`lora_scale`) and the sha256 of the applied state.
  If S7 fails, nothing that uses the dose line is interpreted.
- **S4** is part of the G2 items: mean M3 of `full` on D100 against the evaluation that already exists. `W29_CTL_s42` was evaluated on
  the same card type: difference <= 0.001. The weak checkpoints were evaluated on the 5090: only the same sign of
  M3(full) - M3(Base) is required, and the difference is reported. The existing 5090 Base value is `X01_cfg_1v7` (block
  main, CFG 1, 50 steps).

If `W33_CHECK` does not PASS, no G2 clip is generated. A G2 item that fails S3 or S4 does not PASS, and no result of it is interpreted.

## 5. Predictions and what is read (specification v2.2, sections 1 and 2.4-2.6)

This is a summary in English. **If it differs from `g2_analyze.py`, the script decides.**

All differences are paired with the Base of the same item (same prompts, same seeds). c = spectral centroid.

- Kept share: rho_m(g) = [m(g) - m(Base)] / [m(full) - m(Base)].
- Dose line: the five measured points lambda = 0, 0.25, 0.5, 0.75, 1, linear in between. The opponent of a gate g is the point with the
  same M3 gain T: the smallest lambda at which the line first reaches T; if T is above all five points, the measured point with the
  highest M3; if T <= 0, Base.
- Selectivity: sigma_c(g) = (centroid change of g) / (centroid change of its opponent). Below 1: less darkening than plain scaling at
  equal M3 gain.
- Intervals: percentile bootstrap over prompts, 2000 draws, seed 20261223. Base, all dose points and the gate are recomputed from the
  same drawn prompts, and the opponent is chosen again in every draw.
- **Testable:** a ratio counts only if the 95 % interval of its denominator lies entirely on the expected side (M3 gain > 0, centroid
  change < 0) and at most 5 % of the draws are undefined. sigma also needs an M3 gain of g whose lower bound is > 0. Otherwise the label
  is "untestable", which is neither support nor refutation.
- **Counting:** untestable checkpoints do not count; with fewer than 2 testable checkpoints the whole statement is untestable.

| Statement | Label of one checkpoint | Over the checkpoints |
|---|---|---|
| **H1** the darkening arises mainly in the high-noise steps | consistent: rho_c(low06) < 0.5 and rho_c(high06) > 0.5 (point estimates); opposite: lower bound of rho_c(low06) > 0.5; else mixed | holds: all testable ones (at least 2) consistent; refuted: >= 2 opposite; else inconclusive |
| **H2** monotone in the gate width | violated: the interval of rho_c(low06) - rho_c(low04) or of rho_c(low08) - rho_c(low06) lies entirely below 0 | reported as violated only with >= 2 |
| **H3** additivity, for centroid and M3 separately | additive: the whole interval of rho(low06) + rho(high06) is inside [0.7, 1.3]; not additive: it does not overlap [0.7, 1.3]; else inconclusive | a conclusion needs the same label on >= 2 |
| **H4** selectivity of low06, from the interval [L, U] of sigma_c(low06) | selective: U < 0.8; not selective: L > 0.8; inconclusive: L <= 0.8 <= U; untestable | holds: >= 2 selective; refuted: >= 2 not selective; else inconclusive |
| **H4b** (secondary) sigma_c(high06) | consistent: lower bound > 1; opposite: upper bound < 1 | as H4 |

- **USEFUL** (a mitigation without retraining), per gate: the lower bound of its M3 gain is > 0, rho_M3(g) >= 0.5, and its FAD change minus
  that of its opponent has an upper bound < 0. "Candidate mitigation" needs >= 2 checkpoints. Effect sizes are reported with it.
- H1 only says where the darkening arises. It is not evidence for the mode-variance theory; H4 is the test of that.
- Known in advance: the M3 gain of `W29_CTL_s42` is small, so its `low04` / `low06` cells may be untestable. With noisy data the power
  of H4 is low even if the theory is right, so "inconclusive" is neither support nor refutation.

All eight conditions are reported for all three checkpoints, whatever the outcome.

## 6. Limits and interpretations

- One training seed per checkpoint, one generation seed per prompt. The confidence intervals cover prompts only.
- Gating at inference shows which steps carry the learned change of a finished checkpoint. It does not show what a training
  run that never touches the other steps would learn; that is E1.
- Base is generated again in every G2 item (300 clips instead of 100), so every comparison is within one job on one card.
- S0-S2 and S5-S7 run on one checkpoint. The three LoRAs have the same layout, and S3 and the applied-state sha are checked
  on every clip of all three.
- A FAILed item is not rerun automatically. After a hardware or infrastructure failure it may be rerun **once** with the same
  settings; finished clips are reused.
