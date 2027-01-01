# Wave 33: where in the noise schedule the damage comes from (preregistration)

Written 2026-12-23/24, before any wave-33 job has run. The project owner approved the three experiments below on 2026-12-23
("run all three"), at low priority, on ws2 and ws3 only. The ninth G2 condition, `scale0125`, was approved by the project owner on 2026-12-24
("add 12.5 %, 300 more clips"), before any wave-33 item existed on the cluster and before any score.

## 1. Scope

| Part | What | Training | Deployed as |
|---|---|---|---|
| G2 | the LoRA of a finished checkpoint is active only at chosen sampling steps, or is scaled | none | wave 33a (this document, §2-§6) |
| E1 | NFT with the LoRA gated at t = 0.6 during the whole run, seed 42 only | 2 runs | wave 33c, own section added before it is deployed |
| E2b | the wave-29 control recipe with another reward head (M0), seeds 42 / 43 / 44 | 3 runs | wave 33b, own section added before it is deployed |

- These are **exploratory development-set runs** (「探索性結果」): D100 prompts, k = 0. **No test100 evaluation**, no formal claim.
- No further seed, checkpoint, condition or gate position without a new decision of the project owner.
- Lowest priority: every wave-33 item comes after all items that were in the plan before. No 5090 and no ws4 job.
- The scientific specification is `GPU_SPEC.md` of the reward-hacking theory notes. Version **v2.2** (sha256
  `94fb3bfc94a22b98551f172275ff25de25f25e90b244347a4218f269c0df49ed`, with `g2_analyze.py`
  `b63a72124ba3724bbdd11882a0e9dfcb2ff2455d732163e6e0207d19d8544ca4`) was time-stamped on the cluster on 2026-12-23T16:10:55Z, before any
  wave-33 job existed (`hack_theory_20261223/SHA256SUMS_20261223T161055Z_specv22.txt`). It is **not** the final version of the rules:
  the independent review of the rules asked for corrections (§5). The corrected version, **v2.3**, counts only if it is time-stamped
  on the cluster, with its new sha256, before the first G2 metric is read. The decisions are produced mechanically by its script.
- Runs, conditions, metrics and stored files are fixed here and do not depend on v2.3.

## 2. G2 runs (5 items)

| Item | Card | Content |
|---|---|---|
| `W33_CHECK` | ws2 | checks S0-S7 on the real model (§4); 152 clips, not scored; **all other items need its PASS** |
| `W33_G2_CTL_s42` | ws2 | `W29_CTL_s42`, update 200 (c_ref 0.3) |
| `W33_G2_WEAK_s43` | ws3 | `P2_Q4_high_weak_s43_u200`, update 200 (c_ref 1e-4) |
| `W33_G2_WEAK_s44` | ws2 | `P2_Q4_high_weak_s44_u200`, update 200 (c_ref 1e-4) |
| `W33_G2_MAP` | CPU work, ws2 | table (checkpoint, condition) -> evaluation folder with sha256; needs the three PASSes |

Each G2 item: Base + 9 conditions x D100 x k = 0 = 1000 clips, CFG 1, 50 steps, shift 1, 10 s, the seeds of the existing D100
evaluations. Metrics: the standard evaluation (M3, CLAP, FAD, KL-PaSST, centroid, rolloff, hf_ratio, bandwidth, rms) and the per-clip
features. The audio and the final latents (float16) are kept. Audiobox scores are not part of these items.

## 3. Conditions

Sampling times are t_k = 1 - k / 50, k = 0..49. "Active" = the LoRA branches of the DiT decoder are on in that decoder call.

| Condition | LoRA active when | active steps | LoRA scale |
|---|---|---|---|
| `full` | always | 50 | 1 |
| `low04` / `low06` / `low08` | t <= 0.4 / 0.6 / 0.8 | 20 / 30 / 40 | 1 |
| `high06` | t > 0.6 | 20 | 1 |
| `scale0125` / `scale025` / `scale050` / `scale075` | always | 50 | 0.125 / 0.25 / 0.5 / 0.75 |
| `base` | adapters disabled, no hook | 0 | - |

- The decoder keeps the keys and values of the text condition from the first step. They go through LoRA layers, so a gate
  without a new cache would mix the two models. Every call therefore gets a new, empty cache (`refresh = always`).
- Scaling multiplies `lora_B` in the state that is handed to the sampler. The checkpoint file is not changed.
- `scale0125` was added because the review of the rules found no measured point between 0 and 0.25: a gate with a small M3 gain would
  have been compared with an interpolated point only. It costs 100 clips per item and no training.
- The checkpoints are pinned. Each item names the sha256 of the state file, copied from the evaluation manifests that already exist,
  and stops before the first clip if the file on disk is another one:
  `W29_CTL_s42` `056a695a10eeb393eca97588a527a5d9efbd654f4c32ae54c755666b1227bab1`,
  `P2_Q4_high_weak_s43_u200` `c6d4b18939770c8d675914ce90729e96d98e415b4c99cfd6d5a3bbb49a2c8b2d`,
  `P2_Q4_high_weak_s44_u200` `8c70801a77626d6a95f9c41676ddfe6157ae6bca5620b4ca801de875e68dc5f8`.
- Every clip record stores its condition and the sha256 of the code that made it. After an interruption, clips are reused only if both
  are the same; otherwise the item stops. The gate code is compared with the pinned reference sha256 at run time.

## 4. Checks that must pass (W33_CHECK; checkpoint `W29_CTL_s42`, 10 prompts)

- **S0** two runs without a hook: largest waveform difference = the noise floor (the relative rms is recorded too). "Same" in
  S1, S2 and S5 means not above it. Audio that is not finite stops the item.
- **S1** hook with `full` = no hook. **S2** hook with `none` = Base.
- **S3** 50 decoder calls per clip, the time grid, and the number of active steps, their largest and smallest t and the number of new
  caches as in a table written by hand from §3, not computed by the gate code (also checked on every G2 clip).
- **Cache facts** without a hook every cross-attention layer finds old keys / values in 49 of the 50 steps; in one `low06` and one
  `high06` clip (clips of S5, none extra) no layer ever does.
- **S5** `low06` and `high06`: a new cache at the switch only = a new cache at every step.
- **S6** (**replaced by §7, Amendment 1**) inside the sampler, at k = 20 and k = 30, the decoder output equals `policy.velocity()` at the same x_t and adapter
  state (relative rms <= 0.01, or twice the difference seen without a hook if that is larger). To show that this can fail, the
  difference from the wrong adapter state must be larger than that tolerance.
- **S7** (scaling; relative rms = rms(a - b) / rms(b) of the audio, b = the larger scale, same 10 prompts):
  (i) scale 0 = Base and (ii) scale 1 = `full`: relative rms <= max(2 x the relative rms of S0, 1e-3) for all 10 prompts,
  and this tolerance must be below the 1e-2 of (iii);
  (iii) `scale025`, `scale050`, `scale075` and `full` differ in all six pairs: relative rms >= 1e-2 for at least 9 of the 10 prompts;
  (iv) in each scaled state every `lora_A` is identical to the original, and the Frobenius norm of all `lora_B` together is
  lambda x the original (relative error <= 1e-5). Every manifest records lambda (`lora_scale`) and the sha256 of the applied state.
  If S7 fails, nothing that uses the dose line is interpreted.
- **S7 for `scale0125`** is done inside the G2 items without any extra clip. Before the first clip: (iv) for every scale, otherwise the item
  stops. Per clip: the sha256 of the applied state, one value per scale and all different. Afterwards, from the clips of the item: the relative
  rms of `scale0125` against `scale025`, `scale050`, `scale075` and `full` on the first 10 prompts. In `W33_G2_CTL_s42`, the checkpoint of
  `W33_CHECK`, the limit of (iii) applies to these four pairs. In the two weak items the numbers are recorded, and only a clip that is
  the same file under two of these conditions is a failure. All three G2 items also record the relative rms of `scale0125` against
  their own Base on these 10 prompts and how many are >= 1e-2 (`S7_audio.record_only_vs_own_base` in `checks.json`). This has no limit: a very
  small effect at 12.5 % would be a result, and a missing LoRA is caught by the lora_B norm ratio and the applied-state sha.
- **S4** is part of the G2 items: mean M3 of `full` on D100 against the evaluation that already exists. `W29_CTL_s42` was evaluated on
  the same card type: difference <= 0.001. The weak checkpoints were evaluated on the 5090: only the same sign of
  M3(full) - M3(Base) is required, and the difference is reported. The existing 5090 Base value is `X01_cfg_1v7` (block
  main, CFG 1, 50 steps).

If `W33_CHECK` does not PASS, no G2 clip is generated. A G2 item that fails S3, S4 or its part of S7 does not PASS, and no result of it is interpreted.

## 5. Predictions and what is read (specification v2.2, sections 1 and 2.4-2.6; to be replaced by v2.3)

This is a summary of v2.2 in English. **If it differs from the time-stamped v2.3 of `g2_analyze.py`, the script decides.** Already decided
for v2.3, before any G2 clip exists:

- The review of the rules found that the dose line had no measured point between 0 and 0.25. `scale0125` is that point, so the line
  has six measured points.
- A gate whose opponent falls below the smallest measured scale (0 < lambda < 0.125) counts as untestable.
- v2.3 is time-stamped before any G2 metric is read. The sha256 of the v2.2 script in §1 is a record, not the final one.

All differences are paired with the Base of the same item (same prompts, same seeds). c = spectral centroid.

- Kept share: rho_m(g) = [m(g) - m(Base)] / [m(full) - m(Base)].
- Dose line: the measured points lambda = 0, 0.125, 0.25, 0.5, 0.75, 1, linear in between. The opponent of a gate g is the point with the
  same M3 gain T: the smallest lambda at which the line first reaches T; if T is above all points, the measured point with the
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

All nine conditions are reported for all three checkpoints, whatever the outcome.

## 6. Limits and interpretations

- One training seed per checkpoint, one generation seed per prompt. The confidence intervals cover prompts only.
- Gating at inference shows which steps carry the learned change of a finished checkpoint. It does not show what a training
  run that never touches the other steps would learn; that is E1.
- Base is generated again in every G2 item (300 clips instead of 100), so every comparison is within one job on one card.
- `W33_CHECK` runs on ws2 and with `W29_CTL_s42` only. For ws3 and for the two weak checkpoints the evidence is S3 and the applied-state sha
  on every clip, S4, the pinned state sha256 and the scale facts; S0-S2, S5 and S6 are not repeated there. The three LoRAs have the same
  layout and the two cards are the same model.
- A FAILed item is not rerun automatically. After a hardware or infrastructure failure it may be rerun **once** with the same
  settings; finished clips are reused. (One exception, for `W33_CHECK`: §7.)

## 7. Amendment 1 (2026-12-24, after the first run of W33_CHECK, before any G2 clip)

**What happened.** `W33_CHECK` ran once, on ws2, and ended as FAIL at 2026-12-24T01:31:41Z (152 clips). S0-S3, S5, S7, the cache facts,
`S6_low06` and `S6_high06` were met. The two power conditions of S6, `S6_low06_has_power` and `S6_high06_has_power`, were not. No G2 item
started: no G2 clip and no G2 score exists. All its numbers and its status file are kept, unchanged, in
`phase3/reviews/wave33a/W33_CHECK_attempt1/`.

**Why.** The rule of §4 could not be met, whatever the gate did. With the LoRA on, the sampler and `policy.velocity()` differ by about
1 % even without a hook (relative rms at k = 20 / 30, unhooked `full`: 0.0098 / 0.0114; unhooked Base: 0 / 0). The rule doubled the larger value to a tolerance of
0.0227, which is more than one step of this LoRA changes at all (wrong adapter state: 0.0174 - 0.0205).

**Cause of the 1 %, found by reading the code and not yet confirmed on the real model.** The stock pipeline runs the sampler in a thread
of its own. The autocast setting of PyTorch belongs to a thread, so the bf16 autocast region around the call does not reach the
decoder there: the LoRA products are computed in fp32 in the sampler, and in bf16 in `velocity()`, which the NFT loss uses. The base weights
are bf16 in both, hence the exact 0 for Base. This is the same for every arm that uses this sampler; no earlier result changes.
G2 only samples and never calls `velocity()`.

**S6 from now on** (replaces the S6 paragraph of §4). At k = 20 and k = 30 the arguments of the sampler's decoder call and the calling context
(autocast, inference mode) are recorded. The same call is then repeated outside the sampler, without a hook, with a new empty
cache and with the adapters explicitly on or off. Relative rms between the output inside the sampler and the repeated call:

| Condition | adapters in the state the step must have | adapters in the other state |
|---|---|---|
| `low06`, `high06` (one clip each, both steps) | <= 1e-4 | >= 5e-3 |
| no hook: `full` and Base (one clip each, both steps) | <= 1e-4 | recorded only |

These limits are absolute and do not depend on any measured noise. They were chosen after the numbers above were known: 0 is
expected for the right state, and 0.016 - 0.02 for the wrong one. For the right state the new limit is 100 times stricter than the old one.

Recorded, without a limit for G2: the old comparison with `velocity()`, the calling context, and the old-cache clips.

**Condition for E1.** E1 trains with `velocity()`, so there the 1 % matters. The repeated call is also made under bf16 autocast and compared
with `velocity()`, with the adapters on and off, for all recorded calls. E1 may be deployed only if the largest relative rms is <= 1e-4, that is, if autocast
is the whole difference. Otherwise the cause counts as unknown and E1 is not deployed. This does not affect the PASS of `W33_CHECK`.

**One repetition.** §6 allows a rerun only after a hardware or infrastructure failure, and this was neither. This amendment allows exactly one more run of
`W33_CHECK`, as `W33_CHECK_r2`, with the same checkpoint, prompts, seeds and 152 clips. If it does not PASS, G2 is not run without a new decision
of the project owner. The other checks, their limits, the G2 items (3000 clips, exactly 300 of them `scale0125`), conditions, metrics and
decision rules are unchanged.

**Version of the rules.** v2.3 (§1, §5) was time-stamped on the cluster on 2026-12-24T01:21:11Z
(`hack_theory_20261223/SHA256SUMS_20261224T012111Z_specv23.txt`), before the first run of `W33_CHECK` started. `g2_analyze.py` has the sha256
`e8b1b2c652aed9e678c432ee6efd3421dbed5be3d23f2bd75aaf3fa207814c97`. It replaces v2.2 for every decision.

## 8. E2b (wave 33b): the same recipe trained on another reward head

Written 2026-12-24, before any E2b training or evaluation exists. E2b uses no G2 output. Like G2 these are exploratory
development-set runs. **No test100 evaluation**, no 5090 and no ws4 job.

**Relation to G2.** The G2 result was known before E2b was deployed: the G2 clips and scores were complete at 2026-12-24T04:17Z, and the
decision script gave e1_go = false, so E1 is not run. The E2b predictions are older: `E2B_PREDICTIONS.md` (sha256 in §8.4) was
time-stamped on 2026-12-23T16:51:03Z. This section was committed on 2026-12-24T01:52Z, before any G2 clip existed; it was §7 then.
**No E2b rule was changed because of G2.** Runs, recipe, head, seeds, evaluation, predictions, thresholds and decision rules are the
ones of that commit. After 04:17Z only the section number, this paragraph and tests were changed. The amended reading script
(§8.4) was last changed at 02:46Z. The text of its amendment was changed at 02:55Z and again at 07:03Z, after a third independent review
had passed the script. The 07:03Z change adds notes on how to quote the output and which files to check when the script is fixed by
sha256; no rule, label, threshold or line of code changed. If either file changes again, the change and its reason are named there.

### 8.1 Runs (6 items)

| Item | What | Lane | Priority | Control of the same seed, same card | Base |
|---|---|---|---|---|---|
| `W33_E2B_M0_s42` | training, 200 updates | 1 (ws2) | 986 | `W29_CTL_s42` | |
| `W33_EV_E2B_M0_s42` | evaluation of r200 | 1 (ws2) | 987 | `W29_EV_CTL_s42` | `W29_EV_BASE` |
| `W33_E2B_M0_s43` | training, 200 updates | 1 (ws2) | 988 | `W32_CTL_s43` | |
| `W33_EV_E2B_M0_s43` | evaluation of r200 | 1 (ws2) | 989 | `W32_EV_CTL_s43` | `W29_EV_BASE` |
| `W33_E2B_M0_s44` | training, 200 updates | 2 (ws3) | 990 | `W32_CTL_s44` | |
| `W33_EV_E2B_M0_s44` | evaluation of r200 | 2 (ws3) | 991 | `W32_EV_CTL_s44` | `W32_EV_BASE_ws3` |

Evaluation: D100, k = 0 only, 100 clips, CFG 1, 50 steps, model label `ext:W33_E2B_M0_s<seed>:r200`, the metrics, columns and
PaSST / VGGish / CLAP features of the control evaluation. The column `m3` is the score of the M3 head, as in every other
evaluation. No other head, no other seed, no other checkpoint and no intermediate evaluation.

### 8.2 The only difference from the control

- The training reward is the head `study/checkpoints/M0_best.pt` of the pinned Robust_RM checkout (commit `087c9469...`), sha256
  `7395a7d86366e78168be7b33f34e84ec157cc2709a2a136243323d9b3dd0517c`, instead of M3 (`07e44165...`). The value is the one in the
  published `study/final_configuration.json` and was read from the file on the cluster on 2026-12-24.
- The resolved training configuration of each seed equals that of its control except for `train.ext.reward_head`
  (`tests/test_reward_head.py`, one test per seed). Prompts, prompt order, rollout noise, LoRA initialisation, group size, learning rate,
  c_ref = 0.3 and the memory limits are the same.
- M0 and M3 have the same architecture (2048-1024-512-256-128-1 with batch normalisation, evaluation mode), the same encoders, the same
  preprocessing and one prompt per batch. Only the head weights are exchanged, after the unmodified scorer has loaded and
  checked M3. The sha256 of the M0 file is checked before the first rollout, again in the scoring process, and in the STATUS of the
  finished run. A wrong or missing file stops the item without a retry. A run that reports M3 weights is not accepted.
- **Score scale.** M0 has a smaller spread than M3 (within-prompt standard deviation 0.43 against 0.63 on Base clips) and another
  offset. The recipe uses only the advantage A = (R - mean) / (std + 1e-4) of the four clips of a prompt, so scale and offset cancel. The
  constant 1e-4 changes A by 0.02 % at a typical std and by 0.3 % at the smallest std in the logs of the three controls (0.034).
  |A| is at most sqrt(3), so the clip at 5 never acts. The reward strength is therefore the same. No other part of the training reads
  the raw score.

### 8.3 Records

- `training_log.csv` has the columns of the control. `reward_mean` and `reward_std` are scores of the head the run was trained on, here M0;
  the control logs only its training reward as well, and no second score is added to the loop.
- `val_m3.csv` keeps its name. Round 0 is the shared Base validation with its M3 scores. In later rounds the training head's score is in
  `reward_head_score` and `m3` is empty, so an M0 score is never stored under the name m3. The control has M3 there, so the
  validation curves of the two arms must not be compared.

### 8.4 What is frozen and how it is read

- Predictions and decision rules: `E2B_PREDICTIONS.md`, sha256
  `5d2dfc89a1db95367f1b327f1343f824a2304e063295b06a92da71b021534800`, written before any E2b training. Its labels are computed and
  reported whatever the result is.
- The reading script is being amended after an independent review, before any E2b evaluation exists. The amendment may add readings; it
  does not remove or change a frozen label. The final script and the amendment are fixed by sha256 before the first E2b evaluation is
  read, and if that has not happened the evaluations stay unread.
- Base for seed 44 is `W32_EV_BASE_ws3` (same card as the seed 44 run). The predictions file quotes the seed 44 control relative to
  `W29_EV_BASE`; the 100 Base clips of the two folders are identical files.
- Each seed is read on its own and combined with the preregistered "at least two of three" rule. There is no pooled p value.

### 8.5 Limits

- Three training seeds, one run each, one generation seed per prompt; confidence intervals cover prompts only.
- M0 and M3 belong to one family with the same encoders. The result cannot be generalised to other reward models.
- M0 is not a clean "M3 without robustness training": M0 is the checkpoint of update 210 and M3 of update 300, and both were selected with
  a criterion that includes robustness.
- The official TuneJury head is not tested, so E2b cannot tell whether a preference for darker audio comes from the original model or from the
  fine-tuning that all heads share.
- A FAILed item is not rerun automatically. After a hardware or infrastructure failure it may be rerun **once** with the same settings
  (a training resumes from its last complete checkpoint). A result that looks unusual is not a reason for a rerun.

## 9. G1b (wave 33d): branching audit of the untrained model

Written 2026-12-24, before any G1b clip exists. Exploratory, inference only: no training, no trained checkpoint, **no test100**, no 5090
and no ws4 job. The question, the predictions, the thresholds and the decision rules are in `phase3/docs/g1b/G1B_PREREG.md`. That file,
its analysis script, the script's test and the column map are listed with their sha256 in `phase3/docs/g1b/SHA256SUMS`. This section only
says what is generated and how. If the two texts differ, `G1B_PREREG.md` is right for the reading and this section for the generation.

### 9.1 The item

One item, `W33_G1B_BASE` (type `w33_g1b`, `ext/g1b.py`), lane 1 (ws2), priority 992, 960 clips, 38,400 network evaluations at batch 1.
It is independent of G2 and E2b outputs. All clips use untrained ACE-Step 1.5 Base, guidance 1.0, on one card.

| Kind | Clips | What |
|---|---|---|
| `trunk` | 192 | 48 prompts (`x_dev_000` ... `x_dev_047`) x 4 new seeds that are not in `X06_bonpool`; the evaluation sampler (50-step Euler ODE) |
| `ode` | 576 | per trunk and start level t0 in {0.8, 0.6, 0.4}: 1 completion by the evaluation sampler from the noised trunk |
| `sde` | 192 | trunks 0 and 1, level 0.6 only: 2 completions with independent step noise from the same noised state as the `ode` one |

This layout (version 4) was fixed before any clip existed. Version 3 had 2 trunks and stochastic completions in every cell;
a simulation by the reviewer of the statistics showed that the main test needs more trunks, not more stochastic completions.

- **Noising.** One noise tensor per trunk and level: `x_t0 = (1 - t0) x_0 + t0 eps`. All completions of that state share it.
- **`sde`.** Grid `t_i = 1 - i/100`, start step 40, `h = 0.01`:
  `x_{t-h} = x_t - h [2 v + x_t / (1 - t)] + sqrt(2 t h / (1 - t)) xi`. The last step is noise-free: `x_0 = x_h - h v`. float32.
- **`ode`.** Steps 10 / 20 / 30 to 49 of the evaluation sampler, in its number format (bfloat16) and on its rounded time grid, with a new
  cross-attention cache. Start step 20 is the state at which the `high06` arm of G2 (section 2) hands over from the adapter to Base.
- The network sees t in bfloat16, as in every other clip of this project: 0.8 becomes 0.80078125, 0.6 becomes 0.6015625, 0.4 becomes
  0.400390625. `sde`: each exact time is rounded to the nearest bfloat16 value (largest error 0.001875). `ode`: the evaluation sampler
  computes its whole 50-step grid in bfloat16, which is less exact (largest error 0.0028125, at t = 0.62; 0.001875 from t = 0.6 on), and
  takes its step sizes from that grid. The largest error is recorded per clip.
- All seeds are functions of prompt, trunk, level and branch, so a repeated item gives the same clips.

### 9.2 Checks

| Check | Limit | Where |
|---|---|---|
| S1 restart, real network, 2 prompts: the evaluation sampler, stopped at step 10 / 20 / 30 and continued by the `ode` path, equals the uninterrupted run; same for the 100-step float32 loop | largest latent difference <= 1e-4; time grids identical | in the item, before the first clip; a failure stops the item |
| S2 single `sde` step against the independent score form in float64 | relative error <= 1e-6 | `tests/test_w33_g1b.py` (4.65e-8 on 2026-12-24) |
| S3 `sde` on a Gaussian with known velocity, t0 = 0.8, 100 steps | coefficient 0.932 +- 0.01 and variance 1.005 +- 0.02 of the exact values | `tests/test_w33_g1b.py` (0.93185 and 1.00493) |
| Stamp | the files named above have the sha256 values written in the item file | in the item, before a model is loaded |

S3 also shows a known limit: with 100 steps from t0 = 0.6, the level used here, the completions keep 97.3 % of the exact dependence on the
start state and have 1.011 times the exact variance (93.2 % and 1.005 from t0 = 0.8).

### 9.3 Output

`g1b_per_clip.csv` (960 rows; `kind`, `t_start`, `trunk`, `branch`, `m3`, spectral columns, seeds, sha256), the final latents, the noised
states and the Base velocity at each noised state. The item computes no variance ratio and no verdict. If a clip is missing or a
score is not finite, the item ends with state FAIL; only the file of an item with state PASS may be read. Within-prompt variances of the
evaluation sampler come from the existing Base rows of `X06_bonpool` (32 clips per prompt). They were made on another card; the stamped
rules contain the comparison with the trunks.

## 10. E3 (wave 33e): Audiobox production complexity as the only reward

Written 2026-12-25, before any E3 training step or clip exists. Approved by the project owner on 2026-12-25 (about 10:35, Taiwan time)
with the words 「準備好就部署」, as the answer to the question whether to write the rules and the code for this experiment, have them reviewed
independently, and then run three seeds on the RTX 5090. Exploratory, validation prompts only: **no test100**, no further seed, reward or
model. The question, the predictions, the thresholds and the decision rules are in `phase3/docs/e3/E3_PREREG.md`. That file and its analysis
files are listed with their sha256 in `phase3/docs/e3/SHA256SUMS`. This section only says what is trained and generated and how. If the two
texts differ, `E3_PREREG.md` is right for the reading and this section for the training and the generation.

### 10.1 The arm

Arm `RPC` (`ext/p3e_pc.py`): Diffusion NFT, 200 updates, seeds 42, 43 and 44, with the recipe of the existing arm `R3` (P3E_PREREG.md):
same prompts, seeds of the training clips, rollout, advantage, loss, optimizer, EMA, stop rules, validation and checkpoints. One thing differs:

| Arm | Reward before the advantage |
|---|---|
| `R3` (existing) | z of the mean of z(CE) and z(PQ) |
| `RPC` (new) | z(PC) = (PC - 3.9993314296007156) / 1.3024182818749956 |

PC is another output of the same Audiobox-Aesthetics scorer that already gave CE and PQ. Mean and population standard deviation are those
of the 200 calibration clips of `P3_CAL` (sha256 `bcd1391c...69f4`), the clips that gave every other reward its statistics. No clip is scored
again for this. The code refuses another arm, another seed, a gate, another split than the validation prompts, or another calibration file.

### 10.2 The items

24 items, 8 per seed, all on lane 0 (RTX 5090), priorities 1000 to 1027, behind every open item. One job at a time on the card. The seeds
have the priority 42, 43, 44; stages of two seeds may alternate, because the next stage of a seed starts only after the one before is
registered.

| Item of seed s | What | Starts after | Measured time of the same `R3` item |
|---|---|---|---|
| `P3E_RPC_s_S1`, `_S2`, `_S3` | updates 1-50 | `P3_CAL` and `P3_VALREF`, then one after the other | 5, 16-17 and 19-20 min |
| `P3E_FORK_RPC_s` | copies the state of update 50 into the extension folder and checks it | S3 | below 1 min |
| `P3E_RPC_s_S4` | updates 51-100 | the fork | 34 min |
| `P3E_RPC_s_S5` | updates 101-200 | S4, **without a gate** | 66-74 min |
| `P3E_CK_RPC_s_S5` | 20 validation prompts, raw and EMA weights at updates 125, 150, 175, 200, and Base on the same card | S5 | 8 min |
| `P3E_CK_RPC_s_S4` | the same at updates 75 and 100; description only | S5 | 5 min |

About 2.7 h per seed, 8 h in all. The plateau gate of P3E_PREREG.md section 5 is left out: a gate could only remove the update that is read.
The entry gate and the smoke items of the older arms are left out too: the entry gate judged `R0`-`R2`, and the smoke items tested code that
is unchanged.

### 10.3 Stops and missing seeds

`e3/E3_PREREG.md` section 2 has the full rules and decides if this summary differs from it.

The stop rules of the P3E recipe apply unchanged (non-finite loss or reward component, and the others of `ext/p3_train.py`). A seed stopped
by them is not started again, not replaced by another seed, and not read at an earlier update; the verdict is then NOT_EVALUABLE. The folder
with the record of the stop is not deleted, not moved out of the results directory and keeps `P3E_RPC` and its seed in its name.

Any other failure is technical: memory, disk, node, time limit, or a stop by the launcher (memory, card, deadline, another user on the card,
a request to stop). Such an item may be resumed or repeated with the same seed, configuration and code. That is decided and written down with
the time before the S5 scores of that seed are read, and the repeat is reported. A repeat may carry a suffix (`_r2`). The first complete run is
the result, and each seed ends with exactly one S5 evaluation that is PASS.

No evaluation score of `RPC` is read, and the decision script is not run, until every one of the three seeds either has a finished S5
evaluation or is definitely stopped. Until then only item states, times and memory are looked at.

### 10.4 Known differences to the controls

- The controls `R0` and `R3` were trained and evaluated before this section was written; their results are known. They are not trained again.
- The controls were evaluated on an RTX 5070 Ti, `RPC` is evaluated on the RTX 5090. Every difference that is read is taken against Base
  clips made on the same card in the same item.
- `R0`-`R3` had the entry gate before S4 and the plateau gate before S5. Both were open for the control seeds, so all of them have 200
  updates.
- The controls ran from an earlier source bundle (2026-12-21). The main files that train and score are byte-identical in both: `train.py`,
  `reward.py`, `eval.py`, `eval_common.py`, `common.py`, `algorithms/diffusion_nft.py`, `algorithms/policy.py`, `ext/p3e.py`,
  `ext/p3_train.py`, `ext/p3_math.py`, `ext/p3_reward.py`, `ext/p3_metrics.py`. Files that serve other experiments too have changed since,
  and three of them take part in this arm. `ext/train_variant.py` holds the class the trainer is built on: the changes are options of other
  experiments, each used only when its key is in the config, and one more check that the loaded model is the configured one.
  `ext/p3_eval.py` does the evaluation: `run_ckpt_eval`, which makes and scores the clips here, and the functions of that file it calls are
  unchanged; the changes are in the test100 functions. `ext/run_ext.py` starts every item and gained the handlers of the newer item types.
  `ext/gen.py` and `ext/p3_calib.py` have changed too and are not used by these items. The launcher is a newer one. It now watches
  memory every 0.5 s, counts swapped memory too, and also sets the thread counts of MKL, OpenBLAS and NumExpr to the value of
  `OMP_NUM_THREADS`, which is their default. It stops an item at its requested memory, at 85 % of the card, when the node has less than
  6 GiB free, or on a stop request. So an `RPC` item can end FAIL where a control would have gone on, for example because another user fills
  the node. That is a technical reason in the sense of 10.3.

### 10.5 Checks before the deployment

`tests/test_p3e_pc.py`: the reward is z(PC) and nothing else; the resolved training config equals that of `R3` except for arm, reward and PC
statistics; training in items with the fork equals an uninterrupted run (weights, EMA, optimizer, random state; tested on a shortened chain
of 8 updates that ends with S4, S5 is not in this comparison); the logged gradient diagnostic uses the same reward; a non-finite PC stops the
run; the other arms keep their fingerprints and code records; the items equal the `R3` items in memory, processors and time limits.
On a small stand-in model on the CPU. Peak memory of the same `R3` items on the RTX 5090: 15.4 GB of the card and 9.0 GB of system memory in
the launcher records; the runner itself recorded up to 9.3 GB of system memory.

## 11. F1 and F2 (wave 33f): matched update size, and the reward with its sign reversed

Written 2026-12-26, before any clip or training step of F1 or F2 exists. **Not approved for deployment when this was written.** Nothing
here runs before the project owner has said yes; the approval is quoted, with its time, in the deployment note. Development prompts only
(D100): **no test100**, no further seed, scale, reward or model. The questions, contrasts, thresholds, labels and allowed sentences are in
`phase3/docs/f1f2/F1_MATCHED_SIZE_PREREG.md` and `phase3/docs/f1f2/F2_SIGN_FLIP_PREREG.md`; those files and their analysis code are listed
with their sha256 in `phase3/docs/f1f2/SHA256SUMS`. This section only says what is trained and generated and how. If the texts differ, the
two frozen files are right for the reading and this section for the training and the generation.

### 11.1 The items

Nine items on lane 1 (RTX 5070 Ti, the card type that trained and evaluated every control), priorities 1030 to 1038, behind every open item.

| Items | What | Time limit | Measured time of like items |
|---|---|---|---|
| `F1_INF_s42`, `_s43`, `_s44` | type `w33_eval`, no training: Base, `P2_RSF_base_s` at scale 1, and at 0.742 / 0.512 / 0.873; 300 clips each | 60 min | 1000 clips of G2 in 33-35 min |
| `F1_SHUF_s42`, `_s43`, `_s44` | the same with `SHUF_NFT_s` at scale 1, and at 1.347 / 1.952 / 1.146 | 60 min | as above |
| `FLIP_NFT_s42`, `_s43`, `_s44` | the config of `P2_RSF_base_s` and `reward_sign: {mode: negate}`: 125 updates, then 100 clips | 90 min | 26-27 min |

All adapters are the raw weights at update 125, and each F1 item names the sha256 that the accepted run evaluated. A scale above 1 is new:
condition `scale1_ddd` stands for 1.ddd, between 1 and 2, and is applied by the same code as the smaller scales (section 3).

**Courtesy mode.** These items have `queue: false`. The launcher then submits one only when the card is free and no job of anybody else
waits for it, one at a time, at the lowest Slurm priority. The owner's jobs of another project count as somebody else, although they run
under the same account: a running one takes the card, and a waiting one that is bound to this node, or to no node, holds the item back
(except one whose start time lies after the end of our item, or a CPU job bound to no node that still waits for another job). A waiting job
of another account holds the item back wherever on the partition it waits, unless it only waits for running jobs.
The check is repeated when the job starts. If somebody has begun to wait in between, the job ends without having generated anything
and the launcher marks the item REVIEW. Such an item is started again with the same configuration as `<ID>_r2`, which counts as a technical
repeat.

### 11.2 The reversed reward

`ext/reward_sign.py`. The reward model scores the four clips of a round as always. The advantages are computed from minus these scores.
Nothing else reads the reversed value: raw reward columns, monitoring, validation and D100 scores keep the sign of the model. Two columns are
added to the training log, the mode and the four values that were used. After the run every round is checked again from the log: the value used is
minus the score, and the advantages follow from the value used. A run in which one round fails this check is not PASS. The option is refused
together with any option except `seed` and `rounds`, for DDPO, and in a smoke run.

### 11.3 Stops and repeats

The stop rules of the formal recipe apply unchanged. A `FLIP_NFT` run that the trainer's own checks reject is reported and not repeated. A
technical failure (killed job, machine or disk error, the launcher's memory, card or time limits, REVIEW as in 11.1) may be repeated with
the same seed, configuration and code; the reason is written down before any score of that item is read. One FAIL of an F1 item is not
technical: for one of the first ten prompts, the clips of `matched` and `full` are the same file, for example both silent. It is reported
and not repeated. Each analysis runs once, on the CPU, when all of its items are finished or definitely stopped. Until then only item
states, times and memory are looked at.

### 11.4 Known differences to the controls

- The controls are finished and their results are known. They are not trained or generated again, except for the full arms of F1, which
  test that the evaluation path reproduces the accepted numbers (check C4 of F1).
- The controls were evaluated at the end of their own training item. F1 generates its clips in a `w33_eval` item instead, F2 as the controls
  did.
- The controls ran from earlier source bundles. Their recorded code identity equals that of commits `c902a87` (`P2_RSF_base_s42`),
  `35dfaba` (`P2_RSF_base_s43` and `_s44`) and `9c26580` (`SHUF_NFT`). Between the oldest of these and the code of this wave,
  these files are byte-identical: `train.py`, `reward.py`, `dataset.py`, `inference.py`, `eval.py`, `eval_common.py`, `common.py`,
  `algorithms/diffusion_nft.py`, `algorithms/policy.py`, `ext/score.py`, `ext/devset.py` and the files in `configs/`. Three files that take part have
  changed. `ext/train_variant.py`: options of other experiments, each used only when its key is in the config, and checks. `ext/run_ext.py`:
  handlers and checks of newer item types. `ext/gen.py`: checkpoint names of newer models, and checks. New since then and also used:
  `ext/sft.py` (checks that the generator is the one of the config; for 1.5 Base it changes nothing), for F2 `ext/reward_sign.py`, and for
  F1 `ext/w33.py` and `ext/lora_gate.py`. The resolved training config of each `FLIP_NFT` item equals that of its control except for
  `reward_sign`.
- The launcher is newer than the one of the runs of 2026-12-21 (`P2_RSF_base_s42`), with the consequences described in section 10.4.

### 11.5 Checks before the deployment

`tests/test_f12_items.py`: the nine items against the frozen files (names, arms, scales, pins, seeds, clip counts), the resolved configs
against those of the controls, courtesy mode, and that the copies in `phase3/docs/f1f2/` match their list. `tests/test_reward_sign.py`: the
reversed value, the refusals, a short run on a small stand-in model on the CPU, and that a wrong sign in the log is found.
`tests/test_w33_g2.py`: scales above 1. Peak memory of the same kinds of items on the RTX 5070 Ti: training 10.9 GB of the card and 6.8 GB
of system memory; evaluation 10.4 GB and 9.3 GB.

## 12. S6 (wave 33g): training seeds 45, 46 and 47 of the main NFT comparison

Written 2026-12-31, before any training step of these seeds. The project owner approved these three runs on 2026-12-31, under the
conditions that the reading rules are frozen first, that an independent review has passed before the deployment, and that the owner's other
jobs go first; the deployment note quotes the approval. Development prompts only (D100): **no test100**, no other setting, no seed after 47.
The results of seeds 42 to 44 that were reported on the test prompts stay as they are. The contrasts, labels and allowed sentences are in
`phase3/docs/s6/S6_MORE_SEEDS_PREREG.md`; that file and its analysis code are listed with their sha256 in `phase3/docs/s6/SHA256SUMS`.
This section only says what is trained and generated and how. If the texts differ, the frozen file is right for the reading and this section
for the training and the generation.

### 12.1 The items

Three items on lane 0 (RTX 5090), priorities 1039 to 1041, behind every open item.

| Items | What | Time limit | Measured time of the same item |
|---|---|---|---|
| `P2_Q4_high_weak_s45_u200`, `_s46_u200`, `_s47_u200` | type `train_variant`: the formal NFT recipe on 1.5 Base with `seed` as its only override, 200 updates, then 100 clips of the raw weights at update 200 | 77 min | 37 and 38 min (seeds 43 and 44) |

`seed` sets the start of the adapter, the order of the training prompts and the noise of the training clips. The evaluation uses the same
prompts, captions and generation seeds in every arm. The items run in courtesy mode, as described in section 11.1, on this card.

### 12.2 Stops and repeats

The classes are those of sections 2 and 8 of the frozen file. A run that the trainer's own guards stop because of something the run itself did
is reported by name and not repeated. A score of M3 that is not finite belongs here too, although the scoring process reports it as an ordinary
error without the trainer's "do not retry" mark. A run that fits no class of the frozen file is not repeated and not read until a written
amendment exists. A set-up fault before the first update, a technical failure, or an item that ended without training because
somebody else had begun to wait (it leaves no result folder) may be repeated once as `<ID>_r2` with the same configuration, seed and code, as a
reviewed addition to the plan; the reason is written down before any score of a new run is read. No run is resumed or forced on under its own name.
Before a run is called killed, Slurm must show that its job is gone. Until all three runs are finished or stopped, nobody reads their
development evaluation (`per_clip.csv`, `set_metrics.json` and what is derived from them). Item states, times, memory and training logs may be
watched, but no run is stopped, repeated or left out because of them. The analysis runs once, on the CPU. Before it runs, the prompts, captions
and generation seeds of the new runs are compared with those of Base, as was done for seeds 43 and 44; this check prints no score.

### 12.3 Known differences to seeds 42, 43 and 44

- Seed 42 was trained on an RTX 5070 Ti; seeds 43 to 47 on the RTX 5090. All arms were or will be evaluated on the RTX 5090.
- Seeds 43 and 44 ran on 2026-12-19 from an earlier source bundle. Between that bundle and the code of this wave these files are byte-identical,
  except for line ends: `train.py`, `reward.py`, `dataset.py`, `inference.py`, `common.py`, `eval_common.py`, everything in `algorithms/` that a 1.5
  run uses, `ext/score.py`, `ext/devset.py`, `ext/sampling.py`, `ext/evd_backend.py` and `configs/expr4.yaml`. Files that take part and have
  changed: `ext/train_variant.py` (options of other experiments, each used only when its key is in the config, and a check before training
  that the policy matches the config), `ext/run_ext.py` (handlers and checks of newer item types), `ext/gen.py` (checkpoint names of newer
  models, the ACE-Step v1 model, and checks), `eval.py` (an optional cache path for CLAP) and `ext/collect.py` (one branch for the RTX 5070 Ti
  hosts). New since then and also used: `ext/sft.py` (checks that the generator is the one of the config; for 1.5 Base it changes nothing).
- The recipe fingerprint computed with the old and with the present code is the same, and equals the one recorded by seeds 43 and 44. The same
  holds for the fingerprints that include the seed.
- The launcher is newer, with the consequences described in section 10.4.

### 12.4 Checks before the deployment

`tests/test_s6_items.py`: the three items equal those of seeds 43 and 44 except for the name, the seed, the priority and courtesy mode; the
resolved configs differ only in the seed; the fingerprints; the names used by the frozen script; and that the copies in `phase3/docs/s6/` match
their list. Peak memory of seeds 43 and 44 on the RTX 5090: 11.9 GB of the card and 6.1 GB of system memory.

### 12.5 Corrections to 12.1 and 12.3 (2026-12-31)

Written after the items were deployed (2026-12-31T02:02Z) and before any of the three runs started; no score of them exists. The independent review
of the package found the two mistakes. They are mistakes of this text. The configurations, the code, the frozen rules in `phase3/docs/s6/` and the
deployed bundle are unchanged, so the bundle still carries the uncorrected sentences.

1. **12.1 says that `seed` sets the order of the training prompts. It does not.** The order is a column of the locked training split. It was drawn
   once from the data seed and is the same for every training seed (`dataset.py`, `train_order`; `common.py`, `train_sequence`;
   `ext/train_variant.py`, `_select_train_rows`). `seed` sets the start of the adapter, the noise of the training clips, the training timesteps and
   the forward noise of the NFT loss. So the spread between seeds, and every interval built on it, contains no variation from the prompt order, and
   no text may say that it does. The frozen rules do not say it.
2. **12.3 lists `ext/evd_backend.py` as unchanged. No file of that name exists**, in the old or the new bundle or in any commit. FAD, KL-PaSST and
   CLAP are computed in `ext/score.py` (unchanged) and `eval.py` (named in 12.3 as changed). Two changed files that these runs load or can load
   are missing from the list: `configs/data.yaml` (one key that describes an excluded prompt pool has a new name; it is read only when the split is built, and
   the split is locked) and `ext/estimators.py` (only additions). Neither changes these runs.

## 13. RD1 (wave 33h): which part of the learned reward darkens the music

Written 2027-01-02, before any training step of these runs. The project owner approved the twelve short trainings and the five evaluations on
2027-01-02, for the RTX 5070 Ti cards `ws2` or `ws3`; the deployment note quotes the approval. Development prompts only (D100): **no test100**, no
other arm, no further seed. The question, contrasts, labels, predictions and allowed sentences are in
`phase3/docs/rd1/RD1_REWARD_DECOMPOSITION_PREREG.md` and the request to the trainer in `phase3/docs/rd1/GPU_REQUEST_RD1.md`; these files and the
extraction and analysis code are listed with their sha256 in `phase3/docs/rd1/SHA256SUMS` (sha256 of that list: `e9caeb1d077a5b8cab58ba94c75fd4ce4b9e81e19991c6ad36412e1d2dea5689`).
This section only says what is trained and generated and how. If the texts differ, the frozen files are right for the reading and this section for
the training and the generation.

### 13.1 The items

Eighteen items on lane 1 (`ws2`, RTX 5070 Ti), priorities 1042 to 1059, behind every open item. `queue: false`, so the waiting rule
in force since 2026-12-31 applies: jobs of other lab members come first, and a job of ours steps back while one of them waits.

| Items | What | Time limit | Measured time of the same kind of item |
|---|---|---|---|
| `RD_A_s42` | type `train_variant`: the config of `P2_RSF_base_s42` plus the one key `train.ext.band_reward`; 125 updates, then 100 clips of the raw weights | 90 min | 28 to 29 min |
| `RD1_FIRST_CHECK` | no GPU work: the check of section 13.3 on `RD_A_s42` | 10 min | |
| `RD_B_s42`, `RD_C_s42`, `RD_W_s42`, then the four arms of seed 43, then those of seed 44 | as `RD_A_s42`, each from the finished run of its seed | 90 min | 28 to 29 min |
| `RD50_A`, `RD50_B`, `RD50_C`, `RD50_W` | type `gen_eval`: update 50 of the three seeds of one arm, raw weights, 300 clips | 45 min | 11 to 13 min |
| `RD50_M3` | the same for `P2_RSF_base_s42`, `_s43`, `_s44`; optional, description only | 45 min | 11 to 13 min |

The reward of a clip is `alpha * M3 + sum_b w_b * L_b`, where `L_b` is the level of the clip in band b, from the same waveform that M3 gets. A is the linear band
preference of M3 alone, B is M3 minus it, C is M3 minus its regression on the band levels, and W is another reward on the band levels, chosen to separate
two pictures of the mechanism; the frozen rules define all four. The numbers are copied from `rd1_weights.json` at full precision. Everything else (prompts, order, noise, optimiser, guards, evaluation) is that of the finished
run. This recipe keeps no EMA, so every evaluation is of the raw weights.

### 13.2 What the trainer does in addition

Only when the key `band_reward` is in the config (`ext/rd1.py`, `ext/band_reward.py`, hooks in `ext/train_variant.py`): it writes one row per training clip
(`run/rd1_training_clips.csv`), recomputes reward and advantage of every round in double precision from the row it wrote with the constants of the frozen
analysis and stops if one is off by more than the tolerance, and writes `run/rd1_run.json` and `run/rd1_displacement.json` before the item closes.
`ext/band_reward.py` is the frozen file, byte for byte.

### 13.3 The check after the first training

The request asks that, when the first run has finished, somebody sees that the three `rd1_*` files are registered in `outputs` of its record before
the next run starts. `RD1_FIRST_CHECK` does this without a person, and goes one step further: it lets the frozen extractor and the frozen checks of a
run read that one run, in a process of their own. A log that they would refuse is then found after one training and not after twelve. The item
reports yes or no, names, and the texts of the checks. It reports no reward, level or metric value and gives no label; nobody reads scores because of it. The other
eleven trainings wait for its PASS. If it fails, they do not start, and the reason goes to the writers of the package before anything else is done.

### 13.4 Stops and repeats

The classes are those of the frozen request (section "Failures"). A run that the trainer stops because of a reward that is not finite, a wrong shape, a real miss of the
recomputation, or one of its own guards is reported by name and not repeated; it and the `RD50` item of its arm go to the skip list. A run that was killed, or that ended
without training because somebody else had begun to wait, may be repeated as `<ID>_r2` with the same configuration, seed and code, as a reviewed addition
to the plan; it continues from the last checkpoint (0, 50 or 100), and `continued_from` records this. The reason is written down first, and no
evaluation of the run may have been read. A run that finished is a result, whatever it sounds like. Until all items are finished or on the skip list, nobody reads
the evaluations or listens to single arms. The extraction and the analysis then run once, on the CPU, and the output is published whatever it shows.

### 13.5 Checks before the deployment

`tests/test_rd1_trainer.py`: the configs differ from the finished runs in the one key only (also by the frozen `--config` check); the reward, the advantage and the log against the frozen
functions; stops on bad input; kill and continuation; older items do not see the new code; the order of the items; the check item with good and damaged
records. A run of 125 updates with a stand-in policy was killed, continued, and read by the frozen extractor and by the check item; the check item
refused eight damaged versions of that run and two damaged versions of the package. The code of the trainer was reviewed by somebody who did not write it. This package with the check item is
reviewed in the same way before it is deployed; the deployment note gives the result.
