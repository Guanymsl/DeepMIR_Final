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
- The scientific specification is `GPU_SPEC.md` of the reward-hacking theory notes (v2.1, sha256
  `3bff8efabb2fe4e48064fabb14ac668e3d06eebbe385ebfa41232660e40b8857`). A v2.2 that changes only the decision rules is
  announced. **The rules that count are those in the analysis script (`g2_analyze.py`), whose sha256 must be written down
  before any G2 metric is read.** Runs, conditions, metrics and stored files are fixed here and do not depend on it.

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

- **S0** two runs without a hook: largest waveform difference = the noise floor. "Same" below means not above it.
- **S1** hook with `full` = no hook. **S2** hook with `none` = Base.
- **S3** 50 decoder calls per clip, the time grid, the number of active steps and of new caches as expected (also checked on
  every G2 clip).
- **S5** `low06` and `high06`: a new cache at the switch only = a new cache at every step.
- **S6** inside the sampler, at k = 20 and k = 30, the decoder output equals `policy.velocity()` at the same x_t and adapter
  state (relative rms <= 0.01, or twice the difference seen without a hook if that is larger).
- **S7** scale 0 = Base, scale 1 = `full`; 0.25, 0.5 and 0.75 differ from `full` and from each other; the sha256 of every
  applied LoRA state is recorded.
- **S4** is part of the G2 items: mean M3 of `full` on D100 against the evaluation that already exists. `W29_CTL_s42` was evaluated on
  the same card type: difference <= 0.001. The weak checkpoints were evaluated on the 5090: only the same sign of
  M3(full) - M3(Base) is required, and the difference is reported. The existing 5090 Base value is `X01_cfg_1v7` (block
  main, CFG 1, 50 steps).

If `W33_CHECK` does not PASS, no G2 clip is generated. A G2 item that fails S3 or S4 does not PASS, and no result of it is interpreted.

## 5. Predictions and what is read (from the specification, v2.1)

rho_m(g) = [m(g) - m(Base)] / [m(full) - m(Base)]; sigma_m(g) compares gate g with the scale line at equal M3 gain.

- **H1** the darkening comes mainly from the high-noise steps: rho_centroid(low06) < 0.5 and rho_centroid(high06) > 0.5.
- **H2** rho_centroid(low04) <= rho_centroid(low06) <= rho_centroid(low08).
- **H3** rho(low06) + rho(high06) is compatible with [0.7, 1.3].
- **H4** at equal M3 gain, low06 darkens less than plain scaling: sigma_centroid(low06) < 1.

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
