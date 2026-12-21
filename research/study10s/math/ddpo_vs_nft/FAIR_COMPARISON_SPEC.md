# FAIR_COMPARISON_SPEC: 10-s DiffusionNFT (A3) vs DDPO (A1)

Purpose: define what must be equal, what is tuned per method, what is reported, and how a learning rate is selected,
so that a 10-s A3-vs-A1 result describes the two methods under stated conditions. It is not a statement about which
method is better.

Mechanisms and derivations: `DDPO_VS_NFT.md` (§ numbers below refer to it). Real-log numbers: `REAL_CHECK.md`
(30-s, old RM; descriptive).

**Study scope: instrumental-only.** Both arms train on **`train_instr`** and are evaluated on **`dev_panel_instr`**.
- `train_instr`: 1314 prompts = the policy_train prompts that `instrumental_filter_v2` (`code/instrumental_filter.py`,
  deployed sha256 f9a83b7c…) classifies as not requiring voice. Ids sha256 prefix 0999dc1c8184a83f.
  (v1 values, superseded: 1335 prompts, ids 72708e1c15c11bf7.)
- `dev_panel_instr`: 20 prompts. Ids sha256 prefix 054ff506e154c39a.
- `dev_screen_instr`: 78 prompts (v2; v1 had 80), used for lr screening only. Ids sha256 prefix a41683cc915bb474.
- Definitions: `data_private/instrumental/v2/study10s_instrumental_splits_v2.json` (private; public hashes in
  `results_public/SPLITS_MANIFEST_instr_v2_public.json`).
- Conditioning: `instrumental = true` and `lyrics = '[Instrumental]'` for every rollout and every evaluation clip.

Status markers: **[REQ]** requirement of this spec · **[GAP]** the current code or configs, as read on 2026-12-15, do
not yet satisfy it. I did not edit them; the owner must resolve each gap before launch.

---

## 1. Held equal across A3 and A1 [REQ]

| item | value | how to verify |
|---|---|---|
| base model | same ACE-Step checkpoint | `base_checkpoint_sha256` in both manifests (`TemporalDiffusionNFT/scripts/train.py:425`) |
| reward model | same frozen team RM; whole-clip scalar via the study10s reward bridge | RM freeze file + checkpoint sha256 identical in both manifests |
| training prompts | **`train_instr`** (1314, v2), same schedule `randperm(seed)` (`train.py:420`) | `prompt_sha256` (`train.py:426`) identical and equal to the train_instr manifest hash |
| conditioning | `instrumental = true`, `lyrics = '[Instrumental]'`, duration 10.0 | resolved configs |
| sampler grid | 50 steps, shift 1.0, guidance 1.0 (conditional, CFG off) | resolved configs |
| group / timesteps | G = 4 samples per update, J = 4 timesteps per sample | resolved configs |
| seeds | same training seed(s). This makes the prompt order (`train.py:420`), rollout seeds (`train.py:629`), timestep indices (`train.py:669-673`) and LoRA init (`generator.py:21`) identical between arms | manifests; first-update prompt id and timestep indices in both logs |
| adapter | LoRA r8, α8, dropout 0, on q/k/v/o, init seed = training seed | resolved configs |
| optimiser | AdamW, weight decay 0.01, torch default β = (0.9, 0.999) and ε = 1e-8; grad-norm clip 1.0 | `train.py:421`; resolved configs |
| sample budget | same rollout count: screen 160 updates = 640 rollouts; any extension equal for both arms, pre-declared | `generated_samples` in the logs |
| milestones | adapter state saved at updates 80 and 160 (and the final update), both arms | state files |
| GPU type | **one GPU type** for every run of a comparison (TRAINING_PREP §4: RTX 5070 Ti). The DDPO/NFT time ratio depends on GPU type: 1.168 on RTX 5090 vs 1.103 on RTX 5070 Ti (`REAL_CHECK.md` §B) | GPU name logged per run; reject mixed-type comparisons |
| software | same trainer tree (VERSION / sha), same torch / CUDA | manifests |
| evaluation | same generator (stock 50-step ODE, guidance 1, `gen10.py`), same eval seeds `seed_for("study10s", …)` (different from training seeds), same prompts (**`dev_panel_instr`**), same scorer versions, same collapse guards | eval manifests |
| inference cost | identical by construction: 50 NFE, LoRA r8, one branch | report anyway |

[GAP] Prompt pool. `train/configs/nft_10s.json:33` and `train/configs/ddpo_10s.json:33` set
`"prompt_pool": "policy_train"` (2663 prompts, including voice prompts). `train/train10.py:91` asserts
`prompt_pool == "policy_train"`. `train.py:417` loads `gcca_experiment/data/manifests/prompts/{prompt_pool}.json`, and
no `train_instr.json` exists there. As read, training would **not** use train_instr.

[GAP] Evaluation split. `code/gen10.py:160` accepts only `--split dev_panel | dev_screen` (the v1 splits). It does not
accept the `_instr` splits.

[GAP] Screen size. TRAINING_PREP §4 screens on the first 96 dev_screen prompts (`--max-prompts 96`), but
`dev_screen_instr` has 80.

---

## 2. Method-intrinsic settings: kept at their defaults, reported, not equalised [REQ]

| A3 (NFT) | A1 (DDPO) |
|---|---|
| nft_beta 1, adv_clip 5, reference_coefficient 1e-4 on velocity MSE | ddpo_passes 2, ddpo_clip 1e-4 (per-element mean log-ratio), ddpo_kl_beta 0.04 on transition KL |
| ODE rollouts from the EMA old policy, decay min(0.5, 0.001·update) | Flow-SDE rollouts, noise level 0.7, from the current policy |
| 1 AdamW step per update | 2 AdamW steps per update (same batch) |

Reasons [PROVEN in `DDPO_VS_NFT.md`]:
- These are part of what each method *is*.
- Their reference terms are different quantities (§6.1). Equalising the coefficients would need an unverified
  conversion: DDPO β_KL = 9.0e-4 or NFT λ = 4.4e-3 under a step-uniform assumption.
- Neither the steps per update nor the training sampler can be matched without changing a method.

**Reference constraint (Study 6) [REQ].**
- DDPO's transition KL and NFT's reference velocity MSE are **not the same quantity**.
- Per DDPO record, KL = κ_k·(velocity MSE at that SDE state), and this relation is exact (§6.1).
- Between the logged aggregates **there is no valid conversion**. It would need (A1) the same state distribution and
  (A2) a flat per-step deviation profile; neither is verified. The factor can lie anywhere in [0.0037, 14.0] × κ̄.
- Therefore: never compare raw `reference_deviation` across arms. In the 10-s study it holds the KL for A1
  (`train/train10.py:165-171`) and the velocity MSE for A3. Use the common probes of §5.

---

## 3. Tuned per method: learning rate [REQ]

- **Grids** (pre-declared, 3 points each, the same tuning budget):
  - A3: 1e-5 / 4e-5 / 1e-4;
  - A1: 1e-4 / 3e-4 / 6e-4.
- **Screen conditions**, identical for both arms:
  - training seed 42 and one GPU type;
  - 160 updates (640 rollouts) per run;
  - milestones at 80 and 160;
  - scored on `dev_screen_instr` (never on `dev_panel_instr`, which is reserved for evaluation), with the same eval
    seeds and guards.
- **Why the grids differ** [PROVEN, §5]:
  - AdamW's step is ≈ lr·m̂/√v̂. It does not depend on gradient scale except through ε. So the 17–20× gradient-norm
    gap (`REAL_CHECK.md` §A) is not a reason for different lrs.
  - The real reasons are: 2 steps vs 1 per update; different gradient SNR; different internal brakes (PPO clip vs
    proximal term); and ε damping (≥ ≈ 5–7 % for DDPO, < 0.5 % for NFT).
  - So lr values are not comparable across methods. Each method gets its own screen.
- **Edge-of-grid rule.**
  - If the selected lr is the largest grid point and its run is moving, or the smallest and all smaller are absent,
    report "selected at grid edge".
  - Do **not** extend the grid after seeing scores. An extension requires a new pre-registration with its own hash,
    and both methods get the same number of extra points.
  - If A1 has 1e-4 and 3e-4 both NOT_MOVING, report this first and do not enlarge the grid (TRAINING_PREP §4).
- **Do not transfer** an lr from the 30-s study or from the other method.

---

## 4. Selection rule, fixed before any result [REQ]

1. **Freeze first.** Before the first screening run starts, write a PREREG file listing the sha256 of:
   - this spec;
   - `train/screen_rules.py`;
   - the resolved configs of all 6 runs;
   - the RM freeze file;
   - the guard margins (numeric values);
   - the train_instr / dev_screen_instr / dev_panel_instr manifests.

   Commit or timestamp the PREREG before any log exists. Nothing in this list may change afterwards; a change means a
   new PREREG and all runs redone.
2. **Per-run flags.** Apply `screen_rules.flags` exactly as frozen: ABORTED, TOO_SHORT, INCOMPLETE, MISSING_METRIC,
   NOT_MOVING, UNSTABLE.
   **Guard results must be passed explicitly** (`guard_ok` present for every run). A run whose guard result is missing
   is ineligible. screen_rules v2 / v2.1 already does this (fail-closed); write the rule into the PREREG as well.
3. **Per-method selection.** For each method separately, run `screen_rules.select_lr` on its own three runs:
   - the metric is the mean paired ΔRM vs A0 on dev_screen_instr, paired by prompt and eval seed;
   - every moving run whose paired 95 % CI of (best − run) includes 0 is tied with the best; take the smallest lr
     among the best and all tied runs (screen_rules v2 / v2.1);
   - if every run is NOT_MOVING, select none and report it.

   One method's results never influence the other method's choice.
4. **No other inputs to selection.** Panel scores, listening, other metrics and the other arm play no part.
5. **Secondary, symmetric deviation report** (not used for selection unless the PREREG says so). For every screening
   run, report:
   - D_probe and KL_probe from §5, at milestones 80 and 160;
   - ‖θ − θ₀‖/√P.

   These put both methods' movement on one scale, because each arm's own NOT_MOVING / UNSTABLE thresholds are in
   different units (§7, item 3).
6. **Evaluation.** Only the two selected adapters (plus A0) go to `dev_panel_instr`. The panel analysis plan is
   pre-registered separately. Report "no lr moved the policy" outcomes as such.

---

## 5. Reported for every run and for each method's selected run [REQ]

**Compute and budget:**
- rollouts (`generated_samples`), updates and AdamW steps (A1: 2 per update, `optimizer_updates`);
- rollout NFE = 50 × G × updates (both arms);
- training forward/backward counts. Use the trainer counters for A3. A1's counters are `None` (`train.py:272-283`),
  so report them analytically: per update, A3 48 fwd + 16 bwd and A1 64 fwd + 32 bwd (§7);
- wall-clock: training loop and evaluation separately;
- **GPU-minutes**, with the GPU type;
- per-phase timers: `time_rollout`, `time_reward`, `time_credit`, `time_forward_backward`, `time_optimizer`
  (`train.py:254-269, 725`);
- peak VRAM;
- inference cost per clip: 50 NFE, one branch, LoRA r8.

**Movement, on common scales:**
- **D_probe**: avg over a fixed probe set of (x0, t, ε) of avg_e(v_θ − v_ref)². Same probes for every adapter of both
  arms; probe x0 drawn from A0 samples of train_instr prompts. Pre-declare the probe set and its seed.
- **KL_probe**: Σ_k κ_k·avg_e(v_θ − v_ref)² on fixed SDE probe trajectories (same initial noises and SDE noises for
  every adapter).
- **‖θ − θ₀‖/√P** at the milestones.

**Movement, per-arm native diagnostics** (descriptive, not comparable across arms):
- A3: `reference_deviation`, `saturation_ratio`.
- A1: `ddpo_reference_transition_kl` (also per step index k with κ_k), `ddpo_clip_fraction`,
  `ddpo_ratio_outside_fraction`, `ddpo_first_pass_logratio_max`, `ddpo_rollout_parity_max` (`ddpo.py:165-176`).
- Both: gradient norm. For A1 the logged norm covers the last pass only (`ddpo.py:155, 173`).
- A1's logged KL averages records from both passes, each taken *before* that pass's step (`ddpo.py:110, 147, 166`). It
  therefore lags the saved adapter by one step; KL_probe on the saved adapter does not have this lag.

**Outcome curves on two x-axes:** reward vs rollouts **and** reward vs GPU-seconds (same GPU type). **Equal rollout
counts ≠ equal compute.** At 30 s, DDPO took 1.10–1.20× the time per update. In DDPO's time for 640 rollouts, NFT made
706–748 (`REAL_CHECK.md` §B). The 10-s ratio must be measured, not assumed.

**Training-vs-evaluation sampler:** A1 trains on SDE samples but is evaluated with the ODE; A3 trains and evaluates on
ODE samples (§3.1). State this next to every result.

---

## 6. Matched-strength analysis (secondary, no extra training) [REQ if reported]

- From the 6 screening runs, plot the dev_screen_instr ΔRM against D_probe (and against KL_probe) at milestones 80/160,
  per method.
- Report each method's reward at **matched D_probe** only where both methods have points bracketing that value (log
  interpolation in lr). No extrapolation.
- This answers "at equal functional movement" and complements the primary "each at its own selected lr" comparison.
  Neither is a ranking by itself.
- Optional (GPU, pre-declared before any screening result): one extra run per method at the lr that log-interpolates
  to a pre-declared common D_probe target at update 160.

---

## 7. Consistency with `train/screen_rules.py`: disagreements (reported; file not edited)

**Status update (2026-12-15, after this section was written):** these points refer to screen_rules v1. screen_rules
v2 / v2.1 resolves items 1, 2, 4, 5, 6 and 8 in code; item 3 needs the common-scale report of §4.5; item 7 (A1 branch
on real logs) is still open. See `train/TRAINING_PREP.md`, v2 revision.

1. **Docstring vs code** (`screen_rules.py:17-18` vs `:101-103`). The docstring says "a NOT_MOVING run is chosen only
   if every run is NOT_MOVING (then report ... instead of picking one)". It contradicts itself: is one chosen or not?
   The code never selects a NOT_MOVING run and returns `selected: None`. That matches TRAINING_PREP §4 ("全部
   NOT_MOVING → 回報…不硬選"). This spec follows the code.
2. **Missing guard result counts as passing** (`:97`, `r.get("guard_ok", True)`). A run with no guard evaluation is
   eligible. This spec requires `guard_ok` to be explicit and treats a missing one as ineligible (§4.2).
3. **Thresholds are in different units for the two arms** (`:6-12, 28-33, 62-76`).
   - A3 uses velocity MSE: NOT_MOVING is relative (last-20 < 1.2 × first-20) and UNSTABLE is > 0.02.
   - A1 uses transition KL: NOT_MOVING is absolute (KL < 2e-4 and clip == 0) and UNSTABLE is KL > 0.02 or clip > 0.5.
   - The shared abort 0.05 (`train10.py:165-171` puts the KL in the same field) applies to both.
   - Under the unverified step-uniform conversion (κ̄ = 0.111), KL 0.05 / 0.02 / 2e-4 correspond to velocity MSE
     0.45 / 0.18 / 1.8e-3. A1's abort and UNSTABLE limits are therefore ≈ 9× looser than A3's.
   - TRAINING_PREP §3 already notes that the A1 limits are 30–70× above healthy 30-s KL.
   - No conversion is valid (§2), so the flags are not symmetric. The common-scale report of §4.5 is required
     alongside them.
4. **Tie-break looks only at best vs runner-up** (`:107-113`). A third, smaller lr that is statistically tied with the
   best is not considered. Acceptable if pre-registered as is. Note it in the report.
5. **TOO_SHORT** (`:56-58, 98`, fewer than 40 rows → ineligible) is not described in the module docstring or in
   TRAINING_PREP. Harmless for 160-update runs, but it should be listed in the PREREG.
6. **First-20 window includes update 1.** For A3 the update-1 deviation is 0 (B = 0 at init), so the first-20 mean is
   ≈ 0.95 × floor. The relative NOT_MOVING threshold is then effectively ≈ 1.14 × floor rather than 1.2 ×.
   Real 30-s data (`REAL_CHECK.md` §F) still flag 26 of 28 A3 lr-1e-5 trajectories as NOT_MOVING. Minor; note it.
7. **A1 branch never checked on real data.** The 30-s exports have no KL or clip columns, so the 2e-4 threshold rests
   only on the summary numbers quoted in the docstring (`REAL_CHECK.md` §F, NEGATIVE).
8. **Split names.** The docstring and TRAINING_PREP say "dev_screen"; this instrumental-only spec uses
   `dev_screen_instr` (§1 gaps).

None of these was edited. Items 1, 2, 5 and 8 can be settled by the PREREG text without code changes. Item 3 needs
the common-scale report.

---

## 8. Pre-launch checklist [REQ]

- [ ] §1 gaps closed: training on train_instr (1314, v2; hash matches); `gen10.py` accepts dev_screen_instr /
      dev_panel_instr; screen size fixed at the 78 v2 prompts.
- [ ] `instrumental = true` and `lyrics = '[Instrumental]'` in every resolved config and eval manifest.
- [ ] Same GPU type for all 6 screening runs and all compared runs; GPU name logged.
- [ ] PREREG with sha256 list written and timestamped before the first run (§4.1), including explicit `guard_ok` and
      TOO_SHORT.
- [ ] Probe sets for D_probe / KL_probe fixed and hashed (§5).
- [ ] DDPO per-record logging of step index k and κ_k (or KL/κ_k) enabled, or the gap stated in the report.
- [ ] Analytic A1 pass counts in the report (counters are `None`).
- [ ] Results described as conditions + mechanisms, on both x-axes. No "better" claim from one seed.

Context only (not a ranking): the 30-s seed-46 comparison (`rm_robustness_2026-12-14/ddpo_s46/DDPO_S46_RESULTS.md`)
used equal rollouts and per-method lrs from different screening seeds. This spec makes compute reporting, same-seed
per-method screens and a pre-registered rule explicit for 10 s.

---
**主 session 附註(2026-12-15,instrumental_filter_v2 之後):**本文中 dev_screen_instr = 80、train_instr = 1335 的數字是 filter v1 的值。現行 v2 為 dev_screen_instr 78(雜湊 a41683cc…)、train_instr 1314(雜湊 0999dc1c…)。§7 列出的 screen_rules 差異已在 screen_rules v2 / v2.1 處理，見 train/TRAINING_PREP.md 的 v2 修訂;第 7 點(A1 分支未用真實 log 驗證)仍待 A1 smoke。
