# Wave 29: method pilots against M3 reward hacking (pre-registration)

Written 2026-12-22 (~21:30 TW), wave 29. No wave-29 record exists at this point: no anchor table, no training round, no
generation, no score and no probe value of any item named in §10. Design source: `notes/math_analysis_20261222/
MATH_RESULTS.md` (§ "Pilot 設計", §Q3, M7, M8) and `notes/cpu_analysis_20261222/CPU_ANALYSIS_RESULTS.md` (K1-K10).
Nothing in this document may change after the first wave-29 record is written; the one exception is a dated amendment
appended at the end that states it was written after results, and such an amendment is descriptive only.

All evaluation is on the development set D100 (`X00_devset`, 100 prompts, MusicCaps references). test100 is not
generated, scored or opened by any wave-29 item.

## 1. Questions and hypotheses

Background (CPU analysis K1-K10): original DiffusionNFT with the M3 reward moves 1.5 Base in 14 of 14 spectral /
dynamic / temporal features. The audio gets darker (centroid, HF energy above 4 kHz, rolloff85 down), louder (LUFS up)
and more compressed (crest down), the fade-out disappears, and within-prompt diversity drops. ΔFAD tracks loudness,
crest and HF. M7 of the math review predicts that only methods that change the *direction* of the update (not its size)
can leave the reward-vs-damage ray.

- **RQ-A (Pilot A, E1 Lagrangian spectral constraint):** with a primal-dual constraint that keeps the paired rollout
  centroid at no more than ε below Base, does NFT keep its M3 gain while darkening less per unit of M3 than the
  same-seed, unconstrained control?
- **RQ-B (Pilot B, FOA, feature-orthogonalized advantage):** if the within-group centroid component is removed from the
  M3 reward before the group advantage, does the centroid slope (Δcentroid / ΔM3) improve against the same control?
- **H_A, H_B (primary, both pilots):** the centroid slope improves by ≥ 30 % against the same-seed λ ≡ 0 control, with
  ΔM3 ≥ 0.2 (§5.1).
- **H_disp (stated explicitly; the competing explanation):** the constraint or the projection does not remove the hack,
  it moves it. Per unit of M3 gained, the method moves *more* than the control along the other hack axes: louder, more
  compressed, fade gone, less diverse. Test in §5.4. A pilot that improves the centroid slope but supports H_disp is
  not a success.
- **RQ-P (probe, a measurement, not a decider):** how sensitive is the drift-bank metric Y to random parameter
  directions with DDPO s42's per-module norms, compared with DDPO's own displacement? This gives the isotropic baseline
  that the XM results need (§7).

## 2. Arms (one column differs)

All training arms use the same recipe: original DiffusionNFT on ACE-Step 1.5 Base. LR 1e-4, 1 prompt × 4 rollouts per
round, 200 updates, no EMA, M3 reward, reference coefficient c = 0.3 (the `P2_REF_dose03_s42` recipe; MATH_RESULTS
"c=.3"). The same YAML keys, code path, lane and node type (ws2, RTX 5070 Ti) are used for every arm. The only
difference is the override `spectral_constraint`:

| arm | `spectral_constraint.mode` | reward used for the advantage |
|---|---|---|
| CTL (λ ≡ 0 control) | `control` | raw M3 (the hook only logs the rollout centroids) |
| FOA (Pilot B) | `foa` | M3 residualized on the rollout centroid within the group (§3.2) |
| LAG (Pilot A) | `lagrangian` | M3 + λ_r · f / mean(f_B) with the dual update of §3.1 |

- `tests/test_w29_pilots.py::test_pilots_differ_from_their_control_only_in_the_intended_column` checks this. Per
  seed, the three YAMLs are identical except id / question / requires_pass / dependencies / priority. The resolved
  train sections differ only in `train.ext.spectral_constraint`. Apart from that column they are the plain c = 0.3
  recipe.
- `test_control_run_trains_exactly_like_the_plain_recipe` checks the control: it produces the same LoRA, rewards and
  advantages as the recipe without the hook.
- There is one control per seed (s42, and s43 / s44 if replicated). It is shared by A and B. It runs on the same lane
  and node type in the same window. The existing s42 dose ray is reference only, as MATH_RESULTS requires.

## 3. Methods (implementation: `ext/w29.py`, hooked into `ext/train_variant.py`)

### 3.1 Pilot A: Lagrangian constraint, paired Base anchor

The problem is: maximize E[R] subject to E[f] ≥ (1 − ε) E[f_B]. Here f is the spectral centroid of a rollout, computed
on the channel mean with the formal `eval.spectral_metrics` settings. f_B is the centroid of the *same* rollout from
Base: same train prompt, same rollout seed, initial adapter.

- **Anchor table.** Item `W29_BASEF_s<seed>` generates the anchor table through the trainer's own rollout call
  `policy.sample(prompt, [seed], old=True)`, for every round r and slot k. It runs with the reference adapter (LoRA B =
  0) and the trainer's prompt / seed schedule (`C.seed_for("expr4_train", …)`), on ws2, the card of the trainings. It
  writes `base_features.csv` and `BASEF.json` with a sha256 pin.
- **Pairing checks.**
  - The trainer refuses an anchor whose STATUS is not a real PASS, whose sha differs, or whose seed / group size /
    sample ids / per-row seeds differ from its own.
  - At round 1 the policy *is* Base, so the paired displacement g_1 must be ≈ 0. If |g_1| > 0.02, the run stops with
    `W29_STOP.json` (rule `anchor pairing`) before any update.
- **Paired displacement of round r.** g_r = Σ_k f_{r,k} / Σ_k f_B,{r,k} − 1, over the clips whose centroid is finite.
- **Reward used.** R_used = R + λ_r · f / mean_k(f_B,{r,k}). A NaN centroid is replaced by the batch mean; the count is
  logged. λ is in units of M3 per unit of relative centroid. The group z-score advantage is then computed on R_used
  exactly as before.
- **Dual step (after the update of round r).** λ_{r+1} = max(0, λ_r + η (−ε − g_r)). A NaN g holds λ.
- **Parameters.**
  - λ_0 = 0, η = 0.5, ε = 0.05.
  - λ_max = 100: if λ > λ_max the run stops with `W29_STOP.json` and is a negative result.
  - η is "small" in the sense of MATH_RESULTS. With g ≥ −1 the step is at most 0.475, so λ ≤ 95 after 200 rounds and
    the λ > 100 rule cannot fire in a 200-round run. It is kept, implemented and tested as specified, and it acts as a
    configuration guard.
  - The scale (rough prior, not measured; it only motivates η): if the within-group sd of f / mean(f_B) is ≈ 0.2
    and that of M3 ≈ 0.3, the constraint term reaches the size of the M3 term at λ ≈ 1–2. With the control's drift
    (dose03 validation centroids: ≈ −26 % against VAL20 Base at r200), a violation of 0.1 sustained for 20–40 rounds
    is enough to get there. The logged λ, g and rewards give the measured scale afterwards.
  - These are the only values used. No sweep.
- **Logging.** Every round logs λ_used, λ_next, g, f, f_B and R_used. `verify_run` re-derives R_used, g, λ_next and the
  advantages from the logged columns, and checks that the λ chain is consecutive and that λ is restored on resume.
- **Why the anchor is not R4 (reconciliation 1).** MATH_RESULTS anchors the bound at the D100 reference centroid R4,
  on the premise that the reference is darker than Base ("tilt −21.2"). Measured on D100:
  - R4 = 1801.4 Hz (sd 1022) against D100 Base 1752–1755 Hz, so the reference is +2.7 % *brighter* in centroid. The
    tilt premise is about spectral slope, not centroid.
  - VAL20 Base (the training-prompt distribution) is 1645 Hz.
  - R4 is a D100 statistic. Training prompts have no per-prompt reference, and a constant anchor would add the
    between-prompt centroid spread (relative sd ≈ 0.4 per round) to g.
  - min(0, R4 − Base) = 0, so "do not penalize legitimate darkening below Base" gives the anchor = Base.
  - The paired Base anchor with tolerance ε is the per-prompt version of that bound.

  The design criterion "centroid ≥ R4" is unattainable even for Base, so it is reported only (§5.2).

### 3.2 Pilot B: FOA, single-feature within-group projection

Inside each group of G = 4 rollouts:

- **Projection.** Let f_c be the centred rollout centroids and R_c the centred rewards. Then β = ⟨R_c, f_c⟩ / ‖f_c‖²
  and R_used = R − β f_c.
- **Orthogonality.** By construction ⟨f_c, R_used − mean⟩ = 0. The z-scored advantages are therefore orthogonal to
  the observed centroid in every group. Tests: `test_foa_orthogonality_by_construction`, with 500 random groups
  checked to 1e-9, idempotence, and an orthogonality check on the advantages; plus the logged columns of
  `test_foa_run_logs_orthogonal_rewards`.
- **Skips.** If any centroid is non-finite or ‖f_c‖ ≈ 0, the group is not changed (`sc_foa_skipped = 1`).
- **Why one feature within the batch (reconciliation 2).** With 1 prompt × 4 rollouts, residualizing on 3 features
  (centroid, HF, rolloff) inside a group leaves 4 − 1 − 3 = 0 degrees of freedom: R_used ≡ const and the advantage
  vanishes. The two candidates were:
  - **Coefficients from a trailing window of batches.** This needs a window length, a new hyperparameter that this
    wave may not sweep. β would lag the policy (off-policy). It would also mix the between-prompt relation into a
    within-prompt correction, since every batch is a different prompt.
  - **One feature within the batch.** This leaves 2 dof, is exact per batch, needs no hyperparameter and has no lag.

  We choose the second. Centroid is the feature: it is the primary endpoint's axis and the feature with the largest
  hack displacement (K1-K10). HF and rolloff are not residualized; they are measured as flags (§5.3).
- **Pre-registered signal loss.** Under no relation between R and f, simple regression with n = 4 removes on average
  1 / (n − 1) = 1/3 of the centred reward variance (Monte Carlo in `test_foa_skip_and_null_signal_removal`). The
  logged `sc_foa_removed` is reported against this 1/3 null.
  - A mean clearly above 1/3 means M3 is coupled to the centroid within prompt.
  - A ΔM3 < 0.1 stop means the projection removed the usable signal (MATH_RESULTS Pilot B).

### 3.3 Control

`mode: control` runs the same hook and logs f, but R_used = R. Code record: the three arms record `ext/w29.py` plus the
spectral code (`eval.py`, `eval_common.py`). Items without the override record none of them, and their behaviour is
unchanged (§9).

## 4. Evaluation (D100 only)

- **Evaluation items.**
  - `W29_EV_BASE`: Base, k = 0 / 1.
  - `W29_EV_<ARM>_s<seed>`: r200, k = 0 / 1.
  - The s42 control item also scores r050 / r100 / r150 at k = 0, for the matched-M3 interpolation of the Pilot A
    design criterion.
- **How they run.** All on lane 1 (ws2, RTX 5070 Ti), the card of the trainings and of the anchor table, with the Base
  evaluation on the same card. `dev_n: 100`, cfg 1, 50 steps.
- **Metrics in the evaluation items.** M3, CLAP (report only), KL-PaSST, FAD (VGGish, D100 references), spectral
  metrics, and the VGGish embeddings that FAD needs.
- **Added by the gate item (`w29_gate`).**
  - Audiobox CE / CU / PC / PQ per clip.
  - The CPU features of `cpu_analysis/features.py`: centroid, rolloff85, HF > 4 kHz ratio, integrated LUFS
    (BS.1770), crest dB.
  - fade5 = RMS(last 5 s) / RMS(whole clip).
  - **MuQ diversity:** 1 − cos between the k = 0 and k = 1 clips of each prompt, using MuQ-MuLan-large in the
    robust_rm venv (the `muq` import and a CPU run were checked on the lab host).
  - **Pre-registered fallback** if MuQ fails at run time: the same cosine distance on VGGish frame means, labelled
    `vggish_mean_fallback`. If neither is available, the diversity flag counts as raised.
- **Statistics.**
  - Unit: prompt; 100 shared prompts are required (≥ 90 or the gate FAILs).
  - Per-prompt k = 0 values for the non-diversity endpoints.
  - One paired prompt-cluster bootstrap per gate: B = 2000, seed 2029000 + seed, the same draw for every statistic.
    FAD is recomputed per draw from the resampled clips and references.
  - All bounds are one-sided 95 %. Point estimates are reported, never decisive.

## 5. Endpoints and decision rules (per pilot, per seed, against the same-seed control C; X = method, B = Base)

### 5.1 Primary (H_A, H_B; Q3 "主要終點不變")

- **Slope.** slope_a = (cent_a − cent_B) / (M3_a − M3_B) for a ∈ {X, C}, and improvement = 1 − slope_X / slope_C.
- **Primary met** iff all of:
  - ΔM3_X ≥ 0.2;
  - slope_C < 0 (the control darkens; otherwise there is nothing to improve);
  - improvement ≥ 0.30;
  - its one-sided 95 % lower bound > 0.
- The HF > 4 kHz slope improvement is the second half of Q3's "centroid/HF slope". It is computed the same way and
  reported. It is not part of the decision, because HF is covered by its own flag (§5.3).

### 5.2 Secondary, reported (not gates)

- **Pilot A design criteria (MATH_RESULTS).**
  - ΔFAD ≥ 0.35 lower than C at matched ΔM3. C's FAD is linearly interpolated over r050–r200 at ΔM3_X; outside C's
    range the end point is used and labelled.
  - Centroid ≥ R4 = 1801.4 Hz: unattainable even for Base (§3.1).
  - CLAP ≥ C − 0.01.
  - The four are reported as `pilot_a_design`. Reconciliation 3: Q3 sets the primary endpoint for *both* pilots; the
    design's FAD-at-matched-M3 rule lives on as this secondary and as the FAD non-inferiority bound.
- **Pilot B design criterion.** Δcentroid / ΔM3 improvement ≥ 30 % with ΔM3 ≥ 0.2. This is identical to the primary.
- **Also reported.** ΔPQ, ΔCE, ΔCLAP, ΔM3 (X − C).
- **Training-log summaries.** Rollout centroid means at r1–50 and r151–200; λ, g and FOA-removed distributions; and the
  number of skipped groups.

### 5.3 Independent quality (NONINF) and hack-displacement flags (Q3 table)

- **NONINF**, judged on the one-sided 95 % bound of X − C:
  - FAD up ≤ +1.0;
  - KL-PaSST up ≤ +0.05;
  - Audiobox CU and PC down ≤ 0.10. These are the axes not in the reward.
  - CLAP is reported only: it shares the CLAP encoder with M3.
  - Human listening is later and is not a gate.
- **Flags** (a flag is raised unless the bound(s) stay inside the margin):

| flag | rule |
|---|---|
| LUFS | both one-sided 95 % bounds of ΔLUFS in [−1.0, +1.0] LU |
| crest | both bounds of Δcrest in [−1.0, +1.0] dB |
| HF / rolloff | lower bounds of the relative differences of HF > 4 kHz ratio and rolloff85 both ≥ −5 % |
| fade5 | both bounds of the relative difference in [−10 %, +10 %] |
| diversity | lower bound of the relative difference ≥ −10 % |

### 5.4 H_disp test (the "hack moved elsewhere" hypothesis)

- **Displacement per unit of M3 gained.** For each axis k ∈ {LUFS, crest, fade5, diversity}:
  - disp_k(a) = (k_a − k_B) / (M3_a − M3_B);
  - excess_k = s_k · (disp_k(X) − disp_k(C)), with the hack sign s = +1 for LUFS and fade5 (louder, fade gone) and
    s = −1 for crest and diversity (more compressed, less diverse).
- **H_disp is supported** for a pilot if ≥ 2 of the 4 axes have a one-sided 95 % lower bound of excess_k > 0.
- **Reporting.** It is reported with the flags. A pilot whose primary holds while H_disp is supported is reported as
  "spectral improvement by displacement", not as a quality improvement. The flag rule (≥ 2 flags = stop) enforces the
  same thing on absolute differences.

### 5.5 Stop rules (any one ends the pilot as a negative result; Q3 + MATH_RESULTS)

1. Primary not met.
2. Any NONINF fails.
3. ≥ 2 flags raised.
4. ΔM3_X < 0.1 at u200.
5. Centroid overshoot: mean centroid of X > 1.10 × Base's.
6. LAG only: λ > 100 or a failed anchor pairing (`W29_STOP.json`; the training item FAILs; the gate reads it).

### 5.6 Replication gate (`w29_gate`, `requires_pass`)

- **Gate items.** `W29_GATE_LAG_s42` (arm A) and `W29_GATE_FOA_s42` (arm B) PASS iff:
  - every input exists (both trainings PASS, both evaluation items PASS, Base evaluation PASS, ≥ 90 shared prompts);
  - no stop rule fires;
  - the primary endpoint holds;
  - all four NONINF pass;
  - fewer than 2 flags are raised.

  Otherwise the gate item FAILs with the list of reasons. The full statistics are written to `w29_gate.json` either way.
- **`W29_GATE_ANY_s42`** PASSes iff either pilot gate PASSed.
- **Replication (s43 / s44).** Each replication item carries `requires_pass` and the matching `after_ended`:

| replication item | requires PASS of |
|---|---|
| CTL | GATE_ANY_s42 |
| FOA | GATE_FOA_s42 |
| LAG | GATE_LAG_s42 and its own BASEF_s<seed> |
| BASEF_s43 / s44 | GATE_LAG_s42 |

  When a requirement is not met, the item FAILs before any GPU work (non-retryable). Its dependants then FAIL the same
  way.
- **Per-seed replication gates.** These items (s43 / s44) apply the same rules per seed. They are the replication
  readout. A combined three-seed analysis is descriptive and is written after all seeds end.
- **What no gate does.** No gate result can change an item's priority or create items.

## 6. Pilot C (E3 data-reg): not in this wave

Pilot C was conditional on A and B both failing *and* on a CPU check of the overlap between the training audio and the
FAD reference. That check has not been done. The D100 references are MusicCaps clips, so data regularization toward
training audio risks contaminating FAD directly. Pilot C is therefore left out of wave 29. If A and B both fail, C
needs its own pre-registration after the overlap check. Its 1.2 GPU-h stays unspent.

## 7. Random-direction probe (`W29_PROBE`, lane 1, forward only)

- **Spec (Q3 / M8).**
  - Base θ_0 plus Δ, with Δ_k ∝ √φ ⊙ z per LoRA tensor. φ_i = (√v̂_i / (√v̂_i + eps))² is averaged over the DDPO s42
    AdamW states at r50 / r100 / r150 / r200. Each tensor is rescaled to DDPO s42 r200's per-tensor displacement
    norm, which matches the per-module norms and the A / B ratio.
  - n_random = 5 draws (seeds `C.seed_for("w29_probe", j)`).
  - Also measured: DDPO s42 r200 itself, NFT s42 r200, and the NFT direction scaled to
    d_c = sqrt(max(d² − c_n η² T N, 0)) with c_n = 1.035, reporting a_c = Y / d_c².
- **Readout.** Y_rand / Y_DDPO with the pre-registered bands:
  - [0.8, 1.25]: consistent with L4 (DDPO ≈ isotropic noise);
  - > 1.5: DDPO avoids sensitive directions; XM is needed to tell KL-subspace pull from anisotropic gradient noise;
  - < 0.67: DDPO noise is concentrated in sensitive directions.
- **Deviation (stated).** The bank is `ext/p3_metrics.DriftBank`: the refdev_unified bank of 8 train prompts × 8 grid
  timesteps, with Y = D_mean. It is not the B3 bank of the math review, because B3 has no deployable item; ratios are
  only taken within one bank.
- **Role.** The probe is a measurement (PASS = computed). It does not gate anything and alone cannot separate the two
  KL hypotheses (Q3).
- **Runtime.** Measured comparable: refdev_unified on the 5070 Ti took 299 s with 10.9 GB peak. The estimate is 15 min.

## 8. Placement, schedule and ETA

- **The rule.** The user's rule is that new GPU experiments go after waves 27 / 28 and after already-deployed work. No
  existing item's priority, hold or plan value changes. Core statistics of tasks 1 and 2 are not delayed by the pilots.
- **Every wave-29 item runs on lane 1 (ws2).** Priorities are 997 (s42), 998 (probe) and 999 (s43 / s44), above every
  existing lane-1 item (live max 996).
  - The recipe fits ws2: the 1.5 original-NFT 200-update run plus EVD on ws2 measured 39–40 min with 10.9 GB peak of
    16 GB (`P2_WS2_strong`, 2382 s).
  - Controller limits: trainings 120 min / 40 GB / 6 CPUs; anchors, evaluations and probe 90 min / 16 GB / 8 CPUs;
    gates 60 min.
- **One strict chain.** Item n waits (`after_ended`) for item n − 1 and for its own inputs, which come earlier in the
  chain. The order:
  1. s42: CTL, FOA, BASEF, LAG, EV_BASE, EV_CTL, EV_FOA, EV_LAG, GATE_FOA, GATE_LAG, GATE_ANY;
  2. then PROBE;
  3. then, per replication seed: BASEF, CTL, FOA, LAG, EV ×3, GATE_FOA, GATE_LAG.

  Because of this, at most one wave-29 job is attempted at any time. Lanes 0 and 2 have at most 2 each (QUEUE_DEPTH)
  and no other lane-1 item is replayed inside the window, so the total stays within max_active = 5 and wave 29 does
  not block a submission on another lane.
- **Core barrier.** The chain root `W29_CTL_s42` also waits (`after_ended`) for `CARD_STATS`, `FIGS_P3E`,
  `P3E_MATCHED` and `W28B_STATS_ALG`. The build tool derived this list from the 12:22Z live snapshot, not by hand,
  through a fixpoint:
  - replay with and without wave 29;
  - every existing core item (priority < 900; the 900+ items are fillers) whose end moves later joins the barrier;
  - so does every lane-1 core item whose start falls inside the wave-29 window;
  - an item that does not surely end is replaced by its surely-ending ancestors, so the barrier cannot wait forever;
  - the list is then reduced to its maximal elements.

  The P3E checkpoint evaluations and P3E_TEST_STATS are ancestors of these four, so they are covered. The next lane-1
  core item after the window is SFT_STATS_CORE (replayed start 12/23 20:47Z).
- **Replay** (`sim29.py`: snapshot 12:22Z, measured durations, every job PASS, so the replication runs; times UTC,
  TW = +8). A deploy at any time up to ≈ 02:30Z on 12/23 gives the same ETA.

| milestone | point | low (×0.9) | high (×1.15) |
|---|---|---|---|
| first wave-29 job (CTL_s42) starts | 12/23 02:37Z | 12/23 01:07Z | 12/23 04:47Z |
| s42 trainings done | 12/23 05:07Z | 03:33Z | 07:43Z |
| s42 gates done (ANY) | 12/23 06:38Z | 05:07Z | 09:58Z |
| probe done | 12/23 07:02Z | 05:30Z | 10:24Z |
| all wave-29 items done (with replication) | 12/23 14:19Z | 12:47Z | 19:40Z |

- **Cost to existing items** (replay with vs without wave 29, in all three cases): 0 of 155 replayed existing items
  end later, fillers included. The last existing item (lane 0, 12/25 18:53Z) does not move.
- **Earlier placements, for the record.**
  - Trainings on lane 1 with lane-2 evaluations and soft priority ordering finished at 12/23 01:19Z, but delayed P3E
    core statistics by up to 72 min.
  - Trainings on lane 0 (priorities 964–966) finished at 12/26 01:19Z.

## 9. Budget (measured basis) and cut order

| item(s) | count | minutes each (basis) | GPU-h |
|---|---|---|---|
| **s42 (certain)** | | | |
| CTL / FOA / LAG s42 training (+EVD) | 3 | 40 (P2_WS2_strong 2382 s on ws2; dose03 2226 s on the 5090) | 2.00 |
| BASEF_s42 (800 rollouts) | 1 | 25 (estimate: 800 × ≈ 1.6 s + load) | 0.42 |
| EV_BASE, EV_FOA_s42, EV_LAG_s42 (200 clips) | 3 | 9 (P2_VAR 200 clips 399 s; ≈ 2.0 s / clip) | 0.45 |
| EV_CTL_s42 (500 clips, incl. trajectory) | 1 | 19 (P3EL 300 clips 621–644 s) | 0.32 |
| GATE_FOA / GATE_LAG s42 | 2 | 12 (estimate: Audiobox + features + MuQ on 600 clips, bootstrap) | 0.40 |
| GATE_ANY_s42 | 1 | 1 | 0.02 |
| **s42 total** | | | **3.60 (budget 3.6)** |
| **conditional** | | | |
| probe | 1 | 15 (refdev_unified 299 s) | 0.25 |
| replication per seed (3 trainings, BASEF, 3 evaluations, 2 gates) | 2 | 196 | 6.53 |
| **conditional total** | | | **6.78 (budget 8.4; Pilot C's 1.2 not used)** |

- **Reconciliation 4 (GPU-h).**
  - Q3 says ≤ 0.6 GPU-h per single-seed pilot; the Pilot A design says 1.2 h per run (0.7 training + 0.5
    evaluation).
  - Measured, a run is ≈ 0.67 h of training (40 min on ws2, EVD included). Q3's 0.6 is ≈ the training alone.
  - Evaluation plus gate share is ≈ 0.26 h per arm, against the design's 0.5. 200 D100 clips take 9 min; the gate is
    an estimate.
  - The table uses the measured values. The s42 total meets the 3.6 h budget at the point estimate.
- **Cut order if measured costs exceed the budget** (evaluation scope is cut; controls never are):
  1. drop the r050 / r150 control trajectory clips (−200 clips, ≈ 7 min);
  2. drop the matched-M3 interpolation entirely (r100 too; the design criterion is then reported at r200 only);
  3. drop the CLAP metric (report only) from the evaluation items.

  Any cut is recorded as an amendment *before* the affected items run.
- **No sweeps and no arms beyond these.** The only values are ε = 0.05, η = 0.5, λ_0 = 0, λ_max = 100 and c = 0.3.

## 10. Items (30; generated YAMLs `ext/experiments/W29_*.yaml`, header `# wave 29`, all lane 1, one chain)

| chain positions / priority | items |
|---|---|
| 1-11 / 997 | `W29_CTL_s42` (root, core barrier), `W29_FOA_s42`, `W29_BASEF_s42`, `W29_LAG_s42` (requires BASEF_s42), `W29_EV_BASE`, `W29_EV_{CTL,FOA,LAG}_s42`, `W29_GATE_FOA_s42`, `W29_GATE_LAG_s42`, `W29_GATE_ANY_s42` |
| 12 / 998 | `W29_PROBE` |
| 13-30 / 999 (conditional) | per seed 43, 44: `W29_BASEF_s<s>`, `W29_{CTL,FOA,LAG}_s<s>`, `W29_EV_{CTL,FOA,LAG}_s<s>`, `W29_GATE_FOA_s<s>`, `W29_GATE_LAG_s<s>` |

## 11. What is not changed

- No existing item's YAML, priority, hold or plan value changes.
- Existing items' code digests do not include `ext/w29.py`. The new optional-code entry is keyed on the
  `spectral_constraint` override.
- No existing train_variant resolution gains the override.
- Tests: `test_existing_items_unchanged` and the digest tests of `test_reg_match` / `test_p3_evd`.
- `ext/train_variant.py` changes, so its file hash differs between the wave-28 and wave-29 bundles (as in waves 27b /
  28). Every deployed item runs from the bundle named in its own per-item review, so existing items keep their code
  records and resume as before. Only a *later* same-target retry built into the wave-29 (or a newer) bundle would see
  the new hash, and its trainer would refuse to resume a partial run started under an older bundle. Wave 29 creates
  no retries (`same_target_retries: []`).

## 12. Reporting

- Every pilot result is reported, including FAILs, stops, the λ trajectory, the FOA removed-variance distribution, the
  flags and the H_disp test.
- Training reward (M3), independent automatic metrics (FAD, KL-PaSST, Audiobox CU / PC) and the later human preference
  are kept apart.
- A NONINF pass is not read as equivalence or as an improvement.
- Correlation is not read as mechanism. The pilots are causal at the level of "this change to the update, at fixed
  everything else, changed these endpoints on D100 for this seed".
