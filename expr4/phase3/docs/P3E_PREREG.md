# Expr4 Phase 3 EXTENSION (P3E) — preregistration (2026-12-21, written before any P3E result exists)

Status: **built and tested, NOT deployed.** Implementation: `ext/p3e.py`, `ext/p3e_matched.py`, `ext/experiments/P3E_*.yaml`
(102 items, produced by `ext/p3e_make_yaml.py`), tests `tests/test_phase3_ext.py`. Companion: `P3E_IMPL.md`.
This file freezes the decision rules; it changes no rule of `PHASE3_PREREG.md` (incl. A1-A4) or `EXTENSION_DESIGN_P3.md`.

## 0. Preconditions and independence (read first)

1. **Teammate consent.** P3E is an independent extension study of the teammate's Phase 3 (R0/R1/R2). It is deployed only
   after the teammate has agreed in writing. The agreement is recorded in the deploy record, AND each `P3E_GATE_ENT_s*`
   item (`require_consent: true`) closes unless `$EXPR4_ROOT/ext/P3E_CONSENT/consent.json` contains
   `{"teammate_consent": true}`. Deploying the YAMLs without that file therefore starts nothing that trains. (The lead may
   set `require_consent: false` in the three entry-gate YAMLs if the consent is recorded elsewhere.)
2. **The original Phase 3 is untouched.** R0/R1/R2, 50 updates, seed 42 (and the A4 seeds 43/44), their run folders
   `P3_<arm>[_s<seed>]_run`, their checkpoints, validation records and the 50-update test results are never written to and never
   replaced. The extension works in new folders `P3E_<arm>[_s<seed>]_run`; the original folder is only read (tree manifest
   path / size / mtime / sha256 compared before and after every fork; the test makes the source read-only).
3. **No existing code path or YAML changes.** `ext/p3_*.py`, `ext/train_variant.py` and every `P3_*`/`P3X_*` YAML are
   unchanged, so the code records, train fingerprints and resume checks of the deployed Phase 3 items are unchanged. The
   only edit outside new files is the handler / code-record registration in `ext/run_ext.py` (the usual per-wave edit).
4. **Labels.** R0/R1/R2 extension = *full* (the same recipe continued). R3 = *ablation / control* (Audiobox-only). The
   fork = *reproduction of continuity* (verified, not assumed). Matched-update analysis = *analysis only*.

## 1. Questions

- Q1. Is the near-Base behaviour of all three arms at update 50 (seed 42: |ΔM3| ≤ .02, LoRA drift ~2e-4) budget-limited? I.e.
  what do R0/R1/R2 do between 51 and 200 updates under the unchanged recipe?
- Q2. Is z_Audiobox alone (R3) different from M3-only (R0), the mean (R1) and the min (R2) under the same recipe?
- Q3. Does the picture replicate across seeds 42 / 43 / 44?
- Q4. Does the arm / run ordering change when compared at matched LoRA displacement / AdamW effective update instead of at matched update count?

## 2. Design

- **Same settings as the original (no change):** ACE-Step 1.5 Base, DiffusionNFT β = 1, AdamW LR 4e-5, c_ref = 1, LoRA r8 / α8, EMA
  decay .99 (it keeps accumulating), 4 prompts × 4 clips × 4 timesteps, 50 inference steps, CFG 1, 10 s, the same calibration
  file (pinned by sha256 inside the train fingerprint), the same stop rules (prereg §5, A1.3) on every newly validated weight set.
- **What is bookkeeping, not recipe** (the only differences of the resolved train config, asserted by a test):
  `rounds` 50 → 200; the prompt order is the formal train order **cycled** (`prompt_order: repeat`): updates 1-50 use each of the
  200 train prompts exactly once as in the original, **updates 51-100 revisit the same 200 prompts in the same order** (the
  schedule is "continued deterministically" in the only way a fixed 200-prompt pool allows; this is a declared difference from
  a hypothetical fresh-prompt extension and a possible confound, reported); checkpoints / validation also at 75 100 125 150 175
  200 (EMA and raw at every new round).
- **Stages.** S4 = updates 51-100, S5 = 101-200. Original-stage numbering S1-S3 (0-50) is used for R3 only.

## 3. Fork (R0/R1/R2 and R3 alike)

Item `P3E_FORK_<arm>_s<seed>` (CPU) builds `ext/P3E_<arm>[_s<seed>]_run/run` from the finished 50-update run:

- copies, with sha256 verification of every file: the update-50 checkpoint (`lora_raw.pt`, `lora_ema.pt`, `WEIGHTS.json`,
  `state.pt` = raw LoRA, old policy, AdamW moments + step, scheduler, RNG (torch / numpy / python), counters, guards, EMA + EMA
  step), the drift bank and gradient-decomposition microbatch, `training_log.csv`, `p3_checkpoints.csv`, `resources.csv`,
  `p3_val_summary.json`, `frozen_hashes.json` and the whole `val/` tree (audio files only if `copy_audio: true`; otherwise the
  csv rows keep pointing at the original audio, which stays where it is);
- **migrates exactly four fields of `state.pt`**, because they are bound to the config / code that wrote it: the train
  fingerprint, the code record, the informational `ext_state.ckpt_rounds` and the informational `cursor.next_prompt`. A content
  digest (sha256 over every tensor / array / scalar, sorted-key order) over everything else must be identical before and after,
  and again after the forked `state.pt` is re-read from disk. The prompt-schedule position is the round counter (50): update 51
  draws `train_rows[200:204]` = the first four prompts of the cycled order;
- refuses (NonRetryable): source checkpoint incomplete or with another fingerprint than the arm's original resolved config;
  `P3_STOP.json` in the source; a code record that differs from the one that wrote the source in anything but `ext/p3e.py`
  (the explicit allow-list; e.g. a later change of `train_variant.py` makes the fork fail loudly); a copy whose sha256 differs;
  a source tree that changed during the fork; an existing destination that is not a matching verified fork;
- writes `P3E_FORK.json` (every file hash, digests, counters, `migrated_fields`, `code_diff`), then renames the folder into place.

Verification by test: fork-then-continue gives the same raw weights, EMA, AdamW state, RNG and counters at update 8 as one
uninterrupted run with the extended config (scaled-down CPU test; synthetic rewards).

## 4. R3 = z_Audiobox (control)

- Reward per clip = `z_ab` of the calibration (the standardised mean of z_CE and z_PQ; CE / PQ are combined first, never
  treated as two ensemble members). Advantage, NFT map, loss and optimizer are identical to R0-R2; only the scalar differs.
- Trained S1-S3 (0 → 50) from scratch with the **original** 50-update config (`P3.resolve_train`; its train config differs from
  R0's only in the `arm` field, asserted by a test), the same init seed, prompt schedule, rollout seeds and calibration; run
  folder `P3E_R3[_s<seed>]_base_run`. It is then forked and extended exactly like the other arms. Seeds 42, 43, 44.
- R3 reaches the extension through the same fork code (so the fork is exercised on the real model by the smoke chain, §9).
- R0-R2 are **not** re-trained for the s43 / s44 0-50 stage here: those runs already exist as `P3X_*_s43/s44`.

## 5. Mechanical gates (all evaluated by `p3e_gate` items from run-folder records; fixed now)

**Entry gate `P3E_GATE_ENT_s<seed>`** (extension of the seed): open iff
(a) for each of R0, R1, R2: no `P3_STOP.json`, the update-50 checkpoint is complete and the A1.6 evidence exists
(`selection_final`, the update-40/50 gradient records, drift at update 30); (b) the consent record (§0.1, when required);
(c) for seeds 43 / 44: the seed-42 extension reached update 100 for R0-R2 without a stop. (EXTENSION_DESIGN §1.1, §1.2, §1.5.)
Not a gate here, recorded descriptively: **EXTENSION_DESIGN §1.3 (R0 has D-STEP or D-EMA)**. The design wrote it as a criterion
for *proposing* the extension; the extension is now an independently authorised study, so the R0 diagnosis is computed and
reported but does not block (`require_r0_diag: false`; setting it to `true` restores §1.3 as a gate). §1.4 is a reporting
rule (if D-REF holds, the report says more updates at c_ref = 1 are expected to change that arm little).
The extension is joint: R3 follows the triplet's decision (it never votes and never vetoes). One stopped triplet arm closes the entry.

**S4 → S5 gate `P3E_GATE_S5_s<seed>`** (EXTENSION_DESIGN §2, applied jointly because "all arms are extended together or none"):
open iff no R0/R1/R2 arm stopped and each has its update-100 checkpoint, AND at least one of R0/R1/R2 shows raw cumulative drift
growth ≥ 10 % from update 75 to 100 (`drift_raw(100)/drift_raw(75) − 1 ≥ 0.10`) OR raw validation M3 at 100 > at 50 (point
estimate). Otherwise the extension stops at 100: "plateau". Seeds 43 / 44 additionally need the seed-42 S5 gate to have been open.
Closed gate: every S5 item (and its raw/EMA item) ends PASS with `skipped_by_gate`, and the test uses update 100.

**Honest note on the gate's strength (written now).** Under constant LR and near-constant gradient direction the raw drift
grows ∝ t (+33 % from 75 to 100), under a random walk ∝ √t (+15 %); both exceed 10 %. The S5 gate will therefore almost surely
open on the drift clause alone, and it can only stop S5 through a stop rule or a genuinely frozen policy. It is a plateau
guard, not an evidence gate.

## 6. Raw / EMA lane-1 analysis (analysis only)

`P3E_CK_<arm>_s<seed>_S4` (75, 100) and `_S5` (125, 150, 175, 200) = `p3_ckpt_eval` protocol of A1.2 (raw, EMA, same-card Base;
20 VAL prompts, paired seeds; M3, CE, PQ, AB_z, R1, R2, CLAP, FAD (descriptive), KL-PaSST, spectral, unified drift) on the 5070 Ti.
R3 additionally `P3E_CK_R3_s42_S2/S3` (checkpoints 5-25, 30-50, original A1.2 protocol). These never select a test checkpoint.

## 7. Test (one card, formal_test seeds, shared B0)

`P3E_TEST_<arm>_s<seed>`: the 100 TEST prompts, CFG 1, 50 steps, 10 s, seed rule `formal_test`, lane 0: **EMA at the final reached
update (200 if S5 ran, else 100) and raw at the same update**, plus the validation-selected EMA checkpoint, chosen by prereg §7
applied to the extended EMA candidate set {10 … 50, 75 … 200} (point estimates ΔCLAP ≥ −.01, ΔKL-PaSST ≤ +.05 vs Base; highest
mean (z_M3 + z_AB)/2; ties → earlier; none → NA). A selected round ≤ 50 is read read-only from the 0-50 run folder.
B0 is `P3_TEST_B0` (same card, same seeds; not regenerated). R3 at update 50: `P3E_TEST50_R3_s<seed>` (EMA, raw, selected) in
the 50-update context. **The 50-update results of R0-R2 are never replaced.** Test numbers stay closed until every test item of
the seed ended. Statistics `P3E_TEST_STATS_s<seed>` / `P3E_TEST50_STATS_s<seed>`: paired deltas (prompt bootstrap, 4,000 draws,
default_rng(42); FAD / KL recomputed in 1,000 resamples; GQ label vs B0) of every record vs B0 and vs R0 at the same update
(R0e_ema_u100 / u200; R0_ema_u50 for the 50-update context).

## 8. Matched effective update analysis — `P3E_MATCHED` (CPU, **analysis only**)

No training, generation, model or GPU; selects no checkpoint. Series: R0-R3 seed 42 over updates 0-200 (original folder for ≤ 50,
extension folder after) and the Phase 2 NFT runs `P2_Q4_lr4e5_ref1` (LR 4e-5, c_ref 1, one prompt / update), `P2_Q4_modern_highstrong_s42`
(B3) and the formal NFT (B2). Axes per saved checkpoint: updates; `drift` ‖θ_t − θ_0‖; `dw_fro` Σ‖(α/r)BA‖_F; cumulative AdamW
`path` (exact where `p3_update_norm` was logged, otherwise a lower bound from checkpoint distances, labelled); `adam_eff`
‖lr·m̂/(√v̂+ε)‖ from the saved optimizer state. Outcomes are existing records (validation M3 of raw / EMA, unified drift D_mean).
Two series are compared on one axis only inside the range both cover (linear interpolation, no extrapolation; elsewhere NA) and
"updates needed to reach a given drift" is tabulated. Each series is one training run: the output describes runs and is not a
recipe effect; matched displacement does not control displacement direction.

## 9. Smoke chain (real model; the S4 items list `P3E_SMOKE_CONT` in `after`)

`P3E_SMOKE_R3` (3 real updates, R3, original-config path, own folder) → `P3E_SMOKE_FORK` (fork + state migration of that run;
CPU) → `P3E_SMOKE_CONT` (resume of the migrated state under the extended config, 3 → 6). It exercises the R3 reward on real
M3 + Audiobox, checkpoint / validation / stop-rule code of the extended config, and `load_state_dict` acceptance of a migrated state.

## 10. Reporting rules and non-claims

- Report per seed; pooled across seeds only descriptively (mean and range of per-seed paired deltas vs B0). An arm difference is
  called replicated only if its sign matches in all three seeds and the seed-42 CI excludes 0.
- One seed = one training run: CIs are prompt uncertainty, not seed variability. Optimised rewards (M3, CE, PQ, AB, R1, R2, R3)
  are not independent quality evidence; CLAP / FAD / KL-PaSST / human judgements are complementary.
- **Not claimed:** that the extension replicates or "improves" the teammate's result; that EMA vs raw gaps are causal; that a
  matched-drift comparison identifies a recipe effect; that revisiting the 200-prompt pool is neutral; anything about v1, DDPO or
  the Rubric recipe. Test results never choose a checkpoint, an extension, or a further run.
- Predictions written now: (P-E1) EMA dilution falls with length (0.99^100 = .366, 0.99^200 = .134 weight on the init), so any
  EMA-vs-raw gap shrinks; (P-E2) raw drift at 100 / 50 lies between √2 and 2; (P-E3) the S5 gate opens (see §5 note);
  (P-E4) the |ΔM3| ≤ .02 near-Base state at u50 persists to u100 for R0 unless raw drift grows super-linearly (a reported surprise).

## 11. Budget and compute (estimates; 35 s per update measured on the RTX 5090 for the formal arms)

| per seed | items | lane 0 (5090) | lane 1 (5070 Ti) |
|---|---|---|---|
| R3 0-50 (S1-S3) + R3 u50 test | 4 | 105 min | CK R3 (seed 42 only): 45 min |
| S4 × 4 arms (50 updates + 2 rounds × 2 sets) | 4 | 4 × 50 = 200 min | CK S4: 4 × 25 = 100 min |
| S5 × 4 arms (100 updates + 4 rounds × 2 sets) | 4 | 4 × 100 = 400 min (skipped if the S5 gate is closed) | CK S5: 4 × 40 = 160 min |
| final test × 4 | 4 | 120 min | stats 20 min |
| forks, gates | 12 | — | ~ 45 min (CPU) |

- Per seed ≈ 825 min = 13.8 h on lane 0 (with S5); 3 seeds + smoke (27 min) = **2,502 min = 41.7 h on lane 0**, or 1,302 min =
  21.7 h if every S5 gate closes. Lane 1: ≈ 1,043 min = 17.4 h. `P3E_MATCHED` 15 min (CPU).
- Added optimizer updates (R0-R3 × 3 seeds, S4 + S5): 4 × 3 × 150 = **1,800 updates = 28,800 rollouts**; plus R3 0-50: 3 × 50 = 150
  updates. Validation / test passes are extra. Only the training updates are measured (35 s); validation (≈ 3-5 min per 20-clip
  weight set) and test times are estimates to be replaced by the first measured items.
- Lane-0 barrier: every lane-0 item has `after_ended: [P3X_TEST_R0_s44, P3X_TEST_R1_s44, P3X_TEST_R2_s44]`, so nothing here runs
  before the Phase 3 chain (incl. A4) has finished. Priorities are placeholders (150).

## 12. Items (id families; 102 files)

`P3E_SMOKE_{R3,FORK,CONT}` · per seed s ∈ {42,43,44}: `P3E_R3_s<s>_S1..S3`, `P3E_TEST50_R3_s<s>`, `P3E_TEST50_STATS_s<s>`,
`P3E_FORK_{R0..R3}_s<s>`, `P3E_GATE_ENT_s<s>`, `P3E_{R0..R3}_s<s>_S4`, `P3E_CK_{R0..R3}_s<s>_S4`, `P3E_GATE_S5_s<s>`,
`P3E_{R0..R3}_s<s>_S5`, `P3E_CK_{R0..R3}_s<s>_S5`, `P3E_TEST_{R0..R3}_s<s>`, `P3E_TEST_STATS_s<s>` · seed 42 only:
`P3E_CK_R3_s42_S2/S3` · `P3E_MATCHED`. Id uniqueness vs every existing id (no prefix relation) is a test.

## 13. Deviations / interpretations to be confirmed by the lead

1. EXTENSION_DESIGN §1.3 is descriptive, not gating (§5). 2. The §2 plateau rule is applied jointly over R0-R2 with "at least one
arm progresses" (the design says only "all arms are extended together or none"). 3. R3 follows the triplet's gates. 4. Cycled prompt
pool (§2). 5. The consent file mechanism (§0.1). 6. Seeds 43 / 44 extension is gated on the seed-42 extension having run (S4)
and, for S5, on the seed-42 S5 gate being open.


## Amendment W26J-1 (2026-12-21, before any P3E item ran; independent review of wave 26j, resume blocker)

The nine R0-R2 forks (`P3E_FORK_R{0,1,2}_s{42,43,44}`) set `allow_code_diff: [ext/p3e.py, ext/p3_train.py, ext/train_variant.py]`. Measured on the cluster: the source round-050 `state.pt` code records differ from the deployed tree only in `ext/p3_train.py` (s42 chain; seed plumbing added later, default 42) and `ext/train_variant.py` (all chains; later changes are opt-in only: `reference_term`, AR-V2 controllers, v1 DDPO backend, none used by P3 configs). Both diffs leave the P3 training path (LR 4e-5, c_ref 1, EMA .99, 4x4, 4 timesteps) unchanged. The allow-list is not widened beyond these two files; `code_diff` is still written to each P3E_FORK.json. The R3 forks keep the default.
