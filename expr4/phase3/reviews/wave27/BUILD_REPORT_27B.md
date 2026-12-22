# Wave 27b build report: V1E (ACE-Step v1 NFT, Mean Ensemble reward) + P3E / V1C / V1D / V1E figures + 1.5 R0 / R2 listening audio + 3 hold releases

Result: **BUILD PASS (rev 3), not deployed, not pushed.** Rebuilt after the independent review's REJECT (blocker B1,
`INDEPENDENT_REVIEW_P27B.md`). Build, dry run on the real live (snapshot 06:41:07Z, all 8 pins equal the spec, plan still
1337c88a… = 27a) and the tests in §7 pass. Cluster access: two read-only ssh snapshots (05:40Z, 06:41Z); nothing written
there; csi-umi-q4 never touched (it was PENDING in squeue at 06:41Z, not ours). **The rev-3 delta needs a re-review**
(§0). Written 2026-12-22 ~05:55Z, rev 3 ~06:55Z.

## 0. Rev 3: changes after the independent review, and why

| change | why |
| --- | --- |
| `V1E_TEST_s42` after_ended `[V1C_TEST_STATS, V1E_nft_mean_s42]` (was `[V1C_STATS_DDPO, …]`) | B1: a v1 DDPO failure leaves `V1C_STATS_DDPO` with no record, which counts as pending forever, so all V1E tests / STATS / FIGS_V1E would have stalled. `V1C_TEST_STATS` is the last lane-2 item without a V1D dependency. One GPU job at a time on ws3 is kept by Slurm (`--gres=gpu:1`, node `Gres=gpu:1`, reviewer-checked). |
| `FIGS_V1C` split: `FIGS_V1C` (sources / after_ended `V1C_TEST_STATS` only) + new `FIGS_V1D` (`V1C_STATS_DDPO` only) | B1 fix 2: FIGS_V1C stalled the same way. `FIGS_V1D` is not a prefix-extension of `FIGS_V1C`, so ORDER matching stays unambiguous (build: no FIGS skip). |
| new `P3EL_R0_s42_u200`, `P3EL_R2_s42_u200` (lane 2, priority 25) | Coordinator / user: let the user compare the three task-1 methods (1.5 R0 / R1 / R2) locally. Exact mirrors of `P3EL_R1_s42_u200`: only id, arm (`P3E_R1_s42_S5` → `P3E_R0/R2_s42_S5`, 7 places) and priority (11 → 25) differ, tested. No code change: `gen.resolve_p3e` is arm-generic. Local listening only, no website request. |
| spec `hold_set`: `e4x_P2_RSF_p8bstd_s44`, `e4x_P2_RSF_ts39_s44`, `e4x_P2X_RUB_full_pilot25_s42` → no hold | Coordinator, from the user's 2026-12-22 message to use the lab GPUs and not let them idle: ws2 is nearly idle from ~22:00. The old reason string was copied byte-for-byte from the live plan (p24 refuses otherwise). |
| prereg rev 3 (§3, §7, header; before any V1E record) | §3 "a V1D failure cannot block V1E" now holds for evaluation too; §7 dependency table, FIGS split, the two P3EL items; EVD-phase memory estimate (review N3). No design value changed. |
| tests | `test_no_v1e_item_waits_for_v1_ddpo` (transitive, every 27b item; only FIGS_V1D may reach the V1D chain), `test_p3el_r0_r2_mirror_p3el_r1`; `test_v1e_yamls` follows the new chain / FIGS; 27a's p3e-model scan allows the two mirrors. |
| not done (optional N1 / N2) | Both need figs27b to read per-clip CSVs (new code, another code review), beyond the "≤ 30 min, touches nothing else" bar. Left for the final report (CPU, from `per_clip_p3.csv` / the stats JSON). |

Re-review scope: `review_diffs/27b_rev3_6580d8f_d4b1c93.diff` (8 files, +272 / −24: 5 YAMLs, prereg, 2 tests; no code),
the spec delta (order_add +3, hold_set 3) and EXPECTED. Old spec kept as `p25_spec_27b_rev1_d3009c3c.json.bak` (outside
`phase24_candidate/`).

## 1. What is built

| | value |
| --- | --- |
| branch | `codex/w27b-v1e` (local, not pushed), on top of `codex/w27-ws3` 0512abe (27a, V1C prereg rev 4) |
| commits | efd816e V1E prereg (before any V1E record); 601e4ba code + 12 YAMLs + tests + prereg rev 2 (listening wording); 6580d8f prereg rev 2 §3 (lane-0 order after V1D is a priority); **d4b1c93** rev 3 (§0) |
| clean source | `w27b_src_d4b1c93/` = `git archive d4b1c93` (`w27b_src/`, `w27b_src_6580d8f/` superseded) |
| bundle | `expr4_w27b_v1`, 802 files, manifest **e84b0ecf885dccbe9119e31dce7f5453829cf488309eb86bf5ec33c84b11cd56** (rev 1 d3009c3c… superseded) |
| vs 27a bundle `expr4_w27a_v1` (b59ec1b4) | +19 files (15 YAMLs, ext/v1e.py, ext/figs27b.py, V1E_PREREG.md, test_w27b_v1e.py), 6 changed (ext/p3_calib.py, ext/run_ext.py, ext/train_variant.py, 3 tests), 0 removed |
| launcher bundle | `expr4_w27a_launch_v1` (manifest 9323afe0…), the 27a software watchdog, for all 15 items |
| spec | `phase24_candidate/p25_spec_27b.json` (sha 7f8863a6…), previous 27a, no controller code change, no plan_set / priority_set; **hold_set 3 releases** |
| base live | post-27a: plan **1337c88af82e…**, gates.py 7a1b1973… (27a), other code unchanged; first synthesised (below), then confirmed equal to the real live snapshot `live_post27a_0540Z/` (now also copied into `live/`) |
| new plan | **bf0c0746bbe6c9fe5d1f9ae1cc7c292bb987f852f69d357cdd9cb8e559fe7d74** (= base + 15 items, 3 holds removed) |
| EXPECTED | `EXPECTED_P27B.json` sha 1afee028… |
| p24.py | sha ab14a462… (unchanged copy of 27a's: 27a gates-only rule + 27h hold_set) |
| review diff | `review_diffs/27b_vs_27a_0512abe.diff` (601e4ba vs 0512abe: 22 files, +1556 / −8; 6580d8f adds only prereg / YAML comment text) |
| dry runs | `dryrun_27b.log` (rev 3, live snapshot 06:41Z `live_snap_0641Z/`, copied into `live/`) and `dryrun_27b_synthetic.log` (first build on the synthetic live) |

How the synthetic post-27a live was made (`mk_post27a_live.sh`): the 27a candidate (built from 0512abe on the post-27r
live 02bb0651…) was fake-deployed with the 27a dry-run fixture on `live_pre27a/` (= 27a's `live/`, post-27r), and the
activated controller home was kept as `live/`.

## 2. Items (15; lane / priority from spec order_add; resources from the YAML controller block)

| item | lane | prio | est. / limit (min) | mem GB / CPUs | dependencies |
| --- | --- | --- | --- | --- | --- |
| V1E_CAL (v1 Base, 200 train prompts, normalisation stats) | 0 (5090) | 114 | 10 / 30 | 40 / 6 | none (ordered after V1D 110–113 by priority) |
| V1E_smoke (3 rounds, resume test) | 0 | 114 | 10 / 30 | 48 / 8 | after V1E_CAL PASS |
| V1E_nft_mean_s42 / s43 / s44 | 0 | 115 / 116 / 117 | 47 / 105 each | 40 / 6 | after V1E_CAL + V1E_smoke PASS |
| V1E_TEST_s42 | 2 (ws3) | 21 | 10 / 30 | 16 / 8 | after_ended **V1C_TEST_STATS** + V1E_nft_mean_s42 (rev 3) |
| V1E_TEST_s43 / s44 | 2 | 22 / 23 | 10 / 30 | 16 / 8 | after_ended previous TEST + own training |
| V1E_TEST_STATS | 2 | 24 | 10 / 30 | 16 / 4 | after_ended V1C_TEST_BASE, V1C_TEST_s42–44, V1E_TEST_s42–44 |
| FIGS_P3E | 1 (ws2) | 84 | 5 / 15 | 8 / 2 | after_ended P3E_TEST_STATS_s42–44 |
| FIGS_V1C | 1 | 84 | 5 / 15 | 8 / 2 | after_ended V1C_TEST_STATS (rev 3) |
| FIGS_V1D (rev 3) | 1 | 84 | 5 / 15 | 8 / 2 | after_ended V1C_STATS_DDPO |
| FIGS_V1E | 1 | 84 | 5 / 15 | 8 / 2 | after_ended V1E_TEST_STATS |
| P3EL_R0_s42_u200 (rev 3) | 2 | 25 | 15 / 45 | 16 / 8 | after X00_devset (PASS); after_ended P3E_R0_s42_S5 (PASS) → READY at deploy |
| P3EL_R2_s42_u200 (rev 3) | 2 | 25 | 15 / 45 | 16 / 8 | after X00_devset (PASS); after_ended P3E_R2_s42_S5 (not trained yet, lane 0 prio 120) |

Hold releases (rev 3; existing items, unchanged otherwise):

| item | lane | prio | limit (min) | measured (s42 run) | dependencies now |
| --- | --- | --- | --- | --- | --- |
| e4x_P2_RSF_p8bstd_s44 | 1 (ws2) | 987 | 1200 | 160.8 min | all `after` PASS, after_ended PASS → READY once released |
| e4x_P2_RSF_ts39_s44 | 1 | 986 | 480 | 75.5 min | all `after` PASS, after_ended PASS → READY once released |
| e4x_P2X_RUB_full_pilot25_s42 | 0 (5090) | 939 | 375 | – | waits for `P2X_RUB_smoke_full` PASS (no record yet; READY at lane-0 prio 937, 75 min) |

- Lane 2: the V1E chain itself is strict (s43 after s42, s44 after s43, STATS after all seven tests); V1E_TEST_s42 hangs off
  V1C_TEST_STATS. One GPU job at a time on ws3 is kept by Slurm gres, not by a single chain any more.
- Transitive check on the generated plan with the 06:37Z ledger: no 27b item except FIGS_V1D reaches `P2_V1D_*` /
  `V1C_TEST_DDPO_*` / `V1C_STATS_DDPO`; FIGS_P3E's 23 open dependencies have no not-yet-PASS `after`. The only remaining
  stall paths are inside the V1E arm (V1E_CAL / V1E_smoke FAIL stops training, then there is nothing to test), as designed.
- Item-level checks against the existing plan: V1E_nft_mean_s4X equals `P2_V1_nft_formal_s4X` in every field except id /
  argv / status / priority / `after`; V1E_TEST_s42 equals `V1C_TEST_DDPO_s42` except id / argv / status / priority /
  after_ended; V1E_smoke has V1D_smoke's resources.
- FIGS_* is named so that it does not match the `P3E_*` / `V1C_*` order prefixes (CPU only, matplotlib Agg).

## 3. Parameter alignment (prereg §4; checked in code)

Only the training reward differs: R1 = (z_M3 + z_AB) / 2 with AB = (z_CE + z_PQ) / 2, i.e. the Phase 3 `p3_math`
definition, statistics from V1E_CAL. Same as v1 NFT formal: ACE-Step v1 3.5B, shift 3, 50 steps, CFG 1, 10 s, bf16;
DiffusionNFT β 1, old_decay 1; LR 1e-4 constant AdamW (wd 0.01, grad clip 1.0); c_ref 1e-4; LoRA r8 / α8 on
to_q / to_k / to_v / to_out.0, init seed = training seed; 200 updates; 1 prompt × G 4 rollouts, 4 timesteps; group-std
advantage (eps 1e-4, clip 5); **no EMA** (the v1 backend refuses `ema`, as for F); seeds 42 / 43 / 44; validation
(M3, 20 VAL prompts) at rounds 0/50/100/150/200; D100 EVD r200 on the 5090; controller 105 min / 40 GB / 6 CPUs.
Test `test_v1e_config_differs_from_v1_nft_formal_only_in_the_reward[42/43/44]`: the resolved configs differ only in
`train.ext.reward.*` and `train.ext.changed`. Round 1 uses the same prompt, init and noise as F_s4X.
Non-training differences (recorded in the prereg): Audiobox loaded (+1–2 GB card), the 27a watchdog launcher, the code
commit (train_variant.py bytes changed; the paths without `reward` are behaviour-identical, see §7).

## 4. Calibration data source (prereg §3)

V1E_CAL = v1 Base (initial LoRA, B = 0, init seed 42) on **the first 200 prompts of data/train.csv only** (formal order),
one clip each, seed `seed_for("expr4_p3_cal", sample_id)`, scored by `P3Scorer.raw`; population mean / std of M3, CE,
PQ and AB_raw (`p3_math.calibration_stats`, ddof 0). TEST is never read; the item refuses any split other than train and
checks its ids are disjoint from the VAL and TEST ids. Card: the 5090 (training card), lane 0, priority 114 (after V1D,
before V1E_smoke). Abort: non-finite score or std < 1e-3 → FAIL, no training. Training items accept the calibration only
if its sha256 equals the STATUS output sha (PASS, not mock / limited), split train, n 200, ids = first 200 train ids,
and they write the sha, the four (mean, std) pairs and the id-list sha into `train.ext.reward` (covered by the train
fingerprint).

## 5. Evaluation, statistics, listening audio

- V1E_TEST_s4X: the V1C protocol on ws3 (Phase 3 test evaluator, formal_test seeds, 100 TEST prompts, V1C's calibration
  and test refs); record E_s4X = `ext:V1E_nft_mean_s4X:r200`. 27a's generator-release fix (0512abe, 53.5 % card peak)
  applies to these items, so the earlier 84.6 % VRAM risk of V1C is gone for V1E too.
- V1E_TEST_STATS: comparator V0 (V1C_TEST_BASE); named pairs [E_s4X, F_s4X] (H1, main) and E vs V0 (H2); groups
  v1e_mean, v1e_vs_nft_formal, nft_formal_c1e-4; three-layer criteria and replication rule unchanged (27a stats code).
- Listening audio: each training item's D100 EVD r200 contains the **12 public prompts for local listening**
  (x_dev_001 004 008 010 026 030 048 061 066 074 077 079, seed `seed_for("expr4x_gen", pid, "0")`), the same rule as the
  v1 Base / NFT clips. Whether they go onto the website is the user's decision; the prereg (rev 2) makes no website
  request.
- 1.5 listening audio (rev 3): P3EL_R0 / P3EL_R2 give, with the deployed P3EL_R1, the three task-1 methods at u200 (EMA +
  raw) plus the same-card 1.5 Base on D100 (contains the 12 public prompts), identical seeds across the three items, on
  ws3. Local listening only.
- Figures: FIGS_* write one forest PNG per (source, reference, metric), `comparisons.csv` and `FIGURES.md`; a missing
  source ends FAIL. FIGS_V1C now has one source (NFT), FIGS_V1D one (DDPO).

## 6. Timing / ETA (relative to the coordinator's simulation: 5090 free after csi-umi-q4 ~14:28 TW, v1 DDPO done ~22:00 TW)

| step | estimate (TW, 12/22–23) |
| --- | --- |
| lane 0: V1E_CAL, V1E_smoke (interleaved with V1D, §9) | during V1D; V1D then ends ~22:25 instead of ~22:00 |
| lane 0: V1E s42 / s43 / s44 (~47 min each + tick latency) | ~22:30–23:20 / ~23:25–00:15 / ~00:20–01:10 |
| lane 0: remaining P3E S5 | shifted ~3 h (≈ 160 min of V1E + ticks) |
| lane 2: V1E_TEST_s42 / s43 / s44 (~10–15 min each, each after its training) | ~23:30 / ~00:30 / ~01:25 |
| lane 2: V1E_TEST_STATS | ~01:45 |
| lane 2: P3EL_R0 (rev 3) | right after deploy (lane 2 is otherwise idle until the V1E / V1C DDPO tests at ~22:00+), ~15 min |
| lane 2: P3EL_R2 (rev 3) | after P3E_R2_s42_S5 ends (lane 0, prio 120, after V1D / V1E by priority) + ~15 min |
| lane 1: FIGS_V1C / FIGS_V1D / FIGS_V1E / FIGS_P3E | soon after V1C_TEST_STATS (it was running at 06:41Z) / after V1C_STATS_DDPO (~23:00 if V1D passes) / ~02:00 / after the last P3E_TEST_STATS |

These are extrapolations, not measurements; V1E training time assumes F's 42–43.5 min plus ~10 % Audiobox scoring.

## 7. Tests (local, CPU, `CUDA_VISIBLE_DEVICES=-1`)

Rev 3, on the clean export of d4b1c93 (whole files): `test_w27b_v1e.py` **18 / 18** (16 + the 2 new rev-3 tests),
`test_w27a_v1c.py` **34 / 34**, `test_ext_train_yaml.py` **135**. The independent reviewer ran the four Windows-crashing
files plus test_w27b / test_w27a on the lab host (CPU) on rev 1: 96 passed, 0 failed (rev 3 changes none of their code).
Rev 1, on the tree rebased on 0512abe:
- `test_w27b_v1e.py` 16 / 16 PASS (whole file once, and node by node), incl. the config-differs-only-in-reward test and
  the train -> V1C-protocol test end to end for seeds 42 / 43 / 44 (the run_init_seed-equivalent test);
- `test_w27a_v1c.py` 34 / 34 PASS (node by node); `test_rubric_port.py` 52 PASS; `test_ext_train_yaml.py` 135 PASS.
Before the last rebase (27a 6058bd7 / b8058af / 0512abe touch only the V1C test path), with the same 27b changes:
`test_ext_train_variant` 15, `test_policy_v1` 15 (incl. the legacy fingerprints), `test_phase3_math` 11,
`test_phase3_port` 7, `test_p3_evd` 18, `test_v1_ddpo` 11, `test_phase2_w25r_gates` 76, `test_phase2_w25s_numerics` 63,
`test_adaptive_reference_v2` 43, `test_w26j_rep_gates` 107, `test_w26j_seed_reps` 45, `test_w26l_rsl` 19,
`test_matched_filter_probe` 2, `test_nft_checkpoint_step` 7: all PASS.
Fixed on the way: `_code_record` now reads `self.x["reward"]` (a bare-object test in test_v1_ddpo has no `rw`); the
train_variant.py byte pin (test_rubric_port) and 27a's `BACKEND_TYPES` pin follow the 27b addition; test_reg_match's
"no reg_match in existing digests" loop gained the 27a P3EL branch (it failed on P3EL_R1_s42_u200 since 27a).
Known, not 27b: `test_ext_infer::test_handlers_cover_contract` (stale since earlier waves, also fails on 27a);
`test_reg_match` 2 float-equality asserts (0.0044280000000000005 vs 0.004428; reg_match code untouched).
**Windows crashes (not verified locally):** some torch CPU tests die with an access violation on this laptop
(`test_phase3_ext::test_fork_continue_equals_uninterrupted_and_source_untouched` crashes identically on a clean export of
27a a450ab0; `test_reg_ckpt_diag`, `test_ddpo_checkpoint_step`, `test_phase3_trainer` crashed whole-file). Their other
nodes passed where they ran. Suggest the reviewer runs those four files on the cluster (CPU) once.

## 8. Live pins (no repin needed now)

- Snapshots 05:40:16Z and **06:41:07Z** (read-only ssh each: sha256sum --check OK, no HOLD, squeue, tar of the controller
  files): plan / SHA256SUMS / advance / gates / run_job / run.slurm / resource_guard / handoff all **equal the spec pins**
  both times. At 06:37Z (ledger): P3EL_R1_s42_u200 and V1C_TEST_BASE PASS, V1C_TEST_STATS submitted, P3E_R1_s43_S5
  running (5090), P2_V1D_smoke pending, P3E_CK_R0_s44_S5 running (ws2); the 3 hold_set items still held with the reason
  the spec quotes.
- If live moves before the deploy (another wave, or a hold change), run `p24.py p25_spec_27b.json repin <snapshot>`,
  rebuild from `w27b_src_d4b1c93`, rerun `dryrun.sh 27b`, and have the reviewer name the new manifest; the precheck
  refuses stale pins, and p24 refuses a hold_set whose old reason differs from the live plan.
- If 27a's code changes again, 27b must be rebased first (the 27b bundle must stay a superset of the 27a bundle; now
  0 files removed, 22 differ).
- Note for 27a (not this wave): `p25_spec_27a.json` says `previous: 27h` although it was built on the post-27r live.

## 9. Risks and notes

- Lane 0 runs under the 27a watchdog: stops at tree memory ≥ the item's mem_gb (40 / 48 GB), card ≥ 85 % (27.2 GB of
  32 GB; the launcher reads every card nvidia-smi lists on the node), or node MemAvailable < 6 GiB. Expected V1E peaks:
  RSS 8.5–9.5 GB, card 14.5–15.5 GB in training; EVD phase up to ~15.8 GB card / ~11 GiB RSS because the training reward
  stays loaded (review N3, prereg rev 3; V1E_smoke has no EVD). Software protection, not a cgroup limit.
- V1E_CAL ordering after V1D is by priority (114 > 110–113), not by a dependency (an after_ended on V1D would deadlock
  V1E if V1D smoke failed, because the stopped formal items never end). The live state shows lane 0 keeps 2 jobs in Slurm
  (queue depth 2) and V1D formal s42 waits for V1D smoke, s43 / s44 for s42, so V1E_CAL and V1E_smoke will most likely
  take the second slot while V1D smoke / s42 run: expected lane-0 order V1D_smoke, V1E_CAL, V1D_s42, V1E_smoke, V1D_s43,
  V1D_s44, V1E_s42-s44, then P3E S5 (120). V1D is delayed by ~20–30 min. Prereg §3 (6580d8f) now says exactly this.
  If the coordinator prefers V1D strictly first, the only safe lever is a later reviewed priority change, not a dependency.
- A V1E_CAL FAIL stops the arm (no automatic retry; at most one reviewed `_r2`, prereg §8).
- (rev 3) Slot filling. The controller keeps 2 jobs per lane in Slurm and fills a free slot with the best READY item,
  so a READY low-priority item can be queued in Slurm ahead of a higher-priority item that becomes ready a moment
  later. Consequences:
  - lane 2: P3EL_R0 runs right after deploy (nothing else is ready on ws3 then). V1E_TEST_s42 (21) and the V1C DDPO
    tests (17–19) run in readiness order; when both are ready, the DDPO tests go first.
  - lane 1 (hold release): the two RSF items (986 / 987) run only when nothing below 986 is READY on ws2. The READY
    lane-1 backlog already holds P2X_RUB_ema09_s44 (232, ≤ 180 min) and RSF / RSL 979–985 / 988–990 (150-min limits).
    Once an RSF item has started, P3E_TEST_STATS_s4X / P3E_CK_* (85) and FIGS_* (84) wait for it to end: up to about
    2.7 h behind p8bstd_s44 (measured 160.8 min on s42). The coordinator's estimate is RSF done 22:10–02:10, ≥ 3 h
    before P3E_TEST_STATS; if the RSF items start later than that, the 1.5 statistics can slip by up to that much.
  - lane 0 (hold release): pilot25 (939, 375-min limit) needs P2X_RUB_smoke_full (937, 75 min) PASS first. Both run
    only in a lane-0 gap. If a gap opens before the last P3E_TEST_R*_s44 is ready (e.g. while the last s44 S5 runs and
    every earlier test is done), smoke_full (already READY today, not new) and then pilot25 can take it and delay the
    s44 tests by up to their run time.
  - If the coordinator wants these strictly after the P3E tests, the safe lever is a later reviewed `after_ended` /
    priority change, not this wave.
- train_variant.py is in every ext item's code record, so its sha changes for new bundles; existing items keep their own
  deployed bundles (simulate on the 06:41Z live: 126 identical decisions). `test_rubric_port`'s byte pin was moved to the 27b file with a
  note (old sha kept in the comment).
- Disk: the C: drive reached 0 MB free at ~13:05 TW during local test runs. Crashing pytest processes (see §7) skip
  pytest's temp cleanup and left about 9 GB in `%LOCAL<TEMP>\pytest-of-<user>\pytest-271 … pytest-322`
  (12:21–13:03 TW). Free space is back to ~20 GB; nothing was deleted (the folder may be shared with other sessions);
  later runs used a fixed `--basetemp`. Suggest deleting those folders once no pytest is running.

## 10. Not verified

- Any real GPU run of V1E (calibration, smoke, training, test): no ws/5090 smoke was run for 27b. V1E reuses the v1
  NFT formal path (measured) and the P3 scorer (measured on 1.5); the combination (v1 + Audiobox + M3 on the 5090) and its
  memory are estimated only.
- The watchdog on lane 0 (5090) has not run; it was smoke-tested on ws3 only (27a).
- Real calibration statistics: whether v1 Base CE / PQ have std ≥ 1e-3 on 200 train clips (expected, as for 1.5).
- ETA (§6) is extrapolated.
- The remaining files of the pre-rebase list (§7) were not re-run on d4b1c93 (rev 3 changes YAMLs, prereg and two tests
  only).
- The released items' READY decision with the live reviews: shown statically (every dependency PASS); the local probe
  cannot evaluate reviews. The dry run's 126 identical decisions include them (eligibility ignores holds), and
  `check_holds` confirms the three holds are removed as specified.
- Optional N1 (low-pass % flag) and N2 (P3E success layer / raw − EMA paired delta / 3-seed replication in figures):
  not implemented (§0).

## 11. Deploy (coordinator, after the independent review)

A new (re-)review report `INDEPENDENT_REVIEW_P27B.md` in `phase24_candidate/`, replacing the rev-1 REJECT and naming
manifest **e84b0ecf…** (the precheck adopts reviews only on this manifest and the 15 item digests). Then
`wsl.exe -e bash ".../tmp/expr4_phase3_wave27b/phase24_candidate/deploy_p24_from_wsl.sh" p25_spec_27b.json <REPORT_SHA256>`
(no code change, so queued e4x jobs of other waves are allowed), or the detached waiter
`start_deploy_waiter_from_wsl.sh p25_spec_27b.json <REPORT_SHA256> [48]` if a deploy is refused.
