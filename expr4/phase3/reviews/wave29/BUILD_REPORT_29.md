# Wave 29 build report (build folder; not committed)

## Rev 1b (current; supersedes the bundle / placement facts of Rev 1 below)

- **Why.** The coordinator asked that core statistics (P3E_TEST_STATS_s4X, P3E_MATCHED, P3E_CK_R3, FIGS_P3E, CARD_STATS) not be delayed by the pilots. Rev 1's soft ordering delayed them by up to 72 min in the replay.
- **Commit.** 0d22acf, on top of c55a46a / 914d182; branch `codex/w29-pilots`; local only, not pushed.
- **Bundle `expr4_w29_v1`.** Manifest `6efb62a05ee4e2159b3a7747d1d656029be9d120d19203fcc9ff48956e58b22f`, 1010 files.
  - New plan `320a43de26d1c40bba9672db22716146f526c7e15b586840e6e46dc93952f50e`.
  - Base-plan pin `02d82489…` (12:22Z live plan).
  - No code change, plan_set / priority_set / hold_set empty, no retries.
  - Dry run: fake deploy, duplicate refusal and rollback PASS.
- **Placement.**
  - All 30 items run on lane 1 (ws2), priorities 997 (s42) / 998 (probe) / 999 (s43, s44).
  - They form one strict chain (each waits for the previous item and its own earlier inputs), so at most one wave-29 job is attempted at a time.
  - The root W29_CTL_s42 waits (after_ended) for the core barrier CARD_STATS / FIGS_P3E / P3E_MATCHED / W28B_STATS_ALG. All four surely end at the snapshot.
- **How the barrier was built.** `build_barrier29.py` reads the live snapshot and runs a fixpoint:
  - replay with vs without wave 29;
  - delayed core items (priority < 900), plus lane-1 core items whose start falls inside the wave-29 window, join the barrier, or their surely-ending ancestors do;
  - the list is reduced to maximal elements.
  - Result: `barrier29.json`, `delays29.json`.
- **Delay table.** Replay with vs without wave 29, at point, ×0.9 and ×1.15 durations: 0 of 155 existing items end later, fillers (RSL / XM / REG) included.
- **Tests on the lab CPU.**
  - test_w29_pilots 28/28; it adds a chain / barrier test.
  - Also passing: test_w28_sft 27 (its 'no existing item depends on wave 28' loop now lets the wave-29 root wait on wave-28 core items with after_ended only), test_ext_train_yaml 135, test_reg_match 21, test_p3_evd 18, test_rubric_port 52, test_w27a_v1c 34, test_w27b_v1e 18, test_w26l_rsl 19.
  - test_ext_infer: 21 pass. The 1 failure (`test_handlers_cover_contract`) was already failing before this wave.
- **Prereg.** Sections 4 / 7 / 8 / 10 are updated for the placement. No wave-29 record exists yet. Design, endpoints and budget are unchanged.

## Rev 1 (superseded)


- **Branch and commits.** `codex/w29-pilots` (worktree `expr4_w29_wt`), based on codex/expr4-phase3 00ae77f.
  - c55a46a: prereg, code, 30 YAMLs and tests.
  - 914d182: prereg wording fix.
  - Local only, not pushed.
- **Bundle `expr4_w29_v1`.** Manifest `26b010288c4b8b99d1a8530b83bfc48af99053f948307511801e69f9b8d527d3`, 1010 files.
  - New plan `af027e7862b92ed21a1a8dc2fe273053a7728c338f893d08bf33a843f86b8ef4`.
  - Base plan pin `02d82489…` (live plan at the 12:22Z snapshot).
  - Launcher bundle expr4_w27a_launch_v1. No controller code change, plan_set {}, hold_set {}, priority_set {}, no
    retries.
- **Dry run** (`dryrun.sh 29`, in WSL): fake deploy, duplicate refusal and rollback all PASS.
- **Spec.**
  - `phase24_candidate/p25_spec_29.json`: real root; order_add 517 = 487 + 30.
  - `publish/p25_spec_29.json`: sanitized, `<SHARED>`.
- **Tests on the lab CPU** (niced, 2 threads, own temp dir, removed afterwards).
  - Passing: test_w29_pilots 27/27, test_rubric_port 52, test_reg_match 21, test_p3_evd 18, test_w28_sft 27,
    test_ext_train_variant 14 (+1 skip), test_phase2_w25i_hooks 18, test_ext_train_yaml 135, test_w27a / w27b,
    test_phase3_trainer / ext, test_policy_v1, test_reg_ckpt_diag, test_ddpo_checkpoint_step,
    test_adaptive_reference_v2, test_phase2_w25r_gates, test_w26j_seed_reps, test_w26l_rsl.
  - test_ext_infer: 21 pass, 1 fail. `test_handlers_cover_contract` was already failing at the wave-28 head, from a
    stale handler list.
  - MuQ subprocess (robust_rm venv, offline cache) on lab CPU: exit 0 in 36 s for 3 clips, giving 512-d embeddings;
    cos(identical) = 1.0.
- **Review material** (`review/`): `w29_modified_files.diff` covers the modified existing files; `EXPECTED_P29.json`.
  New files are in the commit.
- **Schedule and budget.** See `ESTIMATE_29.md`, `ITEMS_29.md` and `rep_*.txt` (sim29 replays).
- **Hygiene.** Grep of the added lines and new files for the account name, home / shared paths, host names, Windows
  user paths and e-mails: clean. The only hit is the split-string FORBIDDEN tuple in the test, the same as in
  test_w28_sft.
