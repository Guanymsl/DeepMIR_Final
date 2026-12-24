# Phase 22 Track A: §4.1 pre-registration (FAIR_COMPARISON_SPEC.md §4.1)

Written: **2026-12-16 10:55 +0800** (Claude, phase-22 build subagent; file mtime 10:56:46 +08). Amended **2026-12-16 11:39 +0800**: timestamp prose only (independent review m4: the two time statements in this header and in the table row of the guard prereg); no pinned value, rule, grid or threshold changed. At the amendment time the phase-22 items were still not deployed and no screening data existed. At this time no phase-22 job had a controller record, ticket or output folder. No Track A screening run, screening generation or screening score existed; the phase-22 items had not been deployed. The only M3 runs so far are the FREEZE validation run and the engineering smokes. None of them produce dev_screen_instr scores of a trained checkpoint.

This file is pinned twice. Its sha256 is a constant in the controller's run_job.py (`T22_PREREG_SHA256`), and the file is listed in the bundle's SHA256SUMS. run_job refuses every phase-22 job if this file differs. The controller cannot launch any screening item before this file exists, because the screening items enter the plan only at deploy time, together with this bundle.

## 1. Pinned inputs (sha256 of the file bytes in this bundle)

| input | path in bundle | sha256 |
|---|---|---|
| guard margins + N1–N9 (`SCREEN_GUARD_PREREG_2026-12-16.md`; its header says "~11:20 +08", but the study copy was last modified 10:15:57 +08 and the bundle copy 10:29:20 +08, so the header time is wrong and the file existed by 10:15:57; copied unchanged, hash pinned) | prereg/SCREEN_GUARD_PREREG_2026-12-16.md | 3c6548b10315ca15224d63766153c01155fa037d163c459cbc13509c5e47c532 |
| fair-comparison spec | prereg/FAIR_COMPARISON_SPEC.md | 970916d9f66c22ac9a90224fa937415bb04f8c0e18ae2aff195b1fc35fa0eb28 |
| selection rule v2.1 (unchanged) | train/screen_rules.py | a87b5cf463b87a5ac7b786a3eb966eb5a6b866c5435d435fc70dc0d8dbd7b5e0 |
| guard implementation (one deterministic function) | guard.py | 6b4c278ffe703463ddae9c6212f3a3010b29b1d0eae09fa202a74e0c4dccb148 |
| selection driver (tick + run_job re-derivation) | select_lr.py | 55bed7684f8df395f1e0a4590cea37d7cd30c6b1e105180410f71f5090478939 |
| resolved configs (12 templates, below) | prereg/resolved_templates.json | 5b4254dfe1d8626da2731706fbda297d1d99c739ddae37a766a4449e673efeff |
| gate_v2 FREEZE (M3, sha 07e44165…) | rm/FREEZE.json | fef1f51db3a9021dbbc6fcb7a6144bd37d6a08e8631084273a8bd190315d2d4f |
| reward-hacking monitor prereg | prereg/REWARD_HACKING_MONITOR_PREREG.md | 4624886bc45f2163f7fef505bef6b293d6e0c492642da12b1c11436f6fd4f838 |
| M3 training waiver | prereg/M3_TRAINING_WAIVER_2026-12-16.md | 1df8b6df51ea8290eb2cb62d6e652aa9c82781ebc96451face5c7edf6cba5ac8 |
| pinned split ids (78 / 20) | prereg/split_ids.json | 5fe4cdc645cf86eef027da65be890890ab464a85bc8ac5cb984634a25aaf7bda |

**The three split manifests.** instrumental_filter_v2 (f9a83b7c…) produces them. They come from `study10s_instrumental_splits_v2.json` (sha256 d09063ac5009f390039d08d81b205c2a6cd256ba65aa64a3ed512ec52906f649, field `sha256_ids`). Each id hash is the sha256 of the newline-joined ids in manifest order. code/splits10.py rebuilds all three and refuses any difference (`PINNED_SHA256`, `COUNTS`).

| manifest | prompts | sha256 of ids | role |
|---|---|---|---|
| dev_screen_instr | 78 | a41683cc915bb474a95646833c601c9bac516d4799bfec6b2ec611805542d196 | LR screening (k = 0) and guard |
| dev_panel_instr | 20 | 054ff506e154c39a7052ddf87aa618c730dcee70903f0c12eec28a2fc8512a16 | u160 / u640 objective evaluation (k = 0..15) |
| train_instr | 1314 | 0999dc1c8184a83f65a98f4c5ec16e1786c296d024acd0ba102e432c2acfdea3 | training prompts. The pool file is `study10s_train_instr_v2.json`, written deterministically by train10.py; its sha256 is 5b66cee2fbe2e53200f999a55d41dd42155b122b6c2ba10d706a3b5002bace22 |

The frozen final evaluation set is not an input. No phase-22 code opens it.

**Resolved configs.** These are the configs train10.py resolves with the FREEZE adapter_info. Each digest is the sha256 of the compact sorted JSON. At run time, step.py compares each job's resolved config with its template **before training starts**; only `reward_adapter.server` / `.transport` are ignored. run_job compares again after the run.

| tag | digest |
|---|---|
| s10_A3_lr1e-5_s42 | 3a854d7e10356930e20dff3054a05a6fab7062f2f70394da4a1c98720e612b45 |
| s10_A3_lr4e-5_s42 | b44153ad680266e972040910287e62663d332b0af56ccb80c1bb025072df94f1 |
| s10_A3_lr1e-4_s42 | e58289914c504da27344c429f7bff113e6bd1f4d71c46441859a1e019deb0e75 |
| s10_A1_lr1e-4_s42 | 0d610f7f4be9d7b652f49006a6898f7462d8244c07b9e116d287fd14fc463266 |
| s10_A1_lr3e-4_s42 | 7620d0f126f5715ae8a9af7028ef30f2d3d4d82241acb65c6b54663bf04374d9 |
| s10_A1_lr6e-4_s42 | 3476fe641eeebcbe51cf08be3519a7deff46d72611f0bfb44bb895f1851d2526 |
| s10_A3_lr1e-5_s42_u640 | 858185688ed26a9f5d89634dbac12e4392dea780d37be522f9e4f6f78e0c003a |
| s10_A3_lr4e-5_s42_u640 | 399127c266f2b255d23146d9d2a6cc5fe345c2520940855d506e3f54f81fd363 |
| s10_A3_lr1e-4_s42_u640 | 87b8350bd7d4e5d841f47c9d34965253505df05a44e9913ac594c3d24d3212aa |
| s10_A1_lr1e-4_s42_u640 | 4e0cd85231be467cd2a3a0eca29c116f8e4bb9ce13743a18902e5d8df462bf01 |
| s10_A1_lr3e-4_s42_u640 | 0264360bfc20f29fe90e19b609a4be029c25be5ffbb13c6d541183edc241ac51 |
| s10_A1_lr6e-4_s42_u640 | 137e9ece1accd5b95947ef4a624d917218183ba92298139bfae6b19e3a76888d |

All templates share these settings:
- seed 42;
- lambda_local 0 (temporal credit off);
- prompt pool study10s_train_instr_v2;
- abort guard 0.05 over 20 updates;
- the reward is the M3 adapter only. No CLAP or bandwidth term appears in any training reward.

## 2. Grid, selection and guard (copied from the pinned files; nothing new)

**Grid.** A3 (Standard NFT, lane 1) uses {1e-5, 4e-5, 1e-4}. A1 (Standard DDPO, lane 2) uses {1e-4, 3e-4, 6e-4}. Every screening run uses 160 updates, seed 42, milestones at 80 and 160, and starts from the original base. The spec's FAIR_COMPARISON_SPEC.md:84-86 lists the same grid.

**Screening clips.**
- k = 0 on the 78 dev_screen_instr prompts, generated from the u160 milestone.
- For an aborted run, the clips come from the abort-time state.pt. This gives every grid point 78 paired deltas, and screen_rules marks the run ABORTED, which excludes it.
- A0 is the untrained base (lora_B = 0). It uses the same prompts, the seeds `seed_for("study10s", id, 0)` and the same sampler. It gets a 2-prompt reproducibility re-generation (tolerance 1e-3).

**Guard** (guard.py; SCREEN_GUARD_PREREG rules 1–5). The guard fails (guard_ok = False) if any of these holds:
1. mean(run − A0) trailing_silent_seconds > 0.50;
2. share(run ≥ 3 s) − share(A0 ≥ 3 s) > 0.10;
3. mean(run − A0) silence_fraction > 0.05;
4. mean(run − A0) clipping_ratio > 0.001;
5. any quantity is missing or non-finite, or fewer than 78 pairs exist (fail-closed).

All comparisons are strict ">" on point estimates.

**Selection** (screen_rules.select_lr v2.1, unchanged):
- **Eligible:** guard_ok is True and the run has none of ABORTED, UNSTABLE, TOO_SHORT, INCOMPLETE or MISSING_METRIC; its deltas are finite and of equal length.
- **Moving:** eligible and not NOT_MOVING.
- **Best:** the largest mean paired ΔM3 (run − A0, per prompt).
- **Tied:** moving runs whose paired 95 % bootstrap CI of (best − run) includes 0 (B = 10 000, seed 20261215).
- **Selected:** the smallest lr among {best} ∪ tied.

If no run qualifies, selected = null with the rule's reason, and that arm stops. A selection at a grid edge is reported (`grid_edge`). The grid is never extended (FAIR_COMPARISON_SPEC.md:99-104).

**Where the selection is computed** (N8). The controller tick computes it once through the gcca venv (select_lr.py) and stores it as `after10/t22_selection/<arm>.json`, written once and never replaced. run_job re-derives it byte-for-byte before the u160 panel and before the formal run, and refuses on any difference. select_lr re-hashes every input against the accepted outcomes: gen10 rows, M3 score file, training log and abort marker.

## 3. N1–N9 as implemented

| note | decision (SCREEN_GUARD_PREREG) | implementation |
|---|---|---|
| N1 | panel k = 0..15 | launch.py run_panel: `PANEL_K = 16` (t22common.py) |
| N2 | u160 dev_panel check before the fork; DEGENERATE → formal not launched | controller gates.t22_payload: the formal item needs the u160 eval PASS with `degenerate is False` |
| N3 | formal checkpoints u160 and u640 only | screen milestones 80 / 160 (u160 = the formal run's first 160 updates, by exact fork); formal milestone 640 only |
| N4 | new A0 dev_screen reference item | t22_a0_screenref (kind t22_a0ref, lane 1) |
| N5 | panel kind resolved at launch, re-hashed by run_job | gates.t22_payload resolves the checkpoint from the accepted outcome; run_job and launch.py re-hash it |
| N6 | no MQAScore | evalx.py reports `mqascore: omitted (N6)` |
| N7 | probe report not done | evalx.py reports `probe_report: not done (N7)` |
| N8 | selection in the tick via the venv subprocess, re-derived in run_job | advance.collect_t22_selection + run_job.t22_selection_check |
| N9 | incomplete grid stops the arm, "screen grid incomplete", no retry | select_lr.py `INCOMPLETE`; items are never retried |

## 4. Authorization this relies on (verbatim, from the waiver; also carried in every phase-22 ticket)

- 「保留原始預註冊 gate 結果:NOT_ACCEPTED。」
- 「必要研究使用權限及技術條件確認後，立即推進正式訓練，不必再次等待我的一般工程批准。如果仍存在真正的授權或安全阻塞，只暫停受影響工作，其他工作繼續。」
- 「授權資訊缺失不得自行捏造；若仍涉及必要使用權限，先完成其他工作。」
- 「優先完成 M3 環境整合與 resume-test 修正，通過必要驗收後直接啟動 Standard NFT 和 DDPO，不必等待我回來。」

Every result is labelled "M3 (gate NOT_ACCEPTED; licence fields pending)".
