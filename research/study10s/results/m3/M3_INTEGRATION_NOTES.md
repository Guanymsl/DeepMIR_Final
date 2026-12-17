# M3 integration notes (adapter revision 2, training env, gate_v2)

Status: DONE 2026-12-16 (final cluster job 1513). Section 0 was written before any revision-2 or training-env score
existed; sections 1-8 were added afterwards. Nothing here was committed or pushed.

## 0. Pre-declared acceptance criteria (written 2026-12-16, before the parity run)

- **Training-env parity tolerance.** TeamRM as used by training jobs (training venv
  `<cluster>/gcca/.venv/bin/python`) vs the M3-env adapter scores in
  `results_private/m3/m3_pool_scores.csv`, same 320 pool clips: **max |Δ| ≤ 5e-3**. Larger = no shipping; report BLOCKED
  with numbers and options.
- **Subprocess route (coordinator update):** additionally **bitwise identical** to the revision-2 adapter run
  in-process in the M3 env on the same pool (`v2/pool_scores_r1_r2_m3env.csv`, column `r2_b8`).
- **Overlay route:** acceptable only if parity holds on the first attempt (no patching of the overlay or venv).
- **10.0-s identity:** revision 2 must equal revision 1 bitwise on all 320 pool clips (exactly 10.0 s each).
  Note: revision 1 is itself not batch-invariant (gate_v1 compat10: 6.6e-4 between batch-4 and single scoring), so
  "revision 1's score" is defined as revision 1 at batch size 1, the official `score_audio` (single-file) setting.
- **Gate:** `rm_validation.py` unchanged (sha256 482c7721...), thresholds unchanged; gate_v1 kept as is.

## 1. Result

- **Chosen route: subprocess** (`TEAM_RM_TRANSPORT=subprocess`). Training-venv client, M3-venv server on the same GPU.
  Pool parity: **bitwise identical** to the in-process M3-env revision-2 adapter on all 320 clips (max |Δ| 0.0).
  Against the pre-declared 5e-3 reference (`m3_pool_scores.csv`, revision 1 at batch 8): max |Δ| **1.278e-3**,
  mean 2.35e-4. This is exactly revision 1's own batch effect (rev-1 batch-8 minus batch-1 = 1.278e-3).
  Failure and lifetime tests F1-F6 all PASS (section 5).
- **Overlay route: passed the tolerance on the first attempt, but not chosen.** max |Δ| 3.07e-3 vs the CSV and
  2.36e-3 vs revision 2; 0 of 320 bitwise. Same-prompt argmax agrees 20/20. Reasons it was not chosen:
  - it is not bitwise;
  - it imports the official scorer into the training process, with process-wide side effects
    (HF_HOME/HF_HUB_OFFLINE, `torch.set_num_threads(2)`, a top-level `tests` package from laion_clap's wheel);
  - `verify_freeze` cannot tell it apart (see 7.3).
  Overlay path: `<cluster>/m3_rm_overlay_py312`. Do not use it for training.
- **10.0-s identity.** Revision 2 equals revision 1 bitwise on all 320 pool clips (`v2/P1_identity.json`).
  This holds at batch size 1, and also for revision 2 at batch 8, since revision 2 is batch-invariant.
- **Gate rerun: gate_v2 = NOT_ACCEPTED.** Thresholds and `rm_validation.py` are unchanged. `2_compat10` went
  FAIL → PASS. `1_fields` still FAILs because two licences are missing (section 4).

## 2. How a training job uses M3 (exact environment)

```
PYTHONPATH            : not needed for train10.py / score_dir.py (they put <study>/rm on sys.path themselves)
TEAM_RM_TRANSPORT=subprocess
ROBUST_RM_REPO=<cluster>/robust_rm_m3/repo                    (commit 087c9469..., checked at start-up)
TEAM_RM_SERVER_PYTHON=<cluster>/robust_rm_m3/venv/bin/python   (default; may be omitted)
TEAM_RM_SERVER_PATH_PREFIX=<cluster>/m3_cluster_20261216/bin   (git shim: some GPU nodes have no git; reads .git/HEAD)
client interpreter    : <cluster>/gcca/.venv/bin/python (unchanged; site-packages mtime still 2026-12-06)
```

- The training tree's `rm/` must hold exactly the gate-frozen files. `train10.verify_freeze` checks the first two
  hashes; the client refuses a server whose `reward_adapter.py` differs from its own.
  - `reward_adapter.py`: `bf62b1336d4a94b750dce30a5618ed9c7d5ea97fc8bb636e75c186d05d1d46ed`
  - `rm_validation.py`: `482c7721752d7d6bf7b2630037bf4a3f33f04fbcd243173c684c3a982836a032`
  - `m3_score_server.py`: `2394643075491e5bdc6dfe3b08dfdc74bafbd05e469cd14a0dc114508b106eea`
- FREEZE: `results_private/m3/gate_v2/FREEZE.json` (`fef1f51d...`).
- Cluster copy: `<cluster>/m3_cluster_20261216/study10s_2026-12-15/{rm,results_private/m3/gate_v2}`.
  It has no `train/`; copy the three files into the training tree, or point it at that `rm/`.
- Checked end to end on the login node (CPU, training venv): `build_adapter("team")` returns `TeamRMSubprocess`;
  `verify_freeze(gate_v2/FREEZE.json)` returns OK; gate_v1 FREEZE is rejected (evaluator hash + preprocess); close rc 0.
- Server cost: start-up 9.3 s; 0.043 s/clip at batch 8 (5070 Ti); peak CUDA memory 2.70 GB plus the CUDA context,
  on the training GPU (`CUDA_VISIBLE_DEVICES` inherited).

## 3. Changed / new files (file:line)

| file | change |
|---|---|
| `rm/reward_adapter.py` (was `73837a85`, backup `rm/reward_adapter_v1_backup.py.txt`; now `bf62b133`) | 13, 19-22 docstrings; 38-39 `import sys, time`; 52-53 `CROP_PAD_RULES` + `official_first_30s`, `OFFICIAL_CLIP_LIMIT_S`; 69-70 rule doc; 150-156 `preprocess()` first-30-s branch (other rules' branches unchanged); 430 `TEAM_ADAPTER_REVISION = 2`; 444-462 TeamRM docstring, `version = ..._M3_adapter_r2`, new args `crop_pad`, `microbatch`; 470-473 microbatch init; 495-510 `TeamRM.score` micro-batching; 540-548 `info()` adds `team_adapter_revision`, `microbatch`, `length_rule`; 545-753 `DEFAULT_M3_PYTHON` + `class TeamRMSubprocess` (client); 756-777 its `close/_terminate`; 840-848 `build_adapter`: `team` honours `TEAM_RM_TRANSPORT`, new kind `team_subprocess`. `ADAPTER_VERSION` deliberately unchanged (old-RM cache identity in robustness/run_battery.py). |
| `rm/m3_score_server.py` (new, 171 lines, `23946430`) | server run by the M3 venv; binary framing; lifetime (stdin EOF, PDEATHSIG, watchdog, SIGTERM) |
| `rm/test_reward_adapter.py` (`e9d0e62c`) | 137 `test_official_first_30s_rule`; 152 `test_team_rm_microbatch_makes_scores_batch_invariant`; 177 `test_team_rm_subprocess_fails_loudly_when_server_cannot_start` (27/27 pass in the training venv) |
| `rm_m3/m3_run.py` (was `44b0297a`; now `f56858ef`) | 120-127 args `--out`, `--gate-dir`, `--fields`; 249 fields path; 251 gate dir |
| `rm_m3/team_rm_fields_m3_v2.json` (new, `cea6973b`; v1 file unchanged) | licence_backbone, overlap_with_study_prompts filled; licence_weights / licence_training_data `TODO:`; overlap_with_aime_test corrected |
| `rm_m3/m3_overlap.py` (new, `0044c403`) | counts-only overlap, `v2/overlap_counts.json` |
| `rm_m3/m3_v2_proofs.py` (new, `a310e878`) | P1 10.0-s identity, P2 length variants vs official |
| `rm_m3/m3_trainenv_parity.py` (new, `e4e52364`) | overlay / subprocess parity + F1-F6 |
| `docs/M3_FIELDS_EVIDENCE.md`, `docs/TEAMMATE_REQUEST_M3.md` (new) | field evidence; questions for the teammate |
| `results_private/m3/M3_CLUSTER_RESULTS.md` | correction note at the top (compat10 cause) |

Not changed: M3 weights, Robust_RM repo, encoders, `rm_validation.py`, gate thresholds, the training venv.

## 4. Gate v1 → v2 (same thresholds, same rm_validation 482c7721)

| item | gate_v1 | gate_v2 | note |
|---|---|---|---|
| 1_fields | FAIL (4 missing) | **FAIL** (2 missing: licence_weights, licence_training_data) | needs the teammate (docs/TEAMMATE_REQUEST_M3.md) |
| 2_compat10 | FAIL | **PASS** | batch/single 6.57e-4 → 0; 9.9/10.1/30 s now accepted |
| 3_repeat | PASS | PASS | |
| 4_stats | PASS | PASS | identical |
| 5_ranking | WARN 0.696 | WARN 0.696 (CI lower 0.654) | AIME item scores identical (max diff 0); contamination field |
| 6_probes | PASS | PASS | identical |
| 7_hacking | WARN MEDIUM | WARN MEDIUM | from 5_ranking |
| 8_freeze | PASS | PASS | new FREEZE produced by rm_validation itself |
| verdict | NOT_ACCEPTED | **NOT_ACCEPTED** | |

- **compat10 cause.** gate_v1's compat10 FAIL was caused by batch non-invariance, not by the length refusals.
  `check_compat10` sets its status from shape, finiteness and batch-vs-single only; the tolerance is
  max(1e-6, 1e-4·sd) = 8.5e-5. Under CUDA fp16 autocast the official encoder batches CLAP across clips and MERT in
  pairs. Revision 2 scores one clip per official call, which matches `score_audio`.
- **S1 (v2).** Batch 1/4/8/16 are bitwise identical to each other, and equal to v1 at batch 1. Official CPU vs
  adapter CPU: 0. The official CUDA path differs by up to 0.245 at every batch size; this is cuDNN TF32, the same as
  v1, not an adapter effect.
- **S3 (v2).** own − mismatched = +0.0088 [−0.146, 0.171], unchanged; M3 is still close to prompt-insensitive.
- **S5.** Not rerun: it uses 10.0-s clips, which revision 2 leaves unchanged.
- **Archives.** gate_v1 is a byte-identical copy of `gate/`; `gate/` itself is untouched.
- **Superseded runs.** `prelim_job1511/` and `prelim_job1512/` hold runs from earlier code states. The final one
  is job 1513; logs are in `rm_m3/m3_v2_cluster_151{1,2,3}.log`.

## 5. Proof files (results_private/m3/v2/)

- **P1** (`P1_identity.json`): 320 clips, all exactly 10.0 s, 48 kHz stereo.
  - r2 batch 1 == r1 batch 1: bitwise, 0 differ.
  - r2 batch 8 == r1 batch 1: bitwise.
  - r1 batch 8 reproduces `m3_pool_scores.csv` to 5e-9.
  - Exact repr scores: `pool_scores_r1_r2_m3env.csv`.
- **P2** (`P2_lengths.json`): 9.9 s, 10.1 s, 30 s and 35 s on 4 clips. r2 is bitwise equal to official
  `score_audio`, on CUDA (deterministic scope) and on CPU. 35 s is cropped to 30 s.
- **Subprocess parity** (`parity_trainenv_subprocess.json`, scores in `pool_scores_trainenv_subprocess.csv`):
  - bitwise vs r2: 320/320;
  - batch 1 == batch 8;
  - `info()` identical across two server instances (train10 `--resume` compares it).
- **Failure and lifetime tests** (all PASS):
  - F1: a NaN input raises, and the server keeps serving.
  - F2: server SIGKILL → raises "died ... No score was returned", and every later call raises.
  - F3: parent SIGKILL → server gone within 0.2 s.
  - F3b: same, while a forked child still holds the pipe (no stdin EOF, so the PDEATHSIG path) → gone within 0.2 s.
  - F4: same GPU UUID.
  - F5: clean close, exit code 0.
  - F6: call deadline exceeded → raises, server killed, client stays unusable.
- **Overlay** (`parity_trainenv_overlay.json`, `pool_scores_trainenv_overlay.csv`): single attempt, job 1511.

## 6. Independent review (general-purpose Claude subagent, read-only, after job 1512)

Fixed before the final job 1513:
- The client now marks itself broken on any exception mid-call, including KeyboardInterrupt.
- Writes have a deadline: non-blocking fd plus poll. poll replaces select, so fds ≥ 1024 work.
- Header-length cap and JSON-desync detection.
- A start-up validation error kills the server.
- Calls are serialised by a lock.
- The server env also drops LD_PRELOAD, LD_LIBRARY_PATH, VIRTUAL_ENV, CONDA_PREFIX and the TF32 overrides; the
  server records torch CUDA/cuDNN and an env hash.
- Docstrings corrected (rev-1 batch effect 1.3e-3).
- The M3_CLUSTER_RESULTS.md compat10 text corrected.
- The field texts now point to TuneJury's public split files.
- Added tests F3b and F6.

Reported, not changed (section 7): 7.1-7.4. The reviewer's `git` shim concern was checked: the shim reads
`.git/HEAD` / refs directly.

## 7. Open issues and what is NOT verified

1. **The verdict is NOT_ACCEPTED, and train10 does not look at the verdict.** `verify_freeze` checks weights,
   evaluator hashes and preprocess only. Training with this RM therefore needs an explicit waiver from the user,
   recorded with the run. Two licences are missing, and ranking/hacking are WARN.
2. **`overlap_with_study_prompts` passes `check_fields` with a disclosed gap.** TuneJury's pre-training prompts were
   not compared; TuneJury publishes `data/splits/` at `9dd8ea3e`, not downloaded. The rest of gradient_eval and any
   final-evaluation pool were not compared either. Once the two licences arrive, `1_fields` would PASS with this gap
   still open. The same split files would settle `overlap_with_aime_test`, which is why 5_ranking is WARN.
3. **`verify_freeze` does not freeze `microbatch`, the torch/transformers versions or the transport.** Two setups
   would pass `verify_freeze` while being off by up to 3e-3: `TeamRM(microbatch=0)` (revision-1 behaviour) and the
   in-process overlay env. Suggested guard for train10 (`rm_validation` must stay as is): compare `adapter.info()`
   (minus `server`/`transport`) with FREEZE `adapter_info`.
4. **Bitwise equality with official M3 holds only for 48 kHz input with at most 2 channels.**
   - The adapter resamples to 48 kHz and duplicates mono before the official encode.
   - The gate's AIME items (mono, 16-48 kHz) are therefore not scored bitwise like `score_audio` on the files, in
     v1 and v2 alike.
   - Training audio (48 kHz stereo, 10 s) is unaffected.
5. **Length boundary.** Revision 1 padded or cropped ±1-sample clips to 480000 samples. Revision 2 passes them
   through unchanged, as official M3 does. With TrainRewardBridge's ±0.05 s tolerance, clips that revision 1 refused
   are now scored. Exactly 10.0 s is identical.
6. **Not run:**
   - a real `train10.py` training run with the subprocess RM;
   - multi-threaded use;
   - the server under a different Slurm environment than job 1513 (parity is proven for that environment: no
     LD_LIBRARY_PATH, 5070 Ti, CUDA 12.8, cuDNN 91002);
   - S5 (degradation).
7. **Text-embedding cache.** The official scorer caches under the M3 venv's HF workspace. Its protocol prefix
   includes torch/transformers versions, so the two venvs never share cache entries.
8. **Sample-rate ≠ 48 kHz in training.** Not official: the base class resamples to 48 kHz first, the same as
   revision 1.
