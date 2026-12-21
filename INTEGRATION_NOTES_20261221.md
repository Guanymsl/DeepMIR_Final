# Integration of the research branch into `main` (2026-12-21)

Branch `integrate/main-20261221` (local only, not pushed). It starts at `origin/main` = `a8f5284` ("Init", Guanymsl) and
adds two commits:
- one normal merge commit `a85dfc0` (`--no-ff`) of `origin/codex/expr4-phase3` at `2414fa3` (2026-12-21 22:00 +0800);
- one commit that adds this file.

- **Merge type:** normal merge commit. The histories are related: `origin/main` (`a8f5284`) is already an ancestor of
  `origin/codex/expr4-phase3`, so `--allow-unrelated-histories` was not needed and git found no conflicts.
- **Tree:** the merged tree is byte-identical to `origin/codex/expr4-phase3` at `2414fa3` (2,678 tracked files, about
  131 MB). The hygiene scan below found nothing that had to be removed, so the merge commit makes no extra changes.
- **Publishing (not done here):** pushing this branch to `main` is a fast-forward of `origin/main`
  (`git push origin integrate/main-20261221:main`). It needs no force push. The upstream of the local branch was unset
  so that a bare `git push` cannot reach `main` by accident.

## 1. Branch survey (after `git fetch origin --prune`)

"In P3" = the branch tip is an ancestor of `origin/codex/expr4-phase3`. Ahead/behind are counted against `origin/main`.
"Not in P3" = commits on the branch that are not in `origin/codex/expr4-phase3`.

| Branch | Last commit (+0800) | Authors of commits not on main | Behind/ahead of main | In P3 | Not in P3 |
|---|---|---|---|---|---|
| `origin/main` | 2026-11-29 00:02 | Guanymsl ("Init" only) | 0/0 | yes | 0 |
| `origin/codex/expr4-phase3` (merged) | 2026-12-21 22:00 | DavidFeng1224 (152), Codex (2), leozhang-1211 (1) | 0/155 | itself | 0 |
| `origin/codex/p3-deliverables` (appeared on origin during this work) | 2026-12-21 21:59 | same as below | 0/147 | yes | 0 |
| `origin/codex/report-26fj` | 2026-12-21 21:18 | DavidFeng1224, Codex, leozhang-1211 | 0/132 | yes | 0 |
| `origin/codex/w26l` | 2026-12-21 20:57 | same | 0/143 | yes | 0 |
| `origin/codex/w26k-deploy` | 2026-12-21 20:48 | same | 0/138 | yes | 0 |
| `origin/codex/p3-evd` | 2026-12-21 20:25 | same | 0/128 | yes | 0 |
| `origin/codex/expr4-phase2` | 2026-12-21 20:14 | DavidFeng1224, Codex | 0/82 | **no** | **9** |
| `origin/codex/w26j-partb-wip` | 2026-12-21 20:14 | DavidFeng1224, Codex, leozhang-1211 | 0/131 | yes | 0 |
| `origin/codex/w26j-deploy` | 2026-12-21 17:54 | same | 0/124 | yes | 0 |
| `origin/codex/w26j` | 2026-12-21 17:22 | same | 0/118 | yes | 0 |
| `origin/codex/w26i` | 2026-12-21 13:45 | same | 0/109 | yes | 0 |
| `origin/codex/x-reg` | 2026-12-21 13:41 | DavidFeng1224, Codex | 0/86 | yes | 0 |
| `origin/codex/x-rubric` | 2026-12-21 13:40 | DavidFeng1224, Codex, leozhang-1211 | 0/90 | yes | 0 |
| `origin/codex/x-v1ddpo` | 2026-12-21 13:28 | DavidFeng1224, Codex | 0/85 | yes | 0 |
| `origin/codex/x-p3ext` | 2026-12-21 13:03 | DavidFeng1224, Codex | 0/84 | yes | 0 |
| `origin/codex/x-ar2` | 2026-12-21 12:48 | DavidFeng1224, Codex | 0/84 | yes | 0 |
| `origin/feat/nft-rubric-alignment` | 2026-12-20 17:14 | leozhang-1211 (1), DavidFeng1224, Codex | 0/61 | **no** | **1** |
| `origin/claude/local-research-20261213` (draft PR #2) | 2026-12-17 23:29 | DavidFeng1224, Codex | 0/41 | yes | 0 |
| `origin/add-code-and-release` (PR #1) | 2026-12-13 15:26 | DavidFeng1224, Codex | 0/16 | yes | 0 |

No remote branch is newer than `feat/nft-rubric-alignment` from a teammate: every other branch updated after
2026-12-20 is ours. Local branches: only `codex/expr4-phase2` has commits outside P3. `codex/p3-deliverables`
(local `c0cc780`, origin `8c0f2ec`) is already contained in P3.

### Our branches that are NOT contained in `codex/expr4-phase3` (not merged here)

- **`origin/codex/expr4-phase2`:** 9 commits from 2026-12-20 23:57 to 2026-12-21 20:14 (`59d014e` … `7b3c5e7`).
  - They hold the Phase-2 handoff log §14–§19, the wave 25s independent review and deploy record
    (`INDEPENDENT_REVIEW_P25S.md`, `DEPLOY_RECORD_P25S.md`, `PHASE2_W25S_AMENDMENT_A1.md`), and refreshed Phase-2
    report assets (report PDF/MD, 2 figures, about 12 tables).
  - A trial merge into P3 conflicts in `notes/RESEARCH_HANDOFF_LATEST.md`, so this is not a trivial merge. It was left
    out and should be merged into P3 first, by whoever owns the handoff file.

## 2. Teammate content

- **`origin/main`:** a single commit `a8f5284` "Init" by Guanymsl (2026-11-29). It contains only `.gitignore` with the
  line `**/.DS_Store`. There is no README on main.
- **`origin/feat/nft-rubric-alignment`** (leozhang-1211, 2026-12-20 17:14): one commit `9954a3b` on top of our wave-25n
  commit `af68e29`. Title: "align DiffusionNFT with Rubric practices, add prompt-contrastive hook, tests, and analysis
  READMEs". It touches 10 files (+2078/−39):
  - new `README_RUBRIC_EXPERIMENTS.md` and `README_RUBRIC_PAPER_ANALYSIS.md` (repository root);
  - new `expr4/ext/experiments/P2_RUB_full_s42.yaml`, `P2_RUB_full_lr1e4_s42.yaml`, `P2_RUB_full_lr1e4_rc_s42.yaml`;
  - new `expr4/tests/local_rubric_study.py` and `expr4/tests/test_rubric_nft_alignment.py`;
  - changes to `expr4/algorithms/policy.py`, `expr4/ext/estimators.py` (`batch_std`) and `expr4/ext/train_variant.py`
    (`prompt_contrastive` hook and other Rubric overrides).
- **What of it is already in P3, and so in this merge:**
  - The policy part was ported as `e937ce4`, authored by leozhang-1211 ("port of 9954a3b onto b1ba8eb, policy part").
  - `batch_std`, P>1 and EMA had been ported separately (`expr4/ext/docs/PHASE2X_RUBRIC_IMPL.md`).
  - `expr4/ext/train_variant.py` documents `prompt_contrastive` and RC in the batch path as "Not ported (not needed by
    Phase 3)".
- **What is not in this merge:**
  - the two READMEs, the three `P2_RUB_full*` YAMLs, the two test/study files, and the `prompt_contrastive` hook.
  - The branch is the teammate's own to merge, so it was not merged here.
  - A trial merge of it into P3 conflicts in `expr4/ext/estimators.py` and `expr4/ext/train_variant.py`.
    `policy.py` merges cleanly.

## 3. Merge and conflicts

- `git merge --no-ff --no-commit origin/codex/expr4-phase3`: "Automatic merge went well". There were **0 conflicts**.
- Changed status against `origin/main`: 2,677 files added and 1 modified (`.gitignore`).
- **`.gitignore`:** P3 had already extended the teammate's file. It still starts with the teammate's line
  `**/.DS_Store` and appends the Python, large-artifact and cluster-plumbing rules, so the teammate's content is kept
  as it was.
- **README:** main had none. The README comes from our branch, so no teammate text was lost.
- **Re-merge:** a first merge of P3 at `e6785d6` was aborted before it was committed. That merge commit was never
  created. After `git fetch origin`, P3 was merged again at its newer tip `2414fa3`. The newer tip adds the 26m deploy
  record (`bf3df64`) and the Phase 3 standardized deliverables (`8c0f2ec`/`2414fa3`: tables 01–07, figures 03–08,
  `expr4/phase3/final_report.md`).

## 4. Hygiene scan of the final tree (`git ls-files`, 2,678 files)

All hits are listed. No secret values were found, so nothing needed masking.

| Check | Result | Decision |
|---|---|---|
| Tokens (`sk-`, `ghp_`, `gho_`, `github_pat_`, `hf_`, `AKIA`, `xox*`), private-key blocks | 0 real hits. The only match is the detector pattern list in `research/study10s/code/export_bundle10s.py:19-20`. | keep |
| `password=` / `passphrase` / `api_key=` / `token=` assignments with a value | 0. Code identifiers only (`expr4/ext/collect.py:58` `scrub(..., secret)`). | keep |
| `.env`, `credentials*.json`, cookies, `.pem`/`.key`, `.netrc` | none tracked. `tokenizer_provenance.json` matched by name only; it holds public HF hashes. | keep |
| Cluster user name and cluster host name strings | **0 hits** in text files and in the extracted text of all 21 PDFs | — |
| Absolute home/shared paths | No real paths. There are generic mentions only: `INDEPENDENT_REVIEW_P26D.md:53` (`/shared/users/...` convention), `EXPR4_EXTENSION_STATUS.md:46` (`/home/x` example), and `~/claude_eval/...` in `research/local_2026-12-14/rm_robustness/eval_cluster/*.py`. `ssh 5090` is a host alias in review text. | keep |
| IPv4 addresses | none. The 7 dotted-quad strings in `research/study10s/env/requirements_*.txt` are NVIDIA package versions. | keep |
| Personal e-mail addresses | none in the tree. `+@torch.no` is the decorator `@torch.no_grad`. Commit metadata keeps the authors' e-mails, as in all git history. | keep |
| Files > 5 MB | `research/study10s/math/data/trainlog_noids.csv` (21.9 MB), `.../group_rewards_real_oldRM.csv` (8.7 MB), `notes/expr4_phase2_report/EXPR4_PHASE2_RESEARCH_REPORT_20261220.pdf` (8.6 MB), `research/local_2026-12-13/overnight/results/all_logs_budget2560.json.gz` (7.1 MB), `research/milestone/RESEARCH_MILESTONE_2026-12-10_to_2026-12-15.pdf` (5.6 MB). Each was checked: training logs with no ids, aggregate logs (no `example_id`/caption), or reports. | keep. All are below GitHub's 100 MB limit and already public on P3. |
| Audio / weights (`.wav .mp3 .flac .ogg .pt .ckpt .safetensors .bin .npz .npy .pth .onnx .parquet .pkl .zip`) | **none tracked** (`.gitignore` excludes them). Binary files are only 21 PDFs, 77 PNGs and 1 `.json.gz`. | — |
| New Phase 3 CSVs | `expr4/phase3/tables/per_sample_scores.csv` (1.2 MB, 3,100 rows) has opaque `prompt_id` `e4_test_000…099`, `gen_seed`, the audio sha256 and scores. It has no prompt text, no audio and no YouTube id. The other tables are aggregates. | keep: expected public results |
| `expr4/configs/data.yaml` | **Tracked.** It is the public copy: names of environment variables only, with no ids, captions or paths. One excluded pool is renamed to the placeholder `frozen_candidate_list` (see `expr4/README.md` §Public-copy note). `common.load_config` and `tests/test_trainer_common.py` require it. It is already public on P3, PR #2 and the teammate branch. | keep. The private original stays on the cluster. |
| Held-out / final test / confirmation set | No list file is tracked on any branch or anywhere in history. `LOCK.json` is not tracked. `research/study10s/SPLITS_MANIFEST_public.json` and `results/SPLITS_MANIFEST_instr_v2_public.json` hold counts and sha256 hashes of id lists only, plus the protocol sentence "frozen_candidate_list.json items 301-600: frozen, unopened". The real pool name `final_eval_candidates` appears only as a word in protocol sentences: `notes/temporal_nft_report_2026-12-12.md:13,97,966`, `expr4/ext/docs/PHASE2_DDPO_B3_PREREG.md:73`, and the PDFs `notes/temporal_nft_report_2026-12-12.pdf`, `research/local_2026-12-13/overnight/OVERNIGHT_LOCAL_RESEARCH_REPORT.pdf` and `research/local_2026-12-13/phase2/LOCAL_PHASE2_REPORT.pdf`. These are names, not contents, and have been public since 2026-12-12/13. | keep (see human decision 2) |
| Per-clip ids | `expr4/results/*.csv` and `expr4/phase3/tables/*.csv` use opaque `e4_test_*` / `x_dev_*` ids. `research/local_2026-12-13/overnight/results/audiobox_existing.json` uses hashed `mc_<12 hex>` dev ids. | keep |
| MusicCaps YouTube ids + captions | `notes/night3_data/report.md` (128 lines), `notes/overnight_report_raw.md` (56), `notes/overnight_report.md` (4) list `NNNN_<ytid>_k0.wav` file names and truncated MusicCaps captions. They come from the 2026-11-29 base30 evaluation on the public MusicCaps test split (`scripts/make_musiccaps_split.py`), not from a frozen holdout. They have been public on PR #1 since 2026-11-29. | keep (see human decision 3) |
| Blind-listening material | No answer key, anonymized-id↔model mapping, rater response, `.wrangler/`, Cloudflare token or Apps Script is tracked. The website builder (`scripts/listen_*`, `.wrangler/`) is untracked in another checkout and absent here. `expr4/results/table2_human.*` is "Pending". `temporal_nft/PROVENANCE.md` lists the listening/holdout scripts that were withheld; they are absent. `temporal_nft/scripts/formal_report.py` builds its key with `SystemRandom` into an untracked folder. | keep (see human decision 1 about `expr4/blind_test.py`) |
| Files named in `research/local_2026-12-14/LOCAL_ONLY.json` | 33 of its 76 entries are tracked, for example `rm_robustness/eval_cluster/*.py`, `eval_cluster/results/*.json`, `phase4/PRIOR_INDEX.md` and 3 internal reviews. They were published in sanitized form on 2026-12-16 (`13aa29c`). Checked: aggregates and code only, no ids, captions or absolute paths. | keep. The manifest is stale and was not edited. |
| Paths that `.gitignore` excludes but git tracks | none | — |

**Removed from the main tree: nothing.** The commit gate (`git diff --cached` must not contain the cluster user or host
name) passes on the merge commit without any redaction.

## 5. Tests

The merged tree is identical to P3 `2414fa3`, so these results are the results of P3 itself. The integration did not
change any code.

**Authoritative run (Linux, CPU only).**
- Setup:
  - Ran on the lab workstation with `nice -n 19`, `CUDA_VISIBLE_DEVICES=` and `OMP_NUM_THREADS=2`.
  - Used the same interpreter as the existing lab tests (`<SHARED>/gcca/.venv/bin/python`) and the same `itemenv.sh`.
  - Worked in a new folder `<SHARED>/p3test_integ_main/`, deleted afterwards.
  - No GPU job and no sbatch.
- The tree was copied without `.git`: 2,678 files, the same set as `git ls-files`.
- The ssh wrapper exited with 0. The pass/fail verdict comes from each pytest exit code, not from the wrapper.

| Suite | Exit code | Result | Failures |
|---|---|---|---|
| `expr4/tests` | 1 | 913 passed, 2 failed, 6 skipped | `test_ext_infer::test_handlers_cover_contract` (known, pre-existing); `test_v1_ddpo::test_existing_yamls_resolve_byte_identically`. The second is pre-existing on P3 since wave 26l `c5798f4` (20:57): the nine new `P2_RSL_*` YAMLs are not in the test's `later` prefix tuple (`tests/test_v1_ddpo.py:46`). It should be fixed on P3, not on main. |
| `temporal_nft/tests` (`GCCA_ROOT` set, `PYTHONPATH=temporal_nft:$GCCA_ROOT/src`) | 1 | 401 passed, 2 failed, 2 skipped | Exactly the two known failures in `temporal_nft/README.md`: `test_rubric_fork::test_snapshot_credit_revision_is_reviewed` (old credit.py hash) and `test_r2_microbatch_benchmark::test_ragged_real_benchmark_kernel_matches_independent_scalar_oracle` (tolerance). |
| `scripts/test_credit_assignment.py` (plain script) | 0 | PASS, 52 checks | — |
| `research/**/test_*.py`, 32 files, each run in its own folder | see below | 16 files exit 0 (all passed). The other 16 do not run in a clean checkout. | Environment dependencies of the archived research snapshots, not code regressions:<br>• missing sibling repos or modules (`common`, `credit_codex_worktree`, `eval_extension_signal`, `codex_independent…`, `local_phase3_…`);<br>• missing env `TNFT_CODE`;<br>• `final_project/scripts/bs1770.py`, which is not in git;<br>• one test needs CUDA (M3 server);<br>• one helper named `test_*` is collected with a missing fixture;<br>• one environment-pin check;<br>• 4 files run 0 tests: 3 exit with 5, and `test_parity_patch_p22d.py`, which takes an argv path, exits with 3. |

**Local Windows run** (Python 3.11, torch 2.7.1+cu126): shown for completeness only.
- `expr4/tests`: 810 passed, 60 failed, 46 errors. 102 of the errors are "Invalid device id": on Windows an empty
  `CUDA_VISIBLE_DEVICES` is dropped, so the GPU stays visible.
- `temporal_nft/tests`: 399 passed, 6 failed. These are the 2 known failures plus 4 POSIX-only `os.killpg` tests in
  `test_rubric_worker.py`.
- `scripts/test_credit_assignment.py`: PASS.

**Side effects.**
- pytest's `tmp_path` used its default location under `/tmp/pytest-of-<cluster-user>/` on the workstation. pytest
  rotates it automatically and keeps the last 3 runs, as in the existing lab tests.
- The one stray folder that a test created in the local worktree (`research/study10s/pipeline/tests/-q/`) was deleted.

## 6. Needs a human decision

1. **Blind-test seeding.** Review how `expr4/blind_test.py` takes its seed before the Expr4 questionnaire is used
   with raters. The details were reported to the maintainers and are not repeated here. The listening website uses a
   different builder that is not in git.
2. **Pool name.** Expr4's public copy hides the pool name `final_eval_candidates`, but it still appears in 4 protocol
   sentences (2 MD files) and 3 PDFs. The list contents are not public anywhere. Redacting it would mean editing a
   preregistration and regenerating 3 PDFs, so it was left as is.
3. **YouTube ids + captions.** The 2026-11-29 notes contain public MusicCaps ids and truncated captions. These are
   public dataset content and not a holdout, so they were kept.
4. **Unmerged branches.** `codex/expr4-phase2` (9 commits, conflicts in `notes/RESEARCH_HANDOFF_LATEST.md`) and the
   teammate's `feat/nft-rubric-alignment` (conflicts in `estimators.py` and `train_variant.py`) are not in this merge.
5. **README.** The root README describes the 11/29–12/16 work but does not yet point to `expr4/` (team spec, Phase 2/3,
   `expr4/phase3/final_report.md`). The team may want a short index section before or after publishing.

## Update (2026-12-21, before the push to main)

- **Third commit.** After the notes above, the integration branch merged P3 again at `8833555`, which fixes `test_v1_ddpo` by treating the 26l `P2_RSL_` YAMLs as later additions. That test now passes 11/11, run on the lab workstation CPU and re-run by the reviewer on an export of the integration head.
- **Final state.** The tree equals `origin/codex/expr4-phase3` at `8833555` plus this file: 2,679 tracked files. The figures above that name `2414fa3` and 2,678 files describe the earlier tip.
- **Independent review.** ADOPT, no blockers. The reviewer re-ran its own scans over all 2,679 files, the full history diffs and the extracted text of all 21 PDFs. It found no credentials, audio or weights, held-out or confirmation lists, `LOCK.json`, blind-test keys or mappings, rater data or `.wrangler/`.
  - The push to `main` is a pure fast-forward of the teammate's `Init`. The `**/.DS_Store` line is kept.
  - `feat/nft-rubric-alignment` is not touched.
- **Residual risk accepted.** Two older commits carry an absolute cluster path in their history. It was redacted at the tip. Removing it from history would need a force push, which is not done.
- **Side effect.** Because `add-code-and-release` is contained in this tree, GitHub marks PR #1 (`add-code-and-release` → `main`) as merged. PR #2 is unaffected.
