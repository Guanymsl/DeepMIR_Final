DISPOSITION: ADOPT

# Independent review: fast-forward of `main` to `integrate/main-20261221` (329cb93)

Reviewer: independent, fresh context; did not build the branch. Read-only: `git fetch origin`, `git` plumbing,
`pdftotext`, read-only `gh` queries, and one local pytest run on an exported copy of the tree in a scratch folder.
I did not push, commit, delete, or touch other worktrees, the cluster, or its controller.
Reviewed at: 2026-12-21. origin/main = `a8f5284`, origin/codex/expr4-phase3 = `8833555`,
origin/feat/nft-rubric-alignment = `9954a3b`.

## Blockers

None.

## Verified (PASS)

1. **Pure fast-forward.** `origin/main` (`a8f5284`) is an ancestor of `329cb93`. It is also the only root commit of
   `329cb93`. `origin/main` is unprotected, public, and the default branch. `git push origin integrate/main-20261221:main`
   needs no force. The local branch has no upstream configured.
2. **Tree = phase3 + notes.** `git diff origin/codex/expr4-phase3 329cb93` has exactly one entry:
   `A INTEGRATION_NOTES_20261221.md`. `2414fa3..8833555` is one commit that changes only one line of
   `expr4/tests/test_v1_ddpo.py`, adding `P2_RSL_` to the `later` prefixes.
3. **Teammate content preserved.** Against `origin/main` there are 2,678 additions and 1 modification (`.gitignore`).
   Main's `.gitignore` is `**/.DS_Store` plus a blank line. Both lines are still the first lines of the new `.gitignore`.
   Rules were only appended. No other file existed on main.
4. **Teammate branch untouched.** The push refspec updates only `main`. `origin/feat/nft-rubric-alignment` (`9954a3b`)
   is neither deleted nor modified. A later merge of it into the new main conflicts in `expr4/ext/estimators.py` and
   `expr4/ext/train_variant.py`. That conflict already exists against phase3, so the push does not cause it. The branch
   can still be merged or opened as a PR after conflict resolution.
5. **Credentials, own scan of all 2,679 tracked files plus all historical diffs.**
   - Searched for `sk-`, `ghp_`/`gho_`/`ghs_`/`ghu_`, `github_pat_`, `hf_`, `AKIA`, `AIza`, `xox[bp]-`, JWT-like strings,
     `Bearer`, `-----BEGIN … PRIVATE KEY`, and `password`/`passphrase`/`token`/`api_key`/`secret` assignments with
     values. **0 real hits.**
   - The only matches are:
     - a detector regex in `research/study10s/code/export_bundle10s.py`;
     - an `HF_HUB_DISABLE_IMPLICIT_TOKEN="1"` env flag;
     - a sentence saying that an SSH key "has a passphrase", with no value;
     - "AUTHORIZATION: 2026-12-18 APPROVE…" document headers.
   - None of these is tracked: `.env`, `credentials*.json`, cookies, `.pem`/`.key`, `.wrangler/`, `.gs`/Apps Script,
     Cloudflare/`CF_API` strings, `workers.dev`/`pages.dev`/`script.google` URLs.
   - Files deleted in history: only 4 YAMLs under `expr4/ext/gated/`.
6. **Account/host strings at the tip.**
   - The cluster account name and the cluster site name have **0 hits** in tracked text and in the text of the 21 PDFs.
   - The `<host fragment>` fragment appears only in the integration notes (see N1).
   - The dotted quads are NVIDIA wheel versions in `requirements_*.txt`.
   - The only e-mail-like strings are `@torch.no_grad`, `@pytest.*` and similar decorators.
   - `ssh 5090` (a host alias) appears in review/handoff text. It is not a host name or address.
7. **Binary/large files.**
   - No audio and no weights (`.wav .mp3 .flac .ogg .m4a .pt .pth .ckpt .safetensors .bin .npz .npy .onnx`). There are
     no LFS pointers.
   - Files > 5 MB are all ≤ 21.9 MB:
     - `trainlog_noids.csv`: run name, update and reward vectors;
     - `group_rewards_real_oldRM.csv`: run, update and rewards;
     - two report PDFs;
     - `all_logs_budget2560.json.gz`: decompressed, it holds reward arrays only, with no `mc_` ids, captions or ytids.
   - The large Phase-3 CSVs use opaque `e4_test_*`/`x_dev_*` ids, audio sha256 values and scores. They contain no
     captions or ytids.
8. **Held-out / confirmation sets.**
   - No file lists the frozen confirmation set (`final_eval_candidates` items 301–600), the Expr4 test prompts, or
     `LOCK.json`. `LOCK.json` appears only as a code/doc identifier.
   - `research/study10s/SPLITS_MANIFEST_public.json` holds counts and sha256 values of id lists only.
   - The real pool name appears only as a word in protocol sentences.
   - `mc_<12 hex>` dev ids: 64 distinct across the whole tree. They come from development evaluations, not the
     confirmation set.
   - `expr4/configs/data.yaml` has env-var names only.
9. **Blind-listening material.**
   - None of these is tracked: answer keys, anonymized-id↔model mappings, rater responses, subject data, `key.json`,
     `.wrangler/`.
   - The deployed website builder (`scripts/listen_*`) is absent from the tree.
   - `expr4/phase3/tables/table07_human_preference.csv` is a header only.
   - `temporal_nft/scripts/formal_report.py` draws its key with `SystemRandom` into an untracked folder.
   - The listening FAQ appendix (MD and PDF) says that it publishes no anonymized codes.
10. **PDFs.** I extracted the text of all 21 PDFs with `pdftotext` and grepped it with all of the patterns above. I
    found no credentials, account or host names, absolute paths, e-mail addresses, IP addresses, or caption lists.
    "5090" appears only as the GPU model name.
11. **Tests (sanity).**
    - The tree equals phase3 `8833555` plus the notes, so the builder's lab results apply. The one changed test was
      re-checked locally.
    - I exported `329cb93` (`expr4/`, `temporal_nft/`, `scripts/`, `rm/`) to a scratch folder and set `GCCA_ROOT` to
      the local GCCA checkout. Results on Windows with Python 3.11:
      - `expr4/tests/test_v1_ddpo.py`: **11 passed**;
      - `expr4/tests/test_blind_test.py`: **9 passed**.
    - I did not rerun the full suites.

## Non-blocking findings (recommended, none required before the push)

- **N1. The integration notes contain a host-name fragment and stale facts.** The file itself becomes public.
  - Line 102: the literal `<host fragment>` (a fragment of the cluster host name, and one of the strings the user listed). It
    does not identify the host by itself. Recommend rewording it to "cluster user/host names".
  - Lines 109–110 and 158 link the public placeholder `frozen_candidate_list` to the real pool name. This is a name only,
    not the contents, and the name is already public. Optionally soften the wording.
  - Stale facts:
    - Lines 3–6 say "adds two commits". There are now three: `a85dfc0`, `9659406`, `329cb93`.
    - Lines 5 and 10 say "byte-identical to P3 at 2414fa3 (2,678 files)". It is now P3 at `8833555` plus this file,
      2,679 files.
    - §5 says the `test_v1_ddpo` failure "should be fixed on P3". It is now fixed (`8833555`) and included.
  - I found nothing that explains how to reconstruct a blind-test key. Item 6.1 only says to "review how blind_test.py
    takes its seed". There are no absolute cluster paths; `<SHARED>` and `<cluster-user>` are placeholders.
  - A follow-up commit on the branch keeps the push a fast-forward.
- **N2. The cluster account name is in history, not at the tip.**
  - Commits `1987bb1` and `c8114e7` added an absolute cluster path containing the account name to two review files
    under `expr4/phase3/reviews/`. Both were redacted at the tip (`c57b346`, `03edfe7`).
  - After the fast-forward these commits are reachable from `main`. They are already public on 15 and 4 remote branches
    respectively, so the push creates no new exposure.
  - The real fix is a history rewrite plus force push on many branches, which policy excludes.
  - Accept as residual risk. The notes' hygiene table scans only the tip and should say so.
- **N3. `expr4/blind_test.py` uses a public fixed seed.**
  - `expr4/configs/eval.yaml` sets `blind.seed`. Question order and the A/B/C model assignment are then determined only by
    public code and config.
  - Not in use yet: `table2_human` is Pending, and the deployed site uses a different builder.
  - The file has already been public on several branches since 12-17.
  - **Must fix before the Expr4 questionnaire is given to raters:** use a private seed from an env var, or
    `SystemRandom` as `formal_report.py` does.
- **N4. MusicCaps ytids and truncated captions.**
  - `notes/night3_data/report.md`, `notes/overnight_report_raw.md` and `notes/overnight_report.md` list 32 distinct
    ytids with truncated captions. They come from the 11-29 listening set (40 prompts drawn from the public 553-prompt
    MusicCaps test split).
  - These files have been public on PR #1 since 11-29. They are public dataset content, not the frozen confirmation set
    and not the Expr4 test set.
  - `scripts/make_musiccaps_split.py` reproduces that split by design. Accept.
- **N5. GitHub side effect: PR #1 will be marked merged.**
  - PR #1 (`add-code-and-release` → `main`, head `49e201c`) has its head as an ancestor of `329cb93`, so GitHub will
    auto-mark it **merged** after the push.
  - PR #2 (draft, base `add-code-and-release`) is unaffected.
  - No branch is deleted.
- **N6. Not included in this push.** `codex/expr4-phase2` (9 commits) and the teammate's `feat/nft-rubric-alignment` are
  not in main. This is intentional and documented. The root README does not yet point to `expr4/`; optional.
- **N7. Listening FAQ.** It says Base and Adaptive PI sound almost identical in the old five-method set. This applies
  only to the retired set. Note it if that set is ever reopened.

## Push guidance

Right before pushing, run `git fetch origin` and confirm that `origin/main` is still `a8f5284`. Then run
`git push --dry-run origin integrate/main-20261221:main`, followed by the same command without `--dry-run`. Never use
`--force` or `--delete`. If someone moves `main` in the meantime, the push is rejected as non-fast-forward; that is safe.
Re-review in that case.
