DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 37c39447cd12f8fc146190afc89de0256d01d97c6bc8f16b02159f22214e93f9 (698 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Wave 26j delta review after the resume-blocker fix (1270823; range 68a3fef..1270823)

Verdict: the REJECT blocker in REVIEW_P26J_P3E.md is cleared by its own option (a). Nothing else is widened. No new blockers.
1. Scope of the fix.
   - `allow_code_diff` appears only in the 9 `P3E_FORK_R{0,1,2}_s{42,43,44}.yaml` files, each with exactly [ext/p3e.py, ext/p3_train.py, ext/train_variant.py]. The R3 forks and the smoke fork have no override, so they keep the default (`p3e.py:658`).
   - Matching (`p3e.py:576`): exact match or suffix match. Against the 23 record keys, each new entry matches only its own file.
2. Measurement re-check (coderec.json against the git blobs, 1270823):
   - p3_train 97facd2b = 05b6543 (the s42 chain). 8096e103 = f23d84d = 1270823 (s43/s44).
   - train_variant f84a243a = 05b6543/f23d84d. At 1270823 it is 96c2ee01.
   - Recomputed over all 15 expr4 keys: s42 R0/R1/R2 differ in {train_variant, p3_train}; R0 s43/s44 differ in {train_variant}. This matches the lead.
   - `code_diff` is symmetric, so I also checked the key set. full_code_record = T.code_record (14 files; train.py is unchanged, 411e092a) + EXT_CODE (3, unchanged) + P3_CODE (5) + P3E_CODE (p3e.py). That is the old 22 keys plus ext/p3e.py, which is allowed. No new unallowed key.
   - The 7 non-expr4 keys come from the shared environment. They are compared at run time, not by this wave.
3. Semantics.
   - p3_train 05b6543->1270823 adds a `seed` key and run_name/resolve_train(seed=42 default). At seed 42 the overrides, folder name and fingerprint path are identical.
   - train_variant f23d84d->1270823 has 6 deleted lines. All are replaced by branches gated on backend==acestep_v1 & ddpo, reference_term or ddpo_gates. None applies to P3 (diffusion_nft, no backend, no reference_term). The LR 4e-5 / c_ref 1 / EMA .99 / 4x4 / 4-timestep path is unchanged. This agrees with the "Diffs checked" bullet of REVIEW_P26J_P3E.md.
4. Bundle delta (git): 11 files, +20 lines.
   - 9 YAMLs, one line each.
   - P3E_PREREG.md: amendment W26J-1 appended. It is accurate: the R3 forks keep the default, and code_diff is still recorded.
   - The new P3E_CONSENT_RECORD_20261221.md, doc-only.
   - Manifest 697->698 is consistent with one new file. I did not re-hash the candidate tree.
5. Carry-over.
   - REVIEW_P26J_WAVE.md items 1–7 still hold: the plan is byte-identical (d19b19a5, 124 items), dependencies, priorities, Part A, the merge, safety and resume. Only the YAML bodies changed, and dependencies, lanes and priorities live in the plan.
   - Its D1 is reported done (consent.json written 09:34Z, verified 09:45Z). I did not verify that remotely.
   - REVIEW_P26J_P3E.md "Checks that PASS" 1–4 carry over unchanged. The fork logic is not edited, and the source stays read-only and fail-closed.
6. Residual (non-blocking): the R1/R2 s43/s44 source records were not loaded; only R0 s43/s44 were. They come from the same A4 deploy, so the same diff is expected. If they differ elsewhere, the fork refuses fail-closed (no corruption). The lead should confirm that P3E_FORK.json code_diff lists only allowed files.
Not verified here: lab tests at 1270823, the dry run (both still running; the deploy is conditional on them) and the remote consent file.
