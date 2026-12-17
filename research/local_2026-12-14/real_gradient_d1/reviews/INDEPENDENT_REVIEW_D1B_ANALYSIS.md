VERDICT: ADOPT. No MAJOR findings. 11 MINOR findings: robustness guards and documentation. None of them changes a number or a reading on the current D1b inputs.

# Independent review of the D1b pre-registered analysis (before evaluator scores are analysed)

- Reviewer: independent Claude agent (Opus 5.5), read-only review, 2026-12-14 20:34.
- Scope: `code/d1b_jq.py` checked against `D1B_DESIGN.md`. The 16:10 and 16:27 addenda override the original text, and the 20:22 lock fixes the implementation choices. Also reviewed: `code/d1b_window_scores.py`, `code/d1b_repro.py`, and the parts of `code/d1_analysis.py` that d1b_jq uses (Space, block_mean, load).
- Not touched: the evaluator cache (`research_private_2026-12-13/d1b_2026-12-14/cache`). No evaluator score was opened or computed.
- Real inputs inspected (structure only, no values or identifiers printed):
  - The manifest: column names; per-checkpoint counts of rows, groups and complete groups; whether prompt_key and caption are unique and consistent; whether `r` parses as JSON, has length 30 and contains NaN; pairing across checkpoints.
  - The two slim Gram files: keys, shapes, dtype, label-name counts, block edges, gram_kind and symmetry.
  - The local audio folder: file-type counts only.
- All tests used random numbers only and live in `<local-path>` (`synth.py`, `reading.py`, `perfam.py`, plus the inline resample/MuQ check).

## SHA256 of reviewed files

| file | SHA256 |
|---|---|
| D1B_DESIGN.md | c27214784ed8aa91daa503db866cab57ef8b9bc841bda63e826ba744419194dd |
| code/d1b_jq.py | d7f3ad4a9142eb68f99cabec07d7b4c7b37abde68a411dc17bc722a4e6e4048b (= 20:22 lock) |
| code/d1b_window_scores.py | c21b2e8416b227448a596f78cb9c8ecfe24a2b9c06a670e83b901b4c5aeee983 (= lock) |
| code/d1b_repro.py | c470e8c202c5ec538e4e65cc96c5d46452d1bc49620dc95a35707ac7eeed6f24 (= lock) |
| code/d1_analysis.py | 58fe31d4e722989d1487078aac00bd4923945ba232a2043ec4b5e005912f24a9 (= lock) |
| ../local_eval_2026-12-14/eval_std/extract.py | 294261716abe971d2df84f7b1a42fc9a27d430f41183add24227020c160ce94b |
| ../local_eval_2026-12-14/eval_std/core.py (SR, N, load) | 06a5c40eca83bff5f784cf1b05774f52f79ba92ba62e0ac6fe9e0da66466cfb7 |
| ../final_project/rm/audiobox_features.py | 6142e09a56df22243a7f13154e198d1833410e8d6e84895f038fdd4953f62581 |
| vendor audiobox_aesthetics/infer.py (make_inference_batch) | 0dd81c8952f0fdb9c706da5cae0b75b859e26720a6c08034dcfb23244f8c9733 |
| site-packages muq/muq_mulan/muq_mulan.py (muq 0.1.0) | 594843bf29efed147f97768c60946d8e247dce183af085fc5dffcd3d03a7164e |
| inputs (structure only): manifest_d1b.csv | 855cd04eb8c7d8042464040e2b253a6e9af34539d26e831de1a0ac3f935fbed5 |
| inputs (structure only): slim_A3.pt | 6d1924c5d7ea5c7fd29f3e11dc3ac8c99311e9cc2eeee834cc6785e068728b30 |
| inputs (structure only): slim_A6.pt | 261aeb38f1bb3061fbb6279c5a27a39010ff3e7d3a8d1f74eca8f3c42137e1db |

## The nine checks

**1. J^q estimator: PASS.**
- `unit[i,b] = <d_{g,i,b}, u_-g>/|u_-g|` is computed with `S.units(g, e_i e_b^T)` and `S.ip`.
- `J[k,b] = sum_i dev[i,k] unit[i,b] / G`, where `dev` is centred per window over samples. The rows are score windows k and the columns are gradient blocks b.
- `u_-g` is the mean of `S.comp(h, "glob")` over the other used groups. It comes from the job's own slim Gram, which `d1b_repro.py` builds from the D1B file, not from the D1-ext file.
- An independent implementation (explicit random vectors, Gram = V V^T, masked seconds included) agrees to 1e-16 on every float64 family.
- The MuQ_text family agrees only to 2e-7. The cause is float32 scores (see m5).

**2. Standardisation, global/Delta, estimability gate, ratio difference, jackknife: PASS.**
- `zstd` z-scores each group's 4 x 6 scores together, as the 20:22 lock specifies. RM is standardised the same way and RM_raw is also reported.
- `global = sum(J)/K` and `Delta = tr J - global`. Both are reported separately.
- The gate is `|z_global(RM)| > 2 and |z_global(s)| > 2` (strict, matching "> 2 SE"). A NaN z counts as not estimable.
- The ratio difference `ratio_RM - ratio_s` gets a group-jackknife SE and a z.
- The jackknife uses the standard leave-one-group-out formula. It matches s/sqrt(n) for a mean to 3e-17.
- All values match the independent implementation to 1.7e-7 (float32-limited).

**3. Tail row total, tail diagonal and tail-row cosine: PASS.**
- `Jm[-1].sum()` and `Jm[-1,-1]` are reported with z.
- The cosine is a single value: between the group-mean rows `J_RM[-1,:]` and `J_s[-1,:]` (length 6), both standardised, with a jackknife SE.

**4. The two gradient-free reference quantities: PASS.**
- The first is the mean within-prompt Pearson correlation of RM and PQ tail-window scores. Groups with zero variance are skipped and `n_groups` is reported. Standardisation does not affect it.
- The second is the per-group `mean z_RM[:,tail] - mean z_PQ[:,tail]`, averaged over groups, with a jackknife SE.
- Both match the independent implementation to 3e-17.

**5. Reading table: PASS.**
- I copied the branch block straight from the source and ran it on a grid of values (value, z, cosine), including the boundaries z = ±2, cosine = 0.3 and 0.5, and NaN. Against an independent encoding of the 16:27 table (item 4) there were 0 mismatches.
- The middle region ("inconclusive") is reached by every other combination, as the table requires. A NaN cosine gives "inconclusive".
- Only PQ drives the reading. CE, CU, PC and MuQ_text are descriptive only.
- A6 also gets a reading string; see m6.

**6. Diversity: PASS.**
- It uses the full-clip MuQ embedding. This is the same call as extract.py's "full", which `panel_quality.py` uses. The distance is 1 − cos after L2 normalisation.
- Within-prompt diversity is the mean over the 6 pairs of 4 same-prompt clips.
- Between-prompt distance follows the 20:22 lock: for each prompt, the mean distance to the samples of every other common prompt, then the mean over prompts.
- Prompts are paired on the common set, and the difference is A6 − A3. The bootstrap resamples prompts 10000 times with a fixed seed.
- The percentile indices [250] and [9749] match `np.quantile` to 5e-8.
- "Lower" means `hi < 0`, i.e. the 95% CI excludes 0.
- The means match the independent implementation to 2e-8.
- On the real manifest the pairing holds: 34/34 common prompts share the group index and the seed.

**7. File validity and sidecar equality: PASS.**
- Groups are restricted to `g < S.n`. For A6 this is 34, which equals the number of completed groups and of manifest groups. A group needs all 4 samples present with a scored `.npz`. A group with a missing clip is dropped (tested).
- Sidecar rewards must equal the Gram rewards within 1e-4 on valid seconds. Two cases raise an error (tested):
  - a reward perturbed by 1e-3;
  - two swapped sample rows.
- Two limitations, neither live on the current data:
  - An all-NaN sidecar passes the check silently (m1).
  - An unparsable or short sidecar crashes the run instead of skipping the group (m2).
- Real manifest: 0 unparsable, 0 NaN, all length 30, all groups complete (44 and 34).

**8. d1b_window_scores.py: PASS.**
- `core.load` requires exactly 1,440,000 samples at 48 kHz. The windows are `x[:, 240000k : 240000(k+1)]`, i.e. [5k, 5k+5) s, downmixed to mono by averaging channels.
- Audiobox: `make_inference_batch` turns a 5 s window into one zero-padded, masked 10 s window, and the aggregated score equals that window's score.
- Audiobox axis order: `AXES` in audiobox_features is `["CE","CU","PC","PQ"]`, and `d1b_jq.AXES` uses the same order, so column 3 is PQ.
- MuQ: resampling 48 kHz to 24 kHz gives exactly 720000 samples (tested). `reshape(6, 120000)` row k equals samples [120000k, 120000(k+1)), i.e. the same seconds as the Audiobox windows.
- Text similarity uses L2-normalised window and caption vectors.
- MuQ-MuLan loops each 5 s window to 10 s (m9).

**9. Indexing, sign, NaN, degenerate groups, identifiers: PASS.**
- No off-by-one or sign error was found. The tail is index −1, i.e. window [25, 30) s. Centring is `q − mean_i q`. The orientation [k, b] is the same for every family.
- NaN handling is safe where it reaches a reading:
  - a NaN z or cosine gives "not estimable" or "inconclusive";
  - a NaN SE gives a NaN z.
- Silent behaviours exist (m1, m3, m4), but none is triggered by the real inputs.
- Identifiers: the output JSON holds only aggregate statistics. A full end-to-end `main()` run on synthetic data with marker strings placed in captions, uids and prompt keys left 0 markers in the output. Prompt keys are kept in memory only, for pairing. Error messages contain only group indices; in d1b_window_scores the uid appears on the console only.

## Findings

No MAJOR findings.

**MINOR findings: code robustness.** None of these changes a result on the current manifest and slims; I checked their structure.

- **m1. The sidecar check ignores NaN.** `np.abs(np.where(m, side − r, 0)).max() > 1e-4` is False when `side` contains NaN, so a corrupt sidecar passes (test t4b). Fix: require `np.isfinite(side).all()`, or test `not (diff.max() <= 1e-4)`.
- **m2. Bad sidecars crash instead of being skipped.** An unparsable or wrong-length `r` raises an exception and aborts the run. Design item 6 says such files should be excluded. Crashing is the conservative failure (it cannot silently change a number), and the real manifest has no such rows.
- **m3. Prompt keys are not validated.**
  - `prompt_key` is taken from sample 0 without checking that all 4 samples agree (t4g).
  - `diversity()` builds a dict keyed by prompt, so a prompt that appears in two groups silently drops one of them (t6).
  - Real manifest: keys are consistent within each group and unique within each checkpoint (44/44 and 34/34). Suggest asserting both conditions.
- **m4. A zero-variance group stays in the count.** `zstd` returns zeros when a group's 24 scores are constant. That group still counts in n and pulls J toward 0. This is practically impossible for continuous model outputs. Suggest counting or flagging such groups.
- **m5. Evaluator scores are standardised in float32.** The `.npz` files store float32, so `zstd` runs in float32 and adds about 1e-7 relative error (MuQ_text 2e-7 in the synthetic test; the float64 families agree to 1e-16). This is negligible next to the jackknife SEs. Suggest `.astype(np.float64)` for hygiene.

**MINOR findings: documentation and pre-registration clarity.**

- **m6. A6's reading string is not labelled.** `A6_2560.PQ_reading` is written with the same wording as A3's. The pre-registered prediction and refutation apply to A3_2560 only, and A6 is descriptive. Label it in the write-up or in the output.
- **m7. H-loc has a design gap, not a code error.** No rule is pre-registered for the case where both |global z| > 2 but a global is negative, i.e. the signs disagree:
  - Δ/global flips meaning when global < 0. With global_PQ significantly negative, `diff_RM_minus_s > 0` would not mean "RM is more local".
  - Recommend adding one sentence to the next design section before scores are analysed: "the H-loc ratio comparison is interpreted only if global(J^u) > 0 and global(J^q) > 0; otherwise it is reported as sign-discordant and not interpreted as a locality comparison".
  - Also, `ratio_RM`'s SE is computed but not written to the output (only `ratio_s_se` and `diff_se` are).
- **m8. The between-prompt bootstrap is approximate.** Each prompt's between value is computed against the full common set and is not recomputed when prompts are resampled. The CI is therefore approximate. No direction was predicted for between-prompt diversity, so no reading depends on it. Document this.
- **m9. MuQ short-window handling is not documented.** For a 5 s input, MuQ-MuLan's `_get_all_clips` (muq 0.1.0) builds one 10 s clip by appending the window to itself (tested: the clip equals [w, w]). The docstring documents only the Audiobox padding. This affects MuQ_text, which is descriptive only.
- **m10. Provenance gaps.**
  - (a) The manifest builder is not in the lock and was not reviewed. It is the step that maps sidecar to group/sample and supplies prompt_key, caption and `r`.
    - The sidecar-equality check is a real clip-to-gradient mapping check only if the manifest's `r` was read from each clip's sidecar rather than copied from the Gram.
    - Caption-to-clip correctness affects MuQ_text and is not covered by the reward check.
    - Recommend recording the builder (or a description of it) and the manifest SHA256 `855cd04e…` in the lock.
  - (b) `results/d1b_repro_A3.json` and `results/d1b_repro_A6.json` lack the `group_keys` and `file_keys` fields that the locked `d1b_repro.py` writes. So they are not the script's raw output; they look like its stdout re-indented. Note how they were produced. The pass verdict itself is not in question.
- **m11. Output format.**
  - The output contains NaN tokens (`allow_nan=True`), so it is not strict JSON.
  - The `J_mean` orientation, [score window k][gradient block b], is not labelled in the output.

**Informational: no action needed.**

- **Jackknife and u_-g.** Jackknife replicates reuse `J[g]` computed with the full-sample `u_-g`. They do not recompute `u_-g`. This is the same approximation as in D1 and D1-ext, so J^u and J^q are treated identically.
- **Cross-group inner products are sketched.** The Gram is hybrid (CountSketch across groups), so every `<d_{g,i,b}, u_-g>` uses sketched cross-group products. This is shared by J^u and J^q and was validated earlier (`sketch_validation`). The reproducibility gate compared within-group blocks only.
- **The estimability gate uses standardised RM.** This follows the 20:22 lock's definition of J^u. The z = 2.25 quoted in the 16:27 addendum is for RM_raw, and the standardised-RM z may differ (possibly ≤ 2, which would make every H-loc "not estimable"). Both global z's are in the output; quote both in the write-up.
- **Dropped groups change u_-g.** `u_-g` is averaged over used groups only. If a group were dropped for a missing clip, RM_raw would no longer reproduce D1-ext exactly. On the current manifest no group is dropped.
- **d1b_window_scores relies on fixed file contents.** It has no runtime assertion of the Audiobox axis order (it relies on audiobox_features.py, hash above). Its cache files carry no version stamp; it reuses any existing `uid.npz`.

## Suggested handling

- No code change is required before the run.
- If the author applies m1, m3, m5 or m6, these are guard and label changes only. Record the new hash in the next design section, as the 20:22 lock already provides for.
- m7 (the sign rule for H-loc) and m10a (manifest provenance) should be written into the design before the evaluator-score analysis is run. They need no code change.
