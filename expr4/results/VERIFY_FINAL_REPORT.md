PASS-WITH-FIXES (fixes 1–3 applied by the coordinator after this check)

Checked: `final_report.md` against `results_cluster/` raw files, `data/`, `METHODS.md` and `SPEC.md`.
No numeric error was found. Four minor issues are listed under "Discrepancies" below.

## Recomputed and matched
- Table 1: all 9 means and all 9 CIs match `eval/set_metrics.json` and `results/table1_objective.csv`.
- Paired differences match: ddpo−base ΔCLAP −0.0179 [−0.0291, −0.0074], ΔFAD −0.05 [−0.29, +0.18], ΔKL −0.016 [−0.101, +0.057]; nft−base ΔCLAP −0.1136 [−0.1409, −0.0866], ΔFAD +5.89 [+4.07, +7.18], ΔKL +0.523 [+0.336, +0.712].
- "36% / 16% of prompts improved" matches `frac_positive`. I re-bootstrapped the per-sample CLAP and KL differences; CIs agree to the third decimal.
- Reference CLAP 0.331 and split-half FAD 5.01 ± 0.47 match.
- Validation M3 per round, both methods (20 prompts each): DDPO −0.922/−0.911/−0.898/−0.880/−0.928; NFT −0.922/−0.884/−0.562/−0.127/−0.245.
- 25-round windows: mean reward_mean, median grad_norm and max grad_norm match for every row shown. NFT 176–200 sd 1.02 vs 0.46 in the previous window (a doubling).
- Spectral table: all rows match; the val NFT/DDPO series (centroid, hf_ratio, bw30) also match.
- Counts: 200 rounds, 800 samples, 200 optimizer steps, 3200 backward calls, 0 skipped, 0 zero-variance rounds, 0 generation retries (300 test files, 0 retries in the manifest).
- Training resources:
  - Time: 2341.3 s (DDPO) and 2100.9 s (NFT). Per round, DDPO is 9.9 s and NFT is 8.9 s on average (range 8.83–9.78).
  - Peaks: trainer 7.14 GB, whole GPU 10.91 GB; RSS 5.95 / 5.73 GB.
- DDPO diagnostics: log-prob parity max 0.0033 with 0 events; KL max 0.0104, last 0.0003; mean-gap/σ max 0.605 (report 0.61).
- NFT diagnostics: reference deviation 1.565 at round 200; warnings on rounds 196–200 only.
- Data: 781 considered; rejected 661 + 14 + 5 + 1, which leaves 100. Pool split 62 + 1 + 1 + 36. Train-side pool 2663 rows, 436 kept, 36 duplicates removed, 400 after dedupe, val 20, train 200. 320 unique YouTube ids, no overlap across splits. Human set of 20 is a subset of test. Vocal-check stats match. Sampling-rate counts are 72 + 28. LOCK sha256 matches.
- Hyperparameters match `resolved_config.yaml` and `METHODS.md`:
  - Optimizer and training: lr 6e-4 / 1e-4, AdamW, clip 1.0, G = 4, 200 rounds, 4 timesteps per clip, 50 steps, shift 1.0, guidance 1.0, A clip 5, eps 1e-4.
  - LoRA: r 8, α 8, dropout 0, q/k/v/o, 5,505,024 trainable parameters, training fingerprint 6dd49a65.
  - DDPO: clip 1e-4, KL β 0.04, noise 0.7.
  - NFT: β 1, c_ref 1e-4, old-policy decay d = min(0.5, 0.001·round). The logged decay runs 0.001 to 0.2, so the cap is never reached.
- Checkpoint sha256 values (DDPO bd2a8350, NFT 12ccf16a) and the M3 weights sha256 match STATUS and the manifest.
- Privacy scan of the report found no absolute paths, user or host names, YouTube ids, or the string "<frozen-holdout pool name>". The report uses the placeholder `frozen_candidate_list`.
- Measurement versus 「推測」: findings are labeled correctly. The reward-hacking and DDPO-too-small-update statements are explicitly marked 推測.
- Public `results/*.csv` are byte-identical to the private copies. `set_metrics.json` differs (expected, redaction).

## Discrepancies (minor)
1. **§7, NFT late instability:** "梯度範數中位數升到約 10 倍" has no stated baseline.
   - Recomputed median ratio of window 176–200 (0.140) to the earlier windows: 3.9× vs 151–175 (0.035), 7× vs 126–150, 9.5× vs 76–100 (0.0147), 17× vs 1–25 (0.008).
   - Fix: name the baseline window or write "約 4 倍（相對 151–175）".
2. **SPEC §4 not reported:** validation monitoring includes CLAP, but the report gives validation M3 and spectral data only. No validation CLAP exists in the raw files either.
   - Fix: add a note that validation CLAP was not computed. Do not leave it silent.
3. **§4 vs §7 wording:** "ref deviation 1.565 (警示線 0.05)" compares a single-round value with a 20-round-mean threshold. The warning mechanism is the window mean (0.2002 to 0.3088 on rounds 196–200). Suggest clarifying.
4. **File name:** the report says `training_logs.csv` for per-round logs. The public file is `training_logs.csv`, but the raw per-run files are `training_log.csv`. This is consistent; no action needed.

## Not checkable here (controller or job records)
- Slurm job IDs 1551–1562.
- Smoke and test-generation timings (84 s, 212 s, 173 s, 155.0 / 159.4 / 155.8 s, 58 s, 4 s, 3 s).
- 5.9 GB and 7.8 GB smoke/generation peaks, the 2.6 GB RAM figure, and the 19.5 s reference-cache time.
- 0.0 max difference in the same-seed regeneration check.
- 528 files / 2.42 GB shared area.
- 5367-clip archive and its sha256 06784ceb.
- Model-commit and weight hashes other than M3 and the checkpoints (e432212f, 4177f600, ca1e85fe).
- Total parameter count 2,399,377,542.
- The independent-review claim in §8 item 6.
- The HTDemucs weight sha, which matches `dataset_statistics.json` and so is checked.
- The eval stage wall time (58 s in the report; `set_metrics.json` has 55.8 s inside the process, which is consistent with a job time).

## SPEC §9 coverage
Covered: data counts and filtering, model versions and weights, M3 inputs and scores, algorithm adaptations, LoRA, hyperparameters, rollout/update counts, GPU time and peak memory, evaluator settings, three measured results, deltas against A0, bandwidth anomaly, deviations, single-seed and 100-clip FAD limitations, measurement vs inference, completed/running/blocked/pending-human status, output paths, blind-test start and collection, reproduce and resume commands. The only gap is validation CLAP (item 2).
