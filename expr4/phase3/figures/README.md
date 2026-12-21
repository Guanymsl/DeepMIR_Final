# Expr4 Phase 3 figures

All figures come from saved CSV files through one script, `expr4/phase3/plot_results.py` (Matplotlib). The tables they
read are built from the saved run and evaluation records by `expr4/phase3/analysis/build_tables.py`. Regenerate them
with:

```bash
python expr4/phase3/analysis/build_tables.py <EXPR4_ROOT or a mirror of its text files> expr4/phase3/tables
python expr4/phase3/analysis/crosscheck_tables.py <EXPR4_ROOT or the same mirror> expr4/phase3/tables
python expr4/phase3/plot_results.py --tables expr4/phase3/tables --figures expr4/phase3/figures   # all
python expr4/phase3/plot_results.py --only fig01 fig02                                            # a subset
```

The scripts never train, generate or score audio. A missing input file, or a missing row, is drawn as "NA (pending)",
never as zero.

**Style.**
- White background, DejaVu Sans, 10 pt axis labels, 9 pt ticks and legends, 1.8 pt lines, light horizontal grid,
  tight layout.
- PDF and PNG (300 dpi) with identical content.
- Width 7.2 in for multi-panel figures.
- **Palette and order:** B0 #777777, B1 #607D8B, B2 #B65C62, B3 #52677D, R0 #563D7C (circle), R1 #D5A526 (square),
  R2 #9B78C6 (triangle). Order is always B0, B1, B2, B3, R0, R1, R2.
- **Stage-0 extra sources:** B2s43 and B2s44 are the B2 recipe at seeds 43 and 44. They are drawn in tints of the B2
  colour (#CC8A8E, #8F4349), directly after B2.
- **Training seeds of R0/R1/R2 (PHASE3_PREREG Amendment A4):** seed 42 is the primary result (thick line, or filled
  marker with CI). Seeds 43 and 44 are replications, drawn as thin dotted lines or hollow markers without CIs. The
  dashed grey horizontal line is always B0 Base.

| Figure | Input CSV | What is plotted | Checkpoint type | CI method | Status |
|---|---|---|---|---|---|
| `fig01_offline_corruption` | `tables/table02_offline_robustness.csv` | Paired deltas (corrupted minus clean) for M3, Audiobox CE, Audiobox PQ, calibrated AB (z), R1 and R2. Corruptions: LPF 8/6/4 kHz loudness-matched (LM), raw LPF 4 kHz, Gaussian noise at 20/10 dB SNR, MP3 at 64/32 kbps. One point per source, n = 100 D100 prompt pairs each | Existing baseline checkpoints (B0 Base; B1 = A1 DDPO r200; B2 = A3 NFT r200; B2s43/B2s44 = formal NFT recipe r200; B3 = NFT c_ref = 1 r200) | 95% paired prompt bootstrap, 4000 draws, `default_rng(42)` | done (Stage 0; PROVISIONAL calibration, see below) |
| `fig02_offline_model_scores` | `tables/offline_reward_scores.csv` (variant = clean) | Distributions (box + points) of calibrated M3, AB, R1 and R2 per source. Dashed line = B0 mean. The labels under the boxes are automatic-metric candidate labels, not human judgments | As fig01 | — | done (Stage 0; PROVISIONAL calibration) |
| `fig03_reward_curves` | `tables/table03_validation_metrics.csv` | Validation M3, CE, PQ, AB (z), R1 and R2 versus optimizer updates for R0/R1/R2 (updates 10/20/25/30/40/50). Every arm is scored with the same reward definitions (calibration sha256 `bcd1391c43ea…`) | EMA for the new arms (in-chain, RTX 5090); B0 as a dashed reference | — (20 prompts; per-checkpoint paired CIs are in `tables/validation_metrics.csv`) | done (3 seeds) |
| `fig04_quality_curves` | `tables/table03_validation_metrics.csv` | CLAP (higher is better; 20 prompts), FAD (lower is better; 19 prompts, descriptive) and KL-PaSST (lower is better; 19 prompts) versus updates | EMA | — | done (3 seeds) |
| `fig05_training_stability` | `tables/training_stability.csv` (arm, seed, update, ref_mse, grad_norm, nft_loss, weighted_ref_loss, batch_reward_std, adv_std) | Per-update training diagnostics, linear scales. `nft_loss` = NFT policy term; `weighted_ref_loss` = c_ref × reference velocity MSE; `grad_norm` = pre-clip norm. No update was skipped or failed | raw training state | — | done (3 seeds, 450 updates) |
| `fig06_final_test_metrics` | `tables/table04_final_test_metrics.csv` (`<metric>_ci_low/_ci_high`) | Final test M3, CE, PQ, CLAP, FAD and KL-PaSST across all comparable arms, n = 100 TEST prompts each | update-50 EMA for R0/R1/R2; B1/B2/B3 = existing raw r200 weights (no EMA); B0 = Base | Unpaired 95% prompt-bootstrap CI of each mean (4000 draws, `default_rng(42)`); FAD: the evaluator's set-level prompt bootstrap. Paired arm differences: `tables/table05_paired_deltas.csv` | done (s42 with CI; s43/s44 hollow) |
| `fig07_reward_quality_tradeoff` | `tables/table03_validation_metrics.csv` | Validation M3 versus CLAP and versus FAD, labelled by update, joined chronologically; B0 point at update 0. Descriptive only, not proof of hacking | EMA, seed 42 only | — | done |
| `fig08_spectral_diagnostics` | `tables/per_sample_scores.csv` (`primary` = 1 rows) + `tables/table02_offline_robustness.csv` | Spectral centroid and rolloff-85% distributions on the matched test clips (rolloff = `eval.py` rolloff85 on the channel mean at the native rate). Third panel: B0 paired LPF (LM) response of z(M3) and AB (z), from Stage 0 (CPU M3, PROVISIONAL calibration) | test: update-50 EMA, seed 42 (B1–B3 raw r200) | Third panel: as fig01 | done |
| `fig09_human_preference` | — | Not drawn until actual human labels exist (`tables/table07_human_preference.*` is a header only) | — | — | pending (no labels) |

## Metric definitions

- **M3:** team Robust_RM M3 (commit 087c9469, `M3_best.pt` sha256 07e44165…), prompt-conditioned, whole-clip scalar,
  higher is better. Stage 0 scores it on CPU. MERT runs in fp32 there, whereas the GPU path uses fp16 autocast. CPU
  and GPU values differ by up to 4e-3, so the two are never mixed. Phase 3 validation and test use the GPU path.
- **CE / PQ:** Audiobox Aesthetics Content Enjoyment and Production Quality (official checkpoint and preprocessing,
  1–10 scale). Stage 0 scores them on CPU. CU and PC are never used.
- **Calibrated rewards:**
  - z_k = (r_k − mu_k) / max(std_k, 1e-6), using the population mean and std (ddof = 0) on the calibration set.
  - AB_raw = (z_CE + z_PQ) / 2, re-standardised to z_AB on the same set.
  - R0 = z_M3; R1 = (z_M3 + z_AB) / 2; R2 = min(z_M3, z_AB). Validation and test report per-clip R1 / R2 averaged over
    clips.
  - Stage-0 calibration (fig01, fig02) is **PROVISIONAL**: it uses the B0 D100 clean clips. Phase 3 training,
    validation and test (fig03–fig08, except the third panel of fig08, which reuses table02) use the official
    calibration `ext/P3_CAL/calibration.json` (200 Base TRAIN
    clips, sha256 `bcd1391c43ea…`). To move Stage 0 onto it, rerun `run_job.sh aggregate --calibration
    calibration.json`, then this script.
- **CLAP / KL-PaSST / FAD / spectral:** the formal Expr4 evaluator. KL-PaSST = KL(softmax(reference) ‖
  softmax(generated)) per prompt; FAD = VGGish set-level Fréchet distance against the references of the same prompts.
  On VAL, one of the 20 prompts has no MusicCaps reference, so KL-PaSST and FAD use 19 prompts (prereg A2.4).
- **Reference deviation (`ref_deviation_D_mean`, validation):** the unified fixed-bank reference deviation (not the
  on-policy log value).
