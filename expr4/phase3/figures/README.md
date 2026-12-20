# Expr4 Phase 3 figures

All figures come from saved CSV files through one script, `expr4/phase3/plot_results.py` (Matplotlib). Regenerate
them with:

```bash
python expr4/phase3/plot_results.py --tables expr4/phase3/tables --figures expr4/phase3/figures   # all
python expr4/phase3/plot_results.py --only fig01 fig02                                            # a subset
```

The script never trains or generates. A missing input file, or a missing row, is drawn as "NA (pending)", never as
zero.

**Style.**
- White background, DejaVu Sans, 10 pt axis labels, 9 pt ticks and legends, 1.8 pt lines, light horizontal grid,
  tight layout.
- PDF and PNG (300 dpi) with identical content.
- Width 7.2 in for multi-panel figures.
- **Palette and order:** B0 #777777, B1 #607D8B, B2 #B65C62, B3 #52677D, R0 #563D7C (circle), R1 #D5A526 (square),
  R2 #9B78C6 (triangle). Order is always B0, B1, B2, B3, R0, R1, R2.
- **Stage-0 extra sources:** B2s43 and B2s44 are the B2 recipe at seeds 43 and 44. They are drawn in tints of the B2
  colour (#CC8A8E, #8F4349), directly after B2.

| Figure | Input CSV | What is plotted | Checkpoint type | CI method | Status |
|---|---|---|---|---|---|
| `fig01_offline_corruption` | `tables/table02_offline_robustness.csv` | Paired deltas (corrupted minus clean) for M3, Audiobox CE, Audiobox PQ, calibrated AB (z), R1 and R2. Corruptions: LPF 8/6/4 kHz loudness-matched (LM), raw LPF 4 kHz, Gaussian noise at 20/10 dB SNR, MP3 at 64/32 kbps. One point per source, n = 100 D100 prompt pairs each | Existing baseline checkpoints (B0 Base; B1 = A1 DDPO r200; B2 = A3 NFT r200; B2s43/B2s44 = formal NFT recipe r200; B3 = NFT c_ref = 1 r200) | 95% paired prompt bootstrap, 4000 draws, `default_rng(42)` | Stage 0 |
| `fig02_offline_model_scores` | `tables/offline_reward_scores.csv` (variant = clean) | Distributions (box + points) of calibrated M3, AB, R1 and R2 per source. Dashed line = B0 mean. The labels under the boxes are automatic-metric candidate labels, not human judgments | As fig01 | — | Stage 0 |
| `fig03_reward_curves` | `tables/table03_validation_metrics.csv` | Validation M3, CE, PQ, AB (z), R1 and R2 versus optimizer updates for R0/R1/R2. Every arm is scored with the same reward definitions | EMA (primary) for the new arms; B0 shown as a dashed reference | — | pending (training) |
| `fig04_quality_curves` | `tables/table03_validation_metrics.csv` | CLAP (higher is better), FAD (lower is better) and KL-PaSST (lower is better) versus updates | EMA | — | pending |
| `fig05_training_stability` | `tables/training_stability.csv` (arm, seed, update, ref_mse, grad_norm, nft_loss, weighted_ref_loss, batch_reward_std, adv_std) | Per-update training diagnostics. Failed updates are kept | raw training state | — | pending |
| `fig06_final_test_metrics` | `tables/table04_final_test_metrics.csv` (optional `<metric>_ci_low/_ci_high`) | Final test M3, CE, PQ, CLAP, FAD and KL-PaSST across comparable arms | update-50 EMA for new arms; baseline weight type as recorded in the table | Paired prompt bootstrap (distribution-level metrics re-estimated per resample) | pending |
| `fig07_reward_quality_tradeoff` | `tables/table03_validation_metrics.csv` | Validation M3 versus CLAP and versus FAD, labelled by update. Descriptive only, not proof of hacking | EMA | — | pending |
| `fig08_spectral_diagnostics` | `tables/per_sample_scores.csv` (test) + `tables/table02_offline_robustness.csv` | Spectral centroid and rolloff-85% distributions on matched test clips (rolloff = `eval.py` rolloff85 on the channel mean at the native rate). Third panel: B0 paired LPF (LM) response of z(M3) and AB (z) | test: final EMA | Third panel: as fig01 | partial (third panel only) |
| `fig09_human_preference` | — | Not drawn until actual human labels exist | — | — | pending |

## Metric definitions

- **M3:** team Robust_RM M3 (commit 087c9469, `M3_best.pt` sha256 07e44165…), prompt-conditioned, whole-clip scalar,
  higher is better. Stage 0 scores it on CPU. MERT runs in fp32 there, whereas the GPU path uses fp16 autocast. CPU
  and GPU values differ by up to 4e-3, so the two are never mixed.
- **CE / PQ:** Audiobox Aesthetics Content Enjoyment and Production Quality (official checkpoint and preprocessing,
  1–10 scale). Stage 0 scores them on CPU. CU and PC are never used.
- **Calibrated rewards:**
  - z_k = (r_k − mu_k) / max(std_k, 1e-6), using the population mean and std (ddof = 0) on the calibration set.
  - AB_raw = (z_CE + z_PQ) / 2, re-standardised to z_AB on the same set.
  - R0 = z_M3; R1 = (z_M3 + z_AB) / 2; R2 = min(z_M3, z_AB).
  - Stage-0 calibration is **PROVISIONAL**: it uses the B0 D100 clean clips. The official calibration will use Base
    train-split audio from a later GPU item. To apply it, rerun `run_job.sh aggregate --calibration
    calibration.json`, then this script.
