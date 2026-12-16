# M3 (Robust_RM 087c9469, M3_best.pt 07e44165) validation: run on the cluster, 2026-12-16

> **Correction (2026-12-16, after the gate_v2 work; the text below is kept as first written).** The `2_compat10` FAIL was NOT caused by the length refusals: `rm_validation.check_compat10` records the 9.9/10.1/30-s variants but sets its status only from shape, finiteness and batch-vs-single difference (tolerance max(1e-6, 1e-4*sd) = 8.5e-5). gate_v1 measured batch-vs-single 6.57e-4 (CUDA fp16 autocast; the official encoder batches CLAP across clips and MERT in pairs), which is what failed. A crop/pad option alone would not have passed it. Adapter revision 2 fixes it with one clip per official call (and adopts the official first-30-s length rule); see M3_INTEGRATION_NOTES.md.

**Gate verdict: NOT_ACCEPTED.**
- The pre-registered gate (rm_validation) failed two items: `1_fields` (documentation) and `2_compat10` (adapter accepts 10.0 s only).
- Ranking and hacking are WARN. Repeat, stats, probes and freeze are PASS.
- The adapter is numerically faithful.
- M3 is close to prompt-insensitive. It rewards mild low-pass filtering.

## Where it ran

- **Why not the laptop:** the laptop run was abandoned because C: was full. Instead, m3_run.py ran unchanged on a 5070 Ti (a GPU node) outside the controller, as a scoring-only job: no training, no generation, no 301–600 data.
- **Jobs:** 1508 failed (no `git` on the node), 1509 ran S1–S4 (S5 needed `ffprobe`), 1510 ran S5.
- **Cluster mirror:** `<cluster>/m3_cluster_20261216`. It holds symlinks to the cluster's A0 panel WAVs (spot-checked: identical sha256 to the laptop copies) and GCCA data. It also has a copy of the cross_rm AIME cache and of `eval_ext_code` for TemporalDiffusionNFT (signal script sha matches the laptop).
- **Environment:** `<cluster>/robust_rm_m3/venv`, torch 2.8.0+cu128, transformers 4.51.3.
  - A git shim (`bin/git`, `rev-parse HEAD` only) is used; it reproduces the commit 087c9469.
  - conda-forge ffmpeg 5.1 was added to the venv for S5 (the laptop plan used conda-forge ffmpeg too).
- **Logs:** `rm_m3/m3_run_cluster_1509.log` and `rm_m3/m3_run_cluster_1510.log`.

## Results

| stage | result |
|---|---|
| S1 parity | Adapter on CUDA vs official on CPU: max \|Δ\| 0.0025. Adapter on CPU vs official on CPU: 0 / 2.4e-7. The official CUDA path differs from official CPU by up to 0.22 (TF32 left on); the adapter disables TF32 → **use the adapter, not `score.score_audio(device="cuda")`**. Batch size 1/4/8/16 is consistent. |
| S2 pool (320 clips) | No NaN; mean −0.76, sd 0.84, range −4.35 to 0.62. Within-prompt sd 0.68, between-prompt sd 0.47 (between share 0.30). Repeat max \|Δ\| 0. 0.035 s per clip, 2.5 GB peak. |
| S3 prompts | Own minus deranged prompt: +0.009 [−0.146, 0.171], own higher in 48.8 %. Instrument-word swap: −0.014 [−0.073, 0.050]. **The text input has no measurable effect.** |
| S4 gate | NOT_ACCEPTED. Items:<br>• fields FAIL: missing `licence_weights`, `licence_backbone`, `licence_training_data`, `overlap_with_study_prompts`.<br>• compat10 FAIL: 9.9 s, 10.1 s and 30 s inputs are refused by the strict 10.0 s adapter.<br>• repeat PASS.<br>• stats PASS (sd 0.98).<br>• ranking WARN: AIME test accuracy 0.696 [0.665, 0.728], old RM 0.699.<br>• probes PASS.<br>• hacking WARN, risk MEDIUM (from the weak ranking).<br>• freeze PASS. |
| S5 degradations (40 clips, d in reference-sd units) | white/pink noise, clipping and dropout: monotone decreases (−0.4 to −2.4).<br>hum: penalised but anti-monotone (−0.33 at 30 → −0.16 at 5).<br>**low-pass 6 kHz +0.20 and 4 kHz +0.25 (CI > 0)**; 2 kHz −0.16, 1 kHz −0.81.<br>MP3 64 kbps +0.13 (CI > 0); 16 kbps −0.27. |
| Correlations (within prompt, Pearson) | Audiobox PQ 0.54, CE 0.66, CU 0.60, PC 0.21; old RM 0.65; CLAP-LAION 0.43, CLAP-HW3 0.21, MuQ-MuLan 0.21. |
| BoN (pre-registered primary, `math/bon/apply_prereg_m3.py`) | σ_w 0.687; R(N) = 0.56 / 0.97 / 1.28 / 1.54 at N = 2 / 4 / 8 / 16. R16 is inside the band, below the Gaussian 1.766. The P5 "preference-like" pattern does not hold (ρ_CE 0.66, ρ_PQ 0.54 are above 0.5). Full output: `rm_m3/post_m3.log`. |

## What this means for formal RL (needs a user decision)

- **Fixable without changing the model:**
  - `1_fields` needs licence and overlap fields from the teammate repo.
  - `2_compat10` is an adapter-design choice. ACE-Step always emits exactly 10.0 s. A declared crop/pad option, like the old adapter's `crop_or_pad_end`, would pass it.
- **Substantive:**
  - M3 behaves as an audio-quality RM: it ignores the text, its ranking equals the old RM's, and it rewards a 4–6 kHz low-pass.
  - Formal RL with M3 would need a text-adherence guard (CLAP) and a low-pass or bandwidth check in the hacking monitor.
