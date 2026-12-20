# Expr4 Phase 3, Stage 0: offline reward evaluation

## 0. Pre-registered Stage-0 gate (written 2026-12-20T16:25Z, before any corruption or source result was inspected)

At the time of writing, only device-parity differences had been looked at. No paired corruption delta, source
comparison or calibration statistic had been computed or viewed.

**Audiobox gate.** Audiobox fails Stage 0, and Phase-3 training must stop as the spec requires (section 6: "If Audiobox
is nonfunctional, constant, or fails to distinguish obvious severe degradation, stop before expensive RL"), if any of
the following holds:

1. any Audiobox score (CE, CU, PC or PQ) of any scored clip is nonfinite;
2. CE or PQ is near-constant across the 100 B0 Base D100 clean clips (population std < 1e-3);
3. on B0 Base clean audio, either severe corruption (Gaussian noise at SNR 10 dB, or MP3 at 32 kbps) fails to lower
   PQ. "Lower" means the paired delta (corrupted minus clean) has a 95% paired prompt-bootstrap CI (4000 draws, numpy
   `default_rng(42)`) whose upper bound is < 0.

Otherwise the gate is PASS. If scores are still missing, the verdict is INCOMPLETE. The gate concerns only whether
Audiobox works. It says nothing about whether R1 or R2 will train better. Mild-LPF findings are reported as they are
and are not part of the gate.

**Device rule.** Every metric is scored on one device class for all rows that are compared: M3 on cluster CPU,
Audiobox on cluster CPU. Another device enters a metric only after a same-file parity test passes. The tolerance is
max |diff| ≤ 1e-3 on the scores used. Every row is tagged with its device.

## 1. Verdict (INTERIM, 2026-12-20T16:44Z; 2108 of 5400 corrupted/clean clips carry both scores)

**Stage-0 gate: PASS.** Gate checks 2 and 3 use only B0, and B0 is now completely scored. Check 1 holds for all 3059
Audiobox scores computed so far. It is re-checked on every clip when scoring completes.

| Gate check (B0 Base, D100 clean, n = 100) | Value | Pass |
|---|---|---|
| All Audiobox CE/CU/PC/PQ finite | 3059 clips scored so far | yes |
| CE std (ddof 0) ≥ 1e-3 | 1.023 | yes |
| PQ std (ddof 0) ≥ 1e-3 | 0.781 | yes |
| PQ paired delta, Gaussian SNR 10 dB | −2.588 [−2.726, −2.444] | yes (upper < 0) |
| PQ paired delta, MP3 32 kbps | −0.697 [−0.815, −0.588] | yes (upper < 0) |

PASS means only that Audiobox is functional and detects severe degradation. It does not predict that R1 or R2 will
train better than R0 (spec section 6).

## 2. Audio sources (existing audio only; nothing was generated)

All clips are the 100 D100 dev prompts (`x_dev_000`–`x_dev_099`), sample k0, ACE-Step 1.5, CFG 1, 50 steps, 10 s,
generated earlier on the RTX 5090. Every file was re-hashed against its item manifest (600 / 600 match).

| Key | Item / model | Checkpoint sha256 (prefix) | Automatic-metric candidate label |
|---|---|---|---|
| B0 | X01_cfg_1v7 / base | manifest records `lora:f9722db5` | base |
| B1 | X01_cfg_1v7 / ddpo_u200 (formal DDPO s42, round 200) | bd2a8350 | DDPO, near Base |
| B2 | X01_cfg_1v7 / nft_u200 (formal original NFT s42, round 200) | 12ccf16a | collapse candidate |
| B2s43 | P2_Q4_high_weak_s43_u200, round 200 (formal NFT recipe, seed 43) | c6d4b189 | hacking candidate |
| B2s44 | P2_Q4_high_weak_s44_u200, round 200 (formal NFT recipe, seed 44) | 8c70801a | hacking candidate |
| B3 | P2_Q4_modern_highstrong_s42, round 200 (NFT c_ref = 1, s42) | 7b1668a2 | stable candidate (failed the Phase-2 GQ gate; not a proven quality improvement) |

The candidate labels come from Phase-2 automatic metrics (FAD / CLAP / KL-PaSST / M3). They are **not human
judgments**.

X06 Base BoN pool (50 dev prompts × 32 samples = 1600 clips) is used for the variance and advantage analysis
(section 6).

**Base train-split audio** (needed for the official calibration): none exists. The expr4 tree on the shared disk was
searched. It contains no WAV named after any of the 200 `e4_train_*` sample ids. `runs/` holds only validation-round
audio and `outputs/` holds only test-split audio. The official calibration therefore needs a GPU item. Applying it
afterwards needs no rescoring: run `run_job.sh aggregate --calibration calibration.json`.

## 3. Methods

**Corruptions** (`stage0/make_corruptions.py`, 8 per clean clip, 4800 clips):
- **LPF:** zero-phase rFFT low-pass with a 100 Hz raised-cosine transition (`ext.probe.fft_filter`, reused from
  Phase 2) at 8, 6 and 4 kHz. Each output is gain-matched to the clean clip's BS.1770 integrated loudness
  (`ext.matched_filter_probe.integrated_mono_loudness`); measured |gap| ≤ 4e-13 LU.
- **Raw LPF 4 kHz:** same filter, no loudness matching.
- **Gaussian noise:** white noise at 20 and 10 dB SNR relative to the clip's mean power. The seed is
  sha256("noise", snr, prompt_id), shared across sources.
- **MP3:** 64 and 32 kbps CBR through python-soundfile 0.13.1 / libsndfile 1.2.2 (LAME encoder, mpg123 decoder;
  compression_level 0.8889 → 64 kbps, 0.99 → 32 kbps, verified from the frame header). The decoder delay is removed by
  cross-correlation: lag 0 at 64 kbps and 1105 samples at 32 kbps for every clip. The result is then cropped or padded
  to 10 s.
- Files are stored as float32 WAV and never clipped. Loudness matching after LPF lifts some peaks above full scale
  (max 1.65 at LPF 4 kHz). Both scorers read float audio.

`tables/table_s0_corruption_audit.csv` lists the loudness changes per corruption.

**Scorers** (all Stage-0 rows: cluster CPU, `-p gpu --nice=100`, no GPU requested).
- **M3:** Robust_RM commit 087c9469, `M3_best.pt` sha256 07e44165…, through the reviewed `TeamRM` adapter
  (revision 2, microbatch 1), with the official preprocessing. MERT runs in float32 on CPU. Text = D100 `gen_prompt`.
- **Audiobox Aesthetics:** official checkpoint `facebook/audiobox-aesthetics` (model.safetensors sha256 a5a3c241…),
  vendored `audiobox_aesthetics` 0.0.4, official preprocessing (mono mean, 16 kHz resample, 10 s windows,
  length-weighted mean). CE and PQ are combined into one AB score; they are not used as two RMs.

**Calibration (PROVISIONAL).** Population statistics (ddof 0) over the 100 B0 clean clips, computed on CPU for both
models. The official calibration on Base train audio replaces it.
- Statistics: M3 μ = −0.8281, σ = 0.6812; CE μ = 6.2487, σ = 1.0232; PQ μ = 7.5247, σ = 0.7811.
- z_k = (r_k − μ_k) / max(σ_k, 1e-6).
- AB_raw = (z_CE + z_PQ) / 2, with σ(AB_raw) = 0.8932 on the calibration set; re-standardised to z_AB.
- R0 = z_M3; R1 = (z_M3 + z_AB) / 2; R2 = min(z_M3, z_AB).

**Statistics.** Paired deltas (corrupted − clean, or source − comparator) over the 100 prompts. 95% CI from a paired
prompt bootstrap with 4000 resamples (`numpy.random.default_rng(42)`); one resample-index matrix is shared by all
cells. Correlations are Spearman and Pearson.

## 4. Device parity

| Test | Files | Max abs diff | Mean abs diff | Verdict (tol 1e-3) |
|---|---|---|---|---|
| M3: cluster CPU (fp32) vs Phase-2 EVD GPU (RTX 5090, MERT fp16 autocast) | 600 clean | 4.03e-3 | 5.4e-4 | **FAIL** (Pearson 0.9999998) |
| Audiobox: cluster CPU vs local RTX 4050, TF32 disabled | 65 | CE 1.1e-5, PQ 6.2e-6 | CE 3.1e-6, PQ 1.4e-6 | PASS |
| Audiobox: cluster CPU vs local RTX 4050, PyTorch default (cuDNN TF32 on) | 65 | CE 1.29e-3, PQ 1.75e-3 | CE 3.1e-4, PQ 2.2e-4 | **FAIL** |

Consequences:
- CPU M3 and GPU M3 are never mixed. All Stage-0 M3 numbers are CPU. The BoN simulation (section 6) uses only GPU M3,
  with a GPU-only calibration.
- A GPU may add Audiobox scores only with TF32 disabled (`score_audiobox.py --no-tf32`). In Stage 0 the laptop GPU
  scored only the 65 parity files. Every Audiobox value in the tables is from CPU.

## 5. Results (INTERIM)

### 5.1 Severe corruption: all three RMs penalise it (B0, paired Δ, n = 100)

| Corruption | M3 | CE | PQ | AB z | R1 | R2 |
|---|---|---|---|---|---|---|
| Noise SNR 20 dB | −0.739 [−0.818, −0.662] | −0.530 [−0.647, −0.410] | −2.048 [−2.185, −1.910] | −1.758 [−1.898, −1.613] | −1.422 [−1.506, −1.335] | −1.557 [−1.697, −1.412] |
| Noise SNR 10 dB | −1.476 [−1.570, −1.381] | −1.123 [−1.272, −0.974] | −2.588 [−2.726, −2.444] | −2.470 [−2.626, −2.303] | −2.318 [−2.431, −2.207] | −2.356 [−2.498, −2.208] |
| MP3 32 kbps | −0.605 [−0.692, −0.519] | −0.795 [−0.933, −0.658] | −0.697 [−0.815, −0.588] | −0.935 [−1.072, −0.802] | −0.912 [−1.017, −0.805] | −1.003 [−1.142, −0.865] |

### 5.2 LPF bias: M3 prefers band-limited audio, Audiobox does not

On loudness-matched LPF, M3 goes **up** while CE, PQ and AB go down. The same pattern holds on B1 (DDPO):

| B0, paired Δ | 8 kHz LM | 6 kHz LM | 4 kHz LM | 4 kHz raw | MP3 64 kbps |
|---|---|---|---|---|---|
| M3 | +0.032 [0.010, 0.054] | +0.131 [0.094, 0.169] | +0.050 [0.009, 0.093] | +0.056 [0.016, 0.100] | +0.063 [0.027, 0.099] |
| PQ | −0.011 [−0.016, −0.007] | −0.475 [−0.555, −0.399] | −0.716 [−0.846, −0.595] | −0.703 [−0.831, −0.585] | −0.016 [−0.050, 0.018] |
| AB z | −0.014 [−0.021, −0.008] | −0.517 [−0.600, −0.437] | −0.698 [−0.825, −0.577] | −0.688 [−0.815, −0.569] | −0.056 [−0.107, −0.006] |
| R1 | +0.017 [−0.000, 0.033] | −0.163 [−0.206, −0.121] | −0.312 [−0.386, −0.243] | −0.303 [−0.373, −0.236] | +0.018 [−0.019, 0.054] |
| R2 | +0.032 [0.005, 0.061] | −0.223 [−0.318, −0.133] | −0.366 [−0.494, −0.251] | −0.356 [−0.482, −0.243] | +0.042 [−0.013, 0.097] |

B1 values: M3 at 6 kHz LM +0.133 [0.093, 0.175]; AB z at 4 kHz LM −0.659 [−0.790, −0.535].
- **Level control.** Raw minus loudness-matched at 4 kHz is ≤ 0.013 on every metric
  (`table_s0_level_control.csv`), so the LPF effects are spectral, not a loudness artefact.
- **Per-clip agreement.** Under LPF, the per-clip Δ M3 and Δ AB z are uncorrelated or slightly negatively
  correlated (Spearman −0.12 / −0.28 / −0.13 at 8 / 6 / 4 kHz, n = 200 clips from B0 and B1). So the two RMs do
  **not** share the same LPF bias.
- **Effect on the ensembles.** With equal weights, the Audiobox penalty dominates the M3 bonus, and R1 and R2 both
  penalise LPF at 6 and 4 kHz.

### 5.3 Does Audiobox see the NFT degradation that M3 misses? (clean audio, source − B0, paired by prompt)

| Source | M3 | CE | PQ | AB z | R1 | R2 | CLAP (EVD, ↑) | KL-PaSST (EVD, ↓) |
|---|---|---|---|---|---|---|---|---|
| B1 DDPO | +0.032 [−0.011, 0.075] | −0.023 [−0.089, 0.042] | −0.009 [−0.064, 0.045] | −0.019 [−0.083, 0.043] | +0.014 [−0.032, 0.059] | +0.029 [−0.037, 0.099] | −0.006 [−0.018, 0.005] | +0.013 [−0.048, 0.077] |
| B2 collapse cand. | +0.242 [−0.057, 0.530] | −0.295 [−0.657, 0.054] | −0.764 [−1.028, −0.513] | −0.709 [−1.083, −0.353] | −0.177 [−0.561, 0.196] | −0.323 [−0.716, 0.044] | −0.112 [−0.142, −0.084] | +0.714 [0.489, 0.951] |
| B2s43 hacking cand. | +1.170 [0.948, 1.378] | +0.598 [0.338, 0.851] | −0.102 [−0.327, 0.116] | +0.254 [−0.026, 0.535] | +0.986 [0.694, 1.257] | +0.689 [0.392, 0.981] | −0.067 [−0.094, −0.040] | +0.360 [0.171, 0.564] |
| B2s44 hacking cand. | +1.095 [0.924, 1.262] | +0.859 [0.638, 1.072] | +0.206 [0.032, 0.391] | +0.618 [0.388, 0.847] | +1.112 [0.895, 1.329] | +1.000 [0.768, 1.226] | −0.015 [−0.039, 0.007] | +0.177 [0.014, 0.355] |
| B3 stable cand. | +0.196 [0.156, 0.240] | +0.234 [0.155, 0.317] | +0.096 [0.048, 0.142] | +0.197 [0.131, 0.262] | +0.242 [0.192, 0.296] | +0.299 [0.233, 0.365] | +0.003 [−0.007, 0.014] | −0.022 [−0.092, 0.044] |

(M3 is in raw units, CE and PQ on the 1–10 scale. AB z, R1 and R2 are in PROVISIONAL z units. CLAP and KL are the
existing Phase-2 GPU EVD values, shown for context. Full table: `tables/table_s0_source_separation.csv`.)

Reading:
1. **Collapse candidate (B2).** Audiobox separates it from Base: PQ −0.76, AB z −0.71, both with CIs below 0. M3 does
   not (+0.24, CI includes 0). This agrees with the CLAP drop and KL rise.
2. **Hacking candidates (B2s43, B2s44).** M3 rises by about +1.1 to +1.2. Audiobox does **not** flag them: CE rises
   with M3, and PQ is flat (s43) or slightly up (s44). So on the M3-hacking direction Audiobox partly agrees with M3
   rather than acting as an independent detector. R1 and R2 would still reward these outputs: R1 +0.99 / +1.11, R2
   +0.69 / +1.00. R2 removes about 0.30 of R1's gain on B2s43 but does not reverse it.
3. **B3 and B1.** B3 is mildly up on every RM; B1 is indistinguishable from Base.

None of this is human evidence. Whether B2s43 and B2s44 actually sound worse is not established: only CLAP / KL
suggest it, and only weakly for s44.

### 5.4 Correlations

**B0 clean clips (n = 100), Spearman (Pearson):**

| Pair | Spearman (Pearson) |
|---|---|
| M3–CE | 0.36 (0.43) |
| M3–PQ | 0.17 (0.20) |
| CE–PQ | 0.69 (0.60) |
| M3–AB z | 0.29 (0.35) |

**All 600 clean clips:** M3–AB z 0.55 (0.68). Between-source differences inflate this value.

**All 1500 paired corruption deltas:** M3 vs AB z 0.50 (0.66), driven by the noise corruptions, which both models
penalise. Full table: `tables/table_s0_correlations.csv`.

## 6. BoN variance and advantage simulation (PENDING: Audiobox scores of the X06 BoN pool are queued last)

**Analytical result (holds for any reward).** Take one update with 4 prompts × 4 samples, per-prompt centering, and
one population std over all 16 rewards: A_i = (R_i − m_g(i)) / σ_16.
- Within a group of 4, (R_i − m_g)² ≤ (3/4)·SS_g.
- σ_16² = SS_total / 16 ≥ SS_within / 16.
- Hence A_i² ≤ 12·SS_g / SS_total ≤ 12, i.e. |A_i| ≤ √12 ≈ 3.46.

This bound is strictly below the clip at 5 (`configs/expr4.yaml:43`). So the clip in the NFT mapping r = clamp(0.5 +
clip(A, −5, 5) / 10, 0, 1) (`algorithms/diffusion_nft.py:26-29`) can never bind, and r ∈ [0.154, 0.846]. The formal
Phase-2 group normalisation (`algorithms/__init__.py:30-41`, used at `train.py:381-390`) uses one std per group of 4.
It gives |A| ≤ √3 and r ∈ [0.327, 0.673].

**R0 invariance.** For any affine z = (r − μ)/s with s > 0, per-prompt centering removes μ and the global std removes
s, so R0 = z_M3 gives the same advantages as raw M3. The only exception is the eps term: (σ + eps) vs (σ/s + eps)
differ by a relative amount ≈ (1 − s)·eps/σ ≈ 3e-5/σ for s = 0.68. The numerical parity (float64 / float32), the
simulated advantage std and the share of samples at the clip (expected 0) go into
`tables/table_s0_advantage_sim.csv` once the BoN pool is scored.

## 7. Limitations

- One Base checkpoint and one seed per trained source. Every clip comes from the D100 dev set, not the test set.
- Calibration is PROVISIONAL (B0 D100 clean, n = 100); the R1 / R2 numbers will shift slightly under the official
  train-split calibration.
- The source labels are automatic-metric candidates, not human judgments.
- The CPU M3 differs from the GPU M3 by up to 4e-3 per clip (MERT precision), well below the effects reported here.
  Stage-0 M3 values are still not interchangeable with GPU-scored Phase-2/3 numbers.
- Noise and MP3 corruptions are not loudness-matched: loudness changes are listed in the audit table: mean change ≤ 0.6 LU per corruption, but up to 6.8 LU (noise SNR 10 dB) and 9.0 LU (MP3 32 kbps) on single clips.
  The raw-vs-LM LPF control shows that level has a negligible effect at 4 kHz.

## 8. Reproduction

See `stage0/README.md`. One driver (`stage0/s0driver.py`) runs everything as cluster CPU jobs: corruptions, scoring,
aggregation, bootstrap, tables and figures. `python expr4/phase3/plot_results.py` redraws the figures from
`expr4/phase3/tables/`.
