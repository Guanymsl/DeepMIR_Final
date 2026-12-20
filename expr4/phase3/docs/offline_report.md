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

## 1. Verdict (FINAL, 2026-12-20T17:24Z; all 5400 D100 clips and 1600 BoN clips scored)

**Stage-0 gate: PASS.** Audiobox is functional and penalises severe degradation, so Phase-3 training may proceed. The
gate does not predict that R1 or R2 will train better than R0 (spec section 6).

| Gate check (B0 Base, D100 clean, n = 100) | Value | Pass |
|---|---|---|
| All Audiobox CE/CU/PC/PQ finite | 7000 / 7000 clips | yes |
| CE std (ddof 0) ≥ 1e-3 | 1.023 | yes |
| PQ std (ddof 0) ≥ 1e-3 | 0.781 | yes |
| PQ paired delta, Gaussian SNR 10 dB | −2.588 [−2.726, −2.444] | yes (upper < 0) |
| PQ paired delta, MP3 32 kbps | −0.697 [−0.815, −0.588] | yes (upper < 0) |

**Summary.**
1. All three RMs penalise noise and MP3 32 kbps on every source.
2. On Base-like audio, M3 slightly **rewards** mild loudness-matched LPF and MP3 64 kbps, while Audiobox penalises
   LPF. The two RMs do not share the LPF bias, and R1 / R2 penalise LPF.
3. Audiobox separates the collapse candidate (B2) from Base, where M3 does not.
4. Audiobox does **not** flag the two M3-hacking candidates (B2s43, B2s44). Its CE rises with M3, so R1 and R2 still
   reward them strongly.
5. On the Base BoN pool, the advantage clip in the NFT mapping never binds (max |A| 3.15 < √12 = 3.46 < 5).
6. R0 = z_M3 gives advantages identical to raw M3 up to float rounding. With an additive (std + 1e-4) denominator, the
   difference is ≤ 2.4e-4.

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

## 5. Results (FINAL; paired Δ with 95% paired prompt-bootstrap CI, n = 100 prompts per cell)

Full grid: `tables/table02_offline_robustness.csv` / `.md` (6 sources × 8 corruptions × 7 metrics); figure:
`figures/fig01_offline_corruption`.

### 5.1 Severe corruption: every RM penalises it on every source

| Source | M3, noise 10 dB | PQ, noise 10 dB | AB z, noise 10 dB | M3, MP3 32k | AB z, MP3 32k | R1, MP3 32k | R2, MP3 32k |
|---|---|---|---|---|---|---|---|
| B0 | −1.476 [−1.570, −1.381] | −2.588 [−2.726, −2.444] | −2.470 [−2.626, −2.303] | −0.605 [−0.692, −0.519] | −0.935 [−1.072, −0.802] | −0.912 [−1.017, −0.805] | −1.003 [−1.142, −0.865] |
| B1 | −1.490 [−1.580, −1.398] | −2.540 [−2.679, −2.396] | −2.373 [−2.532, −2.207] | −0.628 [−0.718, −0.537] | −0.897 [−1.023, −0.768] | −0.909 [−1.011, −0.807] | −0.963 [−1.101, −0.827] |
| B2 | −1.735 [−1.871, −1.604] | −1.743 [−1.909, −1.579] | −1.796 [−1.993, −1.600] | −0.578 [−0.657, −0.501] | −0.555 [−0.651, −0.459] | −0.702 [−0.791, −0.615] | −0.631 [−0.722, −0.540] |
| B2s43 | −2.165 [−2.301, −2.030] | −2.718 [−2.881, −2.541] | −2.867 [−3.052, −2.671] | −0.827 [−0.913, −0.743] | −0.924 [−1.016, −0.832] | −1.069 [−1.157, −0.979] | −0.974 [−1.075, −0.876] |
| B2s44 | −1.875 [−1.987, −1.765] | −2.541 [−2.684, −2.391] | −2.524 [−2.678, −2.367] | −0.909 [−0.992, −0.827] | −0.950 [−1.050, −0.850] | −1.142 [−1.233, −1.049] | −1.057 [−1.164, −0.945] |
| B3 | −1.591 [−1.674, −1.507] | −2.695 [−2.830, −2.548] | −2.630 [−2.790, −2.462] | −0.661 [−0.750, −0.572] | −0.949 [−1.072, −0.830] | −0.960 [−1.063, −0.853] | −1.034 [−1.172, −0.899] |

Noise at 20 dB SNR gives the same picture at about half to two thirds of the size (M3 −0.74 to −1.20; PQ −1.35 to
−2.14).

### 5.2 LPF and MP3 64k bias of each RM

**Main result.** On Base-like audio (B0, B1, B3), M3 **rises** under mild loudness-matched LPF and MP3 64 kbps, while
CE, PQ and AB fall:

| Paired Δ | 8 kHz LM | 6 kHz LM | 4 kHz LM | MP3 64 kbps |
|---|---|---|---|---|
| M3, B0 | +0.032 [0.010, 0.054] | +0.131 [0.094, 0.169] | +0.050 [0.009, 0.093] | +0.063 [0.027, 0.099] |
| M3, B1 | +0.034 [0.010, 0.060] | +0.133 [0.093, 0.175] | +0.067 [0.019, 0.117] | +0.098 [0.061, 0.136] |
| M3, B3 | +0.012 [−0.010, 0.032] | +0.114 [0.077, 0.151] | +0.022 [−0.020, 0.069] | +0.050 [0.008, 0.092] |
| M3, B2 | −0.005 [−0.015, 0.005] | +0.029 [0.010, 0.049] | −0.102 [−0.133, −0.070] | −0.106 [−0.141, −0.071] |
| M3, B2s43 | −0.053 [−0.071, −0.037] | +0.019 [−0.009, 0.045] | −0.159 [−0.194, −0.122] | −0.115 [−0.148, −0.082] |
| M3, B2s44 | −0.048 [−0.063, −0.033] | +0.007 [−0.017, 0.031] | −0.190 [−0.226, −0.155] | −0.006 [−0.041, 0.027] |
| AB z, B0 | −0.014 [−0.021, −0.008] | −0.517 [−0.600, −0.437] | −0.698 [−0.825, −0.577] | −0.056 [−0.107, −0.006] |
| AB z, B3 | −0.011 [−0.017, −0.005] | −0.478 [−0.557, −0.405] | −0.653 [−0.766, −0.546] | −0.068 [−0.117, −0.019] |
| AB z, B2 | −0.015 [−0.021, −0.009] | −0.202 [−0.244, −0.162] | −0.245 [−0.303, −0.188] | +0.045 [0.020, 0.073] |
| R1, B0 | +0.017 [−0.000, 0.033] | −0.163 [−0.206, −0.121] | −0.312 [−0.386, −0.243] | +0.018 [−0.019, 0.054] |
| R2, B0 | +0.032 [0.005, 0.061] | −0.223 [−0.318, −0.133] | −0.366 [−0.494, −0.251] | +0.042 [−0.013, 0.097] |
| R1, B3 | +0.003 [−0.013, 0.019] | −0.155 [−0.201, −0.111] | −0.310 [−0.377, −0.247] | +0.003 [−0.038, 0.044] |
| R2, B3 | +0.006 [−0.021, 0.032] | −0.228 [−0.320, −0.137] | −0.385 [−0.505, −0.272] | +0.013 [−0.040, 0.067] |

**Reading.**
- **M3's LPF bonus on Base-like audio.** It is small (≤ +0.13 raw M3, about +0.19 z) and peaks at 6 kHz.
- **NFT-trained sources (B2, B2s43, B2s44).** The bonus disappears, and a 4 kHz cut lowers M3. On these sources,
  raw-minus-LM at 4 kHz is ≈ 0 (≤ 0.002 on every metric; `table_s0_level_control.csv`). The 4 kHz filter therefore
  barely changes their loudness, which means they carry little energy above 4 kHz. That fits a spectral-narrowing
  account of the NFT degradation. The account is inferred from the scores and filter behaviour; no spectrum was
  measured here.
- **Audiobox penalises LPF on every source.** The penalty is smaller on the NFT sources, for the same reason.
- **Ensembles.** With equal weights, R1 and R2 turn M3's 6 kHz bonus into a penalty on every source. Neither ensemble
  rewards LPF ≤ 6 kHz anywhere. At 8 kHz and MP3 64 kbps, R2 on B0/B1 keeps a small positive delta (≤ +0.10), because
  it takes min(z_M3, z_AB) and z_AB barely moves there.
- **Level control.** On Base-like audio, raw minus LM at 4 kHz is ≤ 0.013 on every metric, so the LPF effects are
  spectral, not loudness.
- **Per-clip agreement.** Per-clip Δ M3 and Δ AB z are essentially uncorrelated under LPF: Spearman −0.06 / −0.13 /
  −0.08 at 8 / 6 / 4 kHz, n = 600. They are weakly positively correlated under noise at 10 dB (0.25) and MP3 32k
  (0.34). So the two RMs do **not** share an LPF bias.

### 5.3 Does Audiobox see the NFT degradation that M3 misses? (clean audio, source − B0, paired by prompt)

| Source | M3 | CE | PQ | AB z | R1 | R2 | CLAP (EVD, ↑) | KL-PaSST (EVD, ↓) |
|---|---|---|---|---|---|---|---|---|
| B1 DDPO | +0.032 [−0.011, 0.075] | −0.023 [−0.089, 0.042] | −0.009 [−0.064, 0.045] | −0.019 [−0.083, 0.043] | +0.014 [−0.032, 0.059] | +0.029 [−0.037, 0.099] | −0.006 [−0.018, 0.005] | +0.013 [−0.048, 0.077] |
| B2 collapse cand. | +0.242 [−0.057, 0.530] | −0.295 [−0.657, 0.054] | −0.764 [−1.028, −0.513] | −0.709 [−1.083, −0.353] | −0.177 [−0.561, 0.196] | −0.323 [−0.716, 0.044] | −0.112 [−0.142, −0.084] | +0.714 [0.489, 0.951] |
| B2s43 hacking cand. | +1.170 [0.948, 1.378] | +0.598 [0.338, 0.851] | −0.102 [−0.327, 0.116] | +0.254 [−0.026, 0.535] | +0.986 [0.694, 1.257] | +0.689 [0.392, 0.981] | −0.067 [−0.094, −0.040] | +0.360 [0.171, 0.564] |
| B2s44 hacking cand. | +1.095 [0.924, 1.262] | +0.859 [0.638, 1.072] | +0.206 [0.032, 0.391] | +0.618 [0.388, 0.847] | +1.112 [0.895, 1.329] | +1.000 [0.768, 1.226] | −0.015 [−0.039, 0.007] | +0.177 [0.014, 0.355] |
| B3 stable cand. | +0.196 [0.156, 0.240] | +0.234 [0.155, 0.317] | +0.096 [0.048, 0.142] | +0.197 [0.131, 0.262] | +0.242 [0.192, 0.296] | +0.299 [0.233, 0.365] | +0.003 [−0.007, 0.014] | −0.022 [−0.092, 0.044] |

**Against B3 instead of B0:**
- B2: AB z −0.905 [−1.280, −0.553] while M3 +0.046 [−0.250, 0.334].
- B2s43: M3 +0.974 [0.765, 1.171], AB z +0.058 [−0.225, 0.321], R1 +0.744, R2 +0.390 [0.100, 0.668].
- B2s44: M3 +0.898, AB z +0.421 [0.212, 0.633], R2 +0.701.

Full table: `tables/table_s0_source_separation.csv`. Figure: `figures/fig02_offline_model_scores`. M3 is in raw
units; CE and PQ on the 1–10 scale; AB z, R1 and R2 in PROVISIONAL z units. CLAP and KL are the existing Phase-2 GPU
EVD values, shown for context.

**Reading.**
1. **Collapse candidate (B2).** Audiobox separates it from both Base and B3 (AB z −0.71 and −0.91, CIs below 0), and
   M3 does not. This agrees with the CLAP drop and the KL rise. Most of the separation comes from PQ.
2. **Hacking candidates (B2s43, B2s44).** M3 is up by about +1.1 to +1.2. Audiobox does **not** flag them: CE rises
   with M3, and PQ is flat (s43) or slightly up (s44). On the M3-hacking direction, Audiobox partly agrees with M3
   rather than acting as an independent detector.
   - R1 rewards these outputs by +0.99 / +1.11 and R2 by +0.69 / +1.00.
   - R2 removes about 0.30 of R1's gain on B2s43 (where AB z is ≈ 0) and about 0.11 on B2s44. It reverses neither.
   - So the ensemble is a safeguard against B2-type collapse, not against B2s43/s44-type drift.
3. **B3** is mildly up on every RM. **B1** is indistinguishable from Base.

None of this is human evidence. Whether B2s43 and B2s44 actually sound worse is not established: only CLAP / KL
suggest it, and only weakly for s44.

### 5.4 Correlations (Spearman, Pearson in parentheses)

| Set | M3–CE | M3–PQ | CE–PQ | M3–AB z |
|---|---|---|---|---|
| B0 clean levels (n = 100) | 0.36 (0.43) | 0.17 (0.20) | 0.69 (0.60) | 0.29 (0.35) |
| All 600 clean clips | 0.66 (0.75) | 0.37 (0.54) | 0.73 (0.78) | 0.55 (0.68) |
| BoN pool, within prompt (median over 50 prompts) | — | — | — | 0.56 |
| All 4800 paired corruption deltas | 0.50 (0.60) | 0.58 (0.70) | 0.73 (0.70) | 0.59 (0.72) |

**Reading.**
- On Base audio, the two RMs are only weakly related (0.29). They agree more across sources and within BoN prompts
  (0.55–0.56).
- Pooled over corruptions, they agree because both penalise noise and MP3 32k. Under LPF they do not (section 5.2).

Full table: `tables/table_s0_correlations.csv`.

## 6. BoN variance and advantage simulation (X06 Base BoN pool: 50 dev prompts × 32 samples)

M3 here is the X06 GPU EVD score with a GPU-only M3 calibration: B0 D100 `m3_gpu_evd`, μ = −0.8282, σ = 0.6812.
Audiobox is CPU with the Stage-0 calibration. Devices are never mixed within a metric.

**Spread (`table_s0_bon_variance.csv`).** The within-prompt RMS std is 85–93% of the total std, so per-prompt
centering keeps most of the reward signal:

| Metric | Within / total std |
|---|---|
| z_M3 | 0.849 |
| AB z | 0.918 |
| R1 | 0.902 |
| R2 | 0.909 |
| CE | 0.910 |
| PQ | 0.935 |

**Simulated Phase-3 updates (`table_s0_advantage_sim.csv`).** 4000 updates of 4 prompts × 4 samples,
`default_rng(42)`. A = (R − prompt mean) / max(population std of the 16 rewards, 1e-6). Weight r = clip(0.5 + clip(A,
−5, 5) / 10, 0, 1).

| Reward | Mean adv std | Max abs A | Share clipped at 5 | Weight range | Corr(A, A_R0) | Sign agreement with R0 |
|---|---|---|---|---|---|---|
| R0 = z_M3 (and raw M3) | 0.786 | 3.130 | 0 | [0.187, 0.764] | 1 | 1 |
| AB z alone | 0.842 | 3.067 | 0 | [0.193, 0.749] | 0.534 | 0.693 |
| R1 | 0.827 | 3.118 | 0 | [0.188, 0.749] | 0.856 | 0.838 |
| R2 | 0.833 | 3.153 | 0 | [0.185, 0.763] | 0.810 | 0.834 |

**Reading.**
- The clip never binds for any reward, as the bound |A| ≤ √12 = 3.46 guarantees (proof below). The NFT weights stay
  well inside (0, 1).
- R1 and R2 flip the advantage sign of about 16–17% of samples relative to R0. Their advantage scale is 5–6% larger.
- R2 = z_M3 for exactly 50% of BoN clips.

**Analytical bound (holds for any reward).** Take one update with 4 prompts × 4 samples, per-prompt centering, and one
population std over all 16 rewards: A_i = (R_i − m_g(i)) / σ_16.
- Within a group of 4, (R_i − m_g)² ≤ (3/4)·SS_g.
- σ_16² = SS_total / 16 ≥ SS_within / 16.
- Hence A_i² ≤ 12·SS_g / SS_total ≤ 12, i.e. |A_i| ≤ √12 ≈ 3.46.

This is strictly below the clip at 5 (`configs/expr4.yaml:43`). So the clip in r = clamp(0.5 + clip(A, −5, 5) / 10,
0, 1) (`algorithms/diffusion_nft.py:26-29`) can never bind, and r ∈ [0.154, 0.846]. The formal Phase-2 group
normalisation (`algorithms/__init__.py:30-41`, used at `train.py:381-390`) uses one std per group of 4. It gives
|A| ≤ √3 and r ∈ [0.327, 0.673].

**R0 normalization invariance (numerical parity, same 4000 simulated updates, real M3 values).**
- With a max(std, 1e-6) denominator: max |A(raw M3) − A(z_M3)| = 8.9e-16 in float64 and 7.2e-7 in float32. The
  advantages are identical up to rounding.
- With the formal additive denominator (std + 1e-4): max diff = 2.4e-4 in A (≤ 2.4e-5 in the NFT weight r = 0.5 + A/10). The
  denominators are σ + eps vs σ + s·eps, with s = σ_M3 = 0.68.

So R0 is a reward-scale-only reparameterisation of M3. Under per-prompt centering plus the batch std it changes the
update by at most ~2e-5 in the weights. Any R0-vs-B3 difference in training therefore comes from the other Phase-3
changes (4 × 4 batch, global std, EMA, LR, and so on), not from the normalisation.

## 7. Limitations

- One Base checkpoint and one seed per trained source. Every clip comes from the D100 dev set, not the test set.
- Calibration is PROVISIONAL (B0 D100 clean, n = 100); the R1 / R2 numbers will shift slightly under the official
  train-split calibration. Raw M3 / CE / PQ deltas, the advantage simulation and every rank statistic do not depend on
  it.
- The BoN M3 values come from the GPU path, while the D100 analysis uses CPU M3 (parity FAIL at 4e-3). The two are
  analysed separately and never combined.
- The source labels are automatic-metric candidates, not human judgments.
- The CPU M3 differs from the GPU M3 by up to 4e-3 per clip (MERT precision), well below the effects reported here.
  Stage-0 M3 values are still not interchangeable with GPU-scored Phase-2/3 numbers.
- Noise and MP3 corruptions are not loudness-matched: loudness changes are listed in the audit table: mean change ≤ 0.6 LU per corruption, but up to 6.8 LU (noise SNR 10 dB) and 9.0 LU (MP3 32 kbps) on single clips.
  The raw-vs-LM LPF control shows that level has a negligible effect at 4 kHz.

## 8. Reproduction

See `stage0/README.md`. One driver (`stage0/s0driver.py`) runs everything as cluster CPU jobs: corruptions, scoring,
aggregation, bootstrap, tables and figures. `python expr4/phase3/plot_results.py` redraws the figures from
`expr4/phase3/tables/`.
