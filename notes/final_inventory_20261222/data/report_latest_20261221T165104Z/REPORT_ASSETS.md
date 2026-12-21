# REPORT_ASSETS — Team AMBA DeepMIR final report (D100 dev set)

Generated 2026-12-21 16:51 UTC (2026-12-22 00:51 Taiwan) by the cluster-side automated build (`build_report.py`, Slurm job 2082, mode normal); ext/ read 2026-12-21T16:51:04Z. 114 arms with complete D100 EVD loaded.

Scope: D100 dev set only (100 prompts, one clip/prompt, CFG 1, 50 steps); the frozen final test set is not used. All 95% CIs are prompt-paired bootstraps (4,000 draws; FAD 1,000) and do **not** include training-seed variance. M3-trained audio stays internal; the spectrogram figures are for the report only.

Pipeline check: re-computed contrasts match the earlier `ext/analysis/p2_ar_var.py` output (36 metric rows, max |diff| 6.5e-13).

## Tables (`tables/`, each as .csv and .md)

| file | content |
|---|---|
| master_vs_base | every Phase-2 arm: card, seed, rounds, Δ vs same-card Base for CLAP/FAD/KL/M3/centroid with 95% CI, absolute FAD/M3, GQ verdict; pending arms listed with their state |
| legacy_ext_vs_base | T01–T45 extension arms (old runtime, 5090), context only |
| absolute_metrics | absolute D100 metrics per arm (FAD with CI) |
| ar_vs_fixed_c1 / ar_vs_formal | adaptive reference − fixed c=1 / − formal NFT, same card & seed |
| ar_controller_summary | c and D̄ trajectory summary, oscillation ratio (pre-registered report item) |
| q4_factorial | LR main, reference main, interaction per seed |
| cross_gpu | same config on 5090 vs 5070 Ti (Δ vs same-card Base) + DiD |
| training_variability | same-fingerprint formal NFT s42 rerun differences |
| ddpo_beta | DDPO β=.02 − β=.04 per seed (s42–s46) |
| settings_arms | Rubric-paper-like approximation / official-like light vs formal and c=1 |
| misc_contrasts | timestep stratification, reference dose |

## Key numbers

### Master table (arm − same-card Base)

- **formal NFT s42 (1686)** (5090): CLAP -0.1507 [-0.1815,-0.1196] | FAD +11.306 [+8.624,+13.618] | KL +0.894 [+0.689,+1.111] | M3 -0.548 [-0.923,-0.184] → GQ **FAIL**
- **formal NFT s42 R01** (5070Ti): CLAP -0.1417 [-0.1711,-0.1121] | FAD +8.626 [+6.449,+10.301] | KL +0.845 [+0.623,+1.073] | M3 -0.241 [-0.596,+0.099] → GQ **FAIL**
- **NFT c=1 s42** (5090): CLAP +0.0033 [-0.0072,+0.0138] | FAD +0.464 [+0.042,+0.794] | KL -0.022 [-0.092,+0.044] | M3 +0.196 [+0.156,+0.240] → GQ **FAIL**
- **NFT c=1 s43** (5090): CLAP +0.0088 [-0.0026,+0.0203] | FAD +0.288 [-0.248,+0.698] | KL -0.015 [-0.103,+0.076] | M3 +0.297 [+0.240,+0.357] → GQ **FAIL**
- **NFT c=1 s44** (5090): CLAP +0.0060 [-0.0045,+0.0157] | FAD -0.221 [-0.589,+0.093] | KL -0.045 [-0.108,+0.023] | M3 +0.139 [+0.091,+0.188] → GQ **NONINF**
- **NFT c=1 s42** (5070Ti): CLAP +0.0014 [-0.0088,+0.0116] | FAD +0.448 [+0.027,+0.817] | KL -0.017 [-0.090,+0.051] | M3 +0.202 [+0.159,+0.249] → GQ **FAIL**
- **AR-pi d1.2e-3 s42** (5090): CLAP +0.0011 [-0.0038,+0.0060] | FAD +0.028 [-0.099,+0.156] | KL -0.004 [-0.053,+0.039] | M3 +0.032 [+0.014,+0.050] → GQ **NONINF**
- **AR-dual d1.2e-3 s42** (5090): CLAP -0.0026 [-0.0069,+0.0010] | FAD +0.063 [-0.030,+0.152] | KL -0.009 [-0.036,+0.013] | M3 +0.009 [-0.002,+0.020] → GQ **NONINF**
- **AR-prop d1.2e-3 s42** (5090): CLAP +0.0073 [-0.0081,+0.0231] | FAD +1.180 [+0.424,+1.744] | KL -0.022 [-0.117,+0.078] | M3 +0.442 [+0.359,+0.531] → GQ **FAIL**
- **AR-pi d6.06e-4 s42** (5070Ti): CLAP +0.0036 [-0.0052,+0.0131] | FAD +0.167 [-0.190,+0.512] | KL -0.027 [-0.099,+0.039] | M3 +0.155 [+0.117,+0.197] → GQ **FAIL**
- **AR-pi d2.4e-3 s42** (5070Ti): CLAP +0.0010 [-0.0060,+0.0080] | FAD -0.027 [-0.281,+0.244] | KL -0.002 [-0.071,+0.052] | M3 +0.045 [+0.013,+0.077] → GQ **FAIL**
- **AR-pi d1.2e-3 s43** (5090): CLAP +0.0023 [-0.0111,+0.0153] | FAD +0.855 [+0.044,+1.514] | KL +0.032 [-0.064,+0.131] | M3 +0.478 [+0.397,+0.564] → GQ **FAIL**
- **AR-pi d1.2e-3 s44** (5090): CLAP +0.0184 [+0.0019,+0.0344] | FAD +0.164 [-0.440,+0.673] | KL -0.025 [-0.148,+0.096] | M3 +0.474 [+0.398,+0.553] → GQ **FAIL**
- **NFT c=3 600r** (5090): CLAP +0.0011 [-0.0058,+0.0076] | FAD +0.349 [+0.115,+0.541] | KL -0.002 [-0.047,+0.042] | M3 +0.090 [+0.062,+0.118] → GQ **FAIL**
- **NFT c=3 600r** (5070Ti): CLAP -0.0009 [-0.0072,+0.0055] | FAD +0.294 [+0.035,+0.486] | KL -0.004 [-0.042,+0.033] | M3 +0.100 [+0.072,+0.130] → GQ **NONINF**
- **DDPO b.04 s43 (r200 of 600r run)** (5090): CLAP +0.0014 [-0.0080,+0.0100] | FAD +0.100 [-0.281,+0.403] | KL -0.078 [-0.155,-0.011] | M3 +0.105 [+0.062,+0.149] → GQ **PASS**
- **DDPO b.04 s44 (r200 of 600r run)** (5090): CLAP +0.0097 [-0.0036,+0.0227] | FAD -0.332 [-0.817,+0.212] | KL -0.096 [-0.190,-0.004] | M3 +0.019 [-0.028,+0.069] → GQ **PASS**
- **DDPO b.04 s46** (5070Ti): CLAP -0.0090 [-0.0199,+0.0015] | FAD -0.528 [-0.881,-0.123] | KL +0.022 [-0.033,+0.077] | M3 +0.033 [-0.009,+0.072] → GQ **FAIL**
- **Rubric-paper-like approx. (125u)** (5070Ti): CLAP -0.2322 [-0.2629,-0.2020] | FAD +13.511 [+11.402,+14.855] | KL +0.850 [+0.628,+1.088] | M3 -3.363 [-3.668,-3.031] → GQ **FAIL**
- **official-like light (100u)** (5090): CLAP -0.1120 [-0.1420,-0.0809] | FAD +9.454 [+7.286,+10.701] | KL +0.699 [+0.444,+0.942] | M3 +1.434 [+1.294,+1.586] → GQ **FAIL**

GQ verdicts among Phase-2 arms: FAIL 50; NONINF 8; PASS 4 (PASS: ddpo_b04_s43, ddpo_b04_s44, ddpo_b02_s42, ddpo_b02_s43)

### Adaptive reference − fixed c=1 (same card, seed)

- AR-pi d1.2e-3 s42 (5090): CLAP -0.0022 [-0.0118,+0.0076] | FAD -0.437 [-0.771,-0.007] | KL +0.018 [-0.029,+0.064] | M3 -0.165 [-0.204,-0.127]
- AR-pi d1.2e-3 s43 (5090): CLAP -0.0065 [-0.0145,+0.0011] | FAD +0.568 [+0.184,+0.933] | KL +0.047 [+0.004,+0.095] | M3 +0.181 [+0.129,+0.238]
- AR-pi d1.2e-3 s44 (5090): CLAP +0.0124 [-0.0008,+0.0251] | FAD +0.385 [-0.125,+0.824] | KL +0.020 [-0.095,+0.143] | M3 +0.335 [+0.275,+0.398]
- AR-dual d1.2e-3 s42 (5090): CLAP -0.0060 [-0.0163,+0.0042] | FAD -0.401 [-0.710,-0.013] | KL +0.012 [-0.045,+0.069] | M3 -0.187 [-0.231,-0.146]
- AR-dual d1.2e-3 s43 (5090): CLAP -0.0091 [-0.0190,+0.0003] | FAD -0.378 [-0.691,+0.026] | KL +0.020 [-0.066,+0.101] | M3 -0.195 [-0.242,-0.149]
- AR-dual d1.2e-3 s44 (5090): CLAP -0.0049 [-0.0134,+0.0043] | FAD -0.039 [-0.272,+0.248] | KL +0.056 [-0.002,+0.108] | M3 -0.111 [-0.155,-0.064]
- AR-prop d1.2e-3 s42 (5090): CLAP +0.0040 [-0.0071,+0.0150] | FAD +0.716 [+0.209,+1.066] | KL -0.000 [-0.067,+0.065] | M3 +0.246 [+0.178,+0.313]
- AR-prop d1.2e-3 s43 (5090): CLAP -0.0094 [-0.0192,-0.0001] | FAD +0.709 [+0.264,+1.143] | KL +0.057 [+0.008,+0.111] | M3 +0.203 [+0.146,+0.264]
- AR-prop d1.2e-3 s44 (5090): CLAP +0.0083 [-0.0063,+0.0226] | FAD +0.851 [+0.200,+1.445] | KL +0.043 [-0.071,+0.170] | M3 +0.461 [+0.374,+0.549]
- AR-pi d6.06e-4 s42 (5070Ti): CLAP +0.0022 [-0.0030,+0.0075] | FAD -0.281 [-0.461,-0.082] | KL -0.010 [-0.033,+0.011] | M3 -0.047 [-0.068,-0.028]
- AR-pi d2.4e-3 s42 (5070Ti): CLAP -0.0004 [-0.0107,+0.0095] | FAD -0.476 [-0.832,+0.024] | KL +0.014 [-0.034,+0.061] | M3 -0.157 [-0.209,-0.108]
- AR-pi d1.2e-3 s43 (5070Ti): CLAP -0.0067 [-0.0165,+0.0030] | FAD +0.589 [+0.134,+1.003] | KL +0.040 [-0.010,+0.094] | M3 +0.210 [+0.161,+0.265]
- AR-pi d1.2e-3 s44 (5070Ti): CLAP +0.0066 [-0.0040,+0.0173] | FAD +0.363 [-0.172,+0.768] | KL -0.023 [-0.125,+0.083] | M3 +0.217 [+0.164,+0.274]

Controller summary (rounds 100–200): ar_pi_s42 c_final 0.641, c max/min 329, D̄/δ 1.49; ar_pi_s43 c_final 0.886, c max/min 2.13, D̄/δ 0.99; ar_pi_s44 c_final 1.07, c max/min 31.5, D̄/δ 1.51; ar_dual_s42 c_final 0.834, c max/min 1e+03, D̄/δ 1.14; ar_dual_s43 c_final 0.0124, c max/min 805, D̄/δ 0.23; ar_dual_s44 c_final 2.24, c max/min 782, D̄/δ 1.44; ar_prop_s42 c_final 0.01, c max/min 165, D̄/δ 1.11; ar_prop_s43 c_final 0.538, c max/min 82.1, D̄/δ 1.37; ar_prop_s44 c_final 0.97, c max/min 114, D̄/δ 1.24; arws2_pi06_s42 c_final 0.732, c max/min 14.4, D̄/δ 1.15; arws2_pi24_s42 c_final 1.85, c max/min 1e+03, D̄/δ 0.96; arws2_pi12_s43 c_final 0.374, c max/min 4.32, D̄/δ 0.77; arws2_pi12_s44 c_final 0.921, c max/min 32.2, D̄/δ 1.55

### Q4 interaction (low−high LR × strong−weak ref; FAD)

- s42: interaction CLAP -0.1550 [-0.1859,-0.1245] | FAD +10.810 [+8.195,+13.044] | KL +0.929 [+0.709,+1.157] | M3 -0.820 [-1.194,-0.456]
- s43: interaction CLAP -0.0779 [-0.1029,-0.0532] | FAD +4.406 [+3.076,+5.542] | KL +0.351 [+0.157,+0.565] | M3 +0.711 [+0.491,+0.918]
- s44: interaction CLAP -0.0225 [-0.0451,-0.0003] | FAD +2.915 [+1.754,+4.012] | KL +0.248 [+0.071,+0.432] | M3 +0.886 [+0.725,+1.050]

### Cross-GPU (Δ vs same-card Base; 5090 / 5070 Ti)

- formal NFT s42 R03 / R01: 5090 FAD +7.886 [+5.937,+9.414], 5070 Ti FAD +8.626 [+6.449,+10.301]; DiD FAD -0.740 [-1.381,-0.156], M3 -0.103 [-0.244,+0.044]
- formal NFT s42, mean of 3 reruns: 5090 FAD +8.694 [+6.636,+10.269], 5070 Ti FAD +7.766 [+5.791,+9.286]; DiD FAD +0.928 [+0.324,+1.537], M3 +0.057 [-0.065,+0.187]
- NFT c=1 s42 200r: 5090 FAD +0.464 [+0.042,+0.794], 5070 Ti FAD +0.448 [+0.027,+0.817]; DiD FAD +0.016 [-0.113,+0.138], M3 -0.006 [-0.030,+0.017]
- NFT c=1 s43 200r: 5090 FAD +0.288 [-0.248,+0.698], 5070 Ti FAD +0.289 [-0.199,+0.647]; DiD FAD -0.001 [-0.155,+0.148], M3 +0.003 [-0.018,+0.025]
- NFT c=1 s44 200r: 5090 FAD -0.221 [-0.589,+0.093], 5070 Ti FAD -0.214 [-0.582,+0.116]; DiD FAD -0.007 [-0.140,+0.116], M3 -0.015 [-0.034,+0.003]
- NFT c=1 s42 600r: 5090 FAD +0.861 [+0.353,+1.284], 5070 Ti FAD +0.799 [+0.282,+1.208]; DiD FAD +0.062 [-0.110,+0.270], M3 -0.014 [-0.057,+0.027]
- NFT c=3 s42 600r: 5090 FAD +0.349 [+0.115,+0.541], 5070 Ti FAD +0.294 [+0.035,+0.486]; DiD FAD +0.055 [-0.046,+0.162], M3 -0.010 [-0.029,+0.010]
- AR-pi d1.2e-3 s43: 5090 FAD +0.855 [+0.044,+1.514], 5070 Ti FAD +0.877 [+0.106,+1.524]; DiD FAD -0.022 [-0.193,+0.144], M3 -0.026 [-0.049,-0.002]
- AR-pi d1.2e-3 s44: 5090 FAD +0.164 [-0.440,+0.673], 5070 Ti FAD +0.149 [-0.498,+0.676]; DiD FAD +0.014 [-0.194,+0.234], M3 +0.103 [+0.072,+0.135]
- DDPO b.04 s42 R04 / R02: 5090 FAD -0.461 [-0.952,+0.040], 5070 Ti FAD -0.443 [-0.832,-0.061]; DiD FAD -0.018 [-0.384,+0.438], M3 -0.249 [-0.357,-0.150]
- A3 NFT ckpt, inference only: 5090 FAD +6.713 [+4.808,+8.090], 5070 Ti FAD +6.706 [+4.788,+8.111]; DiD FAD +0.007 [-0.104,+0.122], M3 -0.000 [-0.016,+0.017]
- A1 DDPO ckpt, inference only: 5090 FAD -0.420 [-0.806,-0.049], 5070 Ti FAD -0.521 [-0.937,-0.144]; DiD FAD +0.101 [+0.010,+0.187], M3 +0.008 [-0.009,+0.027]
- c=3 − c=1, 600r: 5090 CLAP -0.0042 [-0.0160,+0.0070] | FAD -0.512 [-0.836,-0.148] | KL -0.038 [-0.110,+0.034] | M3 -0.204 [-0.245,-0.163]; 5070 Ti CLAP +0.0005 [-0.0075,+0.0089] | FAD -0.505 [-0.789,-0.157] | KL -0.006 [-0.066,+0.063] | M3 -0.208 [-0.251,-0.170]

### Training variability (formal NFT s42 reruns, absolute)

- 5090: fad values 18, 13.6, 14.6 (SD 2.31); kl_passt values 2.58, 2.35, 2.43 (SD 0.114); m3 values -1.38, -0.579, -0.772 (SD 0.416); clap values 0.0816, 0.119, 0.106 (SD 0.0189)
- 5070Ti: fad values 15.4, 13.4, 14.8 (SD 1.03); kl_passt values 2.53, 2.29, 2.52 (SD 0.135); m3 values -1.07, -0.835, -0.992 (SD 0.119); clap values 0.0901, 0.123, 0.0974 (SD 0.0171)

### DDPO β=.02 − β=.04

- s42 b.02 - b.04(R04): CLAP +0.0339 [+0.0220,+0.0468] | FAD +0.363 [-0.073,+0.777] | KL +0.017 [-0.053,+0.087] | M3 +0.318 [+0.219,+0.427]
- s43 b.02 - b.04: CLAP +0.0232 [+0.0109,+0.0363] | FAD -0.223 [-0.523,+0.068] | KL -0.105 [-0.184,-0.030] | M3 -0.004 [-0.054,+0.044]
- s44 b.02 - b.04: CLAP -0.0186 [-0.0322,-0.0058] | FAD +0.556 [+0.116,+0.979] | KL +0.147 [+0.030,+0.277] | M3 -0.069 [-0.157,-0.001]
- s45 b.02 - b.04: CLAP -0.0033 [-0.0155,+0.0089] | FAD -0.067 [-0.404,+0.318] | KL +0.125 [+0.021,+0.252] | M3 -0.023 [-0.105,+0.044]
- s46 b.02 - b.04: CLAP +0.0052 [-0.0042,+0.0142] | FAD -0.249 [-0.567,-0.007] | KL -0.006 [-0.076,+0.070] | M3 +0.040 [-0.014,+0.089]
- s42 LR 3e-4 - formal(R04): CLAP +0.0133 [+0.0012,+0.0260] | FAD +0.319 [-0.131,+0.743] | KL +0.069 [-0.008,+0.154] | M3 +0.191 [+0.096,+0.295]

## Figures (`figures/`, PNG 150 dpi)

| file | shows |
|---|---|
| a_learning_curves.png | (a) train reward_mean (MA10) and reference_deviation (MA10, log) for formal NFT, c=1, AR controllers, DDPO, Rubric-like and official-like arms |
| b_ar_controller.png | (b) adaptive c trajectory (reference_coefficient_used) and D̄ vs δ for AR arms |
| c_spectrum_diff.png | (c) mean log-mel spectrum difference vs same-card Base with 95% prompt CI |
| c_spectrogram_examples.png | (c) example log-mel spectrograms, 3 fixed D100 prompts × arms |
| d_x05_probe.png | (d) X05: M3/CLAP response to 20 perturbations, real vs generated sources |
| d_x05_replication.png | (d) X05 68-prompt replication: low-pass source interaction |
| d_x06_bon.png | (d) X06: best-of-N by M3 (exact subset expectation) for Base/DDPO/NFT |
| e_b3_gradients.png | (e) B3 gradient ratio, AdamW step change and cosine at round 50/200 |
| f_q4_interaction.png | (f) Q4 LR × reference interaction plot, s42–s44, four metrics |
| g_cross_gpu.png | (g) cross-GPU forest plot incl. 600-round pair and inference-only rows |
| h_training_variability.png | (h) same-config formal NFT s42 reruns per card |

X06 (N=1 → 32): selected M3 base -0.824→0.238; ddpo_u200 -0.807→0.284; nft_u200 -0.473→1.340; selected CLAP base 0.237→0.235; ddpo_u200 0.227→0.233; nft_u200 0.119→0.169
X05 replication (4 kHz LP, loudness restored): M3 interaction +0.304 [+0.217,+0.397], CLAP -0.055 [-0.081,-0.031]
B3 (median c=1 ratio / step change at r200): s42 weak ref (formal) 1.55 / 0.258; s43 high-LR weak ref 1.01 / 0.385; s44 high-LR weak ref 0.719 / 0.355; s43 high-LR c=1-trained 0.206 / 0.0933; s44 high-LR c=1-trained 0.105 / 0.0458
Spectra (vs same-card Base): raw dB difference below 1 kHz / level-normalised tilt (≥4 kHz minus <1 kHz; negative = darker): ref_real +23.1 / -21.2; nft_1686 +26.8 / -24.0; c1_90_s42 +1.4 / -1.9; ar_pi_s42 -0.1 / +0.1; ar_dual_s42 +0.0 / +0.0; ar_prop_s42 +2.8 / -3.7; ddpo_b04_s43 -0.6 / +0.4; official_like +9.9 / -13.1; nft_r01 +28.6 / -26.8; c1_70_s42 +1.2 / -1.7; arws2_pi06_s42 +1.1 / -1.5; arws2_pi24_s42 -0.7 / +0.4; ddpo_b04_s46 +1.4 / -0.8; rubric_like +35.7 / -12.5

## New waves (25o matched LR, 25p ACE-Step v1, 25r Rubric LOO + replication gates, 25q DDPO B3)

Tables (`tables/`, .csv and .md): **matched_lr** (method × regularization × LR on the 5090: Δ vs same-card Base with 95% CI, GQ, drift, grad norm, replication gate), **matched_lr_cross_method** (DDPO − NFT at matched nominal LR, s42), **backbone_v1_vs_15** (each method vs its own backbone's Base, plus DiD), **rubric_loo** (leave-one-out of the Rubric-paper-like approx arm with the pre-registered class). Figure: `figures/i_matched_lr.png`. DDPO B3 outputs: `b3_ddpo/`. These arms are not in master_vs_base / absolute_metrics. Every single-seed row is DESCRIPTIVE; CIs are prompt-paired (no training-seed variance).

### Matched LR (25o, s42, RTX 5090; Δ vs same-card Base)

- DDPO beta .04 LR 4e-5: M3 +0.005 [-0.004,+0.016] | FAD +0.043 [-0.003,+0.107] | CLAP +0.0015 [-0.0014,+0.0045] | KL -0.004 [-0.014,+0.005] → GQ **NONINF**; gate P2_LR_rep_gate_ddpo_lr4e5: NOT_QUALIFIED (s43 not_started, s44 not_started)
- DDPO beta .04 LR 1e-4: M3 +0.008 [-0.003,+0.021] | FAD +0.007 [-0.060,+0.084] | CLAP -0.0009 [-0.0041,+0.0021] | KL -0.006 [-0.016,+0.005] → GQ **NONINF**; gate P2_LR_rep_gate_ddpo_lr1e4: NOT_QUALIFIED (s43 not_started, s44 not_started)
- NFT c 1e-4 (weak) LR 6e-4: M3 -2.789 [-2.926,-2.645] | FAD +10.610 [+8.705,+11.667] | CLAP -0.2004 [-0.2277,-0.1740] | KL +0.461 [+0.273,+0.667] → GQ **FAIL**; gate P2_LR_rep_gate_nft_lr6e4_weak: PASS (s43 pass, s44 pass)
- NFT c 1 (strong) LR 6e-4: M3 +0.238 [+0.178,+0.298] | FAD +0.643 [+0.144,+1.052] | CLAP +0.0036 [-0.0092,+0.0159] | KL +0.003 [-0.067,+0.080] → GQ **FAIL**; gate P2_LR_rep_gate_nft_lr6e4_strong: NOT_QUALIFIED (s43 not_started, s44 not_started)

### ACE-Step v1 (25p; each v1 arm vs v1's own Base P2_V1_base_evd)

- pairing: compatible: P2_V1_base_evd per_clip.csv has the same 100 D100 prompt ids, k=0, CFG 1, 50 steps and VGGish frames (100, 10, 128) as the 1.5 arms, so the prompt-paired bootstrap is used (same prompt and generation-seed ID, different model / noise)
- v1 Base − 1.5 Base (different models; descriptive): M3 -0.544 [-0.754,-0.335] | FAD +2.174 [+1.031,+3.519] | CLAP -0.0743 [-0.1090,-0.0416] | KL +0.640 [+0.395,+0.906]
- v1 formal NFT (c 1e-4) s42: M3 +0.748 [+0.623,+0.880] | FAD -0.766 [-1.568,-0.070] | CLAP +0.0172 [-0.0019,+0.0369] | KL -0.173 [-0.322,-0.037] → GQ **PASS**; gate P2_V1_exp_gate_formal: PASS
- v1 NFT c=1 s42: M3 +0.447 [+0.363,+0.534] | FAD -0.692 [-1.217,-0.233] | CLAP +0.0064 [-0.0095,+0.0219] | KL -0.057 [-0.153,+0.034] → GQ **PASS**; gate P2_V1_exp_gate_strong: PASS

### Rubric-approx leave-one-out (25r; RTX 5070 Ti, s42, 125 updates; class per prereg §3)

- Rubric-paper-like approx. (125u): class **COLLAPSE**; M3 -3.363 [-3.668,-3.031] | FAD +13.511 [+11.402,+14.855] | CLAP -0.2322 [-0.2629,-0.2020]
- Rubric-approx LOO: LR 3e-4 -> 1e-4: class **DEGRADED**; M3 +0.345 [-0.014,+0.673] | FAD +5.133 [+3.287,+7.080] | CLAP -0.0577 [-0.0870,-0.0291]
- Rubric-approx LOO: advantage pooled -> group_std: class **DEGRADED**; M3 +1.390 [+1.192,+1.582] | FAD +11.409 [+9.274,+13.060] | CLAP -0.1780 [-0.2083,-0.1451]
- Rubric-approx LOO: c_ref 1e-3 -> 1e-4: class **DEGRADED**; M3 +1.963 [+1.819,+2.120] | FAD +9.846 [+7.456,+11.222] | CLAP -0.1271 [-0.1552,-0.0978]
- Rubric-approx LOO: timesteps/clip 39 -> 4: class **DEGRADED**; M3 +0.999 [+0.807,+1.194] | FAD +6.104 [+4.185,+7.483] | CLAP -0.0961 [-0.1255,-0.0684]

### DDPO B3 (25q; DESCRIPTIVE; diagnostic card RTX 5070 Ti)

- stage status: OK; verdict: SUPPORTED (DESCRIPTIVE): the formal KL term is an active, restoring part of the DDPO step; seeds evaluated: [43, 44]
- failed_items (present but not STATUS PASS, excluded per review C1): ['P2_B3_DDPO_s42_R04']
- missing_items: []
- analysis: `expr4lib/analysis/p2_ddpo_b3.py` pinned from expr4 commit 5e320d7 (sha256 23eadd6622f8); B3 = local one-step geometry on 4 fixed prompts, it cannot show that DDPO is stable because of the KL term.

New-wave stage errors: none

## Newer waves (26f–26j: Rubric single factors, cross-matched regularization, AR2, matched-shape regularization, Rubric port, seed replication)

Tables (`tables/`, .csv and .md): **rsf_single_factor** (26f A: vs same-card Base and vs P2_RSF_base, LoRA drift, reference deviation, factor main effect as (single − base) and (approx − LOO), GQ vs Base and vs control, 26f naming-rule conditions; no cause label), **xm_cross_matched** (26f B: vs Base and vs the formal same-seed run, prediction check), **ar2** (26g: arms, controls, controller statistics G1–G3), **reg_shape** (26i: arms, X − N pairs, §7 trigger values), **rubric_port** (26i: single factors, 40/3 Base EVDs, full-recipe pilot / gate / full arm), **w26j_replication** (per-seed differences s42/s43/s44, mean, same sign k/n). These arms are not in master_vs_base / absolute_metrics. Every single-seed row is DESCRIPTIVE; CIs are prompt-paired (no training-seed variance).

Loaded new-wave arms: 9; pending: 54 (plus 2 Base 40/3 EVD items not yet available); GQ among loaded: FAIL 7; NONINF 2

### Rubric single factors (26f A; RTX 5070 Ti, s42; Δ vs same-card Base)

- formal NFT (control): M3 +0.645 [+0.547,+0.749] | FAD +1.740 [+0.744,+2.622] | CLAP -0.0005 [-0.0195,+0.0191] | KL +0.088 [-0.023,+0.211] → GQ **FAIL**
- + pooled advantage: M3 +0.590 [+0.483,+0.693] | FAD +1.196 [+0.266,+1.996] | CLAP +0.0014 [-0.0187,+0.0216] | KL +0.001 [-0.113,+0.122] → GQ **FAIL**; vs RSF base: M3 -0.056 [-0.112,-0.004] | FAD -0.544 [-0.933,-0.112]; 26f naming-rule conditions: ΔM3 single−base -0.056 / approx−LOO -4.753; sign agreement: M3 yes, CLAP no, FAD no, KL yes; collapse direction (both ΔM3 < 0): yes; single vs Base ΔM3 +0.590 (COLLAPSE class ΔM3 < −1.0: no); GQ single vs Base FAIL; GQ RSF control vs Base FAIL; GQ single vs control PASS; no cause label (prereg rule is necessary, not sufficient)
- + LR 3e-4: M3 -0.082 [-0.461,+0.270] | FAD +19.320 [+14.821,+23.608] | CLAP -0.1727 [-0.2051,-0.1406] | KL +1.475 [+1.205,+1.759] → GQ **FAIL**; vs RSF base: M3 -0.727 [-1.117,-0.363] | FAD +17.580 [+13.146,+21.956]; 26f naming-rule conditions: ΔM3 single−base -0.727 / approx−LOO -3.708; sign agreement: M3 yes, CLAP yes, FAD yes, KL yes; collapse direction (both ΔM3 < 0): yes; single vs Base ΔM3 -0.082 (COLLAPSE class ΔM3 < −1.0: no); GQ single vs Base FAIL; GQ RSF control vs Base FAIL; GQ single vs control FAIL; no cause label (prereg rule is necessary, not sufficient)
- + c_ref 1e-3: M3 +0.644 [+0.544,+0.747] | FAD +1.851 [+0.806,+2.817] | CLAP -0.0012 [-0.0207,+0.0192] | KL +0.086 [-0.024,+0.202] → GQ **FAIL**; vs RSF base: M3 -0.002 [-0.019,+0.015] | FAD +0.111 [-0.055,+0.297]; 26f naming-rule conditions: ΔM3 single−base -0.002 (CI includes 0) / approx−LOO -5.326; sign agreement: M3 yes, CLAP yes, FAD yes, KL no; collapse direction (both ΔM3 < 0): yes; single vs Base ΔM3 +0.644 (COLLAPSE class ΔM3 < −1.0: no); GQ single vs Base FAIL; GQ RSF control vs Base FAIL; GQ single vs control NONINF; no cause label (prereg rule is necessary, not sufficient)
- + 39 timesteps/clip: M3 -0.294 [-0.696,+0.085] | FAD +8.826 [+6.410,+11.120] | CLAP -0.1131 [-0.1446,-0.0820] | KL +0.699 [+0.495,+0.926] → GQ **FAIL**; vs RSF base: M3 -0.939 [-1.345,-0.549] | FAD +7.086 [+4.889,+9.360]; 26f naming-rule conditions: ΔM3 single−base -0.939 / approx−LOO -4.363; sign agreement: M3 yes, CLAP yes, FAD yes, KL yes; collapse direction (both ΔM3 < 0): yes; single vs Base ΔM3 -0.294 (COLLAPSE class ΔM3 < −1.0: no); GQ single vs Base FAIL; GQ RSF control vs Base FAIL; GQ single vs control FAIL; no cause label (prereg rule is necessary, not sufficient)
- + P8 x G4 raw batch-std (omitted from approx): M3 +0.792 [+0.486,+1.070] | FAD +5.010 [+3.366,+6.630] | CLAP -0.0712 [-0.0990,-0.0448] | KL +0.546 [+0.321,+0.784] → GQ **FAIL**; vs RSF base: M3 +0.147 [-0.161,+0.430] | FAD +3.270 [+2.116,+4.850]; 26f naming-rule conditions: n/a (factor not in the approx recipe: no LOO estimate); GQ single vs Base FAIL; GQ RSF control vs Base FAIL; no cause label (prereg rule is necessary, not sufficient)

### Cross-matched regularization (26f B; RTX 5090, s42)

- NFT c_ref 4.428e-3 (DDPO-strength): not_started; XM − formal: pending
- DDPO beta 9.03e-4 (NFT-strength): not_started; XM − formal: pending

### Adaptive Reference V2 (26g; RTX 5070 Ti, s42)

- AR2-A pi_rl (floor .1 + rate limit .25): M3 +0.076 [+0.047,+0.109] | FAD +0.105 [-0.098,+0.314] | CLAP -0.0029 [-0.0085,+0.0028] | KL -0.025 [-0.078,+0.024] → GQ **NONINF**; G1–G3 (pinned gate script, descriptive): FAIL; gate P2X_AR2_rep_gate_pirl: not_started
- AR2-B pi_ema_db (A + EMA signal + deadband): M3 +0.555 [+0.471,+0.646] | FAD +1.435 [+0.584,+2.093] | CLAP +0.0110 [-0.0041,+0.0268] | KL +0.027 [-0.077,+0.141] → GQ **FAIL**; G1–G3 (pinned gate script, descriptive): FAIL; gate P2X_AR2_rep_gate_piemadb: not_started

### Matched-shape regularization (26i; RTX 5090, s42)

- (b) − (a): pending; gate P2X_REG_rep_gate_ddpo: not_started
- (c) − (a): pending; G1 HOLD check: pending
- (e) − (d): pending; gate P2X_REG_rep_gate_nft: not_started

### Rubric port (26i; s42)

- Base 40 steps / shift 3 (5070 Ti): not_started
- RUB LoRA r32/a64 gaussian s42: not_started
- RUB 40-step shift-3 grid s42: not_started
- RUB adapter EMA 0.9 (EMA weights) s42: not_started
- RUB adapter EMA 0.9 (raw weights) s42: not_started
- Base 40 steps / shift 3 (5090): not_started
- RUB full recipe pilot 25u (EMA weights): not_started
- RUB full recipe pilot 25u (raw weights): not_started
- RUB full recipe 125u (EMA weights): not_started
- RUB full recipe 125u (raw weights): not_started
- gate P2X_RUB_full_gate: not_started

### Seed replication (26j)

- comparisons with all three seeds available: 0 (table w26j_replication: per-seed Δ, mean, same sign k/n; no significance claim)

Newer-wave (26f–26j) stage errors: none


## Missing / pending arms

- 6 new-wave arms (25o/25p/25r) not loaded yet: their state is shown in the new tables
- 56 newer-wave arms (26f-26j) not loaded yet: their state is shown in the 26f-26j tables

## Re-run

Built automatically on the lab cluster (`expr4_report_auto/`, see its README.md): a cron driver submits a CPU-only Slurm job whenever the input fingerprint (arm states / evaluation files / controller PASS-FAIL records / code) changes. Force a rebuild with `bash driver.sh --force`; pause with `touch HOLD`.

## Notes

- Rubric-like arm = Rubric-paper-like approximation on ACE-Step 1.5 with M3; not a reproduction.
- Cross-GPU: single arms are not bitwise comparable across cards; read the treatment-minus-same-card-Base deltas (and DiD) only.
- Same-config reruns differ by up to ~4.4 FAD on one card (5090: 18.0 vs 13.6), so single-seed arm differences smaller than that are not interpretable as method effects.
