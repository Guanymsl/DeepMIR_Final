Rendered from g1b_result.json; numbers and labels only. Reading rules: G1B_PREREG.md Sections 6-7 and G1B_POSTSTAMP_NOTES.md.

## Meta

- utc_time: 2026-12-24T17:57:51.241956+00:00
- seed: 20261225
- bootstrap resamples: 10000
- python: 3.12.3
- numpy: 2.3.5
- sha256 script: c2feaf640e6a222c72e7c88693c48c2b6f52fd1d0bd81e2c54eb19ab6b6db138
- sha256 pool: b80643ed50c1233a5d87f3922f79e2f2378098aa076bdcc17e655bc257fb3e9d
- sha256 g1b: e2d9291c5f43ef9a3e3550d0a0fc66e1b27311cfd7d6352ac13eaf94fd878422
- sha256 colmap: 2b349c7ea1f5d434b757687c7c4c1e2354e0acb6f6572e6f277fcafe2a1dd049
- argv:
  - --pool
  - <SHARED>/expr4/ext/X06_bonpool/per_clip.csv
  - --g1b
  - <SHARED>/expr4/ext/W33_G1B_BASE/g1b_per_clip.csv
  - --colmap
  - <SHARED>/hack_theory_20261223/code/g1b/g1b_colmap.json
  - --out
  - <SHARED>/hack_theory_20261223/out/g1b

## Validity and clip counts

- valid: true
- C1 pass: true
- C1 mean_std_dev: 0.0386
- C1 variance_ratio: 1.0606
- C2 pass: true

| part | level | complete | cells |
|---|---|---|---|
| A | 0.8 | 192 | 192 |
| A | 0.6 | 192 | 192 |
| A | 0.4 | 192 | 192 |
| B | 0.6 | 96 | 96 |

- clip rows: 960

| kind | level | expected | missing | silent | unusable |
|---|---|---|---|---|---|
| trunk | trunk | 192 | 0 | 0 | 0 |
| ode | 0.8 | 192 | 0 | 0 | 0 |
| ode | 0.6 | 192 | 0 | 0 | 0 |
| ode | 0.4 | 192 | 0 | 0 | 0 |
| sde | 0.6 | 192 | 0 | 0 | 0 |

## Constants and eta

| name | value |
|---|---|
| eta.eta_star | 2.3049815406193375 |
| eta.gain_at_eta | 0.6072979552986241 |
| eta.target | 0.6072979553 |
| constants.additivity_defect_m3.0 | 0.005 |
| constants.additivity_defect_m3.1 | -0.01 |
| constants.additivity_defect_m3.2 | 0.022 |
| constants.boot | 10000 |
| constants.c1_max_abs_mean | 0.35 |
| constants.c1_var_range.0 | 0.55 |
| constants.c1_var_range.1 | 1.6 |
| constants.c2_min_complete | 0.95 |
| constants.eta_bracket.0 | 0.0 |
| constants.eta_bracket.1 | 20.0 |
| constants.eta_target_gain | 0.6072979553 |
| constants.eta_tol | 1e-10 |
| constants.flag_ratio_range.0 | 0.8 |
| constants.flag_ratio_range.1 | 1.25 |
| constants.flag_shift | 0.25 |
| constants.g2.high06.centroid.0 | 0.9695750256 |
| constants.g2.high06.centroid.1 | 0.9649142868 |
| constants.g2.high06.centroid.2 | 0.9740001389 |
| constants.g2.high06.m3.0 | 0.9613860666 |
| constants.g2.high06.m3.1 | 0.9499282298 |
| constants.g2.high06.m3.2 | 0.9714638877 |
| constants.g2.low04.centroid.0 | 0.0125803199 |
| constants.g2.low04.centroid.1 | 0.0105904979 |
| constants.g2.low04.centroid.2 | 0.0145636954 |
| constants.g2.low04.m3.0 | 0.012440526 |
| constants.g2.low04.m3.1 | 0.0051558292 |
| constants.g2.low04.m3.2 | 0.0200266329 |
| constants.g2.low06.centroid.0 | 0.0404017873 |
| constants.g2.low06.centroid.1 | 0.034615689 |
| constants.g2.low06.centroid.2 | 0.0462339649 |
| constants.g2.low06.m3.0 | 0.0438037593 |
| constants.g2.low06.m3.1 | 0.0315417999 |
| constants.g2.low06.m3.2 | 0.0586239772 |
| constants.g2.low08.centroid.0 | 0.1626097509 |
| constants.g2.low08.centroid.1 | 0.1390089069 |
| constants.g2.low08.centroid.2 | 0.1869821997 |
| constants.g2.low08.m3.0 | 0.2089156041 |
| constants.g2.low08.m3.1 | 0.1580719995 |
| constants.g2.low08.m3.2 | 0.2635986822 |
| constants.kappa | 0.945496 |
| constants.kappa2 | 0.893964 |
| constants.levels.0 | 0.8 |
| constants.levels.1 | 0.6 |
| constants.levels.2 | 0.4 |
| constants.n_branch | 2 |
| constants.n_pool | 32 |
| constants.n_prompts | 48 |
| constants.n_sde_trunk | 2 |
| constants.n_trunk | 4 |
| constants.om4_clip | 5.0 |
| constants.om4_eps | 0.0001 |
| constants.r2_lower.L_direct.0.6 | 0.9023636 |
| constants.r2_lower.L_low.0.4 | 0.9603478 |
| constants.r2_lower.L_low.0.6 | 0.8861888 |
| constants.r2_lower.L_low.0.8 | 0.5422869 |
| constants.r2_lower_om4.L_direct_om.0.6 | 0.8066806 |
| constants.r2_lower_om4.L_low_om.0.4 | 0.8585164 |
| constants.r2_lower_om4.L_low_om.0.6 | 0.7922209 |
| constants.r2_lower_om4.L_low_om.0.8 | 0.484785 |
| constants.r2_upper.U_nft_bg0.3.0.4 | 0.9531 |
| constants.r2_upper.U_nft_bg0.3.0.6 | 0.8442 |
| constants.r2_upper.U_nft_bg0.3.0.8 | 0.5931 |
| constants.r2_upper.U_nft_bg1.0.4 | 0.9671 |
| constants.r2_upper.U_nft_bg1.0.6 | 0.8721 |
| constants.r2_upper.U_nft_bg1.0.8 | 0.6233 |
| constants.r2_upper.U_nft_bg3.0.4 | 0.9779 |
| constants.r2_upper.U_nft_bg3.0.6 | 0.9035 |
| constants.r2_upper.U_nft_bg3.0.8 | 0.6721 |
| constants.r2_upper.U_tilt.0.4 | 0.9871 |
| constants.r2_upper.U_tilt.0.6 | 0.9425 |
| constants.r2_upper.U_tilt.0.8 | 0.773 |
| constants.sde_level | 0.6 |
| constants.se_divisor | 3.92 |
| constants.seed | 20261225 |
| constants.unstable_fraction | 0.01 |
| constants.z_crit | 1.96 |

## Flags

- A1_ODE 0.8: false
- A1_ODE 0.6: false
- A1_ODE 0.4: false
- A1_SDE: false
- T3_VIOLATED: false
- Q_NOT_MONOTONE lin: false
- Q_NOT_MONOTONE exp: false
- Q_NOT_MONOTONE om4: false
- Q_NOT_MONOTONE_where: []
- missing_intervals: []

## Primary result P1 (t = 0.6)

- P1 label: WEIGHT_DEPENDENT
- P1 label_without_suffix: WEIGHT_DEPENDENT
- P1 suffix_reasons: []
- P1 L_min: 0.8387
- P1 adapter_share_above_t: 0.9614
- P1 se_G2: 0.0055

| VR value | 95 % interval | boot sd | frac denom zero/sign change | tag |
|---|---|---|---|---|
| 1.0090 | [0.8915, 1.1350] | 0.0623 | 0.0000 | null |

| weight | Q | Q 95 % interval | Q boot sd | z | Q tag | Qn | Qn 95 % interval | Qn boot sd | zn | Qn tag |
|---|---|---|---|---|---|---|---|---|---|---|
| lin | 0.9073 | [0.8435, 0.9708] | 0.0326 | -1.638 | null | 0.9032 | [0.8742, 0.9267] | 0.0134 | -4.010 | null |
| exp | 0.9947 | [0.8495, 1.0819] | 0.0697 | 0.477 | null | 0.9902 | [0.8609, 1.0681] | 0.0619 | 0.464 | null |
| om4 | 0.8989 | [0.8387, 0.9609] | 0.0312 | -1.976 | null | 0.8948 | [0.8624, 0.9225] | 0.0154 | -4.066 | null |
| eqp | 0.9157 | [0.8491, 0.9799] | 0.0335 | -1.345 | null | 0.9116 | [0.8788, 0.9372] | 0.0148 | -3.158 | null |

## P1n

- P1n label: WEIGHT_DEPENDENT
- P1n label_without_suffix: WEIGHT_DEPENDENT
- P1n suffix_reasons: []

## R3_CHECK

- R3_CHECK label: NOT_REJECTED
- R3_CHECK label_without_suffix: NOT_REJECTED
- R3_CHECK suffix_reasons: []

## Secondary comparisons


### t = 0.4

- gate: low04
- P1 rule label: SELECTION_CONSISTENT
- P1 rule label_without_suffix: SELECTION_CONSISTENT
- P1 rule suffix_reasons: []
- P1n rule label: WEIGHT_DEPENDENT
- P1n rule label_without_suffix: WEIGHT_DEPENDENT
- P1n rule suffix_reasons: []
- t = 0.4 adapter_share_above_t: 0.9876
- t = 0.4 se_G2: 0.0038

| VR value | 95 % interval | boot sd | frac denom zero/sign change | tag |
|---|---|---|---|---|
| 1.0411 | [0.9610, 1.1171] | 0.0395 | 0.0000 | null |

| weight | Q | Q 95 % interval | Q boot sd | z | Q tag | Qn | Qn 95 % interval | Qn boot sd | zn | Qn tag |
|---|---|---|---|---|---|---|---|---|---|---|
| lin | 0.9839 | [0.9405, 1.0228] | 0.0207 | -0.173 | null | 0.9643 | [0.9534, 0.9739] | 0.0052 | -3.607 | null |
| exp | 0.9870 | [0.9310, 1.0133] | 0.0216 | -0.025 | null | 0.9673 | [0.9250, 0.9974] | 0.0189 | -1.051 | null |
| om4 | 0.9755 | [0.9328, 1.0142] | 0.0206 | -0.575 | null | 0.9561 | [0.9399, 0.9706] | 0.0079 | -3.605 | null |
| eqp | 0.9919 | [0.9484, 1.0312] | 0.0209 | 0.203 | null | 0.9721 | [0.9553, 0.9884] | 0.0085 | -1.664 | null |

### t = 0.6

- gate: low06
- P1 rule label: SELECTION_CONSISTENT
- P1 rule label_without_suffix: SELECTION_CONSISTENT
- P1 rule suffix_reasons: []
- P1n rule label: WEIGHT_DEPENDENT
- P1n rule label_without_suffix: WEIGHT_DEPENDENT
- P1n rule suffix_reasons: []
- t = 0.6 adapter_share_above_t: 0.9562
- t = 0.6 se_G2: 0.0069

| VR value | 95 % interval | boot sd | frac denom zero/sign change | tag |
|---|---|---|---|---|
| 1.0090 | [0.8915, 1.1350] | 0.0623 | 0.0000 | null |

| weight | Q | Q 95 % interval | Q boot sd | z | Q tag | Qn | Qn 95 % interval | Qn boot sd | zn | Qn tag |
|---|---|---|---|---|---|---|---|---|---|---|
| lin | 0.9073 | [0.8435, 0.9708] | 0.0326 | -1.469 | null | 0.9032 | [0.8742, 0.9267] | 0.0134 | -3.509 | null |
| exp | 0.9947 | [0.8495, 1.0819] | 0.0697 | 0.550 | null | 0.9902 | [0.8609, 1.0681] | 0.0619 | 0.546 | null |
| om4 | 0.8989 | [0.8387, 0.9609] | 0.0312 | -1.796 | null | 0.8948 | [0.8624, 0.9225] | 0.0154 | -3.632 | null |
| eqp | 0.9157 | [0.8491, 0.9799] | 0.0335 | -1.183 | null | 0.9116 | [0.8788, 0.9372] | 0.0148 | -2.734 | null |

### t = 0.8

- gate: low08
- P1 rule label: WEIGHT_DEPENDENT
- P1 rule label_without_suffix: WEIGHT_DEPENDENT
- P1 rule suffix_reasons: []
- P1n rule label: WEIGHT_DEPENDENT
- P1n rule label_without_suffix: WEIGHT_DEPENDENT
- P1n rule suffix_reasons: []
- t = 0.8 adapter_share_above_t: 0.7911
- t = 0.8 se_G2: 0.0269

| VR value | 95 % interval | boot sd | frac denom zero/sign change | tag |
|---|---|---|---|---|
| 0.9719 | [0.8063, 1.1743] | 0.0947 | 0.0000 | null |

| weight | Q | Q 95 % interval | Q boot sd | z | Q tag | Qn | Qn 95 % interval | Qn boot sd | zn | Qn tag |
|---|---|---|---|---|---|---|---|---|---|---|
| lin | 0.7284 | [0.6440, 0.8074] | 0.0420 | -1.257 | null | 0.7388 | [0.6750, 0.7943] | 0.0307 | -1.281 | null |
| exp | 0.6207 | [0.5231, 0.8178] | 0.0815 | -1.984 | null | 0.6296 | [0.5382, 0.8086] | 0.0753 | -2.018 | null |
| om4 | 0.7405 | [0.6523, 0.8230] | 0.0436 | -0.988 | null | 0.7511 | [0.6813, 0.8123] | 0.0333 | -0.933 | null |
| eqp | 0.7462 | [0.6671, 0.8155] | 0.0383 | -0.958 | null | 0.7569 | [0.6891, 0.8157] | 0.0326 | -0.809 | null |

## P2 comparisons

| level | comparison | bound name | bound | label |
|---|---|---|---|---|
| 0.8 | upper | U_nft_bg0.3 | 0.5931 | NOT_REJECTED |
| 0.8 | upper | U_nft_bg1 | 0.6233 | NOT_REJECTED |
| 0.8 | upper | U_nft_bg3 | 0.6721 | NOT_REJECTED |
| 0.8 | upper | U_tilt | 0.7730 | NOT_REJECTED |
| 0.8 | lower_reward | L_low | 0.5423 | OPEN |
| 0.6 | upper | U_nft_bg0.3 | 0.8442 | NOT_REJECTED |
| 0.6 | upper | U_nft_bg1 | 0.8721 | NOT_REJECTED |
| 0.6 | upper | U_nft_bg3 | 0.9035 | NOT_REJECTED |
| 0.6 | upper | U_tilt | 0.9425 | NOT_REJECTED |
| 0.6 | lower_reward | L_direct | 0.9024 | OPEN |
| 0.6 | lower_reward | L_low | 0.8862 | OPEN |
| 0.6 | lower_om4_reward | L_direct_om | 0.8067 | RESPECTED |
| 0.6 | lower_om4_reward | L_low_om | 0.7922 | RESPECTED |
| 0.4 | upper | U_nft_bg0.3 | 0.9531 | NOT_REJECTED |
| 0.4 | upper | U_nft_bg1 | 0.9671 | NOT_REJECTED |
| 0.4 | upper | U_nft_bg3 | 0.9779 | NOT_REJECTED |
| 0.4 | upper | U_tilt | 0.9871 | NOT_REJECTED |
| 0.4 | lower_reward | L_low | 0.9603 | OPEN |

- T4 0.6: OPEN

| level | statistic | value | 95 % interval | boot sd | frac denom zero/sign change | tag |
|---|---|---|---|---|---|---|
| 0.8 | R2_lo | 0.5458 | [0.4556, 0.6309] | 0.0451 | 0.0000 | null |
| 0.6 | R2_lo | 0.8157 | [0.7643, 0.8588] | 0.0242 | 0.0000 | null |
| 0.4 | R2_lo | 0.9299 | [0.9090, 0.9485] | 0.0100 | 0.0000 | null |
| 0.6 | reward.R2_ex | 0.8967 | [0.8676, 0.9211] | 0.0138 | 0.0000 | null |
| 0.6 | reward.R2_tr | 0.8645 | [0.7977, 0.9186] | 0.0309 | 0.0000 | null |
| 0.6 | reward.R2_br | 0.9128 | [0.8814, 0.9387] | 0.0146 | 0.0000 | null |
| 0.6 | om4_reward.R2_ex | 0.9012 | [0.8794, 0.9219] | 0.0109 | 0.0000 | null |
| 0.6 | om4_reward.R2_tr | 0.8808 | [0.8203, 0.9331] | 0.0286 | 0.0000 | null |
| 0.6 | om4_reward.R2_br | 0.9114 | [0.8846, 0.9357] | 0.0130 | 0.0000 | null |

## Per-level estimates


### t = 0.8

| statistic | weight | value | 95 % interval | boot sd | frac denom zero/sign change | tag |
|---|---|---|---|---|---|---|
| Q_r | lin | 0.7284 | [0.6440, 0.8074] | 0.0420 | 0.0000 | null |
| Q_r | exp | 0.6207 | [0.5231, 0.8178] | 0.0815 | 0.0000 | null |
| Q_r | om4 | 0.7405 | [0.6523, 0.8230] | 0.0436 | 0.0000 | null |
| Q_r | eqp | 0.7462 | [0.6671, 0.8155] | 0.0383 | 0.0000 | null |
| Qhat_r | lin | 0.7366 | [0.6548, 0.8132] | 0.0407 | 0.0000 | null |
| Qhat_r | exp | 0.6322 | [0.5375, 0.8234] | 0.0791 | 0.0000 | null |
| Qhat_r | om4 | 0.7484 | [0.6628, 0.8284] | 0.0422 | 0.0000 | null |
| Qhat_r | eqp | 0.7539 | [0.6772, 0.8211] | 0.0371 | 0.0000 | null |
| Qn_r | lin | 0.7388 | [0.6750, 0.7943] | 0.0307 | 0.0000 | null |
| Qn_r | exp | 0.6296 | [0.5382, 0.8086] | 0.0753 | 0.0000 | null |
| Qn_r | om4 | 0.7511 | [0.6813, 0.8123] | 0.0333 | 0.0000 | null |
| Qn_r | eqp | 0.7569 | [0.6891, 0.8157] | 0.0326 | 0.0000 | null |
| Q_c | lin | 0.9072 | [0.7451, 1.0996] | 0.2665 | 0.0011 | null |
| Q_c | exp | 1.2512 | [0.5996, 1.9918] | 1.9930 | 0.0031 | null |
| Q_c | om4 | 0.9302 | [0.7416, 1.1593] | 0.1707 | 0.0018 | null |
| Q_c | eqp | 0.9184 | [0.7166, 1.1644] | 0.3841 | 0.0021 | null |
| Qhat_c | lin | 0.9100 | [0.7528, 1.0966] | 0.2585 | 0.0011 | null |
| Qhat_c | exp | 1.2436 | [0.6118, 1.9617] | 1.9326 | 0.0031 | null |
| Qhat_c | om4 | 0.9323 | [0.7494, 1.1544] | 0.1655 | 0.0018 | null |
| Qhat_c | eqp | 0.9209 | [0.7251, 1.1594] | 0.3724 | 0.0021 | null |
| VR | - | 0.9719 | [0.8063, 1.1743] | 0.0947 | 0.0000 | null |
| VRhat | - | 0.9728 | [0.8122, 1.1690] | 0.0918 | 0.0000 | null |
| rho_r | - | 0.7388 | [0.6750, 0.7943] | 0.0307 | 0.0000 | null |
| R2_lo | - | 0.5458 | [0.4556, 0.6309] | 0.0451 | 0.0000 | null |
| d_ode | - | -0.1246 | [-0.2342, -0.0136] | 0.0564 | 0.0000 | null |
| d_ode_centroid_hz | - | -58.1597 | [-100.2918, -17.3179] | 21.3093 | 0.0000 | null |
| K_hi | - | 1.2455 | [0.9958, 1.5388] | 0.3700 | 0.0011 | null |
| K_lo | - | 0.3418 | [-0.3936, 1.0156] | 1.0254 | 0.0011 | null |

### t = 0.6

| statistic | weight | value | 95 % interval | boot sd | frac denom zero/sign change | tag |
|---|---|---|---|---|---|---|
| Q_r | lin | 0.9073 | [0.8435, 0.9708] | 0.0326 | 0.0000 | null |
| Q_r | exp | 0.9947 | [0.8495, 1.0819] | 0.0697 | 0.0000 | null |
| Q_r | om4 | 0.8989 | [0.8387, 0.9609] | 0.0312 | 0.0000 | null |
| Q_r | eqp | 0.9157 | [0.8491, 0.9799] | 0.0335 | 0.0000 | null |
| Qhat_r | lin | 0.9101 | [0.8482, 0.9716] | 0.0316 | 0.0000 | null |
| Qhat_r | exp | 0.9949 | [0.8541, 1.0794] | 0.0675 | 0.0000 | null |
| Qhat_r | om4 | 0.9019 | [0.8436, 0.9621] | 0.0302 | 0.0000 | null |
| Qhat_r | eqp | 0.9182 | [0.8536, 0.9805] | 0.0325 | 0.0000 | null |
| Qn_r | lin | 0.9032 | [0.8742, 0.9267] | 0.0134 | 0.0000 | null |
| Qn_r | exp | 0.9902 | [0.8609, 1.0681] | 0.0619 | 0.0000 | null |
| Qn_r | om4 | 0.8948 | [0.8624, 0.9225] | 0.0154 | 0.0000 | null |
| Qn_r | eqp | 0.9116 | [0.8788, 0.9372] | 0.0148 | 0.0000 | null |
| Q_c | lin | 0.9464 | [0.8340, 1.0649] | 0.1936 | 0.0011 | null |
| Q_c | exp | 0.9453 | [0.8416, 1.0217] | 0.4618 | 0.0031 | null |
| Q_c | om4 | 0.9499 | [0.8249, 1.0869] | 0.1131 | 0.0018 | null |
| Q_c | eqp | 0.9241 | [0.8060, 1.0674] | 0.1953 | 0.0021 | null |
| Qhat_c | lin | 0.9480 | [0.8390, 1.0629] | 0.1877 | 0.0011 | null |
| Qhat_c | exp | 0.9469 | [0.8464, 1.0211] | 0.4478 | 0.0031 | null |
| Qhat_c | om4 | 0.9514 | [0.8302, 1.0843] | 0.1096 | 0.0018 | null |
| Qhat_c | eqp | 0.9264 | [0.8118, 1.0653] | 0.1893 | 0.0021 | null |
| VR | - | 1.0090 | [0.8915, 1.1350] | 0.0623 | 0.0000 | null |
| VRhat | - | 1.0088 | [0.8948, 1.1309] | 0.0604 | 0.0000 | null |
| rho_r | - | 0.9032 | [0.8742, 0.9267] | 0.0134 | 0.0000 | null |
| R2_lo | - | 0.8157 | [0.7643, 0.8588] | 0.0242 | 0.0000 | null |
| d_ode | - | 0.0493 | [-0.0069, 0.1078] | 0.0291 | 0.0000 | null |
| d_ode_centroid_hz | - | -5.2653 | [-29.8250, 17.8975] | 12.2155 | 0.0000 | null |
| K_hi | - | 1.0432 | [0.9042, 1.2038] | 0.2263 | 0.0011 | null |
| K_lo | - | 0.5778 | [-0.7783, 2.8740] | 9.4604 | 0.0026 | null |
| R2_br_r | - | 0.9128 | [0.8814, 0.9387] | 0.0146 | 0.0000 | null |
| R2_tr_r | - | 0.8645 | [0.7977, 0.9186] | 0.0309 | 0.0000 | null |
| R2_ex_r | - | 0.8967 | [0.8676, 0.9211] | 0.0138 | 0.0000 | null |
| R2_cov_r | - | 1.1326 | [0.8104, 1.5069] | 0.1805 | 0.0000 | null |
| D_r | - | 1.3688 | [0.8990, 2.1288] | 0.3159 | 0.0000 | null |
| d_sde_r | - | -0.0796 | [-0.1681, 0.0043] | 0.0438 | 0.0000 | null |
| TVR_r | - | 1.2633 | [0.9058, 1.6829] | 0.1978 | 0.0000 | null |
| R2_br_c | - | 0.9892 | [0.9830, 0.9929] | 0.0026 | 0.0000 | null |
| R2_tr_c | - | 0.9460 | [0.8691, 0.9870] | 0.0326 | 0.0000 | null |
| R2_ex_c | - | 0.9748 | [0.9480, 0.9891] | 0.0112 | 0.0000 | null |
| R2_cov_c | - | 1.4335 | [0.6252, 2.7730] | 0.5642 | 0.0000 | null |
| D_c | - | 3.6595 | [1.0755, 8.7428] | 2.0947 | 0.0000 | null |
| d_sde_c | - | -0.0486 | [-0.1026, -0.0030] | 0.0252 | 0.0000 | null |
| TVR_c | - | 1.3491 | [0.6069, 2.6509] | 0.5452 | 0.0000 | null |
| R2_br_o | - | 0.9114 | [0.8846, 0.9357] | 0.0130 | 0.0000 | null |
| R2_tr_o | - | 0.8808 | [0.8203, 0.9331] | 0.0286 | 0.0000 | null |
| R2_ex_o | - | 0.9012 | [0.8794, 0.9219] | 0.0109 | 0.0000 | null |
| R2_cov_o | - | 1.0731 | [0.8801, 1.2772] | 0.1016 | 0.0000 | null |
| D_o | - | 1.2303 | [0.7707, 1.9331] | 0.2953 | 0.0000 | null |
| d_sde_o | - | -0.0698 | [-0.1467, 0.0034] | 0.0384 | 0.0000 | null |
| TVR_o | - | 1.1577 | [0.9652, 1.3576] | 0.0994 | 0.0000 | null |
| T3 | - | 0.0810 | [0.0335, 0.1355] | 0.0261 | 0.0000 | null |
| T4 | - | 0.0106 | [-0.0607, 0.0866] | 0.0378 | 0.0000 | null |
| branch_slope_hz_per_m3 | - | 24.3236 | [-108.0353, 186.2198] | 74.9032 | 0.0000 | null |
| branch_slope_rel | - | -0.0568 | [-0.4725, 0.2645] | 0.1865 | 0.0000 | null |

### t = 0.4

| statistic | weight | value | 95 % interval | boot sd | frac denom zero/sign change | tag |
|---|---|---|---|---|---|---|
| Q_r | lin | 0.9839 | [0.9405, 1.0228] | 0.0207 | 0.0000 | null |
| Q_r | exp | 0.9870 | [0.9310, 1.0133] | 0.0216 | 0.0000 | null |
| Q_r | om4 | 0.9755 | [0.9328, 1.0142] | 0.0206 | 0.0000 | null |
| Q_r | eqp | 0.9919 | [0.9484, 1.0312] | 0.0209 | 0.0000 | null |
| Qhat_r | lin | 0.9844 | [0.9423, 1.0221] | 0.0201 | 0.0000 | null |
| Qhat_r | exp | 0.9874 | [0.9331, 1.0129] | 0.0209 | 0.0000 | null |
| Qhat_r | om4 | 0.9762 | [0.9348, 1.0138] | 0.0200 | 0.0000 | null |
| Qhat_r | eqp | 0.9921 | [0.9499, 1.0303] | 0.0203 | 0.0000 | null |
| Qn_r | lin | 0.9643 | [0.9534, 0.9739] | 0.0052 | 0.0000 | null |
| Qn_r | exp | 0.9673 | [0.9250, 0.9974] | 0.0189 | 0.0000 | null |
| Qn_r | om4 | 0.9561 | [0.9399, 0.9706] | 0.0079 | 0.0000 | null |
| Qn_r | eqp | 0.9721 | [0.9553, 0.9884] | 0.0085 | 0.0000 | null |
| Q_c | lin | 1.0191 | [0.9962, 1.0591] | 0.0528 | 0.0011 | null |
| Q_c | exp | 1.0509 | [0.9674, 1.1772] | 0.2719 | 0.0031 | null |
| Q_c | om4 | 1.0181 | [0.9876, 1.0727] | 0.0544 | 0.0018 | null |
| Q_c | eqp | 1.0120 | [0.9849, 1.0642] | 0.1029 | 0.0021 | null |
| Qhat_c | lin | 1.0185 | [0.9963, 1.0573] | 0.0512 | 0.0011 | null |
| Qhat_c | exp | 1.0493 | [0.9684, 1.1718] | 0.2637 | 0.0031 | null |
| Qhat_c | om4 | 1.0175 | [0.9880, 1.0705] | 0.0527 | 0.0018 | null |
| Qhat_c | eqp | 1.0116 | [0.9854, 1.0623] | 0.0998 | 0.0021 | null |
| VR | - | 1.0411 | [0.9610, 1.1171] | 0.0395 | 0.0000 | null |
| VRhat | - | 1.0398 | [0.9622, 1.1135] | 0.0383 | 0.0000 | null |
| rho_r | - | 0.9643 | [0.9534, 0.9739] | 0.0052 | 0.0000 | null |
| R2_lo | - | 0.9299 | [0.9090, 0.9485] | 0.0100 | 0.0000 | null |
| d_ode | - | -0.0062 | [-0.0506, 0.0385] | 0.0229 | 0.0000 | null |
| d_ode_centroid_hz | - | 4.1730 | [-2.4020, 10.9735] | 3.3911 | 0.0000 | null |
| K_hi | - | 1.0357 | [0.9865, 1.0982] | 0.0584 | 0.0011 | null |
| K_lo | - | -1.1861 | null | 245.7299 | 0.2032 | UNSTABLE |

### Not tied to one level

| statistic | weight | value | 95 % interval | boot sd | frac denom zero/sign change | tag |
|---|---|---|---|---|---|---|
| DQ_hi | lin | 0.0767 | [0.0081, 0.1448] | 0.0353 | 0.0000 | null |
| DQ_hi | exp | -0.0077 | [-0.0792, 0.1195] | 0.0570 | 0.0000 | null |
| DQ_hi | om4 | 0.0766 | [0.0143, 0.1380] | 0.0315 | 0.0000 | null |
| DQ_lo | lin | 0.1789 | [0.0766, 0.2764] | 0.0511 | 0.0000 | null |
| DQ_lo | exp | 0.3740 | [0.0706, 0.5493] | 0.1423 | 0.0000 | null |
| DQ_lo | om4 | 0.1584 | [0.0587, 0.2563] | 0.0503 | 0.0000 | null |
| C1_mean | - | 0.0386 | [-0.1113, 0.1803] | 0.0740 | 0.0000 | null |
| C1_var | - | 1.0606 | [0.8455, 1.2995] | 0.1167 | 0.0000 | null |
| pool_slope_hz_per_m3 | - | -427.9605 | [-565.6008, -295.6886] | 69.4778 | 0.0000 | null |

## Centroid block

| gate | level | Q_c | 95 % interval | boot sd | tag | adapter share above t | se_G2 | z | label |
|---|---|---|---|---|---|---|---|---|---|
| high06 | 0.6 | 0.9464 | [0.8340, 1.0649] | 0.1936 | null | 0.9696 | 0.0023 | -0.120 | NOT_INTERPRETED |
| low04 | 0.4 | 1.0191 | [0.9962, 1.0591] | 0.0528 | null | 0.9874 | 0.0010 | 0.600 | NOT_INTERPRETED |
| low06 | 0.6 | 0.9464 | [0.8340, 1.0649] | 0.1936 | null | 0.9596 | 0.0030 | -0.068 | NOT_INTERPRETED |
| low08 | 0.8 | 0.9072 | [0.7451, 1.0996] | 0.2665 | null | 0.8374 | 0.0122 | 0.262 | NOT_INTERPRETED |

## Verdict

- verdict: WEIGHT_DEPENDENT

## Other fields

none
