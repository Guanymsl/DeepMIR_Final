# ACE-Step v1 vs 1.5: each method vs its own backbone's Base (RTX 5090, D100)

D100 dev set (100 prompts, one clip each, CFG 1, 50 steps). 95% CI = prompt-paired bootstrap (4,000 draws; FAD 1,000 draws, cohort re-estimated); it does not include training-seed variance (same-config reruns differ by up to ~4.4 FAD on the 5090, 13.4-15.4 on the 5070 Ti). GQ: CLAP lower >= -.01, FAD upper <= +.50, KL upper <= +.05 and >= 1 independent improvement; NONINF = non-inferior without improvement. v1 arms are compared with v1's own Base EVD (P2_V1_base_evd), never with the 1.5 Base. v1 pairing: pending (P2_V1_base_evd: NOT_STARTED); checked automatically when it PASSes. v1 specifics (PHASE2_V1_IMPL.md): 3.5B DiT, shift 3, 108 latent frames cut to 10 s (31 ms tail), UMT5 text encoder, 16 kHz vocoder bandwidth — absolute v1 − 1.5 differences mix all of these and are descriptive. The 1.5 rows repeat the master-table values. s43/s44 v1 arms run only if P2_V1_exp_gate_* decides PASS (PHASE2_W25R_PREREG.md). Single seed per row: DESCRIPTIVE.

| method | seed | backbone | comparison | key | arm_id | state | dM3_95CI | dCLAP_95CI | dFAD_95CI | dKL_95CI | dcentroid_Hz_95CI | abs_FAD | abs_M3 | abs_CLAP | GQ | v1_exp_gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 42 | v1 | absolute (v1 Base, 5090) | v1base | P2_V1_base_evd | NOT_STARTED |  |  |  |  |  |  |  |  |  |  |
| Base | 42 | 1.5 | absolute (1.5 Base X01, 5090) | base5090 | X01_cfg_1v7 | PASS |  |  |  |  |  | 6.70 | -0.828 | 0.2323 |  |  |
| Base | 42 | v1 - 1.5 | v1 Base - 1.5 Base (different models; descriptive) | v1base - base5090 |  | PENDING |  |  |  |  |  |  |  |  |  |  |
| NFT formal (c 1e-4) | 42 | v1 | vs v1 Base (P2_V1_base_evd) | v1_formal_s42 | P2_V1_nft_formal_s42 | NOT_STARTED |  |  |  |  |  |  |  |  |  | P2_V1_exp_gate_formal: not_started |
| NFT formal (c 1e-4) | 42 | 1.5 | vs 1.5 Base (X01_cfg_1v7) | nft_1686 | P2_Q4_modern_base_s42 | PASS | -0.548 [-0.923,-0.184] | -0.1507 [-0.1815,-0.1196] | +11.306 [+8.624,+13.618] | +0.894 [+0.689,+1.111] | -1133 [-1319,-958] | 18.01 | -1.376 | 0.0816 | FAIL |  |
| NFT formal (c 1e-4) | 42 | DiD | (v1 Δ) − (1.5 Δ), prompt-paired, descriptive | v1_formal_s42 vs nft_1686 |  | PENDING |  |  |  |  |  |  |  |  |  |  |
| NFT formal (c 1e-4) | 43 | v1 | vs v1 Base (P2_V1_base_evd) | v1_formal_s43 | P2_V1_nft_formal_s43 | NOT_STARTED (gate not_started) |  |  |  |  |  |  |  |  |  | P2_V1_exp_gate_formal: not_started |
| NFT formal (c 1e-4) | 43 | 1.5 | vs 1.5 Base (X01_cfg_1v7) | nft_s43 | P2_Q4_high_weak_s43_u200 | PASS | +1.170 [+0.948,+1.378] | -0.0672 [-0.0944,-0.0402] | +4.572 [+2.943,+5.902] | +0.360 [+0.171,+0.564] | -876 [-1034,-735] | 11.28 | 0.342 | 0.1651 | FAIL |  |
| NFT formal (c 1e-4) | 43 | DiD | (v1 Δ) − (1.5 Δ), prompt-paired, descriptive | v1_formal_s43 vs nft_s43 |  | PENDING |  |  |  |  |  |  |  |  |  |  |
| NFT formal (c 1e-4) | 44 | v1 | vs v1 Base (P2_V1_base_evd) | v1_formal_s44 | P2_V1_nft_formal_s44 | NOT_STARTED (gate not_started) |  |  |  |  |  |  |  |  |  | P2_V1_exp_gate_formal: not_started |
| NFT formal (c 1e-4) | 44 | 1.5 | vs 1.5 Base (X01_cfg_1v7) | nft_s44 | P2_Q4_high_weak_s44_u200 | PASS | +1.094 [+0.924,+1.262] | -0.0153 [-0.0391,+0.0074] | +2.711 [+1.480,+3.894] | +0.177 [+0.014,+0.355] | -648 [-783,-527] | 9.41 | 0.266 | 0.2169 | FAIL |  |
| NFT formal (c 1e-4) | 44 | DiD | (v1 Δ) − (1.5 Δ), prompt-paired, descriptive | v1_formal_s44 vs nft_s44 |  | PENDING |  |  |  |  |  |  |  |  |  |  |
| NFT c=1 | 42 | v1 | vs v1 Base (P2_V1_base_evd) | v1_strong_s42 | P2_V1_nft_strong_s42 | NOT_STARTED |  |  |  |  |  |  |  |  |  | P2_V1_exp_gate_strong: not_started |
| NFT c=1 | 42 | 1.5 | vs 1.5 Base (X01_cfg_1v7) | c1_90_s42 | P2_Q4_modern_highstrong_s42 | PASS | +0.196 [+0.156,+0.240] | +0.0033 [-0.0072,+0.0138] | +0.464 [+0.042,+0.794] | -0.022 [-0.092,+0.044] | -171 [-208,-140] | 7.17 | -0.632 | 0.2356 | FAIL |  |
| NFT c=1 | 42 | DiD | (v1 Δ) − (1.5 Δ), prompt-paired, descriptive | v1_strong_s42 vs c1_90_s42 |  | PENDING |  |  |  |  |  |  |  |  |  |  |
| NFT c=1 | 43 | v1 | vs v1 Base (P2_V1_base_evd) | v1_strong_s43 | P2_V1_nft_strong_s43 | NOT_STARTED (gate not_started) |  |  |  |  |  |  |  |  |  | P2_V1_exp_gate_strong: not_started |
| NFT c=1 | 43 | 1.5 | vs 1.5 Base (X01_cfg_1v7) | c1_90_s43 | P2_Q4_high_strong_s43_u200 | PASS | +0.297 [+0.240,+0.357] | +0.0088 [-0.0026,+0.0203] | +0.288 [-0.248,+0.698] | -0.015 [-0.103,+0.076] | -263 [-324,-214] | 6.99 | -0.531 | 0.2411 | FAIL |  |
| NFT c=1 | 43 | DiD | (v1 Δ) − (1.5 Δ), prompt-paired, descriptive | v1_strong_s43 vs c1_90_s43 |  | PENDING |  |  |  |  |  |  |  |  |  |  |
| NFT c=1 | 44 | v1 | vs v1 Base (P2_V1_base_evd) | v1_strong_s44 | P2_V1_nft_strong_s44 | NOT_STARTED (gate not_started) |  |  |  |  |  |  |  |  |  | P2_V1_exp_gate_strong: not_started |
| NFT c=1 | 44 | 1.5 | vs 1.5 Base (X01_cfg_1v7) | c1_90_s44 | P2_Q4_high_strong_s44_u200 | PASS | +0.139 [+0.091,+0.188] | +0.0060 [-0.0045,+0.0157] | -0.221 [-0.589,+0.093] | -0.045 [-0.108,+0.023] | -85 [-114,-59] | 6.48 | -0.689 | 0.2383 | NONINF |  |
| NFT c=1 | 44 | DiD | (v1 Δ) − (1.5 Δ), prompt-paired, descriptive | v1_strong_s44 vs c1_90_s44 |  | PENDING |  |  |  |  |  |  |  |  |  |  |
