# Stage 0: simulated Phase-3 advantages on the X06 Base BoN pool

4 prompts x 4 samples per simulated update (4000 updates, default_rng(42)); A = (R - prompt mean) / max(population std of all 16 R, 1e-6); weight r = clip(0.5 + clip(A, -5, 5) / 10, 0, 1) (configs/expr4.yaml:43, algorithms/diffusion_nft.py:26-29). M3 = GPU EVD values; AB on CPU.

| reward | n_updates | adv_std_mean | adv_abs_mean | adv_p01 | adv_p99 | adv_max_abs | frac_clipped | weight_min | weight_max | frac_weight_at_bound | weight_std_mean | adv_corr_with_R0_mean | adv_sign_agree_with_R0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m3 | 4000 | 0.786 | 0.628 | -2.041 | 1.674 | 3.130 | 0.000 | 0.187 | 0.764 | 0.000 | 0.079 | 1.000 | 1.000 |
| z_m3 | 4000 | 0.786 | 0.628 | -2.041 | 1.674 | 3.130 | 0.000 | 0.187 | 0.764 | 0.000 | 0.079 | 1.000 | 1.000 |
| ab_z | 4000 | 0.842 | 0.677 | -2.196 | 1.656 | 3.067 | 0.000 | 0.193 | 0.749 | 0.000 | 0.084 | 0.534 | 0.693 |
| r1 | 4000 | 0.827 | 0.666 | -2.113 | 1.675 | 3.118 | 0.000 | 0.188 | 0.749 | 0.000 | 0.083 | 0.856 | 0.838 |
| r2 | 4000 | 0.832 | 0.675 | -2.103 | 1.678 | 3.153 | 0.000 | 0.185 | 0.763 | 0.000 | 0.083 | 0.810 | 0.834 |
