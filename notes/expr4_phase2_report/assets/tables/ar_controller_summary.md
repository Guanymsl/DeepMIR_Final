# Adaptive-reference controller trajectories (pre-registered report)

c = reference_coefficient_used; D̄ = window-10 mean reference_deviation (dual_D); oscillation = c max/min over rounds 100–200. Rows for running arms are partial.

| key | rounds_logged | delta | c_final | c_min_r100_200 | c_max_r100_200 | c_max/min_r100_200 | Dbar_median_r100_200 | Dbar/delta |
|---|---|---|---|---|---|---|---|---|
| ar_pi_s42 | 200 | 0.0012 | 0.641 | 0.0304 | 10 | 329 | 0.00179 | 1.49 |
| ar_pi_s43 | 200 | 0.0012 | 0.886 | 0.416 | 0.886 | 2.13 | 0.00118 | 0.987 |
| ar_pi_s44 | 200 | 0.0012 | 1.07 | 0.0345 | 1.09 | 31.5 | 0.00181 | 1.51 |
| ar_dual_s42 | 200 | 0.0012 | 0.834 | 0.01 | 10 | 1e+03 | 0.00136 | 1.14 |
| ar_dual_s43 | 70 | 0.0012 | 0.026 |  |  |  |  |  |
| ar_prop_s42 | 200 | 0.0012 | 0.01 | 0.01 | 1.65 | 165 | 0.00133 | 1.11 |
| arws2_pi06_s42 | 200 | 0.000606 | 0.732 | 0.126 | 1.81 | 14.4 | 0.000699 | 1.15 |
| arws2_pi24_s42 | 200 | 0.0024 | 1.85 | 0.01 | 10 | 1e+03 | 0.0023 | 0.959 |
| arws2_pi12_s43 | 200 | 0.0012 | 0.374 | 0.342 | 1.48 | 4.32 | 0.000923 | 0.769 |
| arws2_pi12_s44 | 200 | 0.0012 | 0.921 | 0.033 | 1.06 | 32.2 | 0.00185 | 1.55 |
