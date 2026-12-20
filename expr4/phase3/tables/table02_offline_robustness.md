# Table 02: offline robustness (paired corrupted minus clean, D100)

Paired prompt bootstrap 95% CI (4000 draws, default_rng(42)). M3 / Audiobox on CPU. Calibrated metrics: PROVISIONAL. Sources: automatic-metric candidate labels, not human judgments. Higher is better for every reward metric; a negative delta means the reward penalises the corruption.

| source | corruption | severity | metric | n_pairs | clean_mean | corrupted_mean | paired_delta | ci_low | ci_high |
|---|---|---|---|---|---|---|---|---|---|
| B0 | lpf_loudness_matched | 8 kHz | M3 (higher better) | 100 | -0.828 | -0.796 | 0.032 | 0.010 | 0.054 |
| B0 | lpf_loudness_matched | 8 kHz | Audiobox CE (higher better) | 100 | 6.249 | 6.237 | -0.012 | -0.019 | -0.005 |
| B0 | lpf_loudness_matched | 8 kHz | Audiobox PQ (higher better) | 100 | 7.525 | 7.514 | -0.011 | -0.016 | -0.007 |
| B0 | lpf_loudness_matched | 8 kHz | AB z (higher better) | 100 | -0.000 | -0.014 | -0.014 | -0.021 | -0.008 |
| B0 | lpf_loudness_matched | 8 kHz | R1 (higher better) | 100 | 0.000 | 0.017 | 0.017 | -0.000 | 0.033 |
| B0 | lpf_loudness_matched | 8 kHz | R2 (higher better) | 100 | -0.448 | -0.416 | 0.032 | 0.005 | 0.061 |
| B0 | lpf_loudness_matched | 6 kHz | M3 (higher better) | 100 | -0.828 | -0.697 | 0.131 | 0.094 | 0.169 |
| B0 | lpf_loudness_matched | 6 kHz | Audiobox CE (higher better) | 100 | 6.249 | 5.925 | -0.324 | -0.382 | -0.266 |
| B0 | lpf_loudness_matched | 6 kHz | Audiobox PQ (higher better) | 100 | 7.525 | 7.050 | -0.475 | -0.555 | -0.399 |
| B0 | lpf_loudness_matched | 6 kHz | AB z (higher better) | 100 | -0.000 | -0.517 | -0.517 | -0.600 | -0.437 |
| B0 | lpf_loudness_matched | 6 kHz | R1 (higher better) | 100 | 0.000 | -0.163 | -0.163 | -0.206 | -0.121 |
| B0 | lpf_loudness_matched | 6 kHz | R2 (higher better) | 100 | -0.448 | -0.671 | -0.223 | -0.318 | -0.133 |
| B0 | lpf_loudness_matched | 4 kHz | M3 (higher better) | 100 | -0.828 | -0.779 | 0.050 | 0.009 | 0.093 |
| B0 | lpf_loudness_matched | 4 kHz | Audiobox CE (higher better) | 100 | 6.249 | 5.911 | -0.338 | -0.429 | -0.247 |
| B0 | lpf_loudness_matched | 4 kHz | Audiobox PQ (higher better) | 100 | 7.525 | 6.809 | -0.716 | -0.846 | -0.595 |
| B0 | lpf_loudness_matched | 4 kHz | AB z (higher better) | 100 | -0.000 | -0.698 | -0.698 | -0.825 | -0.577 |
| B0 | lpf_loudness_matched | 4 kHz | R1 (higher better) | 100 | 0.000 | -0.312 | -0.312 | -0.386 | -0.243 |
| B0 | lpf_loudness_matched | 4 kHz | R2 (higher better) | 100 | -0.448 | -0.814 | -0.366 | -0.494 | -0.251 |
| B0 | lpf_raw | 4 kHz | M3 (higher better) | 100 | -0.828 | -0.772 | 0.056 | 0.016 | 0.100 |
| B0 | lpf_raw | 4 kHz | Audiobox CE (higher better) | 100 | 6.249 | 5.913 | -0.336 | -0.426 | -0.245 |
| B0 | lpf_raw | 4 kHz | Audiobox PQ (higher better) | 100 | 7.525 | 6.822 | -0.703 | -0.831 | -0.585 |
| B0 | lpf_raw | 4 kHz | AB z (higher better) | 100 | -0.000 | -0.688 | -0.688 | -0.815 | -0.569 |
| B0 | lpf_raw | 4 kHz | R1 (higher better) | 100 | 0.000 | -0.303 | -0.303 | -0.373 | -0.236 |
| B0 | lpf_raw | 4 kHz | R2 (higher better) | 100 | -0.448 | -0.804 | -0.356 | -0.482 | -0.243 |
| B0 | gaussian_noise | SNR 20 dB | M3 (higher better) | 100 | -0.828 | -1.568 | -0.739 | -0.818 | -0.662 |
| B0 | gaussian_noise | SNR 20 dB | Audiobox CE (higher better) | 100 | 6.249 | 5.719 | -0.530 | -0.647 | -0.410 |
| B0 | gaussian_noise | SNR 20 dB | Audiobox PQ (higher better) | 100 | 7.525 | 5.476 | -2.048 | -2.185 | -1.910 |
| B0 | gaussian_noise | SNR 20 dB | AB z (higher better) | 100 | -0.000 | -1.758 | -1.758 | -1.898 | -1.613 |
| B0 | gaussian_noise | SNR 20 dB | R1 (higher better) | 100 | 0.000 | -1.422 | -1.422 | -1.506 | -1.335 |
| B0 | gaussian_noise | SNR 20 dB | R2 (higher better) | 100 | -0.448 | -2.004 | -1.557 | -1.697 | -1.412 |
| B0 | gaussian_noise | SNR 10 dB | M3 (higher better) | 100 | -0.828 | -2.304 | -1.476 | -1.570 | -1.381 |
| B0 | gaussian_noise | SNR 10 dB | Audiobox CE (higher better) | 100 | 6.249 | 5.126 | -1.123 | -1.272 | -0.974 |
| B0 | gaussian_noise | SNR 10 dB | Audiobox PQ (higher better) | 100 | 7.525 | 4.936 | -2.588 | -2.726 | -2.444 |
| B0 | gaussian_noise | SNR 10 dB | AB z (higher better) | 100 | -0.000 | -2.470 | -2.470 | -2.626 | -2.303 |
| B0 | gaussian_noise | SNR 10 dB | R1 (higher better) | 100 | 0.000 | -2.318 | -2.318 | -2.431 | -2.207 |
| B0 | gaussian_noise | SNR 10 dB | R2 (higher better) | 100 | -0.448 | -2.803 | -2.356 | -2.498 | -2.208 |
| B0 | mp3 | 64 kbps | M3 (higher better) | 100 | -0.828 | -0.765 | 0.063 | 0.027 | 0.099 |
| B0 | mp3 | 64 kbps | Audiobox CE (higher better) | 100 | 6.249 | 6.167 | -0.081 | -0.144 | -0.022 |
| B0 | mp3 | 64 kbps | Audiobox PQ (higher better) | 100 | 7.525 | 7.509 | -0.016 | -0.050 | 0.018 |
| B0 | mp3 | 64 kbps | AB z (higher better) | 100 | -0.000 | -0.056 | -0.056 | -0.107 | -0.006 |
| B0 | mp3 | 64 kbps | R1 (higher better) | 100 | 0.000 | 0.018 | 0.018 | -0.019 | 0.054 |
| B0 | mp3 | 64 kbps | R2 (higher better) | 100 | -0.448 | -0.405 | 0.042 | -0.013 | 0.097 |
| B0 | mp3 | 32 kbps | M3 (higher better) | 100 | -0.828 | -1.433 | -0.605 | -0.692 | -0.519 |
| B0 | mp3 | 32 kbps | Audiobox CE (higher better) | 100 | 6.249 | 5.453 | -0.795 | -0.933 | -0.658 |
| B0 | mp3 | 32 kbps | Audiobox PQ (higher better) | 100 | 7.525 | 6.828 | -0.697 | -0.815 | -0.588 |
| B0 | mp3 | 32 kbps | AB z (higher better) | 100 | -0.000 | -0.935 | -0.935 | -1.072 | -0.802 |
| B0 | mp3 | 32 kbps | R1 (higher better) | 100 | 0.000 | -0.912 | -0.912 | -1.017 | -0.805 |
| B0 | mp3 | 32 kbps | R2 (higher better) | 100 | -0.448 | -1.451 | -1.003 | -1.142 | -0.865 |
| B1 | lpf_loudness_matched | 8 kHz | M3 (higher better) | 100 | -0.796 | -0.761 | 0.034 | 0.010 | 0.060 |
| B1 | lpf_loudness_matched | 8 kHz | Audiobox CE (higher better) | 100 | 6.226 | 6.215 | -0.011 | -0.020 | -0.003 |
| B1 | lpf_loudness_matched | 8 kHz | Audiobox PQ (higher better) | 100 | 7.515 | 7.503 | -0.012 | -0.018 | -0.007 |
| B1 | lpf_loudness_matched | 8 kHz | AB z (higher better) | 100 | -0.019 | -0.034 | -0.015 | -0.023 | -0.007 |
| B1 | lpf_loudness_matched | 8 kHz | R1 (higher better) | 100 | 0.014 | 0.032 | 0.018 | -0.001 | 0.038 |
| B1 | lpf_loudness_matched | 8 kHz | R2 (higher better) | 100 | -0.418 | -0.379 | 0.040 | 0.009 | 0.073 |
| B1 | lpf_loudness_matched | 6 kHz | M3 (higher better) | 100 | -0.796 | -0.662 | 0.133 | 0.093 | 0.175 |
| B1 | lpf_loudness_matched | 6 kHz | Audiobox CE (higher better) | 100 | 6.226 | 5.916 | -0.310 | -0.376 | -0.248 |
| B1 | lpf_loudness_matched | 6 kHz | Audiobox PQ (higher better) | 100 | 7.515 | 7.026 | -0.489 | -0.575 | -0.410 |
| B1 | lpf_loudness_matched | 6 kHz | AB z (higher better) | 100 | -0.019 | -0.540 | -0.521 | -0.606 | -0.436 |
| B1 | lpf_loudness_matched | 6 kHz | R1 (higher better) | 100 | 0.014 | -0.148 | -0.162 | -0.210 | -0.116 |
| B1 | lpf_loudness_matched | 6 kHz | R2 (higher better) | 100 | -0.418 | -0.661 | -0.242 | -0.337 | -0.150 |
| B1 | lpf_loudness_matched | 4 kHz | M3 (higher better) | 100 | -0.796 | -0.729 | 0.067 | 0.019 | 0.117 |
| B1 | lpf_loudness_matched | 4 kHz | Audiobox CE (higher better) | 100 | 6.226 | 5.940 | -0.286 | -0.382 | -0.191 |
| B1 | lpf_loudness_matched | 4 kHz | Audiobox PQ (higher better) | 100 | 7.515 | 6.814 | -0.702 | -0.835 | -0.582 |
| B1 | lpf_loudness_matched | 4 kHz | AB z (higher better) | 100 | -0.019 | -0.679 | -0.659 | -0.790 | -0.535 |
| B1 | lpf_loudness_matched | 4 kHz | R1 (higher better) | 100 | 0.014 | -0.267 | -0.281 | -0.355 | -0.209 |
| B1 | lpf_loudness_matched | 4 kHz | R2 (higher better) | 100 | -0.418 | -0.775 | -0.357 | -0.482 | -0.236 |
| B1 | lpf_raw | 4 kHz | M3 (higher better) | 100 | -0.796 | -0.724 | 0.072 | 0.024 | 0.123 |
| B1 | lpf_raw | 4 kHz | Audiobox CE (higher better) | 100 | 6.226 | 5.942 | -0.284 | -0.379 | -0.188 |
| B1 | lpf_raw | 4 kHz | Audiobox PQ (higher better) | 100 | 7.515 | 6.825 | -0.691 | -0.824 | -0.572 |
| B1 | lpf_raw | 4 kHz | AB z (higher better) | 100 | -0.019 | -0.669 | -0.650 | -0.780 | -0.528 |
| B1 | lpf_raw | 4 kHz | R1 (higher better) | 100 | 0.014 | -0.258 | -0.272 | -0.345 | -0.202 |
| B1 | lpf_raw | 4 kHz | R2 (higher better) | 100 | -0.418 | -0.767 | -0.349 | -0.470 | -0.229 |
| B1 | gaussian_noise | SNR 20 dB | M3 (higher better) | 100 | -0.796 | -1.550 | -0.754 | -0.828 | -0.677 |
| B1 | gaussian_noise | SNR 20 dB | Audiobox CE (higher better) | 100 | 6.226 | 5.794 | -0.432 | -0.557 | -0.302 |
| B1 | gaussian_noise | SNR 20 dB | Audiobox PQ (higher better) | 100 | 7.515 | 5.566 | -1.949 | -2.090 | -1.809 |
| B1 | gaussian_noise | SNR 20 dB | AB z (higher better) | 100 | -0.019 | -1.652 | -1.633 | -1.779 | -1.484 |
| B1 | gaussian_noise | SNR 20 dB | R1 (higher better) | 100 | 0.014 | -1.356 | -1.370 | -1.454 | -1.284 |
| B1 | gaussian_noise | SNR 20 dB | R2 (higher better) | 100 | -0.418 | -1.896 | -1.478 | -1.627 | -1.330 |
| B1 | gaussian_noise | SNR 10 dB | M3 (higher better) | 100 | -0.796 | -2.285 | -1.490 | -1.580 | -1.398 |
| B1 | gaussian_noise | SNR 10 dB | Audiobox CE (higher better) | 100 | 6.226 | 5.215 | -1.011 | -1.164 | -0.851 |
| B1 | gaussian_noise | SNR 10 dB | Audiobox PQ (higher better) | 100 | 7.515 | 4.976 | -2.540 | -2.679 | -2.396 |
| B1 | gaussian_noise | SNR 10 dB | AB z (higher better) | 100 | -0.019 | -2.393 | -2.373 | -2.532 | -2.207 |
| B1 | gaussian_noise | SNR 10 dB | R1 (higher better) | 100 | 0.014 | -2.266 | -2.280 | -2.391 | -2.168 |
| B1 | gaussian_noise | SNR 10 dB | R2 (higher better) | 100 | -0.418 | -2.725 | -2.306 | -2.452 | -2.154 |
| B1 | mp3 | 64 kbps | M3 (higher better) | 100 | -0.796 | -0.698 | 0.098 | 0.061 | 0.136 |
| B1 | mp3 | 64 kbps | Audiobox CE (higher better) | 100 | 6.226 | 6.173 | -0.053 | -0.116 | 0.009 |
| B1 | mp3 | 64 kbps | Audiobox PQ (higher better) | 100 | 7.515 | 7.518 | 0.002 | -0.031 | 0.040 |
| B1 | mp3 | 64 kbps | AB z (higher better) | 100 | -0.019 | -0.046 | -0.027 | -0.073 | 0.021 |
| B1 | mp3 | 64 kbps | R1 (higher better) | 100 | 0.014 | 0.073 | 0.058 | 0.019 | 0.098 |
| B1 | mp3 | 64 kbps | R2 (higher better) | 100 | -0.418 | -0.319 | 0.099 | 0.050 | 0.152 |
| B1 | mp3 | 32 kbps | M3 (higher better) | 100 | -0.796 | -1.424 | -0.628 | -0.718 | -0.537 |
| B1 | mp3 | 32 kbps | Audiobox CE (higher better) | 100 | 6.226 | 5.459 | -0.767 | -0.901 | -0.627 |
| B1 | mp3 | 32 kbps | Audiobox PQ (higher better) | 100 | 7.515 | 6.850 | -0.666 | -0.772 | -0.562 |
| B1 | mp3 | 32 kbps | AB z (higher better) | 100 | -0.019 | -0.916 | -0.897 | -1.023 | -0.768 |
| B1 | mp3 | 32 kbps | R1 (higher better) | 100 | 0.014 | -0.895 | -0.909 | -1.011 | -0.807 |
| B1 | mp3 | 32 kbps | R2 (higher better) | 100 | -0.418 | -1.381 | -0.963 | -1.101 | -0.827 |
| B2 | lpf_loudness_matched | 8 kHz | M3 (higher better) | 100 | -0.586 | -0.591 | -0.005 | -0.015 | 0.005 |
| B2 | lpf_loudness_matched | 8 kHz | Audiobox CE (higher better) | 100 | 5.954 | 5.942 | -0.012 | -0.018 | -0.006 |
| B2 | lpf_loudness_matched | 8 kHz | Audiobox PQ (higher better) | 100 | 6.761 | 6.749 | -0.012 | -0.016 | -0.007 |
| B2 | lpf_loudness_matched | 8 kHz | AB z (higher better) | 100 | -0.709 | -0.724 | -0.015 | -0.021 | -0.009 |
| B2 | lpf_loudness_matched | 8 kHz | R1 (higher better) | 100 | -0.177 | -0.188 | -0.011 | -0.019 | -0.003 |
| B2 | lpf_loudness_matched | 8 kHz | R2 (higher better) | 100 | -0.771 | -0.779 | -0.008 | -0.017 | 0.001 |
| B2 | lpf_loudness_matched | 6 kHz | M3 (higher better) | 100 | -0.586 | -0.558 | 0.029 | 0.010 | 0.049 |
| B2 | lpf_loudness_matched | 6 kHz | Audiobox CE (higher better) | 100 | 5.954 | 5.837 | -0.117 | -0.146 | -0.088 |
| B2 | lpf_loudness_matched | 6 kHz | Audiobox PQ (higher better) | 100 | 6.761 | 6.568 | -0.192 | -0.231 | -0.155 |
| B2 | lpf_loudness_matched | 6 kHz | AB z (higher better) | 100 | -0.709 | -0.910 | -0.202 | -0.244 | -0.162 |
| B2 | lpf_loudness_matched | 6 kHz | R1 (higher better) | 100 | -0.177 | -0.257 | -0.080 | -0.109 | -0.053 |
| B2 | lpf_loudness_matched | 6 kHz | R2 (higher better) | 100 | -0.771 | -0.940 | -0.170 | -0.208 | -0.134 |
| B2 | lpf_loudness_matched | 4 kHz | M3 (higher better) | 100 | -0.586 | -0.688 | -0.102 | -0.133 | -0.070 |
| B2 | lpf_loudness_matched | 4 kHz | Audiobox CE (higher better) | 100 | 5.954 | 5.877 | -0.077 | -0.114 | -0.038 |
| B2 | lpf_loudness_matched | 4 kHz | Audiobox PQ (higher better) | 100 | 6.761 | 6.477 | -0.283 | -0.343 | -0.226 |
| B2 | lpf_loudness_matched | 4 kHz | AB z (higher better) | 100 | -0.709 | -0.954 | -0.245 | -0.303 | -0.188 |
| B2 | lpf_loudness_matched | 4 kHz | R1 (higher better) | 100 | -0.177 | -0.374 | -0.198 | -0.237 | -0.157 |
| B2 | lpf_loudness_matched | 4 kHz | R2 (higher better) | 100 | -0.771 | -0.987 | -0.216 | -0.269 | -0.166 |
| B2 | lpf_raw | 4 kHz | M3 (higher better) | 100 | -0.586 | -0.688 | -0.102 | -0.133 | -0.070 |
| B2 | lpf_raw | 4 kHz | Audiobox CE (higher better) | 100 | 5.954 | 5.877 | -0.077 | -0.114 | -0.038 |
| B2 | lpf_raw | 4 kHz | Audiobox PQ (higher better) | 100 | 6.761 | 6.477 | -0.283 | -0.343 | -0.226 |
| B2 | lpf_raw | 4 kHz | AB z (higher better) | 100 | -0.709 | -0.954 | -0.245 | -0.303 | -0.188 |
| B2 | lpf_raw | 4 kHz | R1 (higher better) | 100 | -0.177 | -0.374 | -0.197 | -0.237 | -0.157 |
| B2 | lpf_raw | 4 kHz | R2 (higher better) | 100 | -0.771 | -0.987 | -0.216 | -0.269 | -0.166 |
| B2 | gaussian_noise | SNR 20 dB | M3 (higher better) | 100 | -0.586 | -1.619 | -1.033 | -1.115 | -0.952 |
| B2 | gaussian_noise | SNR 20 dB | Audiobox CE (higher better) | 100 | 5.954 | 5.355 | -0.599 | -0.711 | -0.488 |
| B2 | gaussian_noise | SNR 20 dB | Audiobox PQ (higher better) | 100 | 6.761 | 5.409 | -1.352 | -1.495 | -1.211 |
| B2 | gaussian_noise | SNR 20 dB | AB z (higher better) | 100 | -0.709 | -2.005 | -1.297 | -1.449 | -1.151 |
| B2 | gaussian_noise | SNR 20 dB | R1 (higher better) | 100 | -0.177 | -1.583 | -1.406 | -1.511 | -1.307 |
| B2 | gaussian_noise | SNR 20 dB | R2 (higher better) | 100 | -0.771 | -2.219 | -1.448 | -1.574 | -1.327 |
| B2 | gaussian_noise | SNR 10 dB | M3 (higher better) | 100 | -0.586 | -2.322 | -1.735 | -1.871 | -1.604 |
| B2 | gaussian_noise | SNR 10 dB | Audiobox CE (higher better) | 100 | 5.954 | 4.955 | -1.000 | -1.166 | -0.834 |
| B2 | gaussian_noise | SNR 10 dB | Audiobox PQ (higher better) | 100 | 6.761 | 5.017 | -1.743 | -1.909 | -1.579 |
| B2 | gaussian_noise | SNR 10 dB | AB z (higher better) | 100 | -0.709 | -2.505 | -1.796 | -1.993 | -1.600 |
| B2 | gaussian_noise | SNR 10 dB | R1 (higher better) | 100 | -0.177 | -2.349 | -2.172 | -2.346 | -2.004 |
| B2 | gaussian_noise | SNR 10 dB | R2 (higher better) | 100 | -0.771 | -2.854 | -2.083 | -2.254 | -1.912 |
| B2 | mp3 | 64 kbps | M3 (higher better) | 100 | -0.586 | -0.692 | -0.106 | -0.141 | -0.071 |
| B2 | mp3 | 64 kbps | Audiobox CE (higher better) | 100 | 5.954 | 5.988 | 0.033 | 0.012 | 0.059 |
| B2 | mp3 | 64 kbps | Audiobox PQ (higher better) | 100 | 6.761 | 6.798 | 0.037 | 0.015 | 0.063 |
| B2 | mp3 | 64 kbps | AB z (higher better) | 100 | -0.709 | -0.664 | 0.045 | 0.020 | 0.073 |
| B2 | mp3 | 64 kbps | R1 (higher better) | 100 | -0.177 | -0.232 | -0.055 | -0.084 | -0.025 |
| B2 | mp3 | 64 kbps | R2 (higher better) | 100 | -0.771 | -0.776 | -0.006 | -0.040 | 0.029 |
| B2 | mp3 | 32 kbps | M3 (higher better) | 100 | -0.586 | -1.164 | -0.578 | -0.657 | -0.501 |
| B2 | mp3 | 32 kbps | Audiobox CE (higher better) | 100 | 5.954 | 5.502 | -0.452 | -0.541 | -0.367 |
| B2 | mp3 | 32 kbps | Audiobox PQ (higher better) | 100 | 6.761 | 6.331 | -0.430 | -0.508 | -0.349 |
| B2 | mp3 | 32 kbps | AB z (higher better) | 100 | -0.709 | -1.264 | -0.555 | -0.651 | -0.459 |
| B2 | mp3 | 32 kbps | R1 (higher better) | 100 | -0.177 | -0.879 | -0.702 | -0.791 | -0.615 |
| B2 | mp3 | 32 kbps | R2 (higher better) | 100 | -0.771 | -1.402 | -0.631 | -0.722 | -0.540 |
| B2s43 | lpf_loudness_matched | 8 kHz | M3 (higher better) | 100 | 0.342 | 0.289 | -0.053 | -0.071 | -0.037 |
| B2s43 | lpf_loudness_matched | 8 kHz | Audiobox CE (higher better) | 100 | 6.846 | 6.840 | -0.006 | -0.010 | -0.002 |
| B2s43 | lpf_loudness_matched | 8 kHz | Audiobox PQ (higher better) | 100 | 7.423 | 7.417 | -0.007 | -0.012 | -0.001 |
| B2s43 | lpf_loudness_matched | 8 kHz | AB z (higher better) | 100 | 0.254 | 0.246 | -0.008 | -0.014 | -0.002 |
| B2s43 | lpf_loudness_matched | 8 kHz | R1 (higher better) | 100 | 0.986 | 0.943 | -0.043 | -0.057 | -0.030 |
| B2s43 | lpf_loudness_matched | 8 kHz | R2 (higher better) | 100 | 0.242 | 0.225 | -0.017 | -0.032 | -0.005 |
| B2s43 | lpf_loudness_matched | 6 kHz | M3 (higher better) | 100 | 0.342 | 0.361 | 0.019 | -0.009 | 0.045 |
| B2s43 | lpf_loudness_matched | 6 kHz | Audiobox CE (higher better) | 100 | 6.846 | 6.691 | -0.156 | -0.189 | -0.123 |
| B2s43 | lpf_loudness_matched | 6 kHz | Audiobox PQ (higher better) | 100 | 7.423 | 7.171 | -0.253 | -0.319 | -0.193 |
| B2s43 | lpf_loudness_matched | 6 kHz | AB z (higher better) | 100 | 0.254 | -0.012 | -0.266 | -0.329 | -0.208 |
| B2s43 | lpf_loudness_matched | 6 kHz | R1 (higher better) | 100 | 0.986 | 0.867 | -0.119 | -0.161 | -0.082 |
| B2s43 | lpf_loudness_matched | 6 kHz | R2 (higher better) | 100 | 0.242 | -0.019 | -0.260 | -0.326 | -0.200 |
| B2s43 | lpf_loudness_matched | 4 kHz | M3 (higher better) | 100 | 0.342 | 0.183 | -0.159 | -0.194 | -0.122 |
| B2s43 | lpf_loudness_matched | 4 kHz | Audiobox CE (higher better) | 100 | 6.846 | 6.650 | -0.196 | -0.244 | -0.151 |
| B2s43 | lpf_loudness_matched | 4 kHz | Audiobox PQ (higher better) | 100 | 7.423 | 7.076 | -0.347 | -0.424 | -0.271 |
| B2s43 | lpf_loudness_matched | 4 kHz | AB z (higher better) | 100 | 0.254 | -0.102 | -0.356 | -0.430 | -0.283 |
| B2s43 | lpf_loudness_matched | 4 kHz | R1 (higher better) | 100 | 0.986 | 0.691 | -0.295 | -0.342 | -0.248 |
| B2s43 | lpf_loudness_matched | 4 kHz | R2 (higher better) | 100 | 0.242 | -0.102 | -0.344 | -0.418 | -0.272 |
| B2s43 | lpf_raw | 4 kHz | M3 (higher better) | 100 | 0.342 | 0.184 | -0.159 | -0.194 | -0.121 |
| B2s43 | lpf_raw | 4 kHz | Audiobox CE (higher better) | 100 | 6.846 | 6.650 | -0.196 | -0.244 | -0.151 |
| B2s43 | lpf_raw | 4 kHz | Audiobox PQ (higher better) | 100 | 7.423 | 7.077 | -0.346 | -0.422 | -0.270 |
| B2s43 | lpf_raw | 4 kHz | AB z (higher better) | 100 | 0.254 | -0.101 | -0.356 | -0.429 | -0.282 |
| B2s43 | lpf_raw | 4 kHz | R1 (higher better) | 100 | 0.986 | 0.692 | -0.294 | -0.342 | -0.247 |
| B2s43 | lpf_raw | 4 kHz | R2 (higher better) | 100 | 0.242 | -0.101 | -0.343 | -0.417 | -0.272 |
| B2s43 | gaussian_noise | SNR 20 dB | M3 (higher better) | 100 | 0.342 | -0.861 | -1.203 | -1.302 | -1.110 |
| B2s43 | gaussian_noise | SNR 20 dB | Audiobox CE (higher better) | 100 | 6.846 | 5.927 | -0.920 | -1.018 | -0.821 |
| B2s43 | gaussian_noise | SNR 20 dB | Audiobox PQ (higher better) | 100 | 7.423 | 5.324 | -2.099 | -2.254 | -1.940 |
| B2s43 | gaussian_noise | SNR 20 dB | AB z (higher better) | 100 | 0.254 | -1.753 | -2.008 | -2.154 | -1.861 |
| B2s43 | gaussian_noise | SNR 20 dB | R1 (higher better) | 100 | 0.986 | -0.901 | -1.887 | -1.994 | -1.779 |
| B2s43 | gaussian_noise | SNR 20 dB | R2 (higher better) | 100 | 0.242 | -1.785 | -2.027 | -2.165 | -1.888 |
| B2s43 | gaussian_noise | SNR 10 dB | M3 (higher better) | 100 | 0.342 | -1.823 | -2.165 | -2.301 | -2.030 |
| B2s43 | gaussian_noise | SNR 10 dB | Audiobox CE (higher better) | 100 | 6.846 | 5.167 | -1.680 | -1.830 | -1.524 |
| B2s43 | gaussian_noise | SNR 10 dB | Audiobox PQ (higher better) | 100 | 7.423 | 4.705 | -2.718 | -2.881 | -2.541 |
| B2s43 | gaussian_noise | SNR 10 dB | AB z (higher better) | 100 | 0.254 | -2.613 | -2.867 | -3.052 | -2.671 |
| B2s43 | gaussian_noise | SNR 10 dB | R1 (higher better) | 100 | 0.986 | -2.037 | -3.023 | -3.179 | -2.858 |
| B2s43 | gaussian_noise | SNR 10 dB | R2 (higher better) | 100 | 0.242 | -2.690 | -2.932 | -3.102 | -2.751 |
| B2s43 | mp3 | 64 kbps | M3 (higher better) | 100 | 0.342 | 0.227 | -0.115 | -0.148 | -0.082 |
| B2s43 | mp3 | 64 kbps | Audiobox CE (higher better) | 100 | 6.846 | 6.743 | -0.104 | -0.142 | -0.069 |
| B2s43 | mp3 | 64 kbps | Audiobox PQ (higher better) | 100 | 7.423 | 7.444 | 0.021 | -0.006 | 0.048 |
| B2s43 | mp3 | 64 kbps | AB z (higher better) | 100 | 0.254 | 0.213 | -0.042 | -0.078 | -0.008 |
| B2s43 | mp3 | 64 kbps | R1 (higher better) | 100 | 0.986 | 0.881 | -0.105 | -0.140 | -0.072 |
| B2s43 | mp3 | 64 kbps | R2 (higher better) | 100 | 0.242 | 0.186 | -0.055 | -0.095 | -0.018 |
| B2s43 | mp3 | 32 kbps | M3 (higher better) | 100 | 0.342 | -0.485 | -0.827 | -0.913 | -0.743 |
| B2s43 | mp3 | 32 kbps | Audiobox CE (higher better) | 100 | 6.846 | 5.961 | -0.886 | -0.983 | -0.786 |
| B2s43 | mp3 | 32 kbps | Audiobox PQ (higher better) | 100 | 7.423 | 6.810 | -0.613 | -0.704 | -0.523 |
| B2s43 | mp3 | 32 kbps | AB z (higher better) | 100 | 0.254 | -0.670 | -0.924 | -1.016 | -0.832 |
| B2s43 | mp3 | 32 kbps | R1 (higher better) | 100 | 0.986 | -0.083 | -1.069 | -1.157 | -0.979 |
| B2s43 | mp3 | 32 kbps | R2 (higher better) | 100 | 0.242 | -0.732 | -0.974 | -1.075 | -0.876 |
| B2s44 | lpf_loudness_matched | 8 kHz | M3 (higher better) | 100 | 0.266 | 0.219 | -0.048 | -0.063 | -0.033 |
| B2s44 | lpf_loudness_matched | 8 kHz | Audiobox CE (higher better) | 100 | 7.108 | 7.103 | -0.005 | -0.008 | -0.001 |
| B2s44 | lpf_loudness_matched | 8 kHz | Audiobox PQ (higher better) | 100 | 7.731 | 7.722 | -0.009 | -0.012 | -0.005 |
| B2s44 | lpf_loudness_matched | 8 kHz | AB z (higher better) | 100 | 0.618 | 0.609 | -0.009 | -0.013 | -0.005 |
| B2s44 | lpf_loudness_matched | 8 kHz | R1 (higher better) | 100 | 1.112 | 1.073 | -0.039 | -0.051 | -0.028 |
| B2s44 | lpf_loudness_matched | 8 kHz | R2 (higher better) | 100 | 0.553 | 0.535 | -0.018 | -0.033 | -0.005 |
| B2s44 | lpf_loudness_matched | 6 kHz | M3 (higher better) | 100 | 0.266 | 0.273 | 0.007 | -0.017 | 0.031 |
| B2s44 | lpf_loudness_matched | 6 kHz | Audiobox CE (higher better) | 100 | 7.108 | 6.930 | -0.178 | -0.222 | -0.137 |
| B2s44 | lpf_loudness_matched | 6 kHz | Audiobox PQ (higher better) | 100 | 7.731 | 7.420 | -0.310 | -0.368 | -0.256 |
| B2s44 | lpf_loudness_matched | 6 kHz | AB z (higher better) | 100 | 0.618 | 0.298 | -0.320 | -0.379 | -0.263 |
| B2s44 | lpf_loudness_matched | 6 kHz | R1 (higher better) | 100 | 1.112 | 0.957 | -0.155 | -0.191 | -0.119 |
| B2s44 | lpf_loudness_matched | 6 kHz | R2 (higher better) | 100 | 0.553 | 0.274 | -0.279 | -0.330 | -0.230 |
| B2s44 | lpf_loudness_matched | 4 kHz | M3 (higher better) | 100 | 0.266 | 0.076 | -0.190 | -0.226 | -0.155 |
| B2s44 | lpf_loudness_matched | 4 kHz | Audiobox CE (higher better) | 100 | 7.108 | 6.875 | -0.233 | -0.284 | -0.181 |
| B2s44 | lpf_loudness_matched | 4 kHz | Audiobox PQ (higher better) | 100 | 7.731 | 7.170 | -0.561 | -0.665 | -0.462 |
| B2s44 | lpf_loudness_matched | 4 kHz | AB z (higher better) | 100 | 0.618 | 0.088 | -0.529 | -0.624 | -0.439 |
| B2s44 | lpf_loudness_matched | 4 kHz | R1 (higher better) | 100 | 1.112 | 0.708 | -0.404 | -0.458 | -0.352 |
| B2s44 | lpf_loudness_matched | 4 kHz | R2 (higher better) | 100 | 0.553 | 0.071 | -0.482 | -0.569 | -0.402 |
| B2s44 | lpf_raw | 4 kHz | M3 (higher better) | 100 | 0.266 | 0.076 | -0.190 | -0.226 | -0.155 |
| B2s44 | lpf_raw | 4 kHz | Audiobox CE (higher better) | 100 | 7.108 | 6.875 | -0.233 | -0.285 | -0.181 |
| B2s44 | lpf_raw | 4 kHz | Audiobox PQ (higher better) | 100 | 7.731 | 7.172 | -0.559 | -0.663 | -0.460 |
| B2s44 | lpf_raw | 4 kHz | AB z (higher better) | 100 | 0.618 | 0.090 | -0.528 | -0.623 | -0.438 |
| B2s44 | lpf_raw | 4 kHz | R1 (higher better) | 100 | 1.112 | 0.709 | -0.404 | -0.457 | -0.352 |
| B2s44 | lpf_raw | 4 kHz | R2 (higher better) | 100 | 0.553 | 0.072 | -0.481 | -0.568 | -0.401 |
| B2s44 | gaussian_noise | SNR 20 dB | M3 (higher better) | 100 | 0.266 | -0.787 | -1.053 | -1.141 | -0.966 |
| B2s44 | gaussian_noise | SNR 20 dB | Audiobox CE (higher better) | 100 | 7.108 | 6.499 | -0.609 | -0.692 | -0.526 |
| B2s44 | gaussian_noise | SNR 20 dB | Audiobox PQ (higher better) | 100 | 7.731 | 5.976 | -1.755 | -1.904 | -1.609 |
| B2s44 | gaussian_noise | SNR 20 dB | AB z (higher better) | 100 | 0.618 | -0.973 | -1.591 | -1.721 | -1.458 |
| B2s44 | gaussian_noise | SNR 20 dB | R1 (higher better) | 100 | 1.112 | -0.456 | -1.568 | -1.663 | -1.475 |
| B2s44 | gaussian_noise | SNR 20 dB | R2 (higher better) | 100 | 0.553 | -1.098 | -1.651 | -1.774 | -1.528 |
| B2s44 | gaussian_noise | SNR 10 dB | M3 (higher better) | 100 | 0.266 | -1.608 | -1.875 | -1.987 | -1.765 |
| B2s44 | gaussian_noise | SNR 10 dB | Audiobox CE (higher better) | 100 | 7.108 | 5.823 | -1.285 | -1.404 | -1.164 |
| B2s44 | gaussian_noise | SNR 10 dB | Audiobox PQ (higher better) | 100 | 7.731 | 5.190 | -2.541 | -2.684 | -2.391 |
| B2s44 | gaussian_noise | SNR 10 dB | AB z (higher better) | 100 | 0.618 | -1.906 | -2.524 | -2.678 | -2.367 |
| B2s44 | gaussian_noise | SNR 10 dB | R1 (higher better) | 100 | 1.112 | -1.526 | -2.638 | -2.760 | -2.517 |
| B2s44 | gaussian_noise | SNR 10 dB | R2 (higher better) | 100 | 0.553 | -2.070 | -2.623 | -2.758 | -2.481 |
| B2s44 | mp3 | 64 kbps | M3 (higher better) | 100 | 0.266 | 0.260 | -0.006 | -0.041 | 0.027 |
| B2s44 | mp3 | 64 kbps | Audiobox CE (higher better) | 100 | 7.108 | 7.011 | -0.097 | -0.133 | -0.067 |
| B2s44 | mp3 | 64 kbps | Audiobox PQ (higher better) | 100 | 7.731 | 7.711 | -0.020 | -0.045 | 0.004 |
| B2s44 | mp3 | 64 kbps | AB z (higher better) | 100 | 0.618 | 0.550 | -0.067 | -0.099 | -0.039 |
| B2s44 | mp3 | 64 kbps | R1 (higher better) | 100 | 1.112 | 1.074 | -0.038 | -0.070 | -0.008 |
| B2s44 | mp3 | 64 kbps | R2 (higher better) | 100 | 0.553 | 0.484 | -0.068 | -0.099 | -0.038 |
| B2s44 | mp3 | 32 kbps | M3 (higher better) | 100 | 0.266 | -0.642 | -0.909 | -0.992 | -0.827 |
| B2s44 | mp3 | 32 kbps | Audiobox CE (higher better) | 100 | 7.108 | 6.342 | -0.766 | -0.859 | -0.676 |
| B2s44 | mp3 | 32 kbps | Audiobox PQ (higher better) | 100 | 7.731 | 6.991 | -0.740 | -0.835 | -0.645 |
| B2s44 | mp3 | 32 kbps | AB z (higher better) | 100 | 0.618 | -0.332 | -0.950 | -1.050 | -0.850 |
| B2s44 | mp3 | 32 kbps | R1 (higher better) | 100 | 1.112 | -0.030 | -1.142 | -1.233 | -1.049 |
| B2s44 | mp3 | 32 kbps | R2 (higher better) | 100 | 0.553 | -0.504 | -1.057 | -1.164 | -0.945 |
| B3 | lpf_loudness_matched | 8 kHz | M3 (higher better) | 100 | -0.632 | -0.620 | 0.012 | -0.010 | 0.032 |
| B3 | lpf_loudness_matched | 8 kHz | Audiobox CE (higher better) | 100 | 6.483 | 6.476 | -0.007 | -0.013 | -0.001 |
| B3 | lpf_loudness_matched | 8 kHz | Audiobox PQ (higher better) | 100 | 7.620 | 7.610 | -0.010 | -0.015 | -0.006 |
| B3 | lpf_loudness_matched | 8 kHz | AB z (higher better) | 100 | 0.197 | 0.186 | -0.011 | -0.017 | -0.005 |
| B3 | lpf_loudness_matched | 8 kHz | R1 (higher better) | 100 | 0.242 | 0.245 | 0.003 | -0.013 | 0.019 |
| B3 | lpf_loudness_matched | 8 kHz | R2 (higher better) | 100 | -0.149 | -0.143 | 0.006 | -0.021 | 0.032 |
| B3 | lpf_loudness_matched | 6 kHz | M3 (higher better) | 100 | -0.632 | -0.518 | 0.114 | 0.077 | 0.151 |
| B3 | lpf_loudness_matched | 6 kHz | Audiobox CE (higher better) | 100 | 6.483 | 6.183 | -0.300 | -0.359 | -0.247 |
| B3 | lpf_loudness_matched | 6 kHz | Audiobox PQ (higher better) | 100 | 7.620 | 7.183 | -0.438 | -0.514 | -0.368 |
| B3 | lpf_loudness_matched | 6 kHz | AB z (higher better) | 100 | 0.197 | -0.281 | -0.478 | -0.557 | -0.405 |
| B3 | lpf_loudness_matched | 6 kHz | R1 (higher better) | 100 | 0.242 | 0.087 | -0.155 | -0.201 | -0.111 |
| B3 | lpf_loudness_matched | 6 kHz | R2 (higher better) | 100 | -0.149 | -0.376 | -0.228 | -0.320 | -0.137 |
| B3 | lpf_loudness_matched | 4 kHz | M3 (higher better) | 100 | -0.632 | -0.610 | 0.022 | -0.020 | 0.069 |
| B3 | lpf_loudness_matched | 4 kHz | Audiobox CE (higher better) | 100 | 6.483 | 6.152 | -0.331 | -0.407 | -0.257 |
| B3 | lpf_loudness_matched | 4 kHz | Audiobox PQ (higher better) | 100 | 7.620 | 6.961 | -0.659 | -0.775 | -0.552 |
| B3 | lpf_loudness_matched | 4 kHz | AB z (higher better) | 100 | 0.197 | -0.456 | -0.653 | -0.766 | -0.546 |
| B3 | lpf_loudness_matched | 4 kHz | R1 (higher better) | 100 | 0.242 | -0.068 | -0.310 | -0.377 | -0.247 |
| B3 | lpf_loudness_matched | 4 kHz | R2 (higher better) | 100 | -0.149 | -0.534 | -0.385 | -0.505 | -0.272 |
| B3 | lpf_raw | 4 kHz | M3 (higher better) | 100 | -0.632 | -0.608 | 0.024 | -0.019 | 0.071 |
| B3 | lpf_raw | 4 kHz | Audiobox CE (higher better) | 100 | 6.483 | 6.154 | -0.329 | -0.404 | -0.257 |
| B3 | lpf_raw | 4 kHz | Audiobox PQ (higher better) | 100 | 7.620 | 6.973 | -0.647 | -0.762 | -0.542 |
| B3 | lpf_raw | 4 kHz | AB z (higher better) | 100 | 0.197 | -0.447 | -0.644 | -0.754 | -0.539 |
| B3 | lpf_raw | 4 kHz | R1 (higher better) | 100 | 0.242 | -0.062 | -0.304 | -0.370 | -0.242 |
| B3 | lpf_raw | 4 kHz | R2 (higher better) | 100 | -0.149 | -0.525 | -0.376 | -0.495 | -0.263 |
| B3 | gaussian_noise | SNR 20 dB | M3 (higher better) | 100 | -0.632 | -1.435 | -0.803 | -0.875 | -0.732 |
| B3 | gaussian_noise | SNR 20 dB | Audiobox CE (higher better) | 100 | 6.483 | 5.850 | -0.633 | -0.750 | -0.512 |
| B3 | gaussian_noise | SNR 20 dB | Audiobox PQ (higher better) | 100 | 7.620 | 5.479 | -2.141 | -2.284 | -1.996 |
| B3 | gaussian_noise | SNR 20 dB | AB z (higher better) | 100 | 0.197 | -1.684 | -1.881 | -2.025 | -1.734 |
| B3 | gaussian_noise | SNR 20 dB | R1 (higher better) | 100 | 0.242 | -1.287 | -1.530 | -1.616 | -1.440 |
| B3 | gaussian_noise | SNR 20 dB | R2 (higher better) | 100 | -0.149 | -1.855 | -1.706 | -1.842 | -1.564 |
| B3 | gaussian_noise | SNR 10 dB | M3 (higher better) | 100 | -0.632 | -2.223 | -1.591 | -1.674 | -1.507 |
| B3 | gaussian_noise | SNR 10 dB | Audiobox CE (higher better) | 100 | 6.483 | 5.205 | -1.278 | -1.439 | -1.112 |
| B3 | gaussian_noise | SNR 10 dB | Audiobox PQ (higher better) | 100 | 7.620 | 4.926 | -2.695 | -2.830 | -2.548 |
| B3 | gaussian_noise | SNR 10 dB | AB z (higher better) | 100 | 0.197 | -2.434 | -2.630 | -2.790 | -2.462 |
| B3 | gaussian_noise | SNR 10 dB | R1 (higher better) | 100 | 0.242 | -2.241 | -2.483 | -2.588 | -2.375 |
| B3 | gaussian_noise | SNR 10 dB | R2 (higher better) | 100 | -0.149 | -2.731 | -2.582 | -2.725 | -2.434 |
| B3 | mp3 | 64 kbps | M3 (higher better) | 100 | -0.632 | -0.582 | 0.050 | 0.008 | 0.092 |
| B3 | mp3 | 64 kbps | Audiobox CE (higher better) | 100 | 6.483 | 6.377 | -0.106 | -0.174 | -0.043 |
| B3 | mp3 | 64 kbps | Audiobox PQ (higher better) | 100 | 7.620 | 7.606 | -0.015 | -0.044 | 0.016 |
| B3 | mp3 | 64 kbps | AB z (higher better) | 100 | 0.197 | 0.128 | -0.068 | -0.117 | -0.019 |
| B3 | mp3 | 64 kbps | R1 (higher better) | 100 | 0.242 | 0.245 | 0.003 | -0.038 | 0.044 |
| B3 | mp3 | 64 kbps | R2 (higher better) | 100 | -0.149 | -0.135 | 0.013 | -0.040 | 0.067 |
| B3 | mp3 | 32 kbps | M3 (higher better) | 100 | -0.632 | -1.293 | -0.661 | -0.750 | -0.572 |
| B3 | mp3 | 32 kbps | Audiobox CE (higher better) | 100 | 6.483 | 5.672 | -0.811 | -0.933 | -0.681 |
| B3 | mp3 | 32 kbps | Audiobox PQ (higher better) | 100 | 7.620 | 6.916 | -0.705 | -0.815 | -0.601 |
| B3 | mp3 | 32 kbps | AB z (higher better) | 100 | 0.197 | -0.752 | -0.949 | -1.072 | -0.830 |
| B3 | mp3 | 32 kbps | R1 (higher better) | 100 | 0.242 | -0.718 | -0.960 | -1.063 | -0.853 |
| B3 | mp3 | 32 kbps | R2 (higher better) | 100 | -0.149 | -1.183 | -1.034 | -1.172 | -0.899 |
