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
