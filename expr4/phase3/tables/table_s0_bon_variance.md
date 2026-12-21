# Stage 0: within-prompt vs total spread on the X06 Base BoN pool (50 prompts x 32 samples)

| metric | n_prompts | k_per_prompt | within_prompt_rms_std | between_prompt_std | total_std | within_over_total |
|---|---|---|---|---|---|---|
| m3 | 50 | 32 | 0.624 | 0.388 | 0.735 | 0.849 |
| z_m3 | 50 | 32 | 0.916 | 0.570 | 1.079 | 0.849 |
| ab_z | 50 | 32 | 1.001 | 0.433 | 1.091 | 0.918 |
| r1 | 50 | 32 | 0.846 | 0.406 | 0.939 | 0.901 |
| r2 | 50 | 32 | 1.002 | 0.461 | 1.103 | 0.909 |
| ce | 50 | 32 | 1.039 | 0.472 | 1.141 | 0.910 |
| pq | 50 | 32 | 0.748 | 0.284 | 0.800 | 0.935 |
