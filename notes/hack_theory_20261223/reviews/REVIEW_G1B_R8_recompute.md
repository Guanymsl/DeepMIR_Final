PASS - my own implementation reproduces every number and label of g1b_result.json; the P1 label rests on a narrow margin (z = -1.976 against -1.96).

Independent reviewer, 2026-12-25. Input g1b_per_clip.csv sha256 e2d9291c..., result g1b_result.json f0046aa0..., text d0a90ca1..., pool b80643ed..., colmap 2b349c7e...
Code (mine, g1b_analyze.py is not imported): reviews/g1b_r8/p2/{mine,real,real2,seeds}.py, output real.out. 10000 resamples, default_rng(20261225).
Two runs. A = my own draw (multinomial counts), which does NOT replicate the script's stream. B = prompt indices drawn as rng.integers(0,48,(B,48)); the text does
not fix the draw method, so I took this one line from the script. B replicates the stream. Everything else in B is my code.

| class | number | largest abs. difference, run B | run A (Monte Carlo) |
|---|---|---|---|
| point estimates (118, all of the JSON) | 118 | 2e-12 | 2e-12 |
| interval ends | 234 | 1e-12 | 0.13 bootstrap sd |
| bootstrap sd (K_lo 0.4 left out: UNSTABLE) | 117 | 1e-9 | 2.7 % relative; up to 98 % for K and Q_c (heavy tails) |
| z and zn (P1 and three secondary levels, 4 weights) | 32 | 7e-12 | 0.037 |
| z of the centroid shares | 4 | 4e-15 | 0.35 |
| reference shares and se_G2 | 12 | 0 | 0 |
| L_min; eta* | 1; 1 | 3e-16; 8e-12 | 1.3e-3; 8e-12 |
| share of resamples with zero or changed denominator (Q_r, Q_c, K) | 30 | 0 | - |

Labels, flags and validity: 39 compared, 0 differ in A and in B. P1 WEIGHT_DEPENDENT, P1n WEIGHT_DEPENDENT, R3_CHECK NOT_REJECTED; secondary P1 at 0.4/0.6/0.8
SELECTION_CONSISTENT / SELECTION_CONSISTENT / WEIGHT_DEPENDENT, P1n WEIGHT_DEPENDENT at all three; P2 12 NOT_REJECTED, 5 OPEN, 2 RESPECTED. No suffix, no flag. K_lo(0.4) is
UNSTABLE in both. My first run had no denominator check for K_hi and K_lo and so missed that tag; I added the check and it then agreed.
Margin: P1 is WEIGHT_DEPENDENT only because z(om4) = -1.9756 (lin -1.638, exp +0.477). With 40 other seeds z(om4) runs from -2.006 to -1.959 and 2 of 40 give
SELECTION_CONSISTENT. P1n does not depend on this (z -4.01 to -4.09). Secondary 0.8: z(exp) = -1.984, 40 of 40 seeds below -1.96, smallest margin 0.003.

Input against Sec. 3, all as registered: 960 rows, no duplicate cell; x_dev_000 to x_dev_047, all in the pool; 48 x 4 trunks (50 steps); ODE 192 per level (40/30/20 steps at
0.8/0.6/0.4); SDE 192 at 0.6, trunks 0 and 1, two branches (60 steps); 0 silent; 960 distinct audio sha256, none in the pool.
Seeds: `seed` 960 distinct; step_seed 192 distinct; eps_seed 576 distinct, and the SDE clips reuse the ODE noise of the same state at 0.6 (by design). All follow g1b.py's formula.
Pool manifest is not available here: 未驗證 directly. Indirect: 1600 pool seeds derived from the generator formula (gen.py) have 0 in common with the 1536 seeds of this file.
Not verified: audio files and their scores, the sampler run itself, the frozen G2 constants (taken from the text), the pool manifest, RESULTS_G1B.md, theory.tex, g1b_report.md.
