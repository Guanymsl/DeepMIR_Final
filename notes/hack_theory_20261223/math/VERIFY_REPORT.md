FAIL: 5 statement groups are numerically false or not as stated (A2 remark; Section 7 variance floor; Section 7 one-mode exclusion; Section 7 omitted gate; one printed digit). Every theorem, lemma, proposition and corollary that was tested passes.

Target: `theory.tex` revision 3. Script `verify_math.py`, output `verify_math_out.txt` (full run, 131 checks: 125 PASS, 6 FAIL; 265 s, 4 single-threaded processes, exit code 1).
Tests are derived from the statements, on toy models. Errors are absolute unless marked "rel". For inequality checks the error is the largest violation. MC = Monte Carlo, FD = finite differences, se = standard error.

## Table, part 1 (V1-V14)

| id | statement | toy model | method | max error | tolerance | verdict |
|---|---|---|---|---|---|---|
| V1 | Thm 2.1 selection identity, KL derivative | discrete laws | exact sums, 4th-order FD | 3.4e-13 | 1e-8 | PASS |
| V2a,c,d | Prop 2.2(a,b) | 11 weights, affine and non-affine m | exact sums | 3.6e-15 | 1e-9 | PASS |
| V2b | Prop 2.2 best-of-8 | sampled | MC, 4 se | 2.3e-3 | 5.6e-3 | PASS |
| V3a-c | Thm 2.5, incl. (iii) projection | 200 non-linear softmax families | FD, weighted least squares | 1.0e-7 | 1e-5 | PASS |
| V3d-f | Cor 2.6 bounds, equality cases, non-representable feature | same | violation / FD | 5.9e-14 | 1e-8 | PASS |
| V4a-c | Lem 3.1(i-iii) | 1-D and 2-D mixtures | quadrature, FD | 2.3e-12 | 1e-7 | PASS |
| V4d-g | Prop 3.2, both velocity forms, first order | same, linear and bounded rewards | tilted mixture / grid | 3.6e-7 | 1e-5 | PASS |
| V5a | Prop 3.4(a) NFT gradient | 50 random draws | autodiff | 3.4e-16 | 1e-12 | PASS |
| V5b-d | Prop 3.4(b), a_t, 7.0 ratio | Gaussian only, n=2048 | MC, quadrature | 6.6e-4 (b), .035 (ratio 6.965) | .005, .05 | PASS |
| V5e | Rem 3.5 one-round minimiser | n=2048 | numerical minimisation | 1.4e-5 | .01 | PASS |
| V6a,c | Thm 4.1 discrete c_j; continuous kappa | 2-D mixture; 1-D mixture | FD vs quadrature, RK4 | 8.2e-8 | 1e-5, 2e-5 | PASS |
| V6b | Thm 4.1 defect is second order | same | step halving | 4.8e-3 | .02 | PASS |
| V6d | Rem 4.4 bilinear form | 1-D mixture | quadrature | 5.4e-5 | 1e-3 | PASS |
| V6e | Thm 4.1: with C^1 only the remainder is not O(g^2) | abs(y)^1.5 | direct | shown | - | PASS |
| **V6f** | A2 remark: bounded grad v for all non-degenerate mixtures | 2-D, unequal covariances | direct | growth 9.4e3 | 2 | **FAIL** |
| V7a-i | Thm 4.5, Thm 4.6 for ODE and posterior completion, finite eta and derivatives | 2 mixtures x 2 rewards x 2 features x 2 levels | RK4 flow, quadrature, FD | 1.6e-7 (PDE form 1.7e-5) | 1e-5 (1e-4) | PASS |
| V7j | reverse SDE samples the posterior | 1-D mixture | Euler-Maruyama, 600 steps | 6.9e-3 | .02 | PASS |
| V8a-c | Cor 4.8(i,ii) | 12 random 1-D mixtures x 7 rewards | quadrature | 0 (limits 4e-5) | 1e-6 (.002) | PASS |
| V8d-f | Cor 4.8(iii,iv) in 1-D, (iii) also in 2-D | plus 25 2-D mixtures | quadrature | 0 | 1e-6, 1e-4 | PASS |
| V8g | Cor 4.8(iv) lower bound fails outside its conditions | d=1, non-monotone r; d=2 | fine grid and MC | gaps -.017, -.009 | < -4 se | PASS (condition needed) |
| V9 | Lem 4.9, and failure without comonotonicity | 3000 random pairs | exact sums | 0 | 1e-12 | PASS |
| V10a-c | Thm 4.10(a), attainment in (c) | 20000 random kernels; bounded reward | closed form | 1.1e-14 | 1e-6 | PASS |
| V10d | Thm 4.10 last sentence | r=tanh(3(x+1)) | quadrature | excess > .05 | - | PASS |
| V11a-f | Thm 4.13(a,b): field, mean shift at eta=40, covariance, additivity | 6 modes, 7 profiles | RK4; 50-step Euler | 1.2e-9 | 1e-6 | PASS |
| V11g-l | Thm 4.13(c-f) | same | quadrature, MC | 8.5e-9 | 1e-6 | PASS |
| V11m-o | Thm 4.13(g) monotone mobility, threshold s^2=8 | s^2 up to 50 | root finding | 1.3e-11 | 1e-5 | PASS |
| V12a-d | Thm 5.1, Cor 5.2 | random densities | all 4096 gates, LP | 3.6e-15 | 1e-7 | PASS |
| V13a-d | Prop 6.1, Rem 6.2 | non-Gaussian 2-D; Gaussian; kernel | FD, closed form | 1.7e-6 | 1e-4 | PASS |
| V14a,c,i | Sec 7 mean shares, additivity | `g2_result.json` | recomputed | .0049 | .0051, .01 | PASS |
| **V14b** | Sec 7 slope table | same | recomputed | .0054 | .0051 (rounding) | **FAIL** (one digit) |
| V14d-f,h | Sec 7 LP for the control, one-mode values | same | LP (HiGHS) | .0033 | .02 | PASS |
| **V14g** | the same LP, NFT weight, without a variance floor | same | LP | .61 | .02 | **FAIL** |

## Table, part 2 (V15-V22)

| id | statement | toy model | method | max error | tolerance | verdict |
|---|---|---|---|---|---|---|
| V15a,b | Prop 2.2(c) ratio formula, k>=0, bounds | 9 non-decreasing omega incl. omega_G | midpoint rule | 3.2e-9 | 1e-6 | PASS |
| V15c | Prop 2.2(c) needs monotone omega | U-shaped omega | same | ratio 2.007 > sup 1.806 | - | PASS |
| V16 | Rem 2.3 O(eta) coefficient | 3 pairs | Richardson FD | 1.0e-7 | 2e-6 | PASS |
| V17a-c | Lem 3.3 closed form, bound sqrt(G-1), monotone | G=2..26 | direct | 8.7e-13 | 1e-7, 1e-12, 1e-9 | PASS |
| V17d,e | Lem 3.3 Var <= 1, large-G limit | gamma rewards | MC | Var .6353 +- .0009; .001 | 4 se; .02 | PASS |
| V17f | Rem 3.5 values 5e3 and 1.8 | s=1 | closed form | .008 (5423; 1.808) | .05 | PASS |
| V18a,b | Prop 4.2(i,ii) | 2-D mixture | mixed FD Hessian | .0049 | .01 | PASS |
| V18c,d | C^2 remainder; Prop 4.2(iii) H=0 | same; Gaussian | direct | 3.3e-16 (d) | 1e-12 | PASS |
| V19a,b,g | noising SDE, transition; other diffusion coefficients miss the posterior | 1-D mixture, Gaussian | simulation, quadrature | KS .0020 | .008 | PASS |
| V19c,d | Prop 4.3, factor 2 | 1-D mixture | FD; simulation | 1.3e-5; 2.2e-4 | 2e-4; .0031 (4 se + 1%) | PASS |
| V19e,f | Thm 4.5(b) stochastic density, sign | two features | FD | 2.3e-10 | 1e-5 | PASS |
| V20a-e | Thm 4.10(b) limit, small-K gain, optimality; ratio at finite K | bounded reward | tilted quadrature, 1200 rival kernels | 4.5e-9 (a), no rival wins | 1e-3 | PASS |
| V20f | Thm 4.10(c), K=.01 to 5 | Gaussian-linear | quadrature | 3.7e-9 | 1e-6 | PASS |
| V21a | Cor 4.12 projection property | 1-D mixture, equally large orthogonal part | quadrature, FD | 6.0e-11 | 1e-5 | PASS |
| V21b | Cor 4.12 reference omega_G(r): t/a_t | 4 cases, G=4 | same | 3.6e-5 rel | 1e-4 | PASS |
| V21c-e | Cor 4.12 reference r: (t/a_t)q(t); q constant in the two stated cases, varies otherwise | same | same | 3.9e-10; 2.5e-8 | 1e-4; 1e-3 | PASS |
| V21f | Cor 4.12 interval form | same | Simpson | 5.6e-8 | 1e-5 | PASS |
| V22a | Thm 4.13(d) derivative form | 20 random 5-D Gaussians | FD | 3.4e-10 | 1e-8 | PASS |
| V22b-e,m | Sec 7 R^2 tables, intersections, disjointness, control-only prediction | `g2_result.json`, variances in [e^-8,e^12] | LP | .0049 | .02 | PASS |
| **V22f** | the intersections without a variance floor | same, floor 1e-8 | LP | .75 | .02 | **FAIL** |
| **V22l** | spectra "consistent with the gate intervals" | same, high06 included | interval arithmetic | gap .051 | 0 | **FAIL** |
| **V22n** | the prediction "excludes the one-mode values" | same, floor 1e-8 | LP | .285 | 0 | **FAIL** |
| V22g-k | Sec 7 dose fractions, second-order coefficients, relative slopes, one-mode shares | same | recomputed | .0047 | .01 | PASS |

## Discrepancies

1. **A2 remark is false as written (V6f).** Mixtures with unequal covariances have an unbounded velocity Jacobian. Counterexample: d=2, covariances diag(1,3) and diag(3,1); on the diagonal |grad v| = 2.68, 252, 2.5e4 at |x| = 5, 50, 500. With equal component covariances it stays at 1.31. Fix: say "with a common component covariance".
2. **Section 7, NFT-weight table (V14g, V22f).** The lower ends come from an unstated variance floor e^-8, not from the data. Control at background 1, R^2(.6) lower end: .738/.696/.661/.608/.249/.047 for floors 1e-2/1e-3/e^-8/1e-4/1e-6/1e-8. Intersection at background 1 with floor 1e-8: lower ends .05/.05/.03 instead of .75/.66/.34. Upper ends move by at most .005, and the control's uniform-tilt row is stable. With floor .01 the three-checkpoint intersections are empty at t=.4 and .6 for all three backgrounds, so the claimed agreement also depends on the floor.
3. **Section 7, blind prediction (V22n).** "It excludes the one-mode values" and "a reward that is decided late" hold only with that floor. With floor 1e-8 the union is [.03,.99]/[.03,.94]/[.02,.77]. This matters before the prediction is frozen: state the floor or drop the lower ends.
4. **Section 7, high06 omitted (V22l).** The table uses low04, low06, low08 only, without saying so. With high06 added both weak seeds are infeasible under any additive first-order model: gaps .051 (seed 43) and .034 (seed 44). The control stays feasible (background 1: .75-.97/.67-.87/.37-.62).
5. **Section 7, one digit (V14b).** Slope of seed 44 on (.8,1] is 1.1246, so 1.12, not 1.13. Cosmetic.
6. **Wording, Rem 2.3 (no check fails).** The correction can vanish for a non-affine m: r ~ N(0,1), m = tanh(3r) gives 0 by symmetry, so a zero correction does not imply an affine m.
7. **Lem 3.3, implicit condition.** With tied rewards all G values can coincide and A_i = 0/0 when eps_A = 0; it needs s_G > 0.

Design note for the audit (Cor 4.12): with 50 states x 6 draws, the sd of eta_eff/eta is .29/.21/.12/.15 at t=.3/.5/.7/.85 in 1-D. In d=64 at t=.6 it is .09, .11, .22, .70 when the adapter has a component orthogonal to the tilt of 0, 1, 3, 10 times its size.

## Not verified (未驗證)

- Prop 3.4(b) beyond a Gaussian law, and the size of the error from (H2): the text calls it uncontrolled. Prop 3.4(c) as a description of training.
- Uniqueness in Thm 4.13(e): only that the kernel's Fourier transform is non-zero on a grid.
- Cor 4.8(iv) for d > 1 with linear r: no violation in 30 random mixtures, which is not evidence of a theorem.
- Section 7 bootstrap intervals (`g2_bins_boot.py`), and all table rows not derived from `g2_result.json`: C1, C5, C6, P9, the 33 arms, pool slopes, FAD.
- Assumption A1 for the real model; novelty and citations; the appendix's T1-T13 mapping. V23 (branch-audit discretisation) was dropped by instruction.

Independence: the script does not import `g2_attribution.py`. I read that file after writing V14, to explain a mismatch in the LP bounds; the floor e^-8 comes from there. The V14e and V22b-e,m passes therefore reproduce the author's grid and are not independent of it.

## Addendum: V24-V29, statements behind `G1B_PREREG.md` v2.0

FAIL: R1-R3, the estimator limits and all quoted bounds hold; one sentence in Section 6 is false in general, one in Section 4 lacks a condition, one rounded digit differs, one omission is unstated, and the TIGHT tag is almost unreachable at the registered sample size.
Target: `G1B_PREREG.md` sha256 d42b33e4... (19:28); at the end the file was f18cbec0... (19:37). Its Sections 2, 4, 5, 6 and 8 are unchanged; Section 9 item 5 and the appendix are new. Full run: TOTAL 171 checks, 159 PASS, 12 FAIL ['V6f', 'V14b', 'V14g', 'V22n', 'V22f', 'V22l', 'V25d', 'V26g', 'V26l', 'V27c', 'V27g', 'V29h']; 542 s. V23 is replaced by V27.

| id | statement | method | max error | tolerance | verdict |
|---|---|---|---|---|---|
| V24a | R1, ODE regeneration (36 cases) | gated ODE integrated by RK4; joint quadrature | 6.2e-6 rel (5e-7 abs) | 1e-5 | PASS |
| V24b | R1, posterior completion | same | 2.7e-11 rel | 1e-5 | PASS |
| V24c | R1 needs E[w] finite | direct | shown | - | condition needed |
| V25a,b | abs(Q_r) <= R_r; R^2_r <= Q_r for monotone r | 25 mixtures x 3 levels | 0 | 1e-6 | PASS |
| V25c | ratio within [inf m', sup m'] | 5 monotone selections | 0 | 1e-4 | PASS |
| **V25d** | Sec 6: "any first-order re-weighting" has share at most Q_r(lin) | top-fraction selections | .398 | 1e-3 | **FAIL** |
| V26a-f | limits of R2_br, R2_tr, R2_ex, R2_cov, D (B=2, 3) | MC, 5e5 cells | .0031; D .0052 | .008; .022 (4 se) | PASS |
| **V26g** | Sec 4: gamma=1 is enough for R2_ex | closed form | .0038 | 1e-3 | **FAIL** |
| V26h-k | O(1/n) correction, n=32: lin, exp, VR, om4 | MC | 2e-4, 2.7e-3, 2.2e-3, 2e-4 | 1.1e-3, 4.9e-3, .010, 4.0e-3 | PASS |
| **V26l** | TIGHT reachable with probability 1/2 at Q = .9614 (my criterion) | simulated design | probability .045 | .5 | **FAIL** |
| V27a,d,e | self-check; sign of the R2_tr bias; recursion against 4e5 paths | value recursion, no MC | 4e-16; 0; .0017 | 1e-6; 0; .0043 | PASS |
| V27b | R2_tr bias, 3 mixtures, 100 steps | same | .0003 | .01 | PASS |
| **V27c** | R2_br, R2_ex bias at most .01 (my criterion, not in the text) | same | .0101 (br), .0068 (ex) | .01 | **FAIL**, marginal |
| V27f,h,i,j | Sec 8 variance ratios, R2_tr bias, S3 targets, 6e-4 | Gaussian recursion | 8e-4; 7e-4; 1.5e-4; 1.9e-5 | 1e-3; .01; 5.1e-4; 5e-5 | PASS |
| **V27g** | Sec 8 coefficient ranges | same | .0073 | .006 | **FAIL** (one digit) |
| V28a-c | R3: increasing iff lam <= 8; association | derivative; 4000 densities | 2e-16; 0; 3e-15 | 1e-8; 0; 1e-12 | PASS |
| V29a-g | floors, quoted bounds, tilt bounds, Sec 5 table | own LP, 1201 variances | 5e-5 | 1e-4 to 3e-3 | PASS |
| **V29h** | quoted upper ends with high06 as a constraint too | own LP | .0115 | 3e-3 | **FAIL** (omission) |

Branch sampler on mixtures, 100 steps (three laws): gamma 1.003-1.007 / 1.012-1.015 / 1.003-1.015 at t0 = .8/.6/.4, beta <= 3.2e-4. A noisy last step changes gamma by at most .0004 here (component variances >= .01). With 50 steps gamma reaches 1.031 and the R2_br bias -.021.

### Discrepancies

1. **Sec 6, P1 (V25d).** "than any first-order re-weighting by the reward" is false when m(r) is not affine. Counterexample at t=.6, r = tanh x, two components (weights .545/.455, means -1.515/-1.097, variances .625/.738): the uniform tilt has share .427, a top-fraction selection .825. In the milder law GMG the range is .53-.62 against .538. Say "than the uniform reward tilt", and claim more only with OMEGA_ROBUST, and then only for lin, exp and om4.
2. **Sec 6, TIGHT (V26l).** With 96 trunks and VR = 1 the sd of Q at .961 is .029, so 1.96 sd alone exceeds .05. If Q equals the G2 value, P(TIGHT) = .045. Power for ADAPTER_ABOVE: .31, .47, .76 at true Q = .90, .87, .80. A LOOSE result is the expected one even if BASE is exactly true. This assumes Gaussian-linear, homoscedastic rewards.
3. **Sec 4 (V26g).** R2_ex tends to 1-(1-R^2)(1+beta+2gamma)/3 for B=2, so it needs beta=0 as well as gamma=1. R2_br needs only gamma=1. The size here is small (beta <= 3.2e-4 in V27).
4. **Sec 5 (V29h).** "Control gates as constraints" means the three low gates; high06 is in the table but was not used. With it the uniform row at t=.8 is [.565, .7615], not [.542, .7730], and the lower ends are .965/.902/.565. NFT upper ends at .8 move by at most .007. The registered bounds are the weaker ones, so they remain valid. The direct gate also gives a tilt bound that needs no additivity: R^2(.6) >= .9499^2 = .9024, sharper than .8862.
5. **Sec 8 (V27g).** The lowest coefficient at t0=.4 is .897, so .90, not .89. The variance ranges print as 1.001-1.008 / 1.004-1.011 / 1.012-1.020. Cosmetic. The R2_tr bias is at most .0007, so "about -.01" is conservative.
6. **Hypotheses to state.** R1: A1 for the base and E[w], E[abs(f) w] finite (r = x^2-.5x with eta = 1.5 diverges for component variance .4). R3: the non-negative density is essential, and with lam = 200 the claim fails by up to .25.
7. **New appendix, bfloat16 rounding (one-off check, not in the script).** Its S3 reference values (.97325/1.01106 and .98974/1.01729) and the three time values are reproduced. "Largest rounding 0.003125 / 0.0028125" is not: rounding t = 1-i/50 or 1-i/100 to the nearest bfloat16 gives at most .001875, and nearest rounding below 1 cannot exceed .00195. Either the grid is computed in bfloat16 arithmetic or the number is wrong; ask the research session.

For the non-monotone reward R^2_r <= Q_r held in all 75 cases; this is not a theorem, V8g has a counterexample. R2_tr at the registered size has sd .10 at R^2 = .55 and .023 at R^2 = .90 (Gaussian).

### Not verified (未驗證)

- A1 for the real model, the real M3 distribution (skew, silent clips, unequal prompt variances), and the network's bfloat16 time.
- The branch sampler in d > 1 with a learned reward: beta was measured in 1-D and for one Gaussian mode only.
- The prompt bootstrap's coverage, `g1b_analyze.py`, eta* on the pool, the "6 %" and F of about 6 for the centroid. V26l uses a delta-method sd in place of the bootstrap.
- Whether the trained adapter is a tilt direction with weight t/a_t (the premise of R3).

Independence: V29 uses the LP I wrote for V22, whose lowest floor e^-8 follows the author's grid. V24a first failed at 3.5e-3 because my noise grid (161 nodes) aliased with the hard selection; I refined the grid to 2401 nodes and left the tolerance unchanged.
