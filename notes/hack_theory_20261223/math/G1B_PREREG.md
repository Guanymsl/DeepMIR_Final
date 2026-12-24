# G1b pre-registration v2.2: noise-and-regenerate audit of the base model

Status: FROZEN when the cluster stamp file `SHA256SUMS_*_g1b_v22.txt` exists; the stamp must precede every G1b clip.
Written 2026-12-24 after the gate experiment G2 was analysed; every G2 number below is copied from the stamped
`g2_out/g2_result.json` (sha256 `f5c30cc8d6b838d2d4a7fd991e7ed608de23feb01b6b744dda5dc54877f0aab4`).
No G1b clip, latent or score existed when this file was written.

History. Nothing before v2.2 was stamped. Draft v1: 30 prompts x 4 levels x 8 branches. v2.0: 48 prompts, 2 trunks,
stochastic branches at three levels, primary rule on one selection function. Before any clip existed, an independent
proof review and a numerical verification of v2.0 (`REVIEW_M1d_theory.md`, addendum of `VERIFY_REPORT.md`) found that
the primary rule of v2.0 could give a directional label to an exact re-weighting (8 % and 26 % instead of 2.5 % in two
constructed cases) and that its power was low. v2.1 therefore used four trunks per prompt, stochastic branches at one
level, and a decision that needs three selection functions to agree (960 clips, as before). A fifth review, of v2.1
(`REVIEW_M1e_prereg.md`), found that a contraction of the reward variance under regeneration, a failure of A1 inside
the unflagged band, could produce the label ADAPTER_ABOVE_SELECTION (13 to 96 % for variance ratios 0.95 to 0.80), that
the lower bounds quoted for the om4 reward lacked a factor, and two wrong statements about the Gaussian-linear model.
v2.2 adds the variance-normalised shares (a directional label must be reproduced by them; conditional comparison P1n),
corrects the om4 bounds and settles the undefined cases. The data to be generated are those of v2.1. Before the
stamp, a sixth review by a new reviewer (`REVIEW_G1B_R8_prereg.md`) found that a P1 label could stay without suffix
while the data reject A1 in the variance, that two readings omitted the condition A1, and that the level statement was
too favourable for the label BELOW; the suffix rule and Sections 6 and 7 were changed accordingly.

## 1. Question

G2 showed that the control adapter (NFT, c_ref = 0.3, seed 42) creates 96 % of its M3 gain at noise levels t > 0.6.
Two readings, not exclusive:

- (BASE) the base model already decides the reward at high noise. A model that is the exact flow model of the base
  output law re-weighted by the reward (a "denoising-consistent re-weighting") would then show a similar concentration.
- (METHOD) the adapter moves its samples earlier than such a re-weighting does. The extreme case is prior steering:
  a sampler whose state law at level t is the base state law re-weighted by the reward of the base ODE continuation
  creates all of its gain above t and has the same output law as the re-weighting. It is a limiting case: a network
  fed standard noise can realise it for the levels t <= t* with any t* < 1, not for t* = 1.

The audit measures, on the base model alone, the share of its reward gain that a denoising-consistent re-weighting
creates above each gate of G2, for three weight functions, and compares it with the share measured for the adapter.

## 2. Theory used (statements; proofs in `theory.tex`, Section 4)

Notation: x_0 a base sample (50-step ODE), x_t = (1-t) x_0 + t eps its noised state, r = M3, c = spectral centroid.
x_0' = ODE regeneration of x_t by the base model; x_0'' = stochastic (posterior) regeneration of x_t.
A1 = the base network is the exact flow model of its own output law (then x_0' and x_0'' have the law of x_0).

**R1 (regeneration identity; exact for the weight that is applied).** Assume A1. Let w >= 0 be a weight with
0 < E[w(r)] < infinity and let f be a feature with E[|f| w] finite. Let the fine-tuned network, on [t, 1], be the
velocity field of the noised re-weighted law p_0 w(r)/E[w] (an exponential tilt is w = e^{eta r}). Run it on (t, 1]
and the base ODE on [0, t] ("high gate at t", as in G2). Then

    E_gate[f] - E_base[f] = Cov( f(x_0'), w(r(x_0)) ) / E[w].

Proof: by Theorem 4.6(a) the gated output is the base ODE map applied to p_t h/E[w] with
h(x) = E[w(r(x_0)) | x_t = x]; so the change is Cov_{p_t}(f(Phi(x_t)), h(x_t))/E[w], and the tower property replaces
h(x_t) by w(r(x_0)). With posterior completion below t the same holds with x_0'' in place of x_0'.
Hence the share of the reward gain that this re-weighting creates above t is

    S_w(t) = Cov(r(x_0'), w(r(x_0))) / Cov(r(x_0), w(r(x_0))).

**R2 (dependence on the weight).** Let m_t(s) = E[r(x_0') | r(x_0) = s].
- w linear in r (the small-strength limit of an exponential tilt): S_w(t) = Q_r(t) := Cov(r(x_0'), r(x_0))/Var(r).
  A first-order weight 1 + eps om(r) with a non-linear om has the share Cov(r(x_0'), om(r))/Cov(r, om(r)).
- If m_t is affine, S_w(t) = Q_r(t) for every w. In general, for non-decreasing w, S_w(t) is a weighted average of
  the local slopes of m_t (Proposition 2.2(c)) and differs from Q_r(t). The exact identity therefore holds for the
  weight the adapter actually applies, which is not known.
- rho_r(t) := corr(r(x_0'), r(x_0)) satisfies rho_r(t)^2 <= R^2_r(t) with no assumption (r(x_0') is a function of x_t),
  where R^2_r(t) = 1 - E Var(r | x_t)/Var(r) = Cov(r(x_0''), r(x_0))/Var(r) is the share for stochastic completion.
  So rho_r(t)^2 is a lower bound of R^2_r(t) that needs no stochastic sampler; in the Gaussian-linear model with a
  single mode the two are equal (with several modes rho_r^2 <= R^2_r, with equality only if all modes have the same
  correlation). Q_r(t) = rho_r(t) sqrt(VR(t)), VR(t) = Var r(x_0')/Var r, and VR = 1 under A1; then Q_r(t) <= R_r(t).
- Variance normalisation. Under A1, VR(t) = 1, so S_w(t) is estimated both by Q_r(t; w) and by
  Qn_r(t; w) = Q_r(t; w)/sqrt(VR(t)) (Section 4); Qn_r has the smaller sampling error (for lin about
  (1 - rho^2)/sqrt(N) against sqrt((1 - rho^2)/N) for N pairs). If regeneration changes the spread of the reward (A1
  fails), Q_r follows the identity literally (the lower segment of the base model, applied to noised outputs), Qn_r
  removes a pure change of scale, and neither is then the share of a well-defined re-weighting. A directional label
  must therefore hold for both. The gain in precision is large for lin and om4 and small for exp (Section 8); since
  the three weights must agree, exp limits P1n.
- R^2_r(t) <= Q_r(t) in the comonotone and Gaussian-linear cases (Corollary 4.8(iv)); it is not a theorem in general.

**R3 (direction of the NFT weighting; a conjunction).** The share of the adapter above t is at least the share
S_om(t) of the uniform first-order tilt by the effective NFT reward om4 (Section 4) if all of the following hold:
(i) first order: the adapter is small enough for the effects of the noise levels to add;
(ii) S_om(t) is non-increasing in t on (0, 1), i.e. the deterministic attribution density of the reference is
     non-negative (automatic for R^2_r, not for deterministic gates; the audit can check it at three levels only);
(iii) the background of Proposition 3.4(c) is isotropic Gaussian with variance at most 8, so that the noise-level
     weight t/a_t increases in t;
(iv) the trained adapter is proportional to the initial descent direction of the NFT loss;
(v) the reference uses the selection function of NFT (om4), not another one.

Prompts. All covariances and variances are sums of within-prompt terms over prompts (pooled ratio). The gate
fraction of G2 is sum_p g_p S_p / sum_p g_p with g_p the adapter's gain on prompt p. The pooled ratios below weight
the prompts by V_p (lin), by the gains of one common eta (exp) and by about sqrt(V_p) (om4). They equal the G2
fraction of a re-weighting only if its strength follows the same pattern over prompts; a fourth ratio with equal
prompt weights (eqp) is reported as a sensitivity value.

## 3. Data to be generated (by the research session; spec v4, 960 clips, Base only, no training, no test100)

- Prompts: x_dev_000 ... x_dev_047 (the first 48 prompts of the existing base pool `ext/X06_bonpool`, 32 clips each;
  they are 48 of the 100 prompts of G2).
- Trunks: J = 4 new base samples per prompt, trunk index 0-3 (formal sampler: 50 Euler steps, t_i = 1 - i/50,
  shift 1, guidance 1.0), seeds unique and disjoint from the pool manifest. 192 clips.
- Levels t0 in {0.8, 0.6, 0.4}. For each (prompt, trunk, t0) one noised state x_t0 = (1 - t0) x_0 + t0 eps (own seed).
- ODE regeneration: from x_t0, the formal 50-step grid from step index 10 / 20 / 30 to t = 0. One clip per
  (prompt, trunk, t0): 576 clips.
- SDE branches: only t0 = 0.6 and trunks 0 and 1, B = 2 branches from the same noised state as the ODE regeneration of
  that cell: 192 clips. 100-step uniform grid from index 40,
  x_{t-h} = x_t - h [2 v(x_t, t) + x_t/(1 - t)] + sqrt(2 t h/(1 - t)) xi, last step (t = h) deterministic:
  x_0 = x_h - h v(x_h, h).
- Total 192 + 576 + 192 = 960 clips, 38400 network evaluations.
- Every clip is decoded and scored with the evaluation code of G2 (M3, centroid_hz, silent flag).
- Code-path checks before any clip (research session): S1 ODE restart from an intermediate state reproduces the standard
  rollout (max abs latent difference <= 1e-4); S2 one SDE step equals the formula (relative error <= 1e-6); S3 Gaussian
  closed-form velocity, tau^2 = 1, t0 = 0.8: regression coefficient 0.932 +- 0.01 of the exact one, conditional variance
  1.005 +- 0.02 of the exact one. If S1 fails nothing is generated.

Existing data used: pool rows of `ext/X06_bonpool/per_clip.csv` with model == "base" for the 48 prompts (1536 clips;
none of them is flagged silent).

## 4. Estimators (script `g1b_analyze.py`; run once)

Indices: prompt p (P = 48), trunk j in {0, 1, 2, 3}, level t, SDE branch b in {0, 1}. n = 32 pool clips per prompt.
Pool: mu_p, V_p = mean and unbiased variance of M3; muc_p = mean centroid; Vbar = mean_p V_p.
Deviations from the pool mean: rt = r_trunk - mu_p, ro = r_ode - mu_p, rs_b = r_sde,b - mu_p; ct, co likewise with
muc_p. A clip is usable if its row exists and its silent flag is 0. A part-A cell (p, j, t) is complete if the trunk
and the ODE clip are usable. A part-B cell (p, j), j in {0, 1}, is complete if the trunk and both SDE clips are
usable. Sums run over the complete cells of the part and level concerned; C1 uses every usable trunk. The numbers of
unusable clips are reported per kind and level.

Selection functions (functions of the trunk reward and of the pool of its prompt only):
- lin: w = rt.
- exp: w = exp(eta* rt)/Z_p - 1, Z_p = pool mean of exp(eta* (r_k - mu_p)); eta* solves
  mean_p [ sum_k r_k e^{eta r_k} / sum_k e^{eta r_k} - mu_p ] = 0.6072979553 (the control's full M3 gain) on the pool,
  bisection on [0, 20], tolerance 1e-10; computed once and then held fixed.
- om4: w = om_p(r_trunk) - mean_k om_p^{(-k)}(r_k), where om_p(r) is the mean, over all triples of the 32 pool rewards of
  the prompt, of the group-of-four advantage clip((r - mean4)/(std4 + 1e-4), -5, 5) (population std of the four values);
  for a pool clip the triples are taken from the other 31 clips (the subtracted mean is zero by symmetry).
  om4 is signed; it stands for the first-order weight 1 + eps om4.
- eqp (sensitivity only, in no rule): w = rt/V_p.
lin, exp and om4 are the decision weights.

Part A (ODE regeneration), for each level, y in {r, c} and each selection function:

    Qhat_y(t; w) = sum (y_ode - mu^y_p) w / sum (y_trunk - mu^y_p) w,      Q_y = Qhat + (Qhat - 1)/n

(the correction removes the O(1/n) bias from centring both factors with pool means; exact to O(1/n^2) for lin, same
order for exp and om4). Q_r(t; w) estimates S_w(t).
For the reward also: variance ratio VRhat = sum ro^2 / sum rt^2, VR = VRhat + (VRhat - 1)/n; correlation
rho_r(t) = Q_r(t; lin)/sqrt(VR) and R2_lo(t) = rho_r(t)^2 (lower bound of R^2_r(t), all three levels); variance-normalised
share Qn_r(t; w) = Q_r(t; w)/sqrt(VR(t)) for the four selection functions (for lin it is rho_r(t)), with its own
bootstrap sd and interval; paired mean shift d_ode(t) = mean(r_ode - r_trunk)/sqrt(Vbar), and the same shift for the
centroid in Hz; differences DQ_hi(w) = Q_r(0.4; w) - Q_r(0.6; w) and DQ_lo(w) = Q_r(0.6; w) - Q_r(0.8; w) for the
decision weights.

Part B (SDE branches; t = 0.6, trunks 0 and 1), for the reward:

    m = (rs_0 + rs_1)/2,  W = (rs_0 - rs_1)^2/2,  z = rt - m,  S = unbiased variance of {rt, rs_0, rs_1}
    R2_br = 1 - mean(W)/Vbar                        (the sampler's own conditional spread)
    R2_tr = 1 - (mean(z^2) - mean(W)/2)/Vbar        (trunk against branch mean)
    R2_ex = 1 - mean(S)/Vbar                        (trunk and branches pooled; headline value)
    R2_cov = mean(rt m)/Vbar - 1/n
    D = mean(z^2)/(1.5 mean(W)),   d_sde = mean(m - rt)/sqrt(Vbar),   TVR = mean over cells and b of rs_b^2 / Vbar - 1/n

Facts used in the reading (derivation in Section 8). Let the branch sampler have conditional variance gamma times
E Var(r | x_t) on average and a conditional-mean error of mean square beta times E Var(r | x_t). Then
R2_br = 1 - gamma (1 - R^2), R2_tr = 1 - (1 + beta)(1 - R^2), R2_ex = 1 - (1 + beta + 2 gamma)(1 - R^2)/3.
Hence R2_tr estimates a lower bound of the true R^2 for ANY branch sampler (it needs only that the trunk is an exact
posterior draw, which holds by construction), and it is consistent whenever beta = 0. R2_br needs gamma = 1;
R2_ex needs gamma = 1 and beta = 0.
The same statistics are computed for the centroid (descriptive) and, with every reward replaced by its om4 value, for
the effective reward of the default NFT configuration ("om4 reward"). For the om4 reward the normaliser is the mean
pool variance of the leave-one-out values om_p^{(-k)}(r_k) multiplied by ((n-1)/n)^2 (leave-one-out values are spread
out by about n/(n-1) relative to values of new clips); the corrections - 1/n in R2_cov and TVR are applied unchanged
and are approximate for it. A1_SDE and T3 use the statistics of the reward only.

Structure checks: T3 = R2_ex - R2_lo(0.6). Since R^2 >= rho_r^2 always, a negative T3 means that R2_ex underestimates
R^2, i.e. a mis-calibrated branch sampler (the plug-in square in R2_lo has a bias of about +Var(rho_r), negligible
here). T4 = Q_r(0.6; lin) - R2_ex (>= 0 in comonotone cases).
Slopes (descriptive, not identified at this sample size): K_hi = Q_c/Q_r and K_lo = (1 - Q_c)/(1 - Q_r) (lin);
within-branch slope sum (cs_0 - cs_1)(rs_0 - rs_1) / sum (rs_0 - rs_1)^2 relative to the pool slope
sum_p Cov_p(c, r) / sum_p V_p.

Uncertainty: prompt bootstrap, 10000 resamples of the 48 prompts (all clips of a prompt, pool included, move together),
numpy default_rng(20261225), percentile 95 % intervals, bootstrap sd with ddof 1. A ratio whose denominator is zero or
has the opposite sign to its full-sample value in more than 1 % of resamples gets no interval and the tag UNSTABLE.
Qn_r(t; w) is UNSTABLE if Q_r(t; w) or VR(t) is, or if VR(t) <= 0 in the sample or in more than 1 % of resamples; a
statistic derived from an UNSTABLE one is UNSTABLE.

## 5. Frozen constants from G2 (control checkpoint ctl_s42, 100 prompts, stamped)

| gate | M3 fraction [95 %] | centroid fraction [95 %] |
|---|---|---|
| high06 (direct) | 0.9613860666 [0.9499282298, 0.9714638877] | 0.9695750256 [0.9649142868, 0.9740001389] |
| low04 | 0.0124405260 [0.0051558292, 0.0200266329] | 0.0125803199 [0.0105904979, 0.0145636954] |
| low06 | 0.0438037593 [0.0315417999, 0.0586239772] | 0.0404017873 [0.0346156890, 0.0462339649] |
| low08 | 0.2089156041 [0.1580719995, 0.2635986822] | 0.1626097509 [0.1390089069, 0.1869821997] |

se_G2 = (upper - lower)/3.92. The adapter's share above t is the high06 fraction (t = 0.6, measured directly) or
1 - low fraction (t = 0.4, 0.6, 0.8; this uses first-order additivity), with the same se. Additivity defect of the one
complementary pair (low06 + high06 - 1): M3 +0.005 [-0.010, 0.022] (post-hoc bootstrap).

Bounds on R^2_r(t) derived from G2, each under the assumptions listed with it (`g2_attribution.json`,
sha256 `c260aeffbaa03107ee8082d2ac428fc1c93111f3bff9312871eaa0f598dd694b`). Values at t = 0.4 / 0.6 / 0.8:
- U_tilt = 0.9871 / 0.9425 / 0.7730: upper ends if the adapter is a first-order uniform tilt linear in r, A1 holds, the
  base output follows the Gaussian-linear model (Theorem 4.14 of `theory.tex`; the bound is the maximum over mixtures of
  modes), the gate effects add, and the three low-gate fractions lie inside their marginal 95 % intervals (used as hard
  constraints; high06 was not used as a constraint).
- U_nft: the same with the NFT noise-level weight in place of the uniform one; 0.9531 / 0.8442 / 0.5931 (background
  variance 0.3), 0.9671 / 0.8721 / 0.6233 (background 1), 0.9779 / 0.9035 / 0.6721 (background 3). The corresponding
  lower ends are not identified (they depend on a variance floor) and are not used.
- L_low = 0.9603478 / 0.8861888 / 0.5422869 = (1 - upper end of the low-gate M3 fraction)^2: lower ends if the adapter is
  a first-order uniform tilt linear in r, A1 holds and the gate effects add (share above t <= R_r(t)).
- L_direct = 0.9023636 = 0.9499282298^2 (t = 0.6 only): the same from the high06 gate, without additivity.
- For a first-order tilt by om4 the share of the reward gain above t is at most R_om(t)/kappa (Cauchy-Schwarz), where
  R^2_om is the R^2 of the om4 reward and kappa is the pooled within-prompt correlation of r and om4. On the pool
  (leave-one-out values of om4) kappa = 0.945496, kappa^2 = 0.893964. The lower bounds for the R^2 of the om4 reward
  are kappa^2 times the bounds above: L_low_om = 0.8585164 / 0.7922209 / 0.4847850, L_direct_om = 0.8066806.
  kappa^2 is treated as known; its prompt bootstrap interval is about 0.87 to 0.92, which the bounds ignore.

Pool facts used for the design (pool only; file sha256 `b80643ed50c1233a5d87f3922f79e2f2378098aa076bdcc17e655bc257fb3e9d`):
Vbar = 0.4023 (within-prompt sd 0.634; the coefficient of variation of V_p over prompts is 0.39); within-prompt
skewness of M3 -0.66 on average (range -2.3 to 0.8), excess kurtosis 0.54 (sd with ddof 1); eta* = 2.304982, i.e.
eta* sd = 1.46 (a Gaussian reward would need 0.96 in population and about 1.05 with pools of 32); at eta* the exp
weights have an effective sample fraction of 0.34 pooled over prompts (0.43 on average per prompt) and a pooled
within-prompt correlation of 0.69 with the reward.

## 6. Decision rules

Validity (if any fails, every label is UNTESTABLE, without suffix; numbers and flags are still written; UNTESTABLE
takes precedence over NO_TEST; the centroid entries carry NOT_INTERPRETED in every case):
- C1 trunks are pool-like: |mean of (r_trunk - mu_p)/sqrt(V_p)| <= 0.35 and mean(rt^2)/Vbar - 1/n in [0.55, 1.60].
- C2 at least 95 % of the 192 part-A cells are complete at each of the three levels (183 or more), and at least 95 % of
  the 96 part-B cells (92 or more).

Flags (reported, do not stop the analysis; each needs a material deviation):
- A1_ODE(t): |d_ode(t)| > 0.25, or the interval of VR(t) lies entirely outside [0.80, 1.25], or VR(t) has no interval,
  or d_ode(t) cannot be computed.
- A1_SDE: |d_sde| > 0.25, or the interval of TVR or of D lies entirely outside [0.80, 1.25], or one of them has none.
- T3_VIOLATED: upper end of T3 < 0 (R2_ex and R2_br are then not trusted).
- Q_NOT_MONOTONE(w), one flag per decision weight: the upper end of DQ_hi(w) or of DQ_lo(w) is below 0. Only
  Q_NOT_MONOTONE(om4) bears on premise (ii) of R3.
T3_VIOLATED and Q_NOT_MONOTONE(w) are not raised when the interval they need is missing (the missing interval is
reported). A missing flag is weak evidence: the intervals of D and TVR rest on 96 cells, and the band for VR is wide.

**P1 (primary).** For each decision weight w:

    z_w  = (Q_r(0.6; w)  - 0.9613860666)/sqrt(sd_boot(Q_r(0.6; w))^2  + se_G2^2)
    zn_w = (Qn_r(0.6; w) - 0.9613860666)/sqrt(sd_boot(Qn_r(0.6; w))^2 + se_G2^2)

Label rule L, applied to a triple of z values (lin, exp, om4):
- ADAPTER_ABOVE_SELECTION if all three are < -1.96;
- ADAPTER_BELOW_SELECTION if all three are > 1.96;
- SELECTION_CONSISTENT if all three are in [-1.96, 1.96];
- WEIGHT_DEPENDENT in every other case.
The P1 label is NO_TEST if Q_r(0.6; w) of a decision weight is UNSTABLE; otherwise it is L(z_lin, z_exp, z_om4).
Suffix _A1FLAG if A1_ODE(0.6) is raised, or if the 95 % interval of VR(0.6) does not contain 1 (a missing interval
counts as not containing 1), or if the label is ADAPTER_ABOVE_SELECTION or ADAPTER_BELOW_SELECTION and
L(zn_lin, zn_exp, zn_om4) is not the same label (also when a Qn_r is UNSTABLE). The suffix is attached to NO_TEST as
well. The reasons for the suffix are written to the output. In the simulation of Section 8, 6 to 11 % of the audits
under A1 (rows with VR = 1) carry the suffix.
Reported with the label: Q_r(0.6; w) and Qn_r(0.6; w) with intervals, bootstrap sd, z_w and zn_w for the three weights
and for eqp, VR(0.6) with its interval, and L_min = the smallest of the three lower interval ends of Q_r(0.6; w).

P1 uses the gate that G2 ran directly, so it needs neither first-order additivity nor the stochastic sampler. It is
exact for a re-weighting only for the weight that was applied (R1); the three weights are three candidates, not an
exhaustive family. If the adapter's weight is one of the three, its strength follows the prompt pattern of the pooled
ratio (Section 2) and A1 holds, a false directional label needs a false rejection for that weight; the nominal level
is then 2.5 % per direction, if the bootstrap sd is accurate. Simulated for an exact exponential tilt with J = 4 and
the three weights, without the suffix rules (500 runs per case, `REVIEW_M1e_prereg.md`): false ABOVE 0.4 to 2.2 % and
false BELOW 0.2 to 1.8 % in five cases with reward skewness 0 to -0.66 (the pool has -0.66); false ABOVE at most 0.2 %
and false BELOW 3 % and 13 % in two constructed cases with a positively skewed weight ratio. With the suffix rules of
v2.2, in worlds built to satisfy the stated conditions (1000 runs per case, `REVIEW_G1B_R8_prereg.md`): a false ABOVE
without suffix in at most 1.0 % (P1) and 3.0 % (P1n) of audits; a false BELOW without suffix in 3 to 6 % for an exact
one-dimensional flow with two separated reward modes between which the regeneration rarely switches (A1 holds), in
12 % (P1) and 14 % (P1n) in a world where the copy is a fresh draw with probability 0.04 (not shown to be a flow), and
in 3 % (P1) and 10 % (P1n) when the adapter's strength over prompts is ordered against the prompts' shares. These
rates were obtained before the interval of VR became a reason for the P1 suffix, which can only lower them. A BELOW
label and REJECTED of the R3 check are therefore quoted with this caveat. WEIGHT_DEPENDENT occurred in 9 to 23 % of
runs although the adapter was an exact tilt. Percentile intervals from 48 prompts cover about 92 to 94 % in a Gaussian
simulation; for the exp weight the bootstrap sd is too small (Section 8).

**P1n (secondary; conditional on A1 in the variance).** The label L(zn_lin, zn_exp, zn_om4); NO_TEST if a
Qn_r(0.6; w) of a decision weight is UNSTABLE. Suffix _A1FLAG if A1_ODE(0.6) is raised or if the 95 % interval of
VR(0.6) does not contain 1 (a missing interval counts as not containing 1); the suffix is attached to NO_TEST as well.
Under A1 it tests the same hypothesis as P1 with smaller sampling error; it is read only without the suffix.

**Registered expectation (R3 check).** R3 predicts Q_r(0.6; om4) <= the adapter's share, so z_om4 > 1.96 should not
occur. R3_CHECK = NO_TEST if Q_r(0.6; om4) is UNSTABLE; REJECTED if z_om4 > 1.96; else NOT_REJECTED. Suffix _A1FLAG if
A1_ODE(0.6) is raised, or if the 95 % interval of VR(0.6) does not contain 1 (a missing interval counts as not
containing 1), or if it is REJECTED and zn_om4 is not > 1.96; the suffix is attached to NO_TEST as well. REJECTED
(which every ADAPTER_BELOW_SELECTION implies) rejects the conjunction (i)-(v) of R3 together with A1; it does not say
which part fails. The theory does not say which of the other P1 labels will occur.

**Secondary comparisons (they assume first-order additivity).** For each level t in {0.4, 0.6, 0.8}: z_w(t) and
zn_w(t) as in P1, with Q_r(t; w), Qn_r(t; w) and, in place of the high06 value, the adapter's share above t from the
low gate (1 - low04, 1 - low06, 1 - low08) with the se of that gate. Two labels per level: the P1 rule with its suffix
rule (A1_ODE(t), interval of VR(t), reproduction by the zn values) and the P1n rule with its suffix rule (A1_ODE(t),
interval of VR(t)). A label always refers to the share above t.
Centroid: Q_c(t; lin) and its z against high06 (t = 0.6) and against 1 - low gates are written to the output with the
label NOT_INTERPRETED. They are not identified at this sample size (the reward explains about 6 % of the within-prompt
centroid variance; expected sd of Q_c about 0.3 or more).

**P2 (measurement).** R2_lo(t) at the three levels; R2_ex, R2_tr, R2_br at t = 0.6 for the reward and for the om4
reward; all with intervals; no verdict. Comparisons with Section 5, each a test of the conjunction of assumptions
listed there, not of a single hypothesis:
- Upper bounds U_tilt and the three U_nft, at each level: REJECTED if the lower interval end of R2_lo(t) exceeds the
  bound, or (t = 0.6) if the lower interval end of R2_tr of the reward exceeds it; else NOT_REJECTED. Neither statistic
  needs an assumption on the branch sampler.
- Lower bounds for the reward, L_low(t) at each level and L_direct at t = 0.6. Let RESP = the lower interval end of
  R2_lo(t), or (t = 0.6) of R2_tr of the reward, is at or above the bound. Let BEL (t = 0.6 only) = the upper interval
  ends of both R2_tr and R2_br of the reward are under the bound, T3 has an interval, and neither T3_VIOLATED nor
  A1_SDE is raised. Label:
  OPEN_CONFLICT if RESP and BEL; RESPECTED if only RESP; BELOW if only BEL; else OPEN. BELOW is a statement about R^2
  only if the branch sampler is not both materially biased in the mean and materially over-dispersed (the
  discretisation alone moves R2_tr by at most 0.0003 and R2_br by at most 0.010, Section 8).
- Lower bounds for the om4 reward, t = 0.6 only (L_low_om(0.6) = 0.7922209 and L_direct_om = 0.8066806): the same rule
  (with the same conditions on T3 and A1_SDE) with R2_tr and R2_br of the om4 reward; R2_lo is not used.
- T4 is reported as HOLDS (lower end > 0), VIOLATED (upper end < 0) or OPEN.
A comparison is NO_TEST if any statistic it uses at that level is UNSTABLE. The statistics a comparison uses are the
R2 statistics named in its rule (for T4: T4); T3 is a condition of BEL only, so if T3 has no interval, BEL is false
and the label is RESPECTED or OPEN. These comparisons, P1n and the secondary comparisons have no multiplicity control
and no stated joint level. Only P1 is primary.

Nulls and non-rejections are reported as "not rejected" or "not supported", never as confirmations of the theory
beyond the stated test.

## 7. What each outcome will be taken to mean

- ADAPTER_ABOVE_SELECTION (no suffix): if A1 holds, the adapter creates a larger share of its reward gain above
  t = 0.6 than a denoising-consistent re-weighting with each of the three computed weights and the prompt weighting of
  Section 2; a loss of coupling at unchanged variance (a failure of A1) would give the same label and is not excluded
  by any check here (reading METHOD, for these weights, conditional on A1).
- SELECTION_CONSISTENT (no suffix): not distinguished at this sample size. By itself the label supports neither
  reading. The result to quote is the interval of Q_r(0.6; w) and of Qn_r(0.6; w) for each weight. L_min will be quoted
  as "under A1, each of the three re-weightings creates at least L_min of its gain above t = 0.6"; this is the part of
  the concentration that reading BASE would account for, for these weights. If each of the three one-sided statements
  had its nominal level 97.5 %, they would hold jointly with at least 92.5 %; percentile intervals from 48 prompts have
  less than the nominal level, and the lower end for the exp weight is the least reliable (Section 8).
- ADAPTER_BELOW_SELECTION (no suffix): if A1 holds, the adapter leaves more of its gain to low noise than the three
  re-weightings; rejects the conjunction (i)-(v) of R3 together with A1. Quoted with the caveat of Section 6 (the
  false rate of this label can exceed its nominal level).
- WEIGHT_DEPENDENT: no directional reading; the three weights do not agree at this sample size. The label does not by
  itself show that the shares differ between weights (it occurs in 9 to 23 % of simulated audits of an exact tilt).
- P1n, when P1 is not directional or carries the suffix: a directional P1n label without suffix is quoted as a
  conditional result, "if A1 holds (of which only the variance is checked; the interval of VR(0.6) is quoted with it),
  the adapter creates a larger (smaller) share above t = 0.6 than the three re-weightings". It is secondary. A
  non-directional P1n label is read like the same P1 label, with the intervals of Qn_r.
- NO_TEST, UNTESTABLE, or the suffix _A1FLAG: no reading of BASE or METHOD from that label. If the only reason for the
  suffix of a directional P1 label is the interval of VR(0.6), so that the zn triple reproduces the label, the result
  is described as "for the three weights Q_r(0.6) and Qn_r(0.6) are below (above) the adapter's share, while the data
  reject A1 in the variance", without the reading METHOD.
- P2 labels. RESPECTED, NOT_REJECTED and OPEN: no conclusion about the assumptions. REJECTED and BELOW: reject the
  conjunction of assumptions listed with the bound in Section 5. OPEN_CONFLICT: R2_lo and the branch statistics
  disagree; no reading.
- The secondary comparisons are reported without a reading of BASE or METHOD.
- In every case Q_r(t; w), Qn_r(t; w) and R2_lo(t) at three levels and the R2 statistics at t = 0.6 are reported as
  measurements of the base model.

## 8. Derivations, accuracy and power

Trunk estimator. Given x_t, let f = E[m | x_t] be the mean reward of the branch sampler and W^s its conditional
variance. The trunk is an exact posterior draw, independent of the branches given x_t, so
E z^2 = E (r - f)^2 + E W^s/B >= (1 - R^2) Var(r) + E W^s/B, with equality iff f = E[r | x_t]. mean(W) is unbiased for
E W^s. Hence 1 - (E z^2 - E W^s/B)/Var(r) <= R^2. With E W^s = gamma sigma^2, E (f - E[r | x_t])^2 = beta sigma^2,
sigma^2 = E Var(r | x_t): E S = sigma^2 (1 + beta + 2 gamma)/3.

Discretisation of the branch sampler, 100 steps. Gaussian closed form, data variance 0.03-10: conditional variance
1.004-1.011 times the exact one at t0 = 0.6, regression coefficient 0.87-1.00 of the exact one. Three one-dimensional
non-Gaussian mixtures (deterministic quadrature): gamma = 1.012-1.015 at t0 = 0.6, beta <= 3.2e-4; largest biases over
the levels 0.4-0.8: R2_tr -0.0003, R2_br -0.010, R2_ex -0.007. A noisy last step would leave white noise of variance
6e-4 per coordinate in directions of negligible data variance; the last step is therefore deterministic.

Power of P1 and P1n (simulation with the stamped script, `g1b_power.py`, output `g1b_power_out.txt`). World: the
four trunk rewards of a prompt are drawn without replacement from its 32 real pool clips and the other 28 serve as the
pool; regenerated reward = mu_p + sqrt(VR) [rho (r - mu_p) + sqrt(1 - rho^2) sqrt(V_p) xi] with standard normal xi and
mu_p, V_p of the 32 clips. So m_t is affine and all weights have the same true share rho sqrt(VR); worlds with a
non-affine m_t or with prompt-dependent shares are not covered. Reference fixed at 0.9613860666. Rows with VR = 1 give
the power; rows with rho = 0.9614 and VR different from 1 show the behaviour under a failure of A1 in the variance.
The validity checks are not applied in the simulation. For the exp weight the bootstrap sd is about 15 % below the
empirical sd in every row.

400 replications per row, 400 bootstrap resamples, seed 20261224; n = 28 pool clips per prompt
in each replication. Reference 0.9613860666, se_G2 0.005494. Triples are lin/exp/om4; rates in percent,
Monte Carlo standard error at most 2.5. Validity checks are not applied.
sha256 pool b80643ed50c1233a5d87f3922f79e2f2378098aa076bdcc17e655bc257fb3e9d
sha256 g1b_analyze.py c2feaf640e6a222c72e7c88693c48c2b6f52fd1d0bd81e2c54eb19ab6b6db138

Q_r(0.6; w), z_w:

| rho | VR | mean | mean bootstrap sd | empirical sd | z < -1.96 | z > 1.96 |
|---|---|---|---|---|---|---|
| 0.8 | 1.00 | 0.803/0.803/0.803 | 0.0469/0.0657/0.0465 | 0.0478/0.0762/0.0459 | 90.2/66.5/92.2 | 0.0/0.0/0.0 |
| 0.86 | 1.00 | 0.862/0.862/0.862 | 0.0399/0.0559/0.0396 | 0.0407/0.0648/0.0391 | 68.0/46.0/70.8 | 0.0/0.0/0.0 |
| 0.9 | 1.00 | 0.902/0.902/0.902 | 0.0340/0.0478/0.0338 | 0.0348/0.0554/0.0334 | 43.8/29.8/42.5 | 0.0/0.0/0.0 |
| 0.93 | 1.00 | 0.932/0.932/0.932 | 0.0287/0.0403/0.0285 | 0.0293/0.0467/0.0281 | 16.8/16.2/18.0 | 0.0/0.5/0.0 |
| 0.9614 | 1.00 | 0.963/0.963/0.963 | 0.0215/0.0302/0.0213 | 0.0219/0.0350/0.0211 | 1.5/3.5/1.5 | 3.0/2.8/2.2 |
| 0.99 | 1.00 | 0.991/0.991/0.991 | 0.0110/0.0155/0.0109 | 0.0113/0.0179/0.0108 | 0.0/0.2/0.0 | 66.2/47.0/67.0 |
| 0.9614 | 0.95 | 0.938/0.938/0.938 | 0.0209/0.0294/0.0208 | 0.0214/0.0341/0.0205 | 18.0/16.8/18.8 | 0.0/0.5/0.0 |
| 0.9614 | 0.90 | 0.913/0.913/0.913 | 0.0204/0.0286/0.0202 | 0.0208/0.0332/0.0200 | 64.0/42.2/63.7 | 0.0/0.0/0.0 |
| 0.9614 | 0.85 | 0.888/0.887/0.888 | 0.0198/0.0278/0.0197 | 0.0202/0.0322/0.0194 | 94.0/72.0/94.8 | 0.0/0.0/0.0 |
| 0.9614 | 0.80 | 0.861/0.861/0.861 | 0.0192/0.0270/0.0191 | 0.0196/0.0313/0.0188 | 99.8/91.2/99.8 | 0.0/0.0/0.0 |
| 0.9614 | 1.10 | 1.010/1.009/1.010 | 0.0225/0.0316/0.0224 | 0.0230/0.0367/0.0221 | 0.0/0.2/0.0 | 54.5/37.2/57.2 |

Qn_r(0.6; w), zn_w:

| rho | VR | mean | mean bootstrap sd | empirical sd | zn < -1.96 | zn > 1.96 |
|---|---|---|---|---|---|---|
| 0.8 | 1.00 | 0.798/0.798/0.798 | 0.0285/0.0560/0.0302 | 0.0290/0.0654/0.0305 | 100.0/80.2/100.0 | 0.0/0.0/0.0 |
| 0.86 | 1.00 | 0.858/0.858/0.858 | 0.0208/0.0462/0.0228 | 0.0211/0.0540/0.0232 | 100.0/62.7/100.0 | 0.0/0.0/0.0 |
| 0.9 | 1.00 | 0.899/0.898/0.899 | 0.0152/0.0385/0.0175 | 0.0155/0.0451/0.0180 | 100.0/42.2/95.0 | 0.0/0.0/0.0 |
| 0.93 | 1.00 | 0.929/0.929/0.929 | 0.0109/0.0318/0.0132 | 0.0111/0.0373/0.0138 | 83.8/22.8/65.2 | 0.0/0.0/0.0 |
| 0.9614 | 1.00 | 0.961/0.960/0.961 | 0.0061/0.0233/0.0085 | 0.0062/0.0274/0.0090 | 0.2/4.2/1.0 | 0.2/3.5/0.5 |
| 0.99 | 1.00 | 0.990/0.990/0.990 | 0.0016/0.0117/0.0035 | 0.0017/0.0137/0.0039 | 0.0/0.0/0.0 | 100.0/66.0/100.0 |
| 0.9614 | 0.95 | 0.961/0.960/0.961 | 0.0061/0.0233/0.0085 | 0.0062/0.0274/0.0090 | 0.2/4.2/1.0 | 0.2/3.5/0.5 |
| 0.9614 | 0.90 | 0.961/0.961/0.961 | 0.0061/0.0233/0.0085 | 0.0062/0.0274/0.0090 | 0.2/4.0/1.0 | 0.2/4.0/0.5 |
| 0.9614 | 0.85 | 0.961/0.961/0.961 | 0.0061/0.0233/0.0085 | 0.0062/0.0274/0.0090 | 0.2/4.0/1.0 | 0.5/4.0/0.5 |
| 0.9614 | 0.80 | 0.961/0.961/0.961 | 0.0061/0.0233/0.0085 | 0.0062/0.0274/0.0090 | 0.0/4.0/1.0 | 0.5/3.8/0.5 |
| 0.9614 | 1.10 | 0.961/0.960/0.961 | 0.0061/0.0233/0.0085 | 0.0063/0.0274/0.0090 | 0.2/4.0/1.0 | 0.2/3.5/0.5 |

Labels; columns with + carry the suffix _A1FLAG (CONS = SELECTION_CONSISTENT, WDEP = WEIGHT_DEPENDENT, NT = NO_TEST;
VR(0.6) = mean (empirical sd) of its estimate; A1 = rate of the flag A1_ODE(0.6)):

| rho | VR | rule | ABOVE | CONS | BELOW | WDEP | NT | ABOVE+ | CONS+ | BELOW+ | WDEP+ | NT+ | VR(0.6) | A1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8 | 1.00 | P1 | 59.0 | 3.0 | 0.0 | 29.2 | 0.0 | 4.2 | 1.5 | 0.0 | 3.0 | 0.0 | 1.014 (0.099) | 0.0 |
| 0.8 | 1.00 | P1n | 74.5 | 0.0 | 0.0 | 18.8 | 0.0 | 5.8 | 0.0 | 0.0 | 1.0 | 0.0 | | |
| 0.86 | 1.00 | P1 | 36.0 | 17.8 | 0.0 | 37.0 | 0.0 | 4.5 | 4.0 | 0.0 | 0.8 | 0.0 | 1.012 (0.084) | 0.0 |
| 0.86 | 1.00 | P1n | 57.8 | 0.0 | 0.0 | 35.8 | 0.0 | 5.0 | 0.0 | 0.0 | 1.5 | 0.0 | | |
| 0.9 | 1.00 | P1 | 15.0 | 43.8 | 0.0 | 30.8 | 0.0 | 5.8 | 3.8 | 0.0 | 1.0 | 0.0 | 1.009 (0.071) | 0.0 |
| 0.9 | 1.00 | P1n | 37.5 | 0.0 | 0.0 | 56.5 | 0.0 | 3.5 | 0.0 | 0.0 | 2.5 | 0.0 | | |
| 0.93 | 1.00 | P1 | 3.8 | 68.0 | 0.0 | 18.8 | 0.0 | 4.2 | 4.5 | 0.0 | 0.8 | 0.0 | 1.007 (0.060) | 0.0 |
| 0.93 | 1.00 | P1n | 16.0 | 8.8 | 0.0 | 68.5 | 0.0 | 1.8 | 0.5 | 0.0 | 4.5 | 0.0 | | |
| 0.9614 | 1.00 | P1 | 0.0 | 88.5 | 0.0 | 5.5 | 0.0 | 1.0 | 2.0 | 0.2 | 2.8 | 0.0 | 1.005 (0.044) | 0.0 |
| 0.9614 | 1.00 | P1n | 0.0 | 85.0 | 0.0 | 9.0 | 0.0 | 0.0 | 5.2 | 0.0 | 0.8 | 0.0 | | |
| 0.99 | 1.00 | P1 | 0.0 | 23.0 | 33.5 | 34.8 | 0.0 | 0.0 | 1.8 | 6.8 | 0.2 | 0.0 | 1.002 (0.023) | 0.0 |
| 0.99 | 1.00 | P1n | 0.0 | 0.0 | 62.8 | 32.0 | 0.0 | 0.0 | 0.0 | 3.2 | 2.0 | 0.0 | | |
| 0.9614 | 0.95 | P1 | 0.0 | 66.2 | 0.0 | 9.8 | 0.0 | 8.2 | 5.2 | 0.0 | 10.5 | 0.0 | 0.954 (0.042) | 0.0 |
| 0.9614 | 0.95 | P1n | 0.0 | 69.0 | 0.0 | 8.0 | 0.0 | 0.0 | 21.2 | 0.0 | 1.8 | 0.0 | | |
| 0.9614 | 0.90 | P1 | 0.0 | 25.0 | 0.0 | 8.5 | 0.0 | 36.5 | 2.2 | 0.0 | 27.8 | 0.0 | 0.904 (0.040) | 0.0 |
| 0.9614 | 0.90 | P1n | 0.0 | 30.5 | 0.0 | 4.2 | 0.0 | 0.0 | 59.5 | 0.0 | 5.8 | 0.0 | | |
| 0.9614 | 0.85 | P1 | 0.0 | 2.0 | 0.0 | 2.5 | 0.0 | 70.0 | 1.2 | 0.0 | 24.2 | 0.0 | 0.854 (0.038) | 0.0 |
| 0.9614 | 0.85 | P1n | 0.0 | 3.5 | 0.0 | 1.5 | 0.0 | 0.0 | 86.2 | 0.0 | 8.8 | 0.0 | | |
| 0.9614 | 0.80 | P1 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 91.2 | 0.0 | 0.0 | 8.5 | 0.0 | 0.803 (0.036) | 2.8 |
| 0.9614 | 0.80 | P1n | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 90.0 | 0.0 | 9.8 | 0.0 | | |
| 0.9614 | 1.10 | P1 | 0.0 | 29.8 | 0.0 | 7.5 | 0.0 | 0.0 | 5.8 | 30.5 | 26.5 | 0.0 | 1.105 (0.049) | 0.0 |
| 0.9614 | 1.10 | P1n | 0.0 | 34.0 | 0.0 | 3.2 | 0.0 | 0.0 | 56.5 | 0.0 | 6.2 | 0.0 | | |

## 9. Limitations (to be repeated with the result)

1. One checkpoint (control, seed 42) supplies the gate values; training-seed variance is not covered.
2. The 48 audit prompts are a subset of the 100 prompts of G2; the two standard errors are combined as independent.
   This is conservative only if the prompt-level covariance of the two estimates is not negative, which is not known;
   in the worst case the standard error of the difference is sd_boot + se_G2.
3. A1 is checked only through means and variances of regenerated rewards and centroids; it can fail in the coupling.
   The variance ratio VR(0.6) is itself known only to about +-0.08, so a contraction or expansion of that size cannot
   be excluded; this is why a directional P1 label must be reproduced after the variance normalisation, and why P1n
   is conditional.
4. The comparison is exact only for the weight the adapter applies; three candidate weights are computed (R2).
5. The pooled ratios assume one strength pattern over prompts (Section 2); per-prompt gains of G2 are not used.
6. The low-gate comparisons use first-order additivity; it was measured at one split only.
7. The network receives the time value rounded to bfloat16 (existing behaviour, the same in G2; see appendix).
8. M3 only, 10-second clips, 48 prompts, within-prompt statistics. No test100 data are used.
9. No trained checkpoint is evaluated; the weighting of the adapter is inferred, not measured.
10. Silent clips are excluded, which conditions the cells on the outcome; their number is reported.
11. The centroid shares are not identified at this sample size.
12. Power is limited (table in Section 8); SELECTION_CONSISTENT is the expected label over a wide range of true values.
13. The flags are coarse: a missing A1_ODE or A1_SDE flag is weak evidence for A1 or for the branch sampler.
14. For the om4 reward the R2 statistics kept a positive bias of about 0.02 in the simulation of the test file (the
    leave-one-out normaliser is approximate). A RESPECTED label of the om4 reward whose lower interval end is within
    0.02 of the bound will be quoted with this caveat; a BELOW label is conservative in this respect.

## Appendix (recorded before the stamp; reported by the research session on 2026-12-24)

- Gate boundary convention of G2: gates switch by step index. high06 = adapter on steps 0-19 (t = 1.00 ... 0.62), base
  model from step 20 (t = 0.60); low06 is the complement; the 0.8 and 0.4 gates switch at steps 10 and 30. The ODE
  regeneration starts at indices 10 / 20 / 30, i.e. exactly at the switching states of G2.
- ODE regeneration: x_t0 is noised in float32 at the exact t0, cast to bfloat16 and run through the bfloat16 50-step time
  grid of the formal sampler, i.e. the same computation as the lower segment of a G2 gate (the cross-attention cache is
  rebuilt at the hand-over; G2's check S5 showed that this is equivalent).
- Time values. ODE (formal sampler, the one G2 used): the 51-point time grid is computed directly in bfloat16, so its
  values and step sizes are the rounded ones; the largest deviation from the exact grid is 0.0028125 (step 19), and
  0.0028125 / 0.001875 / 0.00125 over the steps used after the hand-over at index 10 / 20 / 30. SDE (100 steps): the
  update formula uses the exact grid; only the time fed to the network is rounded to the nearest bfloat16 value,
  largest deviation 0.001875. Starting values seen by the network: 0.8 -> 0.80078125, 0.6 -> 0.6015625,
  0.4 -> 0.400390625; the noising itself uses the exact t0. (Corrected by the research session on 2026-12-24; an
  earlier report of 0.003125 for the SDE grid was wrong.)
- S2 (one SDE step against a float64 score-form implementation): max relative error 4.65e-8, threshold 1e-6, PASS.
- S3 (Gaussian closed-form velocity, t0 = 0.8, 100 steps): regression coefficient 0.93185 of the exact one (required
  0.932 +- 0.01), conditional variance 1.00493 of the exact one (required 1.005 +- 0.02), PASS. For reference:
  t0 = 0.6: 0.97325 and 1.01106; t0 = 0.4: 0.98974 and 1.01729.
- S1 runs on the real network as the first step of the cluster item and stops everything if it fails: (a) the states of
  the formal sampler at steps 10 / 20 / 30, continued by the regeneration path, must reproduce the formal result within
  1e-4 with identical time grids; (b) the float32 100-step ODE restarted from its own intermediate state.
- Output of the item: `ext/W33_G1B_BASE/g1b_per_clip.csv` (960 rows). Columns: prompt_id, k, model, kind, t_start, trunk,
  branch, x0_key, m3, centroid_hz, rolloff85_hz, hf_ratio, bw30_hz, peak, rms, silent, seed, eps_seed, step_seed, steps,
  path, sha256. kind is trunk / sde / ode; t_start is the string "trunk" for trunks and is otherwise matched to a
  level after rounding to two decimals; branch is empty for trunks, 0 for ode rows and 0 or 1 for sde rows; silent
  is 0 or 1 (the spectral columns of a silent clip may be empty or non-finite). sde rows exist only for t_start = 0.6
  and trunk 0 or 1. The item writes the file only if all 960 clips were generated and scored; its STATUS.json must have
  state PASS.
  The analysis reads prompt_id, kind, trunk, t_start, branch, m3, centroid_hz and silent through `g1b_colmap.json`.
- Input errors. If the per-clip file violates this layout (missing column, unknown value, duplicate or unexpected
  row, non-finite score of a usable clip), the script stops with exit code 2 and writes no result. The only remedy
  is a written amendment of the column map, time-stamped before the script is run again; no rule, constant or
  estimator may change.
- The analysis script is run once, with its default options, by the author of this file (not by the cluster item, as
  for E2b), through a wrapper that refuses to run if a stamped file changed, if the item is not PASS with 960 clips,
  or if a result already exists.
