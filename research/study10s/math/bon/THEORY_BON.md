# THEORY_BON: Best-of-N theory for the 10-s preference-RL study

Status: 2026-12-15. Written before any 10-s BoN candidate has been generated or scored.

Code:
- `bon_theory.py`: closed forms.
- `test_bon_theory.py`: 24 Monte Carlo and exact checks, all PASS.
- `bon_predictions.py` → `bon_predictions.json`: synthetic Monte Carlo and the tables quoted here.
- `real_bon_analysis.py` → `real_bon_results.json`: real data, see REAL_DATA_BON.md.

The finite-pool estimator is reused from `../../code/bon10.py`. It is not re-implemented.

**Claim tags**
- **[PROVEN]**: full derivation is given here.
- **[STANDARD RESULT]**: cited and not re-derived.
- **[HYPOTHESIS]**: not established.
- **[MC-VERIFIED]**: checked by the named test or simulation, with a stated tolerance and seed. Monte Carlo is always *synthetic*.
- **[REAL-DATA]**: computed from the exported real data by the named script.

**Notation**
- Prompt: p.
- Candidates: X_1, X_2, … iid from the base policy π_0(·|p) (A0) for that prompt.
- Selector score: r = RM(X) (the new RM; the old RM in the exploratory arm).
- Independent metric: q (PQ, CE, CU, CLAP, MuQ, …).
- BoN-N returns X_J with J = argmax_{j≤N} r_j.
- Pool: M = 16 nested candidates per prompt, over P = 20 prompts.
- e_N := E[Z_(N)] is the expected maximum of N iid N(0,1). Real N ≥ 1 is allowed.
- "Gain" always means E[metric of the winner] − E[metric of one random candidate] (= the N = 1 value).

---

## 1. iid order statistics

**T1 [PROVEN] F_max = F^N.**
By independence, P(max_i X_i ≤ x) = ∏_i P(X_i ≤ x) = F(x)^N.
(MC-VERIFIED: `test_T1_T4_mc_max_cdf_and_mean`, 3 points × 5 values of N, 5 SE, seed 20261215.)

**T2 [PROVEN] E[max] in quantile form, and location-scale reduction.**
Let Q be the quantile function, so X = Q(U) with U ~ Unif(0,1). Q is nondecreasing, so max X_i = Q(max U_i), and max U_i ~ Beta(N,1) with density N u^{N−1}. Hence:
- E[X_(N)] = ∫_0^1 Q(u) N u^{N−1} du, for any F with E|X| < ∞, discrete laws included.
- If X = μ + σY with Y ~ F_0, then E[X_(N)] = μ + σ c_N(F_0), where c_N(F_0) := E[Y_(N)]. For the Gaussian, c_N = e_N.

**T2b [PROVEN] Empirical F.**
Let v_(1) ≤ … ≤ v_(M) be a finite set of values.
- *With replacement* (iid draws from the empirical F): draw indices uniformly and break ties by position. The largest drawn position i has P(≤ i) = (i/M)^N, so
  E[max] = Σ_i v_(i) [(i/M)^N − ((i−1)/M)^N].
- *Without replacement* (a random N-subset): see T9.

(Checked against exhaustive enumeration, tolerance 1e-12, and against MC at 5 SE: `test_T2b_…`, seed 3.)

**T3 [PROVEN] e_2 = 1/√π.**
max(X,Y) = (X+Y)/2 + |X−Y|/2. With X − Y ~ N(0,2), E|X−Y| = √2·√(2/π) = 2/√π, so E[max] = 1/√π = 0.564190. (`test_T3_e2_exact`, 1e-10.)

**T4 [STANDARD RESULT; values computed here] Exact Gaussian values.**
Computed by quadrature of ∫ x N Φ^{N−1}φ dx (`bon_theory.gauss_e`). They agree to 4 decimals with the published tables of expected normal maxima (Harter 1961; David & Nagaraja 2003). See `test_T4_e_matches_published_tables` (11 values, tolerance 6e-5) and the MC check at 5 SE in `test_T1_T4_…`.

| N | e_N = E[Z_(N)] | Var(Z_(N)) | doubling gain e_{2N} − e_N | sqrt(2 ln N) | e_N / sqrt(2 ln N) |
|---|---|---|---|---|---|
| 1 | 0 | 1 | 0.5642 | — | — |
| 2 | 0.5642 | 0.6817 | 0.4652 | 1.1774 | 0.479 |
| 4 | 1.0294 | 0.4917 | 0.3942 | 1.6651 | 0.618 |
| 8 | 1.4236 | 0.3729 | 0.3424 | 2.0393 | 0.698 |
| 16 | 1.7660 | 0.2950 | 0.3037 | 2.3548 | 0.750 |

Source: `bon_predictions.json → gaussian_table`, deterministic. Full precision: e_2 = 0.564190, e_4 = 1.029375, e_8 = 1.423600, e_16 = 1.765991.

**T5 [PROVEN] Marginal gains are nonnegative and nonincreasing for every F with a finite mean.**
Layer-cake: E[X_(N)] = ∫_0^∞ (1 − F^N) dx − ∫_{−∞}^0 F^N dx. Therefore:
- E[X_(N+1)] − E[X_(N)] = ∫ F^N (1 − F) dx ≥ 0.
- This integrand decreases in N pointwise, so the increments are nonincreasing: E[max_N] is concave in N.
- The doubling gain is E[max_{2N}] − E[max_N] = ∫ F^N (1 − F^N) dx.

(`test_T5_…` checks the identity at 2e-6 against direct quadrature, plus monotonicity, for normal, t3, exponential, uniform and lognormal.)

**T6 [PROVEN] Sub-Gaussian upper bound (dependence allowed).**
If each X_i − μ is σ-sub-Gaussian (E e^{t(X−μ)} ≤ e^{t²σ²/2}), then for t > 0, by Jensen's inequality and a union bound:
e^{t(E max − μ)} ≤ E e^{t max(X_i − μ)} ≤ Σ_i E e^{t(X_i − μ)} ≤ N e^{t²σ²/2}.
So E max − μ ≤ ln N / t + tσ²/2. Taking t = sqrt(2 ln N)/σ gives **E[max_N] − μ ≤ σ sqrt(2 ln N)**. At N = 16 this is 2.355σ, against the exact Gaussian 1.766σ, i.e. 33 % loose.

**T7 [STANDARD RESULT] Asymptotics, and how slowly they hold at N ≤ 16.**
(M_N − a_N)/b_N → Gumbel, with b_N = (2 ln N)^{−1/2} and a_N = sqrt(2 ln N) − (ln ln N + ln 4π)/(2 sqrt(2 ln N)) (Leadbetter, Lindgren & Rootzén 1983, Thm 1.5.3; Cramér 1946). With uniform integrability, e_N = a_N + γ b_N + o(b_N).

At N ≤ 16 the leading term σ sqrt(2 ln N) badly overstates the gain:
- The ratio e_N / sqrt(2 ln N) is only 0.48–0.75 (table above). It is 0.925 even at N = 10^6.
- The second-order form a_N + γb_N gives 1.154, 1.522, 1.846 at N = 4, 8, 16 (+12 %, +7 %, +5 %).
- Blom's approximation Φ^{−1}((N − 0.375)/(N + 0.25)) (Blom 1958, [STANDARD RESULT]) is within 0.03 at N ≤ 16 (`test_T7_…`).
- **Use exact e_N, never the asymptote.**

**T8 [PROVEN; also STANDARD RESULT: Hartley & David 1954; Gumbel 1954] Sharp, distribution-free bound.**
For any F with mean μ and SD σ:
- Since ∫ (Q − μ) du = 0: E[X_(N)] − μ = ∫ (Q(u) − μ)(N u^{N−1} − 1) du.
- By Cauchy–Schwarz this is ≤ σ · (∫ (N u^{N−1} − 1)² du)^{1/2} = σ sqrt(N²/(2N−1) − 1) = **σ (N−1)/sqrt(2N−1)**.
- Equality holds iff Q(u) − μ ∝ N u^{N−1} − 1, which is nondecreasing and therefore a valid law.
- Bound values: 0.577σ, 1.134σ, 1.807σ, 2.694σ at N = 2, 4, 8, 16.
- So no within-prompt distribution with SD σ can give an expected BoN-16 selector gain above 2.694σ.

(`test_T6_T8_…`: the bound holds for 5 laws, and the extremal law attains it by MC at 5 SE, seed 7.)

---

## 2. The exact finite-pool nested estimator (bon10.py)

**T9 [PROVEN] Weights, U-statistic form, unbiasedness.**
*Setting.* One prompt, pool X_1..X_M iid (exchangeable suffices), selector s, metric v. Ties are broken by index; bon10 uses a stable sort on −s.
- Kernel: h(S) = v(X_{j*(S)}), where j*(S) = argmax_{j∈S} s_j.
- Target: θ_N(p) = E[h(X_1..X_N)].
- Estimator: U_N = C(M,N)^{−1} Σ_{|S|=N} h(S).

*Unbiasedness.* For every S, X_S is an iid N-sample, so E h(S) = θ_N and therefore **E U_N = θ_N**.

*Weights.* Rank the pool by s (rank 0 = best). The rank-r candidate wins subset S iff r ∈ S and the other N−1 members come from ranks r+1..M−1. That happens in C(M−1−r, N−1) subsets. So U_N = Σ_r v_(r) C(M−1−r, N−1)/C(M,N), which is exactly `bon_weights` / `expected_bon`. The weights sum to 1 by the hockey-stick identity.

*Properties.* For a fixed pool, U_N is the exact average over all subsets: there is no Monte Carlo noise. The same pool serves every N ≤ M (nested). This makes the estimates for different N positively correlated, which helps paired differences.

*Checks.*
- Exhaustive enumeration with v ≠ s, M = 9 (`test_T9_weights_…`, 1e-12).
- MC unbiasedness at 5 SE for Gaussian, correlated-proxy and lognormal pools (`test_T9_…`, seeds 11, 12).

**T10 [PROVEN] Rao–Blackwell dominance (no optimality claim beyond this).**
Given the unordered pool (the multiset), exchangeability makes (X_1..X_M) a uniform random permutation. Hence U_N = E[h(X_1..X_N) | multiset], and Var U_N ≤ Var h(X_1..X_N) by the law of total variance. Averaging over all subsets is never worse than using one fixed subset such as "seeds k = 0..N−1". We do **not** claim UMVUE or any other optimality.

**T11 [PROVEN; STANDARD RESULT: Hoeffding 1948] Variance.**
Let ζ_c := Cov(h(S), h(S')) for |S ∩ S'| = c. By exchangeability this depends only on c, and ζ_0 = 0 because disjoint subsets are independent. The number of ordered pairs (S, S') with overlap c is C(M,N)·C(N,c)·C(M−N, N−c). Hence

  **Var U_N = C(M,N)^{−1} Σ_{c=1}^{N} C(N,c) C(M−N, N−c) ζ_c.**

At N = M only c = M survives, so Var U_M = Var h(X_1..X_M). Each prompt then contributes a single BoN-16 draw, with no averaging.
- Synthetic Gaussian, v = s: the per-prompt Var U_N is 0.062, 0.074, 0.104, 0.165, 0.298 for N = 1, 2, 4, 8, 16 (MC, 200k pools, `bon_predictions.py` seed 20261216; exact value at N = 16 is 0.2950).
- **The N = 16 point is the noisiest; its per-prompt SD is ≈ 2.2× that at N = 1.**

(`test_T11_hoeffding_variance`: ζ_c by MC and the formula versus the empirical Var U_N, within 5 % relative, for N = 2, 4, 8; the N = M identity within 4 %; seed 13.)

**T12 [PROVEN; bootstrap validity STANDARD RESULT: Efron 1979; Bickel & Freedman 1981] Inference over prompts.**
- *Exact shift cancellation.* U_N − U_1 is unchanged by adding any constant to all candidates of a prompt, because the weights sum to 1 (`test_T12_…`, exact). Prompt effects therefore cancel exactly, pool by pool.
- *Mean and variance.* Suppose prompts are iid from a prompt population and pools are generated independently given the prompt. Then Y_p := U_N(p) − U_1(p) are iid across prompts, with mean Δ_N and variance Var_p[θ_N(p) − θ_1(p)] + E_p Var(U_N − U_1 | p). The sample variance of Y_p divided by P is unbiased for Var(Ȳ).
- *Bootstrap.* Resampling prompts with their whole pool (`bon10.boot_ci`) is the nonparametric bootstrap of an iid mean, and it is asymptotically valid.
- *Caveats.*
  - P = 20 is small, so percentile intervals may undercover slightly.
  - dev_panel is the first 20 of dev24, not a random sample, so inference is "about prompts like these".
  - To condition on these 20 prompts instead, only the within-pool term counts, and the prompt bootstrap is conservative.

**T13 [PROVEN] The in-sample selector gain is nondecreasing in N for every pool.**
P(selected rank ≥ r) = C(M−r, N)/C(M,N), and the ratio for N+1 versus N is (M−r−N)/(M−N) ≤ 1. So the selected rank is stochastically better at N+1, and Σ_r w_r s_(r) is nondecreasing for every pool. This does **not** hold for a metric v ≠ s. (`test_T13_…`, exact check over 500 t2 pools.)

---

## 3. Proxy (RM) versus true quality

**T14 [PROVEN] General identity and the necessary condition for overoptimisation.**
Take candidates (r_j, q_j) iid, with r continuous so the argmax is a.s. unique, E|q| < ∞, and m(r) := E[q | r].
- 1{J=1} is a function of r_1..r_N, and q_1 is conditionally independent of r_2..r_N given r_1. So E[q_1 1{J=1}] = E[m(r_1) F_r(r_1)^{N−1}], and therefore

  **E[q_J] = ∫ m(r) N F_r^{N−1}(r) dF_r(r) = E[m(R_(N))].**

- (a) *Monotone m means no decline.* Pathwise R_(N+1) ≥ R_(N). If m is nondecreasing then E[q_J] is nondecreasing in N. Hence a true-quality gain that rises and then falls requires m to decrease somewhere on the range reached by the maximum. This is a necessary condition for overoptimisation.
- (b) *Linear m means a constant transfer ratio.* If m(r) = μ_q + β(r − μ_r), then gain_q(N) = β · gain_r(N) for every N and every law of r. The transfer ratio (true gain / selector gain) equals β = ρσ_q/σ_r. If the observed ratio changes with N, m is nonlinear.

(`test_T14_…`: m(r) = r − 0.5r² gives E[q_J] = e_N − 0.5 E[Z_(N)²], checked by MC at 5 SE, seed 22. It rises then falls: −0.500, 0.064, 0.254, 0.224, 0.059 at N = 1, 2, 4, 8, 16 (computed by `bon_theory.gauss_max_moment`).)

**T15 [PROVEN] Gaussian proxy: transfer and winner's curse.**
- *Transfer.* If (q, r) is bivariate normal with correlation ρ, then m is linear with β = ρσ_q/σ_r, and E[R_(N)] = μ_r + σ_r e_N. By T14(b):

  **E[q_J] − μ_q = ρ σ_q e_N.**

  In standardized units, the z-gain of q is ρ e_N and the z-gain of r is e_N.
- *Additive model.* Let r = q + e, with q ⊥ e Gaussian and **E e = 0** (otherwise add μ_e). Then ρ = σ_q/σ_r, σ_r² = σ_q² + σ_e², and the winner's curse is

  **WC_N := E[r_J − q_J] = σ_r e_N − (σ_q²/σ_r) e_N = (σ_e²/σ_r) e_N = σ_r(1 − ρ²) e_N.**

- *Standardized curse.* (1 − ρ) e_N. For example, at ρ = 0.3 and N = 16 the q z-gain is 0.530 while the RM z-gain is 1.766.

(`test_T15_…`: 3 (σ_q, σ_e) settings × 5 values of N, all three formulas within 5 SE, seed 21.)

**T16 [PROVEN, with caveats] Heavy-tailed selector noise forces an interior peak, but not necessarily a small one.**
Let q ~ N(0, σ_q²) and e ⊥ q, where e has a positive density f_e with (L): f_e(r−x)/f_e(r) → 1 as r → ∞ for each x, and f_e(r−x)/f_e(r) ≤ C(1 + x²)^k. Student-t s·t_ν satisfies (L) for any ν > 0 and s > 0: from r² ≤ 2(r−x)² + 2x² one gets f_e(r−x)/f_e(r) ≤ (2 + 2x²/(νs²))^{(ν+1)/2}. Let r = q + e and G(N) := E[q_J].
- (i) **m(r) → 0 as r → ±∞.** Write m(r) = ∫ x φ(x) [f_e(r−x)/f_e(r)] dx / ∫ φ(x) [f_e(r−x)/f_e(r)] dx. Dominated convergence (dominating function C(1+x²)^k (1+|x|) φ(x)) sends the numerator to 0 and the denominator to 1. For t noise, m(r) ≈ σ_q²(ν+1)/r.
- (ii) **G(N) > 0 for every N ≥ 2.** G(N) = N E[q_1 h_N(q_1)] with h_N(x) := E_e[F_R(x + e)^{N−1}]. h_N is strictly increasing because F_R is strictly increasing, R having a positive density. So G(N) = N Cov(q, h_N(q)) = (N/2) E[(q − q')(h_N(q) − h_N(q'))] > 0, and G(1) = 0.
- (iii) **G(N) → 0 as N → ∞.** m is continuous with finite limits at ±∞, hence bounded, and R_(N) → ∞ a.s. Bounded convergence gives the result.

Hence G attains its maximum at a finite N* ≥ 2 and is eventually strictly below it.

*Caveats (from the independent check):*
- Unimodality is not proven, so G need not decline monotonically after N*.
- N* can be astronomically large.
- (ii) shows that in the *independent additive* model, selection never hurts q on average. Negative transfer needs e to be dependent on q, i.e. hacking.
- Contrast: Gaussian e gives linear m, so G never declines (T15; `test_T16_gaussian_noise_never_declines`, N ≤ 512).

[STANDARD RESULT] The "outlier rejection" behaviour of the posterior mean under heavy-tailed noise is classical: Dawid (1973), "Posterior expectations for large observations", Biometrika; O'Hagan (1979), JRSS-B.

[MC-VERIFIED, synthetic] Location of the peak (`phase_diagram_t_noise_SYNTHETIC`). This uses exact quadrature, which was checked against MC in `test_T16_quadrature_matches_mc_…` (seed 24) and against an independent grid by the reviewer (< 5e-7). σ_q = 1, N searched up to 65 536.

| ν \ s (noise scale) | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| 1 (Cauchy) | N* = 11 | 8 | 6 | 5 | 5 |
| 2 | 51 | 21 | 12 | 9 | 8 |
| 3 | 233 | 54 | 22 | 14 | 12 |
| 5 | 6048 | 331 | 65 | 33 | 26 |
| 10 | 65536+ | 27408 | 889 | 247 | 175 |
| 30 | 65536+ | 65536+ | 65536+ | 65536+ | 65536+ |

Only noise at least as heavy as about ν ≤ 2 (or ν = 3 with noise as large as the signal) puts the peak inside N ≤ 16. Even then the drop from the peak to N = 16 is small, except for Cauchy noise: G(16)/G(N*) = 0.97, 0.87, 0.74, 0.65, 0.61 for ν = 1 and s = 0.25…4. Under ν ≥ 5, BoN-16 is far from overoptimised.

[STANDARD RESULT, empirical] Gao, Schulman & Hilton (2023), "Scaling Laws for Reward Model Overoptimization", ICML 2023:
- In their synthetic language-model setup (a "gold" RM labels data for a proxy RM), the gold score under BoN is fit well by d(α − βd), with d = sqrt(KL_bon) and KL_bon = log N − (N−1)/N. That is, it rises and then falls.
- This is an empirical fit in another domain. We do **not** assume it transfers to music.
- Under T15 the gold gain is ρσ_q e_N, and e_N/sqrt(KL_N) = 1.284, 1.291, 1.297, 1.304 at N = 2, 4, 8, 16. So within N ≤ 16 the Gaussian model is almost exactly linear in d (β ≈ 0). A clearly positive fitted β on our pool would indicate nonlinear m.

**T17 [PROVEN] Per-prompt heterogeneity: the gain depends only on the within-prompt scale.**
Model: r_{pk} = μ + a_p + σ_p ε_{pk}, with ε_{pk} iid F_0 (mean 0, variance 1) within the prompt, independent of (a_p, σ_p). By T2, θ_N(p) − θ_1(p) = σ_p c_N(F_0), so

  **E_p[gain_N] = c_N(F_0) · E_p[σ_p]**, which is e_N E[σ_p] in the Gaussian case.

- The prompt effect a_p and its variance τ² do not enter.
- *Pitfall 1:* scaling by the total SD sqrt(τ² + σ²) understates the gain in total-SD units by sqrt(1 − ICC).
- *Pitfall 2:* E σ_p ≤ sqrt(E σ_p²) by Jensen's inequality, so using the RMS within-prompt SD overstates the gain when σ_p varies.
- If the shape also varies by prompt, the gain is E[σ_p c_N(F_{0,p})].

(`test_T17_…`: lognormal σ_p and τ ∈ {0, 5} give the same e_N E σ_p within 5 SE, seed 25.)

**T18 [PROVEN, given Cochran's theorem (STANDARD RESULT)] Unbiased estimate of E[σ_p].**
Under within-prompt Gaussianity, (n−1)s²/σ² ~ χ²_{n−1}, and E χ_k = √2 Γ((k+1)/2)/Γ(k/2). So E s = c4(n) σ with c4(n) = sqrt(2/(n−1)) Γ(n/2)/Γ((n−1)/2). Values: c4(4) = 0.9213, c4(16) = 0.9835, c4(32) = 0.9920. Then mean_p(s_p)/c4(n) is unbiased for E σ_p under any heterogeneity. (`test_T18_c4`, 5 SE.)

**T19 [STANDARD RESULT for the expansion; MC-VERIFIED accuracy on test laws only; HYPOTHESIS beyond them] Skew/kurtosis correction.**
Cornish–Fisher (Cornish & Fisher 1937): Q(u) ≈ μ + σ[z + γ1(z²−1)/6 + γ2(z³−3z)/24 − γ1²(2z³−5z)/36], with z = Φ^{−1}(u). Inserting this into T2 is exact linear algebra:

  c_N ≈ e_N + γ1/6 (m2 − 1) + γ2/24 (m3 − 3e_N) − γ1²/36 (2m3 − 5e_N), where m_k = E[Z_(N)^k].

Accuracy against exact quadrature:
- Within 0.02 at N ≤ 16 for skew-normal(±2, −4), gamma(16), gamma(4) and t20 (|γ1| ≤ 1, γ2 ≤ 1.5).
- It **over-corrects symmetric heavy tails**: error 0.031 for t10 and 0.158 for t6 at N = 16 (`test_T19_…`).
- Negative skew (the old RM, see REAL_DATA_BON.md) lowers c_N below e_N.

**T20 [PROVEN] The KL divergence of BoN from the base policy, for a continuous score.**
The winner has density π_N(x) = π(x) N F(r(x))^{N−1}: P(winner ∈ A) = N P(X_1 ∈ A, r_1 > r_j ∀ j ≥ 2), and ties have probability 0. Under π_N, U = F(r(X)) ~ Beta(N,1) with E log U = −1/N. So

  **KL(π_N ‖ π) = log N − (N−1)/N**: 0, 0.193, 0.636, 1.204, 1.835 nats at N = 1, 2, 4, 8, 16.

(`test_T20_bon_kl`, 1e6 draws, 5 SE, seed 27.) For a score with atoms the formula is reported to be an upper bound (Beirami et al. 2024, "Theoretical guarantees on the best-of-n alignment policy"). That is [STANDARD RESULT, cited, not re-derived here], and irrelevant here because RM scores of audio are continuous.

---

## 4. Compute model

**T21 [PROVEN; definitions and algebra] Cost per delivered output and break-even.**

*Definitions:*
- g_B: GPU-s per 10-s generation at inference (A0 settings, 50 steps).
- c_RM: GPU-s per RM evaluation.
- g_RL: GPU-s per generation of the RL policy. This equals g_B if the LoRA is merged.
- C_train: **all** GPU-s needed to obtain the deployed RL policy. This includes:
  - LR screening;
  - every training rollout, with the trainer's own sampler and step count;
  - RM calls;
  - likelihood or log-probability terms;
  - backward passes;
  - evaluations used for checkpoint selection;
  - runs that had to be repeated.
- K: number of delivered outputs (prompt × sample) the RL policy will serve.

*Cost per delivered output:*
- BoN-N: N(g_B + c_RM).
- RL: g_RL + C_train/K.

*Break-even:* **RL is cheaper per output iff K > K\*(N) = C_train / (N(g_B + c_RM) − g_RL).**
- At matched quality, N = N_eq(RL), the BoN size whose expected gain equals the RL gain. That is e_N σ_w = Δ_RL in the Gaussian model; on the pool, use the empirical nested curve.
- N_eq depends on *which* metric is matched: RM gain and PQ gain give different N_eq whenever the RL transfer ratio differs from ρ.
- If N_eq ≤ 1, BoN-1 = A0 dominates.

*Equal rollout counts do not mean equal compute.* RL trained with R rollouts costs

  C_train = R(g_tr + c_RM) + U·c_upd + C_screen + C_eval,

with g_tr ≠ g_B in general (a different sampler, trajectory storage). c_upd covers the backward passes over sampled timesteps: DDPO needs per-step likelihood ratios, DiffusionNFT forward/backward passes on noised samples.
- BoN's pool of P·N clips costs P·N(g_B + c_RM), paid again for every new prompt.
- C_train is paid once.
- So R = P·N implies neither equal training compute nor equal deployment cost.
- Latency is a separate axis: the N BoN generations can be batched, so wall-clock latency is about one batch, while GPU-s scale with N.

*Illustration only, not a prediction:*
- [REAL-DATA] measured 30-s training wall-clock: median 15.70 s per G = 4 update (IQR 9.89–15.87); a median 640-update run is 167.9 GPU-min (77 runs, unknown GPU mix).
- PLAN estimate, not measured: g_B = 5.6–8.4 GPU-s per 10-s clip.
- With c_RM ∈ {0, 1} s, this gives K\*(N_eq = 2) ≈ 970–1790 outputs, K\*(4) ≈ 340–600, K\*(16) ≈ 70–120 (`bon_predictions.json → compute_illustration`).
- The inputs are mutually inconsistent: training at about 3.9 s per 30-s rollout, update included, is *cheaper* than the plan's per-10-s inference estimate. The plan figure probably includes overhead.
- Replace all inputs with measured 10-s numbers on the same GPU type before using K\*.

---

## 5. What the theory needs from data (and what transfers)

| quantity | needed for | where measured |
|---|---|---|
| E[σ_p] of the selector RM within prompt | E[ΔRM(N)] = c_N E σ_p (T17) | on the BoN pool itself (16 per prompt; T18 for s/c4) |
| shape of the within-prompt RM law (γ1, γ2, upper tail) | c_N vs e_N (T2, T19), overoptimisation risk (T16) | pool; old-RM prior in REAL_DATA_BON.md |
| within-prompt ρ(RM, metric) among iid candidates | transfer ρ e_N (T15); the iid candidates must come from A0 | pool; old-RM prior from the A0 seed pair |
| linearity of m(r) in the top tail | constant transfer ratio (T14b), no overoptimisation (T14a) | pool: compare Δq(N) with β̂ ΔRM(N) |
| C_train, g_B, c_RM on one GPU type | K\* (T21) | training and generation logs |

## References

- Beirami, A. et al. (2024). Theoretical guarantees on the best-of-n alignment policy. arXiv:2401.01879. *Cited only for the discrete-score remark under T20.*
- Bickel, P. & Freedman, D. (1981). Some asymptotic theory for the bootstrap. Ann. Statist. 9.
- Blom, G. (1958). Statistical Estimates and Transformed Beta-Variables. Wiley.
- Cornish, E. A. & Fisher, R. A. (1937). Moments and cumulants in the specification of distributions. Rev. Int. Stat. Inst. 5.
- Cramér, H. (1946). Mathematical Methods of Statistics. Princeton.
- David, H. A. & Nagaraja, H. N. (2003). Order Statistics, 3rd ed. Wiley.
- Dawid, A. P. (1973). Posterior expectations for large observations. Biometrika 60.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. Ann. Statist. 7.
- Gao, L., Schulman, J. & Hilton, J. (2023). Scaling laws for reward model overoptimization. ICML.
- Gumbel, E. J. (1954). The maxima of the mean largest value and of the range. Ann. Math. Stat. 25.
- Harter, H. L. (1961). Expected values of normal order statistics. Biometrika 48.
- Hartley, H. O. & David, H. A. (1954). Universal bounds for mean range and extreme observation. Ann. Math. Stat. 25.
- Hoeffding, W. (1948). A class of statistics with asymptotically normal distribution. Ann. Math. Stat. 19.
- Leadbetter, M. R., Lindgren, G. & Rootzén, H. (1983). Extremes and Related Properties of Random Sequences and Processes. Springer.
- O'Hagan, A. (1979). On outlier rejection phenomena in Bayes inference. JRSS-B 41.

Bibliographic details (volume numbers, theorem numbers) are from memory and were not looked up in this session. The mathematical content of every [PROVEN] claim is self-contained above.
