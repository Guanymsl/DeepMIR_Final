# P0 Position normalization: derivation, counterexamples, numerical checks

Data: `results/p0_posnorm.json` (1,104 R0 groups, five full logs, 192 R2 prompt-rounds). Script: `scripts/p0_posnorm.py`.
Patch: `patches/credit_position_shape.diff`; tests: `patches/test_position_shape.py` (9/9 pass).
Everything here is offline credit replay. It is not training.

## Notation

- One group has $G$ samples and $T=30$ one-second bins, all valid unless stated (R0 always has a full mask).
- $r\in\mathbb R^{G\times T}$ are the per-second rewards; $R_i=\bar r_{i\cdot}$; $\sigma=\mathrm{sd}(R)+10^{-4}$; $a_i=(R_i-\bar R)/\sigma$.
- $D=r-\bar r_{\cdot t}-\bar r_{i\cdot}+\bar r_{\cdot\cdot}$ is the double-centred residual. A6 uses $\ell=D/\sigma$.
- $s_t^2=\frac1G\sum_i(r_{it}-\bar r_{\cdot t})^2$ is the per-position variance and $\bar s^2=\frac1T\sum_t s_t^2$.
- $P$ is the orthogonal projector onto $\mathcal S=\{M:\ M\mathbf 1=0,\ \mathbf 1^\top M=0\}$. With a full mask, $P$ is double centring: $PM=M-\bar M_{\cdot t}-\bar M_{i\cdot}+\bar M$.

## Proposition 1: column rescaling keeps column sums and breaks row sums

Let $u_t=1/s_t$ and $L=D\,\mathrm{diag}(u)$.

- Column sums stay zero: $\sum_iL_{it}=u_t\sum_iD_{it}=0$.
- Row sums do not: since $\sum_tD_{it}=0$,
$$\textstyle\sum_tL_{it}=\sum_tD_{it}(u_t-\bar u)=T\,\mathrm{Cov}_t(D_{i\cdot},u).$$
  This is zero only if $u$ is constant or row $i$'s residual is uncorrelated with $1/s$.
- Cauchy–Schwarz bound: $|\sum_tL_{it}|\le\|D_{i\cdot}\|\,\|u-\bar u\|$.
- Consequence: the time-average of the total advantage $a_i+\lambda L_{it}$ is $a_i+\lambda T^{-1}\sum_tL_{it}$, so the global ranking signal moves.
- **Numerical check:** with no re-centring (`PN_raw`), the largest row violation is $0.89\times\mathrm{RMS}(L)$ on the logged groups.

## Proposition 2: re-projection restores both constraints, but only with a full mask

- $P(D\,\mathrm{diag}(u))$ is the Frobenius-closest matrix to $D\,\mathrm{diag}(u)$ that lies in $\mathcal S$.
- The repository's `normalization="position"` rescales and then subtracts the $q$-weighted row means. With a full mask this equals $P$. The column sums of $L$ are already zero, so the row means $m_i$ satisfy $\sum_im_i=T^{-1}\sum_t\sum_iL_{it}=0$, and subtracting them leaves the column sums at zero.
- **Numerical check:** both residuals are at most $5\times10^{-16}$ on all 1,104 groups.
- **Counterexample (unequal masks):**
  - Where only one sample is valid at a position, $s_t=0$ and the code divides by $10^{-4}$.
  - After re-centring, the column sums no longer vanish because $\sum_{i\,\text{valid at }t}m_i\ne0$.
  - Random tail masks (0–7 missing seconds) give column violations of 39–520 for `position` and 0.2–2.5 for `global` (G = 2, 4, 8).
  - R0 audio always has the full 30 s, so current runs are unaffected. Any variable-length configuration would saturate the weights in the masked region.
  - The patch rejects partial masks.

## Proposition 3: compare at equal RMS

- The repository's position normalization gives local credit whose RMS is $0.73\times$ A6's (median over groups).
- Last night's E4 compared methods at raw scale. Its saturation result for PN (0.023 → 0.001) was **mostly a scale effect**.
- With every method rescaled per group to A6's RMS:

| Candidate | Saturation, early / late |
|---|---|
| A6 | 0.0225 / 0.0162 |
| PN | 0.0163 / 0.0125 |

- The tail-energy share is scale-invariant, so its reduction is a genuine change of shape:

| Candidate | Tail-energy share, early / late |
|---|---|
| A6 | 0.500 / 0.400 |
| PN | 0.332 / 0.303 |
| Temporal-permutation placebo | 0.20 |

## Proposition 4: the A6 per-second identity and why position scaling must give it up

- At $\lambda=1$:
$$a_i+\frac{D_{it}}{\sigma}=\frac{R_i-\bar R}{\sigma}+\frac{r_{it}-\bar r_{\cdot t}-R_i+\bar R}{\sigma}=\frac{r_{it}-\bar r_{\cdot t}}{\sigma}.$$
  So A6's total credit in each second is the group-centred reward of that second. In particular it is exactly zero wherever all samples agree.
- Ask for three properties at once:
  - (i) the time-mean of the total equals $a_i$;
  - (ii) the total at second $t$ equals $c_t(r_{it}-\bar r_{\cdot t})$ for some positive scale $c_t$;
  - (iii) $c_t$ follows $1/s_t$.
- (i) and (ii) together force $\frac1T\sum_tc_t(r_{it}-\bar r_{\cdot t})=(R_i-\bar R)/\sigma$ for every $i$. With $c_t$ constant this is an identity. With non-constant $c_t$ it is $G-1$ independent linear conditions on the data, and they fail generically.
- Counterexample: $G=3$, $T=2$, $r=\begin{psmallmatrix}2&0\\0&1\\0&0\end{psmallmatrix}$.
  - The column-centred rewards are $\begin{psmallmatrix}4/3&-1/3\\-2/3&2/3\\-2/3&-1/3\end{psmallmatrix}$.
  - The scales are $s=(0.943,\,0.471)$.
  - The row means of $c_t(r-\bar r_t)$ with $c_t=1/s_t$ are $(0.354,\,0.354,\,-0.707)$.
  - These are not proportional to $R-\bar R=(1/2,0,-1/2)$, so no global constant $\sigma$ satisfies (i).
- Therefore every position-normalized variant changes the meaning of $\lambda=1$. The total credit's sign then sometimes opposes the per-second ranking.
- **Numerical check:** the share of cells with $|r_{it}-\bar r_t|>0.05$ whose total-credit sign opposes the per-second ranking:

| Candidate | Opposing-sign share |
|---|---|
| A6 | 0 |
| PN | 4.0% |
| PN-stable | 2.2% |
| PN-region | 1.0% |

  The patch test `test_small_denominator_bounded` documents this trade-off.

## Proposition 5: sample-specific tail bias has bounded local leverage under PN

- Add $\delta$ to the tail seconds of sample 0 only. This is a stand-in for an RM that rewards "sound continues" for one sample.
- **Under A6:** both $a_0$ and the local tail credit grow linearly in $\delta/\sigma$.
- **Under PN:** $s_t^2$ for tail $t$ grows by about $\delta^2(G-1)/G^2$, so $D_{0t}/s_t\to$ a bounded constant as $\delta\to\infty$. Only the global part, $(6/30)\,\delta/\sigma$, keeps growing.
- **Numerical check:** at $\delta=1$ and A6-matched scale, the change in sample 0's mean tail weight per unit $\delta$ is:

| Candidate | Tail-weight change per unit $\delta$ |
|---|---|
| A6 | 0.215 |
| PN | 0.176 |
| PN-region / PN-stable | 0.177 |

- Its body weight moves by $-0.017$ under A6 and $-0.004$ under PN.
- Limit: this is a 1-sample injection. Last night's E6 showed the real tail bias is consistent across samples and prompts.

## Proposition 6: noise amplification from a 3-dof scale, and the remedies

- With $G=4$, each $s_t^2$ has 3 degrees of freedom, so its coefficient of variation is about $\sqrt{2/3}=0.82$ and $1/s_t$ is heavy-tailed.
- Pooling reduces this: 5-bin smoothing gives about 15 dof, two regions give 72 dof (body) and 18 dof (tail), and shrinkage adds $\kappa$ pseudo-dof.
- **Numerical check (all at equal RMS):**

| Candidate | Relative change under reward noise sd 0.05 | Share of cells with $\lvert\ell\rvert>4$ RMS | Tail share |
|---|---|---|---|
| A6 | 0.134 | 0.00045 | 0.50 |
| PN | 0.206 | 0.00136 | 0.33 |
| PN-stable | 0.169 | 0.00048 | 0.36 |
| PN-region | 0.158 | 0.00082 | 0.35 |
| Shrink κ=3 | 0.149 | 0.00007 | 0.42 |

## Proposition 7: R2 batch normalization

- `batch_credit` multiplies the whole $a+\lambda\ell$ of prompt $b$ by $\kappa_b=\mathrm{denom}_b/\mathrm{denom}_B$. This keeps the local-to-global ratio inside a prompt.
- A6's local term is $\propto1/\mathrm{denom}_b$, so after scaling it is $D/\mathrm{denom}_B$: one shared batch scale.
- The repository's position-normalized local term does not contain $1/\mathrm{denom}_b$. After scaling it is $\kappa_bD/s_t$, so prompts with a small within-prompt spread get proportionally smaller temporal credit.
- `position_shape` rescales to the RMS of $D/\mathrm{denom}_b$, so it inherits A6's batch behaviour exactly.
- On the 192 logged R2 prompt-rounds: mean $\kappa=0.80$; tail share 0.395 for A6 and 0.336 for PN.

## What is and is not established

**Established (algebra and replay):**
- Which constraints hold and which break.
- That last night's saturation claim was a scale effect.
- The masked-input hazard.
- The λ=1 identity trade-off.
- The noise and extreme-value cost of a raw per-second scale, and that smoothing, floors or regions remove most of it.
- Robustness across seeds: tail share is 0.295–0.327 for PN against 0.395–0.475 for A6 in all 10 seeds.

**Not established:**
- That spreading credit energy evenly over time changes what the policy learns, or prevents drift. The synthetic training (S1) tests that in a controlled model; only a GPU run can test it for ACE-Step.
