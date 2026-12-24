FAIL: 0 BLOCKER / 5 MAJOR / 8 MINOR
Reviewed: paper_theory_section.tex (sha256 8b7c9483477e3701...) against theory.tex rev 5.1 (441d7272a13f1ef7...). Mathematics of the source not re-derived.

| No. (section) | Source | Verdict | Note |
|---|---|---|---|
| 1 selection identity | Thm 2.1 | SAME | marked known |
| 2 any selection rule | Prop 2.2 | WEAKER | integrability for tilts dropped (m-a) |
| 3 kernel identity | Thm 2.5 | SAME | multi-prompt extension dropped |
| 4 amplification | Cor 2.6 | SAME | equality cases dropped |
| 5 scope remark | Rem 2.7, 4.4 | SAME | "bilinear" imprecise (m-b) |
| 6 tilted velocity | Prop 3.2 | SAME | known, cited |
| 7 omega_G | Lem 3.3 | SAME | |
| 8 NFT gradient | Prop 3.4 | SAME | tags right; loss symbol undefined (m-c) |
| 9 linear response | Thm 4.1 | SAME | continuous form only |
| 10 gate identities | Thm 4.6 (+4.5) | SAME | |
| 11 gains above a level | Cor 4.8 | ASSUMPTION MISSING | M1; (ii) not called an application (M4) |
| 12 regeneration | Cor 4.13 | (iv) STRONGER, rest SAME | M2 |
| 13 two ways | par. in 4.4 | SAME | |
| 14 KL budget | Thm 4.10, Rem 4.11 | SAME | |
| 15 gate trade-off | Thm 5.1 | SAME | |
| 16 decorrelated reward | Prop 6.1, Rem 6.2 | SAME | |

## MAJOR (exact replacement text; all of it compiles together, see step 5)
M1. Cor 11 omits the assumptions that rev 5.1 added. Replace "Let $r$ be bounded and continuous with $\Var(r)>0$." by:
  Let $r$ be bounded and continuous with $\Var(r)>0$. Item (i) needs no further assumption. In (ii)--(iv), gains are the first-order coefficients $H,L$ of Theorem~\ref{t:gates}(c), under the assumptions made there ((A1) for the base model and for the tilted model; for $L^{\rm ode}$ also (A2) for the base and tilted fields and (A3)).
M2. Cor 12(iv) is claimed "for the weights of (iii)", which include 1+b*omega with negative covariance. There it is false: omega=-r (r bounded) gives S_w=Q_r, which can be positive, while the bound is negative. The source proof uses Cov(r,w)>0. Replace "(iv) For the weights of (iii), $S_w(t)" by:
  (iv) If in addition $\Cov(r,w(r))>0$ (automatic for non-decreasing, non-constant $w$), $S_w(t)
M3. Audit row: the no-label rule, the power, the weakness of "below" and the registered expectation are missing.
  In the row, replace "The adapter's own weight is unknown and the power is limited. No result yet." by:
  No label is read if the $95\%$ interval of $\Var r(x_0')/\Var r$ excludes 1. Power is limited: in simulation ``above'' is given without flag in $15\%$ of audits at a true share of $0.90$ and in $59\%$ at $0.80$. A label ``below'' is less well protected (false rate $3$--$14\%$ in constructed worlds). The adapter's own weight is unknown. No result yet.
  After the table, replace "whether the adapter equals or exceeds the selection value is not predicted." by:
  one expectation is registered, as a conjunction (first-order adapter along the initial NFT descent direction, isotropic Gaussian background of variance at most 8, $S_{\omega_4}$ non-increasing in $t$, (A1)): the adapter's share is not below $S_{\omega_4}(0.6)$. Whether it equals or exceeds the selection value is not predicted.
M4. Literature status is omitted, so everything not marked known reads as claimed new. Append to Limitations:
  Absence of the marker \emph{known} is not a claim of novelty: Theorem~\ref{t:kernel} and Corollary~\ref{t:amp} (natural-gradient style) were not searched for in the literature, Corollary~\ref{t:regen} not systematically, and recent preprints were checked at abstract level only.
  In Cor 11(ii), after "is exactly $R_r^2(t)$" insert:  (this is the law of total variance, an application)
M5. Two gate rows omit additivity caveats that the source states. Row "Local slope varies with t", after "the band was never run as a gate." add:
  First order, assuming additivity; bins are differences of separately run gates, and for one checkpoint the additivity defect of the reward ($12\%$ of the full gain) exceeds the whole share at $t\le0.6$ ($10\%$).
  Row "Gates add up", after "One split only." add:
  The label is the frozen tolerance; post hoc the defects of the centroid (all three) and of the reward (both weakly regularised seeds) exclude zero.

## MINOR
m-a. Remark after Prop 2: for tilts insert "(with $2\eta$ in the range of (A3))".
m-b. Remark 5: "is bilinear in (feature, reward)" -> "is, without the reference term, bilinear in the feature and the transformed reward $\omega_G(r)$".
m-c. Prop 8: define $\ell$ (display the loss) and state "no frame mask" and "training samples are base samples to leading order".
m-d. Per-unit row: "selected for a reward gain above zero: $-732$" -> "selected by an interval of the reward gain above zero: through the origin $-732$".
m-e. Limitations: add "(A1) was not checked for the real model. The gate and dose evidence is three checkpoints from two recipes."
m-f. Headings: "What DiffusionNFT does" -> "DiffusionNFT as a noise-weighted selection" ((b,c) are approximate); "Limits of low-noise methods" -> "Limits of stochastic low-noise methods".
m-g. The proxy-versus-gold reference (gao2022), cited in the source after Thm 2.1, is dropped; restore it if space allows.
m-h. "Appendix, ... of the full document" points to a text readers will not have; point to the paper's own appendix.

## Steps 2-6
2. Table: every number compared equals the source; statuses and outcomes agree apart from M3, M5, m-d. All failed or unsupported results are present: gate table failed for both quantities, embedding test not supported (power about 12%), low-noise gate untestable, mixed FAD label, collapsed seed 0.24, non-linear dose response.
3. Limitations: agree with Section 8 of the source except the omissions in M4 and m-e.
4. Map self-check: all five sentences are present and support their items; the audit item is incomplete (M3). The map's remark that Cor 12(iv) is unchanged is inaccurate (M2).
5. Build (pdflatex): exit 0 on every pass, 5 pages, 0 undefined references, 0 overfull boxes. 17 bibitems, cite keys and bibitems match one to one, same purpose as in the source. A copy with all M1-M5 texts also builds: exit 0, no undefined or overfull, 6 pages (one more; matters if there is a page limit). m-a to m-h were not compiled.
6. Wording search (novel, prove, explain, demonstrate, confirm, guarantee, ...): no promotional use found; only the headings in m-f.

## Source issues (not pursued)
Cor 4.13(iv) says "the same share" and leaves Cov(r,w)>0 to the proof although (iii) also introduces signed weights: state it in the item. The "two ways" paragraph leaves implicit that the sampler continues with the base flow below t.

## Not verified
Proofs; raw data behind the table (compared with theory.tex only); content of the cited papers (no network); visual layout of the PDF.
