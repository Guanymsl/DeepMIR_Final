DISPOSITION: ADOPT WITH FIXES

| # | Check | Result | Issues (high / medium / low) |
|---|---|---|---|
| 1 | Labels | FAIL | 5 (0 / 2 / 3) |
| 2 | Math | FAIL (core theorems re-derived and correct; problems are in assumptions and derived claims) | 7 (0 / 2 / 5) |
| 3 | Numbers | FAIL | 6 (1 / 2 / 3) |
| 4 | Overreach | FAIL | 8 (2 / 4 / 2) |
| 5 | Reproducibility | PASS | 0 |
| 6 | Hygiene | PASS | 0 |
| | **Total** | | **26 (3 / 10 / 13)** |

Each issue is counted once, under its main check.

Reviewed: worktree `expr4_math_wt`, branch `codex/math-analysis`, commits ef6b3ca and 7e20f9d. Files: `notes/math_analysis_20261222/MATH_RESULTS.md` (cited below as `MR:line`) and `expr4/math_analysis/*`.

Real-model sources, all in `expr4_phase3_wt/`:
- `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md` (REPORT)
- `notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md` (SUMMARY)
- `expr4/` code

The copies in the math worktree are identical to these, apart from line endings. The author's files were not edited.

---

## A. What was verified (no issue)

**Reproducibility (check 5).**
- Setup: `git archive 7e20f9d` extracted to a scratch folder, so the committed `results/` were not overwritten. `OMP_NUM_THREADS=4`, `CUDA_VISIBLE_DEVICES=""`.
- `python -m math_analysis.run_all` took 76 s of wall time.
- All 9 result JSONs match the committed ones to relative tolerance 1e-9, ignoring the `seconds` field.
- `pytest math_analysis/tests -q`: 11 passed in 15 s.

**Hygiene (check 6).**
- I grepped all 25 files changed in c8eb969..7e20f9d for: home and shared paths, cluster host names, local user paths, account names, e-mail addresses, password / token / key strings.
- Nothing was found.

**M1: ρ ≡ 1 and the clip never binds.** Correct, and stronger than the write-up states.
- In `expr4/algorithms/ddpo.py`:
  - `:41` forces `inner_epochs == 1`.
  - `:57–60` computes `old` with the same parameters, in the same round, before `opt.step()`.
  - `:87` computes `diff = (joint − old)/(TC)`.
  - `:90` aborts the run if `|diff| > first_pass_limit`.
- `expr4/configs/expr4.yaml:52` sets `first_pass_limit` = 5e-5 = clip_range/2. A binding clip is therefore impossible by construction: the run would abort first.
- `torch.maximum` on equal arguments splits the gradient ½/½, and the two branches have the same gradient, so the total gradient is −A∇ρ.
- The KL term matches `:93`: `.square().mean()/(2σ²)` equals w_k·MSE.

**M1 / M1.2.**
- Linear-Gaussian chain: corr_k = Φ_{k+1}σ_k/sd(R). Σcorr² = 1 − Φ_init²/Var R, so rms ≤ 1/√K. Re-derived.
- The NFT gradient is checked by autograd against the real `tnft.objective.nft_loss` (error 4e-17).
- βw̄ = 4.428e-3, β_matched = 9.03e-4, and the 9.9× gradient-norm ratio all reproduce.
- From `expr4/results/training_logs.csv`, rounds 1–150: DDPO median 0.00139, NFT median 0.0138.

**M2.**
- Feature slope: Δf/sd_f = (corr/κ²)·ΔR/sd_R, and the step share is cos = corr/κ. Re-derived.
- Shared-direction share: E|Σ_t(c e + s v_t)|² = T²c² + T s², so the share is T c²/(T c² + s²). This is a ratio of expectations, and the MC error is 1.5e-4. Values 0.893 / 0.981 / 0.991 confirmed.

**M3.**
- ΔM3 power law on (c, ΔM3) = (.3, .528), (.6, .310), (1, .196), (3, .051): OLS on the logs gives α = 1.024.
- Inverting f(x) = (1 − e^{−x})/x gives x1 = 9.49 from the c = .1 point and 16.50 from the c = 1 point. So c_crit = 0.105 / 0.061 and τ = 21 / 12 rounds, as stated.
- ΔFAD ray: 2.65 through the origin, or 0.057 + 2.50·ΔM3. Recomputed.

**M4.**
- 2.17 = √(12/(4c_4²)) with c_4 = 0.7979.
- κ_fwd = 0.795 is the mean of (t/den)² over the 50-step grid, not an integral.
- Path / terminal KL = 1.58 is in the direction required by the data-processing inequality.
- E[A²] per arm from `expr4/phase3/tables/training_stability.csv` (column `adv_e_a2`): R0 / R1 / R2 = 0.644 / 0.668 / 0.678. Per-run range 0.620–0.694.

**M5.**
- min(z1, z2) = (z1 + z2)/2 − |z1 − z2|/2 is exact.
- The population std (ddof = 0) of two values is |z1 − z2|/2. So "mean − std" is exact only with the population std; see issue L1.
- Clark's covariance formula (min version) is correct.
- E[min of the errors] = −√((1 − ρ)/π) and the extra variance (1 − ρ)(1 − 2/π)/2 were both re-derived.
- In Phase 3, R2 = `np.minimum(z_m3, z_ab)` (`expr4/ext/p3_math.py:8,97`).

**M6.**
- d/dε E[s] = Cov(s, b).
- A Gaussian prior with a linear bias shifts by κv/β.
- p*(B) > ½ ⇔ β < b_B / log((1 − p0)/p0).
- ΔFD = 2⟨δ, μ_b − μ_r⟩ + |δ|².
- All re-derived and correct.

**P0-B arithmetic.**
- [0.029/0.2, 0.067/0.1] = [0.145, 0.67].
- The 193–447× ratio is correct.
- The OU model gives τ_x = 62, x_rms = 3.3e-3 and a predicted B3 ratio √(a/2) = 0.090. These are consistent with `EXPR4_EXTENSION_MATH.md:52,94–97`.

**P1-B.**
- Residuals: 0.99^50 = .605, 0.99^100 = .366, 0.99^200 = .134.
- Ramp ratio: the closed form 1 − β(1 − βⁿ)/(n(1 − β)) equals the exact recursion sum. I derived it independently. Values .218 / .372 / .571.
- The √n ratios .280 / .466 / .683 are correct.

**Numbers checked against sources.**
- Phase 3 EMA/raw u50 is .207–.238 (9 runs). ✓
- P3E VAL20 (REPORT:237–248):
  - raw ΔM3 +.121 / +.098 / +.086;
  - EMA ΔM3 −.010 / −.007 / −.014;
  - Δcentroid −80 / −57 / −42.
  - So the slope ratios are R1/R0 = .880 and R2/R0 = .738. ✓
- P1a V20 trajectory (`p1a_val_checkpoint_table.csv`):
  - At r100: centroid 1370/1645 = 83.3 %, rolloff 80.1 %, HF 53 %. All three trip their thresholds at r100.
  - CLAP 0.161 < 0.238 first at r200.
  - M3 first falls at r200. ✓
- Other citations confirmed:
  - P1A:47 (−0.45 / −0.54 / −0.44) and P1A:92 (5,505,024 parameters);
  - INC:189 (.1–.2);
  - c-sweep FADs;
  - T13 (−1.587 / +16.186);
  - v1 centroids;
  - M7 and M5 tables, which match the JSON.

**P1-C test isolation.** Pilots A, B and C use D100 only and never test100. Each has a gate (s42 must pass before s43/s44) and stopping rules. ✓

---

## B. Issues

### HIGH

**H1. Numbers (stale numbers that change the conclusion). M4 velocity-drift ratio.** `MR:220–222`, `MR:29`.
- What is wrong:
  - The text gives γ = 1 / 10 / 100 / ∞ → 0.34 / 1.40 / 3.98 / 5.15, and concludes "需要 γ≳100".
  - These are the values from commit ef6b3ca. The committed 7e20f9d `results/m4_snr_kl.json` (`D_drift_ratio`), which I reproduced, gives 0.347 / 1.383 / 3.584 / 4.457, with a ceiling of 4.46 as γ → ∞.
  - The measured ratios are s42 10.03, s43 7.43 and s44 4.13. The model **cannot reach s42 or s43 at any γ**. Only s44 is reachable, and only with γ of a few hundred.
  - The conclusion "the model matches with γ ≳ 100" is false.
- Exact fix:
  - Replace `MR:220` with: `γ = 1 / 10 / 100 / ∞ 時：0.35 / 1.38 / 3.58 / 4.46。`
  - Replace the first sentence of `MR:222` with: `本模型在任何 γ 下最多 4.46 倍，只涵蓋 s44（4.13，需 γ 約數百）；s42／s43 的 7.4–10.0 倍超出模型上限，表示 M1-D 的輸入（串接的 ρ、等向 Adam）至少漏掉一個因素。`
  - Keep PR6 (1.70 is still correct).
  - In the summary row `MR:29`, change "需要非等向增益 γ≳100" to "即使 γ→∞ 也只到 4.5 倍，無法涵蓋 s42/s43".

**H2. Overreach. P0-B "DDPO 動得少，主因是 KL".** `MR:33`, `MR:149–150`.
- What is wrong:
  - This is a causal attribution taken from a toy per-coordinate Adam simulation whose inputs are chained approximations. ρ_NFT is the Phase 3 persistence-implied ρ ÷ 2.17, and ρ_DDPO = ρ_NFT ÷ the linear-Gaussian SNR ratio of 4.0.
  - It reverses the source's documented reading without new real-model evidence:
    - REPORT:1715 says long training fits "低 SNR 隨機遊走，不符合被 KL 綁住".
    - REPORT:1722 says DDPO's mean coefficient sits between NFT c = 1e-3 and .01, which do not brake NFT, "主因更可能是估計量的 SNR".
    - SUMMARY conclusion 5 says "KL 強度的貢獻還沒有檢驗（XM 排程中）".
  - T13 (β = 0, legacy runtime, single seed) collapsing is consistent with both readings.
  - The write-up itself names the decisive test (XM DDPO, PR3), and it has not been run.
- Exact fix:
  - Summary row: `DDPO 動得少的機制（假說，玩具 Adam 模擬推得）：KL 拉力（×0.30）可能比每步訊號弱（÷4）更重要；與 REPORT 第 4 部 §6（:1715, :1722）及 SUMMARY 結論 5 的「SNR 為主」讀法衝突，由 XM DDPO（PR3）裁決。`
  - Relabel the `MR:149` bold sentence as 【假說（模擬）】 in the same terms.
  - Change the strength to 弱–中.

**H3. Overreach (with a numbers aspect). Dose ray "−875 Hz/M3, R² 0.99999 → hack 方向與劑量無關".** `MR:27` (strength 強), `MR:190`, `MR:330`, and Pilot B at `MR:359`.

*Is the R² an artifact of 2–3 points?* Not exactly:
- The fit uses 4 points, and the centred R² with an intercept is also 0.99997. The four ratios are −877 / −871 / −872 / −882.

*It is still not evidence for the stated claim:*
1. All four points come from one seed (s42) on the same 100 prompts and noise.
   - Three of the four points are built as c1_s42 + a paired contrast (REPORT:1534–1536), so they share a term and their errors are strongly correlated.
   - Per-arm Δcentroid CIs are about ±15 % (for example, formal s43 is −876 [−1034, −735], SUMMARY:132), yet the residuals are 0.7 %. The tight fit reflects correlated measurement, not independent replication.
2. Other 1.5 runs scatter widely:
   - −592 (formal s44), −612 (c1 s44), −749 (formal s43), −1027 (LR 4e-5 s42);
   - even the same seed, trained longer, gives −599 (c1 u600) and −689 (c3 u600).
3. Two scalar projections being proportional does not establish the same direction in parameter or audio space.
4. Pilot B's success threshold (≥ −600) is already met by s44 c1, s44 formal and s42 c1 u600 with no intervention.

Exact fix:
- `MR:190`: `s42 的 4 個劑量點（其中 3 點由與 c=1 的配對對比相加而得，共享量測誤差）Δcentroid/ΔM3 = −871 至 −882 Hz（單 seed、描述性）。跨 run 範圍 −592 至 −1027 Hz（含同 seed u600 的 −599／−689），所以「方向與劑量無關」只在 s42、u200 內成立，不能推廣。`
- Summary row `MR:27`: change the strength from 強 to 中 (theorems strong; real ratio descriptive).
- `MR:330`: delete "斜率與劑量無關".
- Pilot B: see M8.

### MEDIUM

**M1. Numbers. "0.27η" and "兩者每座標步長都約 0.26η".** `MR:100`, `MR:152`, `MR:33`.
- What is wrong:
  - The logged medians are 0.0255–0.0295. With the write-up's own conversion (÷√5,505,024 ÷ 4e-5) that is **0.27–0.31η**, not 0.27η.
  - DDPO has no logged update norm (R6 is still open). The DDPO step size is simulation-only (0.256η).
- Exact fix:
  - `MR:100`: `換算每座標 rms 步長為 0.27–0.31η（9 runs，NFT Phase 3）`.
  - `MR:152`: `每座標步長：NFT 實測 0.27–0.31η；DDPO 只有模擬值 0.26η（實測待 R6）`.
  - Change the same phrase in `MR:33`.

**M2. Math (unstated assumption). "β = .04 ≈ NFT c 0.15–0.7".** `MR:125–128`.
- What is wrong:
  - The mapping divides the DDPO reference/policy gradient ratio by the NFT c = 1 ratio. This assumes the ratio scales linearly in c at equal drift.
  - The source formula is ratio ≈ 6.4c√D (REPORT:1494), and the drifts of the two runs are not matched (R5 is open).
  - The DDPO B3 ratios exist only for s43/s44. s42 failed the linearity guard and is PENDING (REPORT:1469).
- Exact fix:
  - Label `MR:128` as 【近似（數量級）】.
  - Add: `假設兩者在相近的 refdev D 下比較；若 D 不同需乘 √(D_NFT/D_DDPO)。DDPO 比值只有 s43/s44。`

**M3. Overreach. "舊文件的預測 P1.2 … 被否證".** `MR:151`.
- What is wrong:
  - REPORT §14 (:2094) says the V20 value was not found and the prediction's own falsification condition (V20 ≥ +0.30) was **not triggered**. Only the D100 EVD value (−1.587, legacy runtime, single seed) lies outside the interval.
- Exact fix: `P1.2 的預測區間很可能不成立（T13 的 D100 ΔM3 −1.587，舊 runtime、單 seed；V20 值未查到，原反駁條件未觸發）。`

**M4. Overreach. P0-C H4 "被反駁／只能否定 H4".** `MR:34`, `MR:263`.
- What is wrong:
  - The refutation uses cross-backbone Δcentroid. The write-up's own H2 row, and REPORT:1829 and :1865, say these spectral numbers are not comparable across backbones (v1 vocoder ≈ 16 kHz).
  - No parameter or velocity drift exists for v1 (R5).
- Exact fix:
  - In the `MR:263` cell: `**不支持（弱）**：v1 的 Δcentroid −937／−883／−1108、ΔM3 +.75–1.06，與 1.5 s43/s44 同量級；但跨 backbone 頻譜不可比，參數/velocity 漂移未量（R5）`.
  - In the discriminability column: `部分`.
  - `MR:34`: `現有資料不支持 H4（弱證據）`.

**M5. Numbers (precision) and Math. α = 1.02 and c_crit 0.06–0.11.** `MR:28`, `MR:168`, `MR:197–204`.
- α comes from 4 points in one seed. The c = 3 point alone has ΔM3 +0.051 [+0.029, +0.073] (SUMMARY:101). Propagating only that CI moves α to about [0.87, 1.27].
- The "equilibrium regime" reading conflicts with the data: u200 is not at equilibrium. At c = 3, ΔM3 goes .051 → .090 / .100 at u600, and at c = 1 it goes .196 → .294 (REPORT:1537–1538). The write-up notes only the c = 1 conflict.
- c_crit comes from the single-seed c-sweep, in which T07–T09 are legacy runtime (REPORT:1557–1558):
  - The run-to-run FAD SD at weak c is 2.31 (REPORT:1311), which is 0.29 of the 7.90 plateau. With that noise, the c = .1 point allows c_crit anywhere from about 0.04 to 0.8.
  - At c = 1 the three seeds give ΔFAD +.464 / +.288 / −.221, so the normalised f can be ≤ 0.
- Exact fix:
  - `MR:199`: `α = 1.02（單 seed 4 點；僅 c=3 點的 prompt CI 即給 α≈0.87–1.27；u200 尚未平衡，c=3 由 .051 長到 u600 的 .090/.100）`.
  - `MR:202` / `MR:28`: `c_crit 量級 ~0.1（單 seed、含舊 runtime；run-to-run FAD SD 2.31 使 c=.1 點只約束到 0.04–0.8）`.

**M6. Labels. Toy number written like a real one: "往 reference 移動，FAD 先降，最多降 4.6".** `MR:252`.
- What is wrong: −4.63 is a value on the toy Fréchet curve (`m6_prior_bias.json` C_frechet) in arbitrary units. It has no 【模擬】 label and sits beside real FAD numbers of similar size.
- Exact fix: `【模擬（玩具高斯，數值任意）】往 reference 移動 FD 先降（玩具中最多 −4.6），越過後再升。`

**M7. Overreach. "解釋／機制" claims from a toy model or a single seed.**
- Locations and fixes:
  - `MR:254`, "這解釋了 s42 中 ΔFAD 對 ΔM3 呈線性" → `與 s42 的線性（4 點、單 seed）一致`.
  - `MR:184`, "這是「低通」成為全 prompt 共同 hack 的機制" → `這是一個候選機制（玩具定理），與正式 test 上 100/100 prompt 的 centroid 下降（P1A:54）一致，但未直接檢驗`.
  - `MR:172`, "可由 LoRA 雙線性放大解釋" → `與 LoRA 雙線性放大的預測時間（約 round 128）一致`.

**M8. Overreach (pilot design). Success thresholds anchored to the s42 ray.** `MR:348–353`, `MR:359`.
- What is wrong:
  - "ΔFAD 比射線低 ≥ .3" uses the s42-only ray. Yet c = 1 alone spans ΔFAD +.464 / +.288 / −.221 across seeds, and c1 s44 already sits about 0.63 below the s42 ray.
  - The s43/s44 replications would therefore "pass" against the s42 ray trivially.
  - Pilot B's −600 target is inside existing seed variability (see H3).
- Exact fix:
  - Compare each pilot run only with a **same-seed concurrent λ ≡ 0 control** at matched ΔM3, and run one such control per replication seed (+1.2 GPU-h each).
  - Justify the margin against the measured c = 1 seed SD (about 0.35 FAD).
  - Pilot B: `Δcentroid/ΔM3 比同 seed control 改善 ≥ 30%`.
  - Update the GPU-h total.
- The gate, the stopping rules and test100 isolation are otherwise adequate.

**M9. Math. EMA "凸／門檻反應" inference and PR8.** `MR:288–291`, `MR:408`.
- What is wrong:
  - The linear prediction .372 × raw uses the ramp ratio, but the write-up itself notes that raw ΔM3 grew superlinearly.
  - With the actual history (≈0 to u50, .040 at u75, .121 at u100), the EMA-weighted linear-response prediction for R0 is **+0.022**.
  - The EMA already shows a systematic −0.01 at u5–u25, when 95 % of its weight is on θ0 (REPORT:258–264). Subtracting it gives **+0.012**, against a measured CI upper bound of +0.002. The gap is small, so convexity is not needed to explain it.
  - PR8 ("EMA u200 < .57 × raw u200") is also predicted by linear response plus superlinear growth in time, so it cannot test convexity.
- Exact fix:
  - Replace the `MR:288` prediction with the history-weighted value (+0.022, or +0.012 after the offset).
  - Rewrite `MR:289` as `兩種解釋（凸反應、時間超線性）目前無法區分`.
  - Re-express PR8 as: `EMA u200 ΔM3 < Σ_s w_s·raw ΔM3(s) − 0.01（用 S5 檢查點插值）`. That is the convexity test.

**M10. Labels. 【實證】 citations without line numbers, or pointing to the wrong place.**
- Wrong or missing citations and their corrections:
  - `MR:122`: the B3 ratios .029–.067 are cited to SUMMARY → they are in REPORT:1467 (B3T).
  - `MR:167`: the c-sweep is cited to "REPORT §2.2" → it is REPORT Part 4 §3, :1514–1527. Add "T07–T09 舊 runtime".
  - `MR:263`: the 1.5 s43/s44 centroids are cited to "REPORT 第 4 部 §9" → they are in SUMMARY:132, 134.
  - `MR:330`: AR is cited to "第 4 部 §6" → it is Part 4 §4, REPORT:1567–1616.
  - `MR:288`: "REPORT §5" → REPORT:237–248.
  - `MR:150`: "REPORT §14" → REPORT:1701 / :2094.
- The check requires file:line. Exact fix: apply these replacements, and add line numbers to the other section-only citations: "SUMMARY" at `MR:221` → SUMMARY:335 / REPORT:1470, and "(REPORT 第 4 部 §2)" at `MR:57` → REPORT:1453–1456.

### LOW

**L1. Math.** `MR:30`, `MR:226`.
- What is wrong:
  - std₂ is never defined. The identity needs the population std (ddof = 0) = |z1 − z2|/2.
  - The E2 spec (`NEXT_RESEARCH_PLAN_20261222.md:82`) leaves ddof unspecified. With ddof = 1 (the `torch.std` default), R2 equals E2 with k = 1/√2, not k = 1.
- Fix: `std₂ = 兩值的母體標準差（ddof=0）=|z1−z2|/2；若 E2 用 ddof=1，R2 對應 k=1/√2。`

**L2. Overreach (wording).** `MR:30`.
- What is wrong: "兩者都只能把 hack 減半" does not match the table at `MR:234`, where the neutral RM leaves 1.23/1.63 = 76 % (mean) and 1.02/1.63 = 63 % (min).
- Fix: `只能把 hack 降到 63–76%`.

**L3. Numbers.** `MR:239`.
- What is wrong:
  - In the source (`expr4/phase3/docs/offline_report.md`, table at about :150–162), AB z −0.517 is the 6 kHz value and −0.698 is the 4 kHz value. The text puts both under "LPF 6 kHz".
  - `m5_ensemble.py` `E_real` mislabels them as `AB_CE` / `AB_PQ`.
- Fix: `M3 +0.131（6 kHz）；AB z −0.517（6 kHz）／−0.698（4 kHz）`, and rename the keys in the code.

**L4. Math.** `MR:279`.
- What is wrong: under warm-up, the weights are ∝ s⁸ (density 9s⁸/n⁹, because (1 − d_s) ≈ 9/s multiplies Π d ≈ s⁹/n⁹), not s⁹. The 10 % delay and the 0.90 ratio quoted are correct for s⁸.
- Fix: replace "∝ s^9" with "∝ s^8（密度 9s^8/n^9）".

**L5. Math and numbers. P1-B prediction bands.**
- `MR:35` gives .37–.41 / .57–.60, while `MR:283` and `MR:401` give [.36, .43] / [.55, .62]. Pick one, and say whether the wider band is tolerance.
- The u50 band .22–.28 versus the measured .207–.238: 4 of 9 runs fall below the band, and .207–.217 are below even the pure ramp (.218). State this.
- Unstated assumption: the trajectory simulation has no restoring force, although Phase 3 uses c_ref = 1. If the raw drift saturates, the ratio leaves the band for reasons the model ignores. Add this to PR1's assumptions.

**L6. Math (unstated assumption). Adam isotropy.** `MR:95–108`, `MR:218`.
- What is wrong: the isotropic picture ignores LoRA's B = 0 initialisation. The A-gradients are exactly 0 at step 1, and the first logged update norm is 0.0571, which is 0.61η rms (`training_stability.csv`, row 1), not η.
- Fix: add `早期非等向（LoRA B=0 初始化）` as a stated assumption.

**L7. Numbers.** `MR:191`, `MR:412`.
- What is wrong: the 1.2 kHz upper bound uses the point estimate corr = −0.45. Its CI is [−0.67, −0.20] (P1A:47), which gives a bound of 0.8–2.7 kHz.
- Fix: quote the range.

**L8. Numbers.** `MR:240`.
- What is wrong: the slope ratios .88 / .74 come from one seed on VAL20, with ΔM3 ≈ .09–.12 and CI half-width ≈ .06. The ratio uncertainty is about ±50 %.
- Fix: add `（點估計，單 seed，無 CI）`.

**L9. Labels.** `MR:69`, `MR:264`, `MR:325`.
- What is wrong: the literature claims ("DiffusionNFT 論文無 reference 項／官方預設 1e-4", "1.5 做過 NFT post-training", the ODIN and AlpacaEval analogies) fall outside the five-label scheme and are unverified. "coordinator 轉述" is not a source.
- Fix: label them 【文獻，未核實】, or verify them against the phase3 literature review (ba88b72) and cite.

**L10. Math (strengthen M1).** `MR:45–55`.
- Fix: add the guard and the log evidence:
  - `expr4/configs/expr4.yaml:52`: first_pass_limit 5e-5 = clip/2, so the run aborts before the clip could bind.
  - In `expr4/results/training_logs.csv`, `ddpo_clip_fraction` = 0 and `ddpo_first_pass_max` = 0.0 in all 200 DDPO rounds.
- This is better evidence than the grad-norm `clip_binds` column.

**L11. Labels. Group-std SNR formula.** `MR:29`, `MR:209–212`.
- What is wrong: SNR² = PGc_G²r² is labelled a theorem, but the script's own MC (n = 2e5) shows a persistent 2.1–2.7 % gap at every P. It is an approximation.
- The MC ratio of 4×4 batch-std to 1×4 group-std is 2.04 (with between-prompt variance) to 2.12, not 2.17.
- Fix: label it 【近似（小 r）】 and write `約 2.0–2.2 倍`. This feeds ρ_NFT at `MR:133`, a 4–6 % effect.

**L12. Overreach (pilot design).** `MR:351`.
- What is wrong: the constraint "centroid ≥ .9 × Base" would penalise legitimate darkening, because the real D100 references are darker than Base (tilt −21.2, REPORT:1422 and :1427).
- Fix: anchor the constraint to the D100 reference centroid (R4), or add the reference as a lower bound.

**L13. Labels.** `MR:27`, `MR:179`.
- What is wrong: "群組正規化 PG 的期望方向是 ∇E[R]/sd(R)" is exact with the population sd. With a per-group estimated sd it holds, up to a positive scalar, only under Gaussian-linear R.
- Fix: add `（以母體 sd；組內估計 sd 時僅在高斯線性下成比例）`.

---

## C. Summary for the author

- The core derivations are sound and reproduce exactly: M1, the M2 identities, M3 sympy, M5, M6 and the P1-B closed forms.
- Three things must change before publishing:
  1. Refresh the stale M4 table. The model cannot explain s42/s43.
  2. Downgrade "DDPO 主因是 KL" to a hypothesis that XM will decide, and note the conflict with REPORT §6.
  3. Stop presenting the s42 dose-ray R² as evidence that the direction is dose-independent, and re-anchor the pilot thresholds to same-seed concurrent controls.
- The remaining items are wording, citation and precision fixes.
