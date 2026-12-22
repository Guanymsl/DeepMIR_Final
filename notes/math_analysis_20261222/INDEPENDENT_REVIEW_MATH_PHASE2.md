DISPOSITION: ADOPT WITH FIXES

Rev 2 (delta 42fe42d..393c7f1) is at the end of this file. The rev-1 text follows unchanged; its original first line is quoted here:

> DISPOSITION: ADOPT WITH FIXES  (rev 1, 42fe42d)

Scope: math track Phase 2, delta caa54b5..42fe42d on codex/math-analysis (worktree R/expr4_math_wt). That covers 6f97c34 (Q2-pre predictions plus real/drift_geometry.py) and 42fe42d (all other changes): 25 files, +14803/−28. I checked the work itself (code, committed data, git objects and re-runs), not the author's summary. Nothing in the math worktree or on the cluster was modified.
Line numbers refer to `notes/math_analysis_20261222/MATH_RESULTS.md` at 42fe42d (abbreviated MR) unless stated otherwise.
Counts: 2 high / 9 medium / 13 low = 24 issues.

## One line per check

1. **Pre-registration (6f97c34).** Partly verified.
   - Commit order holds: 6f97c34 at 18:20:11 +0800, then 42fe42d at 18:42:58.
   - The Q2-pre block (MR:455–468) is identical in both commits apart from one trailing blank line.
   - `real/drift_geometry.py` is unchanged between the two commits.
   - **Git cannot show that the predictions were written before anyone read V1D.** The script committed with the predictions globs `ext/P2_V1D_*/run`. It had already been run before 18:20, because Q2-pre quotes its DDPO output (d²/d_n² 0.75–0.77 at c_n 1.027). The committed output contains V1D s42 and s43 at r200. See M1.
2. **Gap uncertainty (q1_gap_uncertainty.py).**
   - Data are correct: 9 cells × 64 values (4 prompts × 4 clips × 4 timesteps), with one cohort hash at r200 in every cell.
   - NUMERICAL_AUDIT A3's "2 prompts" is wrong, so the author's correction is right. The B3 YAMLs have `n_prompts: 4` and `replay_prompts: 2`; the latter is the likely source of the error.
   - The paired item and cluster bootstraps are correctly implemented.
   - **The run-level inference is not sound** (H2). R04 is resampled as an independent sixth seed, although the project's own audit excludes it. And a percentile bootstrap over 3 NFT seeds understates seed variance.
   - **The conclusion contradicts the ladder** (H1).
3. **AdamW-state findings.**
   - The derivation is correct: Σm_t = Σg_s(1−β1^{T−s+1}); rms(u) = 1/√19; .227²·19 ≈ 1.
   - The MC reproduces c_n, κ̄ = .1815 and step = .2271.
   - Weight decay pulls toward 0, not toward θ0. This is mis-specified in the MC, but the effect is negligible: η·wd·T·‖A0‖ = 0.027 against d = 17.6.
   - The theorem |A| ≤ √(G−1) is correct, and population std is confirmed: the measured max is 1.732, above the 1.5 bound that sample std would give.
   - The numbers match the JSON except 7 cells that are off by about 0.5% (L1).
   - Wording problems:
     - The 24% shortfall is attributed to KL (M2).
     - "NFT c=1 does not shorten at all" cannot be identified from the data (M3).
     - The V1D "heavier tail" explanation is contradicted by the author's own MC (M4).
   - "Pure noise" is acceptable with caveats (L6). "LoRA bilinear falsified" meets the 否證 bar, because the measured ‖ΔW‖² points the opposite way. "Isotropic KL contradicted" meets the bar only for k = 26.9 (M2).
4. **Ladder (q1_ladder.py).**
   - There is no fit/test leakage in the code: the fit uses s42 r200 only, and L7's p comes from the s42 trajectory only.
   - L2b and L4 both have 2 fitted constants.
   - **L4 is algebraically identical to L2b on all 15 DDPO rows.** Every DDPO run has d² < d_n², so the coherent term is clipped to 0 and a_n equals a_DDPO. The "kept" decision therefore rests on 4 NFT early-round rows, under a rule written after hand calculations (M5).
   - L3 is a straw man (M6).
5. **Scorecard and V1D.**
   - The downgrade is applied in the text (MR:612) but not in the verdict cell (MR:601).
   - The alternative column's V1D predictions also missed 2/2, and that is not recorded.
   - The v1 NFT cosine cell is unscored (M7).
6. **Q3.** The endpoints are sensible, and the decision not to gate on CLAP is right. But NONINF and the transfer flags are point-estimate rules (M9). The random-direction probe does not uniquely separate the two KL hypotheses, and as specified it is underpowered (M8).
7. **Reproducibility.** Run from `git archive 42fe42d` in a scratch directory with OMP_NUM_THREADS=4 and CUDA_VISIBLE_DEVICES="":
   - `q1_gap_uncertainty.py` matches the committed JSON exactly (every float within ≤1e-12 relative; 28.6 s).
   - `q1_ladder.py` matches exactly (1173 floats; 29.3 s).
   - pytest passes 15/15 (21 s) when `temporal_nft/` from the same commit is present; without it, the Phase 1 test `test_nft_gradient_matches_real_loss` fails (L13).
   - Torch ran without trouble on CPU.
   - `drift_geometry.py` and `extract_b3.py` need the lab checkpoints and B3 JSONs, so I did not re-run them. The committed `real/data/` are their inputs.
8. **Hygiene.** Clean. Across all added lines there are no credentials, account names, home paths, shared paths, cluster host names, `C:/`, app-data paths or e-mail addresses. The only hits are relative run directories `ext/R03_nft_rep5090/...` and `ext/R04_ddpo_rep5090/...`; these are existing project directory names that refer to the GPU model, not a host.

Verified positives, with no change needed:
- KL-weighted reversal (MR:591): ratios are 0.90 / 0.64 / 0.41, against unweighted 10.9 / 6.9 / 3.3, and κ43/κ4 = 70.6.
- Every number in the per-timestep shares and ratios (MR:584–590).
- Every number in the ladder table, the L4h band, the L7 p, L3 10^3.98–10^5.0, and L2b a_NFT/a_DDPO = 48.5.
- The same-seed NFT–DDPO cosines −.0079 to −.0017, and the replicate cosines .906 / .664 / .51–.71.

## High

**H1. The Q1-0 conclusion "Phase 1 的模型沒有被證明不足" contradicts the ladder.** Locations: MR:503, MR:32, MR:230.
- The 4.46 ceiling is the γ→∞ limit of M1-D with k_DDPO = 26.9 (MR:227).
- The Phase 2 ladder discards exactly that model (L1, MR:519). The k-based walk shrink is .149 against .743–.762 measured (5 seeds, range 2.6%), and the predicted DDPO d is 7.96 against 17.46–17.68.
- When a model's mechanism input is contradicted by parameter-level data, its ratio ceiling is no longer a meaningful target. Saying the model is "not shown insufficient" at the summary level (MR:32) misleads.

Replace MR:503 with:
> 2. **run 層級差距無法裁決 4.46**（小樣本 t 區間見下一條）。但 4.46 是 M1-D 在 $k_{DDPO}=26.9$ 下的上限，而 Q1 的 L1 參數距離檢查顯示這個 $k$ 與資料不符（漫步收縮預測 .149，實測 .743–.762；預測 DDPO $d=7.96$，實測 17.46–17.68）。**所以 Phase 1 模型的比值上限沒有被 run 層級差距否證，但它的機制輸入（等向 KL 拉力 $k=26.9$）被參數層級資料否證；「缺失因素」的問題改寫為：M1-D 的哪個輸入錯了（見 Q1、Q2）。**

In MR:32, replace `**與上限重疊，模型未被證明不足**` with:
> **run 層級比值無法裁決上限；但上限所依據的 M1-D 等向拉力 $k=26.9$ 已被 Phase 2 參數層級資料否證（Q1 L1）**

In MR:230, replace the bold sentence with:
> **Phase 2 Q1-0：run 層級差距的不確定度太大，無法裁決 4.46（依 NUMERICAL_AUDIT 排除 R04；小樣本 t 區間 [2.5, 19.1]）；但 Phase 2 Q1 的 L1 檢查顯示本模型的 $k_{DDPO}=26.9$ 與實測參數距離不符，所以本模型的機制已被否證，比值上限不再是有效的檢驗對象。**

**H2. The run-level bootstrap is unsound: R04 is treated as an extra seed, and a 3-seed percentile bootstrap is used.** Locations: MR:498, MR:503; `q1_gap_uncertainty.py:121–134`.
- (a) **R04 is a same-seed replicate of DDPO s42**, so it is not an independent seed. Its own B3 cell failed the linearity check (.107 > .05). NUMERICAL_AUDIT_2026-12-20 already fixes the rule ("B3 主要分析 | R04 依 A2/C1 排除，照原樣；fp32 修正版另列一列"). Despite that, `ds6 = rng.choice(dd + ["ddpo42R04"], 6)` resamples it as a sixth independent DDPO seed. MR:503 then uses "含 R04 時大幅重疊" as support.
- (b) With 3 NFT seeds there are only 10 distinct resamples, and the bootstrap variance is too small by a factor of 2/3. So "[4.4, 10.6], P(<4.46) = 2.9%" is not reliable, and a bootstrap proportion is not a probability. Recomputing on the committed per-run Y values: the Welch t interval on the log scale (NFT log-sd .451, DDPO log-sd .175, df 2.4) gives a ratio of geometric means of **6.9 [2.5, 19.1]**, with a one-sided t P(<4.46) of **.11**.

Replace the MR:498 line with:
> run 層級：3 個 NFT seed / 5 個 DDPO seed（依 NUMERICAL_AUDIT 的既定規則排除 R04：同 seed replicate，且其 B3 linearity FAIL .107）。seed＋bank 的 bootstrap 給 7.3 [4.4, 10.6]，但 3 個 seed 的 bootstrap 會低估 seed 間變異（只有 10 種重抽組合），所以以 log 尺度的小樣本 Welch t 區間為準：幾何平均比 **6.9 [2.5, 19.1]**。（敏感度分析：若把 R04 當作第 6 個 run，bootstrap 給 3.8 [1.1, 10.1]；R04 不是獨立 seed，不列入結論。）同 seed 比值的幾何平均 6.3 [5.6, 7.1]（只含 bank 抽樣，不含 seed 變異）。

In MR:503, delete "不含 R04 時剛好擦到（下緣 4.37），含 R04 時大幅重疊" (it is superseded by the H1 text).

In `q1_gap_uncertainty.py`, add the t interval and relabel. Replace the `label` string (line 155) with:
> "REAL (paired bootstrap over the fixed bank; descriptive). Seed-level resampling with 3 NFT seeds understates between-seed variance; the primary run-level interval is the log-scale Welch t interval. R04 is excluded by the NUMERICAL_AUDIT rule (same-seed replicate, B3 linearity FAIL) and appears only as a sensitivity row."

## Medium

**M1. V1D pre-registration timing cannot be verified by git.** Locations: MR:455, MR:607.
- The only evidence for "計分在 commit 6f97c34 之後才看結果" (MR:607) is the author's own statement.
- The plan committed at 16:00 (NEXT_RESEARCH_PLAN) still listed V1D ×3 as queued.
- By 18:42 the committed slim JSON has V1D s42/s43 at r200 and s44 at r150. That is consistent with s42 finishing before 18:20.
- A run of the V1D-globbing script happened before 18:20, because Q2-pre quotes c_n 1.027 from it.
- Evidence against peeking: κ̄ missed in 2/2 runs, against the author's preferred column.
- XM and REG are unaffected: their directories did not exist yet.

Replace MR:607 with:
> - **V1D 部分計分。** 時間順序只部分可驗證：git 只證明 6f97c34（18:20:11）早於 42fe42d、且預測未改；但 6f97c34 的 `drift_geometry.py` 會 glob `P2_V1D_*`，且在 18:20 前已執行過（Q2-pre 引用其 DDPO 輸出）。V1D r200 checkpoint 的建立時間與該次 `drift_geometry.json` 的寫入時間【待補：實驗室唯讀 `stat`】。在補上之前，V1D 計分標為「預註冊時間未獨立驗證」。

**M2. The 24% shortfall is attributed to KL, and the isotropic-pull falsification is scoped too broadly.** Locations: MR:563–565, MR:598, MR:36.
- The 【實證】 header says "KL 只把 DDPO 的漫步縮短約 24%", yet MR:565 says the source has not been identified. The measurement is d²/d_n² = .743–.762; assigning it to KL is an inference.
- The evidence contradicts M1-D's k = 26.9. It does not contradict isotropic pulls in general. A rough AR(1) estimate, (1−e^{−2aT})/(2aT) = .75, needs a per-step pull about 11× weaker than M1-D's (.149 ⇒ 2aT ≈ 6.7). So a weak isotropic pull reproduces .75.
- Non-KL candidates are not excluded: inactive or eps-dominated coordinates (see M4), and anti-correlated noise from any curvature.
- Note: XM DDPO (β/44) is a direct test of the attribution. Q2-pre predicts d ∈ [19.5, 21.9] if KL causes the shrink; d ≈ 17.6 would point to a non-KL source.

Replace the MR:563 header with:
> **【實證】DDPO 的漫步比 AdamW 白雜訊地板短 24–26%（$d^2/d_n^2$ = .743–.762），來源未識別；M1-D 的等向拉力（$k=26.9$）會縮到 15%，與資料不符。** 較弱的等向拉力（約 M1-D 的 1/11）即可產生 .75，未被排除；KL 只是候選之一（另見非活動座標，Q1-A V1D 註）。XM DDPO 的 $d$ 可直接檢驗：若 $d$ 仍約 17.6，24% 不是 KL 造成。

Rename the MR:598 row label to "KL 拉力（M1-D 等向版本，$k=26.9$）" and append to its evidence cell: "（較弱的等向拉力未被排除）".

In MR:36, replace "M1-D 的「等向 KL 拉力」輸入與資料不符" with:
> M1-D 的等向 KL 拉力強度（$k=26.9$）與資料不符（較弱的等向拉力未被排除）

**M3. "NFT c=1 … 總漫步卻完全沒有縮短" cannot be identified from these data, and the 225× comparison uses absolute coefficients.** Location: MR:563 (second sentence).
- d²/d_n² = 1.16–1.18 is the sum of a coherent part and a noise part. A shrunken noise walk can be hidden by coherent drift: segment cosines reach .29, and the run's displacement has cosine .51–.71 with the same-seed c1e-4 run.
- Under AdamW, what counts is the reference gradient relative to the other gradient components. The policy-gradient rms of NFT c=1 is 6–9e-6, against 1.1e-6 for DDPO, so the effective ratio is well below 225×.

Replace with:
> NFT c=1 的 reference 係數（以 matched-strength 換算）是 DDPO 平均 KL 權重的 225 倍，但其 $d^2/d_n^2=1.16$–$1.18$ 混有相干分量（相鄰段 cos 到 .29），雜訊部分是否縮短**無法從現有資料分離**；且 AdamW 下有效拉力取決於 reference 梯度相對 policy 梯度的比例（NFT c=1 的梯度 rms 為 DDPO 的 5–8 倍），不是係數本身。

**M4. The V1D κ̄ explanation ("更重尾，t3 .174") contradicts the author's own MC, and an alternative fits better.** Location: MR:612.
- None of the simulated noise variants gives κ̄ below .175: t3 .1753, lognormal .184, timestep mix .178. V1D is at .127 and .143.
- The slim JSON shows median/mean |u| of .65 and .53 for V1D. The figures are .79 for 1.5 DDPO and .845 for Gaussian u. That indicates a large mass of near-zero updates.
- A fraction f of inactive coordinates predicts κ̄ = (1−f)·.181 and d²/d_n² ≈ 1−f. For V1D s42, f ≈ .25 from κ̄/step gives d²/d_n² ≈ .74, against .719 measured. For s43 the fit is poor (.61 against .854), so this is a hypothesis, not a finding.
- This is exactly the kind of negative result to turn into a question. It can be checked cheaply on CPU from the existing state.pt files, for each module: the fraction of coordinates with √v̂ < 10·eps or |u| < .01.

Replace the second sentence of MR:612 with:
> 偏離方向是比白雜訊還低。現有 MC 的所有雜訊變體（t3 .175、lognormal .184、timestep 混合 .178）都到不了 .127–.143，所以**這個偏離目前無法解釋**。checkpoint 的 |u| 中位數／平均為 .53–.65（1.5 DDPO .79，高斯 .845），顯示大量近零更新。【假說】一部分座標幾乎不更新（梯度 ≲ eps 或結構上為零），它同時壓低 $\bar\kappa$ 與 $d^2/d_n^2$（s42 粗估相符、s43 不符）。待以既有 state.pt 逐模組統計 $\sqrt{\hat v}<10\epsilon$ 的比例（CPU）。這個假說也是 1.5 DDPO 24% 收縮的非 KL 候選。

**M5. L4 is identical to L2b on every DDPO row, so "two shared constants unify both methods" overclaims.** Locations: MR:524, MR:532–534; `q1_ladder.py:240–256`.
- All 5 DDPO test runs (and the fit run) have d² < d_n². So `decomp` returns d_c = 0, and Y_DDPO = a_n·d² with a_n = Y_DDPO42/d²_DDPO42, which is L2b's a_DDPO. The JSON shows identical ln errors on all 15 DDPO rows.
- L4 therefore differs from L2b only on NFT. Of the two primary NFT rows, s44 is worse (|.110| → |.142|). The secondary gain (.804 → .673) comes entirely from 4 NFT rows (s43/s44 at r50/r100), and s44@50 is still off by a factor of 6 (ln −1.78).
- L2b puts 2/6 test r200 predictions inside the bank CI; L4 puts 1/6.
- The retention rule was written after hand calculations of exactly L2b and L4 (MR:515).

Replace the MR:532 line and its first sub-bullet with:
> - **【近似＋實證】** L4 對 DDPO 與 L2b **代數上相同**（所有 DDPO run 的 $d^2<d_n^2$，相干項被截成 0，$a_n$ 就是 DDPO 自己的敏感度），所以 L4 的新內容只有一句可檢驗的話：「NFT 的雜訊部分有 DDPO 的敏感度」。它的保留只靠 4 列 NFT 早期資料（s43／s44 的 r50、r100），且保留規則是在手算 L2b 與 L4 之後才定的；應讀成「與資料相容的重新參數化」，不是兩法的統一機制。
>   - 「DDPO 的大參數距離幾乎全是 AdamW 雜訊漫步」這一點，可由 $d^2/d_n^2$ 與 $\bar\kappa$ 獨立檢驗（下節），不靠 $Y$；

Add to MR:534: "（L2b 有 2/6 個測試 run 落在 bank CI 內，L4 為 1/6）".

**M6. L3 is a straw man, and the requested gradient-covariance model was not built.** Locations: MR:523, MR:601; `q1_ladder.py:225–237`.
- "SGD scaling" cannot hold for an AdamW run by construction: Adam's update does not depend on gradient scale. The 10^4–10^5 gap therefore falsifies a model nobody proposed.
- The model that was asked for (stochastic, with gradient covariance) needs Adam preconditioning: heterogeneous per-coordinate SNR and cross-coordinate noise covariance. L4 assumes white, isotropic noise with SNR 0.

In MR:523, replace the decision cell `捨棄（否證）` with:
> 不適用（AdamW 的更新與梯度尺度無關，結果由構造決定）；**含梯度共變異且經 Adam 預條件的隨機模型尚未建立**

In MR:601, replace "SGD 模型差 $10^4$–$10^5$；" with:
> （SGD 尺度模型在構造上不適用）；

**M7. The scorecard does not apply the scoring rule completely.** Locations: MR:600–601, MR:609–612.
- (a) Q2-pre says that if ≥ 2 runs in a column miss, the hypothesis drops one level. MR:612 applies this, but MR:601 still reads **支持**.
- (b) The Q2-pre alternative column for V1D ("v1 梯度帶有較多相干訊號：κ̄ > .25 且 d²/d_n² > .9") also missed in 2/2 runs on both quantities (κ̄ .127/.143; d²/d_n² .719/.854). This is not recorded.
- (c) The V1D cell "與 v1 NFT 位移的 cosine |·| < .02" is unscored, because each V1D run is alone in its θ0 group.

In MR:601, replace the verdict with:
> **部分支持**（參數距離；依 V1D 計分降一級：$\bar\kappa$ 2/2 未命中）；對 $Y$ 的預測力與 L2b 相同

In the MR:600 V1D cell, append:
> ；Q2-pre 的「v1 相干訊號較多」預測（$\bar\kappa>.25$、$d^2/d_n^2>.9$）2/2 未命中 → 不支持

After MR:610, add:
> - 「與 v1 NFT 位移 cosine」一格未計分（V1D 與 v1 NFT 的 checkpoint 不在同一個 θ0 群組，`drift_geometry` 沒有算），待補。

**M8. The random-direction probe does not uniquely separate the two KL hypotheses, and as specified it is underpowered.** Location: MR:638–643.
- Y_rand > Y_DDPO would also follow if DDPO's gradient-noise covariance avoids output-sensitive directions for reasons unrelated to KL (score-weight concentration at low t, Jacobian structure).
- Y_rand < Y_DDPO is also possible (noise concentrated in the Jacobian span). That outcome would argue against a dominant subspace pull, but the probe leaves it unspecified.
- With k ≈ 60–70, one random draw has a CV of about .17. The probe needs ≥ 5 draws, per-module norm matching (DDPO module PR is 137–157 of 192), and a numeric decision rule.
- Isolating KL requires pairing with XM DDPO (β/44): the subspace hypothesis predicts that XM's Y rises toward Y_rand.

Replace MR:642–643 with:
> - 預測與判讀（數字門檻先定）：≥ 5 個隨機方向（逐模組範數與 A/B 比例都對齊 DDPO s42），以 bank $Y$ 的平均比 $Y_{rand}/Y_{DDPO}$ 判讀：落在 [0.8, 1.25] → 與 L4（DDPO = 等向雜訊）一致；> 1.5 → DDPO 位移避開敏感方向（KL 子空間拉力**或**梯度雜訊本身的非等向，需要 XM 區分：子空間假說預測 XM DDPO 的 $Y$ 升向 $Y_{rand}$）；< 0.67 → DDPO 雜訊集中在敏感方向，不支持子空間拉力為主。
> - 這一項本身不能單獨分開兩個 KL 假說；它提供 XM 判讀所需的「等向基準敏感度」。

**M9. The Q3 NONINF and transfer checks are point-estimate rules, so the stop decisions will be driven by noise.** Location: MR:619–637.
- A single-seed pilot set against one same-seed control has no interval for NONINF. As written, "不得比對照更低" has zero tolerance.
- For comparison, the replicate spread on the same seed is ±14% in Y, and FAD on 100 clips is noisy.

After MR:631, add:
> - 判定方法：NONINF 以 D100 上的 prompt-cluster bootstrap（B = 2000）單側 95% 上界 ≤ 邊界為準；「不得比對照更低」改為「單側 95% 下界不低於對照的 −5%」；轉移檢查同樣以區間判定，點估計只報告。

## Low

- **L1.** Table cells do not match the committed JSON. They appear to use c_n ≈ 1.040.
  - MR:546: 6.26 → 6.29.
  - MR:547: 5.61 → 5.64.
  - MR:545: .757 → .762.
  - MR:550: 2.45 → 2.46.
  - MR:609: .715 → .719.
  - MR:610: .849 → .854.
- **L2.** MR:562 says "小 10–70 倍 … 大 2–4 倍". Replace with "小 9–73 倍 … 大 1.6–4.9 倍（r200 單一時刻的 Adam 狀態）".
- **L3.** MR:612: "t3 的 MC 值為 .174" → ".175". This is moot if the M4 text is adopted.
- **L4.** MR:573 says "梯度的重尾只能來自 score 的 timestep 尺度". Replace with "梯度的重尾可能來自 score 的 timestep 尺度或樣本間的 score 大小差異（timestep 部分已含在 L4h，無影響）".
- **L5.** MR:579: after "≈70", add "（CV 由 5 個值估計；ddof=1 時 CV .18、k ≈ 61；95% CI 約 k ∈ [7, 170]）".
- **L6.** MR:558 should not have 【實證】 on a claim of identity. Replace "DDPO 的參數漂移就是雜訊地板" with "DDPO 的參數漂移與 AdamW 雜訊地板一致（短 24–26%，見下）". Also add to MR:560: "單一 checkpoint 的 $\bar\kappa$ 取決於最後約 10 輪的梯度尺度；5 seed 的 .165–.222 遠大於白雜訊抽樣誤差，應與 MC 每個實現的分布（含每輪尺度變異）比較".
- **L7.** MR:486 says "R04 由單一 item … 主導". Replace with "R04 由少數 item 主導（前三大 .674／.249／.122 佔 82%；r100 時最大值只有 .005）；R04 的 B3 cell linearity FAIL（.107 > .05），fp32 重驗 PENDING（NUMERICAL_AUDIT）".
- **L8.** MR:580 says "PR6 檢驗：命中". Replace with "PR6 檢驗：參數部分命中（預測約 1.7 倍，實測 2.1–3.1 倍，否證條件 < .5 倍）；velocity 部分不是新預測（Phase 1 已知），且 s42（10.9）與 s44（3.3）落在 4–10 之外".
- **L9.** MR:36 still says "DDPO 只有模擬值 $0.26\eta$". Replace with "DDPO r200 checkpoint 的 Adam 狀態步長 .215–.289η（Phase 2 Q1-A；定義與 NFT 的 log 平均步長不同）".
- **L10.** Q2-pre states c_n = 1.027; the scoring uses 1.035. Add a line after MR:608: "Q2-pre 寫的 $c_n(200)=1.027$ 來自較早的 MC；計分用 1.035，$d_n$ 由 24.11 變 24.21，不改變任何命中／未命中".
- **L11.** MR:515 and `q1_ladder.py:10`: the docstring says "written before the rung comparison was run". Append "(after rough hand calculations of L2b and L4; not fully blind)" so the code matches the write-up.
- **L12.** MR:474: add "（A3 的「2」可能來自 B3 YAML 的 `replay_prompts: 2`；`n_prompts` 為 4）". Also propagate the correction to NUMERICAL_AUDIT_2026-12-20.md in its own worktree, which is outside the math track.
- **L13.** MR:645–653: add "pytest 需要同一 commit 的 `temporal_nft/`（Phase 1 的 NFT loss 測試會 import）".

## What I did not verify

- Cluster-side timestamps for V1D (M1). I was not allowed to touch the cluster.
- I did not re-run `drift_geometry.py` or `extract_b3.py` against raw checkpoints. I checked the committed data for internal consistency only, e.g. that the per-item means equal the per-(prompt, timestep) table, as the test asserts.
- The XM and REG predictions are still pending, so they could not be scored.

---

## Rev 2: delta 42fe42d..393c7f1 (one commit, 19:21:05 +0800, 19 files)

Line numbers refer to MATH_RESULTS.md at 393c7f1 (abbreviated MR2). Nothing in the worktree was edited; the cluster was not touched.
Rev-2 disposition: **ADOPT WITH FIXES**. 0 high / 5 medium / 5 low (new issues N1–N10). All 24 rev-1 issues are fixed.

### One line per check

1. **The 24 rev-1 issues: 24/24 fixed. None was fixed wrongly.**
   - H1: MR2:32, :230 and :503 now use the replacement text.
   - H2: Welch interval added (`welch_log_t`); R04 relabelled as sensitivity only; the bootstrap P is described as a proportion, not a probability.
   - M1: timestamp evidence added.
   - M2, M3: replacement text adopted.
   - M4: replacement text adopted, then followed up with a new probe.
   - M5: the decision is now "KEPT PROVISIONALLY", with the 15 identical DDPO rows recorded in the JSON.
   - M6: L3 marked as a straw man; L3b added.
   - M7: all three parts (a, b, c) fixed.
   - M8: adopted; cost is now 0.5 GPU-h.
   - M9: adopted.
   - L1–L13: all applied; the table cells now match the JSON.
   - However, the text added under M2 and M4 brings in new overclaims about the eps result (N2, N3).
2. **Q1-A3 / L3b (the eps hypothesis).** Substantively sound, and the most important new result. The framing and precision claims need fixes (N1–N4, N6, N7).
   - Probe (`real/adam_state_probe.py`):
     - bias correction is v̂ = exp_avg_sq/(1−β2^t) with t = the saved step (200 at r200), and m̂ is corrected the same way;
     - eps is read from param_groups (1e-8 in all 19 runs);
     - u = m̂/(√v̂+eps), which matches PyTorch AdamW;
     - read-only, and the JSON contains no paths.
   - Every probe figure quoted in MR2:592–600 matches the JSON:
     - 1.5 DDPO: <10eps in 40.5–42.8%, <eps in 1.9–2.6%, |u|<.01 in 3.2–4.3%, shrink .68–.71 → .79–.80, 151–160 of 384 tensors mostly below 10eps;
     - V1D: 50–58% below 10eps;
     - NFT c1e-4: 0.1–4.3%;
     - within-matrix 95–96% for A/cross k and A/cross v, against 2–4% for A/self o and v.
   - Circularity: L3b has no fitted constant, and v̂ summarises the optimizer's gradient inputs, not its output, so the test is legitimate. But it is a **within-run consistency check of the pure-noise mechanism**, not an out-of-sample prediction. "所有 run 都是測試資料" overstates it (N2).
   - "9 noise-dominated runs": the code selects by method (`ddpo*` or `V1D`), not by outcome, and keeps the failing V1D runs, so it is not a post-hoc subset. But the 6 "1.5 runs" are 5 seeds plus 1 same-seed replicate (R04), and pooling hides the split between 1.5 DDPO (.010) and V1D (.09–.39) (N7).
   - The κ̄ "bound" is not a strict bound and does not test anything. The point prediction should be used instead (N3).
   - The 【定理】 is true for the gradient-to-update map under conditions that are not stated (N4).
3. **M1 timestamps.** "非乾淨預註冊" and "未獨立驗證" are right. "叢集紀錄支持" is slightly generous (N5).
   - With clock skew δ = cluster − laptop ∈ [−0.8, +8.8] s, the first output containing V1D (10:20:07 cluster time) was written **3.2–12.8 s before** the commit at 10:20:11. That is strictly before, not "at most 13 s before".
   - The V1D s42 and s43 r200 checkpoints existed 81 and 34 minutes before the commit.
   - I checked the other channels I could reach locally. `train_variant.py` logs no parameter distance, and FIGS_V1D reads only spectral statistics files. I found no alternative channel to d or κ̄.
   - 6f97c34 is not on any remote, so there is no server timestamp.
4. **Welch interval.** Recomputed independently: 6.944 [2.528, 19.077], df 2.368, NFT log-sd .450, DDPO log-sd .175, one-sided P(<4.457) .1123. All match.
5. **New overclaims.**
   - The scorecard eps row is correctly marked post hoc and unscored, and KL is explicitly not excluded (MR2:608, :627).
   - Four places present the post-hoc eps account as an established explanation or prediction, including the summary row: MR2:36, :564, :607, :649 (N2).
   - The headline "6 個 run 全在 ±2% 內" depends on an inconsistent normalisation (N1).
6. **Reproducibility.** `git archive 393c7f1` with `temporal_nft/`, OMP_NUM_THREADS=4, CPU only:
   - `q1_gap_uncertainty.py` matches the committed JSON exactly (263 floats);
   - `q1_ladder.py` matches exactly (1337 floats, L3b included), and its decisions print as committed;
   - pytest: **16/16 passed** (14 s);
   - the re-run of m1–p2 changed only `seconds`.
   - `adam_state_probe.py` needs lab state.pt files and was not re-run. Its JSON is internally consistent with drift_geometry: same runs, step 200 at r200 (s44 at r150 on the d side), eps 1e-8.
7. **Hygiene.** Clean. The added lines and the 30 k-line probe JSON contain no credentials, accounts, absolute paths, host names or e-mail addresses. The lab job number appears only in the coordinator's message, not in the files.

### New issues

**N1 (medium). L3b's agreement claim mixes two normalisations; the "±2%" precision is not supported.** Locations: MR2:524, :564, :602; `q1_ladder.py` L3b block.
- d_n² uses c_n from `adam_noise_mc`, which drives AdamW with gradients of 1e-6 and eps 1e-8. That floor therefore already contains an eps shrink of φ_MC = (1/1.01)² = .9803.
- The eps-free prediction is E[φ_i]/φ_MC, not E[φ_i].
- After this correction the 6 DDPO runs predict .766–.777 against .743–.762 measured. That is **over-prediction in every run, by 0.6–3.8%** (s45 +3.8%, s43 +3.0%), not "全在 ±2% 內".
- Two further biases of a few percent remain. The r50–r200 quadrature leaves out steps 1–49, where φ is lowest (r50 is already .68–.71), so the average is biased high. The v̂ lag from rising gradient scale (1.0–1.8×) pushes the measurement up.
- So the agreement holds at the level of a few percent and is robust. The precision is not meaningful.
- The consistent over-prediction leaves room for an additional shrink of up to about 4% from KL or anything else. That is a useful bound to state.

Replace the MR2:602 bullet with:
> - 1.5 DDPO 的 5 個 seed＋1 個 replicate：未校正預測 .751–.762，實測 .743–.762。白雜訊 MC 的 $c_n$ 本身含 eps 收縮 $(1/1.01)^2=.980$（MC 梯度尺度 1e-6），校正後預測 .766–.777，6 個全部偏高 0.6–3.8%。另有兩個同量級、方向相反的近似誤差（r50–r200 四點平均漏掉 φ 最低的前 49 步；$\hat v$ 落後）。所以吻合程度是「幾 %」，留給 KL 或其他額外收縮的空間約 ≤ 4%。

In MR2:564, replace "預測 .751–.762（6 個 run 全在 ±2% 內）" with:
> 預測與實測相差幾 %（校正 MC 的 eps 後 6 個 run 全部偏高 0.6–3.8%）

In `q1_ladder.py`, divide `pred_d2_over_dn2_pure_noise` by `(1e-6/(1e-6+1e-8))**2`, or compute c_n with eps = 0, and report both.

**N2 (medium). The post-hoc eps account is presented as a prediction, or an established explanation, in the summary row and three other places.** Locations: MR2:36, :564, :590, :607, :628, :649.
- It is a no-fit, within-run consistency check, proposed after review item M4 and not pre-registered. It is not an out-of-sample forecast.
- Its genuine test is XM, which currently has only a soft prediction: "d 約 17.6".

Replacements:
- MR2:36: replace "這 24% 的收縮可由 AdamW 的 eps 無擬合地解釋（見 Phase 2 Q1-A3）" with:
  > 這 24% 的收縮與 AdamW 的 eps 一致（審查後事後提出的無擬合機制檢查，1.5 DDPO 吻合到幾 %；未預註冊，XM 待檢驗；見 Phase 2 Q1-A3）
- MR2:590: replace "這個式子沒有擬合常數，所有 run 都是測試資料。" with:
  > 這個式子沒有擬合常數；但 $\hat v$ 與 $d$ 來自同一個 run，所以這是 run 內的機制一致性檢查（純雜訊＋平穩尺度），不是樣本外預測。
- MR2:564: replace "所以這 24% 不需要任何拉力即可解釋" with:
  > 所以這 24% 在幾 % 的近似誤差內不需要拉力即可解釋（事後提出）
- MR2:607: replace "有了無擬合、跨 6 個 run 吻合的非 KL 解釋" with:
  > 有了事後提出、無擬合、在 5 個 seed＋1 個 replicate 上吻合到幾 % 的非 KL 機制
- MR2:628: replace "無擬合預測" with "無擬合一致性檢查".
- MR2:649: replace "同一機制也無擬合地解釋了 1.5 DDPO 的 24% 收縮" with:
  > 同一機制也與 1.5 DDPO 的 24% 收縮一致（事後）

Before any XM checkpoint is read, add and commit a separate prediction block, and push it to the remote at once so it gets a server timestamp:
> eps 假說對 XM DDPO（s42–44）：(a) $d^2/d_n^2$ 與自身 $\overline{E_i[\phi_i]}/.980$ 相差 ≤ 5%；(b) 殘差比（實測／eps 預測）與 formal 的 .96–.99 相差 ≤ .03；(c) 若 $\overline{E_i[\phi_i]}$ 與 formal 相差 ≤ 5%，則 $d\in[16.9,18.4]$。KL 主導假說：$d\in[19.5,21.9]$（Q2-pre）。

**N3 (medium). The κ̄ "upper bound" is not a strict bound and tests nothing. A point prediction exists and should replace it.** Locations: MR2:589, :604, :649.
- Under pure noise, E|u_i| ≈ .181·√φ_i, so the prediction is κ̄ = .181·E_i[√φ_i]. By Jensen, .181·√(E[φ]) only sits above that prediction; it is not a bound on the measurement.
- A measured value below it confirms nothing.
- The quantity is also exceeded where s² ≤ 0: DDPO s46 has κ̄ .165 against .162, with s² −.005.
- Estimating E[√φ] by log-interpolating the stored √v̂ quantiles (this reproduces the stored E[φ] to within .005) gives point predictions of **.134 / .138 for V1D against .127 / .143 measured** (within about 5%), and .161 for 1.5 DDPO against .165 (s46) and .170 (s42). That is a real no-fit check and stronger than the "bound".
- Not all low κ̄ is explained:
  - P2_Q4_modern_highstrong_s42 has κ̄ .135 against a predicted ~.179, with only 5.8% of coordinates below 10eps;
  - V1D's κ̄ over active coordinates only (√v̂ > 10eps) is .16, below .181.

Replace the κ̄ sentence in MR2:604 with:
> 純雜訊下 $\bar\kappa$ 的點預測為 $.181\,E_i[\sqrt{\phi_i}]$（$.181\sqrt{E_i[\phi_i]}$ 只是它的 Jensen 上包絡，不是實測的上界）：V1D 約 .134／.138（實測 .127／.143），1.5 DDPO 約 .161（實測 .165–.222，超出部分與正的 $s^2$ 相符，但 s46 的 $s^2\le0$ 仍高 2%）。未解釋：NFT modern s42 的 $\bar\kappa$ .135（預測約 .179，非活動座標只有 5.8%），以及 V1D 活動座標的 $\bar\kappa$ .16 < .181；所以 eps 不能解釋所有低於白雜訊的 $\bar\kappa$。

Make the same change in the MR2:589 formula, using `≈ .181 E_i[√φ_i]`. Add `E_i[sqrt(phi_i)]` to the probe's `summarize` output so the estimate is exact rather than interpolated.

**N4 (medium). The 【定理】 at MR2:587 is true only for the gradient-to-update map, and its conditions are not stated.**
- E‖Δθ‖² = ΣE[Δθ_i²] is an identity; the content of the statement is what determines each term.
- Given the gradient sequences, AdamW's Δθ_i depends only on coordinate i's own sequence. Decoupled weight decay is elementwise, and bias correction uses the shared step.
- One condition is that global `clip_grad_norm_` does not bind; otherwise the clip factor couples coordinates. I checked this: `max_grad_norm` is 1.0 against median gradient norms ≤ .043, so it never binds here.
- Cross-coordinate covariance can still change each coordinate's marginal gradient process through the dynamics: θ_j moves, which changes g_i via curvature. It is excluded only in that conditional sense.
- Temporal correlation within one coordinate is not excluded at all, and L3b assumes noise that is white in time.

Replace MR2:587 with:
> - **【定理】（條件：global gradient clipping 不作用——本研究 max_grad_norm 1.0、梯度範數 ≤ .043，從不作用）** 給定各座標的梯度序列，AdamW 的 $\Delta\theta_i$ 只取決於座標 $i$ 自己的序列（動量、二階矩、decoupled wd 都逐座標）。所以 $\lVert\Delta\theta\rVert^2=\sum_i\Delta\theta_i^2$ 只取決於各座標梯度序列的邊際分布；跨座標共變異不直接進入，只能透過動態回饋（θ 改變 → 其他座標的梯度改變）間接改變這些邊際分布，並透過 Jacobian 進入 $Y$。L3b 使用實測的邊際尺度，所以回饋效應已含在輸入中；同一座標的時間相關不在此定理內，L3b 假設時間上為白雜訊。

**N5 (medium). The M1 wording is slightly generous and leaves out that the V1D-containing output strictly preceded the commit.** Location: MR2:640–642.

Replace MR2:640's "所以這個輸出最多比 commit 早約 13 秒" with:
> 所以這個輸出比 commit 早 3.2–12.8 秒（在整個時鐘差範圍內都早於 commit）

Replace MR2:642's conclusion with:
> - 結論：叢集紀錄與「預測先寫」一致：Q2-pre 引用的數字來自不含 V1D 的 10:05–10:07 執行，且找不到更早計算 V1D 預測量的紀錄；但 V1D s42／s43 的 r200 checkpoint 在 commit 前 81／34 分鐘已存在，含 V1D 的輸出比 commit 早 3–13 秒，讀取時間（noatime）與 commit 時間都不是獨立證據。V1D 一格標為「非乾淨預註冊（叢集紀錄與預測先寫一致，未獨立驗證）」。之後的 XM／REG 預測 commit 要在結果存在前推到遠端，取得伺服器時間戳。

**N6 (low).** "非活動座標集中在特定模組" (MR2:600) overstates the concentration.
- The 95–96% is a within-matrix rate. A/cross k and v together hold only about 32% of all sub-10eps coordinates in DDPO s42.
- Most coordinates are also below 10eps in A/cross o (81%), A/cross q (65%), B/cross v (79%) and B/cross k (63%), and about 41–43% in self-attention q/k A.
- "/384" in MR2:594 counts tensors, not modules.

Replace the first sentence of MR2:600 with:
> **【實證】非活動座標偏向 cross-attention。** 1.5 DDPO s42：cross-attention 各投影的 A／B 矩陣多數座標 $<10\epsilon$（最高為 v／k 的 A 矩陣 95–96%，兩者合計約佔全部非活動座標的 32%），self-attention q／k 的 A 約 41–43%，self o／v 只有 0–4%。

In the MR2:594 header, change "模組數（/384）" to "LoRA 張量數（/384，A、B 分開計）".

**N7 (low).** MR2:524, :601–604 and the decision string give the pooled mean |ln err| ".300 → .083 on 9 runs", which mixes 1.5 DDPO (.010 uncorrected, .021 after N1) with V1D (.21 / .39 / .09). Report the two separately. "6 個 run" should read "5 個 seed＋1 個同 seed replicate（R04）".

**N8 (low).** MR2:679's "把 eps 主導座標的比例納入" is ambiguous. Specify it as:
> 每座標擾動標準差 ∝ $\sqrt{\phi_i}$（取自 probe 的 r50–r200 平均），再整體縮放到 DDPO 的逐模組範數

**N9 (low).** MR2:605's "1.5 DDPO 約 1.2 倍" should read "1.5 DDPO 1.0–1.8 倍（中位 1.3）". By run, the growth from rounds 1–50 to 151–200 is 1.32, 1.16, 1.03, 1.29 and 1.80 (train_log_stats).

**N10 (low).** MR2:687–696 should state that `adam_state_probe.json` cannot be regenerated locally (it needs lab state.pt) and give its expected runtime and memory. The latter is already stated; only the first sentence needs adding.

### What I did not verify (rev 2)

- I did not re-run `adam_state_probe.py`, because it needs lab checkpoints. I checked the probe JSON for internal consistency and against drift_geometry_slim.
- I could not check the M1 timestamps independently, because I had no cluster access. I took the reported times as given and checked only their arithmetic and implications.
- The E[√φ] values in N3 are interpolation estimates, not exact.
