# PRESENTATION_FIGURE_INDEX — 簡報可用圖表與音訊素材(12/21 第一版)

> 所有路徑相對於課程資料夾 `深度學習於音樂分析及生成/`。本文件只做索引，沒有產生任何新圖或新音訊。
> 圖的數字快照：`tmp/report_latest_20261221_0531/`(遠端自動建置 2026-12-21 05:31Z,最新);`expr4_phase2_wt/notes/expr4_phase2_report/assets/figures/` 是 12/20 13:31Z 的舊版同名圖，**簡報請優先用 tmp 版**,18:00 凍結版出來後再換。
> 共同限制:D100 開發集;95% CI = prompt-paired bootstrap,不含 training-seed 變異;所有「品質」都是自動指標，不是人評。
> 18:00 快照 = commit `496c7c2`;§8 的三 seed 表是之後追加的(標「18:00 快照後追加(s44 正式 test 12/21 18:18 完成)」)。

## 建議優先順序(2–3 分鐘報告用)

| 優先 | 圖 | 用途 |
|---|---|---|
| 1 | `final_project/deliverables_20261221/figures_presentation/mean_spectrum_D100_all_arms.png` 或 `tmp/report_latest_20261221_0531/figures/c_spectrum_diff.png` | 一張圖講清楚「NFT 讓聲音變暗」 |
| 2 | 主結果表(需自製，見 §1) | Base / DDPO / NFT 的 ΔM3 vs ΔFAD |
| 3 | `tmp/report_latest_20261221_0531/figures/i_matched_lr.png` 或 `f_q4_interaction.png` | 「同 LR 不公平」「高 LR × 弱 reference 才退化」 |
| 4 | `expr4_phase3_wt/expr4/phase3/figures/fig01_offline_corruption.png` | M3 vs Audiobox 對 corruption 的反應 |
| 5 | Phase 3 R0/R1/R2 表(需自製，見 §8) | 三組都貼近 Base |

---

## 1. Base / DDPO / NFT 主結果圖

- **現成檔案**:沒有專門的主結果長條圖。可替代:
  - `tmp/report_latest_20261221_0531/figures/g_cross_gpu.png` — 標題建議「同設定跨 GPU 的 Δ vs Base(forest plot)」。資料:`tables/cross_gpu.csv`。解讀：正式 NFT 的 ΔFAD 在兩張卡都約 +7.8 至 +8.7,DDPO 約 −0.4 至 −0.5,差異不是硬體造成。
  - `tmp/report_latest_20261221_0531/figures/a_learning_curves.png` — 標題建議「訓練 reward 與 reference deviation 曲線」。資料：各臂 `run/training_log.csv`(MA10)。解讀：正式 NFT s42 的訓練 reward 約第 150–170 輪見頂後下滑，DDPO 大致持平。**限制**:DDPO 的 `reference_deviation` 是 KL、NFT 的是 velocity MSE,單位不同，不能在圖上比高低(S02_08 §4.3 圖 4-1 說明)。
- **建議自製**(資料已齊):
  - Phase 1 test set 表:`expr4_phase2_wt/notes/expr4_phase2_report/sections/S02_08.md` §4.3(Base / DDPO / NFT 的 CLAP、FAD、KL-PaSST 與 val M3)。
  - D100 多 seed:`tmp/report_latest_20261221_0531/tables/master_vs_base.csv` 的 `nft_1686`、`nft_s43`、`nft_s44`、`ddpo_b04_s43`、`ddpo_b04_s44`、`ddpo_b04_s45`、`ddpo_b04_s46`(ΔM3、ΔFAD 含 CI)。
  - 一句話解讀：正式 NFT 三個 seed 的 ΔFAD +11.306 / +4.572 / +2.711 全部 GQ FAIL;DDPO β .04 的 ΔFAD 在 −0.528 至 +0.100,ΔM3 都小，但 6 個 run 只有 s43、s44 通過 GQ(其餘 4 個因 CLAP 下界或 KL 上界未過而 FAIL)。

## 2. Reward vs Quality

- **現成檔案**:
  - `tmp/report_latest_20261221_0531/figures/d_x06_bon.png` — 標題建議「Best-of-N:用 M3 選樣時 M3 與 CLAP 的變化」。資料:X06(Base/DDPO/NFT,N = 1 → 32)。解讀:Base 用 M3 選 32 取 1,選中 M3 −0.824 → 0.238,CLAP 0.237 → 0.235 幾乎不變;M3 上升本身不保證 CLAP 上升。
  - `tmp/report_latest_20261221_0531/figures/f_q4_interaction.png` — 也可用來顯示 M3 與 FAD 一起變(見 §6)。
- **沒有** ΔM3 vs ΔFAD 散佈圖。建議自製：從 `tables/master_vs_base.csv` 取 `dM3_95CI` 與 `dFAD_95CI` 的點估計，依 group(nft_formal / nft_c1 / ref_dose / adaptive_ref / ddpo / settings)上色。一句話解讀(來源 S02_08 §5.4):小幅更新時 M3 上升可與品質非劣同時出現;策略大幅移動時，M3 與 CLAP/FAD/KL-PaSST 方向相反，或兩者一起變差(s42 collapse)。
- reference 劑量的四個點(c 0.3/0.6/1/3:ΔM3 +0.528/+0.310/+0.196/+0.051,ΔFAD +1.442/+0.764/+0.464/+0.275)可直接做成一條線，說明「regularization 越強，M3 與 FAD 一起往 Base 收」。

## 3. Spectrogram comparison

- `tmp/report_latest_20261221_0531/figures/c_spectrogram_examples.png` — 標題建議「三個固定 D100 prompt 的 log-mel spectrogram(各臂)」。資料：各臂 D100 EVD 音訊。解讀：正式 NFT 的高頻能量明顯消失。prompt 是固定的，不是挑選結果，但仍只是 3 個例子。
- `final_project/deliverables_20261221/figures_presentation/case_{A..E}_*_spectrogram_waveform.png`(1920×1080 投影片尺寸;實際檔名含 prompt id,投影片上不要顯示)— 標題建議「展示案例：五個模型的頻譜圖與波形」。資料:`PRESENTATION_AUDIO_PACKAGE.zip` 的響度匹配版音訊。
  - 案例 A–D 依事先固定規則選「最典型」的 prompt(最接近該模型 D100 中位數);**案例 E 是刻意挑的單一極端例**,必須標為「非典型」。
  - **一律標註：展示案例(demonstration),非無偏統計樣本。**
  - 案例 B 的 prompt 本身寫了伴奏 "muffled",建議搭配平均頻譜圖一起講，避免被誤解為「照 prompt 變悶」(CASES.md 第 4 節提醒)。

## 4. 平均頻譜

- `final_project/deliverables_20261221/figures_presentation/mean_spectrum_D100_all_arms.png` — 標題建議「D100 全部 100 首的平均頻譜與相對 Base 差(響度匹配)」。資料:D100 全部 100 首、未挑選。頻帶數字來源:`final_project/deliverables_20261221/PRESENTATION_AUDIO_PACKAGE.zip` 內的 `PRESENTATION_AUDIO_PACKAGE/CASES.md` 第 3 節頻帶表(1/12 倍頻程平滑、每首先做 BS.1770 響度匹配再對 Base 取差)。解讀：響度匹配後，原始 NFT 相對 Base 在 2–8 kHz 平均 −16.7 dB、8–20 kHz −10.5 dB、20–250 Hz +14.1 dB;DDPO 各頻帶在 +0.1 至 +0.8 dB;NFT c=1 在 −1.1 至 +1.4 dB。
- `tmp/report_latest_20261221_0531/figures/c_spectrum_diff.png` — 標題建議「平均 log-mel 頻譜相對同卡 Base 的差(95% prompt CI)」。資料:RA「Spectra」列。解讀:level-normalised tilt(≥ 4 kHz 減 < 1 kHz,負值 = 變暗)正式 NFT(1686)−24.0、NFT c=1 s42 −1.9、DDPO β .04 s43 +0.4、AR-pi s42 +0.1。
- 補充數字:D100 頻譜重心 Base 1755 Hz → 正式 NFT 1686 run 622 Hz(`tables/absolute_metrics.csv`)。

## 5. B3 gradient decomposition

- `tmp/report_latest_20261221_0531/figures/e_b3_gradients.png` — 標題建議「NFT B3:reference/policy 梯度比、AdamW 一步位移變化、cosine(第 50/200 輪)」。資料:NFT B3 診斷(3 seeds)。解讀：正式 c = 1e-4 時 reference 梯度 ≤ policy 的 1.6e-4,對一步位移影響 ≤ 0.28%,reference 項幾乎惰性。
- `tmp/report_latest_20261221_0531/b3_ddpo/fig_b3_adamw_decomposition.png`、`fig_b3_ratio_vs_checkpoint.png`、`fig_b3_kl_vs_mse_constraint.png`、`fig_b3_reference_cosine.png`、`fig_b3_update_norm_vs_checkpoint.png`(另有 PDF)— 標題建議「DDPO B3:KL 項在一步更新中的份量」。資料:`b3_ddpo/ddpo_vs_nft_b3_table.csv`。解讀:DDPO β .04 的 `ratio @formal` 依 seed 介於 2.87e-2 與 7.86e-2,`disp change @formal`(一步位移改變比例)依 seed 介於 0.38% 與 4.04%(逐 seed:s42 0.49–4.04%、s43 0.54–1.48%、s44 0.38–1.04%、s45 0.48–2.46%、s46 0.74–1.22%),判定 SUPPORTED(DESCRIPTIVE):KL 是主動、拉回 Base 的部分。
- **限制(必講)**:B3 是 4 個固定 prompt 的局部一步幾何，不能證明「DDPO 因為 KL 才穩定」;`P2_B3_DDPO_s42_R04` FAIL(linearity guard),已排除。

## 6. LR / reference comparison

- `tmp/report_latest_20261221_0531/figures/i_matched_lr.png` — 標題建議「Matched LR:方法 × regularization × LR(RTX 5090,s42)」。資料:`tables/matched_lr.csv`。解讀：同 LR 1e-4 下 DDPO ΔM3 +0.008、ΔFAD +0.007(幾乎不動),NFT 弱 reference ΔFAD +11.306;名目 LR 相同不等於有效步長相同。新格只有單 seed。
- `tmp/report_latest_20261221_0531/figures/f_q4_interaction.png` — 標題建議「Q4:LR × reference 交互作用(s42–s44,四個指標)」。資料:`tables/q4_factorial.csv`。解讀：交互作用 FAD s42 +10.810、s43 +4.406、s44 +2.915,CI 皆 > 0,退化集中在「高 LR × 弱 reference」。
- `tmp/report_latest_20261221_0531/figures/b_ar_controller.png` — 標題建議「Adaptive Reference V1:c 軌跡與漂移 D̄ vs δ」。資料:`tables/ar_controller_summary.csv`。解讀：控制器震盪(c 降到 .01–.04 再回彈或撞上軌;rounds 100–200 的 c max/min 最高約 1e3),最終只是接近 Base,不是增益。
- `tmp/report_latest_20261221_0531/figures/h_training_variability.png` — 標題建議「同設定重跑的變異」。資料:`tables/training_variability.csv`。解讀：正式 NFT s42 同卡重跑 FAD 13.6–18.0(5090),單 seed 差異小於約 4.4 FAD 不可解讀為方法效果。適合回答「為什麼要多 seed」。

## 7. M3 vs Audiobox corruption response

- `expr4_phase3_wt/expr4/phase3/figures/fig01_offline_corruption.png`(另有 PDF)— 標題建議「Stage 0:各 RM 對 corruption 的配對反應(M3、CE、PQ、AB z、R1、R2)」。資料:`expr4_phase3_wt/expr4/phase3/tables/table02_offline_robustness.csv`,6 個來源 × 8 種 corruption,n = 100 prompt 配對。解讀：所有 RM 都懲罰噪音與 MP3 32k;但在 Base 上，響度匹配 6 kHz LPF 讓 M3 **上升** +0.131 [+0.094, +0.169],Audiobox(AB z)則 −0.517,兩者的 LPF 偏差不同。
- `expr4_phase3_wt/expr4/phase3/figures/fig02_offline_model_scores.png` — 標題建議「Stage 0:各來源乾淨音訊的 M3 / AB / R1 / R2 分布」。資料:`tables/offline_reward_scores.csv`。解讀:Audiobox 把 B2 collapse 候選與 Base 分開(AB z −0.709),M3 沒有;但對 M3-hacking 候選 B2s43/s44,Audiobox 也給高分。**圖下的來源標籤是自動指標候選，不是人評。**
- `expr4_phase3_wt/expr4/phase3/figures/fig08_spectral_diagnostics.png` — 目前只有第三格(B0 LPF 下 z(M3) 與 AB z 的反應),前兩格 pending,不建議放。
- 補充(Phase 2):`tmp/report_latest_20261221_0531/figures/d_x05_probe.png`(20 種擾動下 M3/CLAP 的反應)與 `d_x05_replication.png`(68 題複驗:4 kHz low-pass × 來源交互 ΔM3 +0.304 [+0.217, +0.397])。
- 限制:Stage 0 是 offline;calibration 為 PROVISIONAL;CPU M3 與 GPU M3 不混用。

## 8. Phase 3 R0 / R1 / R2 comparison

- **現成檔案：無。** `expr4/phase3/figures/` 的 fig03–fig07(reward 曲線、品質曲線、訓練穩定度、final test、reward-quality tradeoff)都標為 pending,尚未畫出。
- **可用表格**:`expr4_phase3_wt/expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md`(R0/R1/R2 × EMA u50 / raw u50 / val-selected,加 B1/B2/B3,相對 B0 的 ΔM3、Δz_AB、ΔCLAP、ΔKL、ΔFAD、GQ)。
- **建議自製**:一張橫向長條圖，ΔM3(或 Δz_AB)放 R0/R1/R2 EMA u50(+0.0054 / +0.0034 / +0.0053)與 B2(+0.3119)、B3(+0.2070)並排;對數軸或分兩格，讓「三組貼近 Base、B2/B3 動很多」一眼看出。標題建議「Phase 3(s42,test 100 題):三種 reward 都貼近 Base」。
- **18:00 快照後追加(s44 正式 test 12/21 18:18 完成)**:三 seed 表 `expr4_phase3_wt/expr4/phase3/tables/p3_three_seed_headline.md`(R0/R1/R2 × EMA u50 / raw u50 / val-selected,逐 seed 值、s42 CI、合併平均與範圍、A4 replicated、三 seed 的 GQ)與完整版 `p3_three_seed_summary.csv`(99 列，另含 CE、PQ、centroid、rolloff85);解讀見 `phase3/docs/P3_THREE_SEED_RESULTS_20261221.md`。
  - 建議自製:R0/R1/R2 EMA u50 的 ΔM3 三欄小表(s42 / s43 / s44:+0.0054 / +0.0003 / +0.0025、+0.0034 / +0.0016 / +0.0020、+0.0053 / +0.0027 / +0.0045);s42 的 R0 EMA PASS 在 s43、s44 都沒有重現。
  - 若要講 raw 漂移:raw u50 的 Δcentroid 三 seed 點圖(R0 −18.8 / −44.5 / −32.9、R1 −14.3 / −7.1 / −15.6、R2 −8.0 / −2.0 / −21.9 Hz;合併 −32.0 / −12.3 / −10.6),標題建議「raw u50 三 seed 都朝低通方向小幅移動，EMA u50 看不到」。組間差異沒有預註冊(exploratory),圖上不要畫成檢定結果;沒有現成圖檔。
- 限制：單 seed;本機來源沒有 CI;18:00 快照後追加(s44 正式 test 12/21 18:18 完成):s43/s44 複驗(26d)已完成，三 seed 表見上;三 seed 的 replicated 是符號一致性(A4),不是 seed 層級的顯著性檢定。

## 9. 真人盲聽結果

- **尚未有正式分析。** `final_project/deliverables_20261221/BLIND_LISTENING_STATUS.md`:平台已部署，正式完成問卷數 0(該檔最近狀態),統計結果 PENDING。`expr4/phase3/figures/fig09_human_preference` 亦明訂「真人標籤出現前不畫」。
- 簡報只能放研究設計(Base / DDPO β=.04 / Original NFT 三方法、每人 12 組、四項評分;見 `final_project/deliverables_20261221/BLIND_LISTENING_STATUS.md`「改成 3 個方法」一節;protocol 細節見同資料夾 `BLIND_LISTENING_PROTOCOL.md`),不能放任何結果。

---

## 10. 展示音訊(presentation audio)

- **檔案**:`final_project/deliverables_20261221/PRESENTATION_AUDIO_PACKAGE.zip`(展開後 `PRESENTATION_AUDIO_PACKAGE/`;說明 `CASES.md`)。
  - 五個模型：Base、DDPO β=.04、原始 DiffusionNFT(c 1e-4)、NFT fixed c=1、Adaptive Ref PI;全部 seed 42、RTX 5090 生成、D100、同 prompt 同生成 seed。
  - 每個案例有 `loudness_matched/`(BS.1770 響度匹配，**投影片請用這個**)與 `original/` 兩版。
- **推薦案例(中性命名，投影片上不要顯示檔名或 prompt id;實際資料夾名含模型標籤與 prompt id)**:
  - 案例 A–D(`case_A_*` 至 `case_D_*`):依 `CASES.md` 第 2 節事先固定的規則，為四個不同模型各選一個最接近該模型 D100 中位數的「典型」prompt。哪個案例對應哪個模型、選樣數字，見 `CASES.md` 第 2 節(這是有標示模型的展示包，不是盲聽匿名代號)。
  - 案例 E(`case_E_*`):單一極端例，只能說明「最嚴重時的樣子」,必須標為非典型。
  - 講法建議：先放平均頻譜圖(未挑選的 100 首),再播一個典型例，最後才視情況播極端例。
- **必標示**:「展示案例(demonstration),非無偏統計樣本;依事先固定規則選出，不能代替盲聽。」
- **提醒(請 lead 確認)**:盲聽仍在向同學收集中。口頭報告當場播放有標示模型名稱的音訊，或逐方法描述聽感特徵，可能影響尚未作答的同學。建議先和盲聽負責對話確認收集截止時間;`CASES.md` 中部分逐方法描述量在盲聽結束前不宜公開引用，簡報以頻譜圖與 D100 指標為主。

## 11. 圖表不存在時可用的表

| 想要的圖 | 現況 | 可用的表 |
|---|---|---|
| Base/DDPO/NFT 主結果長條圖 | 無 | `S02_08.md` §4.3;`tables/master_vs_base.csv` |
| ΔM3 vs ΔFAD 散佈圖 | 無 | `tables/master_vs_base.csv`、`tables/matched_lr.csv` |
| ACE-Step v1 vs 1.5 | 無 | `tables/backbone_v1_vs_15.csv`(各臂對自己 backbone 的 Base,含 DiD) |
| Rubric approx + LOO | 無 | `tables/rubric_loo.csv` |
| DDPO β .02 vs .04 | 無 | `tables/ddpo_beta.csv` |
| Phase 3 R0/R1/R2 | 無(fig03–07 pending) | `P3_S42_TEST_RESULTS_20261221.md`;`phase3/tables/p3_three_seed_headline.md`(三 seed,18:00 快照後追加) |
| 真人盲聽 | 無(PENDING) | 無 |
