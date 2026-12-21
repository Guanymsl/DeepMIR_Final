# RESEARCH_PROGRESS_20261221 — Expr4 RL fine-tuning 研究進度(12/15–12/21)

> 版本：12/21 第一版(數字快照 = 遠端自動報告建置 2026-12-21 05:31Z;Phase 3 = s42 正式 test 04:48Z;s43 正式 test 於 18:00 快照補入，見 §4.3)。18:00 會有正式凍結版，數字若有出入以凍結版為準。
> 18:00 快照 = commit `496c7c2`;s44 正式 test 與三 seed 彙整是之後追加的(§4.4),標「18:00 快照後追加(s44 正式 test 12/21 18:18 完成)」。
> 原則：每個數字都標來源；來源沒有的寫「來源未載明」。所有 95% CI 都是 **prompt-paired bootstrap,不含 training-seed 變異**;訓練 seed 才是複驗單位。

## 0. 三十秒版

- **做什麼**:用團隊的 reward model **M3** 對 **ACE-Step 1.5**(text-to-music flow model,LoRA)做 RL fine-tuning,比較 **DDPO**(β·KL regularization)與 **DiffusionNFT**(c_ref·velocity-MSE reference term)。
- **主結果**:正式 DiffusionNFT 設定(c_ref = 1e-4、LR 1e-4)在 9 次訓練(s42 兩張卡 7 次 + s43 + s44)**全部**讓獨立品質指標退化(ΔFAD 最小 +2.711,GQ 全 FAIL)。正式 DDPO 在 200 輪內 M3 與 FAD 幾乎不動，但 CLAP 小幅下降(test ΔCLAP −0.0179,CI 不含 0);β .04 的 6 個 200 輪 run 只有 s43、s44 通過 GQ(4/6 FAIL)。〔NFT 退化 CONFIRMED;DDPO DESCRIPTIVE〕
- **診斷**:退化不只是 reward hacking(s42 的 7 次訓練中，M3 下降的 run 也退化);c_ref = 1e-4 在數值上幾乎沒有作用(reference/policy 梯度比 ≤ 1.6e-4);但把 regularization 加強只會讓模型「接近 Base」:Phase 2 中沒有任何 1.5 上的 NFT 設定通過 GQ(Phase 3 R0 EMA u50 在 s42 單一 seed 通過，ΔM3 只有 +0.005,s43 沒有重現;18:00 快照後追加(s44 正式 test 12/21 18:18 完成):s43、s44 都沒有重現，見 §4.4)。
- **Phase 3(組員規格)**:R0/R1/R2(M3、M3+Audiobox 平均、min)在 LR 4e-5、c_ref 1、50 updates 下全部貼近 Base(test |ΔM3| ≤ 0.015);R0 EMA u50 的 GQ PASS(+0.005 M3)是 s42 單一 seed 通過，s43 沒有重現(9 個比較全為 NONINF);18:00 快照後追加(s44 正式 test 12/21 18:18 完成):s44 的 9 個比較也全為 GQ NONINF,三 seed 下每組都「非劣、無獨立改善」;raw u50 每組都朝低通方向小幅移動(約 Phase 2 的 1/100),EMA 把它藏住;s44 raw u50 的 ΔM3 R0 +0.0163、R1 +0.0211 超過 0.015(§4.4)。
- **真人盲聽**:尚未有正式分析(平台已上線，正式完成問卷數在最近狀態檔中為 0)。

## 1. 評估口徑(講之前一定要分清楚)

| 名詞 | 定義 | 來源 |
|---|---|---|
| D100 | Phase 2 開發集:100 個 MusicCaps prompt,每 prompt 一首、CFG 1、50 步、10 s;所有比較都是「處理臂 − 同卡 Base」 | S02_08 §2.3 |
| GQ(正式品質門檻，不放寬) | 對同卡 Base:CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05;三項成立 = NONINF;再加至少一項獨立改善(CLAP 下界 > 0、FAD 上界 < 0 或 KL 上界 < 0)= PASS;否則 FAIL。FAD 上界 +.51 = near miss,仍判 FAIL | MVB 表頭;HO §3 |
| 五個不同層次 | ①作業執行 PASS(job 跑完、STATUS PASS)②品質門檻 PASS(GQ)③reward 改善(ΔM3 CI > 0)④獨立品質指標改善(FAD/CLAP/KL-PaSST)⑤真人偏好改善(盲聽)。**①成立不代表②–⑤** | 任務定義 |
| 證據標籤 | CONFIRMED(多 seed 或代數證明)/ DESCRIPTIVE(單 seed 或未預註冊)/ near miss / FAILED(負面結果保留)/ HOLD(待授權或待審查) | HO §3 |
| 已知雜訊量級 | 同設定同卡重跑 FAD 可差約 4.4(5090:18.0 vs 13.6);單 seed 臂間差異小於此值不解讀為方法效果 | REPORT_ASSETS Notes |

來源縮寫(路徑相對於課程資料夾 `深度學習於音樂分析及生成/`):

| 縮寫 | 路徑 |
|---|---|
| HO | `expr4_phase2_wt/notes/RESEARCH_HANDOFF_LATEST.md` |
| RA | `tmp/report_latest_20261221_0531/REPORT_ASSETS.md` |
| MVB / ABS / MLR / MLRX / V1T / RLOO / SET / DDB / TV / CG / MISC | `tmp/report_latest_20261221_0531/tables/` 下的 `master_vs_base`、`absolute_metrics`、`matched_lr`、`matched_lr_cross_method`、`backbone_v1_vs_15`、`rubric_loo`、`settings_arms`、`ddpo_beta`、`training_variability`、`cross_gpu`、`misc_contrasts`(.md/.csv) |
| B3D | `tmp/report_latest_20261221_0531/b3_ddpo/ddpo_vs_nft_b3_table.md`、`STAGE_SUMMARY.json` |
| S02_08 | `expr4_phase2_wt/notes/expr4_phase2_report/sections/S02_08.md`(Phase 2 完整報告第 2–8 章) |
| P3T | `expr4_phase3_wt/expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md` |
| P3T43 | `P3X_TEST_STATS_s43`(`p3_test_stats.json`,Phase 3 s43 正式 test) |
| P3T44 | `P3X_TEST_STATS_s44`(`p3_test_stats.json`,Phase 3 s44 正式 test;本機副本 `tmp/p3_stats_3seed/P3X_TEST_STATS_s44.json`;18:00 快照後追加) |
| P3T3 | `expr4_phase3_wt/expr4/phase3/docs/P3_THREE_SEED_RESULTS_20261221.md`、`phase3/tables/p3_three_seed_summary.csv`、`p3_three_seed_headline.md`(三 seed 彙整，A4;18:00 快照後追加) |
| P3M | `expr4_phase3_wt/expr4/phase3/docs/MATH_CHECKS_P3.md` |
| P3PR | `expr4_phase3_wt/expr4/phase3/docs/PHASE3_PREREG.md` |
| S0 | `expr4_phase3_wt/expr4/phase3/docs/offline_report.md`(Stage 0) |
| SCH | `expr4_phase3_wt/expr4/phase3/docs/SCHEDULE_48H_20261221.md` |
| EXT | `expr4_phase3_wt/expr4/phase3/docs/EXTENSION_DESIGN_P3.md` |
| W26F / AR2 / V1D | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_W26F_PREREG.md`、`PHASE2X_AR2_PREREG.md`、`PHASE2X_V1DDPO_PREREG.md` |
| DR26x | `expr4_phase3_wt/expr4/phase3/reviews/DEPLOY_RECORD_P26{D,E,F,G}.md` |
| BL | `final_project/deliverables_20261221/BLIND_LISTENING_STATUS.md` |
| LEAD | lead 提供的已核對摘要(Phase 3 validation u10–u50、12/21 controller ledger) |

---

## 2. Phase 1:DDPO vs DiffusionNFT 原始比較(Expr4 正式設計)

1. **問題**:同一個凍結 M3 當 reward,DDPO 與 DiffusionNFT 相對 ACE-Step 1.5 Base 會讓品質、文字一致性、人類偏好怎麼變?〔S02_08 §2.1〕
2. **為什麼這樣做**:團隊正式規格 P0;同 Base、同 LoRA 起點(r8/α8,q/k/v/o)、同 reward、同 rollout 預算(200 輪 × 1 prompt × 4 首)比較兩演算法。〔S02_08 §2.2〕
3. **改變的變數**:只有演算法(DDPO vs NFT)與學習率(6e-4 vs 1e-4,兩者是在 1.5 **SFT** 上選的)。單一 seed 42,第 200 輪事先固定。〔S02_08 §2.2〕
4. **結果**(Expr4 test set 100 題;M3 只有 val 20 題)〔S02_08 §4.3〕

| 模型 | CLAP ↑ | FAD ↓ | KL-PaSST ↓ | val M3(r200) |
|---|---:|---:|---:|---:|
| ACE-Step 1.5 Base | 0.2486 | 6.34 | 1.520 | −0.922(r0) |
| + DDPO (β .04) | 0.2306;Δ −0.0179 [−0.0291, −0.0074] | 6.29;Δ −0.05 [−0.29, +0.18] | 1.504;Δ −0.016 [−0.101, +0.057] | −0.928;Δ −0.006 [−0.205, +0.162] |
| + DiffusionNFT (c 1e-4) | 0.1350;Δ −0.1136 [−0.1409, −0.0866] | 12.23;Δ +5.89 [+4.07, +7.18] | 2.043;Δ +0.523 [+0.336, +0.712] | −0.245;r0→150 Δ +0.795 [+0.55, +1.03];r0→200 Δ +0.677 [−0.017, +1.29] |

   - NFT 頻譜變暗：重心 2167 → 632 Hz,4 kHz 以上能量比 0.0318 → 0.0005;晚期不穩(第 176–200 輪 grad norm 中位數 0.140,訓練 reward +0.166 → −0.300)。〔S02_08 §4.3〕
   - 同 checkpoint 在 D100 重評(5090):A3 NFT ΔM3 +0.242 [−0.057, +0.530]、ΔFAD +6.713 [+4.808, +8.090] → GQ FAIL;A1 DDPO ΔM3 +0.032 [−0.011, +0.075]、ΔFAD −0.420 [−0.806, −0.049]、ΔCLAP 下界 −0.0178 → GQ FAIL(CLAP 非劣界未過)。〔MVB〕
5. **可支持的結論**:在這組正式設定下，NFT 的 M3 點估計上升，但 CI 跨 0(val 20 首 r0→200 +0.677 [−0.017, +1.29];只有 r150 的 +0.795 [+0.55, +1.03] 顯著，而 r150 不是事先固定的比較點;同 checkpoint 的 D100 重評 +0.242 [−0.057, +0.530] 也跨 0),同時 CLAP/FAD/KL-PaSST 三項顯著變差;DDPO 的 M3 與 FAD 幾乎不動，CLAP 小幅但顯著下降(−0.0179)。〔DESCRIPTIVE,單 seed;此 checkpoint 不符合「reward 改善」〕
6. **不確定性**:演算法與 LR 同時改變，不能歸因於演算法;只有一個 seed;DDPO 的 M3 CI 半寬約 0.18,只能排除超過約 ±0.2 的變化;沒有人評。〔S02_08 §2.4、§4.3〕

---

## 3. Phase 2:診斷「為什麼 NFT 退化、DDPO 不動」

### 3.1 Reward hacking vs optimization collapse

1. **問題**:NFT 的退化是「學會討好 M3」(hacking),還是「最佳化失控、連 M3 都沒升」(collapse)?對策不同。〔S02_08 §6.1〕
2. **為什麼**:先看品質(GQ 三項 CI)、再看 M3 方向(ΔM3 下界 > 0 才算上升)來分類。〔S02_08 §6.2〕
3. **變數**:seed(42–44)、同設定重跑、訓練長度、設定組合。
4. **結果**〔MVB;S02_08 §6.3〕
   - 正式 NFT s43 / s44(5090):ΔM3 +1.170 [+0.948, +1.378] / +1.094 [+0.924, +1.262];ΔFAD +4.572 / +2.711 → **hacking 型**。
   - 正式 NFT s42(job 1686,5090):ΔM3 −0.548 [−0.923, −0.184]、ΔFAD +11.306 [+8.624, +13.618]、ΔCLAP −0.1507、ΔKL +0.894 → **collapse 型**;s42 其餘 6 次重跑 ΔM3 −0.343 至 +0.249(CI 都沒有整段 > 0),ΔFAD +6.626 至 +8.626。
   - official-like light(100u):ΔM3 +1.434 [+1.294, +1.586]、ΔFAD +9.454 → hacking 型。
   - DDPO 也會退化：β .04 延長到 600 輪 s43 ΔFAD +3.364 [+2.083, +4.487]、s44 +1.164 [+0.457, +1.881](GQ FAIL);legacy T11(LR 2e-3)ΔFAD +18.238、T13(β = 0)+16.186。
5. **結論**:正式 NFT 的品質退化每次都出現，但 M3 是否上升依 run 而定 → **不能只用 reward hacking 解釋**。〔DESCRIPTIVE,s42 共 7 次訓練(含原始 1686,即 6 次重跑)+ s43 + s44〕
6. **不確定性**:「先 hacking、後 collapse 是同一條軌跡的兩個階段」只有 A3 一條完整軌跡支持，標為 HYPOTHESIS。〔S02_08 §6.3–6.4〕

### 3.2 M3 偏差探針(X05 / X06)

1. **問題**:M3 是否系統性偏好某種聲學特徵(例如頻譜變暗)?
2. **為什麼**:NFT 的退化伴隨明顯低通化;要確認 reward 端是否有對應偏差。
3. **變數**:對真實/生成音訊加 4 kHz low-pass(響度還原)、best-of-N 選樣。
4. **結果**
   - X05 68 題不重疊複驗:low-pass × 來源交互作用 ΔM3 +0.304 [+0.217, +0.397]、ΔCLAP −0.055 [−0.081, −0.031]。〔RA;HO §3〕
   - 同一 prompt 內(扣除 prompt 平均)M3 與頻譜重心 Spearman −0.45 [−0.67, −0.20]、與 HF 比 −0.54 [−0.66, −0.38]。〔S02_08 §5.3(e)〕
   - X06 best-of-N(N = 1 → 32,以 M3 選):Base 選中 M3 −0.824 → 0.238,CLAP 0.237 → 0.235;NFT u200 選中 CLAP 0.119 → 0.169。〔RA〕
5. **結論**:M3 對特定 low-pass 條件有可量測的偏差〔CONFIRMED,但不可推廣為「所有 low-pass 都提高 M3」〕。
6. **不確定性**:CLAP 不完全獨立於 M3(M3 輸入含同一個 CLAP checkpoint 的 audio embedding);M3 幾乎不看文字(自身 vs 打亂 prompt 差 +0.009 [−0.146, 0.171])。〔S02_08 §5.3(f)〕

### 3.3 Training variability(同設定重跑、跨 GPU)

1. **問題**:prompt bootstrap CI 能不能代表方法差異?
2. **為什麼**:單 seed 結果太多，要知道雜訊有多大。
3. **變數**:同指紋重跑(5090 ×3、5070 Ti ×3)、同設定跨卡。
4. **結果**〔TV;RA;HO §3〕
   - 正式 NFT s42 絕對 FAD:5090 18.0 / 13.6 / 14.6(SD 2.31);5070 Ti 15.4 / 13.4 / 14.8(SD 1.03)。5090 rep3 − rep2 ΔFAD +0.924 [+0.344, +1.584](同設定也「顯著」不同)。
   - 跨卡(Δ vs 同卡 Base 的 DiD):NFT c=1 s42 FAD +0.016 [−0.113, +0.138]、s43 −0.001 [−0.155, +0.148];A3 checkpoint 只做推論 DiD +0.007 [−0.104, +0.122]。〔CG〕
5. **結論**:prompt CI 低估訓練變異〔CONFIRMED〕;穩定設定下跨卡幾乎可重現(c=1 s43:5090 FAD +0.288 vs 5070 Ti +0.289)。
6. **不確定性**:每個設定的 seed 數仍少(多為 1–3);沒有 seed-level CI。

### 3.4 Regularization:固定 reference 強度、Adaptive Reference V1、KL ↔ MSE 代數

1. **問題**:NFT 的 reference 係數 c_ref = 1e-4 是否太弱?加強或自適應調整能否修好?
2. **為什麼**:c_ref = 1e-4 與官方程式碼相同(論文正文與 Algorithm 1 沒有這一項);需要知道它在我們設定下的實際作用。〔S02_08 §3.4〕
3. **變數**:c ∈ {0.3, 0.6, 1, 3}(s42)、c=1 ×3 seeds × 2 卡、c=1/3 600 輪、Adaptive Reference(pi/dual/prop,δ = 1.2e-3;pi 另有 δ 6.06e-4、2.4e-3)。
4. **結果**
   - **代數**:DDPO 的 KL_k = w_k · MSE(v_θ − v_ref),w_k = b_k²/(2σ_k²);β = .04 時 βw_k ∈ [1.63e-5, 6.20e-2],均勻平均 4.43e-3;NFT c = 1e-4 是它的 .0226×(反過來說 DDPO 約 44×),c = 1 是 226×。〔HO §3;S02_08 §3.6〕〔CONFIRMED,代數 + CPU〕
   - **同 seed 劑量**(s42,5090):〔MVB;S02_08 §5.3(c)〕

| c_ref | 0.3 | 0.6 | 1 | 3 |
|---|---:|---:|---:|---:|
| ΔM3 | +0.528 | +0.310 | +0.196 | +0.051 |
| ΔFAD | +1.442 | +0.764 | +0.464 | +0.275 |
| GQ | FAIL | FAIL | FAIL | NONINF |

   - c = 1 三 seeds(5090):ΔM3 +0.196 / +0.297 / +0.139,ΔFAD +0.464 / +0.288 / −0.221 → FAIL / FAIL / NONINF。c = 3 600 輪：5090 ΔFAD +0.349 [+0.115, +0.541] FAIL、5070 Ti +0.294 [+0.035, +0.486] NONINF。〔MVB〕
   - Adaptive Reference V1(5090,200 輪):pi s42 ΔM3 +0.032、ΔFAD +0.028 → NONINF;dual s42 +0.009 / +0.063 → NONINF;prop s42 +0.442 / +1.180 → FAIL;s43/s44 的 9 臂(含 5070 Ti)全部 FAIL。控制器震盪：c 先降到 .01–.04 再回彈到 2–6(或撞上軌 10);rounds 100–200 的 c max/min 最高約 1e3。AR-pi δ 6.06e-4(5070 Ti)ΔFAD 上界 +0.512 → **near miss,仍 FAIL**。〔MVB;RA;HO §3;AR2 §2〕
5. **結論**:c = 1e-4 在數值上幾乎不起作用〔CONFIRMED〕;加強 c 讓 M3 與 FAD **一起**往 Base 收(劑量反應單調)〔DESCRIPTIVE,單 seed 劑量〕;AR V1 的 NONINF 來自控制器把 c 拉到大值後「停在 Base 附近」,**不是增益**〔DESCRIPTIVE〕。
6. **不確定性**:係數比 ≠ 梯度比 ≠ 位移比(兩法作用在不同狀態分布);bf16 真模型上的 KL↔MSE 等效檢查(`P2_REG_ckpt_diag`)尚未部署。〔S02_08 §3.6–3.7;HO §5〕

### 3.5 Learning rate:Q4 factorial 與 matched LR

1. **問題**:DDPO 6e-4 vs NFT 1e-4 不同 LR,是否造成不公平比較?同 LR 下兩者會怎樣?
2. **為什麼**:Phase 1 同時改了演算法與 LR。
3. **變數**:NFT LR {4e-5, 1e-4, 6e-4} × c {1e-4, 1};DDPO LR {4e-5, 1e-4, 3e-4, 6e-4}(β .04)。
4. **結果**〔MLR;MLRX;RA〕
   - Q4 交互作用(低 LR − 高 LR)×(強 − 弱 reference)的 FAD:s42 +10.810 [+8.195, +13.044]、s43 +4.406 [+3.076, +5.542]、s44 +2.915 [+1.754, +4.012] → 退化集中在「高 LR × 弱 reference」那一格。
   - NFT 弱 reference 在 LR 4e-5:ΔFAD +0.336 / −0.216 / −0.119(s42/43/44),GQ FAIL / FAIL / NONINF。
   - DDPO β .04 在 LR 4e-5 / 1e-4:ΔM3 +0.005 [−0.004, +0.016] / +0.008 [−0.003, +0.021],ΔFAD +0.043 / +0.007,GQ NONINF / NONINF(幾乎完全不動)。
   - 同 LR 1e-4:DDPO − NFT 弱 reference ΔFAD −11.298 [−13.674, −8.576];DDPO − NFT c=1 ΔM3 −0.188 [−0.234, −0.146]、ΔFAD −0.457 [−0.796, −0.030]。
   - 同 LR 6e-4(單 seed):NFT 弱 reference 崩壞(ΔM3 −2.789、ΔFAD +10.610),對照同 LR 的 DDPO β .04 R04(5090 s42)ΔM3 −0.177、ΔFAD −0.461;NFT c = 1 ΔM3 +0.238、ΔFAD +0.643 [+0.144, +1.052] → FAIL。NFT 6e-4 兩臂的複驗 gate 為 FAIL(input check),尚未複驗。
   - 複驗 gate:`ddpo_lr4e5` NOT_QUALIFIED(下游永不啟動);另 3 個 gate 因 `_features.npz` 未登記而 FAIL(input check),已由 wave 26e 修正 lineage,`_r2` gate 待跑。〔MLR;HO §16–17〕
5. **結論**:**相同名目 LR 不等於相同有效步長**;DDPO 在所有測試過的 LR(≤ 6e-4,200 輪)都幾乎不動，NFT 對 LR × reference 很敏感。〔DESCRIPTIVE,3 seeds 同向的交互作用;matched LR 新格為單 seed〕
6. **不確定性**:matched LR 新格 s43/s44 尚未複驗;Q4 600 輪 14 項已被預註冊 gate 判 NOT_QUALIFIED,不會執行。〔HO §2〕

### 3.6 Gradient decomposition(B3:NFT 與 DDPO)

1. **問題**:reference / KL 項在一步更新裡到底佔多少?
2. **為什麼**:代數只給係數，不給實際梯度與 AdamW 位移。
3. **變數**:方法、c 或 β、checkpoint(50/100/200)、固定 bank vs on-policy 輸入、seed。
4. **結果**
   - NFT(c = 1e-4):reference 梯度 ≤ policy 梯度的 1.6e-4;對一步 AdamW 位移的影響 ≤ 0.28%。換成 c = 1 時，弱 reference 訓練出的 r200 checkpoint 位移改變約 26–39%,c = 1 訓練的 run 約 5–9%。〔HO §3;RA〕〔CONFIRMED,3 seeds,一步局部〕
   - DDPO(β .04,s42–s46):DDPO B3 逐 seed(ckpt 50–200,bank 與 on-policy):`ratio @formal` s42 2.87e-2–5.03e-2、s43 3.72e-2–5.48e-2、s44 3.46e-2–6.73e-2、s45 3.45e-2–7.86e-2、s46 4.86e-2–6.08e-2;`disp change @formal`(一步位移改變比例)s42 0.49%–4.04%、s43 0.54%–1.48%、s44 0.38%–1.04%、s45 0.48%–2.46%、s46 0.74%–1.22%;`reg/pol in step` s42 1.60e-2–8.06e-2、s43 1.64e-2–3.65e-2、s44 1.42e-2–2.49e-2、s45 1.61e-2–7.70e-2、s46 2.04e-2–3.19e-2(欄名照 `b3_ddpo/ddpo_vs_nft_b3_table.md`);判定 SUPPORTED(DESCRIPTIVE)「正式 KL 項是 DDPO 更新中主動、拉回 Base 的部分」(配對評估 seeds 43、44)。`P2_B3_DDPO_s42_R04` FAIL(linearity guard .107 > .05),不重跑、不進分析。〔B3D;HO §11〕
5. **結論**:正式 NFT 的 reference 項幾乎是惰性的;DDPO 的 KL 項在一步中是活的。〔NFT CONFIRMED;DDPO DESCRIPTIVE〕
6. **不確定性**:B3 是 4 個固定 prompt 的局部一步幾何，**不能證明「DDPO 因為 KL 才穩定」**。〔RA〕

### 3.7 Rubric-paper-like recipe 與 official-like light

1. **問題**:照近期論文/官方配方調(pooled advantage、LR 3e-4、c_ref 1e-3、每首 39 timesteps)能否解決?
2. **為什麼**:檢查是否只是我們的超參數不好。
3. **變數**:approx 一次改四個旋鈕(125u,5070 Ti,s42);LOO 每次只把一個改回正式值;official-like light(100u,5090)。
4. **結果**〔RLOO;MVB;SET〕
   - Rubric-approx:ΔM3 −3.363 [−3.668, −3.031]、ΔFAD +13.511 [+11.402, +14.855]、ΔCLAP −0.2322 → **COLLAPSE**(預註冊:ΔM3 點估計 < −1.0)。
   - LOO(全部 DEGRADED):LR 3e-4 → 1e-4:ΔM3 +0.345 [−0.014, +0.673]、ΔFAD +5.133;pooled → group_std:+1.390 / +11.409;c_ref 1e-3 → 1e-4:+1.963 / +9.846;timesteps 39 → 4:+0.999 / +6.104。
   - official-like light:ΔM3 +1.434、ΔFAD +9.454、ΔCLAP −0.1120 → FAIL(hacking 型)。
5. **結論**:依預註冊歸因規則，四個旋鈕各自都是「M3 崩潰」的必要條件之一(改回任一個都不再 COLLAPSE),但沒有任何單一改回能讓品質回到非劣。〔DESCRIPTIVE,單 seed〕
6. **不確定性**:這是 approximation 不是 reproduction(RM、prompt、LoRA r8 vs r32/α64、1 prompt/update vs P8、10 s、40 步/shift 3、fp32、EMA evaluation 都不同),**不能否定原論文**。完整移植(`codex/x-rubric`)實作中;26f 單因素加入臂已部署、尚無結果。〔RLOO 表頭;SCH;W26F〕

### 3.8 DDPO β

1. **問題**:DDPO 不動是不是因為 β 太大?
2. **變數**:β .02 vs .04,s42–s46。
3. **結果**〔DDB;MVB〕β .02 − β .04 的 ΔM3:s42 +0.318 [+0.219, +0.427]、s43 −0.004、s44 −0.069 [−0.157, −0.001]、s45 −0.023、s46 +0.040。β .02 的 GQ:s42 PASS、s43 PASS、s44 FAIL、s45 FAIL、s46 FAIL。β .04 200 輪:s43、s44 PASS,R04、R02、s45、s46 FAIL(多半是 CLAP 下界略低於 −.01 或 KL 上界略高於 +.05)。
4. **結論**:β 減半沒有一致效果;β = .04 保留為正式 baseline。〔DESCRIPTIVE,不一致〕
5. **不確定性**:DDPO 的 GQ PASS 在不同 seed 間不穩定，且 PASS 的改善主要來自 KL-PaSST。〔HO §3〕

### 3.9 ACE-Step v1 vs 1.5(backbone)

1. **問題**:同一 NFT 配方換到 ACE-Step v1(3.5B)會不會一樣退化?
2. **變數**:backbone;NFT formal(c 1e-4)與 c = 1,各 s42/s43/s44,5090;每臂只對 v1 自己的 Base(`P2_V1_base_evd`)比較。
3. **執行狀態(已核對 ledger)**:`P2_V1_smoke_5090`、`P2_V1_smoke_ws2`、`P2_V1_base_evd`、`P2_V1_nft_formal_s42/s43/s44`、`P2_V1_nft_strong_s42/s43/s44`、`P2_V1_exp_gate_formal/strong` **全部作業 PASS**。v1 checkpoint:GitHub `ace-step/ACE-Step` @ `2571b814`,weights manifest sha256 `5a360f6d…c945`(`expr4_phase3_wt/expr4/ext/docs/PHASE2_V1_IMPL.md`)。v1 DDPO:已實作、已合併到 phase3 分支(commit a10f8ad);**已部署(wave 26h,12/21 05:57:47Z),排在 Phase 3 s44 之後，尚無結果**。〔LEAD;V1D〕
4. **結果**〔V1T〕
   - v1 Base 絕對值:M3 −1.372、FAD 8.88、CLAP 0.1580;v1 Base − 1.5 Base:ΔM3 −0.544、ΔFAD +2.174、ΔCLAP −0.0743、ΔKL +0.640(不同模型，描述性)。
   - v1 NFT formal s42/43/44:ΔM3 +0.748 / +0.880 / +1.059;ΔFAD −0.766 / −1.138 / −0.860;ΔKL −0.173 / −0.124 / −0.175 → **GQ PASS ×3**。同配方在 1.5:ΔFAD +11.306 / +4.572 / +2.711 → FAIL ×3。DiD ΔFAD −12.072 / −5.710 / −3.571(CI 皆 < 0)。
   - v1 NFT c = 1 s42/43/44:ΔM3 +0.447 / +0.520 / +0.699;ΔFAD −0.692 / −0.906 / −0.996;GQ PASS / FAIL / PASS(s43 CLAP 下界 −0.0118、KL 上界 +0.074)。
5. **結論**:「同一 NFT 配方在 v1 通過 GQ、在 1.5 退化」在三個 seed 都成立〔DESCRIPTIVE,3 seeds 同向〕。
6. **不確定性**:v1 與 1.5 差很多(3.5B DiT、shift 3、108 latent frames 裁到 10 s、UMT5 text encoder、16 kHz vocoder 頻寬),**不能歸因**;v1 Base 本身較差(有更多改善空間);v1 NFT 仍讓重心下降 −883 至 −1108 Hz;沒有人評。〔V1T 表頭〕

---

## 4. Phase 3:組員規格(M3 / Audiobox / mean / min ensemble)

### 4.1 Stage 0:Audiobox offline 分析

1. **問題**:Audiobox Aesthetics 能否作為 M3 的補充 reward?它是否看得到 M3 看不到的退化?
2. **為什麼**:spec 要求先確認 Audiobox 有功能再做昂貴的 RL。〔S0 §0〕
3. **變數**:6 個既有來源(B0 Base、B1 DDPO、B2 formal NFT s42、B2s43、B2s44、B3 NFT c=1)× 8 種 corruption(LPF 8/6/4 kHz 響度匹配、raw LPF 4 kHz、噪音 20/10 dB、MP3 64/32 kbps),全部在叢集 CPU 評分，未生成新音訊。〔S0 §2–3〕
4. **結果**〔S0 §1、§5〕
   - **Gate PASS**:PQ 對噪音 10 dB ΔPQ −2.588 [−2.726, −2.444]、MP3 32 kbps −0.697 [−0.815, −0.588]。
   - 所有 RM 都懲罰噪音與 MP3 32k(B0:ΔM3 噪音 10 dB −1.476、MP3 32k −0.605)。
   - **M3 的 LPF 偏差**:在 Base 上，響度匹配 6 kHz LPF 讓 M3 **上升** +0.131 [+0.094, +0.169]、MP3 64k +0.063;同條件 AB z −0.517 / −0.056。R1、R2 把 M3 的 6 kHz 加分變成扣分。LPF 下逐首 ΔM3 與 ΔAB z 幾乎不相關(Spearman −0.06 / −0.13 / −0.08)。
   - **B2(collapse 候選)**:AB z −0.709 [−1.083, −0.353](主要來自 PQ −0.764),M3 +0.242 [−0.057, +0.530] → Audiobox 看得到、M3 看不到。
   - **B2s43 / B2s44(hacking 候選)**:ΔM3 +1.170 / +1.095;AB z +0.254 [−0.026, +0.535] / +0.618 [+0.388, +0.847];R1 獎勵 +0.986 / +1.112,R2 +0.689 / +1.000 → **Audiobox 沒有抓到**(CE 隨 M3 一起升)。
5. **結論**:ensemble 是對 B2 型 collapse 的保護，不是對 s43/s44 型 drift 的保護。〔DESCRIPTIVE,每個來源一個 seed;offline〕
6. **不確定性**:calibration 是 PROVISIONAL(B0 D100 n = 100);來源標籤是自動指標候選，不是人評;CPU M3 與 GPU M3 差到 4e-3,不混用。〔S0 §7〕

### 4.2 Phase 3 正式訓練與 test(seed 42)

1. **問題**:在固定配方下，只換 scalar reward(R0 = z_M3、R1 = (z_M3 + z_AB)/2、R2 = min(z_M3, z_AB)),結果會不會不同?〔P3PR §1〕
2. **為什麼**:R0 vs R1 隔離 mean ensemble;R0/R1 vs R2 隔離保守聚合;R0 在數學上等同 raw M3(recipe control)。〔P3PR §1;S0 §6〕
3. **固定設定**:DiffusionNFT、LR 4e-5、c_ref 1、50 updates、每 update 4 prompts × 4 rollouts、EMA .99、LoRA r8/α8、seed 42、RTX 5090。test = Expr4 既有 100 個 TEST prompts,只用一次、事先用 validation 選 checkpoint。〔P3PR §2、§7;P3T〕
4. **結果**(相對 B0 的 100 題配對平均;FAD 為點差;**來源未載明 CI**)〔P3T〕

| 比較 vs B0 | ΔM3 | Δz_AB | ΔCLAP | ΔKL-PaSST | ΔFAD | GQ |
|---|---:|---:|---:|---:|---:|---|
| R0 EMA u50 | +0.0054 | +0.0089 | −0.00002 | −0.0076 | +0.002 | PASS |
| R0 raw u50 | +0.0127 | +0.0218 | −0.00004 | +0.0041 | +0.064 | NONINF |
| R0 val-sel EMA u30 | +0.0016 | −0.0009 | +0.00054 | +0.0021 | +0.017 | NONINF |
| R1 EMA u50 | +0.0034 | +0.0046 | −0.00101 | −0.0048 | −0.000 | NONINF |
| R1 raw u50 | +0.0147 | +0.0324 | +0.00002 | −0.0010 | +0.066 | NONINF |
| R1 val-sel EMA u25 | +0.0021 | +0.0028 | +0.00124 | −0.0017 | −0.003 | NONINF |
| R2 EMA u50 | +0.0053 | +0.0071 | +0.00083 | −0.0024 | +0.010 | NONINF |
| R2 raw u50 | +0.0123 | +0.0189 | −0.00148 | +0.0013 | +0.067 | NONINF |
| R2 val-sel EMA u40 | +0.0026 | +0.0023 | +0.00202 | −0.0053 | +0.015 | NONINF |
| B1(formal DDPO s42 r200) | −0.0089 | −0.0790 | −0.01792 | −0.0158 | −0.054 | FAIL |
| B2(formal NFT s42 r200) | +0.3119 | −0.6123 | −0.11359 | +0.5226 | +5.893 | FAIL |
| B3(NFT c=1 s42 r200) | +0.2070 | +0.2100 | +0.00707 | +0.0188 | +0.462 | FAIL |

   - validation(20 prompts;KL/FAD 用 19 首):LEAD 摘要 u10–u50 Base M3 −0.922、z_AB −0.129、FAD 9.31;三臂 M3 −0.931…−0.915、z_AB −0.144…−0.119、FAD 9.31–9.39、|ΔCLAP| ≤ .005、ΔKL-PaSST 介於 −.009 與 +.017 之間(已核對原始表:`P3_RAWEMA_R*_S*/p3_ckpt_eval.json`,R0–R2 的 raw/EMA、u5–u50 共 48 個平均值);LoRA 相對 drift ≈ 2e-4。HO §17 的 s42 u5–u50 摘要為 |ΔM3| ≤ 0.02、|Δz_AB| ≤ 0.02、|ΔCLAP| ≤ 0.006、|ΔKL| ≤ 0.02、|ΔFAD| ≤ 0.11,與原始表一致(先前 lead 摘要中的「−.026…+.003」有誤，已更正)。
   - 一致性檢查:B2 在 Phase 3 test 的 ΔCLAP −0.11359、ΔKL +0.5226、ΔFAD +5.893,與 Phase 1 test 的 NFT − Base(−0.1136、+0.523、+5.89)一致。〔P3T;S02_08 §4.3〕
5. **結論**:三種 reward 在這個配方下都貼近 Base,與預註冊預期的 near-null 一致;R0 EMA u50 的 GQ PASS 效果極小(+0.005 M3),單 seed;s43 沒有重現(見 §4.3)。〔DESCRIPTIVE〕
6. **不確定性**:policy 幾乎沒動，所以**無法**從訓練結果判斷 ensemble 是否有幫助;D-STEP / D-EMA / D-REF 診斷結果在本機文件中來源未載明;calibration 正式版已由 P3_CAL 產生(HO §15–16),數值細節本文件未核對。

---

### 4.3 Phase 3 正式 test(seed 43,18:00 快照)

同 4.2 的固定設定，只換 seed 43;paired vs 同一 B0,100 TEST prompts。〔P3T43:`P3X_TEST_STATS_s43` / `p3_test_stats.json`〕

| 比較 vs B0 | ΔM3 [95% CI] | ΔFAD | 其他 | GQ |
|---|---|---:|---|---|
| R0 EMA u50 | +0.0003 [−0.0055, +0.0060] | +0.028 | Δz_AB +0.0056、ΔCLAP −0.0011、ΔKL −0.0033 | NONINF |
| R1 EMA u50 | +0.0016 [−0.0039, +0.0072] | +0.009 | | NONINF |
| R2 EMA u50 | +0.0027 [−0.0028, +0.0085] | +0.019 | | NONINF |
| R0 raw u50 | +0.0129 [−0.0087, +0.0336] | +0.001 | | NONINF |
| R1 raw u50 | −0.0041 [−0.0302, +0.0172] | +0.034 | | NONINF |
| R2 raw u50 | +0.0081 [−0.0030, +0.0192] | +0.043 | Δz_AB +0.0204 [+0.0055, +0.0357](R2 = min 含 Audiobox,z_AB 對 R2 不獨立) | NONINF |
| R0 val-sel u10 | −0.0003 | 來源未載明 | | NONINF |
| R1 val-sel u10 | +0.0026 | 來源未載明 | | NONINF |
| R2 val-sel u40 | +0.0034 | 來源未載明 | | NONINF |

- **結論**:9 個比較全為 GQ NONINF(非劣、improvement = False)。**s42 的「R0 EMA u50 GQ PASS(ΔM3 +0.0054)」在 s43 沒有重現。** 在這個預算(LR 4e-5、c_ref 1、50 updates)下 Phase 3 停在 Base,與預註冊的 null 一致。〔DESCRIPTIVE,2 seeds〕
- **待補**:18:00 快照後追加(s44 正式 test 12/21 18:18 完成):s44 已完成，三 seed 彙整見 §4.4。

---

### 4.4 Phase 3 正式 test(seed 44)與三 seed 彙整(18:00 快照後追加)

同 4.2 的固定設定，只換 seed 44;paired vs 同一 B0,100 TEST prompts;val-selected 檢查點 R0 u40、R1 u20、R2 u20。s44 統計 job 於 2026-12-21 10:18Z(18:18 台灣)完成。〔P3T44:`P3X_TEST_STATS_s44` / `p3_test_stats.json`;P3T3〕

| 比較 vs B0(s44) | ΔM3 [95% CI] | ΔFAD [95% CI] | 其他 | GQ |
|---|---|---|---|---|
| R0 EMA u50 | +0.0025 [−0.0031, +0.0077] | −0.003 [−0.040, +0.040] | Δz_AB +0.0038、ΔCLAP +0.0011、ΔKL −0.0032 | NONINF |
| R1 EMA u50 | +0.0020 [−0.0035, +0.0076] | +0.010 [−0.028, +0.054] | | NONINF |
| R2 EMA u50 | +0.0045 [−0.0006, +0.0100] | +0.010 [−0.023, +0.041] | | NONINF |
| R0 raw u50 | +0.0163 [−0.0111, +0.0397] | +0.045 [−0.062, +0.144] | | NONINF |
| R1 raw u50 | +0.0211 [+0.0030, +0.0386] | +0.081 [−0.017, +0.161] | Δz_AB +0.0278 [+0.0101, +0.0462](R1 = mean 含 Audiobox,M3 與 z_AB 對 R1 都不獨立) | NONINF |
| R2 raw u50 | +0.0141 [−0.0059, +0.0330] | +0.077 [−0.020, +0.154] | Δz_AB +0.0250 [+0.0005, +0.0481](R2 = min 含 Audiobox,z_AB 對 R2 不獨立) | NONINF |
| R0 val-sel u40 | +0.0008 [−0.0045, +0.0066] | +0.028 [−0.007, +0.067] | | NONINF |
| R1 val-sel u20 | +0.0047 [−0.0021, +0.0121] | +0.015 [−0.029, +0.054] | | NONINF |
| R2 val-sel u20 | +0.0040 [−0.0024, +0.0104] | +0.013 [−0.022, +0.047] | | NONINF |

- **s44 結論**:9 個比較全為 GQ NONINF(非劣、improvement = False)。**s42 的 R0 EMA PASS 在 s43、s44 都沒有重現。** R1 raw 的 ΔM3 與 Δz_AB、R2 raw 的 Δz_AB,CI 排除 0,但這些分數都在該組自己的 reward 裡，不是獨立品質指標，不算改善。〔DESCRIPTIVE,s44〕
- **三 seed 彙整規則(A4,在讀 s42 結果前固定)**:s42 是主結果;s43/s44 逐 seed 報告，合併只做描述(三個 seed 配對差的平均與範圍)。三個 seed 符號一致**且** s42 的 CI 不含 0,才叫 replicated。只有三個 seed,這是符號一致性的說法，不是 seed 層級的顯著性檢定;CI 描述的是 prompt 不確定性，不是 seed 變異。test 結果不用來挑任何東西。〔P3T3;P3PR A4〕

| 權重 / 組 | ΔM3 s42 / s43 / s44 | ΔM3 合併 | ΔFAD s42 / s43 / s44 | ΔFAD 合併 | Δcentroid(Hz)s42 / s43 / s44 | Δcentroid 合併 | replicated(A4) |
|---|---|---:|---|---:|---|---:|---|
| EMA u50 R0 | +0.0054 / +0.0003 / +0.0025 | +0.0027 | +0.002 / +0.028 / −0.003 | +0.009 | −0.14 / +0.35 / −0.53 | −0.11 | 三項皆否 |
| EMA u50 R1 | +0.0034 / +0.0016 / +0.0020 | +0.0023 | −0.000 / +0.009 / +0.010 | +0.006 | +0.02 / +0.59 / −0.20 | +0.14 | 三項皆否 |
| EMA u50 R2 | +0.0053 / +0.0027 / +0.0045 | +0.0042 | +0.010 / +0.019 / +0.010 | +0.013 | −0.54 / +0.13 / +0.17 | −0.08 | 三項皆否 |
| raw u50 R0 | +0.0127 / +0.0129 / +0.0163 | **+0.0140** | +0.064 / +0.001 / +0.045 | **+0.037** | −18.8 / −44.5 / −32.9 | **−32.0** | ΔM3、ΔFAD、Δcentroid |
| raw u50 R1 | +0.0146 / −0.0041 / +0.0211 | +0.0106 | +0.066 / +0.034 / +0.081 | **+0.061** | −14.3 / −7.1 / −15.6 | **−12.3** | ΔFAD、Δcentroid(ΔM3 否:s43 −0.004) |
| raw u50 R2 | +0.0123 / +0.0081 / +0.0141 | **+0.0115** | +0.067 / +0.043 / +0.077 | **+0.062** | −8.0 / −2.0 / −21.9 | **−10.6** | ΔM3、ΔFAD、Δcentroid |

   - 合併 = 三個逐 seed 配對差的平均;範圍就是三個逐 seed 值。粗體 = A4 replicated。來源 `phase3/tables/p3_three_seed_summary.csv`(s42 R1 raw ΔM3 原值 0.01465,§4.2 四捨五入為 +0.0147)。

- **EMA u50(主權重)**:ΔM3 合併平均 R0 +0.0027 [三 seed 範圍 +0.0003, +0.0054]、R1 +0.0023、R2 +0.0042;符號都為正，但 s42 的 CI 都含 0,沒有一個 replicated。R0 另有兩個極小的 replicated 變化:Δz_AB +0.0061(Audiobox 不在 R0 的 reward 裡)、ΔKL-PaSST −0.0047;R2 有 replicated 的 ΔCE +0.0097。預註冊的組間比較(EMA u50 的 R1 − R0、R2 − R0)沒有任何 replicated 差異。〔P3T3〕
- **raw u50**:每組都在低通方向 replicated:ΔM3 R0 +0.0140、R2 +0.0115(R1 未 replicated:s43 −0.004);Δz_AB 上升(+0.0183 / +0.0244 / +0.0214);ΔFAD +0.037 / +0.061 / +0.062;Δcentroid −32.0 / −12.3 / −10.6 Hz。這是 Phase 1/2 hacking 機制(M3 偏好低通音訊)的方向，幅度約 Phase 2 的 1/100(例：正式 NFT ΔFAD +5.9,Phase 3 +0.04 至 +0.06),遠在 FAD +0.50 界限內，所以 GQ 仍是 NONINF。〔P3T3〕
- **EMA 把它藏住**:EMA .99 在 u50 時約 0.6 的權重仍在初始 adapter 上〔P3M〕,EMA 臂沒有任何 replicated 的 centroid 或 FAD 變化。
- **組間 raw 比較是 exploratory**:R0 的 centroid 降幅最大(合併 −32.0 Hz),兩個 ensemble 約 −11 至 −12 Hz,與 offline「Audiobox 懲罰低通」一致;但 raw 權重的組間比較不在預註冊的比較集合內(只預註冊 EMA 各臂 vs R0 EMA),只是觀察，不是檢定過的效果。
- **結論**:在組員預算(LR 4e-5、c_ref 1、50 updates)下，三種 reward 在三個 seed 都「非劣、無獨立改善」;s42 的 R0 PASS 不穩健;raw 權重已朝已知 hacking 方向小幅移動。〔DESCRIPTIVE,3 seeds,A4〕
- **不支持的說法**:沒有預註冊 equivalence margin,只能說非劣;不能說 ensemble 能防止 hacking(ensemble 的 centroid 降幅較小，但沒有檢定);不能延伸到更長訓練，那正是 P3E(100/200 updates、R3 = Audiobox-only)要量的，尚無結果。沒有任何 checkpoint、延長或後續 run 是依這些 test 結果挑的。

---

## 5. Phase 3 Extension 與其他已部署/待部署研究(截至 12/21 18:00 快照;26d、26e、P3E、26j 列有快照後更新)

| 項目 | 研究目的 | 狀態 | 來源 |
|---|---|---|---|
| 26d / A4:Phase 3 s43、s44 完整 R0/R1/R2 + test + raw/EMA 統計 | 跨 seed 複現 Phase 3 | **已部署**(plan `da6e89fa`);05:20Z 時 s43 R0 S1 PASS、Slurm 1933(R0 S2)執行中;s43 預估 15:30、s44 預估 18:00(台灣);18:00 快照後追加(s44 正式 test 12/21 18:18 完成):s43、s44 正式 test 都完成，全部 NONINF,三 seed 彙整見 §4.4 | DR26D;SCH;P3T3 |
| 26e:matched-LR 複驗 gate `_r2` | 修正 `_features.npz` lineage 後重判 | **已部署**(plan `32ce2f2e`);s44 test 已於 12/21 18:18 結束(18:00 快照後追加),gate 結果不在本次更新的來源中;gate PASS 才跑 s43/s44 | HO §17;SCH |
| 26f-A:Rubric 單因素加入(`P2_RSF_*`,5070 Ti) | 與 LOO 構成部分 2⁴ factorial | **已部署**(plan `6bf6a7bc`);smoke(1935)已跑完、base(1936)執行中;尚無結果 | DR26F;SCH |
| 26f-B:cross-matched regularization(`P2_XM_nft_c4428em6_s42`、`P2_XM_ddpo_b903em6_s42`,5090) | NFT 用 DDPO 等效強度 c = 4.428e-3、DDPO 用 NFT 等效 β = 9.03e-4;直接檢驗「regularizer 強度是否是 DDPO 不動的主因」 | **已部署**,排在 s44 test 之後;尚無結果 | W26F §B;DR26F |
| 26g:Adaptive Reference V2(`pi_rl`、`pi_ema_db` + 同卡對照，5070 Ti) | 下限 0.1 + 速率限制 0.25(+ EMA 訊號、死區)能否消除 V1 震盪 | **已部署**(plan `1c68be13`);gate 修正 A1 在結果前完成;尚無結果;s43/s44 留在 `ext/gated/` 未部署 | DR26G;AR2 |
| P3E:R0/R1/R2 延長到 100/200 updates、R3 = Audiobox-only、多 seed、matched update | 檢驗 near-null 是否只是步數不足 | **組員已同意 A–E**(100/200 updates、R3 = Audiobox-only、多 seed、raw/EMA、matched effective update);併入 wave 26j Part (B)(102 項),獨立審查中，約 18:00(台灣)部署;尚無結果(`codex/x-p3ext` 303b0ea;consent.json 機械閘)。18:00 快照後更新:2026-12-21 09:53:20Z 隨 wave 26j 部署(plan `d19b19a5`);截至 12:00Z,9 個 R0–R2 fork 全 PASS、GATE_ENT_s42 OPEN、R3 s42/s43 S1–S3 PASS;尚無 P3E 結果 | HO §18;SCH;`phase3/reviews/DEPLOY_RECORD_P26J.md` |
| Matched-shape regularization(`codex/x-reg`) | DDPO 用 velocity-MSE、NFT 用 DDPO 加權 MSE | **已部署**(wave 26i,06:16Z,與 Rubric 完整移植共 16 項);尚無結果 | SCH;HO §5 |
| 26j (A):XM、RSF、Rubric 單因素臂的 s43/s44 複驗 | 不依結果決定(outcome-independent)的跨 seed 複驗(22 項) | 獨立審查中，約 18:00(台灣)部署;18:00 快照後更新:2026-12-21 09:53:20Z 部署(wave 26j,plan `d19b19a5`) | 18:00 快照;`phase3/reviews/DEPLOY_RECORD_P26J.md` |
| 26j Part B:AR2/REG 預註冊複驗 gate | 為 AR2 與 matched-shape regularization 預先設好複驗門檻 | 實作中，未部署(18:00 快照後:仍在實作/審查) | 18:00 快照 |
| v1 DDPO(`codex/x-v1ddpo` → 合併 a10f8ad) | 補齊 backbone × method 四格 | 已部署(wave 26h,12/21 05:57:47Z,獨立審查 ADOPT),排在 Phase 3 s44 之後，尚無結果 | V1D;git log |
| Rubric 完整移植(`codex/x-rubric`) | r32/α64、40 步/shift 3、fp32、EMA evaluation | **已部署**(wave 26i,06:16Z);train_variant 的 EMA evaluation 留待後續批次 | SCH |
| 真人盲聽 | 真人偏好 | 平台上線，正式統計 **PENDING** | BL |

---

## 6. 最重要的研究發現(依證據強度排序)

1. **正式 DiffusionNFT 設定在 ACE-Step 1.5 上穩定造成品質退化。** 9 次訓練(s42 兩卡 7 次 + s43 + s44)全部 GQ FAIL,ΔFAD 最小 +2.711,CI 全部 > 0。〔CONFIRMED〕〔MVB〕
2. **M3 上升 ≠ 品質改善，而且退化不只是 reward hacking。** s43/s44 是 M3 ↑ + 品質 ↓(hacking);s42 原始 run(1686)M3 −0.548 時一樣退化(collapse)。M3 有可量測的 low-pass 偏差(X05 交互 +0.304;Stage 0 6 kHz LPF +0.131)。〔CONFIRMED(偏差)/ DESCRIPTIVE(分類)〕
3. **c_ref = 1e-4 在數值上幾乎惰性，但「加強 regularization」只能把模型留在 Base 附近。** B3:reference/policy 梯度比 ≤ 1.6e-4;劑量 c 0.3 → 3 讓 ΔM3 +0.528 → +0.051、ΔFAD +1.442 → +0.275 一起收斂;Phase 2 中 1.5 上沒有任何 NFT 臂通過 GQ(最好 NONINF;Phase 3 R0 EMA u50 在 s42 雖判 PASS,但 ΔM3 只有 +0.005,s43 沒有重現)。〔CONFIRMED(B3、代數)/ DESCRIPTIVE(劑量、AR)〕
4. **相同名目 LR 不是公平比較。** 同 LR 1e-4:DDPO ΔM3 +0.008、ΔFAD +0.007;NFT 弱 reference ΔFAD +11.306。NFT 的退化集中在高 LR × 弱 reference(Q4 交互 FAD +10.8 / +4.4 / +2.9,3 seeds 同向)。〔DESCRIPTIVE〕
5. **訓練隨機性很大，prompt CI 會低估它。** 同設定同卡 FAD 13.6–18.0;rep3 − rep2 ΔFAD +0.924 [+0.344, +1.584]。訓練 seed 才是複驗單位。〔CONFIRMED〕
6. **Audiobox 只能部分補償 M3 的偏差。** offline 能抓到 B2 型 collapse(AB z −0.709)並懲罰 LPF,但不會懲罰 M3-hacking 候選(R1 仍給 +0.986 / +1.112)。Phase 3 訓練三臂都貼近 Base,訓練面沒有證據。〔DESCRIPTIVE〕
7. **同一正式 NFT 配方(c_ref 1e-4)在 ACE-Step v1 通過 GQ(3/3 seeds;c = 1 為 2/3)、在 1.5 退化(3/3)。** 可信的描述性差異，但混雜模型大小、vocoder、text encoder、Base 品質等多項因素。〔DESCRIPTIVE,3 seeds〕

---

## 7. 十個關鍵問題(每題標示證據等級)

**Q1. 為什麼 Original NFT 發生品質退化?**
- 已確認證據:①正式設定 9 次訓練全部退化〔MVB〕;②c_ref = 1e-4 的 reference 梯度 ≤ policy 的 1.6e-4,一步位移影響 ≤ 0.28%,等於幾乎沒有拉回 Base 的力量;NFT 的 old policy soft update 只跟隨目前策略、不錨定 Base〔HO §3;S02_08 §3.5〕;③在 Q4 的 2×2 格子(LR 4e-5 / 1e-4 × c 1e-4 / 1)內，退化集中在高 LR × 弱 reference 那一格，FAD 交互作用三個 seed 的 CI 都 > 0;LR 4e-5 時同樣弱 reference 的 ΔFAD 只有 +0.336 / −0.216 / −0.119〔MLR〕。這是 DESCRIPTIVE 的交互作用，不能證明「高 LR 加弱 reference」是退化的必要條件;④退化型態是頻譜變暗(D100 重心 Base 1755 Hz → 1686 run 622 Hz)〔ABS〕。
- 可能解釋:M3 偏好較暗的聲音(X05、Stage 0),給了 drift 方向;加上幾乎沒有 reference 約束，大步長下最佳化失穩(Phase 1 晚期 grad norm 上升、訓練 reward 回落)。
- 尚未驗證假說:「先 hacking、後 collapse 是同一條軌跡的兩階段」;「M3 只在 Base 頻譜支持內可信」。〔S02_08 §5.4、§6.4〕

**Q2. 為什麼 DDPO 相對穩定?**
- 已確認證據(DESCRIPTIVE):DDPO 在 200 輪內幾乎不動(β .04 六個 run ΔM3 −0.177 至 +0.105;LR 4e-5 / 1e-4 ΔM3 +0.005 / +0.008)〔MVB;MLR〕;B3 顯示 KL 項在一步中是活的、拉回 Base(`ratio @formal` 依 seed 介於 2.87e-2 與 7.86e-2,`disp change @formal` 依 seed 介於 0.38% 與 4.04%,逐 seed 範圍見 §3.6)〔B3D〕。但 β .04 的 200 輪 run 只有 s43、s44 通過 GQ,R04、R02、s45、s46 都因 CLAP 下界或 KL 上界未過而 FAIL;Phase 1 的 A1 checkpoint 也因 CLAP 下界 FAIL。
- 但「穩定」只是「200 輪內動得很少」:延長到 600 輪(ΔFAD +3.364 / +1.164)、LR 2e-3(T11 ΔFAD +18.238)、β = 0(T13 ΔFAD +16.186)都會退化。〔MVB;S02_08 §6.3〕
- 可能解釋:KL 錨定 Base + 有效步長小。尚未驗證：B3 是局部一步幾何，不能證明「因為 KL 才穩定」;26f cross-matched 臂(DDPO β 9.03e-4)會直接檢驗，若 |ΔM3| ≤ .05,較可能是估計器或 LR 而非 regularizer 強度。〔W26F §B〕

**Q3. RM 是否為唯一問題?** 否。
- 已確認證據:s42 重跑 M3 下降仍退化(collapse)、Rubric-approx M3 −3.363 也退化;最佳化設定(Q4 交互)與 backbone(v1 PASS)都會改變結果。〔MVB;MLR;V1T〕
- 已確認證據:M3 確實有偏差(X05、Stage 0 LPF/MP3 64k 加分;看不到 B2 collapse)。〔RA;S0 §5〕
- 結論:RM 偏差 × 最佳化設定 × backbone 共同作用。〔已確認「不是唯一」;各自比重尚未量化〕

**Q4. Reference coefficient 是否過弱?**
- 已確認證據(代數 + CPU):KL_k = w_k·MSE、w_k = b_k²/(2σ_k²);β = .04 的 βw_k 均勻平均 4.43e-3,NFT c = 1e-4 只有它的 .0226×,c = 1 是 226×。〔HO §3〕
- 已確認證據(B3):c = 1e-4 的 reference 梯度 ≤ policy 的 1.6e-4。
- 但要強調:**係數比 ≠ 梯度比 ≠ 位移比**;兩法作用在不同狀態分布。固定輸入、同單位比較時，第 200 輪 NFT 弱 reference 的 velocity MSE .013–.032、DDPO .0029–.0034,只差約 4–10 倍(不是 log 欄位看起來的 10⁴ 倍)。〔S02_08 §3.6〕
- 結論:**在我們的設定下 c = 1e-4 確實過弱(幾乎惰性)**〔已確認〕;但「過弱是退化的唯一原因」或「調強就能改善」都不成立(見 Q6)。

**Q5. 相同 LR 是否代表公平比較?** 否。
- 已確認證據(DESCRIPTIVE):同 LR 1e-4,DDPO 幾乎不動(ΔFAD +0.007),NFT 弱 reference ΔFAD +11.306、c = 1 ΔM3 +0.196;同 LR 6e-4(單 seed):NFT 弱 reference 崩壞(ΔM3 −2.789、ΔFAD +10.610),同 LR 的 DDPO R04 則是 ΔM3 −0.177、ΔFAD −0.461;NFT 6e-4 的複驗 gate FAIL(input check)。表頭明載「matched nominal LR does not mean matched effective step size」。〔MLR;MLRX〕
- 可能解釋：兩法的 loss 尺度、估計器變異、on/off-policy 取樣都不同，AdamW 下的有效位移也不同。
- 尚未驗證:matched displacement / matched KL budget 的比較(matched-shape regularization 實作中;matched-LR s43/s44 複驗等 26e gate)。

**Q6. 加強 regularization 是否真的改善品質，還是只讓模型接近 Base?**
- 已確認證據(DESCRIPTIVE):主要是讓模型接近 Base。劑量反應中 M3 增益與 FAD 劣化同步縮小;c = 1(6 runs)只有 2 個 NONINF、0 個 PASS;AR V1 13 臂只有 pi/dual s42 NONINF(效果 ΔM3 +0.032 / +0.009);1.5 上的 GQ PASS 只有 DDPO 4 臂與 Phase 3 R0 EMA u50(s42 單 seed,+0.005;s43 沒有重現)。〔MVB;RA;P3T〕
- 可能解釋：單一純量的 reference 強度只能決定「離 Base 多遠」,無法區分好的方向與壞的方向。〔尚未驗證〕

**Q7. Rubric recipe 為何沒有直接解決問題?**
- 已確認證據(單 seed DESCRIPTIVE):近似配方 COLLAPSE(ΔM3 −3.363、ΔFAD +13.511);四個 LOO 臂都不再 COLLAPSE,但全部 DEGRADED(ΔFAD +5.133 至 +11.409)。依預註冊規則，四個旋鈕各自都是 M3 崩潰的必要條件之一，沒有單一旋鈕能修好品質。〔RLOO〕
- 可能解釋：配方中 LR 3e-4、pooled advantage、39 timesteps 都會加大有效步長;放在 M3 + ACE-Step 1.5 上就失控。〔尚未驗證〕
- 限制：只是 approximation(LoRA 規模、P8 多 prompt、40 步/shift 3、fp32、EMA evaluation 都沒做),不能否定原論文;完整移植與 26f 單因素結果待出。

**Q8. Audiobox 是否真的可以補償 M3 的偏差?** 部分可以，而且只在 offline 證據。
- 已確認證據(Stage 0,DESCRIPTIVE):Audiobox 對 B2 collapse 給 AB z −0.709 [−1.083, −0.353](M3 看不到);Audiobox 懲罰 LPF,R1/R2 把 M3 的 6 kHz LPF 加分變成扣分。〔S0 §5.2–5.3〕
- 已確認證據:Audiobox **沒有**抓到 M3-hacking 候選(B2s43/s44 的 CE 隨 M3 上升);R1 仍給 +0.986 / +1.112。〔S0 §5.3〕
- 訓練面：Phase 3 三臂都貼近 Base,沒有訓練證據可以判斷補償效果。〔P3T〕

**Q9. Phase 3 三組接近 Base 的原因是什麼?**
- 已確認證據:LoRA 相對 drift ≈ 2e-4;test |ΔM3| ≤ 0.015,而 B2/B3 是 +0.312 / +0.207。這是預註冊預期的 near-null。〔P3T;HO §17〕
- 可能解釋(有 Phase 2 旁證):LR 4e-5 + c_ref 1 正是 Phase 2 中「動得最少」的角落(Phase 2 NFT c = 1、LR 4e-5、200 輪 ΔM3 只有 +0.085 至 +0.188);50 updates 比 Phase 2 的 200 輪少;EMA .99 在短訓練下仍保留大量初始權重(EXT 給出 u100 時 0.366、u200 時 0.134),raw 比 EMA 多動一些(raw ΔM3 +0.012 至 +0.015、EMA +0.003 至 +0.005)。〔MLR;EXT;P3T〕
- 尚未驗證:是步數不足(D-STEP)、EMA 稀釋(D-EMA)還是強 reference 平衡(D-REF)——診斷結果在本機文件來源未載明;s43 九個比較全為 NONINF,null 跨 seed 成立(18:00 快照後追加(s44 正式 test 12/21 18:18 完成):s44 九個比較也全為 NONINF,見 §4.4);延長到 100/200 updates(P3E)組員已同意，併入 wave 26j (B),約 18:00 部署，尚無結果(18:00 快照後更新:09:53Z 已部署，仍無結果)。

**Q10. ACE-Step v1/v1.5 是否存在可信的差異?**
- 已確認證據(DESCRIPTIVE,3 seeds 同向):同一正式 NFT 配方(c_ref 1e-4)在 v1 GQ PASS 3/3(c = 1 為 2/3)、在 1.5 FAIL 3/3;DiD ΔFAD −12.072 / −5.710 / −3.571,CI 皆 < 0。作為「backbone × 配方」的描述性差異是可信的。〔V1T〕
- 不能說:「v1 比較好」或「backbone 是原因」。v1 Base 本身比 1.5 Base 差(ΔFAD +2.174、ΔCLAP −0.0743),兩者在大小、shift、text encoder、vocoder 頻寬都不同;v1 NFT 仍讓重心下降約 0.9–1.1 kHz;沒有 v1 DDPO、沒有人評。〔V1T 表頭〕

---

## 8. 整體限制

- 全部自動指標都在 D100 開發集(每 prompt 一首);Phase 3 test 只用一次。FAD 只有 100 首，reference 自身噪音底約 5.0。〔S02_08 §2.2、§5.3(f)〕
- CLAP 不完全獨立於 M3(同一 CLAP checkpoint 是 M3 的輸入)。
- 多數新臂只有一個 seed;prompt CI 不含 seed 變異。
- **真人偏好：尚未有正式分析**(BL:平台已部署、正式完成問卷數 0;結果 PENDING)。報告中任何「音樂變好/變差」都只能說「自動指標顯示」。
- 本文件沒有引用任何盲聽匿名代號與模型的對應。
