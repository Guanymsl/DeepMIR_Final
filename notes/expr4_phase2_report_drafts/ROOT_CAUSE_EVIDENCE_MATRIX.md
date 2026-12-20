> 草稿(2026-12-20 晚，數字快照 12/20 17:59)。12/21 18:00 凍結前須依最終結果更新；未經獨立審查。

# Expr4 NFT 品質退化：根因證據矩陣（草稿）

- **資料快照：** `REPORT_ASSETS.md` 生成於 2026-12-20 17:59（cluster sync 17:57:58 +0800）。12/21 18:00 凍結前須以新版 `build_report.py` 輸出更新所有數字與 PENDING 項。
- **範圍：** 不含新實驗；只整理既有紀錄。D100 開發集（100 prompts、每 prompt 1 首、CFG 1、50 步）；最終保留集未使用。Expr4 正式結果用的是 Expr4 正式測試集（100 首），兩者不可混算。
- **CI：** 全部是 prompt 成對 bootstrap（CLAP/KL/M3 4,000 次；FAD 1,000 次、每次重算 cohort），**不含訓練 seed 變異**。同設定重跑的 FAD 全距：5090 為 13.6–18.0，5070 Ti 為 13.4–15.4〔RA〕。
- **GQ（品質門檻）：** 對同卡 Base，CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05，且至少一項獨立改善（CLAP 下界 > 0、FAD 上界 < 0 或 KL 上界 < 0）。只滿足非劣 = NONINF（no degradation），不等於 genuine improvement。near miss（例如 FAD 上界 +.512）仍為 FAIL〔MvB〕。

## 標籤定義

| 標籤 | 用法 |
|---|---|
| CONFIRMED | 預註冊比較，在 ≥2 個獨立訓練 seed 或不相交樣本上方向一致，且各自 CI 不含 0 |
| DESCRIPTIVE | 描述統計、預註冊為描述性的量測（如 B3），或單一 seed 的完整結果 |
| PRELIMINARY | 單一 seed 的篩選或探索性結果，方向有提示性但未複驗 |
| HYPOTHESIS | 機制推論，尚未以受控實驗檢驗 |
| FAILED | 預註冊 gate 未通過或否定結果 |
| PENDING | 尚在排隊或執行、或資料尚未取得 |

證據強度（矩陣欄）：**已驗證／初步支持／未解決／相反證據**。

## 來源代號

| 代號 | 檔案（皆在 專案根目錄(本機研究資料夾) 下） |
|---|---|
| RA | `tmp\expr4_report_20261221\REPORT_ASSETS.md` |
| MvB／ABS／LEG | 同目錄 `tables\master_vs_base.md`／`absolute_metrics.md`／`legacy_ext_vs_base.md` |
| Q4T／XG／TV／DB | `tables\q4_factorial.md`／`cross_gpu.md`／`training_variability.md`／`ddpo_beta.md` |
| ARc1／ARf／ARC／SET／MISC | `tables\ar_vs_fixed_c1.md`／`ar_vs_formal.md`／`ar_controller_summary.md`／`settings_arms.md`／`misc_contrasts.md` |
| INC | `expr4_phase2_wt\expr4\ext\docs\PHASE2_INCREMENT_2026-12-20.md`（§ 為節號） |
| R1219／25EF／WS2 | 同目錄 `PHASE2_RESULTS_2026-12-19.md`／`PHASE2_W25EF.md`／`PHASE2_WS2_2026-12-20.md` |
| 25I／25K／25L／25N／25O | 同目錄 `PHASE2_W25I_PREREG.md` 等 |
| V1P／AUD／DB3 | 同目錄 `PHASE2_V1_VS_15_PREREG.md`／`NFT_OFFICIAL_RUBRIC_AUDIT.md`／`PHASE2_DDPO_B3_PREREG.md` |
| XM／P1A／PRE／Q4S | 同目錄 `EXPR4_EXTENSION_MATH.md`／`P1A_LEARNING_CURVE_AND_REWARD_HACKING.md`／`PREREG.md`／`PHASE2_Q4_SELECTION.md` |
| RM | `tmp\expr4_reg_math\src\expr4\ext\docs\DDPO_NFT_REGULARIZATION_MATH.md` |
| FR／MET | `expr4_phase2_wt\expr4\results\final_report.md`／`expr4_phase2_wt\expr4\METHODS.md` |
| BLS | `final_project\deliverables_20261221\BLIND_LISTENING_STATUS.md` |

---

## 0. 三種現象先分開

| 現象 | 操作定義（本文件用法） | 代表案例 |
|---|---|---|
| **Reward hacking** | 訓練 reward（M3）上升，同時獨立品質指標下降 | NFT s43：ΔM3 +1.170 [.948,1.378]、ΔFAD +4.572 [2.943,5.902]；s44：ΔM3 +1.094、ΔFAD +2.711〔MvB〕；Expr4 A3 驗證 M3 +0.677 而測試集 FAD +5.89〔FR〕 |
| **Optimization collapse** | 品質下降，M3 不升反降或不變，drift／梯度爆增 | 1686（s42）：ΔM3 −.548 [−.923,−.184]、ΔFAD +11.306〔MvB〕；Rubric-like：ΔM3 −3.363、ΔFAD +13.511〔MvB〕；legacy T10/T11/T12/T13 ΔM3 −2.689／−2.747／−2.625／−1.587〔LEG〕 | 〔12/20 數值稽核註記：此處 drift 是逐輪、單一 prompt 的 on-policy `reference_deviation`;固定 Base bank 上第 200 輪 s42/s43/s44 的 velocity MSE 只差 1.35–2.4 倍，見 `ext/docs/NUMERICAL_AUDIT_2026-12-20.md` A3。〕
| **Training stochasticity** | 同設定（同訓練指紋）重跑的差異 | 5090 三次 FAD 18.0／13.6／14.6；5070 Ti 15.4／13.4／14.8〔RA〕；同卡同指紋 ctrl − R01 ΔFAD −2.000 [−2.881,−1.168]〔TV〕 |

正式 NFT 在三者之間：s42 的 7 個重跑（兩張卡）第 200 輪 ΔM3 介於 −.548 與 +.249，而 ΔFAD 全部 ≥ +6.626〔MvB〕。**品質退化每次都出現；M3 是否上升依 run 而定。**

---

## 1. 總表

| 假說 | 證據強度 | 一句話 | 研究型態 | 下一個最低成本、最高資訊量的實驗 |
|---|---|---|---|---|
| H1 RM 最佳化誘發偏差 | 初步支持 | M3 的低通偏好已複驗（CONFIRMED）；NFT 利用它只有相關證據，且 s42 退化時 M3 未必上升 | 量測 confirmatory；連結 exploratory | 用既有 EVD 音檔跑一個未參與訓練的品質預測器（純推論） |
| H2 reference 太弱 | 已驗證（正式係數等同不存在）；「加強就優於 Base」未獲支持 | B3 三個 seed：梯度比 ≤ .016%、一步位移 ≤ .28% | B3 descriptive；劑量與 Q4 confirmatory 方向 | 等已排程的 DDPO B3（PENDING） |
| H3 LR／有效更新過大 | 已驗證（200 輪時降 LR 減輕退化）；修正或延後未解決 | Q4 LR 主效果三 seed 方向一致 | confirmatory 方向 | 既有 r050/r100 checkpoint 純推論 EVD，檢驗時間重標（或等 matched LR，PENDING） |
| H4 timestep 設定 | 相反證據（數量／抽樣變異）；分布偏小 t 未測 | 16 個 timestep 更差、分層無益 | exploratory／descriptive | 不建議優先投 GPU；先看 B3 已預註冊的逐 timestep 描述 |
| H5 group size／reward 正規化 | 未解決（部分相反證據） | 固定輪數下 G 與估計量不改善；多 prompt batch std 未測 | exploratory | 等 official-like light；單因子「正式 + pooled」臂 |
| H6 old policy／EMA | 未解決 | 拿掉 old-policy 衰減更糟（單 seed）；EMA 評估權重未測 | exploratory | 實作 EMA 後跑 1 臂（中成本、低優先） |
| H7 backbone（v1 vs 1.5） | 未解決（PENDING） | v1 結果尚未產出 | 預註冊 descriptive | 等 `P2_V1_*`（已部署） |
| H8 實作／數值問題 | 相反證據 | NFT loss 與官方逐行一致；各項 parity 通過 | 稽核 confirmatory | 回收 `P2_VAR_WS2_evd_repeat`；`P2_REG_ckpt_diag`（草稿） |
| H9 訓練隨機性 | 已驗證（主導幅度與 M3 符號）；作為唯一原因：相反證據 | 重跑 FAD 差可達 4.4，但退化每次都出現 | descriptive | 不再加 s42 重跑；之後方法比較至少 3 個訓練 seed |
| H10 交互作用 | 已驗證（LR × reference，3 seeds）；多因子 Rubric-like：初步 | LR 與 reference 互為替代的煞車 | confirmatory 方向 | Rubric-like 單因子回退（LR 改回 1e-4）1 臂 |

---

## 2. 逐項證據

### H1　RM optimization-induced bias（M3 偏差被最佳化放大）

**假說：** M3 對某些與品質無關的特徵（特別是頻寬）有偏好；NFT 沿此方向最佳化，使 M3 上升而真實品質下降。

**支持證據**
- **M3 低通偏好（CONFIRMED，作為 RM 性質）：** 4 kHz 低通、恢復 loudness 後，M3 來源交互（Base 生成來源效果 − 真實參考來源效果）在 68 題不相交複驗為 +.304 [.217,.397]；先前 32 題為 +.321 [.175,.459]。gain-only +.002 [−.005,+.014]，FFT null 0。CLAP 交互為 −.056 [−.081,−.031]，方向相反〔INC §3〕。
- **劑量（DESCRIPTIVE）：** 對 Base 音訊做 6 kHz 低通，M3 −.828 → −.697；≤2 kHz 則大幅下降〔25I〕。
- **同 prompt 內相關（DESCRIPTIVE，相關非因果）：** V20 驗證集扣除 prompt 平均後，M3 與頻譜重心 Spearman −.45 [−.67,−.20]、與 HF 比 −.54 [−.66,−.38]〔P1A §3a〕。
- **Best-of-N（DESCRIPTIVE）：** N=1→32 依 M3 選樣，NFT 池 M3 −.473 → 1.340，CLAP .119 → .169，仍低於 Base 池 CLAP .237 → .235〔RA〕。NFT 只有 637/1,600 個候選落在與 Base 共同的 M3 區間，配對 CLAP 差 −.109 至 −.103〔R1219〕。
- **典型 hacking 案例：** NFT s43／s44 ΔM3 +1.170／+1.094，ΔFAD +4.572／+2.711〔MvB〕；Expr4 A3 驗證 M3 +0.677（第 150 輪 +0.795），測試集 ΔFAD +5.89 [4.07,7.18]〔FR〕〔P1A〕。
- **一致的頻譜特徵：** s42 正式 NFT 重心 568–622 Hz，Base 1,755 Hz〔ABS〕；RC 離線分析中，NFT 臂的頻譜支持扣分比例 .62–.80，Base 無扣分比例 .90，c=1 扣分比例 .13〔25I〕。

**反對證據／限制**
- s42 重跑在第 200 輪 ΔM3 介於 −.548 與 +.249，1686 的 CI 完全 < 0，但品質一樣崩壞〔MvB〕。單靠「騙到 reward」不能解釋這部分。
- 先前探針中 1 kHz 低通使 M3 −0.81 sd，而 NFT 終點重心約 570–620 Hz，已超過 M3 偏好的頻寬〔XM §2.1〕。這表示 NFT 越過了 M3 的最佳點（HYPOTHESIS）。
- Rubric-like（ΔM3 −3.363）與 legacy T10–T13（ΔM3 −1.587 到 −2.747）崩潰時 M3 大幅下降〔MvB〕〔LEG〕，所以崩潰不需要 reward 上升。
- RC 修正 reward（κ=1）未通過離線 gate O2：正式 NFT u200 的 Δr′ CI 上界 +.116 未 < 0〔25I〕（FAILED），因此沒有以訓練介入檢驗「移除頻譜誘因」。
- M3 的輸入包含 CLAP audio embedding，且與評估用 CLAP 同為 `music_audioset_epoch_15_esc_90.14.pt`〔FR §3、§6〕。CLAP 不是完全獨立於 M3 的指標。

**現有實驗：** X05（`P2_A1_matched_lpf` 32 題；Slurm `1696` 68 題）、X06_bonpool、X08、P1A、RC 離線（`ext/analysis/p2_rc_offline.py`）、`P2_Q4_high_weak_s43_u200`／`_s44_u200`、Expr4 A3。

**尚缺對照：** 未參與訓練的獨立品質預測器（審計建議補 SongEval／Audiobox-Aesthetics〔AUD §6.3〕）；移除頻譜誘因的訓練介入（修訂版 RC 須新預註冊與新樣本〔25I〕）；人類盲聽（PENDING〔BLS〕）。

**證據強度：初步支持。** RM 偏差本身已複驗；「NFT 退化由利用該偏差造成」仍是有相關證據的 HYPOTHESIS。

**下一個實驗：** 以既有 D100 EVD 音檔（Base、正式 NFT s42/s43/s44、c=1、DDPO）跑一個未參與訓練的品質預測器，純推論、不訓練。叢集上可用的權重：待確認。
- 若 s43/s44（M3 上升）的獨立預測器分數也下降，與 s42 一致 → 支持「M3 上升是 hacking」。
- 若獨立預測器只在頻譜崩壞最嚴重的 run 下降 → 退化更像 optimization collapse，與 M3 是否上升無關。

### H2　Reference 太弱

**假說：** 正式 c_ref = 1e-4 對 drift 沒有約束力，policy 可以無錨地遠離 Base。

**支持證據**
- **B3 真模型梯度分解（DESCRIPTIVE，三個 seed 重現）：** c=1e-4 時，reference／policy 加權梯度比最多 1.5e-4（≤ .016%），一步 AdamW 位移變化最多 .0028（.28%），五個 run 全部符合預註冊標準〔INC §5〕。R03 u200 的比值為 .0104–.0190%、位移差 .064–.075%〔25EF〕。X08 固定向量估計為 .042%〔R1219〕。理論上限 ≤ 8e-4〔XM §2.2〕。
- **拿掉也沒差（PRELIMINARY，單 seed）：** T41（c=0）絕對 FAD 18.61，1686 為 18.01、R03 為 14.59〔LEG〕〔ABS〕，都在重跑範圍內。
- **劑量反應（DESCRIPTIVE，s42）：** c = .3／.6／1／3 的 ΔFAD 為 +1.442／+.764／+.464／+.275，ΔM3 為 +.528／+.310／+.196／+.051〔MvB〕。legacy c = 1e-3／1e-2／.1／1 為 +7.814／+8.010／+5.104／+.479〔LEG〕。
- **Q4 reference 主效果（強 − 弱，CONFIRMED 方向）：** ΔFAD s42 −5.437、s43 −2.081、s44 −1.475，CI 都 < 0〔Q4T〕。
- **強 reference 會自我限制：** 以 c=1 訓練的 run，第 200 輪梯度比只有 .105–.206，位移變化 .046–.093〔INC §5〕。
- **跨方法（理論係數，CONFIRMED 代數）：** DDPO β=.04 的 KL 等效 velocity-MSE 係數 βw_k 網格平均 4.428e-3，是 NFT c=1e-4 的 44.3 倍〔RM §0、§5.2〕。DDPO β=0（T13）崩潰：ΔFAD +16.186、ΔM3 −1.587〔LEG〕（PRELIMINARY，單 seed、舊 runtime）。

**反對證據／限制**
- **加強 reference 只做到不退化，沒有變好：** 200 輪 c=1 的 8 臂（高 LR 5 臂、低 LR 3 臂）中 0 臂 PASS、2 臂 NONINF（`c1_90_s44`、`q4_ls_s44`）〔MvB〕。FAIL 多因 FAD 上界 > +.50（例如 c1_90_s42 +.794、c1_70_s42 +.817）〔MvB〕。
- **訓練拉長仍會累積：** c=1 600 輪 ΔFAD +.861（5090）／+.799（5070 Ti），比 200 輪的 +.464／+.448 更差；c=3 600 輪 5090 的 FAD 上界 +.541，FAIL〔MvB〕。
- **以 M3 換品質：** 600 輪 c=3 − c=1：ΔFAD −.512／−.505，ΔM3 −.204／−.208（兩張卡）〔XG〕。
- Rubric-like 用 c=1e-3（正式的 10 倍）仍崩潰，但同時改了 LR 等多項〔MvB〕〔V1P〕。
- **邏輯上限：** reference 錨定 Base，最多把輸出拉回 Base，本身不能產生超越 Base 的品質。

**現有實驗：** B3（`P2_B3_NFT_exact_s42_v2`、`P2_B3_xseed_s43/s44_weak/strong`）、T07、T08、T09、T41、T42、`P2_REF_dose03/06/3_s42`、Q4 各格、`P2_NFT_boundary_c1/c3_s42_u600`（含 WS2）、AR 各臂。

**尚缺對照：** DDPO B3（`P2_B3_DDPO_*`，PENDING）；matched regularization 2×2（`P2_REG_*`，草稿、未部署〔RM §8〕）；AR s43/s44（PENDING）。

**證據強度：已驗證**——正式係數下 reference 項等同不存在（B3 描述性量測 × 3 seeds，加上劑量反應）。「加強 reference 會讓 NFT 優於 Base」**未獲支持**。

**下一個實驗：** 等已排程的 DDPO B3（預估約 1.6 GPU-hours〔DB3 §3.1〕）。它回答 DDPO 的 KL 項是否主動且具回復性，與 H2 直接互補。判定由 `p2_ddpo_b3.py::criteria` 機械計算：
- **SUPPORTED（≥2 個主要 seed 滿足 E1∧E2∧E3）** → 可說「正式 KL 是 DDPO 一步更新中主動、回復性的部分」（DESCRIPTIVE）。配合 T13 的 β=0 崩潰（單 seed），「reference 有效與否是兩法穩定性差異的一部分」成為較強的 HYPOTHESIS。
- **NOT SUPPORTED（≥2 seeds 滿足 A1）** → DDPO 的穩定應歸因於低 SNR、位移小等其他機制，H2 只解釋 NFT 這一側。
- **INCONCLUSIVE／PENDING** → 簡報只說「待驗證」。

可選、資訊量中等：NFT c = 4.428e-3（DDPO 網格平均等效值）s42 200 輪 1 臂，只用既有 override。因 T42（1e-3）與 T07（1e-2）都已崩潰，預期仍崩潰〔LEG〕。

### H3　LR／effective update 過大

**假說：** 在我們每步只有 16 項（1 prompt × 4 clips × 4 timesteps）的設定下，LR 1e-4 × 200 輪的累積更新過大；降 LR 等於沿同一路徑走得較慢。

**支持證據**
- **Q4 LR 主效果（低 − 高，CONFIRMED 方向）：** ΔFAD s42 −5.564、s43 −2.585、s44 −1.373；ΔCLAP +.0737／+.0359／+.0079〔Q4T〕。
- **各格：** 低 LR 弱 reference 對 Base 的 ΔFAD 為 +.336／−.216／−.119（s42/43/44），高 LR 弱 reference 為 +11.306／+4.572／+2.711〔MvB〕。
- **legacy：** T05（LR 1e-5）NONINF，ΔM3 +.009（幾乎不動）；T06（4e-5）ΔFAD +.406 [−.010,+.732]，FAIL〔LEG〕。
- **DDPO 也有同樣現象：** T11（2e-3）ΔFAD +18.238、T12（6e-3）+12.735，ΔM3 −2.747／−2.625〔LEG〕。
- **Rubric-like（LR 3e-4 等多項同時改變）：** ΔFAD +13.511、ΔM3 −3.363〔MvB〕（多因子混淆）。
- **先前專案的先驗（不同 reward 與模型）：** TDNFT R2 在 1.5 SFT 上用 LR 3e-4，第 10 輪 reference MSE 為 .0468／.486；LR 1e-4 時為 .0037／.0094〔AUD §3.2〕。
- **理論（HYPOTHESIS／MC）：** Adam 下軌跡只依賴 ηt（時間重標）；LoRA 雙線性加速在 LR 1e-4 約第 128 輪交越〔XM §2.2〕。變化點分析顯示 drift 約第 156 輪加速、reward 約第 174 輪回落〔P1A §1〕。 〔12/20 數值稽核註記：此處 drift 是逐輪、單一 prompt 的 on-policy `reference_deviation`;固定 Base bank 上第 200 輪 s42/s43/s44 的 velocity MSE 只差 1.35–2.4 倍，見 `ext/docs/NUMERICAL_AUDIT_2026-12-20.md` A3。〕

**反對證據／限制**
- 長程 gate `1716`（低 LR）與 `1717`（高 LR）都判 NOT_QUALIFIED，600 輪低 LR 未執行〔INC §4〕。所以「降 LR 是修正還是只是延後」沒有直接證據。
- 時間重標理論本身預測降 LR 只是延後（HYPOTHESIS）；c=1 在 600 輪比 200 輪差，與「累積」說一致〔MvB〕。
- 正式 LR 是在 1.5 SFT 上選的，不是 Base〔MET §9〕。NFT 的 lr × α/r 只有官方的 1/6〔AUD 附錄 A〕，「LR 過大」只相對於我們的低樣本設定成立。
- 跨方法的 matched LR（25o）PENDING。名目 LR 相同不等於有效步長相同〔25O〕。

**現有實驗：** `P2_Q4_modern_lowweak_s42`、`P2_Q4_lr4e5_ref1`、`P2_Q4_low_weak/low_strong_s43/s44_u200`、T05、T06、T11、T12、`P2_DDPO_lr3e4`、`P2_RUB_approx_ws2_s42`。T34（DDPO LR 2e-3 + 自適應 KL）：結果待確認（不在 REPORT_ASSETS 表中）。

**尚缺對照：** `P2_LR_ddpo_lr1e4_s42`、`P2_LR_ddpo_lr4e5_s42`、`P2_LR_nft_lr6e4_weak/strong_s42`（PENDING）；長程低 LR；時間重標檢驗。

**證據強度：已驗證**——在 200 輪時降 LR 減輕退化，三 seed 方向一致。「降 LR 是修正」**未解決**。

**下一個實驗：** 純推論。對 1686／rep2／rep3 既有 r050／r100 checkpoint 做 D100 EVD，與 LR 4e-5 第 200 輪比較（ηt 相當於 LR 1e-4 第 80 輪〔XM P2.5〕）。r100 checkpoint 是否存在：待確認。
- 若高 LR 第 50–100 輪與低 LR 第 200 輪品質相近 → 支持「降 LR = 延後」。
- 若低 LR 第 200 輪明顯較好 → 隨機遊走成分也有貢獻。

或等 25o matched LR（PENDING）。複驗門檻預先寫定為 FAD 點差 > 4.4 或 M3 點差 > .80〔25O〕：
- 若 NFT 6e-4 弱 reference 的 FAD 比 1686 高超過 4.4 → 「在 DDPO 的名目 LR 下，NFT 崩潰更嚴重」。
- 若 DDPO 1e-4／4e-5 的 M3 與 Base 無差 → 「DDPO 的穩定可能部分來自更新不足」（與 P1A 一致〔P1A §2〕）。

### H4　Timestep 設定

**假說：** 每 clip 只訓練 4/50 個 timestep（8%），且 shift 1 均勻網格比官方 shift 3 更偏重小 t，導致梯度雜訊大、偏重高頻細節。

**支持證據（「設定與官方不同」層面）**
- 官方取 90% 網格、70% 在 t > 0.5；我們 8%、50% 在 t > 0.5〔AUD §4、附錄 B〕。
- DiffusionNFT 論文 §4.3：偏重小 t 的加權會崩潰〔AUD §1.2〕。這是文獻，不是我們的實驗。

**反對證據**
- **更多 timestep 更差（PRELIMINARY，單 seed）：** T43（16 個）絕對 FAD 19.94（Δ +13.234），T45（8 個）12.59（Δ +5.890）〔LEG〕。
- **分層抽樣無益（FAILED／描述性否定）：** TS − 同卡控制 ΔFAD +1.304 [−.450,+3.520]，TS 對 Base 仍 +7.930〔INC §6〕〔MISC〕。另注意 TS 含約 ±4% 的 timestep 權重偏移〔25I〕。
- **DDPO 側：** T14（16 個）ΔFAD −.096，但 CLAP 下界 −.0298，FAIL；T44（8 個）在第 181 輪觸發 replay guard（.07109 > .05），無分數〔LEG〕〔INC〕。
- **機制上的反向解讀：** 降低每步雜訊反而讓共同方向（reward 傾斜）更一致地累積〔V1P 勘誤 1〕〔AUD §5.1〕（HYPOTHESIS）。

**現有實驗：** T43、T45、T14、T44、`P2_WS2_TS_s42_u200`、`P2_WS2_ctrl_weak_s42_u200`。

**尚缺對照：** 偏重大 t 的訓練分布（需新程式）。

**證據強度：相反證據**——針對「timestep 數太少或抽樣變異是主因」。「分布偏小 t」**未測（未解決）**。

**下一個實驗：** 不建議優先投 GPU。先讀 NFT／DDPO B3 已預註冊的逐 timestep 分布描述〔DB3 §4〕（不需新 GPU）。若 policy 梯度集中在小 t，再以新預註冊加新程式測試偏重大 t 的權重。

### H5　Group size／reward normalization

**假說：** G=4 的組內 std 正規化讓每輪推力恆定（Σ A_i² = G），微小的 M3 差異也被放大成滿額 advantage；官方與 Rubric 用跨 prompt std，不會如此。

**支持證據**
- **機制（HYPOTHESIS，代數為精確恆等式）：** |A| ≤ √3、r ∈ [.327,.673]；每個完整目標步讓群內 reward 平均恰好上升 s/5，與 reward 尺度無關〔XM §2.1、§2.3〕。
- **固定 rollout 預算（PRELIMINARY）：** T17（G8／100 輪）ΔFAD +1.914 [.840,2.810]；T18（G16／50 輪）−.063；T24（G32／25 輪）絕對 FAD 6.4〔LEG〕〔V1P〕。

**反對證據**
- 上述與更新次數混淆。固定輪數下 T20（G8／200 輪）絕對 FAD 15.6、T22（G2／400 輪）12.3〔V1P〕，都落在重跑範圍 13.4–18.0 附近，無法區分。
- advantage 估計量 shrink（T26）13.2、rank（T28）12.6〔V1P〕，都沒有修正。
- r 從未飽和（0%），「r 飽和導致不穩定」被正式紀錄否定〔XM §0.2、§2.3〕。
- pooled advantage 只在多因子組合中測過（Rubric-like、official-like）〔V1P〕。INC §6 認為「normalization 尺度等價於 LR 已涵蓋」，但 pooled 改變的是 prompt 間相對權重，不只是尺度。

**現有實驗：** T15–T24、T25–T28、`P2_RUB_approx_ws2_s42`、`P2_OFF_light_s42`（RUNNING〔RA〕）。

**尚缺對照：** 每次更新多個 prompt 加 batch std（需新程式，可移植 TDNFT R2〔AUD §6.2b〕）；official-like light 結果（PENDING）。

**證據強度：未解決**（G 與估計量單獨改變未見改善，屬部分相反證據；多 prompt batch-std 未測）。

**下一個實驗：** 先等 `P2_OFF_light_s42`，依預註冊與 1686、c=1 s42、T17 比較〔SET〕〔V1P 勘誤 6〕：
- 若崩潰程度接近 Rubric-like → 「在 1 prompt/update 的 trainer 中，LR 3e-4 + pooled 過於激進」。
- 若在 100 次更新時品質接近 Base → 先對照 T17（100 次更新、ΔFAD +1.914），排除更新次數差異後再談設定效果。

新增候選：單因子「正式設定 + `advantage: pooled`」s42 1 臂（既有 override，約 40 GPU-min，需新預註冊）。

### H6　Old policy／EMA

**假說：** old policy 的 soft update 設定或缺少 EMA 評估權重，使訓練不穩。

**支持證據**
- **拿掉 old-policy 衰減更糟（PRELIMINARY，單 seed、舊 runtime）：** T10（θ_old ← θ 每輪）絕對 FAD 42.33（Δ +35.629），ΔM3 −2.689〔LEG〕〔PRE〕。官方論文也指出 η=0 不穩〔AUD §1.2〕。
- **EMA：** 官方評估與存檔都用 EMA 權重，我們沒有〔AUD §1.2、§4〕；審計評為影響「中–低」〔AUD §4〕。

**反對證據（作為根因）**
- 正式設定的 old-policy 衰減與官方逐項相同〔AUD §4〕，所以它不是「設定錯」。
- d = min(.5, .001·round) ≤ .2，old policy 只落後最後一步的 ≤ .25，提供「相對目前策略」的信任域，**不是相對 reference 的錨**〔XM §2.3b〕。
- 第 2–175 輪 old_dev 都在數值底噪約 1.7e-4〔XM §0.2〕。
- 注意：XM P2.7 把 T10 稱為「無 EMA」，但 T10 是 old-policy 衰減 none〔PRE〕，不是 EMA 評估權重。不可把 T10 當成 EMA 證據。

**現有實驗：** T10、正式 A3。

**尚缺對照：** EMA 評估權重（需 trainer 新程式；無法從既有 checkpoint 事後重建〔AUD §5.6〕）。

**證據強度：未解決**（old policy 必要：PRELIMINARY；EMA：未測）。

**下一個實驗：** 實作官方 EMA（min((1+s)/(10+s), .9)〔AUD §1.2〕）並跑 s42 正式設定 1 臂，評估 EMA 權重。需新程式、審查與預註冊，成本中等；因影響評為中–低，優先度低。

### H7　Backbone compatibility（ACE-Step v1 vs 1.5）

**假說：** 退化與 ACE-Step 1.5 有關（Rubric 論文用 v1 有正面結果）。

**支持證據**
- 先前專案在 1.5 SFT 上套 Rubric 的 LR／LoRA 尺度，reference 偏移快約一個數量級〔AUD §3.2〕。

**反對證據**
- Rubric 論文本身在 v1 上報告：MF 200 次更新的 run 第 50／100 次比 150／200 次好；屬性任務在 20–40 次更新見頂；部分 rater 設定 CLAP 掉約 1/4–1/3〔AUD §2.2〕。退化不是 1.5 獨有（文獻，不同 RM）。

**現有實驗（皆 PENDING）：** `P2_V1_smoke_ws2`、`P2_V1_smoke_5090`、`P2_V1_base_evd`、`P2_V1_nft_formal_s42`（c=1e-4）、`P2_V1_nft_strong_s42`（c=1）〔V1P Part B〕。

**尚缺對照：** v1 多 seed（受 gate 控制）；兩個 backbone 上用同一組 Rubric-like (b) 超參數〔AUD §6.3〕。

**證據強度：未解決（PENDING）。**

**預先寫定的講法〔V1P〕**（v1 為單一 seed，一律 DESCRIPTIVE，比較只對 v1 自己的 Base）：
- **A：** v1 正式 NFT 也劣化，且 v1 強 reference 能拉回 Base → 「劣化與模型版本無關，主要來自 reference 強度與更新累積」。
- **B：** v1 正式 NFT 的 FAD 上界 ≤ +.50 → 「劣化與 1.5 有關」，觸發多 seed gate。
- **C：** v1 smoke 失敗或趕不上凍結 → 簡報寫 PENDING，不阻塞主報告。

v1 的限制：vocoder 頻寬上限 16 kHz，影響 centroid／rolloff 比較；shift 3.0；裁掉尾端約 31 ms，屬預註冊偏差；同 seed 不等於同 noise〔V1P〕。

### H8　Implementation／numerical issue

**假說：** 退化來自移植錯誤或數值問題。

**支持證據（數值雜訊確實存在）**
- refdev 數值底噪約 1.7e-4，與 bf16 捨入敏感性相符（來源未驗證）〔XM §0.2〕。
- GPU 非決定性被 NFT 動態放大（ctrl − R01 ΔFAD −2.0）〔INC §6〕。
- T44 replay guard 觸發（.07109 > .05）〔INC〕。
- RTX 4050 的 CLAP parity .004744 > .001〔R1219〕；5070 Ti 與 5090 的波形不逐位元一致（最大差 .913）〔WS2〕。

**反對證據（作為退化原因）**
- NFT loss（v±、r 映射、adaptive weighting、old decay、reference 項）與官方 `cbb14f84` 逐行一致〔AUD 結論 1〕。
- DDPO 的 code KL = w_k · velocity MSE，代數精確，CPU fp32 相對差 ≤ 4e-6〔RM §0、§7〕。
- B3 的 c=1 線性重建誤差 .0058–.0084 < .05〔INC §5〕。
- DDPO replay 最大差 3.3e-3，0 次事件〔FR〕。
- 推論端跨卡：同一 A3 checkpoint 的 DiD ΔFAD +.007 [−.104,+.122]；兩卡 Base ΔFAD +.062 [−.009,+.138]〔XG〕。
- 5070 Ti／5090 CLAP parity 最大差 2.9e-7〔WS2〕；管線重算最大差 0〔RA〕。
- 退化在兩張卡、兩種 runtime（R03 舊 formal runner 與新版 extension）、legacy 與 modern trainer 都重現〔MvB〕〔LEG〕。
- 凍結權重雜湊前後相同〔FR §3〕。

**現有實驗：** 審計、CPU 測試、X09、跨卡表、B3、`P2_WS2_clap_parity`。

**尚缺對照：** 真模型 bf16 下的 KL↔MSE 等效（`P2_REG_ckpt_diag`，草稿）；`P2_VAR_WS2_evd_repeat` 結果（k=0 是否與原 EVD 逐 clip 相同：待確認，不在 REPORT_ASSETS 表中）〔25K〕。

**證據強度：相反證據**——不是實作錯誤；數值非決定性只貢獻變異，不決定方向。

**下一個實驗：** 回收 `P2_VAR_WS2_evd_repeat`。若 k=0 與原 EVD 完全相同，run 間差異全部來自訓練〔25K〕。其次是 `P2_REG_ckpt_diag`（數分鐘）。

### H9　Training stochasticity

**假說：** 觀察到的差異（包括退化）主要是訓練隨機性。

**支持證據（變異很大）**
- 同指紋 s42 重跑絕對 FAD：5090 18.0／13.6／14.6（SD 2.31），5070 Ti 15.4／13.4／14.8（SD 1.03）〔RA〕〔TV〕。
- 同卡：5090 rep2 − 1686 ΔFAD −4.379 [−6.452,−2.479]；5070 Ti ctrl − R01 −2.000 [−2.881,−1.168]，都超出 prompt CI〔TV〕。
- M3 符號隨重跑改變（−.548 到 +.249）〔MvB〕。DDPO R04／R02 的 M3 為 −.177／+.072〔INC §1〕。
- DDPO β=.02 − β=.04 的方向依 seed 反轉〔DB〕。
- Q4 交互作用幅度 2.9–10.8〔Q4T〕。

**反對證據（作為唯一原因）**
- 所有正式 NFT run 都退化：s42 七次（兩卡）、s43、s44、legacy T03/T04。最小 ΔFAD 為 s44 的 +2.711，CI 全部 > 0〔MvB〕〔LEG〕。
- 重心全部 ≤ 1,107 Hz，Base 為 1,755 Hz〔ABS〕。

**現有實驗：** `P2_VAR_nft_formal_s42_5090_rep2/rep3`、`P2_VAR_nft_formal_s42_ws2_rep3`、R01–R04、ctrl、Q4 s43/s44、DDPO s45/s46。

**尚缺對照：** 每個方法比較 ≥3 個訓練 seed 的 run-level 統計。

**證據強度：已驗證**——訓練隨機性主導效果幅度與 M3 符號。作為退化「存在」的解釋：**相反證據**。

**下一個實驗：** 不再加 s42 重跑（資訊量低）。回收 `P2_VAR_WS2_evd_repeat` 做分解；之後的方法比較以 ≥3 seeds 為單位，單一 seed 差異小於 4.4 FAD 不解讀〔25O〕。

### H10　Interaction（多因子交互）

**假說：** 退化需要多個因子同時「不保守」：高 LR、弱 reference、長訓練、激進的 batch／timestep 設定。

**支持證據**
- **Q4 交互作用（CONFIRMED 方向，3 seeds，預註冊 factorial）：** FAD +10.810 [8.195,13.044]／+4.406 [3.076,5.542]／+2.915 [1.754,4.012]；KL +.929／+.351／+.248；CLAP −.1550／−.0779／−.0225，CI 都不含 0〔Q4T〕。降低 LR 或加強 reference，任一項就足以把品質拉回 Base 附近：兩者互相替代。
- **Rubric-like（多項同時激進）：** 相對同卡正式 ctrl，ΔFAD +6.886、ΔM3 −3.355〔SET〕（PRELIMINARY，單 seed）。
- **c × 輪數：** c=1 600 輪比 200 輪差〔MvB〕。DDPO 的 β × LR：T13、T11/T12〔LEG〕。G × 輪數〔V1P〕。

**反對證據／限制**
- 交互作用部分來自「地板效應」：強 reference 或低 LR 的格已在 Base 附近，沒有可再修正的空間。所以這是「替代」，不是「協同」。
- M3 交互的符號依 seed 而變：s42 −.820，s43 +.711，s44 +.886〔Q4T〕。
- Rubric-like 同時改了 5 項以上，無法歸因。

**現有實驗：** Q4 12 格、`P2_RUB_approx_ws2_s42`、`P2_OFF_light_s42`（RUNNING）、u600 各對。

**尚缺對照：** Rubric-like 單因子消融；official-like 結果；matched LR（PENDING）。

**證據強度：已驗證**（LR × reference 對品質，3 seeds）；多因子 Rubric-like 為**初步**。

**下一個實驗：** Rubric-like 單因子回退，「Rubric-like 但 LR 改回 1e-4」s42 1 臂（既有 override，約 40–60 GPU-min，需新預註冊）。
- 若不再崩潰 → LR 是 Rubric-like 崩潰的主因，與 H3 一致。
- 若仍崩潰 → pooled／39 timestep 的貢獻需要再拆。

---

## 3. 目前最佳整體解釋（HYPOTHESIS，不得當成結論引用）

1. M3 對生成音訊有局部的低通偏好（CONFIRMED，68 題複驗）。M3 幾乎不看文字（先前研究：自身 vs 打亂 prompt +0.009 [−0.146,0.171]〔XM §2.1〕），所以這是跨 prompt 共同的最佳化方向。
2. NFT 的組內正規化讓每輪推力恆定〔XM §2.3〕。正式 c=1e-4 的 reference 等同不存在（B3 × 3 seeds）；old policy 只跟隨目前策略，不錨定 Base。
3. 在 LR 1e-4 × 200 輪下，累積更新越過 M3 可信的頻譜區域，之後 M3 可能上升（s43/s44）也可能下降（s42 重跑）：hacking 與 collapse 是同一條軌跡上的不同階段。
4. GPU 非決定性被這個動態放大，造成很大的 run 間變異。
5. 降 LR 與加強 reference 都是煞車：能「不退化」，但目前沒有任何強 reference 臂顯示獨立品質提升。

---

## 4. 待凍結後更新的 PENDING 清單（2026-12-20 18:00 快照）

| 項目 | ID | 狀態〔RA〕 | 影響的假說 |
|---|---|---|---|
| AR s43/s44（5090，三種控制器） | `P2_AR_{pi,dual,prop}_d12_s43/s44` | NOT_STARTED | H2 |
| AR pi 跨卡 | `P2_AR_WS2_pi_d12_s43`（RUNNING）、`_s44` | RUNNING／NOT_STARTED | H2 |
| 5070 Ti 固定 c=1 s44 | `P2_WS2_strong_s44_u200` | NOT_STARTED | H2 |
| DDPO β=.02 s46 | `P2_DDPO_b02_s46` | NOT_STARTED | H9 |
| official-like light | `P2_OFF_light_s42` | RUNNING | H5、H10 |
| matched LR | `P2_LR_*`（25o） | 未出現在表中：PENDING | H3 |
| ACE-Step v1 | `P2_V1_*`（25p） | 未出現在表中：PENDING | H7 |
| DDPO B3 | `P2_B3_DDPO_*`、`P2_B3_BANK_*` | 未出現在表中：PENDING | H2 |
| 頻譜 CPU job | Slurm `1748` | SUBMITTED | 圖 c |
| 人類盲聽 | — | 平台已部署，正式受試者 0〔BLS〕 | 全部 |

**AR 的 25n 判定，依 s42 已知值換算（算術推導，非新結果）：**
- s42 AR-pi 為 NONINF，不是 PASS〔MvB〕。所以判定 1「≥2/3 seeds GQ PASS」需要 s43、s44 **都** PASS。
- s42 AR-pi − 固定 c=1 的 ΔM3 = −.165〔ARc1〕：
  - 判定 1 的「三 seed M3 平均高於固定 c=1」需要 s43、s44 的 ΔM3 合計 > +.165（平均 > +.083）。
  - 判定 2（部分成立）的「平均高於 c=1 至少 .10」需要 s43 + s44 ≥ +.465（平均 ≥ +.233）。
- 25l 的單 seed 晉級規則：s42 沒有任何臂符合（AR-pi／dual 的 ΔM3 對 c=1 為負，prop 與兩個 ws2 劑量臂 GQ FAIL）〔ARc1〕〔MvB〕。依 25l，s42 篩選本身是否定結果；s43/s44 是 25n 在 s42 結果前預先部署的〔25N〕。

## 5. 來源之間的不一致（照實記錄）

1. **s42 Q4 交互作用有兩個版本：** 〔25EF〕新版基線 FAD +10.725 [8.120,12.986]（低弱／高強格用早期 runtime 的 T06/T09）；〔Q4T〕〔RA〕+10.810 [8.195,13.044]（四格都用 modern 重跑）；〔INC §4〕寫「+10.7」。本文件採〔Q4T〕。
2. **正式 reference 梯度比：** X08 為 .042%、cos −.809〔R1219〕；B3 s42 第 200 輪為 1.5e-4（.015%）、cos −.26〔INC §5〕。方法與 prompt 數不同，兩者都 < .1%，但 cos 大小差很多。
3. **「βκ_j = 正式 NFT c 的 1.1–78 倍」〔DB3 §2〕** 只涵蓋 4 個診斷 grid 點。完整 50 點網格是 0.16×–620×，平均 44.3×〔RM〕。β/c = 400× 的直接比法是錯的。
4. **DDPO 的 FAD 在 dev 與 test 不一致：** A1 在 D100 為 ΔFAD −.420 [−.806,−.049]〔MvB〕，在 Expr4 測試集為 −.05 [−.29,+.18]〔FR〕。不得宣稱 DDPO 改善 FAD。
5. **測試集使用：** 〔PRE §0〕規定延伸實驗不得使用 Expr4 測試集；〔P1A〕重用了正式測試集，標為「探索性，未用於任何選擇」。屬重分析，但與規則字面有張力。
6. **最小可解讀效果：** 〔INC §6〕寫「約 2 FAD」（依 ctrl − R01），25k 重跑後〔RA〕〔25O〕改為約 4.4（5090 全距）。採 4.4。
7. **〔V1P〕「劣化主要隨更新次數累積」** 已由同文件勘誤 1（T22）修正為「主要因素之一，但不是唯一」。
8. **〔XM P2.7〕稱 T10 為「無 EMA」**，但〔PRE〕定義 T10 為 old-policy 衰減 none。見 H6。
9. **進位差：** X05 CLAP 交互 −.055〔RA〕vs −.056〔INC〕；A3 KL CI [.336,.712]〔FR〕vs [.343,.710]〔P1A〕。屬重抽差，可忽略。
10. **圖註措辭：** `mean_spectrum_D100_all_arms.png` 標「展示案例，非無偏統計樣本」，但圖註同時寫「使用 D100 全部 100 首、未挑選」。應改為「單一訓練 seed」以免誤解。
