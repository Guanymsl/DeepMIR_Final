# S3　Phase 2（12/17–12/20）與 Phase 3（12/21–）：分析、數學與機制

- **範圍：** Expr4 延伸研究 Phase 2／2X 與 Phase 3。每個研究方向寫研究動機、數學、設計、控制變因、結論、統計顯著性、限制與標籤。數值主表由另一份 section 產出，本節只列代表性數字。
- **撰寫：** 2026-12-22，唯讀盤點。沒有連線叢集，也沒有改動任何既有檔案。
- **遠端快照：** `report_latest/` 是遠端報告 pipeline 輸出的本機複本，建置於 2026-12-21 16:51Z（台灣 12/22 00:51）。在這之後才完成的實驗不在其中，本節一律標為 PENDING／未查到。
- **自算內容：** 標「自算」的數字是我從已開啟的檔案直接算出來的；標「我的綜合」「HYPOTHESIS」的是推論。兩者都不是原文件的結論。

---

## 0. 讀法

### 0.1 資料層級

| 層級 | 定義 | 本節用法 | 出處 |
|---|---|---|---|
| D100 開發集 | 從 train 端 pool 挑出 100 個 MusicCaps prompt，排除 Expr4 train／val／test／human；每 prompt 1 首、CFG 1、50 步、10 s；FAD／KL-PaSST 對照 D100 的 10 s 參考音檔 | Phase 2 的所有 GQ 與 CI（development 證據） | PRE:15–29 |
| V20 validation | Expr4 validation 20 首，訓練中監測 | 學習曲線 | PRE:27 |
| Phase 3 validation | 20 個 VAL prompt，用來選 checkpoint | Phase 3 選點 | P3SPEC:23 |
| 正式 test | Expr4 test 100 首。Phase 2 不得使用（PRE:12–13）；Phase 3 只使用一次（P3T:7）；Phase 1 原始臂的 test 統計見 P1A:102–109 | Phase 3 結果、Phase 1 參照 | 同左 |
| 真人盲聽 | 本節開啟的文件顯示為 PENDING（BLS:9–11；P3H 無資料）；之後各版問卷的狀態見 S4 | 本節不引用任何人評結論 | BLS、P3H |

### 0.2 GQ 品質門檻

- 一律相對同卡 Base 判定：CLAP 95% CI 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05。〔HO:47；W26L:54〕
- **PASS：** 三個界都通過，且至少一項獨立指標有改善。
- **NONINF：** 三個界都通過但沒有改善。這是非劣，不是等價。〔P3T:29–30〕
- **FAIL：** 其餘情形。

### 0.3 統計顯著性的共同限制（全節適用）

- **CI 的來源：** prompt-paired bootstrap，4,000 次；FAD 用 1,000 次並重估 cohort。它只涵蓋 prompt 抽樣，**不含訓練 seed 變異**。〔T:matched_lr:3；INC:3〕
- **直接證據：** 同一設定重跑兩次，CI 也會排除 0，所以「CI 排除 0」不等於「跨 seed 可重現」。
  - 5090 rep3 − rep2：ΔFAD +0.924 [+0.344, +1.584]，ΔM3 −0.194 [−0.330, −0.049]。〔T:training_variability:7〕
  - 5070 Ti rep3 − ctrl：ΔFAD +1.420 [+0.803, +2.200]。〔T:training_variability:11〕
- **同設定重跑的絕對 FAD：** 5090 為 18.0／13.6／14.6（SD 2.31），5070 Ti 為 15.4／13.4／14.8（SD 1.03）〔RA:94–95〕，差距可達約 4.4 FAD〔RA:227〕。單 seed 的差異若小於這個範圍，不能解讀為設定效果〔V1P:110–113〕。
- **Phase 3 的「replicated」：** 指三個 seed 同號且 s42 的 CI 排除 0。這是同號陳述，不是 seed 層級的檢定。〔P3T:15–19〕

### 0.4 標籤

| 標籤 | 意義 |
|---|---|
| CONFIRMED | 預註冊，且已重現（或是數學推導加獨立重推導） |
| DESCRIPTIVE | 描述性：單 seed，或未預註冊 |
| PRELIMINARY | 只有部分 seed，或只有中間結果 |
| FAILED | 方法沒有通過自己的 gate |
| NO-EFFECT | 沒有可偵測的效果 |
| PENDING | 尚未產生結果 |
| RETRACTED | 先前的說法已撤回或修正 |

### 0.5 來源代號

路徑相對於 `深度學習於音樂分析及生成/`。`report_latest/` 不在該資料夾內，是遠端快照的本機複本。

| 代號 | 路徑 |
|---|---|
| PRE | `expr4_phase3_wt/expr4/ext/docs/PREREG.md` |
| R1219 | `expr4_phase3_wt/expr4/ext/docs/PHASE2_RESULTS_2026-12-19.md` |
| INC | `expr4_phase3_wt/expr4/ext/docs/PHASE2_INCREMENT_2026-12-20.md` |
| NUM | `expr4_phase3_wt/expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md` |
| P1A | `expr4_phase3_wt/expr4/ext/docs/P1A_LEARNING_CURVE_AND_REWARD_HACKING.md` |
| Q4S | `expr4_phase3_wt/expr4/ext/docs/PHASE2_Q4_SELECTION.md` |
| MATH | `expr4_phase3_wt/expr4/ext/docs/EXPR4_EXTENSION_MATH.md` |
| AMD | `expr4_phase3_wt/expr4/ext/docs/PHASE2_AMENDMENT.md` |
| EF | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25EF.md` |
| WS2 | `expr4_phase3_wt/expr4/ext/docs/PHASE2_WS2_2026-12-20.md` |
| W25I | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25I_PREREG.md` |
| W25K | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25K_PREREG.md` |
| W25L | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25L_PREREG.md` |
| W25N | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25N_PREREG.md` |
| W25O | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25O_PREREG.md` |
| LOO | `expr4_phase3_wt/expr4/ext/docs/PHASE2_W25R_RUB_LOO_PREREG.md` |
| V1P | `expr4_phase3_wt/expr4/ext/docs/PHASE2_V1_VS_15_PREREG.md` |
| V1I | `expr4_phase3_wt/expr4/ext/docs/PHASE2_V1_IMPL.md` |
| V1D | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_V1DDPO_PREREG.md` |
| AR2P | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_AR2_PREREG.md` |
| W26F | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_W26F_PREREG.md` |
| W26L | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_W26L_PREREG.md` |
| REGP | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_REG_PREREG.md` |
| RUBP | `expr4_phase3_wt/expr4/ext/docs/PHASE2X_RUBRIC_PREREG.md` |
| DB3 | `expr4_phase3_wt/expr4/ext/docs/PHASE2_DDPO_B3_PREREG.md` |
| AUD | `expr4_phase3_wt/expr4/ext/docs/NFT_OFFICIAL_RUBRIC_AUDIT.md` |
| MTH | `expr4_phase3_wt/expr4/METHODS.md` |
| IR26I | `expr4_phase3_wt/expr4/phase3/reviews/INDEPENDENT_REVIEW_P26I.md` |
| HO | `expr4_phase3_wt/notes/RESEARCH_HANDOFF_LATEST.md` |
| RPT | `expr4_phase3_wt/notes/expr4_phase2_report/EXPR4_PHASE2_RESEARCH_REPORT_20261220.md` |
| RCM | `expr4_phase3_wt/notes/expr4_phase2_report_drafts/ROOT_CAUSE_EVIDENCE_MATRIX.md` |
| OUT | `expr4_phase3_wt/notes/expr4_phase2_report_drafts/REPORT_DRAFT_OUTLINE.md` |
| BRV | `expr4_phase3_wt/notes/expr4_phase2_reviews/RUBRIC_BRANCH_REVIEW_9954a3b.md` |
| P3SPEC | `expr4_phase3_wt/expr4/phase3/docs/PHASE3_SPEC_TEAMMATE.md` |
| P3PRE | `expr4_phase3_wt/expr4/phase3/docs/PHASE3_PREREG.md` |
| P3M | `expr4_phase3_wt/expr4/phase3/docs/MATH_CHECKS_P3.md` |
| P3S42 | `expr4_phase3_wt/expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md` |
| P3T | `expr4_phase3_wt/expr4/phase3/docs/P3_THREE_SEED_RESULTS_20261221.md` |
| P3E | `expr4_phase3_wt/expr4/phase3/docs/P3E_PREREG.md` |
| P3AUD | `expr4_phase3_wt/expr4/phase3/docs/P3_SPEC_STATUS_AUDIT_20261221.md` |
| P3FR | `expr4_phase3_wt/expr4/phase3/final_report.md` |
| S0 | `expr4_phase3_wt/expr4/phase3/docs/offline_report.md` |
| P3TS | `expr4_phase3_wt/expr4/phase3/tables/training_stability.csv` |
| P3H | `expr4_phase3_wt/expr4/phase3/tables/table07_human_preference.md` |
| PROG | `expr4_phase3_wt/expr4/presentation_20261222/RESEARCH_PROGRESS_20261221.md` |
| BLS | `final_project/deliverables_20261221/BLIND_LISTENING_STATUS.md` |
| RA | `report_latest/REPORT_ASSETS.md` |
| RCPT | `report_latest/RECEIPT.json` |
| T:&lt;name&gt; | `report_latest/tables/<name>.md`（`reg_shape`、`rubric_port`、`rsf_single_factor` 另有同名 `.csv`） |
| B3J／B3T | `report_latest/b3_ddpo/ddpo_vs_nft_b3_summary.json`／`ddpo_vs_nft_b3_table.md` |

---

## 1. Reward hacking、低通偏好與頻譜

**動機：** Phase 1 的正式 NFT 讓 M3 上升，但在正式 test 上 CLAP −0.114、KL +0.523、FAD +5.89（Holm 校正）〔P1A:102–109〕。本節要確認三件事：
- (a) M3 本身是否偏好低通；
- (b) NFT 是否沿這個方向移動；
- (c) 在 M3 相同時，品質是否較差。

**數學：**
- **NFT 的 reward tilt：** group-std advantage A = (R − R̄)/(s + 1e-4)。G = 4 時 |A| ≤ √3，r = 0.5 + A/10 ∈ [0.327, 0.673]，所以 A_max = 5 的 clip 永遠不會生效。每次完整的目標步讓平均 reward 上升 s/5，與 reward 的尺度無關（複製子動態）。〔MATH:22, 186–212〕
- **含意：** NFT 只看 group 內的排序。只要某個方向能讓 M3 穩定區分樣本，它就會被推動，包括與品質無關的頻譜方向。
- **X05 來源交互：** Δ = [M3(LPF(x_Base)) − M3(x_Base)] − [M3(LPF(x_ref)) − M3(x_ref)]，即低通處理在 Base 片段上的效果減去在參考音檔上的效果。〔INC:54〕

**設計與控制：**
- **X05：** 對 D100 參考與 Base 片段做 4 kHz 低通，並設五種控制：loudness 恢復、RMS 恢復、未補位準、gain-matched、gain-only，外加 FFT null。〔INC:56–63〕
  - 68 題與先前的 32 題互不相交。〔INC:65〕
- **X06：** {Base, DDPO, NFT} × D100 前 50 題 × 32 個 seed，以 M3 做 BoN，並在兩臂共同的 M3 區間內配對比較。〔PRE:78；R1219:19〕
- **P1A：** V20 學習曲線、頻譜特徵、逐 prompt 相關。〔P1A:12–57〕
- **Phase 3 Stage 0：** LPF 4／6／8 kHz、雜訊、MP3 變體，以 M3／CE／PQ／R1／R2 評分。〔P3SPEC:33；S0:151–163〕

**結果：**

| 證據 | 數值 | 層級 | 出處 |
|---|---|---|---|
| X05：4 kHz 低通、恢復 loudness（主要，68 題） | M3 交互 +.304 [.217, .397]；CLAP 交互 −.056 [−.081, −.031] | D100 參考／Base | INC:58 |
| X05：gain-only／FFT null | +.002 [−.005, +.014]／0 | 同上 | INC:62–63 |
| X05：先前 32 題 | +.321 [.175, .459] | 同上 | INC:65 |
| Base 6 kHz 低通劑量 | M3 −.828 → −.697 | D100 | W25I:13 |
| Stage 0：M3 對 B0 的 6 kHz LPF | +0.131 [0.094, 0.169] | Phase 3 離線 | S0:151–163 |
| Stage 0：Audiobox z 對 B0 的 LPF | 6 kHz −0.517；4 kHz −0.698 | Phase 3 離線 | S0:151–163 |
| P1A：NFT 在 V20 的頻譜（round 0 → 200） | centroid 1645 → 581 Hz；HF 0.0072 → 0.0001；bandwidth 4523 → 1702 | V20 | P1A:18 |
| P1A：NFT 在 V20 的 CLAP | 0.258 → 0.161 | V20 | P1A:17 |
| P1A：prompt 內 M3 與 centroid／HF／bandwidth 的相關 | −0.45／−0.54／−0.44 | 訓練樣本 | P1A:47 |
| P1A：NFT centroid 下降的 prompt 數 | 100/100 | 正式 test | P1A:54 |
| X06：落在兩臂 M3 共同區間的候選數 | NFT 637/1,600；Base 1,598/1,600 | D100 | R1219:19 |
| X06：共同區間內配對後 NFT 的 CLAP 差 | −.109 至 −.103（四個容差都 < 0） | D100 | R1219:19 |
| X06：BoN（N 1 → 32），Base | M3 −0.824 → 0.238；CLAP 0.237 → 0.235 | D100 | RPT:599–601 |
| X06：BoN（N 1 → 32），NFT | M3 −0.473 → 1.340；CLAP 0.119 → 0.169 | D100 | RPT:599–601 |
| 光譜 tilt（≥4 kHz − <1 kHz；負 = 較暗） | 真實參考 −21.2；1686 −24.0；c = 1 s42 −1.9；official-like −13.1 | D100 | RA:125 |

**解讀：**
1. **M3 偏好低通，這是 M3 本身的局部性質。** 低通在 Base 片段上加分、在真實參考上不加分，而且與音量處理無關；在不相交的兩組 prompt 上都重現。CLAP 的方向相反。
2. **提高 M3 本身不必然傷害品質。** 用 M3 做 BoN 可以把 Base 的 M3 提高約 1.06，CLAP 幾乎不變〔RPT:599〕。NFT 走的是 BoN 不走的方向：在 M3 相同的配對裡，NFT 的 CLAP 低約 .10〔R1219:19〕。
3. **「比 Base 暗」不等於「變差」。** 真實參考本身就比 Base 暗（tilt −21.2）〔RA:125；RPT:554〕。退化的證據是 CLAP／FAD／KL，不是 centroid 本身。
4. **NFT 利用的不只是頻寬。** S5 probe 的 6k／4k 低通只帶來 +0.20／+0.25 sd，但 NFT 在 refdev 只有 4.4e-3 時，centroid 已經下降 45%。〔MATH:215–219〕
5. **hacking 與 collapse 要分開看。**
   - 1686（s42）FAD +11.306，但 M3 −0.548：這是 M3 也下降的崩縮。〔T:matched_lr:26〕
   - s43／s44 M3 +1.170／+1.094，FAD +4.572／+2.711：這是 M3 上升的 hacking。〔T:matched_lr:29–30〕
   - s42 退化時 M3 不一定上升。〔RCM:58〕

**顯著性：** X05 是預註冊量測，並在不相交的 prompt 上重現，屬於 CONFIRMED。NFT「利用」這個偏好只有相關證據〔P1A:57〕。

**限制：**
- X05 只說明 M3 的局部偏好，不能推論為人類偏好。〔INC:66〕
- X06 是選樣後、在共同 reward 支持內的比較。〔R1219:19〕

**標籤：** M3 低通偏好 **CONFIRMED**；NFT 經由這個偏好做 hacking **DESCRIPTIVE**。

---

## 2. DDPO 的 KL 與 NFT 的 reference MSE：放到同一量綱比較

**動機：** Phase 1 中 DDPO 幾乎不動，NFT 大幅移動。兩者的正則化寫法不同：DDPO 用 policy KL，NFT 用 velocity MSE。要先換成同一量綱，才能判斷「DDPO 被 KL 綁住」是否成立。

**數學（已對照程式）：**
- **轉移：** Flow-SDE 的 mean_k(θ) = a_k x_k + b_k v_θ(x_k, t_k)；std σ_k 只由格點與雜訊 a = 0.7 決定。〔REGP:19–21〕
- **換算：** x_k 相同時 μ_θ − μ_ref = b_k(v_θ − v_ref)，所以 DDPO 的
  **KL_k = w_k · mean(v_θ − v_ref)²，w_k = b_k²/(2σ_k²)**。〔REGP:22–25；MTH:75, 79〕
  - t < 1 時：w_k = (1 + a²/2)²(−Δt)(1 − t)/(2a²t)。〔REGP:27〕
- **數值（β = 0.04、K = 50）：**
  - βw_0 = 1.633e-5，βw_49 = 6.200e-2。
  - uniform-grid 平均 βw̄ = 4.428e-3〔REGP:29–30〕，約為 NFT c_ref = 1e-4 的 44 倍〔RPT:266–268〕。
  - 反過來，NFT 的 c = 1e-4 對應 β = 9.03e-4〔W26F:36〕。
  - 獨立審查重推導，結果一致。〔IR26I:12–17〕
- **係數比 ≠ 梯度比 ≠ 位移比：** DDPO 的 KL 作用在自己 rollout 的 SDE 狀態 x_k 上，NFT 的 MSE 作用在 forward-noised x_t 上，兩者的 v_θ − v_ref 分布不同。〔REGP:31–35；DB3:41–49〕

**B3：梯度與 AdamW 位移分解**
- **設計：** 從原 checkpoint 載入真正的 old adapter 與 AdamW moments，逐步重放；比較有無 reference 項時的梯度範數比，以及一步位移的差。〔R1219:20；DB3:12–31〕

| 量 | 數值 | 出處 |
|---|---|---|
| NFT c = 1e-4 | reference／policy 加權梯度比 ≤ 1.5e-4（≤ .016%）；一步位移變化 ≤ .28%（3 seeds、5 runs） | INC:151–203；RCM:107 |
| NFT c = 1（r200） | 比值 .7–1.5，位移變化 26–39%；在 c = 1 訓練下自我收斂到 .1–.2／5–9% | INC:151–203 |
| DDPO β = .04（s43／s44） | 比值約 2.9e-2–6.7e-2；位移變化 0.4–4% | B3T |
| DDPO β = .04 判定 | E1（≥ 10 倍 NFT）、E2（≥ 1%）、E3（具回復性）皆 true；verdict SUPPORTED (DESCRIPTIVE) | B3J |
| DDPO s42（R04） | 線性 guard .107 未通過，PENDING | HO:151；NUM:13 |
| 固定 bank、同單位 velocity MSE（r200） | NFT .013–.032，DDPO .0029–.0034（R04 .020）；NFT 的位移約為 4–10 倍 | NUM:12, 49–54 |
| X08 固定向量估計 | 比值 .000418（.042%），cos −.809 | R1219:20 |

**結論：**
- **NFT 的 reference 太弱，在梯度層級成立。** c = 1e-4 時 reference 梯度比 policy 梯度小約四個數量級。〔INC:199〕
- **DDPO 的 KL 是主動且具回復性的**（s43／s44；DESCRIPTIVE）。
  - B3 不能證明因果，因果需要 β = 0 的 T13 對照〔B3J〕。
  - T13（β = 0）的結果是 M3 −1.587、FAD +16.186〔T:legacy_ext_vs_base:19〕：拿掉 KL 不會讓 DDPO 學到 M3，而是崩縮。
- 因此 DDPO「不動」不能只歸因於 KL 太強，見 §6。

**限制：**
- bf16 非線性約 1.3%。〔NUM:13〕
- B3 只用 4 個診斷 prompt。〔R1219:20〕
- X08 與 B3 的 cos 差很多（−.809 vs −.26）。〔RCM:372〕

**標籤：** KL ↔ MSE 換算 **CONFIRMED**（數學推導加獨立重推導）；B3 分解 **DESCRIPTIVE**；DDPO s42 的 B3 **PENDING**。

---

## 3. Reference regularization：c_ref 劑量與長訓練

**動機：** §2 顯示正式的 c_ref = 1e-4 等同不存在。要問的是：加大 c 能否擋住退化，代價是什麼。

**數學：**
- **梯度比：** NFT 的梯度 = policy 項 + c·∇mean(v_θ − v_ref)²；reference／policy 梯度比 ≈ 6.4c√D（D = refdev），c = 1e-4 時約 8e-4。〔MATH:229–231〕
- **抑制倍數 f 與鬆弛時間：**〔MATH:238–243〕

| c | f（200 輪後保留的漂移比例） | 鬆弛時間 |
|---|---|---|
| 1e-4 | 0.997 | 約 35,000 輪 |
| 1e-2 | 0.75 | — |
| 1e-1 | 0.17 | — |
| 1 | 0.022 | 4.5 輪 |

- **預測：** c ≤ 1e-2 與 c = 0 無法區分，c = 1 會強烈抑制。
- **LoRA 雙線性加速：** 當 ηt ≈ rms(A_0) = 0.0128 時位移開始加速，LR 1e-4 約在第 128 輪。〔MATH:248–254〕

**設計：**
- **c-sweep：** c ∈ {0, 1e-4, 1e-3, .01, .1, 1}，5090、s42、200 輪。〔Q4S:3–12〕
- c ∈ {.3, .6, 1, 3}。〔T:misc_contrasts:8–10〕
- c = 1，三個 seed。〔T:matched_lr:37–39〕
- c ∈ {1, 3} × 600 輪 × 兩張卡。〔T:master_vs_base:48–51〕
- **控制變因：** 同卡 Base、同 seed、LR 1e-4、G4、200 輪、800 rollouts、r8/α8。〔AMD:7〕

**c-sweep 絕對值（D100，5090）：**
「—」表示本節沒有摘錄，請見原檔。

| 臂 | c | CLAP | FAD | KL | M3 |
|---|---|---|---|---|---|
| Base | — | .23229 | 6.70410 | 1.68186 | −.82818 |
| T41 | 0 | .06928 | 18.61349 | 2.66833 | — |
| R03 | 1e-4 | .10084 | 14.59010 | 2.37586 | −1.17158 |
| T42 | 1e-3 | — | 14.51806 | — | −1.02980 |
| T07 | .01 | — | 14.71378 | — | — |
| T08 | .1 | .14827 | 11.80807 | — | −.63164 |
| T09 | 1 | .23712 | 7.18290 | 1.67450 | −.64148 |

出處：Q4S:3, 7–12。c* = 1 是唯一通過 Base 篩選的設定，FAD 餘裕 .02120〔Q4S:14〕。

**相對 Base 的 Δ（D100，prompt CI）：**

| 設定 | seed | ΔM3 | ΔFAD | Δcentroid (Hz) | GQ | 出處 |
|---|---|---|---|---|---|---|
| c = 1，200 輪，5090 | 42/43/44 | +0.196／+0.297／+0.139 | +0.464／+0.288／−0.221 | −171／−263／−85 | FAIL／FAIL／NONINF | T:matched_lr:37–39 |
| c = .3 − c = 1 | 42 | +0.332 | +0.978 [+0.409, +1.414] | −292 | — | T:misc_contrasts:8 |
| c = .6 − c = 1 | 42 | +0.114 | +0.300 [+0.040, +0.537] | −99 | — | T:misc_contrasts:9 |
| c = 3 − c = 1（200 輪） | 42 | −0.145 | −0.189 [−0.466, +0.153] | +126 | — | T:misc_contrasts:10 |
| c = 1，600 輪（5090／5070 Ti） | 42 | +0.294／+0.308 | +0.861／+0.799 | −176／−213 | FAIL／FAIL | T:master_vs_base:48, 50 |
| c = 3，600 輪（5090／5070 Ti） | 42 | +0.090／+0.100 | +0.349 [+0.115, +0.541]／+0.294 [+0.035, +0.486] | −62／−70 | FAIL／NONINF | T:master_vs_base:49, 51 |
| **正式 test**：B3 = c = 1 s42 r200 | 42 | +0.2070（Δz_AB +0.2100；ΔCLAP +0.0071） | +0.462 [+0.137, +0.727] | — | FAIL | P3FR:101 |

**解讀：**
1. **劑量曲線與數學一致。**
   - c ≤ .01 時 FAD 為 14.5–14.7，都落在 c = 1e-4 的重跑範圍（13.6–18.0）內。
   - c = .1 有部分抑制；c = 1 接近 Base。
2. **c 控制的是「移動量」，不是「方向」**（我的綜合，DESCRIPTIVE）。
   - 所有 c 下 centroid 都下降，c = 3、600 輪仍有 −62／−70 Hz。
   - c 從 .3 → .6 → 1 → 3 時，ΔM3 與 ΔFAD 一起遞減，落在同一條取捨曲線上。
3. **沒有任何 c 讓 1.5 上的 NFT 得到 GQ PASS。**
   - Phase 2 的 4 個 PASS 全部是 DDPO。〔RA:50〕
   - c = 1 在正式 test 上也是 FAIL（FAD 上界 .727）〔P3FR:101〕，雖然 M3 與 Audiobox 同時上升。
4. **長訓練：**
   - c = 1 從 200 輪到 600 輪，ΔFAD 由 +0.464 升到 +0.861。
   - 600 輪時，c = 3 比 c = 1 的 FAD 低 .505／.512、M3 也低 .208／.204〔INC:137–147〕：用較少的移動換較小的代價。

**顯著性：** c = 1 三個 seed 的 GQ 判定不一致（FAIL／FAIL／NONINF）。c-sweep 只有單 seed。

**限制：**
- c-sweep 的 T07／T08／T09 是舊 runtime（legacy）。〔T:legacy_ext_vs_base:13–15〕
- ΔFAD 小於重跑變異者不能解讀。

**標籤：**
- 劑量方向 **DESCRIPTIVE**（多數單 seed；c = 1 有三個 seed）。
- 「加大 c 就能讓 NFT 優於 Base」**NO-EFFECT**（未獲支持）。

---

## 4. Adaptive Reference（AR）與 AR2

**動機：** 固定的 c 只能在「動太多」與「動太少」之間取捨。AR 讓 c 依 reference deviation 自動調整，目標是把 drift 停在 δ。

**數學：** e_n = (D̄_n − δ)/δ。〔W25L:20–26〕
- dual：c ← c·exp(rate·e_n)
- pi：log c ← log c + k_i e_n + k_p(e_n − e_{n−1})
- prop：c = c_0 + gain·max(0, e_n)
- **δ 的依據：** 6.06e-4（log-sd .30–.81，雜訊底 1.5e-4）〔W25L:11–14〕。但 δ = 6.06e-4 只有雜訊底的約 4 倍〔NUM:25〕。
- **AR2 控制律：** c′ = clip(c·exp(u), lo, hi)，u = clip(k_i e_eff + k_p Δe, ±step_max)〔AR2P:34〕。
  - Gates 為 G1–G3〔AR2P:64–66〕；PASS 只代表控制器行為正常〔AR2P:69〕。

**設計：**
- pi／dual／prop × δ = 1.2e-3 × s42／43／44（5090）。
- WS2（5070 Ti）另測 δ 6.06e-4 與 2.4e-3，以及 s43／s44 的跨卡重跑。〔T:master_vs_base:32–44〕
- **決策規則：** ≥ 2/3 seeds GQ PASS，且三 seed 的 M3 平均高於固定 c = 1 等。〔W25N:29–41〕

**結果（5090，δ 1.2e-3）：**

| 臂 | ΔFAD（s42／43／44） | ΔM3 | GQ | AR − 固定 c = 1 |
|---|---|---|---|---|
| AR-pi | +0.028／+0.855／+0.164 | +0.032／+0.478／+0.474 | NONINF／FAIL／FAIL | FAD −0.437／+0.568／+0.385；M3 −0.165／+0.181／+0.335 |
| AR-dual | +0.063／−0.091／−0.260 | +0.009／+0.102／+0.028 | NONINF／FAIL／FAIL（s43／s44 因 KL 上界 +.065／+.054） | FAD −0.401／−0.378／−0.039；M3 −0.187／−0.195／−0.111 |
| AR-prop | +1.180／+0.996／+0.630 | +0.442／+0.500／+0.600 | FAIL × 3 | FAD +0.716／+0.709／+0.851；M3 +0.246／+0.203／+0.461 |

出處：T:master_vs_base:32–40；RA:54–66。

- **控制器振盪：** rounds 100–200 的 c max/min，pi s42 為 329、s44 為 31.5；dual s42 為 1e+03、s43 為 805、s44 為 782。〔RA:68〕
- **WS2（5070 Ti）：**
  - pi δ 6.06e-4 s42：ΔFAD +0.167、ΔM3 +0.155，FAIL。
  - pi δ 2.4e-3 s42：ΔFAD −0.027、ΔM3 +0.045，FAIL。〔T:master_vs_base:41–42〕
- **AR2：**
  - **pi_rl：** ΔM3 +0.076、ΔFAD +0.105，NONINF；相對 c = 1 的 M3 −0.126。後段符號變化 9 次，cmax/cmin 36.5，drift/δ 最大 3.335。G1 FAIL，G3 −0.1043 FAIL。〔T:ar2:7〕
  - **pi_ema_db：** ΔM3 +0.555、ΔFAD +1.435 [+0.584, +2.093]，FAIL。44 次符號變化，cmax/cmin 15.6，drift/δ 6.812。G1 FAIL，G3 +0.3607 PASS，整體 FAIL。〔T:ar2:8〕
  - PI control 臂仍在跑，G2 未定。〔T:ar2:14〕

**解讀：**
1. **沒有任何 AR 臂得到 PASS**（我的綜合，DESCRIPTIVE）。AR 相對固定 c = 1 的差異只有兩種，都仍落在 §3 的同一條取捨曲線上：
   - 「少動一些」：dual、pi s42（M3 較低、FAD 較低）；
   - 「多動一些」：prop、pi s43／s44（M3 較高、FAD 較高）。
2. **機制：**
   - AR 的回授訊號 D̄ 是 on-policy 的 refdev，雜訊很大（δ 只有雜訊底的 4 倍）。控制器把雜訊放大成 c 的數量級振盪（c max/min 達 1e3）。
   - AR2 加了 EMA 去抖與 rate limit，後段仍有 9–44 次符號變化。
3. 組員分支的 `abort_reference_deviation` 用的是同一個 on-policy 指標，也會誤觸發：s43 弱 reference 在第 191 輪的 .66 會觸發中止，但它的固定 bank drift 並不特殊。〔NUM:97〕

**顯著性：** 三個 seed 都沒有 PASS。AR − c1 的差在不同 seed 符號不一（pi 的 M3：−0.165／+0.181／+0.335）。

**限制：** δ 只測了三個值；AR2 只有 s42；PI control 未完成。

**標籤：** **FAILED**（未達決策規則；AR2 G1 FAIL）。

---

## 5. Matched LR 與 Q4（LR × reference 的 2×2）

**動機：**
- DDPO 正式 LR 為 6e-4，NFT 為 1e-4；名目 LR 不同，方法無法直接比較。
- LR 與 c 都是「移動量」旋鈕，要問兩者能否互相替代。

**設計：**
- **Q4 2×2：** LR {4e-5, 1e-4} × c_ref {1e-4, 1}，s42／43／44，5090，200 輪。〔AMD:7–11；T:q4_factorial〕
- **Matched LR 矩陣：** 方法 {DDPO β .04, NFT c 1e-4, NFT c 1} × LR {4e-5, 1e-4, 6e-4}，s42；只有通過 gate 的格子才做 s43／s44。〔W25O:7–11, 47–48〕
  - 名目 LR 相同不等於公平比較。〔W25O:16〕
- **數學（時間重標）：** 在 LoRA 雙線性加速之前，LR × 輪數相同 ≈ 位移相同。〔MATH:248–254, 300–303〕

**Q4 因子效果（D100，5090）：**
- 「LR 主效果」= 低 LR − 高 LR；「ref 主效果」= 強 − 弱。

| seed | LR 主效果 ΔFAD | ref 主效果 ΔFAD | 交互 ΔFAD | LR 主效果 ΔM3 | 交互 ΔM3 |
|---|---|---|---|---|---|
| 42 | −5.564 [−6.710, −4.213] | −5.437 [−6.603, −4.140] | +10.810 [+8.195, +13.044] | +0.321 | −0.820 |
| 43 | −2.585 [−3.201, −1.769] | −2.081 [−2.749, −1.334] | +4.406 [+3.076, +5.542] | −0.464 | +0.711 |
| 44 | −1.373 [−1.937, −0.779] | −1.475 [−2.056, −0.852] | +2.915 [+1.754, +4.012] | −0.497 | +0.886 |

出處：T:q4_factorial:7–15。

**Matched LR（相對 Base，5090）：**

| 方法 | LR | seed | ΔM3 | ΔFAD | Δcentroid | GQ | 出處 |
|---|---|---|---|---|---|---|---|
| DDPO β.04 | 4e-5 | 42 | +0.005 | +0.043 | −3 | NONINF | T:matched_lr:7 |
| DDPO β.04 | 1e-4 | 42 | +0.008 | +0.007 | +0 | NONINF | T:matched_lr:10 |
| DDPO β.04 | 3e-4 | 42 | +0.013 | −0.142 | +17 | FAIL | T:matched_lr:13 |
| NFT c1e-4 | 1e-5（T05） | 42 | +0.009 | +0.049 | −5 | NONINF | T:matched_lr:21 |
| NFT c1e-4 | 4e-5 | 42／43／44 | +0.182／+0.351／+0.154 | +0.336／−0.216／−0.119 | −187／−313／−140 | FAIL／FAIL／NONINF | T:matched_lr:22, 24, 25 |
| NFT c1e-4 | 6e-4 | 42／43／44 | −2.789／−4.353／+0.207 | +10.610／+19.366／+14.139 | −145／+3512／−806 | FAIL × 3 | T:matched_lr:31–33 |
| NFT c1 | 6e-4 | 42 | +0.238 | +0.643 [+0.144, +1.052] | −191 | FAIL | T:matched_lr:40 |

- **跨方法：**
  - LR 4e-5：DDPO − NFT 弱 reference，ΔM3 −0.177 [−0.223, −0.133]，ΔFAD −0.294 [−0.617, +0.109]。〔T:matched_lr_cross_method:7〕
  - LR 1e-4：同一對比 ΔFAD −11.298。〔T:matched_lr_cross_method:9〕
- **Q4 replicate gate 判 NOT_QUALIFIED：** s43 低 LR 的 KL 上界 +.077；高 LR（c = 1）的 FAD 上界 +.698。〔INC:107–110〕

**解讀：**
1. **LR 與 c_ref 是可以互相替代的煞車。** 交互作用的 ΔFAD 三個 seed 都為正且 CI 排除 0：只要其中一個在保守的那一邊，退化大多消失（3 seeds 同號）〔INC:133〕。
2. **M3 上不能談 LR 主效果，只能談 FAD。** LR 的 M3 主效果在 s42 與 s43／s44 符號相反，因為弱 reference／高 LR 那一格在 s42 是崩縮（M3 −0.548），在 s43／s44 是 hacking（M3 +1.170／+1.094）〔T:matched_lr:26, 29, 30〕。
3. **同樣的名目 LR 下，NFT 每步的位移遠大於 DDPO。**
   - LR 4e-5：NFT（弱 reference）比 DDPO 多提高 M3 0.177，FAD 差異測不出來。
   - LR 1e-4：NFT 開始退化。
   - 這與 §2 的固定 bank 結果（4–10 倍）一致。
4. **崩縮模式不只一種**（我的讀法）。NFT LR 6e-4 三個 seed 全部崩縮；其中 s43 的 centroid +3512 Hz、abs M3 −5.18，代表除了低通 hacking，也有往高頻方向的崩縮。
5. **時間重標預測方向成立。** T06（LR 4e-5）r200 的 ΔM3 +0.183、centroid −186（約為 Base 的 0.89 倍，≥ 0.8）。〔T:legacy_ext_vs_base:12；MATH:300–303〕

**顯著性：**
- Q4 的 FAD 主效果與交互作用在三個 seed 都同號，且每個 seed 的 CI 都排除 0，方向可重現。
- 但預註冊的 replicate gate 判 NOT_QUALIFIED〔INC:107〕，所以「最佳格」沒有正式通過。

**標籤：** Q4 方向 **CONFIRMED**（只限 FAD；三 seed 同號且各 seed CI 排除 0）；matched LR **DESCRIPTIVE**；DDPO 低 LR 格 **NO-EFFECT**。

---

## 6. 為什麼 DDPO 幾乎不動，而且長訓練後會變差

**動機：** Phase 1 DDPO 的 M3 斜率為每輪 +0.0007 [−0.0004, +0.0018]〔P1A:36–41〕。要分辨三種可能：步長太小、KL 太強、梯度 SNR 太低。

**數學：**
- **Adam 的漂移 vs 隨機遊走：**〔MATH:70–79〕
  - 設每座標 SNR 為 ρ，T 步後漂移 ∝ Tρ/√(1+ρ²)，遊走 ∝ √(T/(1+ρ²))，兩者比值為 ρ√T。
  - T = 200 時臨界 ρ ≈ 0.07。
  - Adam 正規化後，純雜訊一步的 RMS 約 0.229η。所以 DDPO 的步長並不小，只是方向不一致、彼此抵消。
- **加上 KL 時是 OU 過程：** KL_eq = dησ_n/(4β) ∝ η/β；實測 τ_KL = 31 輪，平台 .0019。〔MATH:38–53, 90–102〕
- **預測：**〔MATH:125–140〕
  - P1.1：LR ×3.3／×10 不會讓 M3 提升，若有變化應是變差。
  - P1.2：β = 0 時 KL 沒有平台，V20 M3 變化落在 [−0.10, +0.20]。

**結果（D100）：**

| 操作 | ΔM3 | ΔFAD | 出處 |
|---|---|---|---|
| 正式 β.04／LR 6e-4，r200：s42 R04、R02、s43、s44、s45、s46 | −0.177／+0.072／+0.105／+0.019／+0.084／+0.033 | −0.461／−0.443／+0.100／−0.332／−0.258／−0.528 | T:master_vs_base:53–55, 57, 63, 65 |
| β.02：s42–s46 | +0.141／+0.101／−0.050／+0.061／+0.072 | −0.098／−0.123／+0.224／−0.324／−0.777 | T:master_vs_base:59–61, 64, 66 |
| β.02 − β.04，逐 seed（s42–s46） | +0.318／−0.004／−0.069／−0.023／+0.040 | — | T:ddpo_beta:7–11 |
| LR 4e-5／1e-4／3e-4 | +0.005／+0.008／+0.013 | +0.043／+0.007／−0.142 | T:matched_lr:7, 10, 13 |
| LR 2e-3（T11）／6e-3（T12） | −2.747／−2.625 | +18.238／+12.735 | T:matched_lr:19–20 |
| β = 0（T13） | −1.587 | +16.186 | T:legacy_ext_vs_base:19 |
| 16 個 timestep（T14） | +0.064 | −0.096（KL +0.082，FAIL） | T:legacy_ext_vs_base:20 |
| 600 輪，β.04 s43／s44 | −0.089／−0.170 | +3.364／+1.164（CLAP −0.0565／−0.0541） | T:master_vs_base:56, 58 |

- **GQ：** Phase 2 的 4 個 PASS 全部是 DDPO〔RA:50〕，而且所靠的「獨立改善」都很小，M3 變化 ≤ +0.141〔T:master_vs_base:55, 57, 59, 60〕：
  - b04 s43／s44 的改善是 KL-PaSST −0.078／−0.096；
  - b02 s42／s43 的改善是 CLAP +0.0152／+0.0247。
- **β 比較：** β.02 vs β.04 的差在不同 seed 符號不一致；s44 的反轉不是 runtime 假象。〔INC:41〕
- **梯度：** 梯度中位數 0.0014，是 clip 的 1/700。〔P1A:39〕

**解讀：**
1. **「DDPO 步長太小」已否證。**
   - LR 提高 3–10 倍（T11／T12）或拿掉 KL（T13），M3 都沒有上升，而是崩縮。
   - LR 在 4e-5–3e-4 之間，M3 都不動。
2. **長訓練符合「低 SNR 隨機遊走」，不符合「被 KL 綁住」**（我的推論，DESCRIPTIVE）。600 輪時 FAD 上升、M3 不升反降：這是低 SNR 隨機遊走、二階損失累積的預期結果；如果是被 KL 綁住，應該停在平台上而不會變差。
3. **預測對照（見 §14）：** P1.1 的反駁條件沒有觸發；P1.2 的 EVD M3 −1.59 超出預測區間的方向（V20 值未查到）。
4. **小結：** 在 M3 + ACE-Step 1.5 上，沒有找到「M3 明顯上升且品質非劣」的 DDPO 區域。它在自動指標上接近 Base（r200 的 |ΔM3| ≤ 0.18；centroid 多在 ±75 Hz 內，s44 例外為 −200）〔T:master_vs_base:53–66〕，因為它幾乎沒有累積任何方向的位移。

**尚未測：**
- 與 NFT 匹配的 KL 強度（β = 9.03e-4，XM）NOT_STARTED。〔T:xm_cross_matched:7–12〕
- DDPO 的 matched-shape（REG）NOT_STARTED。〔T:reg_shape〕
- **間接證據**（我的推論，未檢驗）：NFT 在 c = 1e-3 與 .01 的 FAD 為 14.5／14.7，與 c = 1e-4 無法區分〔Q4S:9–10〕；DDPO 的平均係數 4.428e-3 正好落在這兩者之間。因此只看「平均係數」，DDPO 的 KL 強度不足以擋住 NFT 式的移動，DDPO 不動的主因更可能是估計量的 SNR。這正是 XM 要直接檢驗的〔W26F:45–46〕。

**標籤：** **DESCRIPTIVE**（B3、LR、β 多為單 seed；β 比較有 5 個 seed）。

---

## 7. 訓練變異與跨 GPU

**動機：** 同一設定的 NFT 在 5090 上，1686 的 FAD 為 18.0，R03 為 14.6。必須先量出 run-to-run 變異，才能判讀任何單 seed 差異。

**設計：**
- 同 fingerprint 重跑：5090 × 3、5070 Ti × 3。〔W25K:17–20〕
- 跨卡：同一個 checkpoint 只做推論（A1 DDPO、A3 NFT），以及同設定在兩張卡上分別訓練。〔T:cross_gpu〕
- 原本依 DDPO β 的決策規則已作廢，這部分改為描述性研究。〔W25K:60–65〕

**結果：**

| 對比 | ΔFAD | ΔM3 | 出處 |
|---|---|---|---|
| 5090 rep2 − 1686 | −4.379 [−6.452, −2.479] | +0.798 | T:training_variability:5 |
| 5090 rep3 − 1686 | −3.455 [−5.207, −1.886] | +0.604 | T:training_variability:6 |
| 5090 rep3 − rep2 | +0.924 [+0.344, +1.584] | −0.194 | T:training_variability:7 |
| 5070 Ti ctrl − R01（同 fingerprint） | −2.000 [−2.881, −1.168] | +0.233 | T:training_variability:9 |
| 5070 Ti rep3 − ctrl | +1.420 [+0.803, +2.200] | −0.157 | T:training_variability:11 |
| A3 NFT ckpt 只推論，5090 − 5070 Ti（DiD） | +0.007 [−0.104, +0.122] | −0.000 | T:cross_gpu:39 |
| NFT c = 1，s42／43／44 兩卡分別訓練（DiD） | +0.016／−0.001／−0.007 | −0.006／+0.003／−0.015 | T:cross_gpu:15, 18, 21 |
| 正式 NFT s42 R03／R01（DiD） | −0.740 [−1.381, −0.156] | −0.103 | T:cross_gpu:9 |
| DDPO s42 R04／R02（DiD） | −0.018 | −0.249 [−0.357, −0.150]（符號翻轉） | T:cross_gpu:36 |

- **數值稽核：**〔NUM:11〕
  - 不是 logging bug。
  - s42 從第 ~180 輪開始有持續的 on-policy drift（MA20 .27–.48）。
  - 固定 bank r200 MSE：s42 .0316／s43 .0234／s44 .0130，分別對應 ΔFAD +11／+4.6／+2.7。
- **跨卡波形：** 兩卡波形不是逐位元相同（最大差 .913，逐首最大差的中位數 .080），但 CLAP parity 為 2.90694e−7。〔WS2:5, 19〕
- **其他卡：** RTX 4050 的 CLAP 最大差 .004744 > .001。〔R1219:27〕

**解讀：**
1. **評估器與推論在 5090／5070 Ti 間是穩定的**：同一 checkpoint 的 DiD ≈ 0。
2. **強 reference 同時降低了對數值雜訊的敏感度**（我的綜合，DESCRIPTIVE）。
   - 弱 reference（混沌）設定下，訓練軌跡對微小數值差異很敏感：同卡重跑與跨卡的差同樣大（FAD 差 1–4.4）。
   - c = 1 下，兩卡的訓練結果幾乎相同（DiD ≤ 0.016 FAD）。
3. **prompt-bootstrap CI 嚴重低估 seed 變異**：兩次相同設定的 rep3 − rep2，CI 也排除 0。
4. **隨機性不是唯一原因。** 退化每次重跑都出現；隨機性主導的是退化的幅度與 M3 的符號。〔RCM:66〕

**標籤：** 變異量測 **CONFIRMED**（直接量測）；跨卡 **DESCRIPTIVE**。

---

## 8. Timestep、RC 頻譜修正，以及延後的訓練 CFG 與 temporal credit

### 8.1 Timestep 數量與分層

- **動機：** 官方稽核把「梯度雜訊」列為第一可能原因〔AUD:6–12〕。更多 timestep 或分層抽樣可以降低每步的雜訊。
- **設計：**
  - T43（16 個 timestep）、T45（8 個）。〔W25I:16–17〕
  - **TS 臂：** 每個 clip 仍抽 4 個 timestep，但把 0–49 等分成 4 層、每層抽一個。〔W25I:67〕
    - 四層各含 12／13／12／13 個 timestep，每個 timestep 被抽中的機率是 1/12 或 1/13，而不是 4/50。所以 TS 同時帶有約 ±4% 的權重偏移。〔W25I:120〕
  - 對照為同卡、同 fingerprint 的 `P2_WS2_ctrl_weak_s42_u200`。〔W25I:62〕
- **結果：**
  - T43：ΔFAD +13.234。T45：ΔFAD +5.890，ΔM3 +0.621。〔T:legacy_ext_vs_base:29–30〕
  - TS − ctrl：ΔFAD +1.304 [−0.450, +3.520]，ΔM3 +0.095 [−0.188, +0.395]，Δcentroid +231 [+179, +285]。〔T:misc_contrasts:5〕
  - TS vs Base：ΔFAD +7.93。〔INC:206–238〕
  - 預註冊規定效果需超過約 2 FAD 才能解讀〔INC:229〕；結論是「沒有好處」〔INC:236〕。
- **解讀：**
  - 16 個 timestep 反而更差。分層沒有可偵測的好處：CI 下界 −0.45 已排除 ≥ 2 FAD 的改善，但這個 CI 不含 seed 變異。
  - 原先「劣化主要隨更新次數累積」的說法，經 T22 勘誤修正為「更新次數是主要因素之一，但不是唯一」〔V1P:105–110〕。
  - 「梯度雜訊是主因」已被部分否證。〔V1P:34〕
- **標籤：** TS **NO-EFFECT**（單 seed）；原說法「劣化只隨更新次數累積」**RETRACTED**（已修正）。

### 8.2 RC 頻譜修正

- **數學：** r′ = M3 − κ[max(0, τ_lo − φ) + max(0, φ − τ_hi)]，φ = log2(rolloff85 + 1)，τ_lo = 9.7243，τ_hi = 12.7784，κ = 1。〔W25I:26–35〕
  - 參考值：Base 的 rolloff 為 11.36（log2），NFT 為 9.37–9.59。〔W25I:8–9〕
- **Gate：**〔W25I:39–45〕
  - O1：Base 不被扣分的比例 ≥ .85，且排序保留；
  - O2：已知的 hacking 臂被扣分，且 CI 上界 < 0；
  - O3：c = 1 不被扣分。
- **結果：**
  - O1：.90，Spearman .971，通過。
  - **O2 在正式 NFT u200 失敗：** ΔM3 +.242 → Δr′ −.189 [−.508, +.116]，上界沒有 < 0。R03 與 1686 則通過。
  - O3：.13，通過。〔W25I:89–98〕
  - 68 題的 LPF 來源交互只從 +.304 降到 +.277，帶內變暗的偏好沒有被修正。〔W25I:103〕
  - 依規定不進 RL。〔W25I:104–107〕
- **解讀：** rolloff 門檻只能處理「頻寬」，而 §1 顯示 M3 的偏好不只是頻寬。所以 RC 在結構上就擋不住帶內變暗。
- **標籤：** **FAILED**（O2）。組員分支仍把 RC 疊進 full recipe，審查判定違反預註冊。〔BRV:24〕

### 8.3 延後的項目

- **訓練時 CFG：** rollout 若用 CFG > 1（APG）會變成 off-policy，而 current／old／ref 的速度都是單一條件下計算的。〔W25I:19〕
- **Temporal credit：** M3 每首只給一個分數，而且先前研究發現 RM 在尾段有偏差。〔W25I:20〕
- **標籤：** 未執行（延後）。這不是負面結果。

---

## 9. ACE-Step v1 vs 1.5

**動機：** Rubric 論文用的是 v1 3.5B，而我們在 1.5 上的正式 NFT 會退化。要問同一配方在 v1 上是否也會退化。

**設計：**
- v1 backend；同一 D100、同一 seed ID、同一 evaluator、CFG 1、50 步。
- 正式 NFT（c 1e-4）與 c = 1 各 3 個 seed，外加 v1 Base EVD。
- DiD = (v1 − v1 Base) − (1.5 − 1.5 Base)。〔V1P:80–94；T:backbone_v1_vs_15:3〕

**無法對齊的變數（13 項）：**〔V1I:63–75〕
1. 架構與規模：v1 為 3.5B linear-attention DiT（24 block、2560 維），latent 約 10.7 frame/s；1.5 為 GQA DiT，25 frame/s。
2. 文字編碼器：UMT5-base vs Qwen3-Embedding。
3. LoRA 參數量：預估 7,864,320 vs 5,505,024。
4. vocoder 頻寬：v1 約 16 kHz，centroid／rolloff／hf_ratio 不能跨 backbone 比較。
5. shift：3.0 vs 1.0（v1 有 74% 的步落在 t > 0.5）。
6. Euler omega 0。
7. 生成 108 frame，尾端裁掉約 31 ms（預註冊偏差）。
8. 相同的 seed ID 不代表相同的 noise。
9. autocast 不同。
10. CFG 1（兩邊相同）。
11. round 0 由各 run 自產。
12. 歌詞 token 不同（含 2 個 `[UNK]`）。
13. evaluator（兩邊相同）。

v1 DDPO（26h）另外多兩項差異：逐步雜訊（std 中位數 v1 .152、1.5 .101），以及 KL 權重（1/(2std²) 平均 v1 285、1.5 179）。〔V1D:52–55〕

**結果：**

| | v1 | 1.5 | 出處 |
|---|---|---|---|
| Base 的 FAD／M3／CLAP | 8.88／−1.372／0.1580 | 6.70／−0.828／0.2323 | T:backbone_v1_vs_15:7–8 |
| v1 Base − 1.5 Base | ΔM3 −0.544、ΔCLAP −0.0743、ΔFAD +2.174 [+1.031, +3.519]、Δcentroid +1139 | | T:backbone_v1_vs_15:9 |

**正式 NFT，逐 seed（Δ 相對各自的 Base）：**

| seed | v1 ΔM3 | v1 ΔFAD | v1 abs FAD／CLAP | v1 GQ | 1.5 ΔM3 | 1.5 ΔFAD | 1.5 abs FAD／CLAP | 1.5 GQ | DiD ΔFAD | 出處 |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | +0.748 | −0.766 | 8.11／0.1752 | PASS | −0.548 | +11.306 | 18.01／0.0816 | FAIL | −12.072 [−14.467, −9.303] | T:backbone_v1_vs_15:10–12 |
| 43 | +0.880 | −1.138 | 7.74／0.1751 | PASS | +1.170 | +4.572 | 11.28／0.1651 | FAIL | −5.710 [−7.041, −4.191] | T:backbone_v1_vs_15:13–15 |
| 44 | +1.059 | −0.860 | 8.02／0.1722 | PASS | +1.094 | +2.711 | 9.41／0.2169 | FAIL | −3.571 [−4.835, −2.278] | T:backbone_v1_vs_15:16–18 |

- **c = 1：** v1 ΔM3 +0.447／+0.520／+0.699、ΔFAD −0.692／−0.906／−0.996，GQ PASS／FAIL／PASS（s43 因 CLAP 下界 −0.0118 而 FAIL）；1.5 為 FAIL／FAIL／NONINF。〔T:backbone_v1_vs_15:19–27〕
- **v1 NFT 的 centroid：** −937／−883／−1108 Hz。〔T:backbone_v1_vs_15:10, 13, 16〕

**解讀：**
1. **相對各自的 Base：** 同一 NFT 配方在 v1 上 3/3 PASS（c = 1 為 2/3），在 1.5 上 0/3；DiD 在三個 seed 的 CI 都 < 0。作為「backbone × 配方」的描述性差異是可信的。〔PROG:372〕
2. **「v1 比較適合我們」不成立。**
   - v1 NFT 的絕對 FAD 7.74–8.11、CLAP 約 0.175，仍比 1.5 Base（6.70／0.232）差。〔T:backbone_v1_vs_15〕
   - v1 Base 本身就比 1.5 Base 差。
3. **v1 NFT 一樣讓 centroid 下降約 0.9–1.1 kHz**，是同樣的低通方向，只是 v1 Base 的起點較亮（v1 − 1.5 centroid +1139；但 v1 vocoder 頻寬約 16 kHz，跨 backbone 的頻譜數值不能直接比〔V1I:66〕）。
   - 一個可能解釋（HYPOTHESIS，未檢驗）：同一個「變暗」方向，對起點偏亮的 v1 剛好是往參考分布移動，所以 FAD 下降；對 1.5 則是越過了參考分布。
4. **v1 的「通過」不能歸因於 backbone 本身**：架構、shift 3、UMT5、LoRA 參數量、vocoder 等 13 項同時不同。

**限制：**
- 沒有 v1 DDPO 結果：26h 已部署，快照時尚無結果。〔PROG:306〕
- 沒有人評。
- v1 Base 只有一次 EVD。

**標籤：** **DESCRIPTIVE**。

---

## 10. Rubric recipe：近似臂、LOO、單因素、救援與移植

### 10.1 論文設定與官方稽核

- **NFT loss 與官方逐行一致**（cbb14f84）。〔AUD:5〕
- **TemporalDiffusionNFT** 用的是 1.5 SFT，不是 v1。〔AUD:13〕
- **Rubric 論文** 沒有釋出程式碼，也沒有報告 FAD 或 KL。〔AUD:14〕
- **論文設定：** v1 3.5B、ALM rubric reward、batch-wide std、β_KL 1e-3、LoRA r32/α64 Gaussian、lr 3e-4、fp32、EMA、DPM 40 步、39/40 timesteps、4／8／30 s、125 updates。〔AUD:85–99〕
- **論文自述的失敗：** MF joint 有 98% 的分數相同；200 updates 的 run 在 50/100 達到峰值。〔AUD:103–122〕

### 10.2 近似臂（Rubric-like approx）

- **設定：** 只用既有的 override，同時改 4 個旋鈕：pooled advantage、LR 3e-4、c_ref 1e-3、39 timesteps，共 125 updates。〔LOO:7；AUD:17〕
- **未對齊：** 每次更新只有 1 個 prompt（論文為 8/48）、LoRA r8/α8、無 EMA、10 s、用 M3 而非 rubric RM。〔V1P:48–56〕
- **結果（5070 Ti，s42）：** ΔM3 −3.363、ΔCLAP −0.2322、ΔFAD +13.511，abs FAD 20.28，判定 COLLAPSE。〔T:rubric_loo:7〕
  - 相對同卡正式 NFT 對照：M3 −3.355、FAD +6.886。〔T:settings_arms:7〕
- **official-like light**（G24、pooled、49 timesteps、LR 3e-4、100u，5090）：ΔM3 +1.434、ΔFAD +9.454、ΔCLAP −0.1120，FAIL。〔T:master_vs_base:68；AUD:16〕
  - 相對 1686：M3 +1.982、FAD −1.851 [−4.749, +0.420]。〔T:settings_arms:9〕

### 10.3 Leave-one-out（LOO）

- **預註冊規則：** 某旋鈕還原後不再 COLLAPSE，則該旋鈕是 collapse 的必要條件之一。〔LOO:29–33〕這不是論文的重現，也不是否證。〔LOO:40〕
- **結果（5070 Ti，s42，125u）：**

| LOO（還原的旋鈕） | ΔM3 | ΔFAD | abs FAD | 分類 |
|---|---|---|---|---|
| LR 3e-4 → 1e-4 | +0.345 | +5.133 | 11.90 | DEGRADED |
| pooled → group std | +1.390 | +11.409 | 18.17 | DEGRADED |
| c_ref 1e-3 → 1e-4 | +1.963 | +9.846 | 16.61 | DEGRADED |
| 39 → 4 timesteps | +0.999 | +6.104 | 12.87 | DEGRADED |

出處：T:rubric_loo:9–12。

- **解讀：**
  - 依規則，四個旋鈕都是必要條件。
  - 但沒有任何一個還原能修好品質，全部 DEGRADED。
  - 還原 pooled、c_ref 或 timesteps 其中之一後，都變成「M3 大幅上升」的 hacking 模式（+1.0 至 +2.0）。
  - 我的讀法（HYPOTHESIS）：4 個旋鈕合起來把有效步長推過 hacking 的峰值，進入 M3 也下降的 collapse 區。

### 10.4 單因素加入（RSF，wave 26f）

- **設計：** 正式 NFT（125 updates、5070 Ti）只加入一個 Rubric 旋鈕，對照為 `P2_RSF_base_s42`。〔W26F:9–23〕
  - 命名規則是「必要非充分」，不給因果標籤。〔T:rsf_single_factor:11〕
- **結果（s42）：**

| 加入的旋鈕 | ΔM3 vs Base | ΔFAD vs Base | abs FAD | ΔFAD vs 對照 | LoRA D | 出處 |
|---|---|---|---|---|---|---|
| 對照（正式 NFT 125u） | +0.645 | +1.740 [+0.744, +2.622] | 8.51 | — | 1.386 | T:rsf_single_factor:7 |
| + pooled advantage | +0.590 | +1.196 | 7.96 | −0.544 [−0.933, −0.112] | 1.433 | T:rsf_single_factor:10 |
| + LR 3e-4 | −0.082 | +19.320 [+14.821, +23.608] | 26.09 | +17.580 | 8.52 | T:rsf_single_factor:13 |
| + c_ref 1e-3 | +0.644 | +1.851 | 8.62 | +0.111 [−0.055, +0.297] | 1.402 | T:rsf_single_factor:16 |
| + 39 timesteps | −0.294 | +8.826 | 15.59 | +7.086 | 4.152 | T:rsf_single_factor:19 |
| + P8×G4 batch-std（近似臂沒有這項） | +0.792 | +5.010 | 11.78 | +3.270 | 4.686 | T:rsf_single_factor:22 |

- s43／s44 全部 NOT_STARTED。〔T:rsf_single_factor:8–24〕
- **解讀：**
  - 單獨加 LR 3e-4 的傷害最大：FAD +19.3，比 4 個旋鈕的近似臂（+13.5）還大，但 M3 只有 −0.08，不是 −3.36。
  - 39 timesteps 次之；pooled 與 c_ref 1e-3 單獨加入幾乎沒有影響。
  - 傷害程度與 LoRA 位移 D 的排序相同：8.52 > 4.69 > 4.15 > 1.43 ≈ 1.40 ≈ 1.39。
  - LR 3e-4 單獨加入與近似臂的差異顯示，旋鈕之間的效果不可加（單 seed）。
- **對照臂本身：** 125 updates 的正式 NFT 只有 FAD +1.74，200 輪的正式 NFT 則為 +6.6 至 +11.3〔T:rubric_loo:8；T:matched_lr:26–28〕，與「退化隨更新數累積」一致。
- **標籤：** **PRELIMINARY**（只有 s42）。

### 10.5 RSL（wave 26l）：加強 reference 能否救回 LR 3e-4

- **設計：** LR 3e-4 + c_ref 1、LR 3e-4 + c_ref 1e-2、LR 2e-4；s42／43／44；9 items，約 7.5 h。〔W26L:33–46〕
- **「rescue」定義：** 相對 `P2_RSF_lr3e4`，ΔFAD 上界 < 0；且相對 `P2_RSF_base`，ΔFAD 上界 ≤ +0.50。〔W26L:59–60〕
- **揭露：** 這個設計是在看過 26f s42 的點估計之後才寫的，文件已揭露。〔W26L:5–19〕
- **結果：** 快照中未查到，**PENDING**。

### 10.6 Rubric 移植（2X-RUB）

- **設計：**〔RUBP:5–31〕
  - 單因素（5070 Ti，125u）：LoRA r32/α64 Gaussian、40 步 shift 3、adapter EMA 0.9。
  - full recipe：先跑 25-update pilot，通過 gate 才跑 125u。
  - 移植自組員的 9954a3b，並套用 F1–F6 修正。〔RUBP:3〕
- **結果：** 全部 NOT_STARTED〔T:rubric_port〕，**PENDING**。這也是唯一能直接檢驗 LoRA 容量（r32/α64）的實驗。

### 10.7 小結

- **標籤：** 近似臂 **FAILED**（collapse）；LOO **DESCRIPTIVE**；RSF **PRELIMINARY**；RSL 與移植 **PENDING**。
- 這些結果不能用來否定論文。〔LOO:40；PROG:359〕

---

## 11. XM 交叉匹配與 REG 形狀匹配（皆 PENDING）

### 11.1 XM（cross-matched strength）

- **問題：** DDPO 在 Phase 2 幾乎不動，是否可由其 KL 的強度解釋？〔W26F:32–36〕
- **設計：** 把兩種方法的 reference 強度互換到相同的 uniform-grid 平均係數，200 updates：
  - `P2_XM_nft_c4428em6_s42`：NFT 用 DDPO 強度，c = 4.428e-3；
  - `P2_XM_ddpo_b903em6_s42`：DDPO 用 NFT 強度，β = 9.03e-4。
- **預測：** 若強度是主因，DDPO β 9.03e-4 的 ΔM3 應 > +.05，NFT c 4.428e-3 應明顯少動；若 DDPO 仍 |ΔM3| ≤ .05，則較可能是估計量或 LR 的問題。〔W26F:45–46〕
- **狀態：** 全部 NOT_STARTED。〔T:xm_cross_matched:7–12〕

### 11.2 REG（matched-shape）

- **問題：** 只問正則化的「形狀」——在相同的 uniform-grid 平均係數下，把 DDPO 換成常數形狀、把 NFT 換成 DDPO 的 w_k 形狀，移動與品質會不會改變。〔REGP:7–15〕
- **Arms (a)–(e)：**〔REGP:39–45〕
  - (a) DDPO KL，β .04；
  - (b) DDPO 常數 MSE，c 4.428e-3；
  - (c) DDPO βw_k 加權 MSE（實作等價檢查）；
  - (d) NFT 正式 c 1e-4；
  - (e) NFT c_k = 1e-4·w_k/w̄。
- **狀態：** NOT_STARTED〔T:reg_shape〕，**PENDING**。

---

## 12. Phase 3：多 reward ensemble（R0／R1／R2）

### 12.1 動機與規格

- **Reward 定義（組員規格）：** R0 = z_M3；R1 = (z_M3 + z_AB)/2；R2 = min(z_M3, z_AB)。〔P3SPEC:28–30〕
  - z_k 用 Base 在訓練集上生成音檔的固定母體均值與標準差標準化。
  - AB_raw = (z_CE + z_PQ)/2，再標準化一次。
- **訓練設定：** ACE-Step 1.5 Base、NFT β 1、AdamW LR 4e-5、c_ref 1、LoRA r8/α8、每次更新 4 prompts × 4 rollouts、50 步、每 clip 4 timesteps、50 updates、800 rollouts、EMA 0.99（評估用主權重）。〔P3SPEC:35–45〕
- **Advantage：** A_{p,i} = (R_{p,i} − μ_p)/max(σ_batch, 1e-6)，σ_batch 是 16 個 reward 的單一母體 std。〔P3SPEC:50〕
- **基準臂：** B0 Base；B1 正式 DDPO s42 r200；B2 正式 NFT s42 r200；B3 Phase 2 NFT c_ref 1 s42 r200。〔P3FR:49；P3PRE:220〕

### 12.2 數學檢查

- **R0 等同 raw M3：** 任何固定的正仿射轉換都會在 advantage 中抵消，所以 R0 與 raw M3 的訓練完全相同。實際 run 中有不變性檢查（max|ΔA| ≤ 1e-5）。〔P3M:12–28；P3PRE:185–187〕
- **尺度：** sd(AB_raw) = √((1+ρ)/2)〔P3M:43〕；|A| ≤ √12 = 3.46，r ∈ [0.154, 0.846]〔P3M:48–50〕。實測 max|A| = 2.70，0 次 skip。〔P3FR:82–86〕
- **混淆：** E[A²] = ρ_w（reward 變異中屬於 prompt 內的比例），所以不同 reward 的有效步長不同。這是 R0／R1／R2 比較的混淆。〔P3M:52–54〕
- **R2 的含意：** min 在每個 prompt 實際上選的是較低的那個 RM，不一定比 R1 安全。〔P3M:33–37, 73–75〕
- **EMA 0.99：** 50 步後仍有 0.99^50 = 0.605 的權重在初始 adapter 上；預測 EMA／raw 位移比約 0.22–0.33。〔P3M:81–85〕
- **移動預算：** LR × 步數 = 4e-5 × 50 = 2e-3；Phase 2 c = 1 為 1e-4 × 200 = 2e-2，約 1/10。預測 ΔM3 < 0.05。〔P3M:91–93〕

### 12.3 Stage 0 離線分析（DESCRIPTIVE）

| 項目 | 數值 | 出處 |
|---|---|---|
| M3 對 B0 的 6 kHz LPF | +0.131 [0.094, 0.169]（加分） | S0:151–163 |
| AB z 對 B0 的 LPF 6k／4k | −0.517／−0.698（扣分）；R1／R2 把 M3 的 LPF 加分變成扣分 | S0:151–166 |
| B2（正式 NFT） | M3 +0.242；AB z −0.709（Audiobox 抓到崩縮） | S0:186–190 |
| B2s43／B2s44（M3 hacking） | M3 +1.170／+1.095；AB z +0.254／+0.618；R1 +0.986／+1.112；R2 +0.689／+1.000 | S0:186–190 |
| B3（c = 1） | M3 +0.196；AB z +0.197 | S0:186–190 |
| M3 與 AB 的相關 | B0 0.29；全部 0.55；BoN prompt 內 0.56 | S0:219–224 |
| 逐首 LPF 偏差的 Spearman | −0.06／−0.13／−0.08（沒有共同的 LPF 偏差） | S0:178–180 |

- **解讀：** ensemble 能擋 B2 型的崩縮（Audiobox 給負分），擋不住 B2s43／s44 型的 hacking（Audiobox 也加分）；R2 只拿掉 R1 增益的 .30／.11。〔S0:202–209〕

### 12.4 訓練結果（正式 test 100 題、三個 seed）

- **s42 主要結果（EMA u50 vs B0）：**〔P3S42:7–18；P3FR:97–104〕
  - R0：ΔM3 +0.0054、ΔKL −0.0076 [−0.0146, −0.0009]、Δz_AB +0.0089 [+0.0008, +0.0177]、ΔFAD +0.002，PASS；
  - R1、R2：NONINF。
- **三 seed 的 GQ：** EMA u50 下 R0 為 PASS／NONINF／NONINF，R1／R2 為 NONINF × 3；raw u50 與 validation 選點全部 NONINF。〔P3T:25–27〕
- **EMA u50 的 ΔM3（pooled [三 seed 範圍]）：** R0 +0.0027 [+0.0003, +0.0054]、R1 +0.0023 [+0.0016, +0.0034]、R2 +0.0042 [+0.0027, +0.0053]。arms 之間沒有任何 replicated 差異。〔P3T:34–43〕
- **raw u50：**〔P3T:47–51〕方向與 Phase 2 的 hacking 相同，幅度約 1/100〔P3T:65〕。

| raw u50 vs Base | ΔM3 | ΔFAD | Δcentroid (Hz) |
|---|---|---|---|
| R0 | +0.0140 | +0.037 | −32.0（rolloff −54.4） |
| R1 | +0.0106 | +0.061 | −12.3 |
| R2 | +0.0115 | +0.062 | −10.6 |

- **同一 test 上的對照：**〔P3S42:16–18〕
  - B2：ΔM3 +0.3119、Δz_AB −0.6123、ΔCLAP −0.11359、ΔKL +0.5226、ΔFAD +5.893；
  - B3：ΔM3 +0.2070、ΔFAD +0.462，FAIL。
- **自算（從 training_stability.csv，DESCRIPTIVE）：**
  - 9 個 arm × seed 的 raw drift，從 update 30 到 50 成長 38.5%–75.2%；EMA／raw 位移比 0.207–0.238。〔P3TS〕
  - 前者超過 D-STEP 的 drift 條件（≥ 25%），也遠高於 D-REF 的條件（< 10%）。〔P3PRE:197–199〕
  - cos(g_NFT, g_ref) 與 raw val M3 的條件未查到，所以完整的 D-label 未定。

### 12.5 解讀

1. **三組都貼近 Base，是預註冊預期的 near-null。** 移動預算約為 Phase 2 c = 1 的 1/10〔P3M:91–93〕，EMA 再把位移壓到約 0.2 倍。
2. **raw 權重已經沿低通方向小幅移動**，所有 reward 定義、所有 seed 都同向。ensemble 的 centroid 降幅較小（−11／−12 vs −32 Hz），但這不在預註冊的比較集合內，沒有檢定。〔P3T:68–69〕
3. **「ensemble 能防 hacking」目前沒有支持。** 離線證據顯示 Audiobox 對 M3 hacking 候選也給高分；訓練證據的移動量太小，無法判斷。
4. **drift 仍在增長**（自算 38–75%），表示這個預算下還沒到 reference 平衡點。要延長訓練（P3E）才能回答。

**限制：**
- test 只用一次，不用來選點。〔P3T:81〕
- 沒有人評。〔P3H〕
- M3 的授權 gate 為 NOT_ACCEPTED。〔P3FR:242〕
- dev 聽測音檔用的是 12 個 D100 prompt，不是規格的 20 個。〔P3AUD:65；P3H〕

**標籤：** **NO-EFFECT**（EMA u50，三 seed NONINF）；raw 低通漂移 **DESCRIPTIVE**（三 seed 同號）；ensemble 效果 **PENDING**。

### 12.6 P3E 延伸實驗（PENDING）

- **問題 Q1–Q4：** 延長到 100／200 updates、R3 = Audiobox-only、多 seed、raw／EMA、matched effective update。〔P3E:26–42, 68–74〕
- **Gate：** S4 → S5 的 gate 在 raw drift 成長 ≥ 10%，或 raw val M3 上升時打開。文件自承這個 gate 幾乎必定打開，只是防止停滯的保險。〔P3E:90–99〕
- **預測：** EMA 的初始權重殘留，100 步為 .366，200 步為 .134。〔P3E:138–147〕
- **預算：** lane 0 約 41.7 h，1,800 updates。〔P3E:159–162〕
- **狀態：** 快照與文件中都沒有結果。〔P3AUD:74；P3T:80〕

---

## 13. 組員 Rubric 分支（`feat/nft-rubric-alignment`，9954a3b）的審查結論

- **總判定：** ADOPT_AFTER_FIXES。數學 PASS、程式 FAIL、baseline PASS、測試 PASS。〔BRV:1–2〕
- **數學正確：** NFT 目標函式沒有更動；batch_std 與官方 global_std、Rubric A.5/A.10 一致；EMA 衰減式與官方相同。〔BRV:19, 55, 60〕
- **F1（必定發生的 bug）：** `policy.py:203` 對唯讀 property `decoder_dtype` 賦值，fp32 的 full recipe 一定會當掉。〔BRV:21〕
- **默默失真的 bug：** `run_smoke` 與自帶 policy 的路徑只重設 LoRA 數值，所以 r／α／target、steps／shift、precision 都不會生效，也不會報錯。〔BRV:22〕
- **設計風險（推斷）：** 所謂保守的 lr 1e-4（配 r32/α64 + Gaussian 初始化），每步的權重位移仍約為已崩潰近似臂的 2.8–3.7 倍；lr 3e-4 約 8.5–11 倍。相對近似臂同時改了 ≥ 12 個旋鈕，結果無法歸因。〔BRV:23〕
- **研究誠信：** 疊加了未通過 O2 的 RC。〔BRV:24〕
- **prompt-contrastive：** R′ = R(x, c_b) − α·mean_{b′≠b} R(x, c_{b′})。〔BRV:66, 71–74〕
  - 它會連帶消去與文字無關的真實品質訊號。
  - 若 M3 對正確／錯配文字的分數只差 +0.009（README 引用，審查者未重算），R′ 幾乎全是雜訊；batch_std 再把它放大成單位變異數，等於在雜訊上訓練。
- **abort 與其他限制：** `abort_reference_deviation` 依據 on-policy 指標，會誤觸發〔NUM:97〕；`train_variant.py:551` 要求 prompts_per_round == 1〔HO:96〕。
- **整合：** 3 段純文字衝突；全套測試 298 passed／106 skipped／1 failed（唯一失敗是既有的環境依賴測試）。〔BRV:25〕
- **後續：** 已以 F1–F6 修正移植為 2X-RUB（§10.6），尚未執行。

---

## 14. 數學預測與實際結果對照（我的對照，非官方）

- 官方的逐條對照尚未做。〔OUT:157〕
- 下表只用 legacy 表與 MATH 中的預測文字；Base centroid 取 1755 Hz〔RPT:555〕。

| 預測 | 內容（摘要） | 實際 | 判讀 |
|---|---|---|---|
| P1.1（T11／T12） | M3 不會比正式多升；若有變化應變差〔MATH:125–133〕 | ΔM3 −2.747／−2.625；ΔFAD +18.2／+12.7〔T:matched_lr:19–20〕 | 反駁條件未觸發，方向一致；但崩縮幅度遠超過「二階損失」所暗示的程度 |
| P1.2（T13，β = 0） | V20 M3 變化 ∈ [−0.10, +0.20]〔MATH:135–140〕 | EVD ΔM3 −1.587、ΔFAD +16.186〔T:legacy_ext_vs_base:19〕；V20 值未查到 | 預測區間很可能不成立（EVD 已遠低於下界）；反駁條件（V20 ≥ +0.30）未觸發 |
| P2.4（T09，c = 1） | centroid ≥ Base 的 0.8 倍〔MATH:296–298〕 | Δcentroid −155，約 0.91 倍〔T:legacy_ext_vs_base:15〕 | 成立 |
| P2.5（T05／T06） | T05 M3 差 ≤ 0.08 且 centroid ≥ 0.95 倍；T06 centroid ≥ 0.8 倍〔MATH:300–303〕 | T05 +0.009／−5 Hz；T06 −186 Hz，約 0.89 倍〔T:legacy_ext_vs_base:11–12〕 | 成立 |
| P2.7（T10，無 old-policy EMA 衰減） | 與正式在種子範圍內相同〔MATH:314–317〕 | ΔFAD +35.629、ΔM3 −2.689、abs FAD 42.33〔T:legacy_ext_vs_base:16〕 | 「仍崩縮」成立；「與正式相同」不成立（遠超出重跑範圍 13.6–18.0）。反駁條件（不崩縮，或延後 > 50 輪）未觸發。這對「EMA old 不是錨」〔MATH:258–278〕構成反證壓力 |
| P2.8（T03／T04） | r200 centroid ≤ Base 的 0.6 倍〔MATH:319–322〕 | T03 −878，約 0.50 倍；T04 −688，約 0.61 倍〔T:legacy_ext_vs_base:9–10〕 | T03 成立；T04 略超過 0.6 |
| Phase 3：ΔM3 < 0.05 | 〔P3M:91–93〕 | 三 seed 的 \|ΔM3\| ≤ 0.015〔P3S42；P3T〕 | 成立 |
| Phase 3：EMA／raw 位移比 0.22–0.33 | 〔P3M:81–85〕 | 0.207–0.238（自算，P3TS） | 落在下界附近 |

---

## 15. 假說狀態總表

| # | 假說 | 證據 | 狀態 | 出處 |
|---|---|---|---|---|
| 1 | NFT 退化是因為 c_ref 太小 | c = 1e-4 時 reference 梯度比 ≤ .016%、位移 ≤ .28%（等同沒有）；c ≤ .01 時 FAD 與 c = 0 相近；c = 1 把 ΔFAD 降到 +0.46／+0.29／−0.22。但 c = 1 仍為 FAIL／FAIL／NONINF，正式 test 也 FAIL，centroid 仍下降 | **有支持**（作為劑量因子）；「加大 c 即可優於 Base」**已否證** | INC:151–203；Q4S:7–14；T:matched_lr:37–39；P3FR:101 |
| 2 | NFT 退化是因為 LR 太大 | Q4 的 LR 主效果 ΔFAD −5.56／−2.59／−1.37（三 seed CI 皆 < 0）；LR 6e-4 三 seed 全部崩縮；LR 4e-5 時 0 PASS、centroid 仍下降 | **有支持**（劑量；與 c 互相替代） | T:q4_factorial:7–15；T:matched_lr:22–25, 31–33 |
| 3 | NFT 退化是因為 backbone（1.5 vs v1） | v1 相對自身 Base 3/3 PASS，DiD ΔFAD −12.1／−5.7／−3.6；但 v1 Base 本身較差、v1 NFT 的絕對 FAD 仍高於 1.5 Base，有 13 項無法對齊，沒有 v1 DDPO | **未定** | T:backbone_v1_vs_15:7–27；V1I:63–75 |
| 4 | NFT 退化是因為 M3 偏差（低通） | M3 低通偏好 CONFIRMED（+.304、+.321；Stage 0 +0.131）；NFT 的 centroid 100/100 下降；M3 相同時 CLAP 低 .10。但 s42 退化時 M3 也下降（−0.548），「利用」只有相關證據 | **有支持**（偏差存在 CONFIRMED；因果連結 DESCRIPTIVE） | INC:58–65；S0:151–163；P1A:54, 57；R1219:19；RCM:58 |
| 5 | DDPO 不動是因為 LR 或更新力度太小 | LR 4e-5–3e-4 不動；2e-3／6e-3 崩縮且 M3 −2.7；β = 0 崩縮；600 輪 FAD 上升、M3 下降；Adam 步長 RMS ≈ 0.229η 並不小 | **已否證**（LR 與更新數）；KL 強度的維度**未定**（XM 未開始） | T:matched_lr:7–20；T:legacy_ext_vs_base:19；T:master_vs_base:56, 58；MATH:70–79；T:xm_cross_matched |
| 6 | Adaptive reference 有幫助 | pi／dual／prop × 3 seeds 都沒有 PASS；相對固定 c = 1 只是沿同一取捨曲線移動；c 振盪到 max/min 1e3；AR2 兩臂 G1 FAIL | **已否證**（限已測的控制器與 δ；AR2 PI control 未完成） | T:master_vs_base:32–44；RA:54–68；T:ar2:7–8, 14 |
| 7 | Timestep 分層（或更多 timestep）能減輕退化 | TS − ctrl ΔFAD +1.30 [−0.45, +3.52]，沒有可偵測的好處；16 個 timestep 更差（+13.2）；梯度雜訊假說已被部分否證 | **已否證**（描述性、單 seed；不排除 < 2 FAD 的小效果） | T:misc_contrasts:5；T:legacy_ext_vs_base:29–30；INC:229–236；V1P:34 |
| 8 | Rubric recipe 能修好退化 | 近似臂 COLLAPSE（M3 −3.36、FAD +13.5）；LOO 四臂全部 DEGRADED；單加 LR 3e-4 時 FAD +19.3；完整移植（r32/α64、EMA、40 步 shift 3）NOT_STARTED | **已否證**（就近似版而言）；完整移植**未定** | T:rubric_loo:7–12；T:rsf_single_factor:13；T:rubric_port |
| 9 | Ensemble 能抵抗 hacking | 離線：R1／R2 對 M3 hacking 候選仍給 +0.99／+1.11（R2 +0.69／+1.00）；訓練：三臂都 near-null；raw centroid 降幅較小但沒有檢定；P3E 未出 | **未定**（偏否） | S0:186–209；P3T:47–51, 68–69 |
| 10 | LoRA 容量是瓶頸 | **無直接實驗**：r32/α64 單因素 NOT_STARTED。間接證據：r8 已足以 hacking（M3 +1.1–1.5）或崩縮（FAD +11 至 +19），所以容量不是「動不了」的原因；是否限制「改善」則未測 | **未定**（無直接實驗） | T:rubric_port；RUBP:16；T:matched_lr:29–33 |
| 11 | 實作或數值錯誤造成退化 | NFT loss 與官方逐行一致；不是 logging bug；各項 parity 通過 | **已否證** | AUD:5；NUM:11；RCM:65 |
| 12 | 訓練隨機性是唯一原因 | 每次重跑都退化；隨機性主導的是幅度（FAD 差可達 4.4）與 M3 的符號 | **已否證**（「唯一」）；作為幅度的來源**有支持** | T:training_variability:5–11；RCM:66 |
| 13 | 梯度雜訊是主因（官方稽核排名第一） | 更多 timestep 或更大 G 在相同輪數下沒有改善；T22 勘誤後修正為「更新次數是主要因素之一」 | **已否證**（部分） | V1P:34, 105–110；AUD:6–12 |
| 14 | RC 頻譜修正能擋 hacking | O2 在正式 NFT u200 未通過；帶內變暗偏好只從 +.304 降到 +.277；沒有進 RL | **已否證**（離線 gate） | W25I:89–107 |
| 15 | GPU 型號造成結果差異 | 同 checkpoint 推論 DiD ≈ 0；c = 1 訓練的 DiD ≤ 0.016 FAD；弱 reference 的跨卡差與同卡重跑同量級 | **已否證**（評估）；訓練差異歸入隨機性 | T:cross_gpu:9–39；WS2:5, 19 |
| 16 | Phase 3 的 near-null 是預算不足（D-STEP），而非 reference 平衡（D-REF） | raw drift 從 30 到 50 成長 38–75%（自算），符合 D-STEP 的 drift 條件；cos 條件未查到；P3E 未出 | **未定**（偏 D-STEP） | P3TS；P3PRE:197–199；P3E:90–99 |
| 17 | M3 適合繼續作為唯一 reward | 有低通偏好（CONFIRMED）；Audiobox 不完全互補（相關 0.55）；用 M3 做 BoN 在 Base 上 CLAP 不變（訊號並非全無效）；正確與錯配文字的分數差 +0.009（未重算）；授權 gate NOT_ACCEPTED | **未定**（偏否） | INC:58；S0:219–224；RPT:599–601；BRV:72；P3FR:242 |

---

## 16. 文件之間的不一致與未查證項目

1. **X05 數值不一致：**
   - 12/19 首次紀錄為 +.2598 [+.1846, +.3354]〔R1219:18〕；
   - 32 題為 +.321 [.175, .459]〔INC:65〕，W25EF 則記為 +.3208／+.3207／+.3214〔EF:37〕；
   - 68 題為 +.304 [.217, .397]〔INC:58〕；同一 68 題在 W25I 記為 +.304 [.216, .398]〔W25I:103〕（CI 尾數不同）。
   - 12/19 那筆的題數與前處理未載明，**未查證**。
2. **X08 vs B3：** 正式 reference 梯度比，X08 為 .042%、cos −.809，B3 s42 r200 為 .015%、cos −.26。方法與 prompt 數不同。〔RCM:372〕
3. **RSF vs 近似臂（不可加）：** 單加 LR 3e-4 的 FAD +19.3，大於同時改 4 個旋鈕的近似臂（+13.5），但 M3 −0.08 vs −3.36〔T:rsf_single_factor:13；T:rubric_loo:7〕。只有單 seed，5070 Ti 的重跑範圍為 13.4–15.4（abs）。
4. **RSF 的「base」：** handoff／W26L 寫「RSF control FAD 8.5」，指的是 125u 的正式 NFT 對照，不是 Base（5070 Ti Base 約 6.77）〔W26L:9–14；V1P:24〕。數值與表一致（abs 8.51）。
5. **T10 vs MATH：** MATH P2.7 預測 T10「與正式相同」，但 T10 的 abs FAD 42.33 遠超重跑範圍〔MATH:314–317；T:legacy_ext_vs_base:16〕；MATH 中「EMA old 不是錨」的論述〔MATH:258–278〕沒有被更新。MATH 本身也標示未經獨立審查〔MATH:873–891〕。
6. **預測沒有正式對照：** 預測與結果的逐條比對尚未做〔OUT:157〕。§14 只是我的部分對照。
7. **GQ 計數範圍：** RESEARCH_PROGRESS 的「v1 PASS 3/3（c = 1 為 2/3）」與 RCPT 的 new-wave GQ（PASS 5、FAIL 9、NONINF 2）一致；Phase 2 主體的 PASS 4 全部是 DDPO〔RA:50〕。兩份計數範圍不同，引用時要分開。
8. **DDPO β.02：** handoff 稱 β.02「不一致」，RA 則列 b02 s42／s43 為 GQ PASS。兩者都成立：β.02 在 5 個 seed 中 2 個 PASS，β.02 − β.04 的 M3 差符號不一〔T:master_vs_base:59–61, 64, 66；T:ddpo_beta:7–11〕。
9. **Phase 3 的 D-label：** RESEARCH_PROGRESS 稱診斷結果「在本機文件未載明」〔PROG:369〕。我從 P3TS 算出 drift 條件，但 cos(g_NFT, g_ref) 與 raw val M3 的條件**未查到**。
10. **Phase 3 B2 的 test 數字** 與 P1A 的 Phase 1 test 統計相同（CLAP −0.114、KL +0.523、FAD +5.89）〔P3S42:17；P1A:102–109〕，推測是重用同一份 test 輸出，**未查證**。
11. **M3 對正確／錯配文字的差 +0.009** 是審查轉引 README 的數字，審查者未重算〔BRV:72〕，**未查證**。
12. **快照之後的 PENDING：** XM、REG、Rubric 移植、RSL（26l）、v1 DDPO（26h）、P3E、26j 複驗（RA:209 為 0）、AR2 PI control、RSF s43／s44、DDPO s42 B3。全部都沒有結果，或在 2026-12-21 16:51Z 的快照中**未查到**。
13. **official-like light 的確切設定：** 只查到 100u、5090、s42〔T:master_vs_base:68〕，以及稽核建議的 G24／pooled／49 timesteps／LR 3e-4〔AUD:16〕。light 版是否縮減了 timestep（稽核建議的 lite 為 16 + stratified）**未查到**。
14. **Phase 2 GPU-h：** handoff 記 35.2 GPU-h、63 items〔HO:121〕。統計範圍沒有核對，本節不引用為總成本。
