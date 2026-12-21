# Wave 25r 預註冊(B 部分):Rubric-paper-like approximate 臂的 leave-one-out 歸因

撰寫：2026-12-20 約 19:50 台灣時間，任何本部分結果產生前凍結。資料限 D100 開發集；最終保留集不使用。所有結論標 **DESCRIPTIVE（單一 seed）**。

## 1. 問題

wave 25m 的 `P2_RUB_approx_ws2_s42`(RTX 5070 Ti、s42、125 updates)相對同卡 Base:FAD +13.5、CLAP −.23、M3 −3.36。M3 與品質同時崩潰，屬 optimization collapse，不只是 reward hacking。這個臂相對正式 NFT 同時改了 4 個旋鈕(pooled advantage、LR 3e-4、c_ref 1e-3、每個 clip 39 個 timestep),因此無法歸因。

本部分只問：**4 個旋鈕中，哪一個「還原成正式值」就足以讓崩潰消失？**(在同卡、同 seed、同 125 輪下)

不回答：Rubric 論文的完整 recipe(8 prompts × 4 samples、40 步 + shift 3、r32/α64、EMA 等)是否穩定。那需要嘉元 branch 的程式(`prompts_per_round > 1` 目前不被 trainer 接受，`train_variant.py:551`)與其審查修正(F1–F5,見 `RUBRIC_BRANCH_REVIEW` 摘要)，另立波次。

## 2. 臂(全部 lane 1 = RTX 5070 Ti、s42、125 輪、G4、CFG 1、M3 凍結、`ws2_shared_clap`)

| ID | 還原的旋鈕 | 其餘(與 approx 相同) |
| --- | --- | --- |
| `P2_RUBLOO_lr1e4_s42` | LR 3e-4 → **1e-4** | pooled、c_ref 1e-3、39 timesteps |
| `P2_RUBLOO_groupstd_s42` | advantage pooled → **group_std**(正式) | LR 3e-4、c_ref 1e-3、39 timesteps |
| `P2_RUBLOO_cref1e4_s42` | c_ref 1e-3 → **1e-4** | pooled、LR 3e-4、39 timesteps |
| `P2_RUBLOO_ts4_s42` | 39 → **4** timesteps/clip | pooled、LR 3e-4、c_ref 1e-3 |

- 相依：XS_smoke_train、X00_devset、`P2_WS2_ctrl_weak_s42_u200`(同卡 Base／正式對照的 EVD 環境)，並 `after_ended` `P2_B3_DDPO_smoke`(只為排序：讓 DDPO B3 的主 item 先跑，不依賴其結果)。
- lane 1 priority 81–84(在 DDPO B3 71–80 之後、`P2_DDPO_b02_s46` 109 之前)。
- 時間：39-timestep 臂各估 160 分鐘(上限 240,同 approx 實測)；ts4 臂估 40 分鐘(上限 90)。合計約 8.7 GPU-h(估)。
- 數值 guard 沿用 trainer 既有設定(NaN/Inf、silent rounds、parity、reference deviation)，不新增、不放寬。觸發 guard 的臂記為 FAIL 或劣化，不重跑。

## 3. 預先寫定的描述性分類(每臂對同卡 Base,prompt-paired bootstrap)

- **COLLAPSE**:ΔM3 點估計 < −1.0(approx 為 −3.36;正式 NFT s42 在 5070 Ti 為 −.24)。
- **DEGRADED**:非 COLLAPSE,但 GQ FAIL。
- **NONINF / PASS**:GQ 判定照正式定義(CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05;PASS 另需至少一項獨立改善)。

**歸因規則(單一 seed，描述性)**:某旋鈕的還原臂不是 COLLAPSE → 該旋鈕「在此設定下為崩潰的必要條件之一」。可能有多個旋鈕都符合(交互作用)，也可能都不符合(崩潰需要多個旋鈕一起還原才消失)。兩者都照實記錄。

**不確定性**:prompt bootstrap 不代表訓練 seed 變異。5070 Ti 同設定重跑的 FAD 範圍 13.4–15.4,M3 重跑差異約 .2–.3;COLLAPSE 門檻 −1.0 遠大於此，但仍只是單 seed 描述。

## 4. 不做的事

- 不加 seed、不延長輪數；若結果有價值，s43 複驗另立波次並重新審查(HOLD)。
- 不把任何結果稱為 Rubric 論文的重現或否證(RM、資料、backbone 設定都不同)。
- 不使用嘉元的 RC／SpectralGuard／PromptContrast(RC 已未通過 O2 gate)。

## 5. 審查後修訂 A1(2026-12-20 約 19:50 台灣時間；部署後、任何 LOO 結果產生前)

本修訂只處理獨立審查(`INDEPENDENT_REVIEW_P25R.md`)的條件 C1、C2。動到的只有本節的分類定義與離線分析的寫法；YAML、訓練設定、GQ 門檻都不變。寫下本修訂時，4 個 LOO 臂都還沒開始(它們要等 `P2_B3_DDPO_smoke` 結束才會啟動)。

**C1:§3 的分類改成互斥，依序判定(先符合者為準):**
1. **COLLAPSE**:ΔM3 點估計 < −1.0(與 §3 原文相同)。
2. **DEGRADED**:不是 COLLAPSE,且至少一項非劣性邊界不成立(CLAP 下界 < −.01、FAD 上界 > +.50、KL-PaSST 上界 > +.05 任一)。
3. **NONINF**:三項非劣性邊界都成立，但沒有任何一項獨立改善。
4. **PASS**:strict GQ(三項邊界都成立，且至少一項獨立改善)。

原文的 DEGRADED「非 COLLAPSE，但 GQ FAIL」包含了「邊界都成立、沒有獨立改善」的情形，和 NONINF 重疊；本修訂取代原文的 DEGRADED 與 NONINF/PASS 兩行。歸因規則不變：還原臂不是 COLLAPSE,就記為「該旋鈕在此設定下是崩潰的必要條件之一」。

**C2:寫明比較基準、bootstrap 與 checkpoint。**
- **同卡 Base**:RTX 5070 Ti 的 D100 Base EVD 是 `P2_WS2_recover_X01b`(即 `ext/analysis/p2_ws2_same_card.py` 的 `base5070`)。§1 引用的 approx 數字(FAD +13.5、CLAP −.23、M3 −3.36)也是對這個 Base 算的。
- **Bootstrap**:prompt-paired bootstrap,`numpy.random.default_rng(42)`;均值類指標(CLAP、KL-PaSST、M3)抽 4,000 次，FAD 抽 1,000 次，與 25r gate 及既有 GQ 程式(`ext/phase2_quality_gate.py` 的 `bootstrap_draws`)相同。
- **Checkpoint**:每個臂只用它在第 125 輪(最後一輪)產生的 EVD。這是每個臂唯一的 EVD,不挑 checkpoint。
- 任何臂若 STATUS 不是 PASS(guard 觸發、FAIL、REVIEW、缺檔),記為 FAIL 並照實報告，不重跑、不放進分類表的 PASS 行。
