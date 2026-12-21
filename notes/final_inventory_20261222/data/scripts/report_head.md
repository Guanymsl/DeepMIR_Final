# COMPLETE_RESEARCH_REPORT — DeepMIR Team AMBA 偏好引導文字轉音樂：完整研究報告(2026-11-28 → 2026-12-22)

**結論**

1. **目前沒有任何一個微調模型被證實「人聽起來比 Base 好」。** 真人盲聽最多 1 位聽者，沒有可推論的資料。
2. **每一條研究線都出現了「reward 被利用」的型態，而且每個 RM 被利用的方式不同：**
   - 早期 rm_ab 不加 KL:音量變大；
   - Temporal NFT 的 A6:取消淡出；
   - M3:低通、壓暗。
   
   在所有階段，只有足夠強的煞車(KL 或 reference)能防止崩壞。但在 ACE-Step 1.5 + M3 上，煞車越強,reward 增益也越小。
3. **DDPO 在 Expr4 預算下接近 Base,原因是梯度訊雜比低，不是步長太小。原版 DiffusionNFT 比 Base 差，原因是參考項等同不存在，加上 M3 的低通偏好。**
4. **ACE-Step v1 對原版 NFT 配方較耐受，但絕對品質不如 1.5 Base。**
5. **最後的正面候選是 Phase 3 延長(P3E)的合成 reward(M3 + Audiobox)。**
   - s42 驗證集 u100 raw:R1(平均)ΔM3 +0.098、R2(取小)+0.086。只用 M3 的對照組 R0 是 +0.121,低通也最多。
   - CLAP / KL / FAD 的點估計沒有變差，但依 GQ 規則還不能證明不劣(ΔKL 上界 +0.16 到 +0.29;FAD 只有 19 個 prompt)。
   - 三個 seed 的 test100(u200 的 EMA 主結果與 raw 次要結果)點估計在 12/23 02:02(台灣)出齊。

本報告由盤點產生，數字都來自檔案或叢集紀錄。逐列資料在 `ALL_EXPERIMENTS.csv`(454 列)。可比較模型的總表與關鍵問題的回答在 `FINAL_RESULTS_SUMMARY.md`;實驗室即時狀態在 `GPU_STATUS_AND_ETA.md`;最後 72 小時的計畫在 `RESEARCH_CONVERGENCE_PLAN.md`。

## 0. 讀法

### 0.1 本報告的結構

| 部分 | 內容 | 撰寫方式 |
|---|---|---|
| 第 0–1 部分(本頁開頭) | 時間線、跨階段綜合、超參數實驗總表、成功 / 失敗 / 無效 / 未完成總表、P3E 最新結果 | 盤點時直接從來源表產生 |
| 第 2 部分 | 早期:P0 Reward Model、P1 DDPO 與 Local Credit、P2 Temporal DiffusionNFT | 逐項附 `路徑:行號` 出處 |
| 第 3 部分 | 10 秒 M3 研究(study10s)與 Expr4 正式規格 | 同上 |
| 第 4 部分 | Phase 2 與 Phase 3 的分析、數學與機制(13 個方向、預測對照、假說總表、文件矛盾) | 同上 |
| 第 5 部分 | 真人盲聽 | 同上 |

第 2–5 部分各自有出處縮寫表，路徑相對於專案根目錄(`深度學習於音樂分析及生成/`)。

### 0.2 資料分級(每個結果都標明屬於哪一級)

| 分級 | 定義 | 各階段實際使用的集合 |
|---|---|---|
| 開發(development) | 用來選方法 / 設定 | P2 的「held-out 300」(12/12 改稱 development);study10s 的 dev panel;Expr4 / Phase 2 的 D100 |
| 驗證(validation) | 選 checkpoint、gate | P1 的 64 prompts × 2;P2 的 24 prompts;Expr4 val20;Phase 3 / P3E 的 VAL20 |
| 正式測試(formal test) | 只在預註冊最終評估使用 | P1 的 test553(該階段的正式 test);Expr4 / Phase 3 的 test100。P2 的凍結確認集(第 301–600 首)**從未使用** |
| 真人(human) | 盲聽偏好 | web2 / web3 / pair1 / pick1 / pick2 / offline20,都沒有凍結 |

### 0.3 證據標籤

| 標籤 | 意義 |
|---|---|
| CONFIRMED | 多 seed 或多 run 一致，並有適當檢定 |
| DESCRIPTIVE | 單 run,或沒有檢定 |
| PRELIMINARY | 方向一致，但 n 太小 |
| FAILED | 失敗 |
| NO-EFFECT | 沒有效果 |
| PENDING | 尚未完成 |
| RETRACTED | 已撤回 |

**所有 CI 都是 prompt 層級的 bootstrap,不含訓練 seed 變異。** 同設定重跑在 5090 上 FAD 可差到 4.4;rep3 − rep2 的 ΔFAD 為 +0.924 [+0.344, +1.584]。

### 0.4 獨立審查後的更正(優先於第 2–5 部分的原文)

第 2–5 部分是各章盤點 agent 的原文，沒有逐句改寫。獨立審查(`review/REVIEW_FINDINGS.md`)指出的問題，以本節與 `FINAL_RESULTS_SUMMARY.md` 為準:

| 位置 | 原文 | 更正 |
|---|---|---|
| 第 4 部分 §15 #15 | GPU 型號差異「已否證(評估)」 | 推論層面差異很小，但不是 0:同一 DDPO checkpoint 的 FAD DiD +0.101 [+0.010, +0.187]。訓練層面有可量測差異：DDPO R04 / R02 的 M3 DiD −0.249 [−0.357, −0.150];原版 NFT 3 次平均的 FAD DiD +0.928 [+0.324, +1.537]。這些差異無法和 seed / 混沌分開。c=1 的 DiD ≈ 0 |
| 第 4 部分 §15 #6、#7 | AR、timestep 分層「已否證」 | 兩者都是「沒有找到改善」的 null 結果(單 seed 或 CI 含 0),標籤統一改為**不支持** |
| 第 4 部分 §15 #16、Phase 3 各處 | Phase 3 u50 是「near-null」 | 效果可量測，但量級可忽略:R0 EMA u50 s42 在 test100 是 GQ PASS(KL-PaSST −0.008 [−0.015, −0.001]);R0 EMA 的 z_AB 與 KL-PaSST、raw 的 M3 與 z_AB 依 A4 規則判為 replicated;ΔM3 只有 +0.005 |
| 各處引用 DDPO s42 | s42 = −0.177 | s42 有三個結果:R04 −0.177、R02 +0.072、正式 checkpoint +0.032。只有 R04 為負 |
| 各處引用 NFT 梯度範數 | 0.20–0.31 | 這只是 s42 塌縮 run 的值；s43 / s44 為 0.025,c=1 為 0.009–0.013,和 DDPO 的 0.0009–0.0017 約差 1 個數量級 |
| 各處的「ΔFAD ≈ 2.4–2.9 × ΔM3」 | NFT 共同的取捨線 | 只在 seed 42 大致成立;s43 / s44 有「M3 上升、FAD 點估計下降」的 NONINF 臂(FAD CI 含 0)。完整 52 臂表在 `FINAL_RESULTS_SUMMARY.md` |

**標籤規則:** 「否證」只用在有反向證據的情況(例如提高 LR 反而崩縮);「不支持」用在沒有找到效果的 null 結果;「未檢驗」用在還沒有直接實驗的情況。

## 1. 研究時間線

| 階段 | 日期 | Backbone | Reward | 片長 | 主要問題 | 結果摘要 |
|---|---|---|---|---|---|---|
| P0 RM | 11/28– | — | MusicPrefs 偏好資料訓練 BT 頭 | — | 能否訓練出可用的偏好 RM | rm_ab 0.703、rm_dragon 0.724(CV 準確率);system_bt 0.623 |
| P1 DDPO / LC | 11/28–12/06 | ACE-Step 1.5 SFT + LoRA | rm_ab / rm_dragon | 10 s | DDPO 是否可行；Local Credit | 加 KL 才穩定;LC > DDPO(5 seeds,Holm p .038) |
| P2 Temporal DiffusionNFT | 12/10–12/14 | 1.5 SFT | AIME / MERT 1 Hz | 30 s | 時間信用分配 | A3 > base(7 seeds);A6 對 A3 無效，且是 reward hacking(取消淡出) |
| P3 study10s | 12/15–12/16 | 1.5 SFT(有文件矛盾) | 官方 M3 | 10 s | 官方 RM 的特性、長訓練 | M3 gate NOT_ACCEPTED(不看文字、偏好低通);NFT DEGENERATE;DDPO 要 480 次以上更新才動 |
| P4 Expr4 正式 | 12/16 | **1.5 Base** | M3 | 10 s | 團隊正式規格:DDPO vs NFT | DDPO ≈ Base;NFT reward hacking + 低通崩縮 |
| P5 Phase 2 | 12/17–12/20(延伸到 12/23) | 1.5 Base(另有 v1) | M3 | 10 s | NFT 退化原因：參考強度、LR、AR、Rubric、v1、DDPO 為何不動 | 見第 4 部分與 `FINAL_RESULTS_SUMMARY.md` |
| P6 Phase 3 / P3E | 12/21– | 1.5 Base | z(M3)、M3 + Audiobox 平均 / 取小、Audiobox | 10 s | 多 reward 合成能否抵抗 hacking | u50 三臂 ≈ Base(預測中的 near-null);P3E u100 驗證出現移動(本頁 §5) |
| P7 真人 | 12/20– | — | — | 10 s | 盲聽偏好 | 沒有可推論資料 |

## 2. 跨階段綜合

### 2.1 reward hacking 的共同結構

| 階段 | RM | 被利用的方向 | 證據 | 防止的方法 |
|---|---|---|---|---|
| P1 | rm_ab | 音量變大 | 不加 KL 的 run A:Δrm_ab −0.1071(test),響度 +1.20 dB;N2 崩潰 −0.5036 | KL β .04(6/6 為正) |
| P2 | AIME 1 Hz | 取消結尾淡出、降低多樣性 | A6 在 92.5 % / 87.5 % 片段取消淡出;MuQ 多樣性 0.319 / 0.346(base 0.467 / 0.480);PQ −0.25 | 均勻信用 A3(PQ +0.17 / +0.13);R0-body 因子實驗 |
| P3 / P4 / P5 | M3 | 低通、壓暗 | M3 低通交互作用 +0.304 [+0.217, +0.397](68 prompts);Track A NFT 72.8 % 片段在 4 kHz 以下;Expr4 NFT centroid 2167 → 632 Hz | c_ref 1 降低但沒有消除(test100 FAD +0.46);RC 頻譜修正失敗(O2) |
| P6 | M3 + Audiobox | 輕微低通，尚無崩縮跡象 | P3E u100:R1 / R2 的 centroid 仍下降，但比 R0 少(−57 / −42 vs −80 Hz) | 合成 reward(單 seed,待複驗) |

共同結論:
- 在所有測過的組合中，單一 RM 加上弱煞車都找到了該 RM 的漏洞。
- 「reward 上升」從來不是充分的成功證據。在每一個階段，都需要獨立指標(PQ / CLAP / FAD / KL-PaSST / MuQ 多樣性 / 頻譜)才能分辨真改善與 hacking。

### 2.2 煞車與移動的取捨(ACE-Step 1.5 + M3)

- **參考強度劑量曲線(D100,s42,LR 1e-4):**

  | c_ref | 1e-4 | .3 | .6 | 1 | 3 |
  |---|---|---|---|---|---|
  | ΔM3 | −0.55 | +0.53 | +0.31 | +0.20 | +0.05 |
  | ΔFAD | +11.3 | +1.44 | +0.76 | +0.46 | +0.28 |

- **衍生關係。** seed 42 的 NFT 臂大致落在 ΔFAD ≈ 2.2–2.9 × ΔM3;s43 / s44 有「M3 上升、FAD 點估計下降」的臂(GQ NONINF,FAD CI 含 0),所以這不是跨 seed 的固定比例(`FINAL_RESULTS_SUMMARY.md` 衍生表，共 52 臂)。LR 與 c_ref 是可以互相替代的煞車:Q4 的 FAD 交互作用三個 seed 分別為 +10.8 / +4.4 / +2.9。
- **數學面。**
  - DDPO 的 KL 可以換成 velocity MSE:KL_k = w_k · MSE,w_k = b_k² / (2σ_k²);β .04 的平均有效係數 4.428e-3,約為 NFT c_ref 1e-4 的 44 倍。
  - B3 量測：原版 NFT 的 reference 梯度最多約為 policy 梯度的 .016 %(三個 seed、五個 run;中位數約 1.55e-4)。
  - 細節見第 4 部分 §2–§3。

### 2.3 ACE-Step 版本與 SFT / Base

- **P1–P3 用 1.5 SFT,Expr4 之後用 1.5 Base。** 兩者的結果不能直接比較(第 2 部分 §0、第 3 部分 §5)。
- **v1 對 1.5(D100,各自對自己的 Base):**
  - v1 原版 NFT 3/3 seed GQ PASS;DiD FAD −12.1 / −5.7 / −3.6。
  - v1 Base 本身較差:FAD 8.88 vs 6.70、CLAP 0.158 vs 0.232。
  - v1 微調後最好的 FAD 7.74、CLAP 0.176,仍不如未微調的 1.5 Base。
  - 有 13 個變因無法對齊(第 4 部分 §9)。

## 3. 超參數實驗總表

數字是對同卡 Base 的差(D100,單 seed 除非註明)。來源:`report_latest/tables/*.csv` 與第 4 部分。

| 超參數 | 測過的值 | 主要結果 | 結論 |
|---|---|---|---|
| **LoRA rank / α** | Expr4 全部 r8 / α8(q/k/v/o)。Rubric 移植的 r32 / α64 單因子尚未執行(規劃 3 seeds,s43 / s44 條件式) | r8 已足以 hacking(ΔM3 +1.1 到 +1.4)或崩縮(ΔFAD +11 到 +19) | 容量不是「動不了」的原因；是否限制「改善」**未測**(唯一直接測試排程中) |
| **LR(NFT)** | 1e-5(T05)、4e-5、1e-4、6e-4 | 1e-5:ΔM3 +0.009(NONINF)。4e-5 弱參考:+0.182 / +0.351 / +0.154(FAIL / FAIL / NONINF)。1e-4 原版：崩縮或 hacking。6e-4 弱參考:ΔM3 −2.789、ΔFAD +10.6;6e-4 c=1:ΔM3 +0.238、ΔFAD +0.643 | LR 是劑量因子;Q4 的 LR 主效果 ΔFAD −5.56 / −2.59 / −1.37(三個 seed 的 CI 都 < 0) |
| **LR(DDPO)** | 4e-5、1e-4、3e-4、6e-4、2e-3、6e-3 | 4e-5–3e-4:ΔM3 +0.005 / +0.008 / +0.013。6e-4:s43–s46 為 +0.019 到 +0.105;s42 三個結果 −0.177(R04)/ +0.072(R02)/ +0.032(正式)。2e-3 / 6e-3(舊 runtime):ΔM3 −2.75 / −2.63 崩縮 | 「步長太小」已否證 |
| **KL β(DDPO)** | 0、.02、.04(XM 的 9.03e-4 排程中) | β = 0(T13):ΔM3 −1.587、ΔFAD +16.2。β .02 − β .04 的差在 5 個 seed 間符號不一 | KL 是必要的回復力；最適 β 不明 |
| **c_ref(NFT)** | 1e-4、1e-3、.01、.1、.3、.6、1、3;自適應 | 見 §2.2;c ≤ .01 時 FAD 與 c = 0 相近;c = 1 的 test100 FAIL(FAD 上界 .727) | 有支持(劑量);「只加大 c 就能優於 Base」不支持(沒有 NFT 臂 PASS) |
| **更新次數** | 50、100、125、200、600 | NFT c=1 600 輪 ΔFAD +0.86;c=3 600 輪 +0.35(5070 Ti 為 +0.29,NONINF);DDPO 600 輪 +3.36 / +1.16;Phase 3 u50 效果可量測但可忽略;P3E u100 開始移動 | 在 LR 1e-4、G4 下更長不會更好(dev 單 seed);在 c=1、LR 4e-5、16 rollouts / 更新下，限制因素是更新數 |
| **Batch / group** | 1 prompt × G4(Expr4)、4 × 4(Phase 3)、G24 pooled(official-like)、G8(P1 / 舊 runtime) | official-like G24、LR 3e-4:ΔM3 +1.434、ΔFAD +9.45(hacking);更大 G 在相同輪數下沒有改善 | batch 沒有單獨解決問題 |
| **Timestep 數 / 抽樣** | 每個 clip 4(預設)、8(T45)、16(T43、T14)、39(Rubric)、分層(TS) | T43 ΔFAD +13.2;T45 ΔFAD +5.89、ΔM3 +0.621;TS − ctrl ΔFAD +1.30 [−0.45, +3.52](NO-EFFECT);Rubric 單因子 39 ts ΔFAD +8.8;DDPO 16 ts(T14)ΔM3 +0.064 [+0.017, +0.111],但 KL FAIL | 對 NFT:更多 timestep 沒有改善、分層無效(單 seed,多為 legacy)。對 DDPO:更多 timestep 開始移動 M3,與「每輪訊號弱」一致 |
| **EMA** | Phase 3 / P3E EMA .99;NFT old-policy 衰減(T10 拿掉);Rubric adapter EMA 0.9(排程中) | EMA u50 / u100 ≈ Base(EMA / raw 位移比 0.207–0.238);T10 拿掉衰減:ΔFAD +35.6、ΔM3 −2.69 | EMA .99 在 ≤ 100 次更新時把效果稀釋到接近 0;old-policy 衰減是必要的錨 |
| **CFG** | 推論 CFG 1.0(Expr4 決定)、訓練 CFG(延後) | — | 延後，不是負面結果 |
| **自適應參考** | pi / dual / prop × 3 seeds、AR2 兩臂 | 沒有 PASS;c 的最大 / 最小比達 1e3;AR2 G1 FAIL | 不支持(限已測的控制器) |

## 4. 成功、失敗、無效與未完成總表

| 類別 | 項目 | 關鍵數字 | 標籤 |
|---|---|---|---|
| **成功** | P1 DDPO 加 KL 提高 RM 分數(test553) | Δrm_ab +0.0524 [+0.0448, +0.0596];6/6 為正 | CONFIRMED(訓練 RM 家族) |
| 成功 | P1 Local Credit 優於 DDPO | LC − DDPO +0.063(Holm p .038) | CONFIRMED(訓練 RM) |
| 成功 | P2 均勻時間信用 A3 優於 base | +0.2464 [+0.2101, +0.2826](7/7);PQ +0.17 / +0.13 | CONFIRMED(development) |
| 成功(相對) | v1 原版 NFT 對 v1 Base | 3/3 GQ PASS | CONFIRMED(相對);絕對品質仍較差 |
| 小幅成功 | DDPO β .04 s43 / s44、β .02 s42 / s43 的 GQ PASS | ΔM3 ≤ +0.141;改善靠 KL-PaSST 或 CLAP | DESCRIPTIVE(5 seeds 中各 2 個) |
| 最接近 | NFT c=1(B3)在 test100 | M3 +0.21、PQ +0.13、CE +0.28,但 FAD +0.46(GQ FAIL) | DESCRIPTIVE(單 seed test,prompt CI) |
| **失敗** | Expr4 原版 NFT | test100 FAD 12.23 vs 6.34、CLAP 0.135 vs 0.249 | CONFIRMED |
| 失敗 | Rubric 近似 / official-like light | ΔFAD +13.5 / +9.45 | DESCRIPTIVE(單 seed) |
| 失敗 | P1 不加 KL | 4/4 變差 | CONFIRMED |
| 失敗 | P2 A7 / A5 | 3/3、1/1 崩潰 | CONFIRMED / DESCRIPTIVE |
| 失敗 | study10s Track A NFT u160 | DEGENERATE | DESCRIPTIVE(dev,單 seed) |
| 失敗 | M3 gate | NOT_ACCEPTED | CONFIRMED |
| 失敗 | 自適應參考(AR、AR2) | 沒有 PASS、振盪 | CONFIRMED(3 seeds) |
| 失敗 | RC 頻譜修正 | O2 不通過，沒有進 RL | FAILED |
| 失敗 | DDPO / NFT 長訓練(600 輪) | 6 臂中 5 個 FAIL、1 個 NONINF | DESCRIPTIVE(dev 單 seed) |
| **無效** | A6 對 A3 | +0.0363,Holm p .156 | NO-EFFECT |
| 無效 | LC 第二次置中 | +0.011,p .43 | NO-EFFECT |
| 無效 | Timestep 分層 | ΔFAD +1.30 [−0.45, +3.52] | NO-EFFECT(單 seed) |
| 可量測但可忽略 | Phase 3 R0–R2 u50(EMA) | test100 合併 ΔM3 +0.002 到 +0.004;R0 s42 GQ PASS(KL-PaSST −0.008);R0 EMA 的 z_AB、KL-PaSST 判為 replicated | CONFIRMED(效果量可忽略，預測中) |
| 無效 | DDPO matched LR 4e-5 / 1e-4 | ΔM3 +0.005 / +0.008 | NO-EFFECT |
| **撤回** | larger_clap_music RM;P2「A1/A2 DDPO 不動」(lr bug B5);log 的跨方法漂移比較;「劣化只隨更新次數累積」 | — | RETRACTED |
| **未完成** | P3E(S4 / S5 / test100,R0–R3 × 3 seeds) | 點估計 12/23 02:02 | PENDING |
| 未完成 | XM、REG、Rubric 移植(含 r32 / α64)、v1 DDPO、RSL、RSF s43 / s44、AR2 複驗 | 點估計 12/23 13:49 前 | PENDING |
| 未完成 | 真人盲聽 | 最多 1 位聽者 | PENDING |
| 未完成 | cross_rm 第 2–3 階段、Phase 21 梯度庫(FAILED,資料未檢查)、P2 凍結確認集 | — | PENDING / 未使用 |

## 5. Phase 3 延長(P3E):最新驗證結果(盤點時直接讀取)

- **設計(P3E_PREREG):** R0–R2 從 u50 延長到 u100(S4),再到 u200(S5);另加 R3 = 只用 Audiobox。其他設定不變:LR 4e-5、c_ref 1、4 prompts × 4 rollouts、EMA .99、LoRA r8 / α8。
- **test 規則:** 最終 update 的 EMA 與 raw,加上一個由驗證集選出的 EMA。test 數字要等該 seed 的所有 test 項目結束才打開。
- **意外結果:** 預註冊預測 (P-E4):R0 在 u100 仍維持 |ΔM3| ≤ .02,除非 raw 漂移超線性成長。s42 驗證的 R0 raw u100 ΔM3 = +0.121,超出這個範圍；EMA u100 仍近 Base。

P3E_VAL_TABLE

- **解讀(單 seed,描述性):** raw 權重從 u75 到 u100 開始移動，同時 CE / PQ 上升。CLAP、KL-PaSST、VAL20 FAD 的點估計沒有變差，但依 GQ 規則還不能證明不劣：三臂的 ΔKL 上界 +0.16 到 +0.29(門檻 +0.05),R0 的 ΔCLAP 下界 −0.0115(門檻 −0.01),FAD 只有 19 個 prompt、沒有 CI。
- **低通程度:** 只用 M3 的 R0 最多(centroid −80 Hz),R2 最少(−42 Hz)。
- **尚未知道的事:** 這是否在 s43 / s44 重現；在 u200 是否持續或開始退化;test100 結果。時間表見 `GPU_STATUS_AND_ETA.md` §5。

---

