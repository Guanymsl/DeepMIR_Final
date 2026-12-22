# 研究問題 ↔ 證據對應表（Expr4 reward hacking，2026-12-22）

> 唯讀綜整：只讀本地檔案，沒有連叢集、沒有動任何 git repo。數字一律照抄來源，括號內為來源檔:行號。
> 規則來源：`COMPLETE_RESEARCH_REPORT.md` §0.4–0.6（CRR:58–121）優先於報告後文。標籤依 CRR:71：**否證**只用於有反向證據；無效果一律寫**不支持**；沒有直接實驗寫**未檢驗**。NONINF ≠ 等價、≠ 改善。所有 CI 都是 prompt bootstrap，不含訓練 seed 變異（同設定在 5090 重跑 FAD 可差 4.4）。

## 0. 來源縮寫與狀態快照

| 縮寫 | 檔案（R = `C:/Users/User/Desktop/台大電機/大四上/深度學習於音樂分析及生成`） |
|---|---|
| CRR | `R/expr4_phase3_wt/notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md`（2248 行） |
| FRS | 同資料夾 `FINAL_RESULTS_SUMMARY.md`（447 行） |
| RCP | 同資料夾 `RESEARCH_CONVERGENCE_PLAN.md` |
| NRP | 同資料夾 `NEXT_RESEARCH_PLAN_20261222.md`（C1–C5、M1–M7、E1–E5、wave 28 GPU-h） |
| CSV | 同資料夾 `ALL_EXPERIMENTS.csv` |
| SD | `R/tmp/state_dumps/state_dump_20261222T0804Z.json`（state_ts 07:57:01Z；576 items：PASS 406、None 133、FAIL 29、REVIEW 4、ATTEMPT 4） |
| F1／F2 | `R/tmp/expr4_phase3_wave28/snap/facts1.out`／`facts2.out`（叢集事實傾印） |
| W27 | `R/expr4_phase3_wt/expr4/phase3/reviews/wave27/`（27p/h/r/a/b 部署紀錄） |
| V1CP／V1EP | `R/expr4_phase3_wt/expr4/phase3/docs/V1C_PREREG.md`／`V1E_PREREG.md` |

- 已排程欄的 item id 省略前綴 `e4x_`；括號內為 SD 的 rec_state（None = 尚未執行）。
- **Wave 28：建置中、未部署、SD 中沒有任何 item id。** 內容依 NRP:22–26：核心（SFT 原版 NFT／R0／R1／DDPO ×3、smoke、Base 補評估，5090 ≈ 18.7 h）；F1／F2（1.5 Base 與 SFT 的 Mean，原版 NFT 配方 ×3，≈ 4.3 h）；F3／F4（v1 R0／R1，P3E 配方 ×3，≈ 16.6 h 外推）；SFT R2 ×3（≈ 7.1 h，最低優先）；ws3 上 SFT_CAL、test100、同卡檢查、試聽音檔（≈ 5 h）。預計里程碑 NRP:37–40（最後一項 12/25 約 07:30）。
- 「CPU」路徑指在實驗室 CPU 節點對既有音檔／log／checkpoint 做分析（資料在叢集，不在本機）。M3／Audiobox 能否在 CPU 上有效率執行尚未量測（NRP:61 要求先量速度）。
- 剩餘最便宜路徑的順序固定為：①既有資料 CPU → ②數學／模擬 → ③既有 checkpoint 的 GPU 推論 → ④新 GPU 訓練 pilot。

---

## P0-A　M3 reward hacking 的形成機制

#### A1　M3 本身是否偏好低通（RM 偏差）
- **狀態：已回答**｜證據類型：因果（對 RM 的離線受控介入）｜標籤：CONFIRMED
- 既有證據：X05 LPF 交互 +.304 [.217, .397]（68 題），CLAP 交互 −.056，gain-only +.002，32 題 +.321〔CRR:1408〕；S5 降質：LPF 6 kHz +0.20、4 kHz +0.25（CI > 0），2 kHz −0.16，1 kHz −0.81，MP3 64 kbps +0.13，雜訊／削波／dropout 單調下降〔CRR:869〕；Base 加 6 kHz LPF，M3 −.828 → −.697〔CRR:1411〕；Stage 0 LPF 使 M3 +0.131〔CRR:1385–1440〕。
- 已排程：無。
- 剩餘最便宜路徑：無需新實驗；細部劑量曲線歸 A3。
- **不要重訓：是**（M3 LPF probe 只需 CPU 重分析）。

#### A2　NFT 訓練是否實際「利用」低通（生成器分布偏移）
- **狀態：部分回答**｜證據類型：相關｜標籤：偏差 CONFIRMED，「利用」DESCRIPTIVE〔CRR:2111〕
- 既有證據：Expr4 NFT centroid 2167 → 632 Hz〔CRR:139–150〕；P1A val centroid 1645 → 581，HF ratio .0072 → .0001〔CRR:1414；1177–1210〕；逐 prompt 內 M3 與 centroid／HF／頻寬相關 −0.45／−0.54／−0.44〔CRR:1416〕；centroid 在 100/100 題下降〔CRR:1417〕；Track A u160 NFT M3 +0.613、centroid −723、rolloff −1604、bw30 −1799、0.728 的片段低於 4 kHz〔CRR:954–984〕；解讀 4：S5 probe 只給 +0.20／+0.25 sd，但 centroid 下降 45%（refdev 4.4e-3），NFT 利用的不只是頻寬〔CRR:1428〕。反例：s42 退化時 M3 也下降（−0.548，FAD +11.306）〔CRR:1385–1440〕。
- 已排程：無直接檢驗。
- 剩餘最便宜路徑：①C2 對所有既有音檔算頻譜特徵並與 ΔM3 做 run 內／run 間相關（C5）→ ②M2 線性高斯 r = r* + b(x) 模型〔NRP:70〕→ ④**因果檢驗只能靠訓練**：E1 頻譜限制式 NFT 或 E4 LPF 魯棒 M3 頭後再訓練〔NRP:81, 84〕，單 seed pilot。
- 不要重訓：是（既有 NFT 臂已足夠描述）。

#### A3　Reward 對各種音訊失真的 dose-response
- **狀態：部分回答**｜證據類型：因果（對 RM 的離線介入）｜標籤：CONFIRMED（已測點）
- 既有證據：只有 LPF 1／2／4／6 kHz、MP3 64 kbps、雜訊／削波／dropout〔CRR:869〕；gain-only +.002〔CRR:1408〕；早期 rm_ab 的響度偏好：P1 run A Δrms +1.1956 dB〔CRR:418–437〕、β 越小 reward 與響度越高，K01 rms +0.6784〔CRR:453–465〕。
- 缺：HPF、細格 cutoff、EQ 斜率、動態範圍壓縮、淡出修改；Audiobox CE／PQ 與 CLAP 的同組曲線。
- 已排程：無。
- 剩餘最便宜路徑：①**C3**：對 test100／D100／P3EL／V1C 既有音檔做 LPF／HPF（多個 cutoff）／增益／淡出／壓縮，用 M3（與抽樣的 Audiobox）評分〔NRP:61〕；若 CPU 太慢 → ③GPU 推論（只評分，不生成）。
- 不要重訓：是。

#### A4　區分 RM 偏差與生成器訓練造成的分布偏移
- **狀態：部分回答**｜證據類型：機制（配對比較）；BoN 為不經訓練的介入｜標籤：DESCRIPTIVE
- 既有證據：X06 在相同 M3 下，NFT 的 CLAP 低 .109 至 .103；BoN 選 Base 樣本使 M3 −0.824 → 0.238，CLAP 0.237 → 0.235〔CRR:1419〕；M3 BoN 把窄頻比例 0.517 → 0.650，A0 Best-of-32 勝過 DDPO u640〔CRR:1013–1040〕。解讀：選擇本身就偏向窄頻（RM 偏差）；NFT 在相同 M3 下另有 CLAP 損失（訓練造成的額外偏移）。
- 已排程：無。
- 剩餘最便宜路徑：①用既有 BoN 與 NFT 音檔在「M3 匹配」條件下比對頻譜與 Audiobox（C2+C5）→ ②M6 p* ∝ p0·exp(r/β) 模擬〔NRP:74〕。
- 不要重訓：是。

#### A5　不同 prompt 是否一致
- **狀態：已回答（描述性）**｜證據類型：相關｜標籤：DESCRIPTIVE
- 既有證據：centroid 100/100 題下降〔CRR:1417〕；X05 在 32 題與 68 題都成立（+.321／+.304）〔CRR:1408〕；M3 對文字不敏感：自己 prompt − 打亂 prompt +0.009 [−0.146, 0.171]〔CRR:867〕。
- 已排程：無。剩餘：無。不要重訓：是。

#### A6　不同音樂類型是否一致
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 既有證據：無依類型分層的分析。
- 已排程：無。
- 剩餘最便宜路徑：①把既有逐 prompt ΔM3／Δcentroid／ΔFAD 依 prompt 的類型標籤分層（C2+C5），不需新生成。
- 不要重訓：是。

#### A7　不同訓練 seed 是否一致
- **狀態：部分回答**｜證據類型：相關｜標籤：DESCRIPTIVE
- 既有證據：NFT s42 崩縮（M3 −0.548、FAD +11.306），s43／s44 為 hacking（M3 +1.170／+1.094）〔CRR:1385–1440〕；固定 bank MSE s42 .0316／s43 .0234／s44 .0130，對應 ΔFAD +11／4.6／2.7；s42 drift MA20 從第 ~180 輪起 .27–.48〔CRR:1754〕；FAD/M3 2.4–2.9 的比值只在 s42 成立〔CRR:58–71〕；P3E S5 gate：raw val M3 在 u50 → u100 九個 arm×seed 全部上升（例：s42 R0 −0.915 → −0.782）〔F1:265–432〕（只是訓練 RM）。
- 已排程：P3E 剩餘 S5 與 test（見 D2）。
- 剩餘最便宜路徑：①C4 對三 seed 的 training_log 對齊曲線，找 s42 分岔點 → ②M4 低 SNR 漂移模擬。
- 不要重訓：是（不加 seed，CRR:113–121）。

#### A8　M3、Audiobox CE／PQ、CLAP 的相關與共同偏差
- **狀態：部分回答**｜證據類型：相關｜標籤：DESCRIPTIVE
- 既有證據：組內 Pearson：M3 與 PQ 0.54、CE 0.66〔CRR:870〕；M3–AB 相關 0.29／0.55／0.56〔CRR:2016〕；逐首 LPF 偏差的 Spearman −0.06／−0.13／−0.08〔CRR:2017〕；Stage 0：LPF 使 M3 +0.131，但 AB z −0.517／−0.698〔CRR:1385–1440〕；排序能力 AIME 0.696 vs 舊 RM 0.699〔CRR:859–879〕；P0：rm_ab 0.703、rm_dragon 0.724 vs system_bt 0.623〔CRR:357–375〕。
- 已排程：無。
- 剩餘最便宜路徑：①在 C3 的同一批失真音檔上同時算 M3／CE／PQ／CLAP，做偏差相關矩陣。
- 不要重訓：是。

#### A9　其他 RM 被利用的方式（早期階段）
- **狀態：已回答（描述性）**｜證據類型：相關＋離線介入｜標籤：DESCRIPTIVE
- 既有證據：rm_ab 偏好響度：P1 響度 +1.20 dB〔CRR:139–150〕，run A Δrms +1.1956 dB〔CRR:418–437〕；尾段：A6 取消淡出 92.5%／87.5%〔CRR:663〕，Base 最後 5 秒 −1.59、加雜訊後 +0.66 到 +1.25〔CRR:656–661〕；固定狀態 A6/A3 偏離比 9.72 [8.70, 10.89]，78% 在最後 5 秒〔CRR:715–719〕。結論：每個 RM 被利用的維度不同（M3 低通、rm_ab 響度、尾段偏差）。
- 已排程：無。剩餘：無。**不要重訓：是。**

---

## P0-B　DDPO 與 DiffusionNFT 的數學與梯度機制

#### B1　Objective／gradient／regularization 的推導與 KL ↔ MSE 換算
- **狀態：已回答**｜證據類型：數學（定理＋數值驗證）｜標籤：CONFIRMED
- 既有證據：KL = w_k·MSE，w_k = b_k²/(2σ_k²)，βw_0 1.633e-5、βw_49 6.200e-2，c 1e-4 ↔ β 9.03e-4〔CRR:1444–1485〕；βw̄ = 4.428e-3 ≈ 44 × c 1e-4〔CRR:1455〕；DDPO 單一 inner epoch，ρ ≡ 1，ratio clip 不起作用〔FRS:407–431〕；NFT loss 與官方逐行一致〔CRR:2118〕。
- 已排程：無。剩餘：論文寫作時把推導整理成定理／假設／近似分層（純文書）。
- 不要重訓：是。

#### B2　Reference 與 policy 梯度的比例與 cosine
- **狀態：部分回答**｜證據類型：機制（梯度量測）｜標籤：DESCRIPTIVE；DDPO s42 B3 PENDING〔CRR:1444–1485〕
- 既有證據：B3：NFT c 1e-4 比例 ≤ 1.5e-4、每步改變 ≤ .28%；c = 1 比例 .7–1.5、改變 26–39%，自收斂到 .1–.2／5–9%；DDPO 比例 2.9e-2–6.7e-2、改變 0.4–4%〔CRR:1465–1470〕；X08 比例 .000418、cos −.809，而 B3 s42 r200 為 .015%、cos −.26（方法與 prompt 數不同）〔CRR:2128–2147 #2〕。
- 已排程：SD 有 `P2_B3_DDPO_s42_R04`（FAIL，gradient_linearity）與 `P2_B3FP32_DDPO_s42_R04`（PASS，12/20 23:39Z），報告仍標 PENDING。
- 剩餘最便宜路徑：①讀取 B3FP32 結果並與 X08 用同一 prompt 集重算 cos → ③若需要，對既有 checkpoint 做 GPU 梯度 bank（不訓練）。
- 不要重訓：是。

#### B3　梯度大小 vs AdamW 實際更新 vs 參數漂移（分開量測）
- **狀態：部分回答**｜證據類型：機制＋數學｜標籤：DESCRIPTIVE
- 既有證據：梯度範數：NFT 0.20–0.31 只在 s42 崩縮 run；s43／s44 0.025；c = 1 0.009–0.013；DDPO 0.0009–0.0017〔CRR:58–71〕；DDPO 梯度中位數 0.0014 = clip 值的 1/700〔CRR:1709〕；Adam 步長：雜訊步 RMS 0.229η，臨界 ρ ≈ .07〔CRR:1685〕；固定 bank 同單位 MSE：NFT .013–.032、DDPO .0029–.0034（R04 .020）〔CRR:1470〕；EMA/raw 位移比 0.207–0.238〔CRR:190〕；LoRA D 8.52 > 4.69 > 4.15 > 1.43 與傷害排序一致〔CRR:1923〕。
- 缺：同一表中逐方法的「梯度範數 → Adam 實際步長 → LoRA ΔW」三段量測。
- 已排程：無。
- 剩餘最便宜路徑：①由既有 checkpoint 序列算 ‖ΔW‖ 與 training_log 的 grad_norm、lr 對照（C4）→ ②M1 Adam 正規化有效步長推導〔NRP:69〕。
- 不要重訓：是。

#### B4　LR、KL 係數、c_ref、advantage 正規化、rollout 數、timestep 的影響
- **狀態：部分回答**｜證據類型：因果（受控訓練，多為單 seed 或 3 seed）｜標籤：混合
- 既有證據：
  - LR：Q4 LR 主效果 ΔFAD −5.56／−2.59／−1.37（三 seed CI 皆 < 0），交互 +10.810／+4.406／+2.915〔CRR:2109；1635–1639〕；matched LR 表〔CRR:1645–1653〕；DDPO lr 3e-4 PQ +0.18 [+0.04, +0.32]〔CRR:747〕。
  - c_ref 劑量：c 1e-4／.3／.6／1／3 → ΔM3 −0.55／+0.53／+0.31／+0.20／+0.05，ΔFAD +11.3／+1.44／+0.76／+0.46／+0.28〔CRR:152–165〕；「c 控制移動量，不控制方向」，各 c 的 centroid 都下降〔CRR:1489–1563〕。
  - KL（DDPO）：早期 β 越小 reward 與響度越高〔CRR:453–465〕；P1 不加 KL 4/4 變差〔CRR:418–437〕；Expr4 的 KL 強度 **未檢驗**（XM）。
  - Timestep：T14 DDPO 16 ts ΔM3 +0.064 [+0.017, +0.111]〔CRR:189〕；T43 +13.2；TS − ctrl +1.304 [−0.450, +3.520]〔CRR:1782〕→ 不支持。
  - Advantage 正規化／rollout：RSF 單因素表（pooled、lr3e4、cref1e3、ts39、p8bstd，s42）〔CRR:1923–1930〕；s43 全部 PASS 在叢集但本地無數值。
  - LoRA 容量：**未檢驗**〔CRR:182；2117〕。
- 已排程：`P2_XM_nft_c4428em6_s42/43/44`、`P2_XM_ddpo_b903em6_s42/43/44`（None）；`P2_RSF_pooled_s44`（ATTEMPT）、`P2_RSF_{lr3e4,cref1e3,ts39,p8bstd}_s44`（None）。
- 剩餘最便宜路徑：①同步 RSF s43 結果 → ④XM（已排程）。
- **不要重訓：LR 掃描、c_ref 劑量、timestep 分層、matched LR、Q4、600 輪長訓練。**

#### B5　DDPO 移動較少的原因
- **狀態：部分回答**｜證據類型：機制＋因果（LR 介入）｜標籤：「步長太小」否證；KL 維度未檢驗
- 既有證據：LR 4e-5–3e-4 不動，2e-3／6e-3 崩縮且 M3 −2.7，β = 0 崩縮，Adam 步長 RMS ≈ 0.229η 並不小〔CRR:2112〕；長訓練符合低 SNR 隨機漫步（DESCRIPTIVE）〔CRR:1678–1724〕；DDPO u640 M3 +0.680，reward 到第 480 次更新後才上升，CLAP −0.039、MuQ −0.069〔CRR:992–1011〕；OU τ_KL 31 輪，平台 .0019〔CRR:1687〕；B3 顯示 KL 主動往回拉，但同單位漂移只有 NFT 的 1/4–1/10〔FRS:407–431〕。
- 缺：SNR 沒有直接量測；Phase 21 gradbank 從未檢查。
- 已排程：XM ×6（None）；REG ×17（None，見 F10）。
- 剩餘最便宜路徑：①既有 gradbank／training_log 估 gradient SNR（C4、M4）→ ②OU／隨機漫步模型對照 → ④XM（已排程）。
- **不要重訓：是（LR、更新數已回答）。**

#### B6　NFT collapse 的數學／近似模型
- **狀態：部分回答**｜證據類型：數學＋描述性擬合｜標籤：DESCRIPTIVE／HYPOTHESIS
- 既有證據：梯度比 ≈ 6.4c√D；抑制倍數／鬆弛時間：c 1e-4 → 0.997、約 35,000 輪；c 1 → 0.022、4.5 輪〔CRR:1495〕；LoRA 雙線性加速約在第 128 輪〔CRR:1505〕；第 176–200 輪不穩定，單輪 ‖v − v_ref‖² 1.565〔CRR:1198〕；s42 drift MA20 .27–.48〔CRR:1754〕；T10（無 old-policy decay）ΔFAD +35.6、ΔM3 −2.69〔CRR:190〕。
- 缺：無法解釋為何 s42 崩縮、s43／s44 只是 hacking。
- 已排程：無。
- 剩餘最便宜路徑：②玩具 LoRA 雙線性＋偏差 reward 模擬（M2+M3）→ ①用三 seed log 驗證預測的崩縮輪數。
- 不要重訓：是。

#### B7　實作或數值錯誤是否造成退化
- **狀態：已回答**｜證據類型：機制（逐行稽核、parity）｜標籤：否證（有反向證據）
- 既有證據：NFT loss 與官方逐行一致、不是 logging bug、各項 parity 通過〔CRR:2118〕；`reference_deviation` 欄位跨方法不可比（DDPO 為 KL = κ·MSE、NFT 為 MSE，同單位只差 4–10 倍）〔FRS:407–431〕。
- 已排程：無。剩餘：無。**不要重訓：是。**

---

## P0-C　ACE-Step v1 與 1.5 的耐受性差異

#### C1　原版 NFT 在 v1 上是否較穩定（D100 與 TEST）
- **狀態：部分回答**｜證據類型：因果（受控訓練，相對自身 Base）｜標籤：dev 為 DESCRIPTIVE；TEST 待同步
- 既有證據：v1 NFT 在 D100 3/3 GQ PASS，centroid −937／−883／−1108 Hz〔CRR:102〕；v1 c = 1 2/3 PASS〔CRR:103〕；v1 DiD ΔFAD −12.1／−5.7／−3.6〔CRR:2110〕。V1C 預註冊 H1：TEST 上 3/3 GQ PASS〔V1CP:44〕，H2：c = 1 的 PASS 數〔V1CP:45〕。
- 已排程：`V1C_TEST_BASE`、`V1C_TEST_s42/43/44`、`V1C_TEST_STATS`、`FIGS_V1C` 皆 **PASS**（叢集已完成，本地文件沒有數值）。
- 剩餘最便宜路徑：①同步 V1C 結果並依 V1CP:90–92 的決策規則判定。
- **不要重訓：是。**

#### C2　兩個 backbone 的初始品質、reward、頻譜、latent、梯度差異
- **狀態：部分回答**｜證據類型：相關｜標籤：HYPOTHESIS（「起點較亮」）
- 既有證據：v1 centroid 比 1.5 高 +1139 Hz [795, 1488]〔FRS:363〕；「起點較亮」HYPOTHESIS〔CRR:1866〕；v1 Base 本身較差、v1 NFT 絕對 FAD 仍高於 1.5 Base〔CRR:2110〕。
- 缺：初始 reward 分布、latent 分布、梯度量級的對照。
- 已排程：無。
- 剩餘最便宜路徑：①C2 對 v1／1.5 Base／SFT Base 既有音檔算頻譜與 M3 分布 → ②M6 p0 在偏差區的質量模擬〔NRP:74〕→ ③對三個 Base 做 GPU 梯度 bank（不訓練）。
- 不要重訓：是。

#### C3　架構、文字編碼器、vocoder、shift 等混淆因素
- **狀態：未回答（無法隔離）**｜證據類型：—｜標籤：未檢驗／HYPOTHESIS
- 既有證據：13 項無法對齊〔CRR:1825–1838〕，DDPO 另加 2 項〔CRR:1840〕；結論標 DESCRIPTIVE〔CRR:1816–1874〕。
- 已排程：wave 28 的 SFT（與 1.5 Base 同架構、不同權重；F2:69–119 顯示 config 無差異，建模碼只差註解、`timesteps` 參數位置與一行 `cover_steps` 的位置）可部分隔離「初始分布」與「架構」。
- 剩餘最便宜路徑：只能用 SFT 這個「同架構、不同起點」的對照縮小範圍；其餘混淆因素維持 HYPOTHESIS。
- 不要重訓：不要為隔離單一混淆因素另開 factorial（成本過高，CRR:113–121）。

#### C4　v1 上的 DDPO
- **狀態：未回答（執行中）**｜證據類型：待定（受控訓練）｜標籤：PENDING
- 既有證據：無；`P2_V1D_smoke` PASS（12/22 07:07–07:09Z）。
- 已排程：`P2_V1D_ddpo_formal_s42`（ATTEMPT，slurm 2203）、`P2_V1D_ddpo_formal_s43/s44`（None）、`V1C_TEST_DDPO_s42/43/44`（None）、`V1C_STATS_DDPO`（None）、`FIGS_V1D`（None）。
- 剩餘：等待已排程項目。不要重訓：—。

#### C5　v1 上的 Mean ensemble reward（V1E）
- **狀態：未回答（執行中）**｜證據類型：待定（受控訓練）｜標籤：PENDING
- 既有證據：無。V1E 與 v1 NFT formal 只差 reward（M3 與 Audiobox CE＋PQ 的 z-mean），LR 1e-4、c_ref 1e-4、200 次更新、無 EMA〔W27 27b〕；H1：E vs F 同 seed 配對〔V1EP:28〕，H2：E vs V0 的 PASS 數〔V1EP:30〕。
- 已排程：`V1E_CAL`（ATTEMPT）、`V1E_smoke`、`V1E_nft_mean_s42/43/44`、`V1E_TEST_s42/43/44`、`V1E_TEST_STATS`、`FIGS_V1E`（None）。
- 剩餘：等待已排程項目。

#### C6　相對自身 Base 的改善 vs 絕對品質
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 既有證據：跨 backbone 的絕對值列為不可比〔CRR:1247–1257〕；v1 NFT 絕對 FAD 仍高於 1.5 Base〔CRR:2110〕。
- 已排程：無。
- 剩餘最便宜路徑：①用既有 test100 音檔，對同一 reference 集算 v1 Base／v1 NFT／1.5 Base 的絕對 FAD、CLAP、KL-PaSST（只計算，不生成）。
- 不要重訓：是。

#### C7　生成器初始分布（1.5 Base vs 1.5 SFT）與 RM 偏差的交互
- **狀態：未回答**｜證據類型：待定｜標籤：未檢驗
- 既有證據：Track A 骨幹的矛盾〔CRR:1259–1270 #4〕依 F2 解決：舊管線的 rollout 設定 `model_config: acestep-v15-sft`（F2:157–163），SFT model.safetensors sha256 d4dd3a93…（F2:10, 12；F1:73），Base sha 4177f600…（F2:21, 53；F1:94）→ **Track A = 1.5 SFT**（Track A 使用該 rollout 設定是前一輪閱讀時確認，本次未再核對 Track A 的 frozen_hashes）。因此 SFT 上的 NFT（Track A，M3 +0.613、0.728 低於 4 kHz〔CRR:954–984〕）與 1.5 Base 上的 NFT（Expr4，centroid 2167 → 632〔CRR:139–150〕）都出現低通，但設定不同，不是受控比較。
- 已排程：**wave 28（建置中、未部署、無 item id）**：SFT Base、DDPO、原版 NFT、R0、R1（、R2）×3；F1／F2 Mean。
- 剩餘最便宜路徑：①先用 Track A 既有音檔與 1.5 Base 音檔做 C2 頻譜對照 → ④wave 28。
- 不要重訓：Track A 不重跑。

---

## P1-A　多 reward model 是否真正抑制 reward hacking

#### D1　Phase 3（u50）R0／R1／R2 的結果
- **狀態：已回答**｜證據類型：因果（受控訓練，test100，3 seeds）｜標籤：可量測但可忽略〔CRR:58–71〕
- 既有證據：R0 EMA u50 s42 test GQ PASS，KL-PaSST −0.008 [−0.015, −0.001]〔CRR:105〕，z_AB +0.009 [+0.001, +0.018]、FAD 0.00 [−0.04, +0.04]、ΔM3 只有 +0.005〔FRS:407–431〕；raw u50 centroid −32／−12.3／−10.6〔CRR:1987–2065〕；EMA 殘留 0.605、移動預算 1/10〔CRR:2004–2005〕；test 表〔FRS:52–79〕。
- 已排程：P3／P3X 全部 PASS。剩餘：無。**不要重訓：是。**

#### D2　P3E（u100／u200）的 ensemble 是否抑制 hacking
- **狀態：部分回答（正式 test 未出）**｜證據類型：目前為相關（VAL20 單 seed＋3 seed 訓練 RM 曲線）｜標籤：PRELIMINARY
- 既有證據：P3E VAL20 s42：R0 raw u100 ΔM3 +0.121 [+0.050, +0.203]、R1 +0.098 [+0.041, +0.166]、R2 +0.086 [+0.038, +0.142]；EMA u100 ≈ 0；R3 到 u50 ≈ 0；ΔKL 上界 +0.16 到 +0.29〔CRR:226–268〕；centroid R0 −80.1159 [−109.4038, −54.0719]、R1 −56.7580 [−79.2800, −37.5029]、R2 −41.8467 [−62.4959, −24.0609]（CI 重疊）〔CSV:418, 422, 426〕；S5 gate 9/9 arm×seed raw val M3 上升，drift_growth_75_100 0.142–0.455〔F1:265–432〕；P3E 預測 EMA 殘留 u100 .366、u200 .134〔CRR:2063〕。
- 混淆：E[A²] = ρ_w，R0／R1／R2 的有效 advantage 尺度不同〔CRR:2002〕；R2 的含意〔CRR:2003〕。
- 已排程：`P3E_R1_s44_S5`、`P3E_R2_s42/43/44_S5`、`P3E_R3_s42/43/44_S5`（None）；`P3E_CK_R1_s43_S5`（ATTEMPT）；`P3E_CK_R1_s44_S5`、`P3E_CK_R2_*_S5`、`P3E_CK_R3_*_S5`（None）；`P3E_TEST_R0–R3_s42–s44`（12 項，None）；`P3E_TEST_STATS_s42/43/44`（None）；`P3E_MATCHED`（None）；`P3EL_R2_s42_u200`（None）；`FIGS_P3E`（None）。另：`P3E_TEST50_R3_s42/43/44`、`P3E_TEST50_STATS_s42/43/44` 已 PASS（本地未見數值）。
- 剩餘：等待已排程項目；在 test 解封前不得改頭條（R1 EMA u200，RCP）。
- 不要重訓：是（不加 seed）。

#### D3　RM 之間的相關、共同偏差與互補性
- **狀態：部分回答**｜證據類型：相關｜標籤：DESCRIPTIVE
- 既有證據：見 A8（0.29／0.55／0.56、Spearman −0.06／−0.13／−0.08、PQ 0.54、CE 0.66）；Audiobox 不完全互補（相關 0.55）〔CRR:2124〕。
- 已排程：無。
- 剩餘最便宜路徑：①在既有 P3E／D100 音檔上算逐首 RM 殘差相關 → ②M5 Monte Carlo：給定 ρ 的 mean／min 失效條件〔NRP:73〕。
- 不要重訓：是。

#### D4　多個 RM 是否仍可能同時被同一低通策略欺騙
- **狀態：部分回答**｜證據類型：離線介入（純 LPF）＋相關（訓練）｜標籤：DESCRIPTIVE
- 既有證據：純 LPF：Audiobox 給負分（AB z −0.517／−0.698），M3 給正分（+0.131）〔CRR:1385–1440〕→ 單純低通騙不過 Audiobox；但離線時 R1／R2 對 M3 hacking 候選仍給 +0.99／+1.11（R2 +0.69／+1.00）〔CRR:2116〕；訓練中 R1／R2 的 centroid 仍下降 −57／−42 Hz（R0 −80）〔CRR:139–150〕，CI 重疊（D2）。
- 已排程：P3E test（D2）、V1E（C5）。
- 剩餘最便宜路徑：①C3 的失真音檔同時用 R1／R2 aggregation 評分，找「同時提高 M3 與 AB」的失真組合 → ②M5。
- 不要重訓：是。

#### D5　RM 之間的梯度衝突
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 既有證據：無直接量測。
- 已排程：無。
- 剩餘最便宜路徑：②M5 模擬 → ③對既有 P3E checkpoint 分別取 M3 與 AB reward 的 policy 梯度，算 cos（GPU 推論，不訓練）。
- 不要重訓：是。

#### D6　Reward 與品質的 Pareto frontier
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗（資料已存在）
- 既有證據：52 個衍生臂的 ΔM3／ΔFAD／ΔCLAP 表〔FRS:210–276〕；AR 相對固定 c = 1 只是沿同一取捨曲線移動〔CRR:2113〕。
- 已排程：無。
- 剩餘最便宜路徑：①純 CPU：用 CSV 畫 ΔM3（或 Δz_AB）對 ΔFAD／ΔCLAP 的 frontier，標出 DDPO、NFT c 劑量、AR、P3、P3E。
- 不要重訓：是。

#### D7　新的 aggregation 或限制式方法（mean − k·std、最差情況、Lagrangian）
- **狀態：未回答（僅候選）**｜證據類型：—｜標籤：未檢驗
- 既有證據：E2（mean − k·std）候選〔NRP:82〕；但 Study 5：MC-dropout 變異只有分數變異的 0.017 倍，不確定性懲罰無效或有害〔CRR:1054–1066〕（不同的 std 來源，需先說明為何 ensemble std 不同）。
- 已排程：無。
- 剩餘最便宜路徑：②M5／M7 推導與模擬 → 待 P3E test 結果後才考慮 ④單 seed pilot。
- 不要重訓：—。

#### D8　Mean ensemble 跨 generator／配方的表現
- **狀態：未回答**｜證據類型：待定｜標籤：PENDING
- 已排程：V1E（C5）；**wave 28 F1／F2（1.5 Base 與 SFT 的 Mean，原版 NFT 配方，未部署）**；wave 28 F3／F4（v1 R0／R1，P3E 配方，未部署）。
- 剩餘：等待；砍除順序依 NRP:47–48。

---

## P1-B　EMA 與訓練動態

#### E1　EMA 的時間響應、有效記憶長度、初始權重殘留
- **狀態：已回答**｜證據類型：數學（閉式）｜標籤：定理
- 既有證據：EMA 0.99 殘留 u50 0.605〔CRR:2004〕；預測 u100 .366、u200 .134〔CRR:2063〕；移動預算 1/10〔CRR:2005〕。
- 已排程：無。剩餘：無。不要重訓：是。

#### E2　Raw 與 EMA checkpoint 的 reward、獨立指標、頻譜
- **狀態：部分回答**｜證據類型：相關（同 run 內對照）｜標籤：DESCRIPTIVE
- 既有證據：EMA/raw 位移比 0.207–0.238〔CRR:190〕；P3E VAL20 EMA u100 ΔM3 ≈ 0、raw +0.121〔CRR:226–268〕；P3 test EMA／raw 表〔FRS:52–79〕；raw drift 從 30 到 50 次更新成長 38.5–75.2%〔CRR:2039〕。
- 已排程：P3E test（EMA 為預註冊主結果，raw 為次要）。
- 剩餘：等待 P3E test；**不得事後以 raw 取代 EMA 主結果**。
- 不要重訓：是。

#### E3　EMA 是過度保守，還是只是延遲
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 既有證據：無直接檢驗（只有 E1 的閉式預測）。
- 已排程：無。
- 剩餘最便宜路徑：①純 CPU：在參數空間找 lag k 使 ‖θ_EMA(t) − θ_raw(t − k)‖ 最小，並與閉式期望 lag 比較 → ③若 lag 吻合，用既有 VAL 評分比較 EMA(t) 與 raw(t − k)（GPU 推論）。
- 不要重訓：是。

#### E4　NFT 中 old-policy EMA 的角色（是否為錨）
- **狀態：矛盾**｜證據類型：因果（T10 消融）vs 數學預測｜標籤：DESCRIPTIVE
- 既有證據：T10 無 old-policy decay ΔFAD +35.6、ΔM3 −2.69（abs FAD 42.33）〔CRR:190〕；MATH P2.7 預測 T10「與正式相同」，「EMA old 不是錨」的論述未更新〔CRR:2097；2128–2147 #5〕。
- 已排程：無。
- 剩餘最便宜路徑：②修正 MATH 的 old-policy 模型 → ①用 T10 log 驗證。
- 不要重訓：是（T10 不重跑）。

#### E5　EMA decay、warm-up、更新次數的交互
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 已排程：無；Rubric `RUB_ema09_s42/43/44` 已 PASS（EMA 0.9 單因素，本地無數值）。
- 剩餘最便宜路徑：②閉式／模擬 → ①同步 RUB_ema09 結果。
- 不要重訓：是。

---

## P1-C　改良正則化與限制式最佳化

#### F1　Adaptive reference regularization（AR、AR2）
- **狀態：已回答**｜證據類型：因果（受控訓練）｜標籤：不支持（CRR:58–71 改標）；FAILED
- 既有證據：pi／dual／prop × 3 seeds 都沒有 PASS，c 振盪到 max/min 1e3〔CRR:2113〕；δ 只有雜訊底的 4 倍〔CRR:1567–1616〕；控制器振盪〔CRR:1594〕；Study 6 AR 控制器振盪〔CRR:1054–1066〕；AR2：pirl dM3 +0.076（NONINF）、piemadb +0.555（FAIL）、ctl_c3 dM3 +0.059 [+0.034, +0.086]、dFAD +0.174 [+0.004, +0.360]（NONINF）〔CSV:319–321〕。
- 已排程：`P2X_AR2_ctl_pi_d12_s42`、`ctl_dual_d12_s42`、`ctl_prop_d12_s42` 已 PASS（本地 CSV 仍標 PENDING）；`rep_gate_pirl`／`rep_gate_piemadb` FAIL（scientific_gate_not_qualified）；`P2X_AR2_pirl_d12_s43/44`、`piemadb_d12_s43/44`（None，gate 未通過）。
- 剩餘：①同步 ctl 結果作為補充。
- **不要重訓：是。**

#### F2　Gradient norm balancing
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 既有證據：無直接實驗；相關：c 1e-4 的 reference／policy 比 ≤ 1.5e-4〔CRR:1465〕，c_ref 劑量與 AR 都是「調整比例」的近似形式。
- 剩餘最便宜路徑：②以 B3 log 推導「比例目標 ↔ 等效 c」並模擬 → 若與固定 c 等價，就不需要 GPU。
- 不要重訓：—。

#### F3　Trust-region optimization
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗（Expr4 內）
- 既有證據：Expr4 內無實驗；早期 P2 的時間信任域屬另一設定，不可直接套用。
- 剩餘最便宜路徑：②M7 推導（KL 球約束下的步長）→ 與已有 c／LR 劑量曲線比對，判斷是否只是同一取捨曲線上的另一點。

#### F4　Lagrangian／primal-dual 限制式最佳化
- **狀態：部分回答**｜證據類型：因果（受控訓練）｜標籤：drift 約束形式不支持
- 既有證據：AR dual（drift 目標 d12）×3 seeds 沒有 PASS〔CRR:2113〕；AR2 ctl_dual 已 PASS（本地無數值）。頻譜或 FAD 代理的約束 **未檢驗**。
- 剩餘最便宜路徑：②M7 頻譜約束的 Lagrangian 推導 → ④E1 單 seed pilot（核心實驗完成後）。

#### F5　Gradient projection
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 既有證據：reference 與 policy 梯度 cos 為負（X08 −.809、B3 −.26）〔CRR:2128–2147 #2〕，投影方法有前提。
- 剩餘最便宜路徑：②在 B3 梯度 bank 上離線模擬投影後的步長與方向 → ③再決定是否訓練。

#### F6　Reward 改善與品質保持的取捨（multi-objective）
- **狀態：部分回答**｜證據類型：因果（劑量）＋描述｜標籤：DESCRIPTIVE
- 既有證據：c_ref 劑量曲線（B4）；「只增加 c 就能 PASS」不支持，正式 test B3 ΔM3 +0.2070、ΔFAD +0.462 [+0.137, +0.727] FAIL〔CRR:1489–1563〕；DDPO 4 個 PASS 臂〔CRR:104〕；AR 沿同一曲線〔CRR:2113〕。
- 剩餘最便宜路徑：見 D6（CPU frontier）。
- **不要重訓：是。**

#### F7　Robust reward（不確定性懲罰、頻譜修正、RM 重訓）
- **狀態：部分回答**｜證據類型：因果（離線 gate）｜標籤：不支持（已測形式）
- 既有證據：Study 5 不確定性懲罰無效或有害〔CRR:1054–1066〕；RC O2 在正式 NFT u200 未通過，Δr′ −.189 [−.508, +.116]，LPF 交互只從 +.304 降到 +.277〔CRR:1801〕（報告寫否證，依 CRR:71 應為不支持）。E4（用 LPF 負例重訓 M3 頭）未檢驗〔NRP:84〕。
- 剩餘最便宜路徑：①E4 只需凍結編碼器特徵＋小 MLP，可在 CPU 訓練並用 C3 的失真音檔驗證離線 gate → ④通過後才做訓練 pilot。
- 不要重訓：RC 不重跑。

#### F8　資料正則（真實音訊 flow-matching loss）
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 剩餘最便宜路徑：②M7 推導 → CPU unit／synthetic test → ④E3 單 seed pilot（核心完成後）〔NRP:83〕。

#### F9　隊友 Rubric 配方移植（近似、RSF、RSL、完整移植、LoRA 容量）
- **狀態：部分回答**｜證據類型：因果（單因素訓練）｜標籤：近似版否證；完整移植 PENDING
- 既有證據：近似臂 COLLAPSE（M3 −3.36、FAD +13.5），LOO 四臂全部 DEGRADED〔CRR:2115〕；單加 LR 3e-4 FAD +19.3，傷害排序與 LoRA D 8.52 > 4.69 > 4.15 > 1.43 一致〔CRR:1923–1930〕。
- 已排程：`P2X_RUB_r32a64g_s42/43/44`、`P2X_RUB_k40s3_s42/43/44`、`P2X_RUB_ema09_s42/43/44` **全部 PASS**（12/21 19:20Z–12/22 07:21Z，本地無數值）；`P2X_RUB_base4030_ws2` FAIL（error）→ k40s3 缺同網格 Base；`P2X_RUB_base4030_5090`、`RUB_smoke_full`、`RUB_full_pilot25_s42`、`RUB_full_gate`（None）；RSF s43 全部 PASS、`P2_RSF_base_s44` PASS、`P2_RSF_pooled_s44` ATTEMPT、其餘 s44（None）；`P2_RSL_*` ×9（None）。
- 剩餘：①同步已完成的 RUB／RSF 結果（LoRA 容量問題 B4 也在這裡）。
- **不要重訓：近似臂不重跑。**

#### F10　正則化形狀（KL vs MSE vs 加權 MSE，REG）
- **狀態：未回答（已排程）**｜證據類型：待定（受控訓練）｜標籤：PENDING〔CRR:1963–1983〕
- 已排程：`P2X_REG_smoke`、`REG_ddpo_{kl,mse,wmse}_s42`、`REG_nft_{mse,wmse}_s42`、`REG_ckpt_diag`、`REG_rep_gate_{ddpo,nft}`、s43／s44 複驗（共 17 項，None）。
- 剩餘：等待。

---

## P2　Reward hacking 預警與預測

#### G1　候選特徵在既有 log 中是否可得、是否與退化同期相關
- **狀態：部分回答**｜證據類型：相關｜標籤：DESCRIPTIVE
- 既有證據：NFT grad norm 0.008 → 0.140（max 3.92），DDPO 0.0008 → 0.0014〔CRR:1195〕；第 176–200 輪 ‖v − v_ref‖² 1.565〔CRR:1198〕；val centroid 1645 → 581、HF ratio .0072 → .0001〔CRR:1177–1210〕；s42 drift MA20 .27–.48、固定 bank MSE 對應 ΔFAD +11／4.6／2.7〔CRR:1754〕；P3E drift_growth_75_100 0.142–0.455〔F1:265–432〕。限制：監控校準缺陷〔CRR:1042–1047〕；`reference_deviation` 不可跨方法比較〔FRS:407–431〕。
- 剩餘最便宜路徑：①C4 重建全部 run 的曲線。

#### G2　能否在明顯 collapse 前預測（lead time）
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 剩餘最便宜路徑：①純 CPU：以既有 training_log 的早期窗口（例如前 50／100 輪）特徵預測最終 ΔFAD／GQ 類別，留一 run 或跨 seed 驗證。

#### G3　Reward 與獨立指標的 divergence
- **狀態：部分回答**｜證據類型：相關｜標籤：DESCRIPTIVE
- 既有證據：val M3 NFT −0.922 → −0.127（u150）→ −0.245，DDPO 平〔CRR:1186〕；DDPO u640 M3 +0.680 但 CLAP −0.039、MuQ −0.069〔CRR:992–1011〕；BoN M3 上升時 CLAP 不變〔CRR:1419〕。
- 剩餘最便宜路徑：①把有中間 checkpoint 評估的 run 整理成 reward 與 CLAP／FAD 的雙曲線 → ③缺評估的中間 checkpoint 才做 GPU 推論（E5 的前置）。

#### G4　跨 run／跨 seed 的驗證
- **狀態：未回答**｜證據類型：—｜標籤：未檢驗
- 剩餘最便宜路徑：①規則在 Phase 2 run 上建立、在 P3E／v1／wave 28 run 上驗證（資料不重疊）；預先寫好切分。

---

## 跨題　真人偏好與自動指標

#### H1　真人偏好是否與自動指標一致
- **狀態：未回答**｜證據類型：—｜標籤：PRELIMINARY（樣本不足）
- 既有證據：只有一位聽者；pair1 S1 p = 1.000；可能解盲：NFT 尾段在 7/12、Rubric 在 10/12 題可聽出；R1 ≈ Base〔CRR:2150–2248〕。
- 已排程：`P3EL_R1_s42_u200`、`P3EL_R0_s42_u200` PASS；`P3EL_R2_s42_u200`（None）。
- 剩餘：需要更多聽者（不是 GPU 問題）；試聽音檔已大致備妥。

---

## 假說狀態表

狀態：已證實／部分支持／不支持（無效果）／否證（有反向證據）／未檢驗／撤回。

| # | 假說 | 狀態 | 關鍵證據 | 來源 |
|---|---|---|---|---|
| 1 | M3 有低通偏好 | 已證實 | X05 +.304 [.217, .397]；S5 4 kHz +0.25 | CRR:1408, 869 |
| 2 | NFT 的 reward 上升來自利用低通 | 部分支持（相關） | centroid 100/100 下降；相關 −0.45／−0.54／−0.44；s42 退化時 M3 也降 | CRR:1414–1417, 2111 |
| 3 | NFT 退化是因為 c_ref 太小（劑量因子） | 部分支持 | c = 1 把 ΔFAD 降到 +0.46／+0.29／−0.22，但仍 FAIL／FAIL／NONINF | CRR:2108 |
| 4 | NFT 退化是因為 LR 太大（劑量，與 c 互換） | 部分支持 | Q4 LR 主效果 ΔFAD −5.56／−2.59／−1.37 | CRR:2109 |
| 5 | 只增加 c_ref 就能讓 1.5 + NFT 得到 GQ PASS | 不支持 | 正式 test B3 ΔFAD +0.462 [+0.137, +0.727] FAIL | CRR:1489–1563；FRS:407–431 |
| 6 | Backbone（v1 vs 1.5）是退化主因 | 未檢驗（13 項混淆） | v1 3/3 PASS 但只相對自身 Base | CRR:2110, 1825–1838 |
| 7 | v1 較耐受是因為起點較亮 | 未檢驗（HYPOTHESIS） | v1 centroid +1139 Hz [795, 1488] | CRR:1866；FRS:363 |
| 8 | DDPO 不動是因為步長／LR 太小 | 否證 | 更大 LR 崩縮且 M3 −2.7；Adam 步長 0.229η 不小 | CRR:2112 |
| 9 | DDPO 不動是因為 KL（β .04）太強 | 未檢驗 | XM 排程中 | FRS:407–431 |
| 10 | DDPO 穩定是因為 KL 設計良好 | 部分支持（需修正） | KL 主動拉回，但同單位漂移只有 NFT 的 1/4–1/10；clip 不起作用 | FRS:407–431 |
| 11 | DDPO 長訓練是低 SNR 隨機漫步 | 部分支持（DESCRIPTIVE，SNR 未直接量） | 擬合結果 | CRR:1678–1724 |
| 12 | Adaptive reference 有幫助 | 不支持 | AR／AR2 無 PASS；控制器振盪 | CRR:2113, 58–71；CSV:319–321 |
| 13 | Timestep 分層或更多 timestep 減輕退化 | 不支持 | TS − ctrl +1.304 [−0.450, +3.520] | CRR:2114, 58–71 |
| 14 | 梯度雜訊是主因 | 不支持（部分） | 更多 timestep 或更大 G 沒有改善 | CRR:2120 |
| 15 | Rubric 近似配方能修好退化 | 否證（近似版） | 近似臂 COLLAPSE（M3 −3.36、FAD +13.5），比正式更差 | CRR:2115 |
| 16 | Rubric 完整移植能修好退化 | 未檢驗 | RUB full 未執行；容量臂已跑但本地無數值 | SD |
| 17 | LoRA 容量是瓶頸 | 未檢驗 | r32a64g 已 PASS，本地無數值 | CRR:2117；SD |
| 18 | Ensemble（R1／R2）能抵抗 hacking | 未檢驗（偏否） | 離線 R1／R2 對 hacking 候選仍 +0.99／+1.11；P3E test 未出 | CRR:2116 |
| 19 | 多個 RM 會同時被純低通欺騙 | 否證（就 Audiobox 對純 LPF 而言） | LPF 使 AB z −0.517／−0.698（反向） | CRR:1385–1440 |
| 20 | Phase 3 near-null 是預算不足（D-STEP） | 未檢驗（偏 D-STEP） | raw drift 30 → 50 成長 38–75%；cos 條件未查到 | CRR:2123 |
| 21 | Phase 3 u50 能產生有意義改善 | 不支持（可量測但可忽略） | R0 EMA u50 PASS 但 ΔM3 +0.005 | CRR:58–71；FRS:407–431 |
| 22 | 實作或數值錯誤造成退化 | 否證 | 逐行一致、parity 通過 | CRR:2118 |
| 23 | 訓練隨機性是唯一原因 | 否證（「唯一」）；作為幅度來源部分支持 | 每次重跑都退化；FAD 差可達 4.4 | CRR:2119 |
| 24 | GPU 型號造成結果差異 | 部分支持（推論層小但 CI 不含 0；訓練層無法排除） | DDPO FAD DiD +0.101 [+0.010, +0.187]；NFT FAD DiD +0.928 [+0.324, +1.537] | CRR:58–71；FRS:407–431 |
| 25 | RC 頻譜修正能擋 hacking | 不支持 | O2 未過；+.304 → +.277 | CRR:1801, 2121 |
| 26 | 拉長到 600 輪能不傷品質提高 reward | 不支持 | 6 臂中 5 FAIL、1 NONINF | FRS:407–431 |
| 27 | 對齊名目 LR 後 DDPO 與 NFT 行為相近 | 否證（s42） | LR 1e-4 時 DDPO − NFT ΔFAD −11.3 | FRS:407–431 |
| 28 | `reference_deviation` 可跨方法比較 | 否證（量測更正） | 同單位只差 4–10 倍 | FRS:407–431 |
| 29 | M3 依文字描述給分 | 不支持 | +0.009 [−0.146, 0.171] | CRR:867 |
| 30 | M3 適合作唯一 reward | 未檢驗（偏否） | 低通偏好、gate NOT_ACCEPTED | CRR:2124 |
| 31 | 不確定性（MC-dropout）懲罰能抑制 hacking | 不支持 | 變異只有分數變異的 0.017 倍 | CRR:1054–1066 |
| 32 | NFT 的 old-policy EMA 不是錨（MATH） | 未定（與 T10 矛盾） | T10 ΔFAD +35.6、ΔM3 −2.69 | CRR:190, 2097 |
| 33 | EMA 只是延遲反映，而非過度保守 | 未檢驗 | — | — |
| 34 | （早期）DDPO 不加 KL 也能穩定提升 | 否證 | 4/4 不加 KL 變差 | CRR:418–437 |
| 35 | （早期）時間信用 A6 優於 A3 | 不支持 | A6 − A3 +0.0363，Holm .156 | CRR:633 |
| 36 | （早期）DDPO 在 Temporal NFT 下不動 | 撤回 | lr bug；修正後 PQ +0.18 [+0.04, +0.32] | CRR:747；FRS:407–431 |

---

## 文件中的矛盾與缺口

1. **標籤違反 CRR:71 規則：** CRR §15 對 #6 AR、#7 timestep、#13 梯度雜訊、#14 RC 寫「已否證」〔CRR:2113, 2114, 2120, 2121〕，FRS Q6 對 RC 也寫否證；這些都是無效果，應為**不支持**。#8 Rubric 只有「近似版」可算否證。
2. **GPU 型號：** CRR §15 #15 寫「已否證（評估）」〔CRR:2122〕，但 §0.4 更正 DDPO 推論 FAD DiD +0.101 [+0.010, +0.187]（CI 不含 0）、DDPO R04／R02 M3 DiD −0.249 [−0.357, −0.150]、NFT FAD DiD +0.928 [+0.324, +1.537]〔CRR:58–71〕。
3. **P3 u50：** CRR §15 #9 寫「三臂都 near-null」〔CRR:2116〕，§0.4 已改為「可量測但可忽略」。
4. **Rubric 完整移植與 LoRA 容量：** CRR §15 #8／#10 與 §16 #12 寫 NOT_STARTED，但 SD 顯示 r32a64g／k40s3／ema09 × 3 seeds 全部 PASS（報告快照 12/21 16:51Z 之後才跑完）；`RUB_base4030_ws2` FAIL，k40s3 缺同網格 Base。
5. **AR2 ctl：** CSV 標 ctl_pi／dual／prop 為 PENDING，SD 為 PASS（12/21 16:47–19:02Z）；CRR §15 #6「AR2 PI control 未完成」已過時。AR2 兩個 rep gate FAIL。
6. **V1C test：** SD 顯示 5 個 V1C test item 與 FIGS_V1C PASS，本地文件沒有任何 V1C 數值，H1〔V1CP:44〕在本地無法判定。
7. **DDPO s42 B3：** CRR 標 PENDING，SD 有 B3 FAIL（gradient_linearity）與 B3FP32 PASS（12/20 23:39Z），需確認 FP32 結果是否已併入「DDPO 比例 2.9e-2–6.7e-2」。
8. **RSF s43／s44：** CRR §16 #12 列為 PENDING，SD 顯示 s43 全部 PASS、s44 base PASS；RSF 單 seed 結論（LR 3e-4 FAD +19.3）可用 s43 複核。
9. **Track A 骨幹：** CRR:1259–1270 #4 列為未查到；F2 的 rollout 設定（`model_config: acestep-v15-sft`，F2:157–163）與 sha（SFT d4dd3a93…、Base 4177f600…）顯示 Track A = 1.5 SFT（Track A 的 frozen_hashes 本次未再核對）。報告中把 Track A 與 Expr4（1.5 Base）並列的段落需標明生成器不同。
10. **X05 數值版本：** +.2598 [+.1846, +.3354]、+.321 [.175, .459]、+.304 [.217, .397]、+.304 [.216, .398]〔CRR:2128–2147 #1〕。
11. **X08 vs B3：** .042%／cos −.809 vs .015%／cos −.26，方法與 prompt 數不同〔CRR:2128–2147 #2〕。
12. **T10 vs MATH P2.7：** 預測與結果矛盾，MATH 未更新（E4）〔CRR:2097；2128–2147 #5〕。
13. **DDPO 低 SNR 解釋沒有直接量測；** Phase 21 gradbank 從未檢查（B5）。
14. **R0／R1／R2 比較的識別問題：** E[A²] = ρ_w 使有效 advantage 尺度不同〔CRR:2002〕，R1／R2 的 centroid 降幅較小可能只是有效步長較小；三者 centroid CI 重疊〔CSV:418, 422, 426〕；cos 條件未查到〔CRR:2128–2147 #9〕。
15. **P3E S5 gate 的 9/9 上升只是訓練 RM（M3／ensemble）在 VAL 上的值**〔F1:265–432〕，不是獨立證據。
16. **真人評估：** 只有一位聽者；可能解盲（NFT 尾段 7/12、Rubric 10/12）〔CRR:2150–2248〕。
17. **P4 的 test100 沒有 M3／Audiobox 欄位**，無法在正式集上看 reward 層。
18. **監控校準缺陷**〔CRR:1042–1047〕，影響 P2 預警特徵的可用性。
19. **Phase 3 B2 的 test 數字與 P1A 完全相同**，推測重用輸出，未查證〔CRR:2128–2147 #10〕。
20. **E2（mean − k·std）與 Study 5 的負面結果有張力**〔NRP:82；CRR:1054–1066〕，需先說明 ensemble std 與 MC-dropout std 的差異。
21. **Wave 28 未部署、沒有 item id**；GPU-h 與里程碑只有 NRP:22–40 的估計。
22. **P3E S5 尚未完成：** R1 s44、R2 ×3、R3 ×3 的 S5 為 None，P3E test 的 12 項要等它們完成。
23. **所有 CI 不含訓練 seed 變異**；同設定在 5090 重跑 FAD 可差 4.4〔CRR:58–71〕。單 seed 的「PASS」不可當作複驗。

---

## 統計

- 子問題 51 個：**已回答 8**（A1、A5、A9、B1、B7、D1、E1、F1）；**部分回答 22**；**未回答 20**；**矛盾 1**（E4）。
- 叢集已完成、本地尚未讀取的結果（零成本、優先同步）：V1C test ×5、RUB 容量 ×9、AR2 ctl ×3、RSF s43 ×6＋s44 base、B3FP32 DDPO s42、P3E TEST50 R3。
