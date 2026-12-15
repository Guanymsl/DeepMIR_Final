# BA-TNFT / R0-body factorial:預先登記(REAL GPU 實驗;寫於部署前、任何 R0-body 資料存在之前)

- 寫於 2026-12-14 16:10(台灣時間)。controller phase 8 部署前。
- 授權:使用者 2026-12-14 追加 fairness 480 GPU-min(1650 → 2130);新方法若通過本文件 §5 的驗收，可再用 300 GPU-min 做確認性配對。
- launcher:`reviewed/fairness_r0body_factorial_v1`(作者 Claude,由獨立 Claude agent 審查;不是 Codex)。

## 1. 問題
- 已知(REAL,兩個 seed 的 benchmark):A6 的 RM 增益幾乎全部在最後 6 秒，同時 Audiobox PQ / CE / CU、MuQ 文字對齊、跨 prompt 多樣性下降;A3 與時間置換 placebo 沒有這些現象。
- 要回答：把尾段獎勵換成主體平均(R0-body)之後,
  1. A6 的品質與多樣性損失是否消失;
  2. A6 相對 A3 的優勢是否還在(局部 credit 本身有沒有價值);
  3. R0-body 對 A3 是否無害。
- 這是 2 × 2(獎勵 {原始, R0-body} × credit {A3, A6})加上 A1(DDPO)對照。

## 2. 設計(重用既有 checkpoint,只補缺的格)
| seed | 卡 | 原始 RM(重用，已存在) | R0-body(新訓練) | 面板 |
|---|---|---|---|---|
| 42 | RTX 5090 | A3 = weekend_budget2560_A3_s42_lane0,A6 = monday_budget2560_A6_s42_lane0 | R0A3、R0A6 | 同一 job 內 A3 / A6 / R0A3 / R0A6 四臂同時生成 |
| 46 | RTX 5070 Ti | A3 = monday_budget2560_A3_s46_lane1,A6 = monday_budget2560_A6_s46_lane1 | R0A6 | 同一 job 內 A3 / A6 / R0A6 三臂 |

- 協議:2560 樣本(640 次更新),lr 1e-5,standard_nft.json,同 seed、同卡型、同訓練 snapshot(89da0524e3a9;A3 s42 對照是 85fe719 訓練的，credit.py 相同,train.py 不同版本，列為限制)。
- 原始 2560 run 是從 640 樣本的 run 接續訓練(fork)而來;新 run 從頭訓練 640 次更新。這是協議上的差異，列為限制。
- R0-body(`r0_body_v1`):credit 計算前，每個樣本第 24–29 秒的獎勵換成它自己第 0–23 秒的平均。RM 本身不改，原始每秒獎勵照樣記錄。
- A1 對照:s42 既有的 A1(DDPO lr 3e-4,2560)面板音訊用的是同一組 24 個 prompt 與同一組生成種子，但在另一個 job 生成，所以 A1 的比較是描述性的。
- 面板:24 個 development prompt,一首 / prompt;評估程式與既有所有配對面板相同(rubric_p0,snapshot c015f9d)。

## 3. 指標(全部在同一面板上計算;標準 metric 定義不改)
- **主要:** Audiobox PQ。
- **次要:**
  - CE、CU、PC;
  - MuQ-MuLan 文字相似度(若面板 manifest 有 caption);
  - CLAP(rubric_p0 的 CLAP_center10s);
  - 跨 prompt MuQ 多樣性(一首 / prompt;prompt bootstrap CI + 置換 p,B = 2000);
  - 原始 RM 的 R(全長)、RM 主體(0–24 s)、RM 尾段(24–30 s);
  - 尾段靜音秒數。
- **統計:**
  - 配對差用 prompt bootstrap(10000 次,95% 百分位 CI);
  - 多樣性用 prompt 內標籤置換;
  - 每個 seed 分開報告，不合併成一個 p 值。
- 程式:`fairness_panel/code/panel_quality.py`(既有，加上新面板 manifest)。

## 4. 預先寫下的預測
- **F1(依構造，不算證據):** R0A6 − A6 的 RM 尾段 < 0(兩個 seed)。
- **F2(主要):** PQ(R0A6) − PQ(A6) > 0。s42 的 CI 不含 0,s46 方向相同。
- **F3:** 多樣性(R0A6) − 多樣性(A6) > 0,兩個 seed 方向相同。
- **F4(主體訊號保留):** RM 主體(R0A6) − RM 主體(A6) ≥ −0.10(點估計，兩個 seed)。
- **F5(局部 credit 的剩餘價值，描述性):**
  - 在 R0-body 下,R0A6 − R0A3 的 RM 主體 > 0;
  - PQ 差在 ±0.15 內。
  - 若 RM 主體差 ≤ 0,表示 A6 的優勢主要來自尾段，局部 credit 在這個 RM 上沒有額外價值。
- **F6:** R0A3 − A3 的 PQ ≥ −0.10(R0-body 對 A3 不傷品質)。
- **F7(A1 對照，描述性):** R0A6 與 A1 的 PQ 差;沒有預測方向。

## 5. 驗收規則(決定是否動用確認性 300 GPU-min)
**R0-body 通過**,若以下全部成立:
1. 兩個新 job 都通過 controller 的穩定性驗收(20-update 視窗 reference deviation ≤ 0.05;完整 checkpoint;24 對面板)。
2. PQ(R0A6) − PQ(A6) 在兩個 seed 都 > 0,且至少一個 seed 的 CI 不含 0。
3. PQ(R0A6) − PQ(A3) ≥ −0.10(兩個 seed 的點估計)。
4. 多樣性(R0A6) − 多樣性(A3) ≥ −0.05(兩個 seed 的點估計)。

**後續:**
- 通過:用確認性 300 GPU-min 在其他已有原始對照的 seed 上重複 R0A6(與 R0A3)。確認性設計會另外預先登記。
- 不通過：完整保留負面結果，不加 seed,重新選方向(依使用者指示)。
- 只有 2 成立、3 或 4 不成立:記為「R0-body 部分修復」,不動用確認性預算，先分析原因。

## 6. 限制(事先寫明)
- 每格只有一個訓練 seed(s42 完整 2 × 2,s46 只有 A6 的對比)。
- 全部是自動指標，沒有人類評分;Audiobox / MuQ 本身也可能有偏差。
- 原始對照是接續訓練(fork),新 run 是從頭訓練;s42 的 A3 對照用不同 train.py 版本。
- 面板只有 24 個 prompt,一首 / prompt;prompt 內的多樣性要另外量(見 D1b 的四首 / prompt 音訊)。

## 7. 部署前增補(2026-12-14 16:27;phase 8 部署前、任何 R0-body 資料存在前;回應 factorial launcher 的獨立 Claude 審查 `INDEPENDENT_REVIEW_R0FACTORIAL.md` 的 MINOR 1–3)

### 7.1 與 RM_ROBUSTNESS §5(H1–H5)的關係
- **本文件 F1–F7 與 §5 取代 H1–H5。** H1–H5 是 1280 樣本版設計。
- **H1 / H5a:** 原始 RM 的格是重用的既有 2560 run,其差異已知(40 prompt benchmark、DEV_PANEL_ATLAS §5),**不再算新的檢定**,只作背景。
- **H2(保留，次要，描述性，不進驗收):**
  - 取消淡出的比例(定義不改：最後 1 秒在 body 的 10 dB 以內)。
  - 預測:R0A6 ≤ 10%,且 R0A6 − A6 < 0。
- **H5b(保留，只在 s42 可算，次要):** tail 特定 vs 一般放大的交互作用對比
  - I_D = [D(R0A6) − D(R0A3)] − [D(A6) − D(A3)],D = 跨 prompt 多樣性;
  - I_PQ 同式，用 PQ。
  - 統計:prompt bootstrap 95% CI。
  - 讀法:
    - I > 0 且 CI 不含 0:A6 的損失有 tail 特定成分。
    - I 的 CI 含 0:無法區分。
- **RB8:86 的尾段 / 主體 RM 增益比:** 每臂報告(RM 尾段 − 參考)/(RM 主體 − 參考)。描述性;R0 臂的尾段部分依構造降低，不算證據。
- **A1 × R0-body 格:** 原 1280 設計有，這裡因預算刪除。
  - DDPO 的 global advantage 也會被 R0-body 改變，所以這一格仍有意義;
  - 列為未做，不推論。
- `NEXT_ACTIONS` 與 `AGENT_HANDOFF` 對 H5 / H5b 的描述以本節為準。

### 7.2 F2 與 §5.2 的一致化
- **以 §5.2 為準:** PQ(R0A6) − PQ(A6) 兩個 seed 都 > 0,且至少一個 seed 的 CI 不含 0。F2 的「s42 CI 不含 0」改為此句。
- §5 的「只有 2 成立」指 1 與 2 成立、3 或 4 不成立。
- **穩定性失敗的讀法:**
  - 若新 job 的訓練觸發 controller 穩定性驗收失敗(20-update 視窗 > 0.05、abort 或 deadline_stop),該格記為「不穩定」,視為 §5.1 不成立 → R0-body 不通過，保留負面結果，不加 seed。
  - 基礎設施失敗(節點當機、被搶佔、啟動前錯誤)依 controller 既有 retry 規則重跑，不算結果。

### 7.3 雜湊固定(之後若有不同，以這裡為準並揭露)
- launcher bundle manifest(`reviewed/fairness_r0body_factorial_v1/SHA256SUMS`):`4acd589f0b082ca0bd7e1f5c8388f3df448fcc801ecc9534031e3348e84b1a9d`
  - `launch.py` `1d8b849c7fd46aadb7beba372a6577d36c9cf1f630e354741a70a82dd76c7735`
  - `r0body_train.py` `450f4c9b3730fd2d2a72c9d502de37cfd913249d08fa06372d28b5a67da88521`
- 分析程式 `fairness_panel/code/panel_quality.py`:`32483b39acd71212329ab5d2f928ba2ce83424e9f96dbb99e3cca72819462a24`(只加新面板 manifest,不改程式)。
- R0-body launcher 與單元測試會在審查通過後公開(目前 LOCAL_ONLY)。

### 7.4 更新尺度的預測(來自 `update_scale/UPDATE_SCALE.md`;部署前寫)
既有 17 個 seed 的訓練紀錄顯示:
- 同 lr 下 A6 最後 20 次更新的 reference deviation 是 A3 的 10.8 倍 [8.9, 12.9];
- 時間置換 placebo 只有 A3 的 0.55 倍。

所以「同 lr」不等於「同更新量」。預測:
- **F8:** final-20 reference deviation 的 R0A6 / A6 比值 < 0.5(兩個 seed)。依據：連貫的尾段 credit 是位移的主因。
- **F9:** R0A3 / A3 的同一比值在 [0.5, 2] 內。

讀法(事先寫明):
| F2 | F8 | 結論 |
|---|---|---|
| 成立 | 成立 | 品質回升與「移除尾段偏差」及「位移變小」都一致，**無法分開** → 需要位移匹配對照(UPDATE_SCALE T3) |
| 成立 | 不成立(位移仍大) | 品質回升不只是因為位移變小 |
| 不成立 | 成立 | 只降低位移不足以恢復品質 |
| 不成立 | 不成立 | 沒有新增資訊，記為 R0-body 負面結果 |

### 7.5 審查後補充揭露(2026-12-14 16:29;獨立審查 ADOPT 後、部署前)
- 獨立審查核對的是本文件 §1–§6 的版本(sha256 開頭 7593ca76);§7 是審查後、部署前加入的增補，只增加預測與讀法，沒有改動 §1–§6。
- **限制補充:**
  - 原始對照 run 是從各自的 640 樣本 run 接續訓練，其上游 snapshot 與新 run 不同;
  - **24 秒切點是在看過 RM 逐秒偏差資料之後選的**(不是盲選)。
- **跑完後的檢查(不改 launcher):** 每一列訓練紀錄的 R_mean 必須等於原始每秒獎勵 r 依 R0-body 轉換後的平均(= 前 24 秒平均)。不符合時，該 run 視為轉換未生效，記為無效。

### 7.6 分析程式固定與讀法補齊(2026-12-14 16:56;第四輪公開前審查 MINOR 1–4;任何 R0-body 面板資料存在之前)
- **更正 §3 / §7.3:** 既有的 `panel_quality.py` 只算 A6 − A3 與固定清單，不能直接算 R0 對比。所以 factorial 的分析改用**新寫、在此固定**的程式。panel_quality.py 的雜湊保留，作為面板特徵抽取的既有版本。
  - `factorial_analysis/factorial_analysis.py`,sha256 `2fb21571009d843d358d5fd309ef0c478523658ce608dece71eacbccce91ff6c`。
    - 算 §3 的 Audiobox 4 軸、MuQ、RM 全長 / 主體 / 尾段、取消淡出比例(H2 的定義)、多樣性、H5b 交互作用(PQ 與多樣性)、R0A6 − A1(描述)與 §5 規則 2–4 的輸入。
    - **每個對比使用由名稱雜湊決定的獨立亂數**,加入其他 manifest 也不會改變 CI(回應 atlas 的 CI 漂移問題)。
    - 以重新標記的既有面板做過冒煙測試(數字無意義，已刪除)。取消淡出偵測用合成訊號驗證:不淡出 = 1、淡出 = 0。
  - `factorial_analysis/factorial_drift.py`,sha256 `4c3834ef32dae756fe0d52cb7ecfd0c468150300905a85f4888ffcedba43b4b2`。
    - 算 F8 / F9 的 final-20 reference deviation 比值，以及 R_mean 轉換檢查。
    - 對照組用明確的 run 名稱(含 `weekend_budget2560_A3_s42_lane0`)。
- **CLAP 與尾段靜音秒數:** 只引用 job 內面板評估器(rubric_p0)自己輸出的配對摘要，不另外重算。若輸出中沒有 R0 對比，記為「未評估」。
- **§7.3 更正:** R0-body launcher 與單元測試已公開(不再是 LOCAL_ONLY)。launcher docstring 中的「NOT DEPLOYED」是審查時的狀態；檔案已被雜湊固定，所以不修改，以此處說明為準。
- **§7.5 更正:** §7 不只增加預測，還把 F2 對齊 §5.2,並加入穩定性失敗的讀法(§7.2)。
- **§7.5 的 R_mean 檢查改為:**
  - 若 ≥ 99% 的列 R_mean 等於轉換後平均 → 轉換生效;
  - 若 ≥ 99% 的列等於原始平均 → 表示 train.py 記錄的是原始值，此檢查**不確定**(不判無效)。改以 outcome 的 `reward_transform` 紀錄與 stats 標籤確認;
  - 兩者都不符合才判無效。
- **H2 / H5b / H4 的變更(明確寫出):**
  - H2 原有的「DI(A6) − DI(A3) 至少縮小一半」子句，由 F3 與 H5b 取代;H2 只保留取消淡出比例。
  - H4 不沿用。
  - H5b 的判準由「縮小一半」改為「I > 0 且 CI 不含 0」。新增讀法:**I < 0 且 CI 不含 0** → R0-body 下 A6 相對 A3 的損失反而更大，與「tail 特定」相反，照實報告。
  - RM_ROBUSTNESS §5 的 H1–H5 標為「已由 FACTORIAL_PREREG 取代」。
- **F8 / F9 讀法補齊(取代 §7.4 表):**
  - F8 成立 = 兩個 seed 的 R0A6 / A6 都 < 0.5;F8 不成立 = 兩個都 ≥ 0.5;一成立一不成立 = **不確定**。
  - F9 成立 = R0A3 / A3 在 [0.5, 2](只有 s42)。F9 不成立表示 R0-body 本身改變了 A3 的更新尺度，F2–F6 的解讀要加註。
  - §7.4 表第 3 列更正為「位移降到 A6 的一半以下(仍可能是 A3 的數倍)不足以恢復品質」;同時報告 R0A6 / A3 的比值。

### 7.7 分析程式 v2(2026-12-14 17:14;第五輪公開前審查 MINOR 1–3;仍在任何 factorial 面板資料存在之前)
- **揭露:** 寫 §7.6(16:56)與本節時，我沒有讀過任何 R0-body 訓練紀錄或面板。s46 job 從 16:37 開始在叢集上跑，它的結果目錄存在，但沒有被打開。§7.6 的 R_mean 與 F8 / F9 規則是在 job 已開始、但沒看過任何輸出的情況下改的。
- **v1 作廢，改用 v2**(v1 雜湊保留在 `factorial_analysis/HASHES_v1.txt`):
  - `factorial_analysis.py` v2 sha256 `eb5950edf7589571afb46696458de207d0b63ec6cb1e2d3c464c5811006b7692`
  - `factorial_drift.py` v2 sha256 `79901dc208517be9f6294406f19279665db28266b8cb9b4979ed104de025788e`
- **H2 定義更正(審查 MINOR 1):**
  - v1 的取消淡出是自己從 WAV 重算的([0, 24) 秒、單聲道)，和既有定義不同，而且音檔刪掉後會悄悄缺值。
  - v2 改用既有定義：訊號快取的 `last1_rel_db > −10`(eval_std/extract.py 產生;主體窗與多聲道 RMS 都和之前的 RB 分析相同)。§7.1 的「定義不改」以此為準。
  - 尾段靜音秒數也從同一快取讀(描述性)。
- **不再悄悄丟資料(審查 MINOR 2):**
  - 任何一列缺少必要的快取特徵，程式就整個停止、不輸出。
  - MuQ 文字相似度只有在每一列都有時才使用;目前面板快取沒有這一項，所以記為「未計算」(輸出的 `absent_optional_metrics`)。§3 的 MuQ 主要用於多樣性(embedding),不受影響。
  - 每個配對對比都報告同一生成種子的比例。驗收輸入(§5 規則 2–4)要求比例 = 1 且 n = 24,否則不產生該項輸入。
  - 跨 job 的 R0A6 − A1 只在生成種子全部相同時才計算。
  - 各臂平均都附 n。
- **RB8 尾段 / 主體增益比:**
  - 參考 = 同一批 prompt 與生成種子的 A0(未訓練)樣本，manifest 中標為 `fact_ref_s42` / `fact_ref_s46`。
  - 沒有提供 A0 列時，記為「無法計算」。A0 面板需要另外生成，見待辦。
- **R_mean 檢查(審查 MINOR 3,寫進 `factorial_drift.py`):**
  - 有可檢查的列，且 ≥ 99% 等於轉換後平均 → 「已套用」;
  - ≥ 99% 等於原始平均，或沒有可檢查的列 → 「不確定」,改看 run 紀錄(manifest.json 的 config.reward_transform)是否為 r0_body_v1;
  - 兩者都不符合 → 「無效」。
  - 已在叢集上用既有的非 R0 run 測試，正確判為「不確定;紀錄不確認」。
- **冒煙測試:**
  - 以重新標記的既有面板測試(數字無意義，已刪除):生成種子比例 = 1、驗收輸入與 RB8 路徑都能產生;
  - 故意刪掉一列的快取時，程式拒絕輸出。
- **公開範圍(第五輪審查 MINOR 9,17:16):** 公開的是 `r0body_train.py` 與 `test_r0body.py`。`launch.py` 與 bundle 的 `SHA256SUMS` 含內部主機標籤，所以不公開;§7.3 的四個雜湊中有兩個無法公開查證。

### 7.8 分析程式 v3(2026-12-14 17:35;第六輪公開前審查 MINOR 3–6;仍在任何 factorial 面板資料存在之前，沒有讀過任何 R0-body 輸出)
- v2 作廢(雜湊保留在 `factorial_analysis/HASHES_v2.txt`),改用:
  - `factorial_analysis.py` v3 sha256 `9d53c660c2944f24e188a813c98ebfde4cd786558d5b81709448567e9807f862`
  - `factorial_drift.py` v3 sha256 `51cb1250f36e6a5a182122ee823b6650f2486dd8c9998ec98bb1e7158fbaacee`
- **錯誤修正(MINOR 3):** v2 會把 A0 參考組(`fact_ref_s42` / `fact_ref_s46`)當成一個 seed 輸出。v3 只把 `fact_s<數字>` 當作 seed。
- **配對檢查(MINOR 5):** 生成種子必須兩邊都存在(不是空值)而且相同，才算配對成功。
- **R_mean 檢查改寫(MINOR 4):**
  - train.py 的 `R_mean` 與 `global_advantage` 都在 credit_weights 內，由它收到的獎勵計算(也就是經過 R0-body wrapper 之後);紀錄中的 `r` 是原始獎勵。所以紀錄**可以**判斷轉換是否生效。§7.6 / §7.7 說「若等於原始平均則不確定」的理由不成立，改為:
    - 一列同時比對 R_mean(容許 1e-4)與每個 global advantage(容許 1e-3)。兩種聚合都符合的列(每個樣本尾段平均恰等於主體平均)算作無法區分，不計入。
    - 可檢查的列 ≥ 99% 符合轉換後 → 「已套用」;若 run 紀錄沒有 r0_body_v1,另外註明。
    - ≥ 99% 符合原始 → 「未套用，R0 run 無效」。
    - 沒有可檢查的列 → 依 run 紀錄(manifest.json 的 config.reward_transform)決定，不符即無效。
    - 其他 → 無效。
  - 以合成紀錄測試:轉換後的紀錄判為「已套用」,原始的判為「未套用」。§7.7 中以非 R0 的真實 run 所做的測試(當時判為「不確定」),依新規則會判為「未套用」。
- **trailing silence:** 由 v2 / v3 的訊號快取計算(描述性)，取代 §7.6 中「引用 rubric_p0 的輸出」那一句。CLAP 仍只引用 rubric_p0 的配對摘要。
- **A0 參考面板:** §7.7 的 RB8 需要 A0 列。目前沒有排程。若之後要做，屬於另案(評估型 job),做之前會在此登記;沒有 A0 時 RB8 記為無法計算。
- **v3 冒煙測試(17:41,固定雜湊之後才跑;檔案未變動，雜湊仍是 9d53c660…):** 用既有 LR 篩選面板改標籤成四臂(lr 4e-5 的 A3 / A6 當原始格,lr 2.5e-6 的 A3 / A6 當 R0 格，另把 A3 列複製成 A0 參考組)。結果:
  - 只輸出 `fact_s42` 一個 seed,A0 參考組沒有被當成 seed;
  - 五個對比的配對比例都是 1.0,交互作用與 RB8 都能計算，驗收輸入齊全;
  - 這些數字只是測試，不是 factorial 結果。

### 7.9 seed 46 補成完整四格(17:58;在任何 factorial 面板資料存在之前)
- **確認(外部審查第 3 點):** seed 46 的 job `fact_r0_a6_*_s46` 只訓練 R0A6,面板只有三臂(A3、A6、R0A6),所以 seed 46 **不能**估計交互作用 I。
  - §5 / §7 原本就只在 seed 42 計算 H5b。seed 46 只是 R0A6 對 A6 / A3 對比的第二個 seed,不得當作完整交互作用的第二個 seed。
- **補做:** 新增 `fact_r0_a3_lane1_s46`(R0A3,seed 46,RTX 5070 Ti,對照與 seed-46 job 相同)。
  - bundle 是 `fairness_r0body_factorial_v2`,manifest sha256 `b04f3e8ce5dac9646b934b4842472b01ee471ee99b93f84bee0ac44271b78a00`:
    - `r0body_train.py` 與 v1 逐位元相同，只改登記項目;
    - 面板 A3、A6、R0A3;
    - 叢集 CPU 測試全過。
  - 使用者指示把空著的 GPU 用滿，所以排在 5070 Ti lane 1 的 T3 seed-46 兩個 job 之後，預估 12/15 早上完成。
- **分析:**
  - fact_s46 的 A3、A6、R0A6 取自第一個 job 的面板;R0A3 取自新 job,用相同的生成種子配對。
  - 第二個 job 也會重新生成 A3、A6。拿它們和第一個 job 比對每首的 RM 與 Audiobox,報告同一 GPU 重跑的差異(決定性檢查)。
  - 固定雜湊的 v3 分析程式不改;R0A3 加入後，程式會自動為 seed 46 計算 I。
- **不改驗收:**
  - §5 的驗收規則與門檻不變;
  - seed 46 的 I 只是次要、描述性的結果，不進入 12/15 約 10:00 的驗收判定(R0A3_s46 很可能在那之後才完成);
  - 兩個 seed 的 I 分別報告，不做合併門檻。
- **更正(18:01):** 說明文字依獨立公平性稽核改正(只改 docstring,程式未變):
  - `fairness_r0body_factorial_v2` 的 manifest 改為 `dae7feb06cd081993a731c9f6a191622f87e04339170b93236389b2c3c0fff64`,重跑測試全部通過;
  - 原 v1 launcher 說明「89da0524e3a9 訓練了 seed-46 對照與 seed-42 A6 對照」是誇大的:A3 s46 與 A6 s42 的前 160 次更新用的是較早的版本。差異只在流程與 log,見 `update_scale/T3_PREREG.md` §11。

### 7.10 §7.9 的分析修正(18:14;依 phase-10 獨立審查;在任何 factorial 面板資料存在之前)
- **面板標籤不可重複:** 凍結的 v3 分析遇到同一 (set, arm) 的重複列時，會靜默覆蓋。
  - 因此第二個 job(`fact_r0_a3_lane1_s46`)重新生成的 A3 / A6 列，在 manifest 裡用另一個 set 標籤 `fact_s46_job2`,不可用 `fact_s46`。
  - 主分析的 `fact_s46` set 只含第一個 job 的 A3 / A6 / R0A6,加上第二個 job 的 R0A3(§7.9)。
  - 執行前用腳本檢查 manifest 沒有重複的 (set, arm, example)。
- **交互作用的兩種算法都報告:**
  - 跨 job(§7.9 原定):I = (R0A6 − A6)_job1 − (R0A3 − A3_job1)。
  - 同 job:I_within = (R0A6 − A6)_job1 − (R0A3 − A3)_job2。每個差都在同一個 job 的面板內計算，可抵消 5070 Ti 在 job 之間的評估非決定性。
  - 兩者正負號不同時，seed-46 交互作用記為「不確定」。
  - 兩者都只是描述性結果，不進 10:00 驗收。
- **seed 46 的 F6 / F9:**
  - 凍結腳本會自動算出 seed-46 的 F6(R0A3 − A3 的 PQ)與 F9(R0A3 / A3 的偏離比)。
  - 它們只是描述性結果，不改變 §7 的驗收(驗收仍只看預先登記的 seed 與條件)。
  - F6 用同 job 的 A3_job2;F9 用第二個 job 的 R0A3 訓練紀錄與 seed-46 A3 對照紀錄(訓練紀錄不受評估非決定性影響)。


### 7.11 seed 46 四格分析的執行紀錄(2026-12-15 12:47;寫在執行前)
- **揭露:** 執行前已讀過叢集 CPU 評估摘要。該摘要有 R0A3_s46 的跨 job 對比，沒有 §7.10 的 I / I_within。
- **主分析:** 鎖定的 `factorial_analysis.py` v3(`9d53c660…`,未改)。
  - manifest:job 1 的 fact_s46(A3 / A6 / R0A6);job 2 的 R0A3 改標為 fact_s46;job 2 的 A3 / A6 標為 fact_s46_job2;A0 參照 fact_ref_s46。
  - 執行前已檢查沒有重複的 (set, arm, example)。
- **§7.9 / §7.10 的補充計算(凍結腳本不算):** `factorial_analysis/fact_s46_within.py`,sha256 `c5e492dce14dcca44267498b956538577ce52d1db0e001a9e9bf0ab84ed16e3b`,只 import 鎖定 v3 的函式。
  - 計算 job 間決定性、I_within 與 F6_within。
- **判讀規則:** 照 §7.10。
  - I 與 I_within 正負號不同 → seed-46 交互作用記為「不確定」。
  - 全部是描述性結果，不進入 §5 驗收。
