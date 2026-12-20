# Wave 25r 預註冊（A 部分）：25o §5 複驗規則與 v1 擴展 gate 的機械實作（2026-12-20 撰寫）

**性質：** 本波不新增科學問題，只把兩條**事前已寫定**的規則改成 controller 可自動執行的 gate：

- `PHASE2_W25O_PREREG.md` §5「s43／s44 複驗」與「審查後補充」§2「相鄰既有格」；
- `PHASE2_V1_VS_15_PREREG.md`「擴展 gate」中的「200 輪 → 多 seed（s43／s44）」。

gate 跑完後，是否加 seed 完全由下列規則決定，不需要任何人再做科學判斷。所有數值門檻都是 `ext/phase2_quality_gate.py` 的程式常數，YAML 不能改。**沒有新增或放寬任何條件。** 文字有歧義時，一律採最保守、最貼近字面的讀法，逐條寫在下面。

**凍結條件：** 本文件、gate 程式與 YAML 必須在 25o 四格與 v1 兩個 200 輪臂**任何結果產生前**通過獨立審查並部署。部署者須以當下的 STATUS 確認這一點，並記下部署時間。資料限 D100 開發集，最終保留集不使用。

## 1. 共同定義（沿用，未更改）

**GQ（正式品質門檻）：** 對同卡 Base 做 prompt 配對 bootstrap 95% CI，四項須同時成立：

- CLAP 下界 ≥ −.01；
- FAD 上界 ≤ +.50；
- KL-PaSST 上界 ≤ +.05；
- 至少一項獨立改善：CLAP 下界 > 0、FAD 上界 < 0 或 KL-PaSST 上界 < 0。

實作直接呼叫既有的 `quality(metrics, strict=True)` 與 `independent_gain()`。

**bootstrap：** 與既有 Q4 gate 及 `phase2_paired_results` 相同：

- `default_rng(42)` 抽 4,000 次 100 個 prompt 的重抽；
- CLAP、KL-PaSST、M3 以配對平均計算；
- FAD 取前 1,000 次，每次依重抽 cohort 由快取的 VGGish frames 重算整批 Fréchet distance，並先驗證能重現已接受的 FAD 點估計（誤差 ≤ 1e-4）；
- 參考特徵為鎖定的 D100 reference cache，sha256 `349c5e1b…99ffa1`（與 Q4 gate 相同）。

**點估計：**
- FAD：該 run 已接受的 D100 FAD，即 `set_metrics.json` 的 `fad`。
- M3：D100 上 100 個 per-clip M3 的平均（CFG 1、50 步、k0，每個 prompt 一首）。

## 2. LR 複驗 gate（mode `lr_replication`）

### 原文

**§5：** 某格符合以下任一條件才複驗：
- 對相鄰既有 LR 格（同方法、同正則化）的 FAD 點差超過 4.4，或 M3 點差超過 .80；
- 或 GQ 判定與同方法 LR 1e-4 格不同。

**補充 §2：** 相鄰格定義如下表（「相鄰格」欄）。

### 接線（寫死在程式 `LR_CELLS`；YAML 必須逐字重述，不符就拒絕執行）

| gate | 本格（s42） | 相鄰格 | 相鄰格 FAIL 時改用 | 同方法 LR 1e-4 格 | 放行的訓練 |
| --- | --- | --- | --- | --- | --- |
| `P2_LR_rep_gate_ddpo_lr1e4` | `P2_LR_ddpo_lr1e4_s42` | `P2_DDPO_lr3e4` | — | 本格自己（條件 3 不適用） | `P2_LR_ddpo_lr1e4_s43`、`_s44` |
| `P2_LR_rep_gate_ddpo_lr4e5` | `P2_LR_ddpo_lr4e5_s42` | `P2_LR_ddpo_lr1e4_s42` | `P2_DDPO_lr3e4` | `P2_LR_ddpo_lr1e4_s42` | `P2_LR_ddpo_lr4e5_s43`、`_s44` |
| `P2_LR_rep_gate_nft_lr6e4_weak` | `P2_LR_nft_lr6e4_weak_s42` | `P2_Q4_modern_base_s42`（1686） | — | `P2_Q4_modern_base_s42` | `P2_LR_nft_lr6e4_weak_s43`、`_s44` |
| `P2_LR_rep_gate_nft_lr6e4_strong` | `P2_LR_nft_lr6e4_strong_s42` | `P2_Q4_modern_highstrong_s42` | — | `P2_Q4_modern_highstrong_s42` | `P2_LR_nft_lr6e4_strong_s43`、`_s44` |

所有 gate 的 Base 都是 `X01_cfg_1v7`（RTX 5090 的 D100 Base）。

### 精確規則

設本格為 X，相鄰格為 N（含 fallback 選擇後的結果），同方法 LR 1e-4 格為 Q。三個條件：

1. |FAD(X) − FAD(N)| > 4.4；
2. |M̄3(X) − M̄3(N)| > 0.80；
3. Q 適用，且 GQ(X vs X01) ≠ GQ(Q vs X01)。

三者任一成立，gate 即為 PASS，s43／s44 會被放行；全部不成立則為 NOT_QUALIFIED。

### 歧義與採用的解讀

**a. 「點差超過」**
- 取絕對差、嚴格大於。差值剛好 4.4 或 .80 不觸發。
- 取絕對值的依據：4.4 是 5090 同設定重跑的 FAD **全距**，本身沒有方向，所以變好、變差都算。
- M3 的 .80 同樣取雙向。

**b. 「GQ 判定不同」**
- 指兩個 GQ 布林值（通過／未通過）不同。
- DDPO 1e-4 格就是同方法的 1e-4 格，條件 3 對它不適用，記為 `applicable: false`、不觸發。

**c. DDPO 4e-5 的「若它 FAIL」**，依 `P2_LR_ddpo_lr1e4_s42` 的 STATUS `state` 判定：
- `PASS`：以它為相鄰格，也以它作條件 3 的 1e-4 格。
- `FAIL`（終態）：相鄰格改為 `P2_DDPO_lr3e4`。此時 1e-4 格沒有 GQ 判定可比，條件 3 記為「不可評估、不觸發」。**不把 FAIL 視為「GQ 未通過」**，因為那等於新增一條觸發路徑。
- 其他狀態（`RUNNING`、缺檔、`REVIEW` 等）：gate 不替它選擇，直接明確 FAIL，複驗不放行。

**d. 4e-5 gate 的 `after` 刻意不含 `P2_LR_ddpo_lr1e4_s42`**
- controller 的 `after` 要求上游 PASS。若把它列入，它 FAIL 時 gate 永遠不會啟動，正好違反原文的替代規則。
- 實際順序仍有保障：lane 0 只有一張卡，依 priority 1e-4（114）先於 4e-5（117）；gate 又要等 4e-5 PASS 才啟動，那時 1e-4 應已進入終態。若仍不是終態，依 c 明確 FAIL。

**e. 本格 s42 自己 FAIL**
- 這時沒有 EVD，三個條件都無法評估；gate 的 `after` 也要求本格 PASS，所以 gate 不會啟動，也就不複驗。
- 這與 25o「觸發 guard 時記為 FAIL 或劣化，不重跑、不改設定」一致。

**f. retry lineage（`_rN`）不追蹤。** gate 只讀原始 ID 的 STATUS。

## 3. v1 擴展 gate（mode `v1_expansion`）

**原文：** 「200 輪 → 多 seed（s43／s44）：任一組對同卡 Base 通過 GQ，或其劣化型態與 1.5 方向相反（例如 v1 正式 NFT 的 FAD 上界 ≤ +.50）時，才加 seed。」另有兩條相關規定：
- 長程只對多 seed 都通過 GQ 的組進行；
- 否定結果不擴大 seed。

### 接線

| gate | 組 | 本格 | Base（同卡 5090） | 放行的訓練 |
| --- | --- | --- | --- | --- |
| `P2_V1_exp_gate_formal` | formal（c_ref 1e-4） | `P2_V1_nft_formal_s42` | `P2_V1_base_evd` | `P2_V1_nft_formal_s43`、`_s44` |
| `P2_V1_exp_gate_strong` | strong（c_ref 1） | `P2_V1_nft_strong_s42` | `P2_V1_base_evd` | `P2_V1_nft_strong_s43`、`_s44` |

### 精確規則（逐組判定）

- **formal 擴展 ⟺** GQ(formal vs v1 Base) 通過，**或** FAD 的 CI95 上界（formal − v1 Base）≤ +.50。
- **strong 擴展 ⟺** GQ(strong vs v1 Base) 通過。

GQ 本身已要求 FAD 上界 ≤ +.50，所以 formal 的規則實際上等於「FAD 上界 ≤ +.50」。兩個條件仍分開記錄。

### 歧義與採用的解讀

**a. 「任一組」：逐組判定。** 只為符合條件的那一組加 s43／s44。
- 另一種讀法是「任一組符合就兩組都加」。那會讓本身未符合的組也加 seed，放寬了條件，也違反「否定結果不擴大 seed」，所以不採用。

**b. 「劣化型態與 1.5 方向相反」**
- 1.5 正式 NFT s42 的型態是 FAD 大幅上升、CLAP 下降、M3 下降。以 R03 − Base（5090）為例：ΔFAD +7.9 [5.9, 9.4]、ΔCLAP −.13、ΔM3 −.34。
- 原文唯一可機械判定的版本是括號中的例子「FAD 上界 ≤ +.50」，本實作以它作為充分條件。
- 不另外加 CLAP、KL、M3 的觸發條件，因為那是新增條件。
- 也不要求 CLAP、M3 同時反向，因為那會和原文例子矛盾。

**c. 「方向相反」只適用 formal 組**
- 原文例子指名的是正式組。
- 1.5 強 reference 組（c=1，FAD 7.2，Base 為 6.70）在原文中沒有被描述為劣化，沒有可以「相反」的 1.5 劣化方向。
- 因此 strong 組只看 GQ；它的 FAD 上界條件記為 `applicable: false`。

**d. Base。** 「同卡 Base」指 v1 自己的 `P2_V1_base_evd`（5090），不和 1.5 的 X01 比較。gate 另外以 sha256 確認它的 resolved config 是 `backend: acestep_v1`。

**e. 長程（400／600 輪）不在本波，狀態為 HOLD。** 原文要求「多 seed 都通過 GQ」才進長程。須等 s43／s44 結果出來後另立預註冊並經獨立審查，**不得**由本波自動接續。

## 4. 輸入有效性檢查（不是科學門檻，只會讓 gate 更少放行）

任一項不成立時，gate 直接拋出例外：run_ext 記 `state: FAIL`、`failed: ["error"]`，不寫 `D100_GATE.json`，下游不啟動。輸入不完整時不會靜默放行。

- **每個輸入都是已接受的完整 EVD：** STATUS 為 `PASS`、`mock_rm` 為 false、非 limited、`failed` 為空；`per_clip.csv`、`set_metrics.json` 與特徵檔（訓練 run 為 `_features.npz`，Base 為 `embeddings.npz`）的 sha256 都等於 STATUS 所記。
- **評估集一致：** D100 為 100 個不重複 prompt，每個輸入的 prompt support 都相同，分數全部有限。
- **reference cache：** 與鎖定的 sha256 相符。
- **同卡：** 每個輸入 STATUS 的 `gpu` 都含 `5090`（YAML `gpu_contains`）。
- **訓練輸入身分：** method、overrides（數值以 float 比較）、seed 42、200 輪與 200 次 optimizer step，都等於 gate YAML 的 `runs` 區塊（該區塊與各 run 自己的 YAML 一致，有測試鎖定）。另外，所有訓練輸入的 formal train lock 必須相同。
- **Base：** 型別為 `gen_eval`；v1 gate 另檢查 backend。
- **YAML：** 鍵名不得多也不得少（防止拼錯 `neighbor_if_failed` 而被靜默忽略），接線必須與程式常數一致。

## 5. 輸出與下游

**輸出：** `ext/<gate>/D100_GATE.json`，內容包括：
- `decision`（PASS／NOT_QUALIFIED）；
- 每個條件的數值、門檻、規則、適用性與判定；
- 每個訓練輸入對 Base 的 GQ，含各項邊界與 CI；
- 相鄰格的選擇過程；
- 每個輸入的 STATUS sha256、已驗證輸出檔的 sha256 與 code sha256；
- gate 原始碼的 sha256。

**狀態對應：**
- PASS：item 為 PASS。
- NOT_QUALIFIED：item 以 FAIL 結束（`failed: ["scientific_gate_not_qualified"]`），做法同既有 Q4 gate；下游依 `after` 永不啟動。

**下游訓練 item：** 對應 s42 YAML 只改三處：
- `overrides.seed`（43／44）；
- `id`、`question`；
- `controller.after` 前面加上對應 gate，其餘依賴照舊。

## 6. GPU 時數（全部 lane 0，RTX 5090）

| 項目 | 數量 | 單項估計 | Slurm 時限 | 最多合計（估計／時限） |
| --- | --- | --- | --- | --- |
| DDPO 1e-4、4e-5 的 s43／s44 | 4 | 48 分鐘（實測約 40–50） | 72 分鐘 | 192／288 分鐘 |
| NFT 6e-4 weak、strong 的 s43／s44 | 4 | 51 分鐘 | 77 分鐘 | 204／308 分鐘 |
| v1 formal、strong 的 s43／s44 | 4 | 70 分鐘 | 105 分鐘 | 280／420 分鐘 |
| 6 個 gate | 6 | 數分鐘（CPU 計算） | 10 分鐘 | 60 分鐘時限 |

- **全部觸發時的上限：** 訓練約 11.3 GPU-hours，Slurm 預留最多約 17 小時。實際只會跑被放行的格。
- **能否趕上凍結：** 25o 預計 12/21 清晨（台灣時間）完成。LR 複驗若全部觸發，連續約 6.6 小時，能否在 12/21 18:00 前完成，取決於部署時與 25p v1 臂的 priority 排序。數字 priority 由部署 spec 指定，本波不修改 `ORDER.json`。
- **v1 複驗：** 要等 v1 s42 臂完成，大概率趕不上凍結，但不阻塞主要報告（同 25p 部署紀錄）。

## 7. 判讀限制

- **跨 seed 的意義：** 加 seed 後是 3 個訓練 seed 的描述性結果。prompt bootstrap 不代表訓練 seed 間的變異。
- **全部報告：** s42、s43、s44 都要報告，不挑 seed、不挑 checkpoint，也不在看到結果後更改門檻。
- **未放行也是結果：** gate 為 NOT_QUALIFIED 時，本身就是一筆依事前規則產生的結果，照實記錄。

## 8. 實作與測試

**程式：** `ext/phase2_quality_gate.py`
- 新增 `run_mechanical` 及其輔助函式，`run()` 只在 mode 為這兩個新值時分派過去。
- `signed_eval` 新增可選參數 `base`；不傳時行為與原本完全相同。
- 既有 mode（`factorial_entry`、`long_entry`、`confirmation_entry`）的程式路徑沒有改動。

**測試：** `tests/test_phase2_w25r_gates.py`，使用合成 D100 fixture，涵蓋：
- 觸發與不觸發、邊界值剛好 4.4 與 .80、雙向差；
- GQ 不同、條件不適用；
- 4e-5 的 fallback 與無終態時的明確 FAIL；
- 輸入缺失、mock、換卡、LR 不符、檔案被改、train lock 不符；
- v1 逐組規則與 Base backend 檢查；
- 經 run_ext 的 STATUS 契約；
- 18 個 YAML 都能通過 run_ext 載入，`expected` 等於 resolved plan，並與 s42 只差 seed；
- ID 不以 `_r2`…`_r9` 結尾，且與既有 ID 及 `ORDER.json` 的 exp_prefix 不互為前綴。

## 9. 審查後修訂 A1(2026-12-20 約 19:50 台灣時間；部署後、任何 gate 輸入結果產生前)

本修訂只處理獨立審查(`INDEPENDENT_REVIEW_P25R.md`)的條件 C3,都是文字修正。執行中的程式、YAML、門檻和接線都不變。寫下本修訂時，25o 四格 s42 與 v1 兩個 200 輪臂都還沒有任何 STATUS(部署時的 D1 檢查見 `DEPLOY_RECORD_P25R.md`)。

**C3(i):補進 §2「歧義與採用的解讀」的第 g 點。**

**g. NFT weak／strong 的「同方法 LR 1e-4 格」採同列解讀。**
- NFT 6e-4 weak 的 1e-4 格是 `P2_Q4_modern_base_s42`(1686);NFT 6e-4 strong 的 1e-4 格是 `P2_Q4_modern_highstrong_s42`。也就是 25o 矩陣同一列(同方法、同正則化強度)的 1e-4 格。
- 理由：25o 矩陣的列定義是「方法／正則化」;第一個條件已寫明「(同方法、同正則化)」,第二個條件的「同方法」沿用同一組格最自然。若改用另一種正則化強度的 1e-4 格,LR 效應和正則化效應會混在一起，也等於多出一條原文沒有的比較。
- §2 接線表的「同方法 LR 1e-4 格」欄本來就採這個解讀，程式常數 `LR_CELLS` 也一樣。本點只是把理由寫出來。

**C3(ii):更正 §5 對 gate 原始碼 sha256 存放位置的描述。**
- §5「輸出」最後一項寫「gate 原始碼的 sha256」在 `D100_GATE.json`。實際上程式把 `gate_source_sha256` 寫在 `ext/<gate>/STATUS.json` 的 `result` 欄位，`D100_GATE.json` 裡沒有。
- 以 STATUS.result 為正式紀錄。`D100_GATE.json` 其餘內容照 §5 原文。

**解讀注意(審查 N4,不改規則):** NFT-weak 的相鄰格 1686(FAD 18.0)落在 5090 同設定重跑全距 13.6–18.0 的上緣。6e-4 weak 若因條件 1 觸發複驗，報告時只寫「依事前規則觸發」,不能當作 LR 有效應的證據。
