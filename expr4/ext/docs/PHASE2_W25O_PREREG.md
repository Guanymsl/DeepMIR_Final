# Wave 25o 預註冊：Matched learning rate 關鍵缺格（2026-12-20 約 16:30 台灣時間）

本文件在任何本波結果產生前凍結。資料限 D100 開發集；最終保留集不使用。

## 既有矩陣（G4、每 clip 4 個 timestep、200 輪、s42、RTX 5090，除非另註）

| 方法／正則化 | 4e-5 | 1e-4 | 3e-4 | 6e-4 | 其他 |
| --- | --- | --- | --- | --- | --- |
| DDPO β=.04 | **缺（本波）** | **缺（本波）** | `P2_DDPO_lr3e4` | 正式：`T01`、`T02` 等；s43/s44 u600 的 r200；s45（5090）、s46（5070 Ti） | 2e-3：`T11`、`T34`；6e-3：`T12` |
| NFT c=1e-4（weak） | `P2_Q4_modern_lowweak_s42`；s43/s44 u200 | 正式：`P2_Q4_modern_base_s42`（1686）、rep2、rep3；s43/s44 u200 | 缺（僅有改動多項設定的 Rubric／official 近似臂，不能當作此格） | **缺（本波）** | 1e-5：`T05` |
| NFT c=1（strong） | `P2_Q4_lr4e5_ref1`；s43/s44 u200 | `P2_Q4_modern_highstrong_s42`；s43/s44 u200；5070 Ti s42 | 缺 | **缺（本波）** | — |

說明：

- 正式 DDPO 的 LR 為 6e-4，正式 NFT 為 1e-4（由 `apply_overrides` 解析）。
- 相同名目 LR 不等於公平比較：兩種演算法的 loss 尺度、梯度範數與 AdamW 有效步長都不同。本波只回答「matched nominal LR」這一種公平性定義。

## 本波項目（全部 RTX 5090、s42、200 輪、G4、4 timestep、LoRA r8/α8、CFG 1、50 steps、M3 凍結）

| 優先 | ID | 設定 | priority |
| --- | --- | --- | --- |
| 0 | `P2_LR_hi_smoke` | NFT LR 6e-4 的 weak／strong 各 3 輪真實訓練，含 resume，不評估 | 113 |
| 1 | `P2_LR_ddpo_lr1e4_s42` | DDPO β=.04，LR 1e-4 | 114 |
| 2 | `P2_LR_nft_lr6e4_weak_s42` | NFT c=1e-4，LR 6e-4（依賴 smoke） | 115 |
| 3 | `P2_LR_nft_lr6e4_strong_s42` | NFT c=1，LR 6e-4（依賴 smoke） | 116 |
| 4 | `P2_LR_ddpo_lr4e5_s42` | DDPO β=.04，LR 4e-5 | 117 |

**數值 guard：** 沿用 trainer 既有 guard（NaN／Inf、silent rounds、parity）。不新增或放寬門檻。

- smoke 失敗時，兩個 6e-4 NFT 臂不會執行，照實記為 FAIL。
- 200 輪中若觸發 guard，結果記為 FAIL 或劣化，不重跑、不改設定。

## 分析（預先寫定）

**1. 每格對同卡 Base 的配對 bootstrap：** M3、CLAP、FAD（按重抽 cohort 重算）、KL-PaSST、centroid、rolloff、HF ratio，並給出 GQ 判定。

**2. 描述性曲線：** LR 對 M3、CLAP、FAD、drift（`reference_deviation`）與 grad norm。標示為單一 seed 的描述性結果。

**3. 跨方法比較：** 在 LR 1e-4 與 4e-5，比較 DDPO 與 NFT weak／strong，視為 matched nominal LR 的描述性比較。

**4. 不確定性：**
- prompt bootstrap 不代表訓練變異。
- 同卡同設定重跑的 FAD 範圍：5090 為 13.6–18.0，5070 Ti 為 13.4–15.4。
- 若單格差異小於此範圍，不得解讀為 LR 效果。

**5. s43／s44 複驗（另立波次）。** 某格符合以下任一條件才複驗：
- 對相鄰既有 LR 格（同方法、同正則化）的 FAD 點差超過 4.4（5090 重跑全距）或 M3 點差超過 .80；
- 或 GQ 判定與同方法 LR 1e-4 格不同。

不做全面 grid search。NFT 3e-4 的兩格只在時間允許時另行預註冊。

## 審查後補充（ADOPT；部署於 2026-12-20 08:07Z，任何本波結果產生前寫入）

**0. 時間更正。** bundle 內版本記為「約 16:30」，實際凍結約為 16:00 台灣時間。兩者都早於本波任何結果。

**1. 6e-4 的跨方法比較（描述性）。** 把 NFT 6e-4（weak／strong，s42，5090）與正式 DDPO 6e-4 比較。注意：5090 上沒有同 seed、同設定的 DDPO s42 200 輪。可用的參照有兩個：
- (a) 正式 Expr4 DDPO u200：s42，在 5070 Ti 上訓練，由 X01 在 5090 生成。訓練卡不同。
- (b) `T01`、`T02`：5090，但 seed 為 s43／s44。seed 不同。

兩者都只能作為描述性比較。

**2. 複驗規則中「相鄰既有格」的定義。**

| 本波的格 | 相鄰既有格 |
| --- | --- |
| DDPO 1e-4 | `P2_DDPO_lr3e4`（s42，5090） |
| DDPO 4e-5 | 本波的 DDPO 1e-4 格；若它 FAIL，改用 3e-4 |
| NFT 6e-4 weak | 1686（`P2_Q4_modern_base_s42`） |
| NFT 6e-4 strong | `P2_Q4_modern_highstrong_s42` |

**3. 矩陣補列。**
- `T06`：legacy runner，NFT 4e-5，c=1e-4，s42。
- 表中 1e-4 與 6e-4 的 `T01`–`T04` 屬於 s43／s44。

**4. 依賴。** 兩個 NFT 6e-4 臂少了範本中的 `T06` 與 `P2_Q4_modern_base_s42` 兩項依賴。兩者早已是 PASS，實際上沒有影響。
