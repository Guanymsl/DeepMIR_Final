# Wave 25l 預註冊：自適應 reference 控制器（2026-12-20 約 13:10 台灣時間）

資料仍限 D100 開發集，最終保留集維持凍結。GQ 門檻不變。本文件在任何 25l 訓練結果產生前凍結。

## 依據

- **B3 跨 seed（第 5 節，`PHASE2_INCREMENT_2026-12-20.md`）：** 正式 c=1e-4 在三個 seed 都等同不存在。c=1 的作用隨 drift 增大；以 c=1 訓練的 run 會自我限制。
- **Q4：** 固定 c=1 讓 FAD／KL 回到 Base 附近，M3 +.09～+.30，但沒有獨立品質改善。
- **T33（對偶，δ=.05，c0=1e-4）：** 到第 187 輪 c 都停在下界，作用太晚。
- **drift 資料：** D = `reference_deviation`，20 輪移動平均，資料存於 `drift_data.json`，不進 repo。
  - c=1 run 第 100–200 輪移動平均的中位數：s42 6.10e-4、s43 6.06e-4、s44 3.97e-4，取 δ_main = 6.06e-4。
  - 弱 reference 的 run 在第 46–92 輪超過 δ_main；第 200 輪時 drift 為 8e-3 到 .47。
  - 逐輪雜訊（相對 20 輪移動平均的 log-sd）為 .30–.81；bf16 底噪約 1.5e-4。
- **假說：** 讓 reference 係數隨 drift 調整——drift 小時放寬，drift 接近目標時加強——可以在品質不劣於 Base 的前提下，取得高於固定 c=1 的 M3，甚至帶來獨立的品質改善。

## 程式

`ext/train_variant.py` 的 `adaptive_reference` 新增三種控制器，只限 NFT：

- **dual（乘法）：** c ← c·exp(rate·e)。
- **pi（log 域 PI）：** log c ← log c + k_i·e_n + k_p·(e_n − e_{n−1})，再夾在界限內。
- **proportional（比例）：** c = c0 + gain·max(0, e)。

符號與狀態：

- e_n = (D̄_n − δ)/δ，D̄ 是最近 `window` 輪 D 的平均；`update_every` 控制每幾輪更新一次。
- 控制器狀態隨 checkpoint 保存並在 resume 時還原。

向後相容：

- 只給 `delta` 時完全等同舊行為。T33 指紋 `14621412` 與 91 個既有 YAML 的指紋都不變，有測試釘住。

## 項目（s42、200 輪、正式 LR 1e-4）

**共同設定：**

- window = 10，update_every = 1，hi = 10；
- pi：c0 = 1、lo = .01、k_i = .05、k_p = .3；
- dual：c0 = 1、lo = .01、rate = .1；
- proportional：c0 = lo = .01、gain = 1，也就是 D = 2δ 時 c ≈ 1。

| ID | 卡 | 控制器 | δ | 問題 |
| --- | --- | --- | --- | --- |
| `P2_AR_hook_smoke` | 5090 | 三種各 3 輪，含 resume | 1.2e-3 | 真模型煙霧測試，不是結果 |
| `P2_AR_pi_d12_s42` | 5090 | pi | 1.2e-3 | 控制器比較 |
| `P2_AR_dual_d12_s42` | 5090 | dual | 1.2e-3 | 控制器比較 |
| `P2_AR_prop_d12_s42` | 5090 | proportional | 1.2e-3 | 控制器比較 |
| `P2_WS2_strong_s42_u200` | 5070 Ti | 固定 c=1 | — | ws2 同卡 baseline（YAML 為 25i 既有、未排程） |
| `P2_AR_WS2_pi_d06_s42` | 5070 Ti | pi | 6.06e-4 | drift 目標劑量 |
| `P2_AR_WS2_pi_d24_s42` | 5070 Ti | pi | 2.4e-3 | drift 目標劑量 |

**同卡比較對象：**

- 5090：Base `X01_cfg_1v7`；固定 c=1 `P2_Q4_modern_highstrong_s42`；弱 reference `P2_Q4_modern_base_s42` 加 25k 的兩次重跑。
- 5070 Ti：Base `P2_WS2_recover_X01b`；固定 c=1 為上表新增的 baseline；弱 reference 為 R01、控制臂、25k 的 rep3。

## 判定（單一 seed 為篩選，不是確認）

1. **GQ（主要）：** 對同卡 Base 判定，CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL 上界 ≤ +.05，且至少一項獨立改善。
2. **對固定 c=1（次要）：** 同卡配對的 ΔM3 與 ΔFAD、ΔKL。25k 給出卡內 run 間標準差後，以它判讀單一 seed 差異。
3. **晉級到 s43／s44 複驗與 400 輪：** 符合以下任一條件即晉級。晉級臂在後續波次部署，並另做 B3 式的梯度與 AdamW 位移分解，比較固定與動態 reference。
   - GQ 通過；
   - 對 Base 非劣，且 M3 比固定 c=1 高 ≥ .10，FAD 點估計不高於固定 c=1。
4. **一律報告：** c 與 D̄ 的逐輪軌跡、每個 checkpoint 的 val M3，以及控制器是否振盪（第 100–200 輪 c 的最大／最小值比）。
5. **不晉級的情況：** 沒有任何臂晉級時，本方向記為否定結果，不擴大 seed 重試同一組參數。之後若修改控制器參數，必須另立預註冊。
