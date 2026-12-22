# XM DDPO 的 eps 假說預註冊（寫於任何 XM 結果存在之前）

本檔只含預測，commit 之後不改。結果計分另寫在 MATH_RESULTS.md。git 的 commit 時間由作者機器產生，所以本檔 commit 後應由主 session 立即推到遠端，以取得伺服器時間戳。

## 0. XM 結果不存在的檢查紀錄

- **2026-12-22T11:31:43Z（叢集時鐘），唯讀檢查。** 方法：一次 ssh，只列目錄名與 checkpoint 目錄數，不讀任何檔案內容。
  - 實驗目錄 `ext/P2_XM_*`：0 個。
  - `ext/P2X_REG_*`：0 個。
  - 排程佇列中沒有名稱含 XM 或 REG 的 job。
- **本機報告表。** `notes/final_inventory_20261222/data/report_latest_20261221T165104Z/tables/xm_cross_matched.csv` 共 6 列（NFT／DDPO × s42–44）。
  - 每列的 `state` 都是 `NOT_STARTED`。
  - `LoRA_D_final` 與 `abs_M3` 欄都是空的。只檢查了是否為空，沒有看其他欄的值。
- **既有 probe 輸出。** `real/data/adam_state_probe.json`（約 11:05Z 產生）的 run 清單中沒有任何 XM run。

## 1. 設定與量

- **XM DDPO 的設定。**
  - 對象：s42、s43、s44（`expr4/ext/experiments/P2_XM_ddpo_b903em6_s4x.yaml`）。
  - `kl_beta` = 9.03e-4，是 formal（.04）的 1/44.3。
  - 其餘與 formal DDPO 相同：η 6e-4，200 次更新，AdamW (.9, .999)，eps 1e-8，wd .01，LoRA r8，$N$ = 5,505,024，同 seed 共用 $\theta_0$。
- **【模擬】AdamW 白雜訊地板。**
  - $d_n=\sqrt{c_n\eta^2TN}=20.25$，其中 $c_n(200)=1.035$。
  - 這個 MC 的梯度尺度是 1e-6、eps 是 1e-8，所以 $c_n$ 本身已含 eps 收縮 $\phi_{MC}=(1/1.01)^2=.980$。
- **量測方式。** 以既有的 `real/drift_geometry.py` 與 `real/adam_state_probe.py` 量測，定義不變，r200：

| 量 | 定義 | formal 參考值 |
|---|---|---|
| $d$ | $\lVert\theta_{200}-\theta_0\rVert$（LoRA 參數空間） | s42／s43／s44 = 17.61／17.50／17.65 |
| $R$ | $d^2/d_n^2$ | .756／.747／.760 |
| $\Phi$ | r50、r100、r150、r200 的 $E_i[\phi_i]$ 平均，$\phi_i=(\sqrt{\hat v_i}/(\sqrt{\hat v_i}+\epsilon))^2$ | .751／.755／.762 |
| $P_\epsilon$ | $\Phi/.980$（eps 假說預測的 $R$） | .766／.770／.777 |
| $\rho$ | $R/P_\epsilon$（殘差比） | .987／.970／.977（1.5 DDPO 全部 6 個 run：.962–.994；跨卡 replicate R04 .988，與 formal s42 相差 .001） |
| $\hat\kappa$ | $.181\,E_i[\sqrt{\phi_i}]$（r200，純雜訊下 $\bar\kappa$ 的點預測） | 約 .161（以分位數內插估計） |
| $f_{10}$ | r200 時 $\sqrt{\hat v}<10\epsilon$ 的座標比例 | 40.5–42.8% |

（formal 數值取自 `expr4/math_analysis/results/q1_ladder.json`：`data` 與 L3b 欄；$P_\epsilon$、$\rho$ 依 Rev 2 N1 的 .980 校正。）

## 2. 預測

**H_eps（eps＋AdamW 雜訊；KL 的額外收縮約 ≤ 4%）。**

- (a)【主要】殘差比與 formal 的 .96–.99 相差 ≤ .03，即 $\rho_{XM}\in[.93,\,1.02]$。
- (b) $R_{XM}$ 與自身 $P_\epsilon$ 相差 ≤ 5%，即 $\rho_{XM}\in[.95,\,1.05]$。這一條較粗，只是一致性檢查。
- (c) 若 $\Phi_{XM}$ 與同 seed formal 相差 ≤ 5%，則 $d_{XM}\in[16.9,\,18.4]$（對應 $R\in[.696,\,.825]$）。
- (d)【假說，附加】
  - 前提假設：KL 梯度與 policy 梯度在每個座標上不相關。
  - 在此前提下，拿掉大部分 KL 梯度只會降低 $\hat v$。所以 $\Phi_{XM}\le\Phi_{formal}+.02$、$f_{10,XM}\ge f_{10,formal}-2$ 個百分點，同 seed 的 $d_{XM}\le1.03\,d_{formal}$。
  - (d) 不成立時，只否證這個前提，不否證 (a)。
- (e)【只報告，不判定】
  - $\bar\kappa_{XM}\in[.97,\,1.40]\times\hat\kappa_{XM}$，這是 formal 實測／點預測的範圍。
  - 若 $\Phi$ 與 formal 相近，約為 [.155, .225]。
  - KL 假說對 $\bar\kappa$ 沒有不同的預測，所以這一條不能分辨兩者。

**H_KL（KL 拉力主導那 24% 的收縮；Q2-pre 原有預測）。**

- $d_{XM}\in[19.5,\,21.9]$（$R\in[.93,\,1.17]$），且 $\rho_{XM}\ge1.20$。

## 3. 判定規則（每個 seed 各自判定，以 3 個 seed 中的多數為準）

| $\rho_{XM}$（≥ 2/3 seed） | 判讀 |
|---|---|
| [.93, 1.02] | H_eps 支持；KL 的額外收縮 ≤ 約 3% |
| (1.02, 1.10] | 部分：eps 仍是主要因素，β 相關的拉力另有約 2–10% |
| (1.10, 1.20) | H_eps 不足：≥ 10% 來自 β 相關的拉力；H_KL 也未達門檻 |
| ≥ 1.20，且 $d\in[19.5,21.9]$ | H_KL 支持；H_eps 被否證 |
| < .93 | 還有 eps 以外、與 β 無關的額外收縮；H_eps 不完整（方向與 KL 相反） |

- (c) 與 (d) 是次要的。它們不改變上表的判讀，只標記前提是否成立。
- 若只有 2 個 seed 完成，需 2/2 一致才判定；否則標「待決」。
- XM 與 REG 的 checkpoint 在本檔推到遠端之前不讀。之後的 `adam_state_probe.py` 執行會明確排除 XM／REG，直到計分步驟。
