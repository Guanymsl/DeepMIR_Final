# 真實紀錄 reward 的 credit 重尾檢查

**結論。** 真實訓練 reward 上,group std 讓 A6 的 local credit 出現極重的尾巴。換成 pooled std 後,超額峰度從 42–44 降到 3.9–7.1,飽和比例減半。訊號斜率 κ̂ = 1.36–1.41,與高斯 null 的 1.39–1.44 在抽樣誤差內(SD ≈ 0.04);理論值 1.5 是 σ 真正固定時的數字。null 偏低是因為 pooled σ 含當組本身(不含當組時回到 1.501,獨立審查重現)。κ̂ 不能用來推論 R 相依部分 β²。

## 資料與方法

**資料。** Phase II 的 `p0_posnorm.groups()`,唯讀重用:
- 2560 A3/A6/A6_perm 的訓練紀錄,early 與 late 更新,共 1,104 組(early 368、late 736;初稿誤寫 1,472,獨立審查更正);
- 每組 G = 4、30 秒,開發資料。
- 這只是 credit 的離線重播:不訓練、不讀音檔、不碰保留集。

**pooled std 的算法。** 同 run、同階段每 8 組為一批,取 batch_centered std,與 `batch_credit_weights(std="batch_centered")` 相同。

**高斯 null。** 用同形狀的 i.i.d. N(0, 1) 取代 reward,批次方式不變,再跑同一組統計。

**程式與原始輸出。**
- `scripts/real_credit_tails.py`(`--null` 跑高斯對照)
- `results/real_credit_tails.json`、`results/real_credit_tails_null.json`

## 結果

| 量 | 真實 early | 真實 late | null early | null late |
|---|---|---|---|---|
| 組數 | 368 | 736 | 368 | 736 |
| s/σ_pool 的 5% / 50% / 95% 分位 | 0.32 / 0.92 / 1.54 | 0.36 / 0.87 / 1.63 | | |
| s < 0.5σ_pool 的組比例 | 11.1% | 12.5% | | |
| local 超額峰度,group std | **43.7** | **42.0** | 19.3 | 15.8 |
| local 超額峰度,pooled std | 3.87 | 7.06 | 0.21 | 0.30 |
| 最大 \|local\|,group / pooled | 36.5 / 9.7 | 42.4 / 12.4 | | |
| 最大 \|a\|,group / pooled | 1.73 / 2.87 | 1.73 / 3.78 | | |
| λ = 1 飽和比例,group / pooled | 2.3% / 1.0% | 1.6% / 0.5% | 40% / 34% | 43% / 37% |
| 訊號斜率 κ̂(local 斜率 / global 斜率) | 1.355 | 1.410 | 1.442 | 1.391 |
| 尾段 \|local\| 佔比(跨組加總),group / pooled | 35.4% / 35.1% | 31.4% / 31.3% | 20.1% / 20.1% | 20.1% / 19.9% |
| local 分子對全曲偏差的 R²(平均) | 8.3% | 1.2% | 0.1% | 0.0% |

## 解讀

- **group std 下的重尾確實存在,而且比高斯 null 更重。**
  - 原因是 t₃ 機制(命題 R1-vi),加上真實 reward 本身非高斯(截斷、靜音事件)。
  - 整段 advantage 被 √3 = 1.73 界住,local 沒有這個上界。
- **pooled std 去掉了大部分重尾。**
  - 代價是整段 advantage 不再有界:最大值 2.9–3.8,但仍小於 L = 5。
  - 真實資料的飽和比例反而下降。
- **κ̂ 接近 null。**
  - local 分子與全曲偏差幾乎無關(R² 1–8%),所以獨立部分的放大適用。
  - 理論值 1.5(固定 σ)和 null 的 1.39–1.44 之間有差距,原因是 pooled σ 含當組本身(權重 1/8)。
  - 這只是 credit 權重,真正的梯度權重還要乘上逐秒方向(命題 K3)。
- **尾段 credit 佔比不受尺度選擇影響**(35% vs 35%)。
  - 換成 pooled std 改的是重尾與有效 λ,不會改變 A6 把三成以上 local credit 放在尾段的事實。
  - 要降低尾段集中度,需要 reward 權重(reward_time_weights)或 credit 對尾段的縮放,不是換尺度。

## 補充:prompt 間的 reward 尺度異質性 τ(19:00)

**為什麼要量。** 獨立 MC(S1-4)發現,prompt 間尺度異質時 pooled/running std 的梯度 SNR 會崩:
- τ = 1:group 19.5、pooled 9.0、running 7.4;
- 同質時:running 22.5 ≈ oracle 22.8 > pooled 20.5 > group 19.4。

所以 pooled std 是否值得換,取決於真實資料的 τ。

**方法。**
- 模型:s_b = σ_b·√(χ²_3/4),log σ_b ~ N(m, τ²)。
- 用 Var(log s) − ¼ψ₁(3/2) 估 τ²,並先扣掉每個 run/階段的平均,避免尺度隨訓練漂移被算成異質性。
- 程式 `scripts/real_sigma_heterogeneity.py`,輸出 `results/real_sigma_heterogeneity.json`。

| | Var(log s) | χ² 部分 | τ̂ |
|---|---|---|---|
| 真實(1,104 組) | 0.2395 | 0.2337 | **0.076** |
| 高斯 null(同形狀) | 0.2361 | 0.2337 | 0.049(估計量的雜訊底) |

**結論。**
- 真實 prompt 間的尺度異質性很小(τ ≈ 0.05–0.08),落在 MC 的同質區,遠離 τ = 0.5–1 的崩潰區。
- s/σ_pool 的分位數(0.32 / 0.92 / 1.54)也幾乎等於同質高斯 G = 4 的理論值(0.34 / 0.89 / 1.61)。
- 所以在目前的 reward 下,pooled 或 lagged running std 預期能同時去掉重尾,又不損失 SNR。
- 若 reward 換了(新 RM、rubric),要重新量 τ。
