# Phase III 增量交接給 Codex(2026-12-13 23:10)

Claude 本機 Phase III。Codex 仍是唯一正式 executor;這裡沒有套用任何 patch,也沒有操作實驗室 GPU、正式 ledger 或 snapshot,沒有讀 prompts 301–600。合成結果一律標為 SYNTHETIC,不是 ACE-Step 的結果。

合成 screen 2/3 仍在跑,由脫離 session 的 supervisor 管理(`RUNNER.md`);預計 12/14 01:00 前後完成。本交接只放**已驗收**的內容。

## 1. 最值得 Codex 驗證的 3 個候選(依「能改變下一輪實驗決策」排序)

### 候選 1:A6 + pooled std,λ 依有效強度重新對齊

依據:
- **理論**(`results/POOLED_STD.md`,命題 P1,MC 吻合到 3–4 位):
  - 有效 λ 膨脹 κ = ν/(ν − 1),group std 為 1.5,pooled(B = 8)為 1.0435;
  - 整段 advantage 的 RMS 兩者都恆為 1;
  - local 超額峰度從 ∞ 降到 0.3。
- **真實 reward**(1,104 組):
  - local 超額峰度 43 → 4–7,λ = 1 的飽和比例減半;
  - prompt 尺度異質 τ̂ = 0.076,屬於 SNR 不會下降的區域。
- **合成**:A3_pool 比 A3 高 0.005–0.008(四個環境),A6_pool 與 A6 相當。

最小實驗:
- A3 vs A3_pool,隔離「換尺度」本身的效果;
- A6 λ vs A6_pool 1.4λ:用期望與 clip 後 RMS 對齊,真實 1.33–1.51,理論 1.44;
- 每臂記錄 local credit RMS、presaturation 與當批 τ̂。

**注意**:A6_pool 若用相同名目 λ,local 實際弱了約 1.4 倍,不是公平比較。

### 候選 2:非零下限,以有效 λ 標定;不做每批 adaptive λ

依據:
- **合成**:退火到 0 **在無偏環境也會掉** 0.007–0.025(切換後 jitter 上升);下限 0.25 只掉 0.002–0.006(`results/SYNTH_RESULTS.md`)。
- **MC**(`results/mc/ADAPTIVE_LAMBDA.md`):每批 plug-in λ̂ 的 10–90% 區間橫跨 0.01–1,25–57% 卡在 1;平均 20 批後才集中,而且偏向 proxy 的 λ*_R(K2-c)。
- **理論**:
  - K1-c:reward 統計量選不出 λ;
  - M1:偏差局部化時,λ_rob 隨偏差上界下降;
  - D1(啟發式):平衡位移 ∝ local 平均梯度。

對 Codex 目前計畫的意義:
- 支持「固定 0.25」與「1 → 0.25 knots」兩臂,不支持退火到 0 或每批 adaptive。
- 名目值要換算:group std 的 0.25 等於固定尺度 0.375、等於 pooled 0.36。

### 候選 3:`local_only` 尾段 local 縮放(偏差防護,證據較弱)

依據:
- **patch** `patches/reward_time_weights_v2.py` 的 `local_only` 模式:R_i 與整段 advantage 與 vendor 完全相同,只把 local credit 乘 v_t 後重新加權投影;λ = 0 時等於 A3。
- **真實資料**:A6 local credit 有 50%(L2)落在最後 6 秒,排列對照 17%(6/6 組,p = 0.016)。
- **合成**:真品質不變。
  - λ = 1:E3 0.935 vs 0.932;
  - λ = 0.05:0.905 vs 0.906;
  - 尾段響度略降:1.232 vs 1.246、1.189 vs 1.197。
  - 偏差強度 2 的 A6 對照還在跑。

驗收條件:
- 用獨立評估器(Audiobox/MuQ/CLAP)的逐秒或尾段分數,不能只看 RM。
- 若尾段 RM 升幅下降、而獨立評估器的尾段分數不降,才算有效。

### 診斷(給候選 2 定 λ 用)

同一 prompt 的 cross-fit 局部性比 ℒ̂。跨 prompt 的版本在真實資料不可估,見 `results/REAL_GRADIENTS.md` 第 5 節。

## 2. 數學(`math/MATH_PHASE3.md`;已經過獨立 MC 與獨立審查,錯誤都已更正)

| 命題 | 內容 | 狀態 |
|---|---|---|
| N1 | 一階 NFT 梯度是 credit 加權的 flow matching(β 抵消) | 證明;autograd 誤差 2.8e-17 |
| K1 | E[ĝ_λ] = (1 − λ)μ_0 + λD;逐秒局部時只縮放,否則轉方向;方向偏差 λ(D − ℒμ_0) | 證明 + MC(40 個 χ² 檢定) |
| K1-c | reward 聯合分布相同,但 λ = 1 的期望梯度可以一個 10.9、一個 0 | 構造性反例 + MC |
| K2 | λ* = (bc − ad)/(ae − bd),**只在 ae − bd > 0 時是上升解**;要用曲率度量 | 證明(第 4 步已更正) |
| K2-c | 不跨極點 β = e/d 時,λ* 對 β 不減 → proxy 估的 λ* 偏大 | 證明 + MC |
| M1 | 偏差暴露比遞增時,λ_rob 對 ε 不增(趨於 0 還需 B̃'(0) > 0) | 證明(Topkis) |
| K3/K4 | local 只作用在時間專屬子空間;全域潛變數下 λ 無期望效果 | 證明 |
| R1 | κ_G = (G − 1)/(G − 2);local 為 t₃;\|a\| ≤ √(G − 1) | 證明 + MC(初稿 G/(G − 2) 錯誤,已更正) |
| P1(新) | pooled:κ = ν/(ν − 1),RMS² 倍數 n/(ν − 2),峰度 6/(ν − 4) | 證明 + MC |
| C1/C2 | clip 增益 2Φ(L/σ) − 1,只在各秒變異相同時方向均勻 | 條件下成立 |
| A1/A2 | 「Adam 額外放大局部偏差」**被否證**(SGD ×2.64 > Adam ×1.66) | 否證 |
| D1 | 參考正則的平衡位移 −H⁻¹m_b/(2κ_ref) | 啟發式(初稿量綱錯) |

## 3. 真實資料(開發資料與 Codex 已封存的梯度;唯讀)

1. **重尾**(`results/REAL_CREDIT_TAILS.md`):
   - group std 下 local 超額峰度 42–44,pooled 下 3.9–7.1;
   - 最大 |local| 從 36–42 降到 10–12。
2. **梯度尾段集中**(`results/REAL_GRADIENTS.md`,init checkpoint,6 組 × 4):
   - 尾段佔比依 credit L2 → 輸出空間 → 參數空間:A6 為 0.50 → 0.36 → 0.57,排列對照為 0.17 → 0.10 → 0.28;A6 > 對照 6/6,p = 0.016。
   - 差距在 credit 層級就已存在;輸出到參數的 +0.19 對照也有,**不是 A6 特有的放大**。
   - cos(body, tail) 為 −0.05。
   - 這是梯度幾何的描述,**不是因果證據**。
   - 初版「梯度層級放大」的說法撤回:用了 L1 credit 對 L2 能量。
3. **槓桿** ‖g_loc‖/‖g_glob‖:init 0.62 → 晚期 0.075。合成模型是 1.1–1.7,所以合成的 λ ≈ 0.05 對應真實晚期的 λ = 1。

## 4. 合成結果(SYNTHETIC;`results/SYNTH_RESULTS.md`、`results/SYNTH_TABLE.md`)

- A6 在所有環境都比 A3 快,A3 lr × 4 也追不上。
- **對齊真實槓桿的 λ = 0.05 仍比 A3 高 0.012–0.026**(3 seeds,±0.003)。
- 退火到 0 會掉,非零下限幾乎不掉。
- 1,500 次更新、偏差強度 1–2 下,**沒有重現**「proxy 升、真品質降」,所以這裡不能下「A6 不會放大偏差」的結論。
- 3,000 次更新的長訓練與偏差劑量對照在 screen 2 後段,尚未完成。

## 5. Patch(未套用;`patches/`;測試由 Claude 重跑:28/28、24/24、diff 9/9)

1. **`weighted_projection.py`**:異質時間質量下的精確加權 double-centering,行列殘差 ≤ 1.2e-14。
   - 舊方法的質量加權行殘差中位是 0.50(PNstable 為 0.48)。
   - box 可行的充要條件是 max|a_i| ≤ L。
   - 質量加權的行約束 ≠ `joint_projection` 的未加權行和;目前 `train.py` 同組共用 frame_mass,所以差異只來自 mask。
2. **`reward_time_weights_v2.py`**:`aggregation_only`、`local_only`、`scaled` 三種模式。
   - 分母 30 vs 25.5:等長 clip 時只差 ε 的處理,有 mask 時才不同。

## 6. 獨立驗收

- MC(`results/mc/MC_VERIFICATION.md`)與 Opus 獨立審查(`results/INDEPENDENT_REVIEW_P3.md`):1 項高嚴重度、10 項中嚴重度,全部已修正並記錄。
- pooled 理論、adaptive λ MC 與三層梯度分解是 19:00 之後新增的,**還沒有第二個獨立驗收者**:數值已用 MC 或精確檢定自查。

## 7. 運算持久化(`RUNNER.md`)

- 20:00 前 session 中斷會殺掉背景實驗。現在改用 WMI 啟動、脫離 session 程序樹的 supervisor,並有逐 50 次更新的 checkpoint 與 heartbeat。
- 驗證:
  - 強制停止啟動它的 shell 後,程序仍續跑;
  - checkpoint 續跑與不中斷版本逐位相同;
  - 21–23 點 Claude 用量暫停期間,supervisor 持續運算。
- 另一個問題:隱藏的背景程序被 Windows 11 power throttling 放到效率核心,速度掉 4–6 倍。已對本機實驗程序關閉這項節流,新 run 啟動時會自動關閉。

## 8. 限制與未完成

- screen 2(65/115)、screen 3(15/28)仍在跑。長訓練、偏差劑量、seed 1/2 核心臂完成後再分析。
- 合成真品質是逐 bin 局部的,沒有跨秒音樂結構。
- 真實梯度只有 init checkpoint、6 組。
- pooled 的真實訓練效果需要 Codex 驗證。
