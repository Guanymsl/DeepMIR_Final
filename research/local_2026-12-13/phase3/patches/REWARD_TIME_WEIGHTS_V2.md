# Reward time weights v2:質量一致版(Phase III 候選 patch,未套用)

**結果:PASS(`test_reward_time_weights_v2.py` 24/24;`check_diffs.py` 9/9)。** 主要結論:

- **0.85/1.00 偏差消失**:raw reward 為常數時,global advantage 與 local credit 對每種 mask/長度/mass 都是 0(540 例,≤ 5.3e-11)。
- **full 等長時與 Phase II 相同**,唯一差別是 ε。把 ε 換成 ε/κ 就逐位相同(720 例,差 6.0e-15)。
- **v ≡ 1 時等於 vendor `double_centered`**(差 3.4e-13)。
- **`aggregation_only` 不會降低尾段 credit**:λ=1 時尾/頭 credit 離散度比 0.963,vendor A6 是 0.990;`scaled` 是 0.247,`local_only` 是 0.321。
- **一個設計決策**:任務原式 ℓ = v r/κ_i − R_i 在一般 mask 下會把 reward 水平洩漏進 local credit,所以改用以 R̄ 置中的版本(§3)。

## 1. 三個概念分開;四個模式各改哪一項

(a) global aggregation:R_i 怎麼算。(b) local credit scaling:每個 bin 的 credit 怎麼縮放。(c) temporal mass q_it:frame 比例,也就是 loss 中的權重。

| `local_mode` | (a) R_i | (b) local credit | (c) q_it |
|---|---|---|---|
| `scaled`(預設,完整 v2) | Σ q v r / κ_i | ℓ⁰ = v_t (r − R̄)/κ_i − (R_i − R̄) | 不變 |
| `aggregation_only` | Σ q v r / κ_i | ℓ⁰ = r − R_i(不縮放) | 不變 |
| `local_only`(協調者追加) | vendor:Σ q r(v 不用) | P(v_t · P((r − R_i)/(s+ε))) | 不變 |
| `scaled_literal`(僅供對照) | Σ q v r / κ_i | ℓ⁰ = v_t r/κ_i − R_i(會洩漏) | 不變 |

κ_i = Σ_t q_it v_t,R̄ = mean_i R_i,s = R 的母體 std,P = `weighted_projection`(q 同列時就是 double centering)。之後 a = ag + λ·P(ℓ⁰/(s+ε)),mapping 為 clip 或 box(與 `credit_weights_weighted` 相同)。四個模式都不改 (c)。

vendor(A3/A6)、`aggregation_only`、`local_only`、`scaled` 正好構成 (a) × (b) 的 2×2。v_t 依 bin 的絕對起始時間定義(與 Phase II 相同)。full 30 秒、24 秒/0.25 尾段時 κ = 25.5/30 = 0.85,R 就是「分母 25.5」的正規化分數。

## 2. 列均值自動為 0

scaled:Σ_t q_it ℓ⁰_it = (Σ q v r − R̄κ_i)/κ_i − (R_i − R̄) = R_i − R̄ − R_i + R̄ = 0。其他模式之後都接 P,所以列、行約束都精確成立(異質 mask/mass 192 組,≤ 7.2e-16;`local_only` 270 組,≤ 2.7e-15)。

## 3. 設計決策:原式 ℓ = v r/κ_i − R_i 不採用

原式 − scaled = R̄(v_t/κ_i − 1)。

- κ_i 全相同時(full mask + 共用 mass),這一項只依賴 t,屬於 N = {μ_i + ν_t},會被 P 消掉,兩者相同。
- κ_i 不同、而且共享的 bin 上 v 不同時(缺頭、不等長、逐曲 mass),這一項是乘積形,投影後仍留著,而且與 reward 水平 R̄ 成正比。實測結果:
  - 常數 reward 時 |local| 很大,例如 uniform mass、尾段 v 下,缺頭 2.04e3、不等長 7.72e3。原因是 s = 0,洩漏量被 1/ε 放大。
  - 不是 shift invariant:r → r + 3.3 讓 w 最多變 0.712。
- 只缺尾段的 0.85/1.00 情境中,原式恰好為 0(9.1e-13),因為共享 bin 的 v 全是 1。但只要 v 不是兩段式(隨機 v 時 1.44e4),或缺的是頭,就會失效。

## 4. 證明與實測

**(1) 常數 reward ⇒ 全 0。** R_i = Σ q v c/κ_i = c,與 mask 無關 ⇒ ag = 0。scaled 的 ℓ⁰ = v(c − c)/κ_i − 0 = 0;另兩個模式的 r − R_i = 0。實測 540 例(G∈{2,4,8}、T∈{5,30}、5 種 mask × 3 種 mass × 2 種 v × 3 個常數)≤ 5.3e-11(殘值來自捨入,s = 0 時被 1/ε 放大)。

0.85/1.00 情境(偶數列 full、奇數列缺最後 6 秒,raw reward 全為 1):

| | R | a | w |
|---|---|---|---|
| Phase II | [0.85, 1.00] | ∓0.9987 | ∈ [0.320, 0.600] |
| v2 | [1, 1](κ = [0.85, 1.00]) | 0 | 0.5 |

G=2 與 G=4 都是如此。

**(2) full 等長 ⇒ 與 Phase II 只差 ε。** q 共用時 κ_i = κ。令 R' = Σ q v r(Phase II 分數,q 均勻時就是「分母 30」),則 R = R'/κ,s = s'/κ。
- global:(R − R̄)/(s + ε) = (R' − R̄')/(s' + κε)。
- local:ℓ⁰ = (r' − R')/κ − R̄(v/κ − 1)。後一項只依賴 t,被 P 消去;q 共用時 P = DC。所以 local = DC(r' − R')/(s' + κε)。

Phase II 的結果是同一式,只是分母用 ε 而不是 κε。因此 v2 取 ε' = ε/κ 時與 Phase II 逐位相同(720 例,6.0e-15)。預設 ε 下的差異(G=4,T=30,各 200 組):

| 逐秒 reward sd | max\|Δw\| 中位 | max\|Δw\| 最大 | 預測相對 advantage 變化 (1−κ)ε/(s'+κε) 中位 |
|---|---|---|---|
| 1 | 5.8e-5 | 2.2e-4 | 1.2e-4 |
| 0.1 | 5.8e-4 | 2.1e-3 | 1.2e-3 |
| 0.01 | 5.3e-3 | 1.7e-2 | 1.1e-2 |
| 0.001 | 3.2e-2 | 5.5e-2 | 7.1e-2 |

**(3) 尺度與平移不變。**
- r → c·r:ε = 0 時精確成立(c ∈ {1e-3, 7, 1e3},異質 mask/mass,3 個模式,≤ 2.9e-15)。
- r → r + b:預設 ε 下也精確成立(≤ 4.2e-14)。
- 預設 ε 下的尺度變化:c = 1e-3 時 w 最多變 0.46。單位 sd 的逐秒 reward 給出 s 中位數 0.19(實測),乘上 1e-3 後與 ε = 1e-4 同量級。c = 7 時 4.7e-3,c = 1e3 時 5.5e-3。這是 vendor ε 本身的性質,不是 v2 特有的。

**(4) v ≡ 1 ⇒ vendor。** κ = 1,R 與 vendor 相同,ℓ⁰ = r − R_i,而 q 共用時 P = DC。實測:四個模式 vs vendor `credit_weights(double_centered)` 120 組,≤ 3.4e-13。任意 mask/mass 下,v ≡ 1 時等於 `credit_weights_weighted`(2.2e-15)。

**(5) `aggregation_only` 不降低尾段 credit。** R^v_i 只是列常數,屬於 N,所以 P(r − R^v) = P(r)。local 的方向與 v 無關(local·(s_v+ε) = vendor local·(s_1+ε),差 1.3e-15)。λ=1、full mask 時:

  c_it = (r_it − r̄_t)/s_v + [(R^v_i − R̄^v) − (R^1_i − R̄^1)]/s_v

所以尾段仍拿到完整的 A6 credit (r − r̄_t)/s。v 只平移每首的水平(列內常數,實測離散 1.2e-14)。對照:`scaled` 在 λ=1 時 c_it = v_t (r_it − r̄_t)/(κ s),逐位成立(1.1e-14)。

尾/頭的 per-bin credit 離散度 RMS(a_it − mean_j a_jt),λ=1,G=8,T=30,iid reward,200 組,中位 [最小, 最大]:

| | 中位 | [最小, 最大] |
|---|---|---|
| vendor A6 | 0.990 | [0.691, 1.313] |
| `aggregation_only` | 0.963 | [0.678, 1.269] |
| `scaled` | 0.247 | [0.173, 0.328] |
| `local_only` | 0.321 | [0.194, 0.542] |

`local_only` 保留了 a_i 的離散度,所以比值高於 `scaled`。

**`local_only` 的額外檢查。**
- R 與 global advantage 與 vendor 相同,對任意 v/mask/mass 都成立(270 組,差 0.0)。
- λ=0 時等於 A3(vendor `standard`,差 0.0)。
- v ≡ 1 時等於 vendor `double_centered`(3.6e-15)。

## 5. 接入方式(只是說明,未產生 train.py diff)

- `scripts/train.py` 拿掉 Phase II 的 `apply_reward_time_weights(r, ...)`,改為逐 prompt 呼叫 `credit_weights_time_weighted(r[b], v, mask[b], mass[b], strength=λ, adv_clip=..., mapping=..., local_mode=...)`。v 可用 Phase II 的 `time_weights(spec, bins, bin_seconds, duration)` 產生。
- 順序差異:Phase II 在 reward noise/smoothing **之前**乘 v;v2 在 credit 內部,也就是 noise/smoothing **之後**。
- 限制:
  - 只實作 group std;`batch_credit_weights` 的共用 std 沒做。
  - normalization 只支援 global:full 等長時 v-縮放後的逐位置 std = v_t/κ × 原 std,PN 會把 v_t 抵消掉。
- 評估端:full clip 時 R 就是 Phase II 的正規化分數(分母 25.5)。有 mask 時就是本式的推廣。

## 6. 檔案

- `reward_time_weights_v2.py`:`credit_weights_time_weighted`、`TIME_LOCAL_MODES`。依賴 `weighted_projection.py`。
- `reward_time_weights_v2.diff`:**疊在** `weighted_projection.diff` 之上,在 `# >>> P3 weighted` 之後加 `# >>> P3 time weights` 區塊。單獨套用會失敗;依序套用則 `git apply --check` 通過。暫存複本上的套用結果與 standalone 模組逐位相同(`check_diffs.py`)。
- `test_reward_time_weights_v2.py`(輸出存於 `test_reward_time_weights_v2.log`)。
