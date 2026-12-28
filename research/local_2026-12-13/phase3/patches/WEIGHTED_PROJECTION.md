# q 加權投影:PN / double centering 的一般化(Phase III 候選 patch,未套用)

**結果:PASS(`test_weighted_projection.py` 28/28;`check_diffs.py` 9/9)。** 對 local credit 做 q 加權最小 L2 修正,投影到「q 加權列均值 = 0、q 加權行和 = 0」的子空間。直接解線性系統與交替投影一致(最大差 2.4e-13)。在 Codex 的反例型(full mask、各曲 mass 不同)下,row/column 殘差 ≤ 1.2e-14;舊 double centering 的 q 加權 column 殘差中位數 0.496(最大 5.2),PNstable 中位數 0.480(最大 4.2)。q 同列時(full mask + 共用 mass)與 vendor `double_centered`(global/position)和 Phase II PNstable 逐位一致(≤ 4.5e-13)。

## 1. 問題與解

q = `normalized_mass(mask, mass)`,Σ_t q_it = 1;support = {q_it > 0}。給定 ℓ⁰ (G×T):

  min Σ_it q_it (ℓ_it − ℓ⁰_it)²  s.t.  列:Σ_t q_it ℓ_it = 0 ∀i;行:Σ_i q_it ℓ_it = 0 ∀t(D_t = Σ_i q_it > 0 的 bin)

目標函數和約束用同一個 q,KKT 給出 **ℓ_it = ℓ⁰_it − μ_i − ν_t**(只在 support 上;其餘為 0)。代回約束:

  μ_i + Σ_t q_it ν_t = Σ_t q_it ℓ⁰_it,  Σ_i q_it μ_i + D_t ν_t = Σ_i q_it ℓ⁰_it

這是二部圖的 (G+T) 維 signless Laplacian 系統。它只在 gauge (μ+c, ν−c) 方向奇異(support 圖每個連通分量一個),而且右側永遠相容:兩塊在每個分量上的和都等於 Σ q ℓ⁰。所以 ℓ 唯一。實作用 fp64 `lstsq(gelsd)` 取最小範數解,外加 2 次 refinement(`weighted_projection`)。另一個解法是 Von Neumann 交替投影(`weighted_projection_alternating`):行中心化和列中心化都是 ⟨x,y⟩_q = Σ q x y 下的正交投影,所以迭代收斂到交集上的投影。

幾何上,約束集合恰好是 N = {μ_i + ν_t} 在 q 內積下的正交補,投影 = I − P_N。

驗證(648 組隨機:G∈{2,4,8}、T∈{5,30}、full/不等長/隨機洞 mask × uniform/共用/逐曲 mass):約束殘差 ≤ 1.1e-15;KKT 形式 ≤ 1.6e-15;冪等 ≤ 1.8e-15;隨機可行點都不比投影更近;交替法迭代中位數 19 次、最多 316 次,與直接解差 ≤ 2.4e-13。

## 2. 為什麼行約束要用 q 加權

`nft_loss` 先對每首的有效 frame 取平均,再對 batch 取平均。所以第 i 首第 t 個 bin 在 loss 裡的權重是 q_it(frame 比例)。clip mapping 未飽和時,w = ½ + c/(2L),credit 相關的梯度 ∝ Σ_it q_it c_it h_it,其中 h_it = ∇(ℓp_it − ℓn_it)。代入 c = a_i + λℓ:

- 若 h_it 含「位置共同」方向 g_t(同一秒所有樣本共有),local 部分在其上的分量 = λ Σ_t g_t Σ_i q_it ℓ_it = 0,前提正是 **q 加權行和 = 0**。這樣 local credit 不會改變位置共同方向的梯度,那個方向只由 a_i 決定(與 λ=0 相同)。
- 若 h_it = g_i(整首共同),分量 = λ Σ_i g_i Σ_t q_it ℓ_it = 0,前提是 **q 加權列均值 = 0**。等價地,每首的平均 credit = a_i(global advantage 保持不變)。

不加權的行和 Σ_i ℓ_it 在 q 各列不同時沒有對應的梯度意義。A8 `joint_projection` 和 `batch_credit_weights` 的 stats 用的是不加權行和(raw mass m_k 與列無關)。只有在 q 同列時(列與列 mass 相同且總和相同),兩者才只差一個比例 m_t/M。目前 `scripts/train.py`(第 554、660 行,唯讀)每組共用 `frame_mass(...).expand_as(r)`,所以實際訓練中,異質 q 只會來自 **mask**(長度不等/缺 bin)。若同組各曲 frame 數不同(目前 train.py 不會發生),mass 也會略有差異(例如 750/751/757/763 frames:舊法的 q 加權 column 殘差 1.2e-2,權重差 6.6e-3;新法 5.6e-17)。

## 3. 可行性

- 線性子空間永遠含 ℓ = 0,投影永遠存在(clip mapping 下沒有不可行的問題)。
- 加上 box c = a_i + λℓ ∈ [−L, L] 後,**可行 ⟺ max|a_i| ≤ L**。⇐:c = a 滿足所有約束。⇒:列約束要求 |Σ_t q_it c_it| = |a_i|,而左側 ≤ L。所以 q 加權的版本**不需要** `joint_projection` 的 balance / Gale–Hoffman 檢查(兩族約束的總和都是 Σ_i a_i,自動一致)。
- group std 下 |a_i| ≤ √(G−1)·s/(s+ε) < √(G−1),G ≤ 26 時必定 < 5。實測 one-outlier 情境:G=26 時 max|a| = 4.9974,G=27 時 5.0963。
- pooled/running std 可能讓 |a_i| > L。這時的處理方式是:clip mapping 照常,stats 回報 `target_outside_box` 與 `mapped_row_residual`(必然 ≥ |a_i| − L)。box mapping 有兩種選擇:`on_infeasible="fallback"`(預設,改用 clip,並標記 `box_fallback`),或 `"clip_target"`(把目標裁到 ±(1−1e-6)L 再投影)。實測:|a| = 5.079 時 clip_target 收斂,回報的 row 殘差 0.079 = |a| − (1−1e-6)L。

## 4. Mask

q_it = 0 的格子(mask 外,或 mass = 0)不進目標與約束,輸出為 0。只有一個有效樣本的 bin,行約束強制該格 ℓ = 0。沒有有效樣本的 bin 直接丟掉(該 bin 的 reward 可以是 NaN)。support 不連通時,每個分量各有一個 gauge,lstsq 自動處理(直接解與交替法差 ≤ 1e-12)。以上皆有測試。

## 5. 化約到 double centering

若 q_it = q_t(在 support 上與列無關),先行中心化(不加權 = 加權)再列中心化,結果就滿足兩個約束,而且是 ℓ⁰ − μ_i − ν_t 的形式,由 KKT 唯一性即為投影。實測:投影 vs 顯式 DC 差 6.7e-16;`credit_weights_weighted` vs vendor `credit_weights(double_centered)`(global+position、λ∈{0.5,1,3})共 1440 例,差 ≤ 4.5e-13;各列 mask 相同的部分 mask 差 2.2e-16。

## 6. PN(normalization="position")

r̄_t^q = Σ_i q_it r_it / D_t,σ_t² = Σ_i q_it (r_it − r̄_t^q)² / D_t。ℓ = P(P(ℓ⁰)·(s+ε)/(σ_t+ε))。這沿用 vendor 的順序:先投影、再縮放、再投影。一般而言 P(D·P x) ≠ P(D x),因為 s_t μ_i 這類乘積項不在 N 裡,所以順序不能互換。q 同列時與 vendor `position` 逐位一致。另外附了 `normalization="position_shape"`:PNstable 的 5-bin 移動平均 + 1/4 均值下限 + RMS 還原,其中變異數改用 q 加權,mean(0)+列中心化改成投影。q 同列時與 Phase II PNstable 差 2.3e-13;在反例型下殘差 ≤ 4.4e-15。

## 7. 與 clip mapping 的交互作用

clip 飽和會破壞約束。以下是實測殘差(各 100 組,G=4/8,T=30,逐曲 mass,1/3 組長度不等,λ=1;「相關」= r = u_i + 0.5ε_it):

| normalization / reward | presaturation 中位/最大 | row 殘差 中位/最大 | column 殘差 中位/最大 |
|---|---|---|---|
| global / iid | 0.292 / 0.817 | 0.529 / 1.83 | 0.240 / 0.674 |
| global / 相關 | 0.000 / 0.022 | 9.8e-17 / 4.3e-4 | 6.9e-17 / 4.3e-4 |
| position / iid | 0.000 / 0.464 | 1.1e-16 / 2.17 | 7.3e-17 / 0.543 |
| position / 相關 | 0.000 / 0.049 | 1.1e-16 / 3.08 | 6.6e-17 / 0.075 |

未飽和時殘差 < 1e-12。要在飽和時仍精確守住約束,有兩條路:

- **`mapping="box"`**:呼叫 `weighted_box_projection`。它是 A8 的 q 加權版,沿用 vendor 的 `_monotone_root` 做 dual block coordinate ascent。上面 4×100 組全部收斂(殘差 ≤ 1e-10,0 次 fallback)。在共用 row mass 下與 vendor `joint_projection` 差 ≤ 9.7e-11(60 組)。
- **直接用 vendor `joint_projection`**:只適用於列與列 raw mass 相同且總和相同的情形(full mask + `frame_mass(...).expand_as(r)`)。呼叫 `C, info = joint_projection(a, ag, mass*mask, L)`,再算 `w = (.5 + C/(2L)).clamp(0,1)`;也就是 `credit_weights(..., mapping="joint")` 所做的事。逐曲 mass 時它會丟 ValueError(已測)。不等長時它的不加權行約束和 balance 條件通常判定為 "unbalanced",然後 fallback。

## 8. 檔案

- `weighted_projection.py`:`weighted_projection`、`weighted_projection_alternating`、`weighted_box_projection`、`credit_residuals`、`map_weighted_credit`、`credit_weights_weighted(rewards, mask, mass, method="double_centered", strength, adv_clip, mapping∈{clip,box}, normalization∈{global,position,position_shape}, solver∈{direct,alternating}, on_infeasible)`。回傳 (w, stats);stats 含 `local_row/column_residual`(mapping 前)、`mapped_row/column_residual`(mapping 後,c = (w−½)2L 對 a_i)、`mapped_column_residual_unweighted`、`presaturation`、`target_outside_box`、`box_fallback`。
- `weighted_projection.diff`:在 vendor `tnft/credit.py` 尾端新增 `# >>> P3 weighted` 區塊,只增不改。在暫存複本上 `git apply --check` 通過;套用後舊 `credit_weights` 輸出逐位不變(`check_diffs.py`)。
- `test_weighted_projection.py`(輸出存於 `test_weighted_projection.log`)。

## 9. 需要 Codex 決定的設計點

1. 行約束採 q 加權(與梯度一致)。這和 A8/batch stats 的不加權行和,在 q 各列不同時是**不同的約束**。若要採用,`batch_credit_weights` 的 `column_residual` 也應改為 q 加權。
2. PN 沿用 vendor 的「投影→縮放→投影」順序。
3. box 可行性在 q 加權版下簡化為 max|a_i| ≤ L。不可行時預設 fallback 到 clip(和 A8 相同),可選 clip_target。
