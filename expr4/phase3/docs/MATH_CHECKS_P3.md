# Phase 3 正式訓練前的數學檢查(2026-12-20 15:55Z = 12/21 ~00:00 台灣)

依據：`PHASE3_SPEC_TEAMMATE.md` §5、§7、§8;現有程式 `expr4/algorithms/diffusion_nft.py:7,26-29`、`expr4/configs/expr4.yaml:43,57`。
狀態：推導完成；第 2、5 點的數值測試由實作的 CPU 測試負責(`expr4/tests/test_phase3_*.py`),Stage 0 會補實測的變異數比例。

## 0. 現有程式的 advantage 對應(查證過的程式行)

- Phase 2 的 advantage:$A_i=(R_i-\bar R)/(\sigma_R+\epsilon)$,$\epsilon=10^{-4}$(**加在分母**),再截到 $[-5,5]$(`expr4.yaml:43`)。
- NFT 的對應：$r_i=\mathrm{clamp}(0.5+\mathrm{clip}(A_i,\pm A_{\max})/(2A_{\max}),0,1)$,$A_{\max}=5$,也就是 $|A|\le5$ 時 $r=0.5+A/10$(`diffusion_nft.py:7,26-29`)。
- Phase 3 規格改成 $A_{p,i}=(R_{p,i}-\mu_p)/\max(\sigma_{\text{batch}},10^{-6})$:分子用各 prompt 自己的平均，分母是全部 16 個 reward 的一個母體標準差。這和 Phase 2 不同(分母下限的形式、分子的中心)。實作要照規格，並把差異寫進設定紀錄。

## 1. 固定的 affine 正規化會不會被抵消?

令 $R'=aR+b$,$a>0$ 為固定常數(來自校正集)。

- 分子：$R'_{p,i}-\mu'_p=a(R_{p,i}-\mu_p)$,$b$ 消失。
- 分母：$\sigma'_{\text{batch}}=a\,\sigma_{\text{batch}}$。
- 所以只要 $a\sigma_{\text{batch}}\ge10^{-6}$,$A'=A$ **完全相同**。

結論：**規格的 advantage 對應下，任何固定的正 affine 轉換都會被抵消。**

## 2. R0 = z_M3 與原始 M3 等價

$z_{M3}=(M3-\mu_c)/\sigma_c$ 是 $a=1/\sigma_c$、$b=-\mu_c/\sigma_c$ 的正 affine 轉換。

- **依規格的對應**:R0 的 advantage 與直接用原始 M3 的 advantage 完全相同(只差浮點捨入)。例外只有 $\sigma_{\text{batch}}(M3)<10^{-6}\sigma_c$,這時兩者都是「零訊號批次」,依規格跳過並記錄。
- **若沿用 Phase 2 的加性 ε**:不是嚴格等價。兩者差 $(R-\mu_p)/(\sigma_b+\epsilon\sigma_c)$ 對 $(R-\mu_p)/(\sigma_b+\epsilon)$,相對差約 $\epsilon|\sigma_c-1|/\sigma_b\approx10^{-4}$,實務上可忽略。
- **意義**:R0 不是「新的 reward」,而是「M3 加上新訓練配方」(4×4 批次、LR 4e-5、c_ref = 1、EMA)的對照組。B2 對 R0 比較的是整套配方，不是 reward。
- **數值測試(實作負責)**:同一批 16 個 M3 分數，比較 R0 與原始 M3 的 advantage 與 NFT 權重 r,最大絕對差應在 fp32 捨入範圍內(約 1e-6)。

## 3. Ensemble 必須在 advantage 正規化之前

規格要求逐 clip 先算純量 reward,再做 advantage。另一種做法是先對每個 RM 各自做 advantage 再平均，結果不同：

- R1 的 advantage 只透過**校正標準差的比例**依賴校正值：把兩個 RM 的原始分數加權 $1/\sigma_{M3,c}$ 與 $1/\sigma_{AB,c}$。平均數全部抵消，前面的 $1/2$ 也抵消。
- R2 = min 不是 affine,校正的**平均數與標準差都有影響**:平移任一個成分，就會改變哪一個是最小值。R2 對校正集的選擇最敏感。
- 在每個 prompt 自己做中心化之後，若某個 prompt 的四個樣本都是同一個 RM 比較低,R2 在這個 prompt 上的訓練訊號就完全來自那個 RM。R2 實際上是「逐 prompt 選擇較低的 RM」,不是平滑的保守化。

## 4. CE/PQ 先組成 Audiobox 分數

$AB_{\text{raw}}=(z_{CE}+z_{PQ})/2$,再用同一校正集標準化成 $z_{AB}$。

- 若 CE 與 PQ 的相關係數是 $\rho$,則 $\mathrm{sd}(AB_{\text{raw}})=\sqrt{(1+\rho)/2}$。重新標準化可以確保 $z_{AB}$ 和 $z_{M3}$ 在校正集上的尺度相同。
- CE、PQ 是同一個模型的兩個輸出頭，不是兩個獨立的 RM。R1、R2 是「兩個 RM」的 ensemble。

## 5. R1/R2 的 reward 變異、advantage 分布與截斷

- **截斷永遠不會發生**:每個 prompt 有 4 個樣本，殘差和為 0。由 Samuelson 不等式，$\max|e|\le\sqrt{3/4\cdot\sum_{\text{group}}e^2}$。又 $16\,\sigma_{\text{batch}}^2\ge\sum_{\text{all}}e^2$,所以 $|A|\le\sqrt{12}=3.46<5$。
  - 數值驗證：20 萬組重尾隨機批次中，最大 $|A|$ 為 3.43。
  - 所以 $r\in[0.154,0.846]$,$A_{\max}=5$ 的截斷不會啟動。
- **advantage 的尺度依 reward 而變(重要的混淆因素)**:
  - $\mathrm{E}[A^2]=\rho_w$,即 16 個樣本中「prompt 內變異」占總變異的比例。
  - Phase 2 的 group std 是每組 $\mathrm{E}[A^2]=1$;Phase 3 則依 reward 而異。若 AB 的 prompt 間變異大(內容不同,AB 平均差很多),R1/R2 的 $\rho_w$ 會比 R0 小，每步的有效訊號就比較弱。
  - 這個差異來自 reward 的 prompt 間結構，不是 reward 的「好壞」。比較 R0、R1、R2 時要一起報告各臂的 advantage std。
  - Stage 0 用 X06 Base 多樣本池估計 $\rho_w$,訓練時再記錄實測值。
- **Phase 3 下 NFT 權重的動態範圍**:$|r-0.5|=|A|/10\le0.346$,典型值約 $0.1\sqrt{\rho_w}$。

## 6. 兩個 RM 是否高度相關、是否有相同的 LPF 偏差

這要靠資料回答(Stage 0),不能先假設。

- 已知 M3 偏好 4–6 kHz 低通(Phase 2 X05、M3 驗證報告)。
- 如果 Audiobox 也偏好同樣的低通，或兩者高度相關,R1/R2 就無法提供「互相制衡」的效果。
- Stage 0 會對每個來源報告：配對 Δ(LPF 4/6/8 kHz,響度對齊)與 95% CI,以及 M3、CE、PQ、AB 的跨 clip 相關。

## 7. RM 分數提升不是人類品質證據

- M3 和 Audiobox 都是被最佳化的指標(R1/R2 直接把 AB 放進目標)。
- CLAP 和 M3 可能共享特徵，也不完全獨立。
- 獨立證據只有 FAD、KL-PaSST 與真人盲聽。真人盲聽是後續獨立研究，不改動已部署的三模型盲聽問卷。

## 8. 不預設 R2 一定比較好

- 由第 3 點可知,R2 等於逐 prompt 選擇較低的 RM。它對校正平均數敏感，也可能讓有效訊號更弱(第 5 點)。
- 「保守」不保證品質較好，也可能只是更新幅度較小。R2 的任何優勢都要和「訊號較弱」區分開來，所以要報告各臂的 advantage std、更新範數與 policy drift。

## 9. 額外發現：EMA 0.99 在 50 次更新內的實際效果(必須在解讀時考慮)

規格：EMA 衰減 0.99,從初始 LoRA 起算，只在 optimizer step 後更新，以 EMA 作為新臂的主要 checkpoint。

- 第 50 步時,EMA 權重中仍有 $0.99^{50}=0.605$ 落在**初始權重**上。
- LoRA 初始 B = 0,所以 EMA 的 ΔW 約等於「B 軌跡的加權平均」乘以 A。
- 若 B 隨步數線性成長,EMA/raw 位移比約 **0.22**;若像擴散般以 $\sqrt k$ 成長，約 **0.28**;若很快飽和(τ = 10),約 **0.33**。
- 第 25 步時，線性情況只有約 **0.12**。
- **意義**:EMA u50 大約只有 raw u50 位移的 1/5 到 1/3,會非常接近 Base。「EMA 比 raw 穩定」不能直接解讀成 EMA 的平滑效果，因為兩者的位移量差很多。比較 R0、R1、R2 時，三臂都用 EMA,是公平的。
- **注意不要混淆**:NFT 本身另有一個 old policy(`old_decay_type: 1`,$d=\min(0.5,0.001\cdot\text{step})$,前 50 步 $d\le0.05$,幾乎等於當前 policy),它是 rollout 用的。規格的 EMA 0.99 是**另一個**只用於評估的權重平均，不能拿來取代 rollout policy。

## 10. 額外發現：預算下的預期移動量(檢定力風險)

- AdamW 每步的位移大致與 LR 成正比，與批次大小關係不大。
- Phase 3 的 LR·步數 = $4\times10^{-5}\times50=2\times10^{-3}$。Phase 2 的 NFT c_ref = 1 是 $10^{-4}\times200=2\times10^{-2}$,所以 Phase 3 的移動預算約只有 **1/10**。
- Phase 2 c_ref = 1 在第 200 輪的 ΔM3 是 +.14 到 +.30(D100)。
- **預測(預先寫下)**:R0 raw u50 的 ΔM3 很可能小於 0.05,EMA 更小;20 個驗證 prompt 很可能看不出顯著差異。
- 規格已預期這種情況(§9「reward 幾乎不動要回報，不得私下降低 c_ref」)。若 u25 的試點看起來 reward 沒有移動，只照規格回報，不自行改設定。改共同設定需要使用者批准。
